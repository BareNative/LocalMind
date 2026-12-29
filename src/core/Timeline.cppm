// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: The spans of a traced generation: what each segment of the model did, on which queue, between which memory domains, what waited for what and under which span.
// Thread: any (the engine records from its thread, its helper and the kernel workers) | Alloc: heap (bounded: a full timeline counts what it drops)
// LLM: Below lm.engine, so it imports nothing of it. A device duration has no start and is never added to a host one: the two clocks are not calibrated

module;
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
export module lm.timeline;
import lm.json;
import lm.util;

export namespace lm::timeline {

/// The part of the model a span belongs to.
enum class Segment : std::uint8_t { token, chunk, draft, vision, linearAttention, sparseAttention, routedExperts, sharedExpert, residual, head, state };
/// What the time was spent on. `wait`: blocked until something else is done. `transfer`: a blocking copy between two memory domains.
enum class Kind : std::uint8_t { work, wait, transfer };
/// Who does the work of a span, or whom a wait or a transfer is for. `engine` is the thread that generates.
enum class Queue : std::uint8_t { engine, helper, worker, deviceCompute, deviceExperts, storage };
enum class Domain : std::uint8_t { none, ram, vram, storage };
/// `device` durations come from the clock of the device; `total` ones are the host's, but the sum of a time spread over many
/// moments (that with reads in flight). Neither is one interval: they have no start.
enum class Clock : std::uint8_t { host, device, total };

inline constexpr std::array segmentNames{"token", "chunk", "draft", "vision", "linearAttention", "sparseAttention", "routedExperts", "sharedExpert", "residual", "head", "state"};
inline constexpr std::array kindNames{"work", "wait", "transfer"};
inline constexpr std::array queueNames{"engine", "helper", "worker", "deviceCompute", "deviceExperts", "storage"};
inline constexpr std::array domainNames{"none", "ram", "vram", "storage"};
inline constexpr std::array clockNames{"host", "device", "total"};

inline const char* name(Segment value) { return segmentNames[static_cast<std::size_t>(value)]; }
inline const char* name(Kind value) { return kindNames[static_cast<std::size_t>(value)]; }
inline const char* name(Queue value) { return queueNames[static_cast<std::size_t>(value)]; }
inline const char* name(Domain value) { return domainNames[static_cast<std::size_t>(value)]; }
inline const char* name(Clock value) { return clockNames[static_cast<std::size_t>(value)]; }

inline constexpr std::int32_t noLayer = -1;

/// What the host saw of the submissions of a device, summed: what a span under a wait does not separate. Host seconds.
struct DeviceActivity {
    std::uint64_t programs = 0, expertBatches = 0, immediate = 0;   // submissions: programs, experts, those waited for at once
    std::uint64_t steps = 0, barriers = 0;   // of the programs: dispatches (on HIP and CUDA the copies too, which are launches there), and
                                             // those that wait for what came before (Vulkan only: a stream runs in order)
    std::uint64_t reused = 0;                // of the steps, those whose commands an earlier program recorded (Vulkan only, docs/adr/0142)
    std::uint64_t reordered = 0;             // products, one per matrix and token, made in the order of the device (docs/adr/0099)
    std::uint64_t straight = 0;        // experts copied to the device from where they were, without the transfer buffer (docs/adr/0100)
    std::uint64_t passed = 0;          // experts copied from the host for the program that computes them, and kept no longer (docs/adr/0105)
    double        copyWait = 0;        // the products of the device had nothing to do until such a copy was over, at its own clock; measured on request
    double        recording = 0;       // writing command buffers and what they upload, and handing them to the queue
    double        programWait = 0;     // blocked on the fence of a program
    double        expertWait = 0;      // blocked on the fence of the experts
    double        immediateWait = 0;   // blocked on an immediate one: a product or an attention outside a program, a copy
                                       // into a cache of the device
    double        readback = 0;        // copying results out of the memory the device wrote
    double        idle = 0;            // nothing known to be queued between two submissions: a lower bound of the time the
                                       // device had nothing to do, since the end of a work is seen when it is waited for

    DeviceActivity& operator+=(const DeviceActivity& other) { return combine(other, 1); }
    DeviceActivity& operator-=(const DeviceActivity& other) { return combine(other, -1); }
    DeviceActivity& combine(const DeviceActivity& o, int sign) {
        programs += sign * o.programs, expertBatches += sign * o.expertBatches, immediate += sign * o.immediate;
        steps += sign * o.steps, barriers += sign * o.barriers, reused += sign * o.reused, reordered += sign * o.reordered, straight += sign * o.straight, passed += sign * o.passed;
        recording += sign * o.recording, programWait += sign * o.programWait, expertWait += sign * o.expertWait;
        copyWait += sign * o.copyWait, immediateWait += sign * o.immediateWait, readback += sign * o.readback, idle += sign * o.idle;
        return *this;
    }
};

struct Span {
    std::uint32_t id = 0, parent = 0;   // 1-based; 0: none
    Segment       segment = Segment::token;
    Kind          kind    = Kind::work;
    Queue         queue   = Queue::engine;
    Domain        from = Domain::none, to = Domain::none;   // of a transfer
    Clock         clock    = Clock::host;
    bool          exposed  = false;   // a wait or a transfer that blocked the thread of the engine
    std::int32_t  layer    = noLayer;
    std::uint64_t position = 0;   // of the first token it reads
    std::uint64_t bytes    = 0;   // moved or read
    double        start = 0, seconds = 0;   // host: since the timeline began; device: no start
};

class Timeline {
public:
    using Now = std::function<double()>;   // seconds, from any origin, never going back

    explicit Timeline(std::size_t capacity = std::size_t{1} << 20, Now now = {}) : limit(capacity), now(now ? std::move(now) : Now(util::seconds)) { origin = this->now(); }
    Timeline(const Timeline&)            = delete;
    Timeline& operator=(const Timeline&) = delete;

    double time() const { return now() - origin; }

    /// Keeps a span and returns its id; 0 when the timeline is full (its children then have no parent).
    std::uint32_t add(Span span) {
        const std::scoped_lock lock(mutex);
        if (list.size() >= limit) {
            ++lost;
            return 0;
        }
        span.id = static_cast<std::uint32_t>(list.size() + 1);
        list.push_back(span);
        return span.id;
    }
    /// Ends a span that was added when it began.
    void close(std::uint32_t id, std::uint64_t bytes = 0) {
        const double           end = time();
        const std::scoped_lock lock(mutex);
        if (id == 0 || id > list.size()) return;
        list[id - 1].seconds = end - list[id - 1].start;
        list[id - 1].bytes += bytes;
    }

    std::vector<Span> spans() const {
        const std::scoped_lock lock(mutex);
        return list;
    }
    std::uint64_t dropped() const {
        const std::scoped_lock lock(mutex);
        return lost;
    }
    void clear() {
        const std::scoped_lock lock(mutex);
        list.clear();
        lost   = 0;
        origin = now();
    }

private:
    mutable std::mutex mutex;
    std::vector<Span>  list;
    std::size_t        limit;
    std::uint64_t      lost = 0;
    Now                now;
    double             origin = 0;
};

/// A span that lasts as long as this object. Without a timeline it does nothing, and costs a test of a pointer.
class Scope {
public:
    Scope() = default;
    Scope(Timeline* timeline, Span span) : owner(timeline) {
        if (owner == nullptr) return;
        span.start = owner->time();
        identifier = owner->add(span);
    }
    Scope(Scope&& other) noexcept : owner(std::exchange(other.owner, nullptr)), identifier(other.identifier), moved(other.moved) {}
    Scope& operator=(Scope&& other) noexcept {
        if (this != &other) {
            end();
            owner      = std::exchange(other.owner, nullptr);
            identifier = other.identifier;
            moved      = other.moved;
        }
        return *this;
    }
    ~Scope() { end(); }
    void end() {
        if (owner != nullptr) owner->close(identifier, moved);
        owner = nullptr;
    }
    std::uint32_t id() const { return identifier; }
    void          bytes(std::uint64_t count) { moved += count; }

private:
    Timeline*     owner      = nullptr;
    std::uint32_t identifier = 0;
    std::uint64_t moved      = 0;
};

/// Where the thread of an engine stands in its timeline: under which span, in which part of the model, at which token.
struct Context {
    std::uint32_t parent   = 0;
    Segment       segment  = Segment::token;
    std::int32_t  layer    = noLayer;
    std::uint64_t position = 0;
};

/// What an engine records through. Without a timeline every call returns at once. part() and wait()/transfer() are of the
/// thread of the engine; another thread takes a copy of here() before it starts and uses the calls that are given a context.
class Probe {
public:
    void      attach(Timeline* to) { timeline = to, context = {}; }
    Timeline* target() const { return timeline; }
    bool      on() const { return timeline != nullptr; }
    Context   here() const { return context; }

    /// A stretch of the thread of the engine in one part of the model: what is recorded until it ends is under it.
    class Part {
    public:
        Part() = default;
        Part(Probe& probe, Segment segment, std::int32_t layer, std::uint64_t position) : owner(probe.on() ? &probe : nullptr) {
            if (owner == nullptr) return;
            previous = owner->context;
            span     = Scope(owner->timeline, {.parent = previous.parent, .segment = segment, .layer = layer, .position = position});
            owner->context = {span.id() != 0 ? span.id() : previous.parent, segment, layer, position};
        }
        Part(const Part&)            = delete;
        Part& operator=(const Part&) = delete;
        ~Part() {
            if (owner != nullptr) owner->context = previous;
        }

    private:
        Probe*  owner = nullptr;
        Context previous;
        Scope   span;   // ended after the destructor's body: the context is restored first
    };

    Part part(Segment segment, std::int32_t layer, std::uint64_t position) { return Part(*this, segment, layer, position); }
    Part part(Segment segment, std::int32_t layer = noLayer) { return Part(*this, segment, layer, context.position); }

    /// The thread of the engine blocked until `queue` is done.
    Scope wait(Queue queue, std::uint64_t bytes = 0, Domain from = Domain::none, Domain to = Domain::none) const {
        return open(context, Kind::wait, queue, true, bytes, from, to);
    }
    /// The thread of the engine blocked copying towards `queue`.
    Scope transfer(Queue queue, Domain from, Domain to, std::uint64_t bytes) const { return open(context, Kind::transfer, queue, true, bytes, from, to); }
    /// Work of another thread, or its wait for `queue`, under `at`.
    Scope aside(const Context& at, Kind kind, Queue queue) const { return open(at, kind, queue, false, 0, Domain::none, Domain::none); }

    /// Bytes read from the storage since the last such span, and the time during which reads were in flight for them.
    void read(std::uint64_t bytes, double seconds) const {
        if (timeline == nullptr || bytes == 0) return;
        timeline->add({.parent = context.parent, .segment = context.segment, .kind = Kind::transfer, .queue = Queue::storage, .from = Domain::storage, .to = Domain::ram, .clock = Clock::total, .layer = context.layer,
                       .position = context.position, .bytes = bytes, .seconds = seconds});
    }
    /// What the clock of the device says it spent on a part of the model, under the wait `under`.
    void device(std::uint32_t under, Segment segment, double seconds) const {
        if (timeline == nullptr || seconds <= 0) return;
        timeline->add({.parent = under, .segment = segment, .queue = Queue::deviceCompute, .clock = Clock::device, .position = context.position, .seconds = seconds});
    }

private:
    Scope open(const Context& at, Kind kind, Queue queue, bool exposed, std::uint64_t bytes, Domain from, Domain to) const {
        if (timeline == nullptr) return {};
        Scope scope(timeline, {.parent = at.parent, .segment = at.segment, .kind = kind, .queue = queue, .from = from, .to = to, .exposed = exposed, .layer = at.layer, .position = at.position});
        scope.bytes(bytes);
        return scope;
    }

    Timeline* timeline = nullptr;
    Context   context;
};

/// The totals of a timeline, what was measured by the host and by the device kept apart:
///   {"spans", "dropped",
///    "exposedSeconds": {"total", "deviceCompute", "deviceExperts", "storage", "helper", "worker", "transfer"}: what the thread of the engine
///        waited for or was blocked copying - the part of the generation that something else than its own computing took;
///    "segments": [{segment, kind, queue, clock, exposed, count, seconds, bytes}]}
/// The seconds of the threads other than the engine's overlap with it and with each other, and a span contains those of its
/// children: the segments are not parts of a whole. Only the exposed ones add up, since the thread of the engine does one
/// thing at a time.
Json summarise(const Timeline& timeline);

/// Every span, one object each, in the order they began.
Json toJson(const std::vector<Span>& spans);

}   // namespace lm::timeline

namespace lm::timeline {

Json summarise(const Timeline& timeline) {
    struct Total {
        std::uint64_t count = 0, bytes = 0;
        double        seconds = 0;
    };
    std::map<std::tuple<Segment, Kind, Queue, Clock, bool>, Total> totals;
    std::array<double, queueNames.size()> waited{};
    double                                copied = 0, exposed = 0;
    const auto                            spans  = timeline.spans();
    for (const auto& s : spans) {
        auto& t = totals[{s.segment, s.kind, s.queue, s.clock, s.exposed}];
        ++t.count;
        t.bytes += s.bytes;
        t.seconds += s.seconds;
        if (!s.exposed) continue;
        exposed += s.seconds;
        if (s.kind == Kind::transfer) copied += s.seconds;
        else waited[static_cast<std::size_t>(s.queue)] += s.seconds;
    }
    Json segments = Json::array();
    for (const auto& [key, t] : totals) {
        const auto& [segment, kind, queue, clock, blocked] = key;
        segments.push(Json::object().set("segment", name(segment)).set("kind", name(kind)).set("queue", name(queue)).set("clock", name(clock)).set("exposed", blocked).set("count", t.count).set("seconds", t.seconds).set("bytes", t.bytes));
    }
    Json out = Json::object().set("total", exposed);
    for (const Queue queue : {Queue::deviceCompute, Queue::deviceExperts, Queue::storage, Queue::helper, Queue::worker}) out.set(name(queue), waited[static_cast<std::size_t>(queue)]);
    out.set("transfer", copied);
    return Json::object().set("spans", static_cast<std::uint64_t>(spans.size())).set("dropped", timeline.dropped()).set("exposedSeconds", std::move(out)).set("segments", std::move(segments));
}

Json toJson(const std::vector<Span>& spans) {
    Json out = Json::array();
    for (const auto& s : spans) {
        Json entry = Json::object();
        entry.set("id", s.id).set("parent", s.parent).set("segment", name(s.segment)).set("kind", name(s.kind)).set("queue", name(s.queue)).set("clock", name(s.clock));
        if (s.layer != noLayer) entry.set("layer", s.layer);
        entry.set("position", s.position);
        if (s.exposed) entry.set("exposed", true);
        if (s.from != Domain::none || s.to != Domain::none) entry.set("from", name(s.from)).set("to", name(s.to));
        if (s.bytes > 0) entry.set("bytes", s.bytes);
        if (s.clock == Clock::host) entry.set("start", s.start);
        entry.set("seconds", s.seconds);
        out.push(std::move(entry));
    }
    return out;
}

}   // namespace lm::timeline
