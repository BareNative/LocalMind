// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: Asynchronous work on the queues of one device: owned allocations within a budget, prepared executables, a ticket per submission, dependencies between queues, cancellation and device loss.
// Thread: single (the thread that owns the scheduler submits, polls and waits; the driver reports from inside those calls) | Alloc: heap
// LLM: What a submission touches is kept until the driver says it is over, whatever the caller did with the ticket. No SDK here (tests/ExecutionTests.cpp drives it with simulated queues)

module;
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>
export module lm.execution;
import lm.segment;

export namespace lm::execution {

using QueueId = std::uint32_t;

/// One submission: values grow by one in a queue, and start over when the device is lost (the epoch then changes). The values
/// of two queues say nothing of each other.
struct Ticket {
    std::uint32_t device = 0;
    QueueId       queue  = 0;
    std::uint64_t epoch = 0, value = 0;
    bool          operator==(const Ticket&) const = default;
};

enum class Status { pending, complete };

enum class Fault { unsupported, invalidView, outOfBudget, cancelled, deviceLost, executionFailed, unknownTicket };

struct Error {
    Fault       fault{};
    std::string what;
    bool        started = false;   // of a refused launch: part of it may be running, so what it touches is kept
};

template <class T>
using Result = std::expected<T, Error>;

/// Memory of the device, given back when its last owner drops it.
class Allocation {
public:
    virtual ~Allocation()                = default;
    virtual std::uint64_t size() const = 0;
};

/// The bytes of an allocation that stand for one buffer of a segment.
struct Binding {
    segment::BufferId           buffer = 0;
    std::shared_ptr<Allocation> memory;
    std::uint64_t               offset = 0;
};

/// What a submission runs on. The scheduler copies it: the caller may drop its own at once.
using Bindings = std::vector<Binding>;

/// A segment a backend has accepted: it does not change, and can be submitted again and again.
struct Executable {
    segment::Segment segment;
    segment::Order   order;
    std::uint64_t    context = 0;   // of the scheduler that may run it (Scheduler::adopt)
    virtual ~Executable() = default;
};

/// What a backend supplies to the scheduler. None of these may keep a pointer it was given beyond the call, except through
/// the bindings, which the scheduler holds until the ticket is over.
class Driver {
public:
    virtual ~Driver() = default;

    /// Memory of the device, or nothing when it has none left.
    virtual std::shared_ptr<Allocation> allocate(std::uint64_t bytes) = 0;
    /// Prepares a checked segment; `order` is the one segment::order() gave.
    virtual Result<std::shared_ptr<Executable>> prepare(segment::Segment segment, segment::Order order) = 0;
    /// Starts the work of a ticket. Its end is reported to Scheduler::finished(), from report() or block().
    virtual Result<void> launch(const Ticket& ticket, const Executable& executable, const Bindings& bindings) = 0;
    /// Reports what has ended, without waiting.
    virtual void report() = 0;
    /// Waits until the ticket has been reported, or the stop is requested.
    virtual void block(const Ticket& ticket, std::stop_token stop) = 0;
};

/// The queues of one device. Work of a queue starts in the order it was submitted, once what it follows is over.
class Scheduler {
public:
    /// `budget`: the bytes allocate() may hold at once.
    Scheduler(Driver& driver, std::uint32_t device, std::uint32_t queues, std::uint64_t budget);
    /// Drains; what a lost device held is released here, with the context.
    ~Scheduler();
    Scheduler(const Scheduler&)            = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    Result<std::shared_ptr<Allocation>> allocate(std::uint64_t bytes);
    std::uint64_t                       allocated() const { return used ? *used : 0; }

    /// Refuses, before the driver sees it, a segment that segment::order() refuses.
    Result<std::shared_ptr<const Executable>> prepare(segment::Segment segment);
    /// Ties to this context an executable its driver built some other way than by prepare(). submit() takes no other.
    void adopt(Executable& executable) const { executable.context = context; }

    /// Refuses bindings that do not cover the buffers the executable reads or writes (all but scratch ones), and a ticket to
    /// follow that has failed. Nothing of a refused submission is kept, unless the driver says part of it started.
    Result<Ticket> submit(QueueId queue, std::shared_ptr<const Executable> executable, Bindings bindings, std::span<const Ticket> after = {});

    Result<Status> poll(const Ticket& ticket);
    /// An error once the ticket failed or was cancelled; `cancelled` also when the stop is requested first, the work then
    /// going on.
    Result<void> wait(const Ticket& ticket, std::stop_token stop = {});
    /// The result of this work is no longer wanted: not yet launched, it never is; launched, it is drained. What follows it
    /// is cancelled with it.
    void cancel(const Ticket& ticket);

    /// From the driver: the work of a launched ticket is over, on the device and as seen by the host.
    void finished(const Ticket& ticket, Result<void> outcome = {});
    /// From the driver: the device is gone. Every ticket not over fails; what it touched is kept until the scheduler goes.
    void lost(std::string what);

    /// Waits for all that was launched and drops all that was not, then refuses submissions until reopen().
    void          drain();
    /// After a loss or a drain, when the driver has a working context again. Tickets of before stay failed or complete.
    void          reopen();
    std::uint64_t epoch() const { return current; }
    std::size_t   inFlight() const;

private:
    struct Work {
        Ticket                            ticket;
        std::shared_ptr<const Executable> executable;
        Bindings                          bindings;
        std::vector<Ticket>               after;
        bool                              launched = false, cancelled = false;
    };
    struct Queue {
        std::deque<Work>           work;       // not over, oldest first
        std::uint64_t              last = 0;   // value of the newest submission of this epoch
        std::vector<std::uint64_t> ended;      // `last` of each epoch before
        std::map<std::pair<std::uint64_t, std::uint64_t>, Error> failed;   // by epoch and value
    };

    static std::uint64_t newContext();
    bool         known(const Ticket& ticket) const;
    Work*        find(const Ticket& ticket);
    const Error* failureOf(const Ticket& ticket) const;
    void         fail(const Ticket& ticket, Error error);
    void         pump();

    Driver&                        driver;
    std::uint32_t                  device;
    std::uint64_t                  current = 0, budget;
    std::uint64_t                  context = newContext();   // this scheduler and epoch, among all
    std::shared_ptr<std::uint64_t> used;
    /// The allocations of this scheduler still alive, with the epoch they were made in.
    std::shared_ptr<std::map<const Allocation*, std::uint64_t>> owned;
    std::vector<Queue>             queues;
    std::vector<Work>              isolated;   // of a lost device
    bool                           closed = false, pumping = false;
};

}   // namespace lm::execution

namespace lm::execution {

namespace {
    std::unexpected<Error> refuse(Fault fault, std::string what, bool started = false) { return std::unexpected(Error{fault, std::move(what), started}); }

}   // namespace

Scheduler::Scheduler(Driver& driver, std::uint32_t device, std::uint32_t queueCount, std::uint64_t budget)
    : driver(driver), device(device), budget(budget), used(std::make_shared<std::uint64_t>(0)), owned(std::make_shared<std::map<const Allocation*, std::uint64_t>>()), queues(queueCount) {
    if (queueCount == 0) throw std::invalid_argument("a scheduler needs a queue");
}

Scheduler::~Scheduler() {
    try {
        drain();
    }
    catch (...) {   // the driver could not wait: the context goes with what it holds
    }
}

std::uint64_t Scheduler::newContext() {
    static std::atomic<std::uint64_t> last{0};
    return ++last;
}

Result<std::shared_ptr<Allocation>> Scheduler::allocate(std::uint64_t bytes) {
    if (closed) return refuse(Fault::deviceLost, "the device takes no work");
    if (bytes > budget - std::min(budget, *used)) return refuse(Fault::outOfBudget, std::to_string(bytes) + " bytes asked, " + std::to_string(budget - std::min(budget, *used)) + " left");
    auto memory = driver.allocate(bytes);
    if (!memory) return refuse(Fault::outOfBudget, "the device has no " + std::to_string(bytes) + " bytes left");
    // The driver's own object is what callers hold and bind, so that it finds its buffer in it; the pointer handed out gives
    // the bytes back to the budget when its last owner drops it, which may be after the scheduler.
    Allocation* const object = memory.get();
    (*owned)[object] = current;
    *used += bytes;
    return std::shared_ptr<Allocation>(object, [memory = std::move(memory), used = used, owned = owned, bytes](Allocation* gone) {
        owned->erase(gone);
        *used -= bytes;
    });
}

Result<std::shared_ptr<const Executable>> Scheduler::prepare(segment::Segment segment) {
    auto order = segment::order(segment);
    if (!order) return refuse(Fault::invalidView, order.error().what);
    if (closed) return refuse(Fault::deviceLost, "the device takes no work");
    auto prepared = driver.prepare(std::move(segment), std::move(*order));
    if (!prepared) return std::unexpected(prepared.error());
    adopt(**prepared);
    return std::shared_ptr<const Executable>(std::move(*prepared));
}

bool Scheduler::known(const Ticket& t) const {
    if (t.device != device || t.queue >= queues.size() || t.value == 0 || t.epoch > current) return false;
    return t.value <= (t.epoch == current ? queues[t.queue].last : queues[t.queue].ended[static_cast<std::size_t>(t.epoch)]);
}

Scheduler::Work* Scheduler::find(const Ticket& t) {
    if (t.epoch != current || t.queue >= queues.size()) return nullptr;
    for (Work& w : queues[t.queue].work)
        if (w.ticket == t) return &w;
    return nullptr;
}

const Error* Scheduler::failureOf(const Ticket& t) const {
    const auto& failed = queues[t.queue].failed;
    const auto  it     = failed.find({t.epoch, t.value});
    return it == failed.end() ? nullptr : &it->second;
}

void Scheduler::fail(const Ticket& ticket, Error error) { queues[ticket.queue].failed.try_emplace({ticket.epoch, ticket.value}, std::move(error)); }

Result<Ticket> Scheduler::submit(QueueId queueId, std::shared_ptr<const Executable> executable, Bindings bindings, std::span<const Ticket> after) {
    if (closed) return refuse(Fault::deviceLost, "the device takes no work");
    if (queueId >= queues.size() || !executable) return refuse(Fault::unsupported, "no such queue or executable");
    if (executable->context != context) return refuse(Fault::unsupported, "the executable is not one of this context of the device");
    const segment::Segment& segment = executable->segment;
    for (const Binding& b : bindings)
        if (b.buffer >= segment.buffers.size() || !b.memory || b.offset > b.memory->size() || segment.buffers[b.buffer].size > b.memory->size() - b.offset)
            return refuse(Fault::invalidView, "a binding does not hold its buffer");
    for (const Binding& b : bindings)
        if (const auto made = owned->find(b.memory.get()); made == owned->end() || made->second != current)
            return refuse(Fault::invalidView, "a binding is not memory of this context of the device");
    for (segment::BufferId id = 0; id < segment.buffers.size(); ++id) {
        const auto bound = std::count_if(bindings.begin(), bindings.end(), [&](const Binding& b) { return b.buffer == id; });
        if (bound > 1 || (bound == 0 && segment.buffers[id].lifetime != segment::Lifetime::scratch && segment.buffers[id].size != 0))
            return refuse(Fault::invalidView, segment.buffers[id].name + " is not bound exactly once");
    }
    for (const Ticket& t : after) {
        const auto state = poll(t);
        if (!state) return std::unexpected(state.error());
    }
    if (closed) return refuse(Fault::deviceLost, "the device takes no work");   // poll() may have said so

    Queue&       queue  = queues[queueId];
    const Ticket ticket{device, queueId, current, queue.last + 1};
    queue.last = ticket.value;
    queue.work.push_back({ticket, std::move(executable), std::move(bindings), {after.begin(), after.end()}, false, false});
    pump();
    // Refused before anything started: the refusal of this submission, which leaves no ticket.
    if (const Error* refused = failureOf(ticket); refused && !refused->started && !find(ticket) && !closed) {
        Error error = *refused;
        queue.failed.erase({ticket.epoch, ticket.value});
        queue.last = ticket.value - 1;
        return std::unexpected(std::move(error));
    }
    return ticket;
}

void Scheduler::pump() {
    if (pumping || closed) return;
    pumping = true;
    for (bool moved = true; moved && !closed;) {
        moved = false;
        for (Queue& queue : queues) {
            for (std::size_t i = 0; i < queue.work.size() && !closed; ++i) {
                Work& work = queue.work[i];
                if (work.launched) continue;
                bool        ready = true;
                const Error* broken = nullptr;
                for (const Ticket& t : work.after) {
                    if (find(t)) ready = false;
                    else if (const Error* failed = failureOf(t)) broken = failed;
                }
                if (broken || work.cancelled) {
                    fail(work.ticket, work.cancelled ? Error{Fault::cancelled, "cancelled before it started"} : Error{broken->fault, "follows work that failed: " + broken->what});
                    queue.work.erase(queue.work.begin() + static_cast<std::ptrdiff_t>(i));
                    moved = true;
                    break;
                }
                if (!ready) break;   // a queue starts its work in order
                const Ticket ticket = work.ticket;
                work.launched       = true;
                // Copies: launch() may report earlier work, which moves the queue and the entry with it.
                const auto executable = work.executable;
                const auto bindings   = work.bindings;
                const auto started    = driver.launch(ticket, *executable, bindings);
                if (!started) {
                    fail(ticket, started.error());
                    // Nothing runs: released at once. Part of it may run: kept until the driver reports it.
                    if (!started.error().started)
                        std::erase_if(queue.work, [&](const Work& w) { return w.ticket == ticket; });
                }
                moved = true;
                break;   // launch() may have reported work, which moves the queue
            }
        }
    }
    pumping = false;
}

void Scheduler::finished(const Ticket& ticket, Result<void> outcome) {
    Work* work = find(ticket);
    if (!work || !work->launched) return;   // of a lost epoch, or reported twice
    Queue& queue = queues[ticket.queue];
    if (!outcome) fail(ticket, outcome.error());
    else if (work->cancelled) fail(ticket, {Fault::cancelled, "cancelled while it ran"});
    std::erase_if(queue.work, [&](const Work& w) { return w.ticket == ticket; });
    pump();
}

void Scheduler::lost(std::string what) {
    if (closed && inFlight() == 0) return;
    for (Queue& queue : queues) {
        for (Work& work : queue.work) {
            fail(work.ticket, {Fault::deviceLost, what, work.launched});
            if (work.launched) isolated.push_back(std::move(work));
        }
        queue.work.clear();
    }
    closed = true;
}

Result<Status> Scheduler::poll(const Ticket& ticket) {
    if (!known(ticket)) return refuse(Fault::unknownTicket, "no such ticket");
    if (ticket.epoch == current && !closed) {
        driver.report();
        pump();
    }
    if (find(ticket)) return Status::pending;
    if (const Error* failed = failureOf(ticket)) return std::unexpected(*failed);
    return Status::complete;
}

Result<void> Scheduler::wait(const Ticket& ticket, std::stop_token stop) {
    for (;;) {
        const auto state = poll(ticket);
        if (!state) return std::unexpected(state.error());
        if (*state == Status::complete) return {};
        if (stop.stop_requested()) return refuse(Fault::cancelled, "the wait was stopped; the work goes on", true);
        // What it waits for may be launched and unreported: block on the oldest launched one of the queues it needs.
        const Work* work = find(ticket);
        Ticket      next = ticket;
        for (std::size_t hops = 0; work && !work->launched && hops <= inFlight(); ++hops) {
            const Work* blocking = nullptr;
            const Queue& queue   = queues[work->ticket.queue];
            if (queue.work.front().ticket != work->ticket) blocking = &queue.work.front();
            else
                for (const Ticket& t : work->after)
                    if (const Work* other = find(t)) blocking = other;
            if (!blocking) break;
            work = blocking;
            next = blocking->ticket;
        }
        const auto before = inFlight();
        driver.block(next, stop);
        pump();
        if (!stop.stop_requested() && inFlight() == before && find(next)) return refuse(Fault::executionFailed, "the driver waits for work it does not report", true);
    }
}

void Scheduler::cancel(const Ticket& ticket) {
    Work* work = find(ticket);
    if (!work) return;
    work->cancelled = true;
    // What follows it is not wanted either.
    for (bool more = true; more;) {
        more = false;
        for (Queue& queue : queues)
            for (Work& w : queue.work)
                if (!w.cancelled && std::any_of(w.after.begin(), w.after.end(), [&](const Ticket& t) {
                        const Work* other = find(t);
                        return other && other->cancelled;
                    })) {
                    w.cancelled = true;
                    more        = true;
                }
    }
    pump();
}

void Scheduler::drain() {
    closed = true;
    for (Queue& queue : queues)
        for (auto it = queue.work.begin(); it != queue.work.end();)
            if (!it->launched) {
                fail(it->ticket, {Fault::cancelled, "dropped when the device was unloaded"});
                it = queue.work.erase(it);
            }
            else
                ++it;
    for (Queue& queue : queues)
        while (!queue.work.empty()) {
            const Ticket ticket = queue.work.front().ticket;
            driver.block(ticket, {});
            if (find(ticket)) {   // the driver cannot say it is over
                lost("the device could not be drained");
                return;
            }
        }
}

void Scheduler::reopen() {
    if (!closed || inFlight() != 0) return;
    for (Queue& queue : queues) {
        queue.ended.push_back(queue.last);
        queue.last = 0;
    }
    ++current;
    context = newContext();
    closed  = false;
}

std::size_t Scheduler::inFlight() const {
    std::size_t count = 0;
    for (const Queue& queue : queues) count += queue.work.size();
    return count;
}

}   // namespace lm::execution
