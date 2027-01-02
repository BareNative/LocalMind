// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: The RAM tier of the routed experts that do not all fit in memory: an arena of expert-sized slots filled from the weight files by a read route (lm.reads).
// Thread: one owner calls request() and drops the batches; any thread may wait() on a batch; the route completes on its own threads | Alloc: heap-init (the arena, when the store is opened, unless its memory is given)
// LLM: A slot is never reused while a batch holds it or a read writes it; the bytes of an expert are those of the file (docs/adr/0013, 0048). Memory given must outlive the store (docs/adr/0100).
// On Linux a thread reads 4 KiB every 2 ms while experts are being asked for, so that the drive does not fall asleep (docs/adr/0027)

module;
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
export module lm.experts;
import lm.expertcache;
import lm.io;
import lm.layout;
import lm.reads;

export namespace lm::experts {

/// Whether a store keeps its drive awake on this system (docs/adr/0027); on the others, asking for it does nothing.
#if defined(__linux__)
inline constexpr bool keepsDriveAwake = true;
#else
inline constexpr bool keepsDriveAwake = false;
#endif

/// Where an expert's weights are: its tensors, contiguous in one shard.
struct Extent {
    std::uint32_t shard  = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

/// What was read from the storage since the store was opened. `seconds` is the time during which at least one read was
/// in flight: bytes / seconds is the throughput the storage gave.
struct Traffic {
    std::uint64_t reads = 0, bytes = 0;
    double        seconds = 0;
    std::uint64_t joined  = 0;   // experts asked while their read was still in flight
    std::uint64_t failed  = 0;   // reads that did not bring the expert
};

/// Whether an arena of `bytes` that cannot be paged out leaves the machine enough memory: an eighth of it, and 4 GiB at least.
constexpr bool leavesRoom(std::uint64_t bytes, std::uint64_t available, std::uint64_t total) {
    const std::uint64_t kept = std::max(total / 8, std::uint64_t{4} << 30);
    return available >= kept && bytes <= available - kept;
}

/// Whether most of the `every` experts are in neither memory, that of the device nor the arena: the storage is then what a token waits for.
constexpr bool mostlyOnStorage(std::uint64_t onDevice, std::uint64_t inArena, std::uint64_t every) {
    return onDevice < every && inArena < every && 2 * (onDevice + inArena) < every;
}

/// An expert a request had to read: where the arena put it and whom it gave up for it (lm::expertcache::noKey: nobody).
struct Read {
    std::uint32_t expert = 0, slot = 0, evicted = expertcache::noKey;
};

class Store {
public:
    /// How much an expert is worth keeping: the arena gives up the least worthy first.
    using Heat = std::function<std::uint64_t(std::uint32_t)>;
    /// Told each request once its slots are chosen: the experts asked for and those that are read. Called with the store
    /// locked, on the thread that asks.
    using Observer = std::function<void(std::span<const std::uint32_t> asked, std::span<const Read> read)>;
    void observe(Observer told) {
        const std::scoped_lock lock(mutex);
        observer = std::move(told);
    }

    /// Where the arena stands: what each slot holds (lm::expertcache::noKey: nothing), how many have been used once and how
    /// many values the choice of the slot to give up has drawn.
    struct Contents {
        std::vector<std::uint32_t> experts;
        std::size_t                used  = 0;
        std::uint64_t              drawn = 0;
    };
    Contents contents() const {
        const std::scoped_lock lock(mutex);
        Contents               out{{}, used, random.drawn()};
        for (const auto& slot : slots) out.experts.push_back(slot.expert);
        return out;
    }

    /// Memory for `count` slots of `bytes` each, which outlives the store; empty when there is none to give. Each expert starts its slot and
    /// `bytes` is the size of the largest, unless `open` gave the route: the slots then hold whole windows, as those of the store do.
    using Memory = std::function<std::vector<std::uint8_t*>(std::size_t bytes, std::size_t count)>;

    /// An arena of about `arenaBytes`, never fewer than `atLeast` experts, filled by `readers` threads of the reference
    /// route, or by the route `open` gives. The slots are in the memory `give` gives, else in memory of the store.
    Store(std::vector<std::string> shardPaths, std::vector<Extent> experts, std::uint64_t arenaBytes, unsigned readers, std::size_t atLeast,
          const reads::Factory& open = {}, bool keepDriveAwake = true, const Memory& give = {})
        : paths(std::move(shardPaths)), extents(std::move(experts)) {
        std::vector<std::uint64_t> sizes;
        for (const auto& path : paths) {
            std::error_code failed;
            const auto      size = std::filesystem::file_size(std::filesystem::path(std::u8string(path.begin(), path.end())), failed);
            if (failed || !io::DirectFile(path).valid()) throw std::runtime_error("cannot open " + path);
            sizes.push_back(size);
        }
        for (const auto& e : extents) {
            if (e.shard >= paths.size()) throw std::runtime_error("an expert is in no weight file");
            const auto window = windowOf(e);
            const auto end    = layout::add(e.offset, e.bytes);
            if (e.bytes == 0 || !window || !layout::narrow<std::size_t>(window->length)) throw std::runtime_error("an expert has no readable range");
            if (*end > sizes[e.shard]) throw std::runtime_error("truncated weight file: " + paths[e.shard]);
            slotBytes   = std::max<std::size_t>(slotBytes, static_cast<std::size_t>(window->length));
            expertBytes = std::max<std::size_t>(expertBytes, static_cast<std::size_t>(e.bytes));
        }
        exact = !open;
        const auto fitting = slotBytes > 0 ? static_cast<std::size_t>(arenaBytes / slotBytes) : 0;
        slots.resize(std::min(std::max({fitting, atLeast, std::size_t{1}}), std::max<std::size_t>(extents.size(), 1)));
        resident.assign(extents.size(), none);
        readable.assign(extents.size(), expertcache::noKey);
        prepare(give);
        const auto told = [this](const reads::Completion& completion) { complete(completion); };
        route           = open ? open(paths, told) : reads::pool(readers, true, given)(paths, told);   // a direct read may refuse memory that is not of the process
        if (!route) throw std::runtime_error("no route to read the experts");
        std::vector<std::uint8_t*> buffers;
        for (const auto& slot : slots) buffers.push_back(slot.at);
        route->reserve(buffers, slotBytes);
#if defined(__linux__)
        // Only where it was measured; a read through the page cache would not reach the drive.
        if (keepDriveAwake && !extents.empty() && io::DirectFile(paths[extents[0].shard]).direct) waking = std::thread([this] { keepAwake(); });
#else
        (void)keepDriveAwake;
#endif
    }
    ~Store() {
        {
            const std::scoped_lock lock(mutex);
            stopping = true;
        }
        keeping.notify_all();
        if (waking.joinable()) waking.join();
        route.reset();   // no slot is written past this point: the arena may go
    }
    Store(const Store&)            = delete;
    Store& operator=(const Store&) = delete;

    /// Experts the arena holds at most, and so the size of the largest batch.
    std::size_t capacity() const { return slots.size(); }
    /// Whether the slots are in the memory given when the store was opened.
    bool inGivenMemory() const { return given; }

    /// The slot of the arena that holds each of the experts [first, first + out.size()), in the order of the memory given;
    /// lm::expertcache::noKey for one it does not hold, or not yet. True until the next request() or exchange().
    void locate(std::uint32_t first, std::span<std::uint32_t> out) const {
        const std::scoped_lock lock(mutex);
        if (first > readable.size() || out.size() > readable.size() - first) throw std::out_of_range("experts the arena does not know");
        std::ranges::copy(std::span(readable).subspan(first, out.size()), out.begin());
    }

    /// Whether one of these experts is being read, for a batch still held or not.
    bool reading(std::span<const std::uint32_t> experts) const {
        const std::scoped_lock lock(mutex);
        return std::ranges::any_of(experts, [this](std::uint32_t expert) { return resident.at(expert) != none && slots[resident[expert]].state == State::reading; });
    }

    /// The slot of `held`, which nobody waits for, now holds `instead`: its owner has written it over. An expert the arena already holds
    /// elsewhere leaves that other place. lm::expertcache::noKey: the slot holds nothing any more.
    void exchange(std::uint32_t held, std::uint32_t instead) {
        if (held == instead) return;
        const std::scoped_lock lock(mutex);
        const bool             emptied = instead == expertcache::noKey;
        const std::size_t      slot = resident.at(held), other = emptied ? none : resident.at(instead);
        const auto             idle = [&](std::size_t s) { return slots[s].state == State::ready && slots[s].pins == 0; };
        if (slot == none || !idle(slot) || (other != none && !idle(other)) || (!emptied && extents[held].bytes != extents[instead].bytes) || !(given && exact)) throw std::runtime_error("an expert of the arena cannot be exchanged");
        if (emptied) return discard(slots[slot]);
        if (other != none) discard(slots[other]);
        resident[held]     = none;
        resident[instead]  = slot;
        slots[slot].expert = instead;
        readable[held]     = expertcache::noKey;
        readable[instead]  = static_cast<std::uint32_t>(slot);
    }
    /// False when a file system refused direct reads: the reads then go through the page cache.
    bool direct() const {
        const std::scoped_lock lock(mutex);
        return !buffered;
    }
    Traffic traffic() const {
        const std::scoped_lock lock(mutex);
        Traffic                out = totals;
        if (inFlight > 0) out.seconds += elapsed(busySince);
        return out;
    }

    /// The reads made to keep the drive awake since the store was opened; they are not part of traffic().
    std::uint64_t wakeReads() const {
        const std::scoped_lock lock(mutex);
        return wakes;
    }

    /// Experts held in memory until the batch goes; those that were not there are being read.
    class Batch {
    public:
        Batch() = default;
        Batch(Batch&& other) noexcept : store(std::exchange(other.store, nullptr)), held(std::move(other.held)) {}
        Batch& operator=(Batch&& other) noexcept {
            if (this != &other) {
                release();
                store = std::exchange(other.store, nullptr);
                held  = std::move(other.held);
            }
            return *this;
        }
        ~Batch() { release(); }
        /// The bytes of the i-th expert asked for, once its read is over; null when it failed. It does not throw: the
        /// threads that wait here are those of the kernels, which an exception would end.
        const std::uint8_t* wait(std::size_t i) const { return store->wait(held.at(i)); }

        /// Waits for the reads of all of them; whether none failed.
        bool drained() const {
            bool whole = true;
            for (std::size_t i = 0; i < held.size(); ++i) whole = wait(i) != nullptr && whole;
            return whole;
        }

    private:
        friend class Store;
        void release() {
            if (store != nullptr) store->release(held);
            store = nullptr;
        }
        Store*                   store = nullptr;
        std::vector<std::size_t> held;   // slots
    };

    /// Gives up every expert held, so that the next requests read them again. Only while no batch is held.
    void clear() {
        const std::scoped_lock lock(mutex);
        for (auto& slot : slots) {
            if (slot.pins != 0 || slot.state == State::reading) continue;
            if (slot.expert != noExpert) resident[slot.expert] = none, readable[slot.expert] = expertcache::noKey;
            slot.expert = noExpert;
            slot.state  = State::empty;
        }
        used = 0;
        random.restart();
    }

    /// Asks for distinct experts, at most capacity() of them together with those of the batches still held. It waits for a slot while reads that
    /// nobody holds any more fill the arena. `ahead`: nobody waits for them yet, so
    /// that the reads of the other requests go first, those of the same experts included.
    Batch request(std::span<const std::uint32_t> experts, const Heat& heat, bool ahead = false) {
        Batch batch;
        batch.store = this;
        std::unique_lock lock(mutex);
        lastRequest = std::chrono::steady_clock::now();
        keeping.notify_one();
        // Those already there are pinned first, so that they are not given up for the others.
        std::vector<std::size_t> missing, again;
        batch.held.assign(experts.size(), none);
        for (std::size_t i = 0; i < experts.size(); ++i) {
            const std::size_t slot = resident.at(experts[i]);
            if (slot == none) missing.push_back(i);
            else {
                ++slots[slot].pins;
                batch.held[i] = slot;
                if (slots[slot].state == State::reading) {
                    ++totals.joined;
                    if (!ahead && std::exchange(slots[slot].ahead, false)) route->hasten(slots[slot].ticket);
                }
                else if (slots[slot].state == State::failed) again.push_back(slot);   // held by another batch: read anew
            }
        }
        std::vector<Read> read;
        for (const auto i : missing) {
            const std::uint32_t expert = experts[i];
            std::size_t         chosen = none;
            bool                taken  = false;
            while ((chosen = resident[expert]) == none) {   // else the same expert asked twice, or by another thread during the wait below
                chosen = freeSlot(heat);
                taken  = chosen != none;
                if (taken) break;
                // Reads whose batch has gone, such as wrong guesses, still hold their slots until they end.
                if (std::ranges::none_of(slots, [](const Slot& slot) { return slot.pins == 0 && slot.state == State::reading; })) {
                    lock.unlock();
                    throw std::runtime_error("the expert arena is too small for this batch");   // the batch releases what it holds
                }
                done.wait(lock);
            }
            if (!taken && slots[chosen].state == State::failed) again.push_back(chosen);
            if (taken) {
                Slot& slot = slots[chosen];
                read.push_back({expert, static_cast<std::uint32_t>(chosen), slot.expert});
                if (slot.expert != noExpert) resident[slot.expert] = none, readable[slot.expert] = expertcache::noKey;
                slot.expert      = expert;
                resident[expert] = chosen;
            }
            // Pinned before the read is asked: one that is refused at once must stay with this batch.
            ++slots[chosen].pins;
            batch.held[i] = chosen;
            if (taken) start(chosen, ahead);
        }
        for (const auto index : again)
            if (slots[index].state == State::failed) start(index, ahead);
        if (observer) observer(experts, read);
        return batch;
    }

private:
    enum class State { empty, reading, ready, failed };
    struct Slot {
        io::AlignedBuffer memory;         // none when the memory was given
        std::uint8_t*     at     = nullptr;
        std::uint32_t     expert = UINT32_MAX;
        State             state  = State::empty;
        unsigned          pins   = 0;
        std::uint64_t     ticket = 0;   // of the read in flight
        bool              ahead  = false;   // whether nobody waits for that read yet
    };
    static constexpr std::size_t   none     = SIZE_MAX;
    static constexpr std::uint32_t noExpert = UINT32_MAX;

    /// The aligned range of the file that covers an expert; every extent of an open store has one (checked when it opens).
    static std::optional<layout::Window> windowOf(const Extent& e) { return layout::window(e.offset, e.bytes, io::directAlignment); }
    static double elapsed(std::chrono::steady_clock::time_point since) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count(); }

    /// The whole arena is allocated, and written once before the first read when it is memory of the process: the page faults of a buffer met for the
    /// first time by a direct read would halve its throughput. Given memory is filled by copies of the readers, which meet its pages as they go:
    /// writing 43 GB of it from every thread took five seconds, waiting for one another in the kernel.
    void prepare(const Memory& give) {
        const auto blocks = give ? give(exact ? expertBytes : slotBytes, slots.size()) : std::vector<std::uint8_t*>{};
        given             = !blocks.empty() && blocks.size() == slots.size();
        for (std::size_t s = 0; s < slots.size(); ++s) {
            if (!given) slots[s].memory = io::allocateAligned(slotBytes);
            slots[s].at = given ? blocks[s] : slots[s].memory.get();
            if (slots[s].at == nullptr) throw std::runtime_error("not enough memory for the expert arena");
        }
        if (given && exact) return;   // another route may read straight into it
        const std::size_t        parts = std::min<std::size_t>(slots.size(), std::max(1U, std::thread::hardware_concurrency()));
        std::vector<std::thread> touching;
        for (std::size_t part = 0; part < parts; ++part)
            touching.emplace_back([this, part, parts] {
                for (std::size_t s = part; s < slots.size(); s += parts) std::memset(slots[s].at, 0, slotBytes);
            });
        for (auto& t : touching) t.join();
    }

    /// A slot never used, else the least worthy of a few drawn at random among those nothing holds. `mutex` held.
    std::size_t freeSlot(const Heat& heat) {
        const auto idle = [&](std::size_t s) { return slots[s].pins == 0 && slots[s].state != State::reading; };
        while (used < slots.size())
            if (const std::size_t s = used++; idle(s)) return s;   // clear() starts over, and leaves those being read or held as they are
        return expertcache::leastWorthy(
            random, slots.size(), idle,
            [&](std::size_t s) -> std::uint64_t { return slots[s].expert == noExpert || !heat ? 0 : heat(slots[s].expert); });
    }

    const std::uint8_t* bytesOf(const Slot& slot) const { return given && exact ? slot.at : slot.at + windowOf(extents[slot.expert])->prefix; }

    const std::uint8_t* wait(std::size_t index) {
        std::unique_lock lock(mutex);
        Slot&            slot = slots.at(index);
        done.wait(lock, [&] { return slot.state != State::reading; });
        if (slot.state != State::ready) return nullptr;
        return bytesOf(slot);
    }

    void release(const std::vector<std::size_t>& held) {
        const std::scoped_lock lock(mutex);
        for (const auto index : held) {
            if (index == none) continue;
            Slot& slot = slots[index];
            if (--slot.pins == 0 && slot.state == State::failed) discard(slot);   // the next request reads it again
        }
    }

    /// `mutex` held.
    void discard(Slot& slot) {
        resident[slot.expert] = none;
        readable[slot.expert] = expertcache::noKey;
        slot.expert           = noExpert;
        slot.state            = State::empty;
    }

    /// Asks the route for the expert of a slot. `mutex` held.
    void start(std::size_t index, bool ahead) {
        Slot&         slot   = slots[index];
        const Extent& extent = extents[slot.expert];
        slot.state           = State::reading;
        slot.ahead           = ahead;
        readable[slot.expert] = expertcache::noKey;
        slot.ticket          = (++submitted << 32) | index;
        if (inFlight++ == 0) busySince = std::chrono::steady_clock::now();
        try {
            const auto window = *windowOf(extent);
            route->submit({slot.ticket, extent.shard, window.offset, static_cast<std::size_t>(window.length),
                           static_cast<std::size_t>(window.needed), slot.at, given && exact ? static_cast<std::size_t>(window.prefix) : 0, ahead});
        }
        catch (...) {   // the batch gets a failed expert, like after a read error
            settle(index, -1, false);
            done.notify_all();   // a waiter of the read this one retries may still be asleep
        }
    }

    /// The end of the read of a slot. `mutex` held.
    void settle(std::size_t index, std::int64_t bytes, bool cached) {
        Slot&      slot  = slots[index];
        const bool whole = bytes >= 0 && windowOf(extents[slot.expert])->covered(static_cast<std::uint64_t>(bytes));
        slot.state       = whole ? State::ready : State::failed;
        if (whole) readable[slot.expert] = static_cast<std::uint32_t>(index);
        buffered             = buffered || cached;
        if (bytes > 0) {
            ++totals.reads;
            totals.bytes += static_cast<std::uint64_t>(bytes);
        }
        if (!whole) ++totals.failed;
        // Every batch that asked has gone: nobody would give the slot up later.
        if (!whole && slot.pins == 0) discard(slot);
        if (--inFlight == 0) totals.seconds += elapsed(busySince);
    }

    /// Called by the route.
    void complete(const reads::Completion& completion) {
        {
            const std::scoped_lock lock(mutex);
            const auto             index = static_cast<std::size_t>(completion.ticket & UINT32_MAX);
            // A completion that is not of the read in flight must not publish the slot.
            if (index >= slots.size() || slots[index].state != State::reading || slots[index].ticket != completion.ticket) return;
            settle(index, completion.bytes, completion.cached);
        }
        done.notify_all();
    }

    /// A drive left alone for a few milliseconds saves power, and its next read pays for the waking: on the machine of ADR
    /// 0027, two expert reads take 3 ms after 5 ms of rest instead of 1.3. While experts are asked for, a read of one block every
    /// 2 ms keeps it from resting. A device too slow to serve one in that time (a disk that spins) is left alone.
    void keepAwake() {
        constexpr auto period = std::chrono::milliseconds(2), span = std::chrono::milliseconds(500);
        constexpr int  trial = 8;
        std::vector<std::unique_ptr<io::DirectFile>> files(paths.size());
        const auto   block = io::allocateAligned(io::directAlignment);
        std::mt19937 choose{131};
        double       fastest = 1;
        int          tried   = 0;
        if (!block) return;
        std::unique_lock lock(mutex);
        const auto       asked = [&] { return std::chrono::steady_clock::now() - lastRequest < span; };
        while (!stopping) {
            if (!asked()) {
                keeping.wait(lock, [&] { return stopping || asked(); });
                continue;
            }
            if (inFlight == 0 && !buffered) {   // none is started while an expert is being read
                const Extent extent = extents[choose() % extents.size()];
                lock.unlock();
                auto& file = files[extent.shard];
                if (!file) file = std::make_unique<io::DirectFile>(paths[extent.shard]);
                const auto since = std::chrono::steady_clock::now();
                const bool read  = file->valid() && file->direct && file->read(block.get(), io::directAlignment, windowOf(extent)->offset) > 0;
                fastest          = std::min(fastest, elapsed(since));
                lock.lock();
                if (!read || (++tried == trial && fastest > std::chrono::duration<double>(period).count())) return;
                ++wakes;
            }
            keeping.wait_for(lock, period, [&] { return stopping; });
        }
    }

    std::vector<std::string> paths;
    std::vector<Extent>      extents;
    std::size_t              slotBytes = 0, expertBytes = 0;   // of the largest window, and of the largest expert
    bool                     given     = false;
    bool                     exact     = false;   // slots that are given hold an expert from their first byte

    mutable std::mutex                    mutex;   // guards what follows
    std::condition_variable               done, keeping;
    std::chrono::steady_clock::time_point lastRequest;
    std::uint64_t                         wakes = 0;
    std::vector<Slot>                     slots;
    std::vector<std::uint32_t>            readable;   // expert -> slot, once its read is over: what locate() gives
    std::vector<std::size_t>              resident;   // expert -> slot
    std::size_t                           used = 0, inFlight = 0;
    std::uint64_t                         submitted = 0;
    std::chrono::steady_clock::time_point busySince;
    Traffic                               totals;
    bool                                  buffered = false, stopping = false;
    expertcache::Draws                    random{97};
    Observer                              observer;
    std::unique_ptr<reads::Backend>       route;
    std::thread                           waking;
};

}   // namespace lm::experts
