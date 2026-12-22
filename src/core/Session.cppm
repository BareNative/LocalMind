// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: What asynchronous work may see and overwrite: slots that carry a generation and the tickets using them, and the state of a session, published only once every device that holds part of it has finished.
// Thread: single (the thread of the schedulers) | Alloc: heap
// LLM: A position is published by settle() alone, and only when every owner is done; a request that is cancelled or fails leaves the state of the last publication (tests/SessionTests.cpp)

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <utility>
#include <vector>
export module lm.session;
import lm.execution;

export namespace lm::session {

/// A submission and the scheduler that knows it: the parts of a state may be on several devices.
struct Work {
    execution::Scheduler* on = nullptr;
    execution::Ticket     ticket;
};

// --- Slots ------------------------------------------------------------------------------------------------------------------

/// What a reader holds of a slot: it says nothing once the slot has been given to something else.
struct Held {
    std::uint32_t slot       = 0;
    std::uint64_t generation = 0;
};

enum class SlotFault { inFlight, stale, unfilled, unknown };

/// The slots of a cache that asynchronous work writes and reads (the experts in the memory of a card). Which slot to give up
/// is the policy of the cache; this says whether it may be.
class Slots {
public:
    explicit Slots(std::size_t count) : slots(count) {}
    std::size_t size() const { return slots.size(); }

    /// Gives the slot new content: what was held of it becomes stale. Refused while work that writes or reads it is not over.
    std::expected<Held, SlotFault> claim(std::uint32_t slot);
    /// The work that fills a claimed slot. Without it, the slot cannot be read.
    std::expected<void, SlotFault> filling(const Held& held, const Work& work);
    /// The work to follow before reading the slot, which `reader` will do: it keeps the slot from being claimed until over.
    /// Refused when the slot was given to something else, has not been filled or its filling failed.
    std::expected<Work, SlotFault> read(const Held& held, const Work& reader);
    /// Whether work on the slot is not over.
    bool busy(std::uint32_t slot);
    /// Forgets every slot, once nothing runs on them any more (unload, loss of the device).
    void clear();

private:
    struct Slot {
        std::uint64_t       generation = 0;
        std::optional<Work> filled;
        std::vector<Work>   readers;
    };
    std::vector<Slot> slots;
};

// --- The state of a session ------------------------------------------------------------------------------------------------

/// A part of the state of a session, on one device or on the processor: the memories and caches of some layers.
class Owner {
public:
    virtual ~Owner() = default;
    /// Starts bringing this part back to what it was after `position` tokens.
    virtual execution::Result<Work> restore(std::uint64_t position) = 0;
};

struct Request {
    std::uint64_t number = 0;
    bool          operator==(const Request&) const = default;
};

enum class Fault { busy, notTheRequest, tooMany, broken };

/// The tokens a session has seen, across the owners of its state. A request proposes tokens, then keeps some of them
/// (speculation) or is cancelled. Nothing is published, and no other request starts, before every owner has finished.
class State {
public:
    explicit State(std::vector<Owner*> owners) : owners(std::move(owners)) {}

    std::uint64_t position() const { return published; }

    /// Refused while a request is not settled, or once the state is broken (reset() rebuilds it).
    std::expected<Request, Fault> open();
    /// `tokens` tokens beyond the published position, computed by `work`. One proposal at a time.
    std::expected<void, Fault> propose(const Request& request, std::uint32_t tokens, std::vector<Work> work);
    /// The first `count` tokens of the proposal are kept; the owners go back to them when they are not all.
    std::expected<void, Fault> accept(const Request& request, std::uint32_t count);
    /// The request is abandoned: its proposal is dropped once its work has ended.
    void cancel(const Request& request);
    /// Ends the request: nothing more is proposed. Its accepted tokens stay.
    void close(const Request& request);

    /// Moves on what can without waiting: `pending` while work of the proposal, decided or not, or of a restoration runs.
    /// Once `complete` after accept(), position() holds what was accepted. An error when the work of the proposal failed (the state is then restored, and
    /// the request is over) or when a restoration failed (the state is broken).
    execution::Result<execution::Status> settle();
    /// The same, waiting.
    execution::Result<void> wait();

    bool isBroken() const { return broken; }
    /// Waits for what of the session still runs: before the owners are rebuilt, or it would write over them.
    void drain();
    /// The owners have been rebuilt from `position` tokens. Refused while work of before may run: drain() first, and after
    /// the loss of a device, reopen its scheduler.
    bool reset(std::uint64_t position);

private:
    enum class Phase { idle, open, proposed, deciding, restoring };

    execution::Result<execution::Status> poll(std::vector<Work>& work, std::optional<execution::Error>& failed);
    execution::Result<execution::Status> restore(std::uint64_t position);

    std::vector<Owner*>             owners;
    std::vector<Work>               running;
    std::vector<Work>               isolated;   // failed, but not known to have stopped: no reset() before
    std::uint64_t                   published = 0, numbers = 0, target = 0;
    std::uint32_t                   proposed = 0;
    Phase                           phase    = Phase::idle;
    std::optional<execution::Error> failure;   // of the proposal, told once its restoration is over
    std::optional<execution::Error> unrestored;   // of a restoration, told once the others have ended
    bool                            broken = false, abandoned = false, last = false;
};

}   // namespace lm::session

namespace lm::session {

namespace {
    /// Failed by the loss of the device after it was launched: it may run until the scheduler is reopened on a new context.
    bool stranded(const Work& work, const execution::Error& error) {
        return error.fault == execution::Fault::deviceLost && error.started && work.ticket.epoch == work.on->epoch();
    }
    /// Over, whatever its outcome: nothing of it runs or will.
    bool over(const Work& work) {
        const auto state = work.on->poll(work.ticket);
        return state ? *state == execution::Status::complete : !stranded(work, state.error());
    }
}   // namespace

bool Slots::busy(std::uint32_t slot) {
    Slot& s = slots.at(slot);
    std::erase_if(s.readers, over);
    return !s.readers.empty() || (s.filled && !over(*s.filled));
}

std::expected<Held, SlotFault> Slots::claim(std::uint32_t slot) {
    if (slot >= slots.size()) return std::unexpected(SlotFault::unknown);
    if (busy(slot)) return std::unexpected(SlotFault::inFlight);
    Slot& s = slots[slot];
    s.filled.reset();
    return Held{slot, ++s.generation};
}

std::expected<void, SlotFault> Slots::filling(const Held& held, const Work& work) {
    if (held.slot >= slots.size()) return std::unexpected(SlotFault::unknown);
    Slot& s = slots[held.slot];
    if (s.generation != held.generation) return std::unexpected(SlotFault::stale);
    if (s.filled) return std::unexpected(SlotFault::inFlight);
    s.filled = work;
    return {};
}

std::expected<Work, SlotFault> Slots::read(const Held& held, const Work& reader) {
    if (held.slot >= slots.size()) return std::unexpected(SlotFault::unknown);
    Slot& s = slots[held.slot];
    if (s.generation != held.generation) return std::unexpected(SlotFault::stale);
    if (!s.filled || !s.filled->on->poll(s.filled->ticket)) return std::unexpected(SlotFault::unfilled);
    s.readers.push_back(reader);
    return *s.filled;
}

void Slots::clear() {
    for (Slot& s : slots) {
        ++s.generation;
        s.filled.reset();
        s.readers.clear();
    }
}

std::expected<Request, Fault> State::open() {
    if (broken) return std::unexpected(Fault::broken);
    if (phase != Phase::idle) return std::unexpected(Fault::busy);
    phase     = Phase::open;
    abandoned = last = false;
    failure.reset();
    unrestored.reset();
    return Request{++numbers};
}

std::expected<void, Fault> State::propose(const Request& request, std::uint32_t tokens, std::vector<Work> work) {
    if (broken) return std::unexpected(Fault::broken);
    if (request.number != numbers || phase == Phase::idle || abandoned || last) return std::unexpected(Fault::notTheRequest);
    if (phase != Phase::open) return std::unexpected(Fault::busy);
    proposed = tokens;
    running  = std::move(work);
    phase    = Phase::proposed;
    return {};
}

std::expected<void, Fault> State::accept(const Request& request, std::uint32_t count) {
    if (broken) return std::unexpected(Fault::broken);
    if (request.number != numbers || phase == Phase::idle || abandoned) return std::unexpected(Fault::notTheRequest);
    if (phase != Phase::proposed) return std::unexpected(Fault::busy);
    if (count > proposed) return std::unexpected(Fault::tooMany);
    target = published + count;
    phase  = Phase::deciding;
    return {};
}

void State::cancel(const Request& request) {
    if (broken || request.number != numbers || phase == Phase::idle) return;
    abandoned = true;
    if (phase == Phase::open) phase = Phase::idle;
    else if (phase == Phase::proposed || phase == Phase::deciding) {
        for (const Work& w : running) w.on->cancel(w.ticket);
        target = published;
        phase  = Phase::deciding;
    }
    // Restoring: the restoration goes on, and settle() then goes back to the published position.
}

void State::close(const Request& request) {
    if (request.number != numbers) return;
    if (phase == Phase::open) phase = Phase::idle;
    else if (phase == Phase::proposed) cancel(request);
    else last = true;
}

execution::Result<execution::Status> State::poll(std::vector<Work>& work, std::optional<execution::Error>& failed) {
    std::optional<execution::Error> first;
    for (std::size_t i = 0; i < work.size();) {
        const auto state = work[i].on->poll(work[i].ticket);
        if (state && *state == execution::Status::pending) {
            ++i;
            continue;
        }
        if (!state) {
            if (!first) first = state.error();
            if (stranded(work[i], state.error())) isolated.push_back(work[i]);
        }
        work.erase(work.begin() + static_cast<std::ptrdiff_t>(i));
    }
    if (first && !failed) failed = std::move(first);
    return work.empty() ? execution::Status::complete : execution::Status::pending;
}

execution::Result<execution::Status> State::restore(std::uint64_t to) {
    phase = Phase::restoring;
    for (Owner* owner : owners) {
        auto work = owner->restore(to);
        if (!work) {   // those already started still write: settle() waits for them before it says so
            unrestored = work.error();
            break;
        }
        running.push_back(*work);
    }
    return execution::Status::pending;
}

execution::Result<execution::Status> State::settle() {
    if (broken) return std::unexpected(unrestored ? *unrestored : execution::Error{execution::Fault::executionFailed, "the state of the session is broken"});
    if (phase == Phase::idle || phase == Phase::open) return execution::Status::complete;
    if (phase == Phase::proposed) return *poll(running, failure);   // a failure is told once the proposal is decided

    if (phase == Phase::deciding) {
        if (*poll(running, failure) == execution::Status::pending) return execution::Status::pending;
        // Nothing may be restored next to work that may still write: the owners are to be rebuilt.
        if (!std::all_of(isolated.begin(), isolated.end(), over)) {
            unrestored = execution::Error{execution::Fault::deviceLost, "work of the session may still run on a lost device", true};
            broken     = true;
            return std::unexpected(*unrestored);
        }
        const bool cancelled = abandoned;
        // What was cancelled fails as cancelled: that is not a failure of the request.
        if (cancelled) failure.reset();
        if (failure) target = published;
        // Restored unless every token proposed is kept: the owners hold the whole proposal otherwise.
        if (cancelled || failure || target != published + proposed) {
            if (const auto started = restore(target); !started) return started;
        }
        else {
            published = target;
            phase     = last ? Phase::idle : Phase::open;
            return execution::Status::complete;
        }
    }

    // Restoring.
    if (*poll(running, unrestored) == execution::Status::pending) return execution::Status::pending;
    if (unrestored) {
        broken = true;
        return std::unexpected(*unrestored);
    }
    // Cancelled while keeping part of its proposal: that part goes too.
    if (abandoned && target != published) {
        target = published;
        return restore(target);
    }
    published = target;
    phase     = abandoned || last || failure ? Phase::idle : Phase::open;
    if (failure) {
        const auto error = *failure;
        failure.reset();
        return std::unexpected(error);
    }
    return execution::Status::complete;
}

execution::Result<void> State::wait() {
    for (;;) {
        const auto state = settle();
        if (!state) return std::unexpected(state.error());
        if (*state == execution::Status::complete) return {};
        if (running.empty()) continue;
        const Work work = running.front();
        // settle() reads the outcome; an error that leaves the work pending would only repeat.
        if (const auto ended = work.on->wait(work.ticket); !ended)
            if (const auto now = work.on->poll(work.ticket); now && *now == execution::Status::pending) return std::unexpected(ended.error());
    }
}

void State::drain() {
    for (const Work& w : running) (void)w.on->wait(w.ticket);   // its outcome no longer matters
}

bool State::reset(std::uint64_t to) {
    if (!std::all_of(running.begin(), running.end(), over) || !std::all_of(isolated.begin(), isolated.end(), over)) return false;
    running.clear();
    isolated.clear();
    failure.reset();
    unrestored.reset();
    published = to;
    phase     = Phase::idle;
    broken = abandoned = last = false;
    return true;
}

}   // namespace lm::session
