// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the slots and of the state of a session on two simulated devices ending out of order: nothing incomplete published, no slot in use overwritten, nothing of a cancelled request left.
// Thread: main thread | Alloc: heap
// LLM: No device: see SimulatedDevice.hpp

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "SimulatedDevice.hpp"

import lm.execution;
import lm.segment;
import lm.session;

using namespace webfront::bdd;
namespace execution = lm::execution;
namespace session   = lm::session;

namespace {

using simulated::Device;

session::Work on(Device& d) { return {&d.scheduler, d.submit(0)}; }
void          end(const session::Work& w, Device& d) { d.driver.end(w.ticket); }

/// A part of a state on one device: records where it was asked to go back to.
struct Part final : session::Owner {
    explicit Part(Device& d) : device(d) {}
    execution::Result<session::Work> restore(std::uint64_t position) override {
        const auto ticket = device.trySubmit(0);
        if (!ticket) return std::unexpected(ticket.error());
        asked.push_back(position);
        last = {&device.scheduler, *ticket};
        return last;
    }
    Device&                    device;
    std::vector<std::uint64_t> asked;
    session::Work              last;
};

/// Two devices, each with a part of the state.
struct Pair {
    Device         a{1}, b{1};
    Part           left{a}, right{b};
    session::State state{{&left, &right}};
};

bool pending(const execution::Result<execution::Status>& s) { return s && *s == execution::Status::pending; }
bool complete(const execution::Result<execution::Status>& s) { return s && *s == execution::Status::complete; }

const Scenario publication{"A position is published only once every owner has finished, whatever ends first", [] {
    given("a proposal computed on two devices, all of it accepted", [] {
        then("the first end publishes nothing", [] {
            Pair p;
            const auto request = *p.state.open();
            const auto a = on(p.a), b = on(p.b);
            expect(p.state.propose(request, 3, {a, b}).has_value() && p.state.accept(request, 3).has_value(), "proposed and accepted");
            end(b, p.b);
            expect(pending(p.state.settle()) && p.state.position() == 0, "one device still runs");
            expect(p.state.open() == std::unexpected(session::Fault::busy), "no other request meanwhile");
            end(a, p.a);
            expect(complete(p.state.settle()) && p.state.position() == 3, "published");
            expect(p.left.asked.empty() && p.right.asked.empty(), "nothing to restore");
        });
    });
    given("a speculative proposal partly refused", [] {
        then("every owner goes back before the accepted length is published", [] {
            Pair p;
            const auto request = *p.state.open();
            expect(p.state.propose(request, 4, {on(p.a)}).has_value() && p.state.accept(request, 1).has_value(), "one of four kept");
            expect(p.state.wait().has_value(), "driven to the end");
            expect(p.state.position() == 1 && p.left.asked == std::vector<std::uint64_t>{1} && p.right.asked == std::vector<std::uint64_t>{1}, "both restored to one token");
            expect(p.state.propose(request, 2, {on(p.a)}).has_value(), "the request goes on");
            expect(p.state.accept(request, 3) == std::unexpected(session::Fault::tooMany), "not more than proposed");
        });
    });
}};

const Scenario cancelled{"A cancelled request leaves nothing to the next one", [] {
    given("a proposal still running", [] {
        then("the state goes back once it ends, and only then does another request open", [] {
            Pair p;
            const auto request = *p.state.open();
            const auto a       = on(p.a);
            expect(p.state.propose(request, 2, {a}).has_value(), "proposed");
            p.state.cancel(request);
            expect(p.state.accept(request, 2) == std::unexpected(session::Fault::notTheRequest), "a cancelled request accepts nothing");
            expect(pending(p.state.settle()) && p.left.asked.empty(), "drained before anything is restored");
            expect(p.state.open() == std::unexpected(session::Fault::busy), "the next request waits");
            end(a, p.a);
            expect(pending(p.state.settle()) && p.left.asked == std::vector<std::uint64_t>{0}, "restoring");
            end(p.left.last, p.a);
            expect(pending(p.state.settle()), "the other owner still restores");
            end(p.right.last, p.b);
            expect(complete(p.state.settle()) && p.state.position() == 0, "back");
            const auto next = p.state.open();
            expect(next.has_value() && p.state.propose(request, 1, {}) == std::unexpected(session::Fault::notTheRequest), "the old request is no longer heard");
        });
    });
}};

const Scenario cancelledLate{"A request cancelled while it keeps part of its proposal publishes none of it", [] {
    given("a partly accepted proposal being restored", [] {
        then("the owners go back once more, to the published position", [] {
            Pair p;
            const auto request = *p.state.open();
            const auto a       = on(p.a);
            expect(p.state.propose(request, 4, {a}).has_value() && p.state.accept(request, 2).has_value(), "two of four kept");
            end(a, p.a);
            expect(pending(p.state.settle()) && p.left.asked == std::vector<std::uint64_t>{2}, "restoring to two");
            p.state.cancel(request);
            expect(p.state.wait().has_value(), "driven to the end");
            expect(p.state.position() == 0 && p.left.asked == std::vector<std::uint64_t>{2, 0} && p.right.asked == std::vector<std::uint64_t>{2, 0}, "nothing of the proposal is left");
        });
    });
}};

const Scenario failed{"Work that fails restores the state, a restoration that fails breaks it", [] {
    given("a device lost under a proposal", [] {
        then("nothing is restored next to work that may still run: the state is broken until rebuilt", [] {
            Pair p;
            const auto request = *p.state.open();
            const auto a = on(p.a), b = on(p.b);
            expect(p.state.propose(request, 2, {a, b}).has_value() && p.state.accept(request, 2).has_value(), "proposed");
            p.b.scheduler.lost("unplugged");
            end(a, p.a);
            expect(!p.state.wait() && p.state.isBroken() && p.state.position() == 0, "nothing published");
            expect(p.left.asked.empty() && p.right.asked.empty(), "no restoration started");
            expect(p.state.open() == std::unexpected(session::Fault::broken), "refused");
            p.b.scheduler.reopen();
            p.state.drain();
            expect(p.state.reset(0), "nothing runs");
            expect(p.state.open().has_value(), "usable once rebuilt");
        });
    });
    given("a submission that fails", [] {
        then("the request ends with that error and the state is the published one", [] {
            Pair p;
            const auto request = *p.state.open();
            p.a.driver.refuseNext = execution::Error{execution::Fault::executionFailed, "second command refused", true};
            const auto a          = on(p.a);
            expect(p.state.propose(request, 2, {a}).has_value() && p.state.accept(request, 2).has_value(), "proposed");
            end(a, p.a);
            const auto told = p.state.wait();
            expect(!told && told.error().fault == execution::Fault::executionFailed, "the failure is told");
            expect(p.state.position() == 0 && !p.state.isBroken() && p.left.asked == std::vector<std::uint64_t>{0}, "restored");
            expect(p.state.open().has_value(), "the next request starts clean");
        });
    });
}};

const Scenario drained{"A broken state is told only once every restoration started has ended", [] {
    given("a proposal partly accepted on two devices, one of which cannot restore", [] {
        then("the restoration of the other is waited for first", [] {
            Pair p;
            const auto request = *p.state.open();
            const auto a = on(p.a);
            expect(p.state.propose(request, 2, {a}).has_value() && p.state.accept(request, 1).has_value(), "one of two kept");
            end(a, p.a);
            p.b.driver.refuseNext = execution::Error{execution::Fault::executionFailed, "no restore", false};
            expect(pending(p.state.settle()) && pending(p.state.settle()) && !p.state.isBroken(), "the first restoration still runs");
            expect(p.left.asked == std::vector<std::uint64_t>{1} && p.right.asked.empty(), "the other never started");
            end(p.left.last, p.a);
            expect(!p.state.settle() && p.state.isBroken(), "then broken");
        });
    });
    given("work still running when a rebuild is asked for", [] {
        then("the state is reset only once it has been drained", [] {
            Pair p;
            const auto request = *p.state.open();
            const auto a       = on(p.a);
            expect(p.state.propose(request, 1, {a}).has_value(), "proposed");
            expect(!p.state.reset(0) && p.state.open() == std::unexpected(session::Fault::busy), "refused while it runs");
            p.state.drain();
            expect(p.state.reset(0) && p.state.open().has_value(), "then reset");
        });
    });
    given("work launched on a device that is then lost", [] {
        then("its slot is kept and the session cannot be reset until that scheduler is reopened", [] {
            Pair           p;
            session::Slots cache(1);
            const auto     request = *p.state.open();
            const auto     a       = on(p.a);
            const auto     held    = *cache.claim(0);
            expect(cache.filling(held, a).has_value() && p.state.propose(request, 1, {a}).has_value(), "in flight");
            p.a.scheduler.lost("unplugged");
            (void)p.state.settle();
            expect(cache.busy(0) && cache.claim(0) == std::unexpected(session::SlotFault::inFlight), "kept");
            p.state.drain();
            expect(!p.state.reset(0), "it may still run");
            p.a.scheduler.reopen();
            expect(!cache.busy(0) && p.state.reset(0), "its context is gone");
        });
    });
    given("a driver that does not report what it is waited for", [] {
        then("waiting on the session fails instead of looping", [] {
            Pair p;
            const auto request = *p.state.open();
            expect(p.state.propose(request, 1, {on(p.a)}).has_value() && p.state.accept(request, 1).has_value(), "accepted");
            p.a.driver.deaf = true;
            expect(!p.state.wait() && p.state.position() == 0, "the failure is returned");
            p.a.driver.deaf = false;
        });
    });
    given("a proposal not decided yet", [] {
        then("it is pending while its work runs, and waiting ends it", [] {
            Pair p;
            const auto request = *p.state.open();
            const auto a       = on(p.a);
            expect(p.state.propose(request, 1, {a}).has_value() && pending(p.state.settle()), "running");
            expect(p.state.wait().has_value() && p.state.position() == 0, "over, nothing published");
            expect(p.state.accept(request, 1).has_value() && p.state.wait().has_value() && p.state.position() == 1, "then decided");
        });
    });
}};

const Scenario slots{"A slot is not given away while work reads or fills it", [] {
    given("a slot claimed, being filled and then read", [] {
        then("it is claimed again only when both are over, and the old handle is then stale", [] {
            Device        d{3};
            session::Slots slots(2);
            const auto    held = *slots.claim(0);
            expect(slots.read(held, {}) == std::unexpected(session::SlotFault::unfilled), "not filled yet");
            const session::Work fill{&d.scheduler, d.submit(0)};
            expect(slots.filling(held, fill).has_value() && slots.claim(0) == std::unexpected(session::SlotFault::inFlight), "being filled");
            const session::Work reader{&d.scheduler, d.submit(1, {fill.ticket})};
            const auto          follow = slots.read(held, reader);
            expect(follow.has_value() && follow->ticket == fill.ticket, "the reader follows the filling");
            d.driver.end(fill.ticket);
            expect(slots.claim(0) == std::unexpected(session::SlotFault::inFlight), "being read");
            (void)d.scheduler.poll(reader.ticket);
            d.driver.end(reader.ticket);
            const auto again = slots.claim(0);
            expect(again.has_value() && slots.read(held, reader) == std::unexpected(session::SlotFault::stale), "a new generation");
            expect(slots.claim(5) == std::unexpected(session::SlotFault::unknown), "no such slot");
        });
        then("a slot whose filling failed cannot be read", [] {
            Device         d{1};
            session::Slots slots(1);
            const auto     held = *slots.claim(0);
            const session::Work fill{&d.scheduler, d.submit(0)};
            expect(slots.filling(held, fill).has_value(), "filling");
            d.scheduler.lost("unplugged");
            expect(slots.read(held, {}) == std::unexpected(session::SlotFault::unfilled), "what it holds is not to be trusted");
        });
    });
}};

}   // namespace
