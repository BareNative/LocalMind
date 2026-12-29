// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the tickets of a device with simulated queues: order, retention, cancellation, partial submission, unload and loss.
// Thread: main thread | Alloc: heap
// LLM: No device: the simulated driver ends the work when a scenario, or a wait, says so

#include <cstdint>
#include <expected>
#include <memory>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "SimulatedDevice.hpp"

import lm.execution;
import lm.segment;

using namespace webfront::bdd;
namespace execution = lm::execution;
namespace segment   = lm::segment;

namespace {

using simulated::Device;
using Starts = std::vector<std::uint64_t>;

bool fails(const execution::Result<execution::Status>& state, execution::Fault fault) { return !state && state.error().fault == fault; }
template <class T>
bool refused(const execution::Result<T>& result, execution::Fault fault) {
    return !result && result.error().fault == fault;
}

const Scenario outOfOrder{"Queues end out of order and each starts its work only once what it follows is over", [] {
    given("two queues, a submission of the second following one of the first", [] {
        then("the follower waits, the free work of another queue does not", [] {
            Device d(3);
            const auto first  = d.submit(0);
            const auto after  = d.submit(1, {first});
            const auto free   = d.submit(2);
            expect(d.driver.launched.size() == 2 && d.driver.running(first) && d.driver.running(free), "the follower is held");
            d.driver.end(free);
            expect(*d.scheduler.poll(free) == execution::Status::complete && *d.scheduler.poll(after) == execution::Status::pending, "a later queue may end first");
            d.driver.end(first);
            expect(*d.scheduler.poll(first) == execution::Status::complete && d.driver.running(after), "the follower starts");
            expect(d.scheduler.wait(after).has_value(), "waiting ends it");
        });
        then("waiting on held work drives what it waits for", [] {
            Device d(2);
            const auto a = d.submit(0);
            const auto b = d.submit(0, {});
            const auto c = d.submit(1, {b});
            expect(d.scheduler.wait(c).has_value(), "the chain is driven to its end");
            expect(*d.scheduler.poll(b) == execution::Status::complete, "what it follows ended");
            expect(*d.scheduler.poll(a) == execution::Status::pending, "nothing else was waited for");
        });
    });
}};

const Scenario reentrant{"A driver may report earlier work while it launches more", [] {
    given("a driver that runs one submission at a time", [] {
        then("each launch ends the one before and every ticket completes", [] {
            Device d(1);
            d.driver.oneAtATime = true;
            std::vector<execution::Ticket> tickets;
            for (int i = 0; i < 40; ++i) tickets.push_back(d.submit(0));
            expect(d.scheduler.inFlight() == 1 && d.scheduler.allocated() == 64, "only the last one is left");
            expect(d.scheduler.wait(tickets.back()).has_value(), "and it ends");
            for (const auto& ticket : tickets) expect(*d.scheduler.poll(ticket) == execution::Status::complete, "complete");
        });
    });
}};

const Scenario retention{"What a submission touches is kept until the device is over with it", [] {
    given("work whose caller drops its buffers and its ticket at once", [] {
        then("the memory stays charged until the end is reported", [] {
            Device d(1);
            const auto ticket = d.submit(0);
            expect(d.scheduler.allocated() == 64, "the caller's handles are gone, the work holds them");
            d.driver.end(ticket);
            (void)d.scheduler.poll(ticket);
            expect(d.scheduler.allocated() == 0, "released when over");
        });
        then("a stopped wait returns without releasing anything", [] {
            Device d(1);
            const auto       ticket = d.submit(0);
            std::stop_source stop;
            stop.request_stop();
            expect(refused(d.scheduler.wait(ticket, stop.get_token()), execution::Fault::cancelled), "the waiter gives up");
            expect(d.scheduler.allocated() == 64 && d.driver.running(ticket), "the work goes on");
        });
    });
}};

const Scenario ownObjects{"A binding gives the driver the allocation it made", [] {
    given("an allocation bound to a submission", [] {
        then("the driver finds its own object in it", [] {
            Device d(1);
            const auto memory = *d.scheduler.allocate(64);
            expect(dynamic_cast<simulated::Memory*>(memory.get()) != nullptr, "the driver's type is kept");
            expect(d.scheduler.submit(0, d.executable(), {{0, memory, 0}}).has_value() && d.driver.boundBytes == std::vector<std::uint64_t>{64}, "and reached from launch()");
        });
    });
}};

const Scenario budget{"A reservation beyond the budget or the device is refused and leaves nothing", [] {
    given("a budget of 100 bytes", [] {
        then("the second half that does not fit is refused, then accepted once the first is gone", [] {
            Device d(1, 100);
            auto first = d.scheduler.allocate(64);
            expect(first.has_value() && refused(d.scheduler.allocate(64), execution::Fault::outOfBudget), "over the budget");
            first = d.scheduler.allocate(0);
            expect(d.scheduler.allocate(100).has_value(), "the bytes came back");
        });
        then("a device with no memory left says so", [] {
            Device d(1);
            d.driver.memoryLeft = 0;
            expect(refused(d.scheduler.allocate(8), execution::Fault::outOfBudget) && d.scheduler.allocated() == 0, "nothing is charged");
        });
    });
}};

const Scenario bindings{"A submission is refused before launch when its bindings do not hold its buffers", [] {
    given("a segment with a session buffer", [] {
        then("a missing, short or doubled binding is refused", [] {
            Device d(1);
            const auto exe    = d.executable();
            const auto memory = *d.scheduler.allocate(64);
            expect(refused(d.scheduler.submit(0, exe, {}), execution::Fault::invalidView), "not bound");
            expect(refused(d.scheduler.submit(0, exe, {{0, memory, 8}}), execution::Fault::invalidView), "past the end of the allocation");
            expect(refused(d.scheduler.submit(0, exe, {{0, memory, 0}, {0, memory, 0}}), execution::Fault::invalidView), "twice");
            expect(d.driver.launched.empty(), "nothing was launched");
        });
        then("memory of another scheduler or of an earlier context is refused", [] {
            Device d(1), other(1);
            const auto foreign = *other.scheduler.allocate(64);
            expect(refused(d.scheduler.submit(0, d.executable(), {{0, foreign, 0}}), execution::Fault::invalidView), "of another device");
            const auto stale = *d.scheduler.allocate(64);
            d.scheduler.lost("unplugged");
            d.scheduler.reopen();
            expect(refused(d.scheduler.submit(0, d.executable(), {{0, stale, 0}}), execution::Fault::invalidView), "of before the loss");
            expect(d.driver.launched.empty(), "nothing was launched");
        });
        then("an executable of another device or of an earlier context is refused", [] {
            Device d(1), other(1);
            const auto foreign = other.executable();
            expect(refused(d.scheduler.submit(0, foreign, {{0, *d.scheduler.allocate(64), 0}}), execution::Fault::unsupported), "of another device");
            const auto stale = d.executable();
            d.scheduler.lost("unplugged");
            expect(refused(d.scheduler.allocate(64), execution::Fault::deviceLost), "a closed device allocates nothing");
            d.scheduler.reopen();
            expect(refused(d.scheduler.submit(0, stale, {{0, *d.scheduler.allocate(64), 0}}), execution::Fault::unsupported), "of before the loss");
            expect(d.driver.launched.empty(), "nothing was launched");
        });
        then("a segment with a hazard of its own is refused at preparation", [] {
            Device d(1);
            segment::Segment bad{{{"state", 16, segment::Lifetime::session}}, {{"copy", {{0, 0, 8}}, {{0, 4, 12}}}}};
            expect(refused(d.scheduler.prepare(std::move(bad)), execution::Fault::invalidView), "refused before the driver sees it");
        });
        then("a ticket nobody issued is unknown", [] {
            Device d(1);
            expect(fails(d.scheduler.poll({0, 0, 0, 3}), execution::Fault::unknownTicket), "no such ticket");
        });
    });
}};

const Scenario partial{"A launch that fails releases what never ran and keeps what partly did", [] {
    given("a driver that refuses before starting", [] {
        then("the submission is the failure and leaves no ticket", [] {
            Device d(1);
            d.driver.refuseNext = execution::Error{execution::Fault::executionFailed, "no queue", false};
            expect(refused(d.trySubmit(0), execution::Fault::executionFailed), "refused");
            expect(d.scheduler.allocated() == 0 && d.scheduler.inFlight() == 0, "nothing kept");
            expect(d.submit(0).value == 1, "the value was not used");
        });
    });
    given("a driver that fails after part of the work started", [] {
        then("the ticket fails but its memory is held until drained", [] {
            Device d(2);
            d.driver.refuseNext = execution::Error{execution::Fault::executionFailed, "second command refused", true};
            const auto ticket   = d.submit(0);
            expect(d.scheduler.allocated() == 64, "kept while part may run");
            const auto follower = d.trySubmit(1, {ticket});
            d.driver.end(ticket);
            expect(fails(d.scheduler.poll(ticket), execution::Fault::executionFailed) && d.scheduler.allocated() == 0, "failed, then released");
            expect(!follower || fails(d.scheduler.poll(*follower), execution::Fault::executionFailed), "what follows never runs");
            expect(d.driver.launched.size() == 1, "one launch only");
        });
    });
}};

const Scenario cancellation{"A cancelled request is drained and nothing that follows it runs", [] {
    given("running work, work behind it on another queue and unrelated work", [] {
        then("cancelling the first drops its followers and keeps it until it ends", [] {
            Device d(3);
            const auto running  = d.submit(0);
            const auto follower = d.submit(1, {running});
            const auto last     = d.submit(2, {follower});
            d.scheduler.cancel(running);
            expect(*d.scheduler.poll(running) == execution::Status::pending && d.scheduler.allocated() == 64, "still on the device");
            expect(fails(d.scheduler.poll(follower), execution::Fault::cancelled) && fails(d.scheduler.poll(last), execution::Fault::cancelled), "dropped before launch");
            d.driver.end(running);
            expect(fails(d.scheduler.poll(running), execution::Fault::cancelled) && d.scheduler.allocated() == 0, "cancelled and released");
            expect(d.driver.launched.size() == 1, "nothing else ran");
            expect(refused(d.trySubmit(1, {running}), execution::Fault::cancelled), "nor can anything follow it later");
        });
    });
}};

const Scenario unload{"Unloading drains what runs and drops what has not started", [] {
    given("running and held work", [] {
        then("after the drain nothing is in flight and submissions are refused until reopened", [] {
            Device d(2);
            const auto running = d.submit(0);
            const auto held    = d.submit(1, {running});
            d.scheduler.drain();
            expect(d.scheduler.inFlight() == 0 && d.scheduler.allocated() == 0, "drained");
            expect(*d.scheduler.poll(running) == execution::Status::complete && fails(d.scheduler.poll(held), execution::Fault::cancelled), "one ran, one did not");
            expect(refused(d.trySubmit(0), execution::Fault::deviceLost), "closed");
            d.scheduler.reopen();
            const auto next = d.submit(0);
            expect(next.epoch == 1 && next.value == 1, "a new epoch");
            expect(fails(d.scheduler.poll(held), execution::Fault::cancelled) && *d.scheduler.poll(running) == execution::Status::complete, "old tickets keep their fate");
        });
    });
}};

const Scenario loss{"A lost device fails what was not over and isolates what it touched", [] {
    given("one ticket over, one running, one held", [] {
        then("the loss is told to each ticket not over, and stale generations are refused", [] {
            Device d(2);
            const auto done = d.submit(0);
            d.driver.end(done);
            const auto running = d.submit(0);
            const auto held    = d.submit(1, {running});
            d.scheduler.lost("unplugged");
            expect(*d.scheduler.poll(done) == execution::Status::complete, "what was over stays so");
            expect(fails(d.scheduler.poll(running), execution::Fault::deviceLost) && fails(d.scheduler.poll(held), execution::Fault::deviceLost), "the rest failed");
            expect(d.scheduler.allocated() == 64, "what the device may still write is not released");
            d.driver.end(running);   // too late: ignored
            d.scheduler.reopen();
            expect(fails(d.scheduler.poll(running), execution::Fault::deviceLost), "still failed in the new epoch");
            expect(refused(d.trySubmit(0, {held}), execution::Fault::deviceLost), "nothing follows a ticket of the lost device");
        });
        then("a driver that cannot drain is treated as a loss", [] {
            Device d(1);
            const auto ticket = d.submit(0);
            d.driver.deaf     = true;
            d.scheduler.drain();
            expect(fails(d.scheduler.poll(ticket), execution::Fault::deviceLost) && d.scheduler.inFlight() == 0, "isolated");
        });
    });
}};

}   // namespace
