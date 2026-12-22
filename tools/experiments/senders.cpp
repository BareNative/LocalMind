// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — experiments
// Role: What a submission and its end cost with the tickets of lm.execution on a device that ends at once, and what a sender chain of stdexec costs; how each cancels.
// Thread: single | Alloc: heap
// LLM: The two are not the same service: a ticket keeps what the work touches until the device is over with it, a sender chain does not

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <stop_token>
#include <utility>
#include <vector>

#include <exec/static_thread_pool.hpp>
#include <stdexec/execution.hpp>

import lm.execution;
import lm.segment;

namespace {
    namespace execution = lm::execution;

    /// A device that ends a submission as soon as it is asked, unless it is told to hold on to them.
    struct Device final : execution::Driver {
        execution::Scheduler*          scheduler = nullptr;
        std::deque<execution::Ticket>  running;
        bool                           holds = false;
        std::shared_ptr<execution::Allocation> allocate(std::uint64_t) override { return nullptr; }
        execution::Result<std::shared_ptr<execution::Executable>> prepare(lm::segment::Segment segment, lm::segment::Order order) override {
            auto e = std::make_shared<execution::Executable>();
            e->segment = std::move(segment), e->order = std::move(order);
            return e;
        }
        execution::Result<void> launch(const execution::Ticket& ticket, const execution::Executable&, const execution::Bindings&) override {
            running.push_back(ticket);
            return {};
        }
        void report() override {
            while (!holds && !running.empty()) {
                const auto ticket = running.front();
                running.pop_front();
                scheduler->finished(ticket);
            }
        }
        void block(const execution::Ticket&, std::stop_token) override { report(); }
    };

    /// Nanoseconds per call, the best of 40 rounds of 1000.
    double each(const auto& call) {
        double fastest = 1e9;
        for (int round = 0; round < 40; ++round) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 1000; ++i) call();
            fastest = std::min(fastest, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        return fastest * 1e6;
    }
}

int main() {
    Device               device;
    execution::Scheduler scheduler(device, 0, 1, 0);
    device.scheduler      = &scheduler;
    const auto executable = scheduler.prepare({});
    if (!executable) return 1;
    int failures = 0;
    std::size_t done = 0;

    const double ticket = each([&] {
        const auto t = scheduler.submit(0, *executable, {});
        done += t && scheduler.wait(*t).has_value();
    });
    const double inlined = each([&] { done += stdexec::sync_wait(stdexec::just(1) | stdexec::then([](int v) { return v; })).has_value(); });
    exec::static_thread_pool pool(1);
    const double pooled = each([&] { done += stdexec::sync_wait(stdexec::schedule(pool.get_scheduler()) | stdexec::then([] {})).has_value(); });
    failures += done != 3 * 40 * 1000;
    std::printf("submit and wait, per submission: ticket %.0f ns, sender run inline %.0f ns, sender through a pool thread %.0f ns\n", ticket, inlined, pooled);

    // Cancellation: a ticket whose work is running is drained and reports `cancelled`; a sender stops if it has not started.
    device.holds     = true;
    const auto held  = scheduler.submit(0, *executable, {});
    scheduler.cancel(*held);
    device.holds     = false;
    const auto ended = scheduler.wait(*held);
    const bool ticketCancelled = !ended && ended.error().fault == execution::Fault::cancelled && scheduler.inFlight() == 0;
    stdexec::inplace_stop_source stop;
    stop.request_stop();
    bool       ran    = false;
    const auto result = stdexec::sync_wait(stdexec::write_env(stdexec::schedule(pool.get_scheduler()) | stdexec::then([&] { ran = true; }),
                                                              stdexec::prop{stdexec::get_stop_token, stop.get_token()}));
    const bool senderStopped = !result.has_value() && !ran;
    failures += !ticketCancelled + !senderStopped;
    std::printf("cancelled: ticket %s, sender %s\n", ticketCancelled ? "drained, reports cancelled" : "FAILED", senderStopped ? "stopped before it ran" : "FAILED");
    return failures;
}
