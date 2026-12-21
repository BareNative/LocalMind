// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: A device that runs nothing: a driver of lm.execution whose work ends when a scenario or a wait says so, and its scheduler.
// Thread: main thread | Alloc: heap
// LLM: Include after the webfront headers; the including file imports lm.execution and lm.segment

#pragma once
#include <algorithm>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

import lm.execution;
import lm.segment;

namespace simulated {

namespace execution = lm::execution;
namespace segment   = lm::segment;

struct Memory final : execution::Allocation {
    explicit Memory(std::uint64_t bytes) : bytes(bytes) {}
    std::uint64_t size() const override { return bytes; }
    std::uint64_t bytes;
};

struct Driver final : execution::Driver {
    execution::Scheduler*                    scheduler = nullptr;
    std::vector<execution::Ticket>           launched, active, ended;
    std::optional<execution::Error>          refuseNext;
    std::uint64_t                            memoryLeft = 1'000'000;
    std::vector<std::uint64_t>               boundBytes;   // of the memory of each binding launched
    bool                                     deaf = false;   // reports nothing
    bool                                     oneAtATime = false;   // as a driver with one command buffer: ends what runs before it starts more

    bool running(const execution::Ticket& t) const { return std::ranges::find(active, t) != active.end(); }
    /// The work of a ticket is over on the device; the scheduler hears of it at its next look.
    void end(const execution::Ticket& t) {
        if (std::erase(active, t) != 0) ended.push_back(t);
    }

    std::shared_ptr<execution::Allocation> allocate(std::uint64_t bytes) override {
        if (bytes > memoryLeft) return nullptr;
        return std::make_shared<Memory>(bytes);
    }
    execution::Result<std::shared_ptr<const execution::Executable>> prepare(segment::Segment s, segment::Order order) override {
        auto out     = std::make_shared<execution::Executable>();
        out->segment = std::move(s);
        out->order   = std::move(order);
        return std::shared_ptr<const execution::Executable>(std::move(out));
    }
    execution::Result<void> launch(const execution::Ticket& t, const execution::Executable&, const execution::Bindings& bindings) override {
        for (const auto& b : bindings)
            if (const auto* memory = dynamic_cast<const Memory*>(b.memory.get())) boundBytes.push_back(memory->bytes);
        if (refuseNext) {
            const auto error = *refuseNext;
            refuseNext.reset();
            if (error.started) {
                launched.push_back(t);
                active.push_back(t);
            }
            return std::unexpected(error);
        }
        if (oneAtATime) {
            const auto before = active;
            for (const auto& running : before) end(running);
            report();
        }
        launched.push_back(t);
        active.push_back(t);
        return {};
    }
    void report() override {
        if (deaf) return;
        for (const auto& t : std::exchange(ended, {})) scheduler->finished(t);
    }
    void block(const execution::Ticket& t, std::stop_token) override {
        if (deaf) return;
        end(t);
        report();
    }
};

/// A scheduler on the simulated driver, and submissions of one segment that writes 64 bytes of state.
struct Device {
    Driver               driver;
    execution::Scheduler scheduler;

    explicit Device(std::uint32_t queues, std::uint64_t budget = 1'000'000) : scheduler(driver, 0, queues, budget) { driver.scheduler = &scheduler; }

    std::shared_ptr<const execution::Executable> executable() {
        return *scheduler.prepare({{{"state", 64, segment::Lifetime::session}}, {{"write", {}, {{0, 0, 64}}}}});
    }
    execution::Result<execution::Ticket> trySubmit(execution::QueueId queue, std::vector<execution::Ticket> after = {}) {
        auto memory = scheduler.allocate(64);
        if (!memory) return std::unexpected(memory.error());
        return scheduler.submit(queue, executable(), {{0, std::move(*memory), 0}}, after);
    }
    execution::Ticket submit(execution::QueueId queue, std::vector<execution::Ticket> after = {}) {
        const auto ticket = trySubmit(queue, std::move(after));
        webfront::bdd::check(ticket.has_value(), std::source_location::current());
        return ticket ? *ticket : execution::Ticket{};
    }
};

}   // namespace simulated
