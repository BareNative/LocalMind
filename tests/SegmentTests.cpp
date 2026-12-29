// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the segments: the order their ranges impose, what is refused, what a rollback must give back and which backend takes them.
// Thread: main thread | Alloc: heap
// LLM: Pure, no device: the hazards are compared with a quadratic reference on drawn segments

#include <algorithm>
#include <cstdint>
#include <expected>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.segment;

using namespace webfront::bdd;
namespace segment = lm::segment;

namespace {

segment::Segment twoBuffers() {
    return {{{"scratch", 64, segment::Lifetime::scratch}, {"state", 64, segment::Lifetime::session}, {"weights", 64, segment::Lifetime::constant}}, {}};
}

segment::Node node(std::string operation, std::vector<segment::Range> reads, std::vector<segment::Range> writes) {
    return {std::move(operation), std::move(reads), std::move(writes), {}, false, {}};
}

using Edges = std::vector<std::uint32_t>;

/// What a node waits for, byte by byte and without the shortcuts: every earlier node it has a hazard with, less those an
/// intermediate writer already covers on every shared byte.
Edges reference(const segment::Segment& s, std::uint32_t n) {
    std::vector<bool> follows(n, false);
    for (std::uint32_t buffer = 0; buffer < s.buffers.size(); ++buffer)
        for (std::uint64_t byte = 0; byte < s.buffers[buffer].size; ++byte) {
            const segment::Range one{buffer, byte, byte + 1};
            const auto           touches = [&](const std::vector<segment::Range>& ranges) { return std::ranges::any_of(ranges, [&](const auto& r) { return r.overlaps(one); }); };
            const bool           reads = touches(s.nodes[n].reads), writes = touches(s.nodes[n].writes);
            if (!reads && !writes) continue;
            for (std::uint32_t m = n; m-- > 0;) {
                const bool wrote = touches(s.nodes[m].writes);
                if (wrote || (writes && touches(s.nodes[m].reads))) follows[m] = true;
                if (wrote) break;
            }
        }
    Edges result;
    for (std::uint32_t m = 0; m < n; ++m)
        if (follows[m]) result.push_back(m);
    return result;
}

const Scenario hazards{"A segment orders the nodes that share bytes and leaves the others free", [] {
    given("a write, two reads of it, a write over what they read and an unrelated node", [] {
        auto s  = twoBuffers();
        s.nodes = {node("produce", {}, {{0, 0, 16}}), node("left", {{0, 0, 16}}, {{0, 16, 24}}), node("right", {{0, 8, 16}}, {{0, 24, 32}}),
                   node("overwrite", {}, {{0, 0, 16}}), node("elsewhere", {{2, 0, 8}}, {{0, 48, 56}})};
        then("readers wait for the writer, the next writer for them, and nothing else waits", [&] {
            const auto order = segment::order(s);
            expect(order.has_value(), "the segment is accepted");
            expect(order->before[1] == Edges{0} && order->before[2] == Edges{0}, "read after write");
            expect(order->before[3] == Edges{0, 1, 2}, "write after read and after write");
            expect(order->before[4].empty(), "a node that shares nothing waits for nothing");
        });
    });
    given("segments drawn at random", [] {
        then("the dependencies are those a byte by byte reference gives", [] {
            std::mt19937 random(7);
            for (int round = 0; round < 200; ++round) {
                auto s = twoBuffers();
                for (std::uint32_t n = 0; n < 12; ++n) {
                    const auto draw = [&](std::uint32_t buffer) {
                        const std::uint64_t begin = random() % 56;
                        return segment::Range{buffer, begin, begin + 1 + random() % 8};
                    };
                    const auto read = draw(random() % 2);
                    auto       write = draw(random() % 2);
                    if (write.overlaps(read)) write = read;
                    s.nodes.push_back(node("drawn", {read}, {write}));
                    s.nodes.back().inPlace = true;
                }
                const auto order = segment::order(s);
                expect(order.has_value(), "a drawn segment is accepted");
                for (std::uint32_t n = 0; n < s.nodes.size(); ++n) expect(order->before[n] == reference(s, n), "the dependencies of a node");
            }
        });
    });
}};

const Scenario refusals{"A segment that cannot run safely is refused before it is prepared", [] {
    given("nodes that break a rule", [] {
        const auto fault = [](segment::Node bad) {
            auto s  = twoBuffers();
            s.nodes = {std::move(bad)};
            const auto order = segment::order(s);
            return order ? -1 : static_cast<int>(order.error().fault);
        };
        then("each is named", [&] {
            expect(fault(node("n", {{9, 0, 4}}, {})) == static_cast<int>(segment::Fault::unknownBuffer), "an unknown buffer");
            expect(fault(node("n", {{0, 60, 65}}, {})) == static_cast<int>(segment::Fault::outOfBounds), "a read past the end");
            expect(fault(node("n", {}, {{0, 8, 4}})) == static_cast<int>(segment::Fault::outOfBounds), "a range that ends before it starts");
            expect(fault(node("n", {}, {{2, 0, 4}})) == static_cast<int>(segment::Fault::constantWritten), "a write to a constant");
            expect(fault(node("n", {{0, 0, 8}}, {{0, 4, 12}})) == static_cast<int>(segment::Fault::overlap), "an output over its input");
            expect(fault(node("n", {}, {{0, 0, 8}, {0, 4, 12}})) == static_cast<int>(segment::Fault::overlap), "two outputs that share bytes");
        });
        then("an empty range shares no byte, wherever it lies", [&] {
            expect(fault(node("n", {{0, 4, 4}}, {{0, 0, 8}})) == -1, "an empty read inside an output");
        });
        then("a node in place writes exactly what it reads", [&] {
            auto exact    = node("round", {{0, 0, 8}}, {{0, 0, 8}});
            exact.inPlace = true;
            expect(fault(exact) == -1, "the same range is accepted in place");
            exact.writes = {{0, 4, 12}};
            expect(fault(exact) == static_cast<int>(segment::Fault::overlap), "a shifted one is not");
        });
    });
    given("declared edges", [] {
        then("an edge to a later node moves it first", [] {
            auto s  = twoBuffers();
            s.nodes = {node("first", {}, {{0, 0, 4}}), node("second", {}, {{0, 8, 12}})};
            s.nodes[0].after = {1};
            const auto order = segment::order(s);
            expect(order && order->sequence == Edges{1, 0}, "the sequence follows the edge");
        });
        then("an edge against a hazard is a cycle", [] {
            auto s  = twoBuffers();
            s.nodes = {node("first", {}, {{0, 0, 4}}), node("second", {{0, 0, 4}}, {{0, 8, 12}})};
            s.nodes[0].after = {1};
            const auto order = segment::order(s);
            expect(!order && order.error().fault == segment::Fault::cycle, "the cycle is refused");
        });
        then("an edge to a node that is not there is refused", [] {
            auto s           = twoBuffers();
            s.nodes          = {node("first", {}, {{0, 0, 4}})};
            s.nodes[0].after = {3};
            const auto order = segment::order(s);
            expect(!order && order.error().fault == segment::Fault::unknownEdge, "the edge is refused");
        });
    });
}};

const Scenario rollback{"A segment tells which state its cancellation must give back", [] {
    given("nodes that write scratch and session ranges that touch each other", [] {
        auto s  = twoBuffers();
        s.nodes = {node("a", {}, {{1, 16, 24}}), node("b", {}, {{0, 0, 8}}), node("c", {}, {{1, 0, 8}}), node("d", {}, {{1, 8, 16}}), node("e", {}, {{1, 40, 48}})};
        then("only the session bytes come out, merged", [&] {
            expect(segment::stateWrites(s) == std::vector<segment::Range>{{1, 0, 24}, {1, 40, 48}}, "two stretches of the state");
        });
    });
}};

const Scenario negotiation{"A segment goes to the first backend that takes it whole and has the memory", [] {
    given("a device that refuses one operation and holds little, then the processor", [] {
        const auto one = [](std::string operation) {
            auto s  = twoBuffers();
            s.nodes = {node(std::move(operation), {}, {{0, 0, 4}})};
            return s;
        };
        const std::vector<segment::Segment>   segments{one("matvec"), one("gdp"), one("matvec"), one("matvec")};
        const std::vector<segment::Candidate> candidates{
            {"device",
             [](const segment::Segment& s) -> std::expected<std::uint64_t, segment::Refusal> {
                 if (s.nodes[0].operation == "gdp") return std::unexpected(segment::Refusal{"gdp is not supported", 0});
                 return 100;
             },
             250},
            {"cpu", [](const segment::Segment&) -> std::expected<std::uint64_t, segment::Refusal> { return 1; }}};
        then("each fallback is at a segment boundary and says why", [&] {
            const auto placed = segment::assign(segments, candidates);
            expect(placed[0].candidate == 0 && placed[2].candidate == 0, "the device takes what it can hold");
            expect(placed[1].candidate == 1 && placed[1].refused == std::vector<std::string>{"device: gdp is not supported"}, "an operation it lacks goes to the processor");
            expect(placed[3].candidate == 1 && placed[3].refused == std::vector<std::string>{"device: 100 bytes asked, 50 left"}, "so does what no longer fits");
        });
        then("a segment nobody takes stays unplaced", [&] {
            const auto placed = segment::assign(segments, std::span(candidates).first(1));
            expect(!placed[1].candidate && placed[1].refused.size() == 1, "no candidate is given");
        });
    });
}};

}   // namespace
