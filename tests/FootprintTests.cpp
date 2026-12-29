// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of what the steps of a program read and write, and of the order a program imposes as a segment.
// Thread: main thread | Alloc: heap
// LLM: Pure, no device: the Vulkan backend checks its own accesses against the same footprints (the GPU scenarios run that check)

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.segment;

using namespace webfront::bdd;
namespace compute = lm::compute;
namespace segment = lm::segment;

namespace {

compute::Geometry geometry() {
    compute::Geometry g;
    g.matrix     = [](compute::MatrixId) { return compute::Geometry::Matrix{16, 8, false}; };
    g.stores     = {64};
    g.workFloats = 4096;
    g.latent     = 32;
    g.hidden     = 64;
    return g;
}

using Edges = std::vector<std::uint32_t>;

const Scenario chained{"A program orders its steps by the floats they share", [] {
    given("two products of one upload, a sum of their results and a download", [] {
        std::vector<float> in(8), out(16);
        compute::Program   program;
        program.upload(in.data(), 100, 8);         // 0
        program.matvec({0}, 100, 200);             // 1
        program.matvec({1}, 100, 300);             // 2
        program.add(200, 300, 16);                 // 3
        program.download(300, out.data(), 16);     // 4
        then("the two products are free of each other and the sum waits for both", [&] {
            const auto s     = compute::segmentOf(program, geometry(), 0);
            const auto order = segment::order(s);
            if (!order) return expect(false, "the program is accepted");
            expect(order->before[1] == Edges{0} && order->before[2] == Edges{0}, "each product waits for the upload alone");
            expect(order->before[3] == Edges{1, 2}, "the sum waits for both products");
            expect(order->before[4] == Edges{3}, "the download waits for the sum");
        });
    });
}};

const Scenario hostMemory{"Pointers into the same host floats are one buffer of the segment", [] {
    given("a download, then an upload from the middle of what it wrote", [] {
        std::vector<float> values(16), other(4);
        compute::Program   program;
        program.download(0, values.data(), 8);          // 0
        program.upload(values.data() + 4, 100, 8);      // 1: reads four of the floats just written
        program.upload(other.data(), 200, 4);           // 2
        then("the upload waits for the download, the unrelated one does not", [&] {
            const auto order = segment::order(compute::segmentOf(program, geometry(), 0));
            if (!order) return expect(false, "the program is accepted");
            expect(order->before[1] == Edges{0}, "the shared floats order them");
            expect(order->before[2].empty(), "another pointer shares nothing");
        });
    });
}};

const Scenario state{"The session bytes a program writes are those below the scratch and in its stores", [] {
    given("a program that updates the state, saves it and computes in the scratch", [] {
        compute::Program program;
        program.roundBf16(10, 20);                // state
        program.copy(10, 1000, 20);               // scratch
        program.save(10, {0}, 4, 20);             // store
        program.copy(510, 2000, 4);               // across nothing: scratch only written
        program.zero(508, 8);                     // over the boundary at 512
        then("the rollback ranges are the state ones, in bytes", [&] {
            const auto s = compute::segmentOf(program, geometry(), 512);
            expect(segment::order(s).has_value(), "the program is accepted");
            const std::vector<segment::Range> expected{{0, 40, 120}, {0, 2032, 2048}, {2, 16, 96}};
            expect(segment::stateWrites(s) == expected, "state, then the store");
        });
    });
}};

const Scenario foldedRounding{"The segment tells a product that rounds from one that does not", [] {
    given("the same product twice, the second to BF16", [] {
        compute::Program program;
        program.matvec({0}, 100, 200);
        program.matvec({0}, 100, 300, true);
        then("only the second has the rounding", [&] {
            const auto s = compute::segmentOf(program, geometry(), 0);
            expect(s.nodes[0].arithmetic.rounding == segment::Rounding::exact, "the first keeps its sums");
            expect(s.nodes[1].arithmetic.rounding == segment::Rounding::bf16, "the second rounds them");
        });
    });
}};

const Scenario stopping{"Every computing step of a stopping program waits for who sets its flag", [] {
    given("a router that may halt, then a rounding and a copy of unrelated floats", [] {
        compute::Program program;
        program.stopAtFlag();
        program.route({0}, 100, 16, 2, false, 1.0F, 200, 300, 1);   // 0: may write the flag
        program.roundBf16(400, 4);                                  // 1
        program.copy(500, 600, 4);                                  // 2
        then("the rounding reads the flag, the copy does not", [&] {
            const auto order = segment::order(compute::segmentOf(program, geometry(), 0));
            if (!order) return expect(false, "the program is accepted");
            expect(order->before[1] == Edges{0}, "the rounding follows the router");
            expect(order->before[2].empty(), "a transfer happens whatever the flag says");
        });
    });
}};

const Scenario refused{"A program that leaves the working memory or writes over its input is refused as a segment", [] {
    given("two faulty programs", [] {
        then("both are refused before any device sees them", [] {
            compute::Program beyond, overlapping;
            beyond.zero(4090, 16);
            overlapping.copy(0, 4, 8);
            const auto first = segment::order(compute::segmentOf(beyond, geometry(), 0));
            expect(!first && first.error().fault == segment::Fault::outOfBounds, "past the working memory");
            const auto second = segment::order(compute::segmentOf(overlapping, geometry(), 0));
            expect(!second && second.error().fault == segment::Fault::overlap, "a copy over its source");
        });
    });
}};

const Scenario verified{"A step that cannot run is refused before the program starts", [] {
    given("steps out of their buffers, over their inputs or of sizes they do not take, and steps that work in place", [] {
        then("the first are refused with a reason and the others are not", [] {
            const auto refuses = [](const auto& build) {
                compute::Program program;
                build(program);
                try {
                    for (const auto& step : program.steps()) compute::verify(step, geometry(), program.stops());
                }
                catch (const std::runtime_error& error) {
                    return !std::string(error.what()).empty();
                }
                return false;
            };
            const float      factors[3] = {1, 1, 1};
            compute::GdpSizes sizes{.heads = 2, .keyDim = 8, .valueDim = 8, .updates = 1};
            using P = compute::Program;
            expect(refuses([](P& p) { p.zero(4090, 7); }) && refuses([](P& p) { p.save(0, {0}, 60, 5); }), "out of the working memory, out of a store");
            expect(refuses([](P& p) { p.copy(0, 32, 64); }) && refuses([](P& p) { p.fakeQuantFp8(0, 16, 64); }), "shifted over their input");
            expect(refuses([](P& p) { p.matvec({0}, 100, 100); }), "a product in place");
            expect(refuses([](P& p) { p.fakeQuantFp8(0, 0, 40); }) && refuses([](P& p) { p.topK(0, 8, 9, 100, 600); }), "a part of a block, a selection of more than there is");
            expect(refuses([](P& p) { p.indexerScores({0, 200}, 4, 300, 400, 1, 30, 1, 500); }) && !refuses([](P& p) { p.indexerScores({0, 200}, 4, 300, 400, 1, 32, 1, 500); }),
                   "keys whose codes do not fill their words");
            expect(refuses([&](P& p) { p.gdpRecur({0}, sizes, 0, 200, 300, 400, 500, 200); }), "a recurrence that writes its read over its query, of the same size");
            expect(refuses([&](P& p) { p.gdpRecur({0}, sizes, 0, 0, 300, 400, 500, 600); }), "a query within the memory");
            // The read of a token is 16 floats: that of the second would fall on the logits.
            expect(!refuses([&](P& p) { p.gdpRecur({0}, sizes, 0, 200, 216, 232, 500, 484); }) && refuses([&](P& p) { p.gdpRecur({0}, sizes, 0, 200, 216, 232, 500, 484, 2, 48, 4); }),
                   "a recurrence whose second token writes over its logits");
            expect(refuses([](P& p) { p.gdpConvolve({0}, 0, 64, 300, 64, 2); }) && refuses([&](P& p) { p.gdpGate({0}, sizes, 1e-5F, 0, 100, 200, 0); }), "a convolution whose second row is its state, a step of no token");
            expect(refuses([](P& p) { p.rmsNorm({0}, 0, 100, 150, 64, 1e-5F); }), "partial sums in the output");
            expect(refuses([](P& p) { p.fp8Rows(0, {200, 210}, 2, 32); }), "codes and scales in the same place");
            expect(refuses([](P& p) { p.stopAtFlag(), p.roundBf16(0, 8); }), "the flag of a program that stops");
            expect(!refuses([&](P& p) {
                p.roundBf16(0, 64), p.fakeQuantFp8(0, 0, 64), p.rmsNorm({0}, 0, 0, 64, 64, 1e-5F), p.add(0, 0, 8), p.writeStreams(0, factors, factors, 64, 64);
                p.gdpRecur({0}, sizes, 0, 200, 300, 400, 500, 600), p.gdpConvolve({0}, 0, 64, 300, 64), p.matvec({0}, 100, 200);
            }), "what works in place, and what does not overlap");
        });
    });
}};

}   // namespace
