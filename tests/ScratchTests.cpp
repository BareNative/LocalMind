// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the arena of temporary buffers: zeroed and aligned buffers, reuse, peak, padding, limit and ownership.
// Thread: main thread | Alloc: heap
// LLM: none

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.scratch;

using namespace webfront::bdd;

namespace {

const Scenario scratchReuse{"Temporary buffers are zeroed, aligned and reused, and their peak is counted", [] {
    given("an arena of eight mebibytes and buffers taken in nested frames", [] {
        then("each starts on a cache line and reads zero, frames give their room back, and nothing more is reserved the second time", [] {
            lm::scratch::Arena arena(std::size_t{8} << 20);
            const auto         aligned = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % lm::scratch::alignment == 0; };
            const auto         zero    = [](std::span<const float> values) { return std::all_of(values.begin(), values.end(), [](float v) { return v == 0.0F; }); };
            const auto         use     = [&] {
                lm::scratch::Arena::Frame outer(arena);
                const auto                first = outer.floats(3);
                expect(aligned(first.data()) && zero(first), "a first buffer");
                std::fill(first.begin(), first.end(), 1.0F);
                {
                    lm::scratch::Arena::Frame inner(arena);
                    const auto                large = inner.floats(std::size_t{1} << 19);   // two mebibytes: a block of its own
                    expect(aligned(large.data()) && zero(large), "a large one");
                    std::fill(large.begin(), large.end(), 2.0F);
                }
                const auto after = outer.floats(100);
                expect(aligned(after.data()) && zero(after), "room given back is zeroed again");
                expect(std::all_of(first.begin(), first.end(), [](float v) { return v == 1.0F; }), "what an outer frame holds stays");
            };
            use();
            const auto first = arena.usage();
            expect(first.peakBytes == 64 + (std::size_t{2} << 20) && first.paddingBytes == 64 - 3 * sizeof(float), "the peak and what alignment added to it");
            expect(first.reservedBytes >= first.peakBytes, "what is reserved holds it");
            use();
            expect(arena.usage().reservedBytes == first.reservedBytes && arena.usage().peakBytes == first.peakBytes, "the blocks are reused");
        });
    });
}};

const Scenario scratchLimit{"The arena of temporaries refuses what is beyond its limit and a frame that is not the latest", [] {
    given("an arena of one mebibyte", [] {
        then("a larger buffer, a sum beyond the limit, a wrapping size and an outer frame are refused, and the arena still serves", [] {
            constexpr std::size_t mebibyte = std::size_t{1} << 20;
            lm::scratch::Arena    arena(mebibyte);
            const auto            refused = [](auto&& attempt) {
                try {
                    attempt();
                    return false;
                }
                catch (const std::exception&) {
                    return true;
                }
            };
            lm::scratch::Arena::Frame frame(arena);
            expect(refused([&] { frame.floats(mebibyte); }), "four mebibytes");
            expect(refused([&] { frame.take<std::uint64_t>(SIZE_MAX / 2); }), "a size that wraps");
            frame.floats(mebibyte / 8);
            expect(refused([&] { frame.floats(mebibyte / 4); }), "more than what is left");
            {
                lm::scratch::Arena::Frame inner(arena);
                expect(refused([&] { frame.floats(1); }), "the outer frame while an inner one is open");
                expect(inner.floats(16).size() == 16, "the latest frame");
            }
            expect(frame.floats(16).size() == 16 && arena.usage().reservedBytes <= mebibyte, "and the outer one again, within the limit");

            lm::scratch::Arena        tight(2 * mebibyte);
            lm::scratch::Arena::Frame whole(tight);
            whole.take<std::uint8_t>(64);
            expect(whole.take<std::uint8_t>(2 * mebibyte - 64).size() == 2 * mebibyte - 64, "exactly the limit, across two blocks");
            expect(refused([&] { whole.take<std::uint8_t>(1); }), "and not one byte more");
        });
    });
}};

}   // namespace
