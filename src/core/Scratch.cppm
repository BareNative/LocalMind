// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: The temporary buffers of a session: one bounded arena, reused from token to token, that counts what it holds at most, what alignment wastes and what it keeps reserved.
// Thread: one owner takes and releases; other threads may fill and read what was taken before they start | Alloc: heap (blocks kept from one use to the next)
// LLM: What take() gives is zeroed, as the vectors it replaces were; a frame releases all it took, so a span never outlives its frame

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
export module lm.scratch;
import lm.layout;

export namespace lm::scratch {

/// Every buffer starts on a multiple of this: a cache line, and more than the widest vector register in use.
inline constexpr std::size_t alignment = 64;

struct Usage {
    std::uint64_t peakBytes     = 0;   // the most held at once, the padding to `alignment` included
    std::uint64_t paddingBytes  = 0;   // of those, what only alignment asked
    std::uint64_t reservedBytes = 0;   // what the arena has allocated and keeps
};

class Arena {
    struct Mark {
        std::size_t   block = 0, offset = 0;
        std::uint64_t live = 0, padding = 0;
    };

public:
    /// An arena whose frames never hold more than `limitBytes` at once. What it reserves can exceed that by the unused ends
    /// of its blocks: less than twice the limit, plus one block.
    explicit Arena(std::size_t limitBytes) : limit(limitBytes) {}
    Arena(const Arena&)            = delete;
    Arena& operator=(const Arena&) = delete;

    /// The buffers of one computation, released together when the frame goes. Frames nest: only the latest one takes.
    class Frame {
    public:
        explicit Frame(Arena& owner) : arena(owner), mark(owner.top), depth(++owner.depth) {}
        ~Frame() {
            arena.top = mark;
            --arena.depth;
        }
        Frame(const Frame&)            = delete;
        Frame& operator=(const Frame&) = delete;

        /// `count` zeroed values; throws std::runtime_error past the limit of the arena.
        template <class T>
        std::span<T> take(std::size_t count) {
            static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T> && alignof(T) <= alignment);
            if (depth != arena.depth) throw std::logic_error("a scratch frame takes while a later one is open");
            const auto bytes = layout::multiply(count, sizeof(T));
            if (!bytes) throw std::runtime_error("a temporary buffer whose size does not fit");
            std::byte* at = arena.reserve(*bytes);
            T* first = reinterpret_cast<T*>(at);
            for (std::size_t i = 0; i < count; ++i) ::new (static_cast<void*>(first + i)) T();
            return {first, count};
        }
        std::span<float> floats(std::size_t count) { return take<float>(count); }

    private:
        Arena&      arena;
        Mark        mark;
        std::size_t depth;
    };

    /// Raises the limit to `bytes` if it is below: for an owner that learns its sizes after the arena is made.
    void allow(std::uint64_t bytes) { limit = std::max(limit, bytes); }

    Usage usage() const { return {peak, peakPadding, reserved}; }

private:
    static constexpr std::size_t smallestBlock = std::size_t{1} << 20;

    struct Release {
        void operator()(std::byte* p) const { ::operator delete[](p, std::align_val_t{alignment}); }
    };
    struct Block {
        std::unique_ptr<std::byte[], Release> memory;
        std::size_t                           size = 0;
    };

    std::byte* reserve(std::uint64_t bytes) {
        const auto rounded = layout::alignUp(bytes, alignment);
        if (!rounded || *rounded > limit - top.live) throw std::runtime_error("a temporary buffer of " + std::to_string(bytes) + " bytes is beyond the limit of the scratch arena");
        const auto size = static_cast<std::size_t>(*rounded);
        // The block in use, else a later one kept from an earlier use, else a new one in place of those too small.
        std::size_t at = top.block, offset = top.offset;
        while (at < blocks.size() && blocks[at].size - offset < size) ++at, offset = 0;
        if (at == blocks.size()) {
            std::size_t keep = std::min(blocks.size(), top.block + (top.offset > 0 ? 1 : 0));
            while (blocks.size() > keep) {
                reserved -= blocks.back().size;
                blocks.pop_back();
            }
            const auto wanted = static_cast<std::size_t>(std::min<std::uint64_t>(std::max(size, smallestBlock), limit));
            blocks.push_back({std::unique_ptr<std::byte[], Release>(static_cast<std::byte*>(::operator new[](wanted, std::align_val_t{alignment}))), wanted});
            reserved += wanted;
            at = blocks.size() - 1, offset = 0;
        }
        top.block  = at;
        top.offset = offset + size;
        top.live += size;
        top.padding += size - static_cast<std::size_t>(bytes);
        if (top.live > peak) peak = top.live, peakPadding = top.padding;
        return blocks[at].memory.get() + offset;
    }

    std::vector<Block> blocks;
    Mark               top;
    std::size_t        depth = 0;
    std::uint64_t      limit, reserved = 0, peak = 0, peakPadding = 0;
};

}   // namespace lm::scratch
