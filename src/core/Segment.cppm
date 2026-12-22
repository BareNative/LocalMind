// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: A segment of a model as a backend sees it: its buffers, its nodes with the ranges each reads and writes, the order those impose, and which backend takes each segment within its budget.
// Thread: any (pure functions) | Alloc: heap
// LLM: No SDK and no engine here. The order of the nodes is the reference: a dependency derived from it may only be added to, never dropped (tests/SegmentTests.cpp)

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <utility>
#include <vector>
export module lm.segment;

export namespace lm::segment {

using BufferId = std::uint32_t;

/// How long what a buffer holds must be kept: `scratch` for one run, `session` from one run to the next (the state of a
/// conversation), `constant` for the life of the model, `host` on the side of the caller.
enum class Lifetime { scratch, session, constant, host };

struct Buffer {
    std::string   name;
    std::uint64_t size     = 0;   // bytes
    Lifetime      lifetime = Lifetime::scratch;
};

/// The bytes [begin, end) of a buffer.
struct Range {
    BufferId      buffer = 0;
    std::uint64_t begin = 0, end = 0;

    bool empty() const { return begin == end; }
    bool overlaps(const Range& other) const { return buffer == other.buffer && !empty() && !other.empty() && begin < other.end && other.begin < end; }
    bool contains(const Range& other) const { return buffer == other.buffer && begin <= other.begin && other.end <= end; }
    bool operator==(const Range&) const = default;
};

/// How the values a node writes are rounded, and whether its sums may be made in another order: two backends give the same
/// bits only where both are the same.
enum class Rounding { exact, bf16, fp8, int8 };

struct Arithmetic {
    Rounding rounding       = Rounding::exact;
    bool     sumsMayReorder = false;
    bool     operator==(const Arithmetic&) const = default;
};

struct Node {
    std::string                operation;
    std::vector<Range>         reads, writes;
    Arithmetic                 arithmetic;
    bool                       inPlace = false;   // may write a range it reads, the same one exactly
    std::vector<std::uint32_t> after;             // nodes it follows for a reason no range shows
};

/// The nodes in the order of the model, which is the order whose result a backend must give.
struct Segment {
    std::vector<Buffer> buffers;
    std::vector<Node>   nodes;
};

enum class Fault { unknownBuffer, outOfBounds, constantWritten, overlap, unknownEdge, cycle };

struct Error {
    Fault         fault{};
    std::uint32_t node = 0;
    std::string   what;
};

struct Order {
    std::vector<std::vector<std::uint32_t>> before;     // of each node: those that must be over before it starts, in increasing order
    std::vector<std::uint32_t>              sequence;   // every node, after those it waits for; the order of the model where free
};

/// Checks a segment and gives what its nodes wait for: a read after a write, a write after a read or after a write of bytes
/// they share, and the edges the nodes declare. Refuses a range that is not in its buffer, a write to a constant, a node that
/// writes over what it reads (in place excepted) and edges that make a cycle.
std::expected<Order, Error> order(const Segment& segment);

/// The ranges of the session buffers that a segment writes, merged and sorted: what cancelling it must give back.
std::vector<Range> stateWrites(const Segment& segment);

// --- Which backend takes which segment -----------------------------------------------------------------------------------

struct Refusal {
    std::string   reason;
    std::uint32_t node = 0;
};

/// What a backend says it can run, the memory it then keeps for the segment, and what it has left.
struct Candidate {
    std::string                                                                   name;
    std::function<std::expected<std::uint64_t, Refusal>(const Segment&)>          query;
    std::uint64_t                                                                 budget = std::numeric_limits<std::uint64_t>::max();
};

struct Assignment {
    std::optional<std::size_t> candidate;   // nothing: no backend takes the segment
    std::uint64_t              bytes = 0;
    std::vector<std::string>   refused;     // why each candidate before it did not take it
};

/// Gives each segment, in turn, to the first candidate that accepts it and still has the memory it asks. A segment is taken
/// whole: a node one backend refuses sends the segment to the next, which the reason records.
std::vector<Assignment> assign(std::span<const Segment> segments, std::span<const Candidate> candidates);

}   // namespace lm::segment

namespace lm::segment {

namespace {

    /// Who last wrote the bytes of a stretch of a buffer, and who has read them since.
    struct Access {
        std::uint64_t              end = 0;
        std::optional<std::uint32_t> writer;
        std::vector<std::uint32_t> readers;
    };

    /// The stretches of one buffer, by their first byte; they cover it whole and do not overlap.
    using Stretches = std::map<std::uint64_t, Access>;

    void cut(Stretches& stretches, std::uint64_t at) {
        auto it = stretches.upper_bound(at);
        if (it == stretches.begin()) return;
        --it;
        if (it->first == at || it->second.end <= at) return;
        Access right = it->second;
        it->second.end = at;
        stretches.emplace(at, std::move(right));
    }

    template <class Visit>
    void over(Stretches& stretches, const Range& range, const Visit& visit) {
        cut(stretches, range.begin);
        cut(stretches, range.end);
        for (auto it = stretches.lower_bound(range.begin); it != stretches.end() && it->first < range.end; ++it) visit(it->second);
    }

}   // namespace

std::expected<Order, Error> order(const Segment& segment) {
    const auto count = static_cast<std::uint32_t>(segment.nodes.size());
    const auto fail  = [](Fault fault, std::uint32_t node, std::string what) { return std::unexpected(Error{fault, node, std::move(what)}); };

    for (std::uint32_t n = 0; n < count; ++n) {
        const Node& node  = segment.nodes[n];
        const auto  check = [&](const Range& r, bool written) -> std::optional<Error> {
            if (r.buffer >= segment.buffers.size()) return Error{Fault::unknownBuffer, n, node.operation + " names a buffer the segment has not"};
            const Buffer& buffer = segment.buffers[r.buffer];
            if (r.begin > r.end || r.end > buffer.size) return Error{Fault::outOfBounds, n, node.operation + " leaves " + buffer.name};
            if (written && !r.empty() && buffer.lifetime == Lifetime::constant) return Error{Fault::constantWritten, n, node.operation + " writes " + buffer.name + ", which is constant"};
            return std::nullopt;
        };
        for (const Range& r : node.reads)
            if (auto error = check(r, false)) return std::unexpected(*error);
        for (const Range& w : node.writes)
            if (auto error = check(w, true)) return std::unexpected(*error);
        for (std::size_t i = 0; i < node.writes.size(); ++i) {
            const Range& w = node.writes[i];
            for (const Range& r : node.reads)
                if (w.overlaps(r) && !(node.inPlace && w == r)) return fail(Fault::overlap, n, node.operation + " writes over what it reads");
            for (std::size_t j = i + 1; j < node.writes.size(); ++j)
                if (w.overlaps(node.writes[j])) return fail(Fault::overlap, n, node.operation + " writes the same bytes twice");
        }
        for (const auto other : node.after)
            if (other >= count || other == n) return fail(other == n ? Fault::cycle : Fault::unknownEdge, n, node.operation + " follows a node that is not another one of the segment");
    }

    Order                  result;
    std::vector<Stretches> buffers(segment.buffers.size());
    for (std::size_t b = 0; b < buffers.size(); ++b)
        if (segment.buffers[b].size != 0) buffers[b].emplace(0, Access{segment.buffers[b].size, std::nullopt, {}});
    result.before.resize(count);
    for (std::uint32_t n = 0; n < count; ++n) {
        const Node& node   = segment.nodes[n];
        auto&       before = result.before[n];
        before             = node.after;
        const auto follows = [&](std::uint32_t other) {
            if (other != n) before.push_back(other);
        };
        for (const Range& r : node.reads)
            if (!r.empty())
                over(buffers[r.buffer], r, [&](Access& a) {
                    if (a.writer) follows(*a.writer);
                    a.readers.push_back(n);
                });
        for (const Range& w : node.writes)
            if (!w.empty())
                over(buffers[w.buffer], w, [&](Access& a) {
                    if (a.writer) follows(*a.writer);
                    for (const auto reader : a.readers) follows(reader);
                    a.writer = n;
                    a.readers.clear();
                });
        std::sort(before.begin(), before.end());
        before.erase(std::unique(before.begin(), before.end()), before.end());
    }

    // The derived edges go forward; a declared one may not, so the whole graph is sorted (the smallest ready node first).
    std::vector<std::vector<std::uint32_t>> then(count);
    std::vector<std::size_t>                waiting(count);
    std::priority_queue<std::uint32_t, std::vector<std::uint32_t>, std::greater<>> ready;
    for (std::uint32_t n = 0; n < count; ++n) {
        waiting[n] = result.before[n].size();
        for (const auto other : result.before[n]) then[other].push_back(n);
        if (waiting[n] == 0) ready.push(n);
    }
    result.sequence.reserve(count);
    while (!ready.empty()) {
        const auto n = ready.top();
        ready.pop();
        result.sequence.push_back(n);
        for (const auto next : then[n])
            if (--waiting[next] == 0) ready.push(next);
    }
    if (result.sequence.size() != count) {
        const auto stuck = static_cast<std::uint32_t>(std::find_if(waiting.begin(), waiting.end(), [](std::size_t w) { return w != 0; }) - waiting.begin());
        return fail(Fault::cycle, stuck, segment.nodes[stuck].operation + " waits for a node that waits for it");
    }
    return result;
}

std::vector<Range> stateWrites(const Segment& segment) {
    std::vector<Range> written;
    for (const Node& node : segment.nodes)
        for (const Range& w : node.writes)
            if (!w.empty() && w.buffer < segment.buffers.size() && segment.buffers[w.buffer].lifetime == Lifetime::session) written.push_back(w);
    std::sort(written.begin(), written.end(), [](const Range& a, const Range& b) { return a.buffer != b.buffer ? a.buffer < b.buffer : a.begin < b.begin; });
    std::vector<Range> merged;
    for (const Range& w : written)
        if (!merged.empty() && merged.back().buffer == w.buffer && w.begin <= merged.back().end) merged.back().end = std::max(merged.back().end, w.end);
        else merged.push_back(w);
    return merged;
}

std::vector<Assignment> assign(std::span<const Segment> segments, std::span<const Candidate> candidates) {
    std::vector<std::uint64_t> left;
    left.reserve(candidates.size());
    for (const Candidate& candidate : candidates) left.push_back(candidate.budget);
    std::vector<Assignment> result(segments.size());
    for (std::size_t s = 0; s < segments.size(); ++s) {
        Assignment& assignment = result[s];
        for (std::size_t c = 0; c < candidates.size() && !assignment.candidate; ++c) {
            const auto asked = candidates[c].query(segments[s]);
            if (!asked) assignment.refused.push_back(candidates[c].name + ": " + asked.error().reason);
            else if (*asked > left[c]) assignment.refused.push_back(candidates[c].name + ": " + std::to_string(*asked) + " bytes asked, " + std::to_string(left[c]) + " left");
            else {
                left[c] -= *asked;
                assignment.candidate = c;
                assignment.bytes     = *asked;
            }
        }
    }
    return result;
}

}   // namespace lm::segment
