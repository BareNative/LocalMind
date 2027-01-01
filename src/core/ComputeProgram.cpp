// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: What each step of a program reads and writes, and the program as a segment (lm.segment).
// Thread: any (pure functions) | Alloc: heap (none per step in footprint())
// LLM: Must declare all a shader touches, as ComputeVulkan.cpp records it: that file refuses an access beyond the footprint, so change both together (tests/FootprintTests.cpp)

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
module lm.compute;
import lm.segment;

namespace lm::compute {

namespace {

    const char* nameOf(Program::Kind kind) {
        static constexpr const char* names[] = {"upload", "download", "zero", "copy", "save", "restore", "matvec", "roundBf16", "fakeQuantFp8", "gdpConvolve", "gdpRecur", "gdpGate",
                                                "mixStreams", "writeStreams", "rmsNorm", "clampedRelu2", "add", "fp8Rows", "layerNorm", "indexerScores", "topK", "sparseAttend",
                                                "route", "routedProducts", "mixExperts", "mark", "matmat", "groupedProducts", "milestone"};
        const auto index = static_cast<std::size_t>(kind);
        return index < std::size(names) ? names[index] : "step";
    }

    /// Whether a step runs shaders, which a stopping program makes read its flag.
    bool computes(Program::Kind kind) {
        using Kind = Program::Kind;
        return kind != Kind::upload && kind != Kind::download && kind != Kind::zero && kind != Kind::copy && kind != Kind::save && kind != Kind::restore && kind != Kind::mark && kind != Kind::milestone;
    }

}   // namespace

Footprint footprint(const Program::Step& step, const Geometry& geometry, bool stopping) {
    using Kind  = Program::Kind;
    using Space = Place::Space;
    Footprint  out;
    const auto* at = step.at;
    const std::uint64_t n = step.count;

    const auto work = [](std::uint64_t begin, std::uint64_t count) { return Place{Space::work, {}, nullptr, begin, begin + count}; };
    const auto put  = [](std::array<Place, Footprint::most>& list, std::size_t& size, const Place& place) {
        if (place.begin != place.end) list.at(size++) = place;
    };
    const auto read  = [&](const Place& place) { put(out.reads, out.readCount, place); };
    const auto write = [&](const Place& place) { put(out.writes, out.writeCount, place); };
    const auto update = [&](const Place& place) {   // read, then written over
        read(place);
        write(place);
        out.inPlace = true;
    };
    const auto rewrite = [&](std::uint64_t from, std::uint64_t to, std::uint64_t count) {   // may be in place
        if (from == to) update(work(from, count));
        else {
            read(work(from, count));
            write(work(to, count));
        }
    };

    switch (step.kind) {
    case Kind::upload:
        read({Space::host, {}, step.from, 0, n});
        write(work(at[0], n));
        break;
    case Kind::download:
        read(work(at[0], n));
        write({Space::host, {}, step.to, 0, n});
        break;
    case Kind::zero: write(work(at[0], n)); break;
    case Kind::copy:
        read(work(at[0], n == 0 ? 0 : std::uint64_t{at[2]} * (step.tokens - 1) + n));
        write(work(at[1], n == 0 ? 0 : std::uint64_t{at[3]} * (step.tokens - 1) + n));
        break;
    case Kind::save:
        read(work(at[0], n));
        write({Space::store, step.store, nullptr, at[1], std::uint64_t{at[1]} + n});
        break;
    case Kind::restore:
        read({Space::store, step.store, nullptr, at[0], std::uint64_t{at[0]} + n});
        write(work(at[1], n));
        break;
    case Kind::matvec: {
        const auto m = geometry.matrix(step.matrix);
        read(work(at[0], m.columns));
        write(work(at[1], n != 0 ? n : m.rows));
        break;
    }
    case Kind::matmat: {   // the outputs of the tokens, `stride` apart, and what lies between them
        const auto m = geometry.matrix(step.matrix);
        const std::uint64_t stride = at[2] != 0 ? at[2] : m.rows, inputStride = at[3] != 0 ? at[3] : m.columns;
        read(work(at[0], n == 0 ? 0 : inputStride * (n - 1) + m.columns));
        if (at[4] != 0) write(work(at[4], Program::wovenFloats(n, static_cast<std::uint32_t>(m.columns))));   // the inputs, woven for the tiles
        write(work(at[1], n == 0 ? 0 : stride * (n - 1) + m.rows));
        break;
    }
    case Kind::roundBf16:
    case Kind::clampedRelu2: update(work(at[0], n)); break;
    case Kind::fakeQuantFp8: rewrite(at[0], at[1], n); break;
    case Kind::mixStreams:
        read(work(at[0], 3 * n));
        write(work(at[1], n));
        break;
    case Kind::writeStreams:
        read(work(at[0], n));
        update(work(at[1], 3 * n));
        break;
    case Kind::rmsNorm:
        rewrite(at[0], at[1], n);
        write(work(at[2], (step.exact ? 2 : 1) * ((n + 63) / 64)));
        break;
    case Kind::layerNorm:
        rewrite(at[0], at[1], n);
        write(work(at[2], 2 * ((n + 63) / 64)));
        break;
    case Kind::add:
        read(work(at[0], n));
        update(work(at[1], n));
        break;
    case Kind::fp8Rows: {
        const std::uint64_t block = at[3];
        read(work(at[0], n * block));
        write(work(at[1], n * (block / 4)));
        write(work(at[2], n));
        break;
    }
    case Kind::indexerScores: {
        const std::uint64_t heads = at[5], width = at[6];
        read(work(at[0], n * (width / 4)));
        read(work(at[1], n));
        read(work(at[2], heads * width));
        read(work(at[3], heads));
        write(work(at[4], n));
        break;
    }
    case Kind::topK:
        read(work(at[0], n));
        write(work(at[1], Program::topKScratch(step.count)));
        write(work(at[2], at[3]));
        break;
    case Kind::shortlist:
        read(work(at[0], n));
        write(work(at[1], Program::shortlistFloats(at[2])));
        break;
    case Kind::sparseAttend: {
        const std::uint64_t heads = step.gdp.heads, width = step.gdp.valueDim, rows = step.gdp.updates;
        read(work(at[0], heads * width));
        read(work(at[1], rows * (width / 4)));
        read(work(at[2], rows * 2));
        read(work(at[3], rows * (width / 4)));
        read(work(at[4], rows * 2));
        if (at[5] != Program::everyPosition) read(work(at[5], n));
        write(work(at[6], heads * (n + 1)));
        write(work(at[7], heads * width));
        break;
    }
    case Kind::route:
        read(work(at[0], n * step.tokens));
        read(work(at[1], n));
        write(work(at[2], 3 * std::uint64_t{step.gdp.heads} * step.tokens));
        if ((step.gdp.keyDim & Program::routeImposed) != 0) {
            read(work(at[2], step.gdp.heads));
            out.inPlace = true;
        }
        if (step.gdp.valueDim != 0) {   // the flag of the program, which a stopping one also reads
            write(work(0, 1));
            out.inPlace = out.inPlace || stopping;
        }
        break;
    case Kind::routedProducts:
        read(work(at[0], 3 * n));
        read(work(at[1], geometry.latent));
        write(work(at[2], n * geometry.hidden));
        write(work(at[3], n * geometry.latent));
        write(work(at[4], Program::routedScratch(step.count)));
        if (at[5] != 0) {
            write(work(at[5], n));
            update(work(at[6], 1));
            out.inPlace = true;
        }
        break;
    case Kind::groupedProducts:
        read(work(at[0], 3 * std::uint64_t{at[5]}));
        read(work(at[1], 2 * n));
        read(work(at[2], std::uint64_t{at[6]} * geometry.latent));
        write(work(at[3], n * geometry.hidden));
        write(work(at[4], std::uint64_t{at[7]} * geometry.latent));
        break;
    case Kind::mixExperts: {
        const std::uint64_t k = at[3];
        read(work(at[0] + 2 * k, k));
        read(work(at[1], k * n));
        write(work(at[2], n));
        break;
    }
    case Kind::gdpConvolve:
        read(work(at[0], n * step.tokens));
        update(work(at[1], 3 * n));
        write(work(at[2], n * step.tokens));
        break;
    case Kind::gdpRecur: {
        const auto&         z     = step.gdp;
        const std::uint64_t heads = z.heads, keys = heads * z.keyDim, values = heads * z.valueDim, others = std::uint64_t{step.tokens} - 1;
        update(work(at[0], values * z.keyDim));
        read(work(at[1], others * at[6] + keys));
        read(work(at[2], others * at[6] + keys * z.updates));
        read(work(at[3], others * at[6] + values * z.updates));
        read(work(at[4], others * at[7] + heads * (1 + std::uint64_t{z.updates})));
        write(work(at[5], values * step.tokens));
        break;
    }
    case Kind::gdpGate: {
        const std::uint64_t width = std::uint64_t{step.gdp.heads} * step.gdp.valueDim * step.tokens;
        read(work(at[0], width));
        read(work(at[1], width));
        write(work(at[2], width));
        break;
    }
    case Kind::mark:
    case Kind::milestone: break;
    }
    if (stopping && computes(step.kind)) read(work(0, 1));
    return out;
}

void verify(const Program::Step& step, const Geometry& geometry, bool stopping) {
    using Kind       = Program::Kind;
    using Space      = Place::Space;
    const auto  n    = step.count;
    const auto* at   = step.at;
    const auto  need = [](bool holds, const char* otherwise) {
        if (!holds) throw std::runtime_error(otherwise);
    };
    need(step.tokens != 0, "a step needs a token");
    switch (step.kind) {
    case Kind::fakeQuantFp8: need(at[2] != 0 && n % at[2] == 0, "FP8 rounding goes by whole blocks"); break;
    case Kind::copy: need(step.tokens == 1 || (at[2] >= n && at[3] >= n), "the rows of a copy overlap"); break;
    case Kind::fp8Rows: need(at[3] != 0 && at[3] % 4 == 0, "an FP8 cache goes by blocks of a multiple of 4 values"); break;
    case Kind::topK: need(at[3] != 0 && at[3] <= n, "a selection keeps between one and all of its scores"); break;
    case Kind::indexerScores: need(at[6] != 0 && at[6] % 4 == 0, "an indexer reads keys of a multiple of 4 values"); break;
    case Kind::sparseAttend:
        need(n != 0 && step.gdp.valueDim != 0 && step.gdp.valueDim % 8 == 0, "sparse attention needs positions, and keys of a multiple of 8 values");
        need(at[5] == Program::everyPosition ? n == step.gdp.updates : n <= step.gdp.updates, "sparse attention over more positions than the cache holds");
        break;
    case Kind::route:
        need(step.gdp.heads != 0 && step.gdp.heads <= n && n <= 1024, "a router chooses between one and all of its experts, at most 1024");
        need(step.tokens == 1 || (step.gdp.keyDim & Program::routeImposed) == 0, "the experts are given for one token at a time");
        break;
    case Kind::gdpRecur: need(step.gdp.keyDim != 0 && step.gdp.keyDim <= 256 && step.gdp.keyDim % 8 == 0, "a recurrence needs keys of a multiple of 8 values, at most 256"); break;
    case Kind::groupedProducts: need(at[5] != 0 && n != 0 && step.from != nullptr, "grouped experts need a job and a use"); break;
    case Kind::mark: need(n < Program::parts, "a program marks too many parts"); break;
    case Kind::matmat:
        need(at[2] == 0 || at[2] >= geometry.matrix(step.matrix).rows, "the outputs of a product of several tokens overlap");
        need(at[3] == 0 || at[3] >= geometry.matrix(step.matrix).columns, "the inputs of a product of several tokens overlap");
        break;
    default: break;
    }

    const Footprint touched = footprint(step, geometry, stopping);
    const auto      inside  = [&](const Place& p) {
        const std::uint64_t size = p.space == Space::host ? p.end : p.space == Space::work ? geometry.workFloats : geometry.stores.at(p.store.value);
        need(p.begin <= p.end && p.end <= size, "a step of the program leaves its buffer");
    };
    const auto meet = [](const Place& a, const Place& b) {
        return a.space != Space::host && a.space == b.space && a.store.value == b.store.value && a.begin < b.end && b.begin < a.end;
    };
    for (const Place& p : touched.read()) inside(p);
    for (const Place& p : touched.written()) inside(p);
    for (std::size_t w = 0; w < touched.writeCount; ++w) {
        const Place& output = touched.writes[w];
        for (std::size_t other = 0; other < w; ++other) need(!meet(output, touched.writes[other]), "a step of the program writes over what it reads");
        // In place, each value or block is read before it is written: the two ranges are then the same. Of a GDP step only the state is
        // (its first output), and of a router only the flag.
        std::size_t allowed = touched.inPlace ? touched.readCount : 0;
        if (step.kind == Kind::gdpConvolve || step.kind == Kind::gdpRecur) allowed = w == 0 ? 1 : 0;
        if (step.kind == Kind::route && output.end > 1) allowed = 0;
        for (const Place& input : touched.read()) {
            if (!meet(output, input)) continue;
            need(allowed > 0 && input.begin == output.begin && input.end == output.end, "a step of the program writes over what it reads");
            --allowed;
        }
    }
}

segment::Segment segmentOf(const Program& program, const Geometry& geometry, std::uint64_t sessionFloats) {
    constexpr std::uint64_t bytes = sizeof(float);
    const std::uint64_t     session = std::min(sessionFloats, geometry.workFloats);
    segment::Segment        out;
    out.buffers = {{"session state", session * bytes, segment::Lifetime::session}, {"scratch", (geometry.workFloats - session) * bytes, segment::Lifetime::scratch}};
    for (std::size_t s = 0; s < geometry.stores.size(); ++s) out.buffers.push_back({"store " + std::to_string(s), geometry.stores[s] * bytes, segment::Lifetime::session});
    std::vector<Footprint> touched;
    touched.reserve(program.steps().size());
    for (const auto& step : program.steps()) touched.push_back(footprint(step, geometry, program.stops()));
    // The memory of the host is one address space: pointers whose floats overlap are one buffer, or the order between them
    // would be lost.
    struct Span {
        std::uintptr_t begin, end;
    };
    std::vector<Span> hosts;
    const auto        addressOf = [](const Place& place) { return reinterpret_cast<std::uintptr_t>(place.host) + static_cast<std::uintptr_t>(place.begin * bytes); };
    for (const Footprint& f : touched)
        for (const auto list : {f.read(), f.written()})
            for (const Place& place : list)
                if (place.space == Place::Space::host) hosts.push_back({addressOf(place), addressOf(place) + static_cast<std::uintptr_t>((place.end - place.begin) * bytes)});
    std::sort(hosts.begin(), hosts.end(), [](const Span& a, const Span& b) { return a.begin < b.begin; });
    std::vector<Span> merged;
    for (const Span& span : hosts)
        if (!merged.empty() && span.begin < merged.back().end) merged.back().end = std::max(merged.back().end, span.end);
        else merged.push_back(span);
    const auto firstHost = static_cast<segment::BufferId>(out.buffers.size());
    for (std::size_t h = 0; h < merged.size(); ++h) out.buffers.push_back({"host " + std::to_string(h), merged[h].end - merged[h].begin, segment::Lifetime::host});
    const auto hostRange = [&](const Place& place) {
        const auto address = addressOf(place);
        const auto after   = std::upper_bound(merged.begin(), merged.end(), address, [](std::uintptr_t a, const Span& s) { return a < s.begin; });
        const auto index   = static_cast<std::size_t>(after - merged.begin()) - 1;
        const std::uint64_t offset = address - merged[index].begin;
        return segment::Range{static_cast<segment::BufferId>(firstHost + index), offset, offset + (place.end - place.begin) * bytes};
    };
    const auto add = [&](std::vector<segment::Range>& list, const Place& place) {
        switch (place.space) {
        case Place::Space::host: list.push_back(hostRange(place)); return;
        case Place::Space::store: list.push_back({static_cast<segment::BufferId>(2 + place.store.value), place.begin * bytes, place.end * bytes}); return;
        case Place::Space::work:   // the two halves of the working memory are two buffers
            if (place.begin < session) list.push_back({0, place.begin * bytes, std::min(place.end, session) * bytes});
            if (place.end > session) list.push_back({1, (std::max(place.begin, session) - session) * bytes, (place.end - session) * bytes});
            return;
        }
    };
    out.nodes.reserve(program.steps().size());
    for (std::size_t i = 0; i < program.steps().size(); ++i) {
        const auto&   step = program.steps()[i];
        segment::Node node;
        node.operation = nameOf(step.kind);
        node.inPlace   = touched[i].inPlace;
        for (const Place& place : touched[i].read()) add(node.reads, place);
        for (const Place& place : touched[i].written()) add(node.writes, place);
        if (step.kind == Program::Kind::roundBf16 || (step.kind == Program::Kind::matvec && step.at[2] != 0) || (step.kind == Program::Kind::matmat && step.at[5] != 0)) node.arithmetic.rounding = segment::Rounding::bf16;
        if (step.kind == Program::Kind::fakeQuantFp8 || step.kind == Program::Kind::fp8Rows) node.arithmetic.rounding = segment::Rounding::fp8;
        if (step.kind == Program::Kind::matvec) node.arithmetic.sumsMayReorder = geometry.matrix(step.matrix).sumsMayReorder;
        if (step.kind == Program::Kind::matmat) node.arithmetic.sumsMayReorder = step.at[6] != 0 || geometry.matrix(step.matrix).sumsMayReorder;   // the sums of matvec, unless told otherwise
        out.nodes.push_back(std::move(node));
    }
    return out;
}

}   // namespace lm::compute
