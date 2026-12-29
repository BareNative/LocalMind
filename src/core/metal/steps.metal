// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — Metal kernels
// Role: The steps of a program between its products: residual streams, norms, GDP mixer, FP8 cache, sparse attention, routing.
// Thread: GPU invocations, 64 per threadgroup | Alloc: none
// LLM: One kernel per step, or per pass of a step, with the arithmetic and the order of the sums of hip/steps.hip; each reads its flag first (a stopped program computes nothing). What each touches is what footprint() declares

struct RoundValues {
    device const uint* flag;
    device float* x;
    uint count;
};
KERNEL(roundValues, RoundValues) {
    const uint i = ITEM;
    if (i < a.count && !stopped(a.flag)) a.x[i] = roundBf16(a.x[i]);
}

struct ClampedRelu2 {
    device const uint* flag;
    device uint* x;
    uint count;
    device const uint* table;
};
KERNEL(clampedRelu2, ClampedRelu2) {
    const uint i = ITEM;
    if (i >= a.count || stopped(a.flag)) return;
    const uint bits = a.x[i];
    a.x[i]            = (bits >> 31) != 0u ? 0u : a.table[bits >> 16];
}

struct AddTo {
    device const uint* flag;
    device const float* from;
    device float* to;
    uint count;
};
KERNEL(addTo, AddTo) {
    const uint i = ITEM;
    if (i < a.count && !stopped(a.flag)) a.to[i] += a.from[i];
}

// --- Residual streams ---------------------------------------------------------------------------------------------------

struct Factors {
    float write[3], retention[3];
};

struct MixStreams {
    device const uint* flag;
    device const float* streams;
    device float* y;
    uint dim;
    Factors f;
};
KERNEL(mixStreams, MixStreams) {
    const uint i = ITEM;
    if (i >= a.dim || stopped(a.flag)) return;
    float mix = fma(a.f.write[0], a.streams[i], 0.0f);
    mix       = fma(a.f.write[1], a.streams[ulong(a.dim) + i], mix);
    mix       = fma(a.f.write[2], a.streams[2 * ulong(a.dim) + i], mix);
    a.y[i]      = roundBf16(mix);
}

struct WriteStreams {
    device const uint* flag;
    device const float* update;
    device float* streams;
    uint dim;
    Factors f;
};
KERNEL(writeStreams, WriteStreams) {
    const uint i = ITEM;
    if (i >= a.dim || stopped(a.flag)) return;
    for (uint k = 0u; k < 3u; ++k) {
        device float& at = a.streams[k * ulong(a.dim) + i];
        const float kept = at * a.f.retention[k];
        at               = roundBf16(fma(a.update[i], a.f.write[k], kept));
    }
}

// --- Norms --------------------------------------------------------------------------------------------------------------

struct RmsNormSums {
    device const uint* flag;
    device const float* x;
    device float* partials;
    uint count;
};
KERNEL(rmsNormSums, RmsNormSums) {
    const uint b = ITEM;
    if (b * 64u >= a.count || stopped(a.flag)) return;
    float sum = 0.0f;
    for (uint v = b * 64u; v < min(a.count, b * 64u + 64u); ++v) sum += a.x[v] * a.x[v];
    a.partials[b] = sum;
}

struct RmsNorm {
    device const uint* flag;
    device const uint* gain;
    device const float* x;
    device float* y;
    device const float* partials;
    uint count;
    float epsilon;
};
KERNEL(rmsNorm, RmsNorm) {
    const uint i = ITEM;
    if (i >= a.count || stopped(a.flag)) return;
    float sum = 0.0f;
    for (uint b = 0u; b * 64u < a.count; ++b) sum += a.partials[b];
    const float inverse = rsqrt(sum / float(a.count) + a.epsilon);
    a.y[i]                = roundBf16(a.x[i] * inverse * halfAt(a.gain, i));
}

// `pass` 0: the sum of each block of 64 values; 1: that of the squares of what is left without the mean.
struct LayerNormSums {
    device const uint* flag;
    device const float* x;
    device float* partials;
    uint count;
    uint pass;
};
KERNEL(layerNormSums, LayerNormSums) {
    const uint b = ITEM, blocks = (a.count + 63u) / 64u;
    if (b >= blocks || stopped(a.flag)) return;
    float mean = 0.0f;
    if (a.pass == 1u) {
        for (uint k = 0u; k < blocks; ++k) mean += a.partials[k];
        mean /= float(a.count);
    }
    float sum = 0.0f;
    for (uint v = b * 64u; v < min(a.count, b * 64u + 64u); ++v) {
        const float left = a.x[v] - mean;
        sum += a.pass == 0u ? left : left * left;
    }
    a.partials[a.pass * blocks + b] = sum;
}

// `constants`: `count` gains, then as many biases.
struct LayerNorm {
    device const uint* flag;
    device const uint* constants;
    device const float* x;
    device float* y;
    device const float* partials;
    uint count;
    float epsilon;
};
KERNEL(layerNorm, LayerNorm) {
    const uint i = ITEM, blocks = (a.count + 63u) / 64u;
    if (i >= a.count || stopped(a.flag)) return;
    float mean = 0.0f, variance = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        mean += a.partials[b];
        variance += a.partials[blocks + b];
    }
    mean /= float(a.count);
    const float inverse = rsqrt(variance / float(a.count) + a.epsilon);
    a.y[i]                = roundBf16((a.x[i] - mean) * inverse * halfAt(a.constants, i) + halfAt(a.constants, a.count + i));
}

// --- GDP mixer ----------------------------------------------------------------------------------------------------------

struct GdpConvolve {
    device const uint* flag;
    device const uint* filter;
    device const float* raw;
    device float* state;
    device float* y;
    uint channels;
};
KERNEL(gdpConvolve, GdpConvolve) {
    const uint c = ITEM;
    if (c >= a.channels || stopped(a.flag)) return;
    device float* const kept = a.state + ulong(c) * 3u;
    const float s0 = kept[0], s1 = kept[1], s2 = kept[2], value = a.raw[c];
    float acc = s0 * halfAt(a.filter, 4u * c);
    acc += s1 * halfAt(a.filter, 4u * c + 1u);
    acc += s2 * halfAt(a.filter, 4u * c + 2u);
    acc += value * halfAt(a.filter, 4u * c + 3u);
    a.y[c]    = roundBf16(acc / (1.0f + exp(-acc)));
    kept[0] = s1;
    kept[1] = s2;
    kept[2] = value;
}

struct GdpSizes {
    uint heads, keyDim, valueDim, updates;
};

// log(1 + x) without losing a small x in the addition.
inline float logOnePlus(float x) {
    const float u = 1.0f + x;
    const float d = u - 1.0f;
    return d == 0.0f ? x : log(u) * (x / d);
}
inline float inverseNorm(device const float* at, uint count) {
    float sum = 0.0f;
    for (uint i = 0u; i < count; ++i) sum += at[i] * at[i];
    return rsqrt(sum + 1e-6f);
}

// `parameters`: aLog then dtBias, one float per head. `logits`: those of the decay, one per head, then of beta, heads x updates.
struct GdpRecur {
    device const uint* flag;
    device const float* parameters;
    device float* memory;
    device const float* query;
    device const float* keys;
    device const float* values;
    device const float* logits;
    device float* y;
    GdpSizes z;
};
KERNEL(gdpRecur, GdpRecur) {
    const uint index = ITEM;
    if (index >= a.z.heads * a.z.valueDim || stopped(a.flag)) return;
    const uint head = index / a.z.valueDim, v = index % a.z.valueDim;
    device float* const kept  = a.memory + ulong(index) * a.z.keyDim;
    const float t     = a.logits[head] + a.parameters[a.z.heads + head];
    const float plus  = t <= 20.0f ? logOnePlus(exp(t)) : t;
    const float decay = exp(-exp(a.parameters[head]) * plus);
    float row[256];   // the widest key a row can have
    for (uint k = 0u; k < a.z.keyDim; ++k) row[k] = kept[k] * decay;
    for (uint j = 0u; j < a.z.updates; ++j) {
        const uint update  = head * a.z.updates + j;
        device const float* const key     = a.keys + ulong(update) * a.z.keyDim;
        const float inverse = inverseNorm(key, a.z.keyDim);
        const float value   = a.values[ulong(update) * a.z.valueDim + v];
        const float beta    = 1.0f / (1.0f + exp(-a.logits[a.z.heads + update]));
        float read    = 0.0f;
        for (uint k = 0u; k < a.z.keyDim; ++k) read += row[k] * (key[k] * inverse);
        const float residue = beta * (value - read);
        for (uint k = 0u; k < a.z.keyDim; ++k) row[k] += residue * (key[k] * inverse);
    }
    device const float* const asked   = a.query + ulong(head) * a.z.keyDim;
    const float inverse = inverseNorm(asked, a.z.keyDim);
    float read    = 0.0f;
    for (uint k = 0u; k < a.z.keyDim; ++k) {
        kept[k] = row[k];
        read += row[k] * (asked[k] * inverse);
    }
    a.y[index] = roundBf16(read * rsqrt(float(a.z.keyDim)));
}

inline float gated(float read, float gate) { return read * (gate / (1.0f + exp(-gate))); }

struct GdpGate {
    device const uint* flag;
    device const uint* gain;
    device const float* read;
    device const float* gate;
    device float* y;
    uint heads;
    uint valueDim;
    float epsilon;
};
KERNEL(gdpGate, GdpGate) {
    const uint i = ITEM;
    if (i >= a.heads * a.valueDim || stopped(a.flag)) return;
    const uint first = i - i % a.valueDim;
    float sum   = 0.0f;
    for (uint v = 0u; v < a.valueDim; ++v) {
        const float x = gated(a.read[first + v], a.gate[first + v]);
        sum += x * x;
    }
    const float inverse = rsqrt(sum / float(a.valueDim) + a.epsilon);
    a.y[i]                = roundBf16(gated(a.read[i], a.gate[i]) * inverse * halfAt(a.gain, i));
}

// --- FP8 cache and sparse attention ----------------------------------------------------------------------------------------

inline uint encodeE4M3(float value) {
    const float rounded = roundE4M3(fabs(value));
    const uint sign    = bitsOf(value) >> 31 << 7;
    if (rounded == 0.0f) return sign;
    if (rounded < 0.015625f) return sign | uint(rint(rounded * 512.0f));
    const uint bits = bitsOf(rounded);
    return sign | (((bits >> 23) - 120u) << 3) | ((bits >> 20) & 7u);
}

struct Fp8Rows {
    device const uint* flag;
    device const float* x;
    device uint* codes;
    device float* scales;
    uint blocks;
    uint block;
};
KERNEL(fp8Rows, Fp8Rows) {
    const uint b = ITEM;
    if (b >= a.blocks || stopped(a.flag)) return;
    device const float* const from = a.x + ulong(b) * a.block;
    float amax = 0.0f;
    for (uint i = 0u; i < a.block; ++i) amax = fmax(amax, fabs(from[i]));
    const float scale = fp8Scale(amax), inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
    a.scales[b] = scale;
    for (uint w = 0u; w < a.block / 4u; ++w) {
        uint word = 0u;
        for (uint i = 0u; i < 4u; ++i)
            if (scale != 0.0f) word |= encodeE4M3(from[w * 4u + i] * inverse) << (8u * i);
        a.codes[ulong(b) * (a.block / 4u) + w] = word;
    }
}

struct IndexerScores {
    device const uint* flag;
    device const byte* codes;
    device const float* scales;
    device const float* queries;
    device const float* weights;
    device float* y;
    uint positions;
    uint heads;
    uint width;
    float headScale;
};
KERNEL(indexerScores, IndexerScores) {
    const uint j = ITEM;
    if (j >= a.positions || stopped(a.flag)) return;
    device const byte* const key   = a.codes + ulong(j) * a.width;
    const float scale = a.scales[j];
    float score = 0.0f;
    for (uint h = 0u; h < a.heads; ++h) {
        float dot = 0.0f;
        for (uint i = 0u; i < a.width; ++i) dot += a.queries[h * a.width + i] * (e4m3(key[i]) * scale);
        score += (a.weights[h] * a.headScale) * fmax(0.0f, dot);
    }
    a.y[j] = score;
}

// The bits of a score in an order of unsigned integers.
inline uint scoreKey(uint bits) {
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;   // -0 and +0 are equal
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

// The k highest scores, by a radix search of the threshold, highest byte first. `scratch`: a histogram (256), the prefix of the
// threshold, how many are left to take at it, a spare word, then per block of 64 its counts above and at the threshold.
struct TopKCount {
    device const uint* flag;
    device const uint* scores;
    device uint* scratch;
    uint count;
    uint byteIndex;
};
KERNEL(topKCount, TopKCount) {
    const uint i = ITEM;
    if (i >= a.count || stopped(a.flag)) return;
    const uint value = scoreKey(a.scores[i]), shift = a.byteIndex * 8u;
    if (a.byteIndex != 3u && (value >> (shift + 8u)) != (a.scratch[256] >> (shift + 8u))) return;
    atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(a.scratch) + ((value >> shift) & 0xFFu), 1u, memory_order_relaxed);
}
struct TopKPick {
    device const uint* flag;
    device uint* scratch;
    uint k;
    uint byteIndex;
};
KERNEL(topKPick, TopKPick) {
    if (ITEM != 0u || stopped(a.flag)) return;
    uint left = a.byteIndex == 3u ? a.k : a.scratch[257], bin = 255u;
    while (bin > 0u && a.scratch[bin] < left) {
        left -= a.scratch[bin];
        --bin;
    }
    a.scratch[256] = (a.byteIndex == 3u ? 0u : a.scratch[256]) | (bin << (a.byteIndex * 8u));
    a.scratch[257] = left;
    for (uint b = 0u; b < 256u; ++b) a.scratch[b] = 0u;
}
struct TopKClear {
    device const uint* flag;
    device uint* scratch;
};
KERNEL(topKClear, TopKClear) {
    const uint i = ITEM;
    if (i < 256u && !stopped(a.flag)) a.scratch[i] = 0u;
}
struct TopKBlocks {
    device const uint* flag;
    device const uint* scores;
    device uint* scratch;
    uint count;
};
KERNEL(topKBlocks, TopKBlocks) {
    const uint b = ITEM;
    if (b >= (a.count + 63u) / 64u || stopped(a.flag)) return;
    uint above = 0u, equal = 0u;
    for (uint j = b * 64u; j < min(a.count, b * 64u + 64u); ++j) {
        const uint value = scoreKey(a.scores[j]);
        above += value > a.scratch[256] ? 1u : 0u;
        equal += value == a.scratch[256] ? 1u : 0u;
    }
    a.scratch[259u + 2u * b]      = above;
    a.scratch[259u + 2u * b + 1u] = equal;
}
struct TopKOffsets {
    device const uint* flag;
    device uint* scratch;
    uint count;
};
KERNEL(topKOffsets, TopKOffsets) {
    if (ITEM != 0u || stopped(a.flag)) return;
    const uint ties = a.scratch[257];
    uint taken = 0u, seen = 0u;
    for (uint b = 0u; b < (a.count + 63u) / 64u; ++b) {
        device uint* const here = a.scratch + 259u + 2u * b;
        const uint above = here[0], equal = here[1], kept = seen < ties ? min(equal, ties - seen) : 0u;
        here[0] = taken;   // where the block writes
        here[1] = kept;    // how many of its ties it takes
        taken += above + kept;
        seen += equal;
    }
}
struct TopKWrite {
    device const uint* flag;
    device const uint* scores;
    device const uint* scratch;
    device uint* y;
    uint count;
};
KERNEL(topKWrite, TopKWrite) {
    const uint b = ITEM;
    if (b >= (a.count + 63u) / 64u || stopped(a.flag)) return;
    uint to = a.scratch[259u + 2u * b], ties = a.scratch[259u + 2u * b + 1u];
    for (uint j = b * 64u; j < min(a.count, b * 64u + 64u); ++j) {
        const uint value = scoreKey(a.scores[j]);
        if (value > a.scratch[256]) a.y[to++] = j;
        else if (value == a.scratch[256] && ties > 0u) {
            a.y[to++] = j;
            --ties;
        }
    }
}

struct AttendSizes {
    uint heads, width, count;   // width: of a key and of a value, a multiple of 8, one scale per half
};
// `selected` is null when every position is attended.
inline uint positionOf(device const uint* selected, uint n) { return selected == nullptr ? n : selected[n]; }

struct SparseScores {
    device const uint* flag;
    device const float* queries;
    device const byte* codes;
    device const float* scales;
    device const uint* selected;
    device float* scratch;
    AttendSizes z;
};
KERNEL(sparseScores, SparseScores) {
    const uint index = ITEM;
    if (index >= a.z.heads * a.z.count || stopped(a.flag)) return;
    const uint h = index / a.z.count, j = positionOf(a.selected, index % a.z.count);
    device const float* const query = a.queries + ulong(h) * a.z.width;
    device const byte* const key   = a.codes + ulong(j) * a.z.width;
    float dot   = 0.0f;
    for (uint i = 0u; i < a.z.width; ++i) dot += query[i] * (e4m3(key[i]) * a.scales[2u * j + (i >= a.z.width / 2u ? 1u : 0u)]);
    a.scratch[index] = dot * (1.0f / sqrt(float(a.z.width)));
}
struct SparseWeights {
    device const uint* flag;
    device float* scratch;
    AttendSizes z;
};
KERNEL(sparseWeights, SparseWeights) {
    const uint h = ITEM;
    if (h >= a.z.heads || stopped(a.flag)) return;
    device float* const row = a.scratch + ulong(h) * a.z.count;
    float highest = row[0], total = 0.0f;
    for (uint n = 1u; n < a.z.count; ++n) highest = fmax(highest, row[n]);
    for (uint n = 0u; n < a.z.count; ++n) {
        const float weight = exp(row[n] - highest);
        total += weight;
        row[n] = roundBf16(weight);
    }
    a.scratch[ulong(a.z.heads) * a.z.count + h] = total;
}
struct SparseSums {
    device const uint* flag;
    device const byte* codes;
    device const float* scales;
    device const uint* selected;
    device const float* scratch;
    device float* y;
    AttendSizes z;
};
KERNEL(sparseSums, SparseSums) {
    const uint index = ITEM;
    if (index >= a.z.heads * a.z.width || stopped(a.flag)) return;
    const uint h = index / a.z.width, i = index % a.z.width, upper = i >= a.z.width / 2u ? 1u : 0u;
    float sum = 0.0f;
    for (uint n = 0u; n < a.z.count; ++n) {
        const float weight = a.scratch[ulong(h) * a.z.count + n];
        if (weight == 0.0f) continue;
        const uint j = positionOf(a.selected, n);
        sum += weight * (e4m3(a.codes[ulong(j) * a.z.width + i]) * a.scales[2u * j + upper]);
    }
    a.y[index] = roundBf16(sum * (1.0f / a.scratch[ulong(a.z.heads) * a.z.count + h]));
}

// --- Routing --------------------------------------------------------------------------------------------------------------

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

struct RouteSizes {
    uint  experts, k, scoreSpace;   // scoreSpace 1: the biases are added to the sigmoid of the logits
    float scale;                    // of the weights
    uint halt;                     // what a missing expert writes in float 0 of the working memory; 0: nothing
};

// `e` comes before `of` in the order of decreasing scores, then increasing indices.
inline bool before(threadgroup const float* scores, uint e, uint of) { return scores[e] > scores[of] || (scores[e] == scores[of] && e < of); }

// One threadgroup. `chosen`: k experts, then their k slots, then their k weights.
struct RouteExperts {
    device const uint* flag;
    device uint* work;
    device const float* biases;
    device const float* logitsIn;
    device const uint* table;
    device uint* chosen;
    RouteSizes z;
};
KERNEL(routeExperts, RouteExperts) {
    constexpr uint   none = 0xFFFFFFFFu;
    threadgroup float logits[1024], scores[1024];
    threadgroup uint  candidates[GROUP];   // the best of each invocation's share for one pick
    if (stopped(a.flag)) return;
    for (uint e = me; e < a.z.experts; e += GROUP) {
        logits[e] = a.logitsIn[e];
        scores[e] = (a.z.scoreSpace != 0u ? sigmoid(a.logitsIn[e]) : a.logitsIn[e]) + a.biases[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint last    = none;
    float total   = 0.0f;
    bool  missing = false;
    for (uint pick = 0u; pick < a.z.k; ++pick) {
        uint best = none;
        for (uint e = me; e < a.z.experts; e += GROUP)
            if ((last == none || before(scores, last, e)) && (best == none || before(scores, e, best))) best = e;
        candidates[me] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        best = none;
        for (uint i = 0u; i < GROUP; ++i)
            if (candidates[i] != none && (best == none || before(scores, candidates[i], best))) best = candidates[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);   // the candidates are read before the next pick writes them
        last = best;
        if (me != 0u || best == none) continue;   // no order between scores that are not numbers
        const float weight = sigmoid(logits[best]);
        total += weight;
        a.chosen[pick]             = best;
        a.chosen[a.z.k + pick]       = a.table[best];
        a.chosen[2u * a.z.k + pick]  = bitsOf(weight);
        missing                  = missing || a.table[best] == none;
    }
    if (me != 0u) return;
    for (uint pick = 0u; pick < a.z.k; ++pick) a.chosen[2u * a.z.k + pick] = bitsOf(floatOf(a.chosen[2u * a.z.k + pick]) / total * a.z.scale);
    if (missing && a.z.halt != 0u) a.work[0] = a.z.halt;
}

struct MixExperts {
    device const uint* flag;
    device const float* weights;
    device const float* outputs;
    device float* y;
    uint latent;
    uint experts;
};
KERNEL(mixExperts, MixExperts) {
    const uint i = ITEM;
    if (i >= a.latent || stopped(a.flag)) return;
    float sum = 0.0f;
    for (uint k = 0u; k < a.experts; ++k) sum += a.weights[k] * a.outputs[ulong(k) * a.latent + i];
    a.y[i] = roundBf16(sum);
}
