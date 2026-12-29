// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — kernels of HIP and CUDA
// Role: The steps of a program between its products: residual streams, norms, GDP mixer, FP8 cache, sparse attention, routing.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: One kernel per step, or per pass of a step, with the arithmetic and the order of the sums of the shader of the same name; each reads its flag first (a stopped program computes nothing). What each touches is what footprint() declares

// A sum in order waits for each of its terms: the loads go AHEAD at a time before it, so that it waits once for them all
// (docs/adr/0084). The order of the sums stays, and so do the bits.
constexpr uint AHEAD = 16u;

KERNEL roundValues(const uint* flag, float* x, uint count) {
    const uint i = itemIndex();
    if (i < count && !stopped(flag)) x[i] = roundBf16(x[i]);
}

KERNEL clampedRelu2(const uint* flag, uint* x, uint count, const uint* table) {
    const uint i = itemIndex();
    if (i >= count || stopped(flag)) return;
    const uint bits = x[i];
    x[i]            = (bits >> 31) != 0u ? 0u : table[bits >> 16];
}

KERNEL addTo(const uint* flag, const float* from, float* to, uint count) {
    const uint i = itemIndex();
    if (i < count && !stopped(flag)) to[i] += from[i];
}

// --- Residual streams ---------------------------------------------------------------------------------------------------

struct Factors {
    float write[3], retention[3];
};

KERNEL mixStreams(const uint* flag, const float* streams, float* y, uint dim, Factors f) {
    const uint i = itemIndex();
    if (i >= dim || stopped(flag)) return;
    float mix = fmaf(f.write[0], streams[i], 0.0f);
    mix       = fmaf(f.write[1], streams[static_cast<size_t>(dim) + i], mix);
    mix       = fmaf(f.write[2], streams[2 * static_cast<size_t>(dim) + i], mix);
    y[i]      = roundBf16(mix);
}

KERNEL writeStreams(const uint* flag, const float* update, float* streams, uint dim, Factors f) {
    const uint i = itemIndex();
    if (i >= dim || stopped(flag)) return;
    for (uint k = 0u; k < 3u; ++k) {
        float&      at   = streams[k * static_cast<size_t>(dim) + i];
        const float kept = at * f.retention[k];
        at               = roundBf16(fmaf(update[i], f.write[k], kept));
    }
}

// --- Norms --------------------------------------------------------------------------------------------------------------

KERNEL rmsNormSums(const uint* flag, const float* x, float* partials, uint count) {
    const uint b = itemIndex();
    if (b * 64u >= count || stopped(flag)) return;
    float      sum = 0.0f;
    const uint end = least(count, b * 64u + 64u);
    uint       v   = b * 64u;
    for (; v + AHEAD <= end; v += AHEAD) {
        float each[AHEAD];
        for (uint k = 0u; k < AHEAD; ++k) each[k] = x[v + k];
        for (uint k = 0u; k < AHEAD; ++k) sum += each[k] * each[k];
    }
    for (; v < end; ++v) sum += x[v] * x[v];
    partials[b] = sum;
}

KERNEL rmsNorm(const uint* flag, const uint* gain, const float* x, float* y, const float* partials, uint count, float epsilon) {
    const uint i = itemIndex();
    if (i >= count || stopped(flag)) return;
    float      sum    = 0.0f;
    const uint blocks = (count + 63u) / 64u;
    uint       b      = 0u;
    for (; b + AHEAD <= blocks; b += AHEAD) {
        float each[AHEAD];
        for (uint k = 0u; k < AHEAD; ++k) each[k] = partials[b + k];
        for (uint k = 0u; k < AHEAD; ++k) sum += each[k];
    }
    for (; b < blocks; ++b) sum += partials[b];
    const float inverse = rsqrtf(sum / static_cast<float>(count) + epsilon);
    y[i]                = roundBf16(x[i] * inverse * halfAt(gain, i));
}

// `pass` 0: the sum of each block of 64 values; 1: that of the squares of what is left without the mean.
KERNEL layerNormSums(const uint* flag, const float* x, float* partials, uint count, uint pass) {
    const uint b = itemIndex(), blocks = (count + 63u) / 64u;
    if (b >= blocks || stopped(flag)) return;
    float mean = 0.0f;
    if (pass == 1u) {
        for (uint k = 0u; k < blocks; ++k) mean += partials[k];
        mean /= static_cast<float>(count);
    }
    float sum = 0.0f;
    for (uint v = b * 64u; v < least(count, b * 64u + 64u); ++v) {
        const float left = x[v] - mean;
        sum += pass == 0u ? left : left * left;
    }
    partials[pass * blocks + b] = sum;
}

// `constants`: `count` gains, then as many biases.
KERNEL layerNorm(const uint* flag, const uint* constants, const float* x, float* y, const float* partials, uint count, float epsilon) {
    const uint i = itemIndex(), blocks = (count + 63u) / 64u;
    if (i >= count || stopped(flag)) return;
    float mean = 0.0f, variance = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        mean += partials[b];
        variance += partials[blocks + b];
    }
    mean /= static_cast<float>(count);
    const float inverse = rsqrtf(variance / static_cast<float>(count) + epsilon);
    y[i]                = roundBf16((x[i] - mean) * inverse * halfAt(constants, i) + halfAt(constants, count + i));
}

// --- GDP mixer ----------------------------------------------------------------------------------------------------------

KERNEL gdpConvolve(const uint* flag, const uint* filter, const float* raw, float* state, float* y, uint channels) {
    const uint c = itemIndex();
    if (c >= channels || stopped(flag)) return;
    float* const kept = state + static_cast<size_t>(c) * 3u;
    const float  s0 = kept[0], s1 = kept[1], s2 = kept[2], value = raw[c];
    float        acc = s0 * halfAt(filter, 4u * c);
    acc += s1 * halfAt(filter, 4u * c + 1u);
    acc += s2 * halfAt(filter, 4u * c + 2u);
    acc += value * halfAt(filter, 4u * c + 3u);
    y[c]    = roundBf16(acc / (1.0f + expf(-acc)));
    kept[0] = s1;
    kept[1] = s2;
    kept[2] = value;
}

struct GdpSizes {
    uint heads, keyDim, valueDim, updates;
};

// log(1 + x) without losing a small x in the addition.
__device__ __forceinline__ float logOnePlus(float x) {
    const float u = 1.0f + x;
    const float d = u - 1.0f;
    return d == 0.0f ? x : logf(u) * (x / d);
}
__device__ __forceinline__ float inverseNorm(const float* at, uint count) {
    float sum = 0.0f;
    for (uint first = 0u; first < count; first += 8u) {
        float each[8];
        for (uint i = 0u; i < 8u; ++i) each[i] = at[first + i];
        for (uint i = 0u; i < 8u; ++i) sum += each[i] * each[i];
    }
    return rsqrtf(sum + 1e-6f);
}

// `parameters`: aLog then dtBias, one float per head. `logits`: those of the decay, one per head, then of beta, heads x updates.
KERNEL gdpRecur(const uint* flag, const float* parameters, float* memory, const float* query, const float* keys, const float* values, const float* logits, float* y, GdpSizes z) {
    const uint index = itemIndex();
    if (index >= z.heads * z.valueDim || stopped(flag)) return;
    const uint   head = index / z.valueDim, v = index % z.valueDim;
    float* const kept  = memory + static_cast<size_t>(index) * z.keyDim;
    const float  t     = logits[head] + parameters[z.heads + head];
    const float  plus  = t <= 20.0f ? logOnePlus(expf(t)) : t;
    const float  decay = expf(-expf(parameters[head]) * plus);
    // One pass over the row per update, and one for the query: each makes the row what the update before it asks, and reads it
    // with the key of the next. Keys are a multiple of 8 values.
    const float* key     = nullptr;
    float        inverse = 0.0f, residue = 0.0f, read = 0.0f;
    for (uint j = 0u; j <= z.updates; ++j) {
        const uint         update      = head * z.updates + j;
        const float* const next        = j < z.updates ? keys + static_cast<size_t>(update) * z.keyDim : query + static_cast<size_t>(head) * z.keyDim;
        const float        nextInverse = inverseNorm(next, z.keyDim);
        read                           = 0.0f;
        for (uint first = 0u; first < z.keyDim; first += 8u) {
            float row[8], coming[8];
            for (uint i = 0u; i < 8u; ++i) row[i] = kept[first + i];
            for (uint i = 0u; i < 8u; ++i) coming[i] = next[first + i];
            if (j == 0u)
                for (uint i = 0u; i < 8u; ++i) row[i] = row[i] * decay;
            else {
                float done[8];
                for (uint i = 0u; i < 8u; ++i) done[i] = key[first + i];
                for (uint i = 0u; i < 8u; ++i) row[i] += residue * (done[i] * inverse);
            }
            for (uint i = 0u; i < 8u; ++i) read += row[i] * (coming[i] * nextInverse);
            for (uint i = 0u; i < 8u; ++i) kept[first + i] = row[i];
        }
        if (j == z.updates) break;
        const float value = values[static_cast<size_t>(update) * z.valueDim + v];
        const float beta  = 1.0f / (1.0f + expf(-logits[z.heads + update]));
        residue           = beta * (value - read);
        key               = next;
        inverse           = nextInverse;
    }
    y[index] = roundBf16(read * rsqrtf(static_cast<float>(z.keyDim)));
}

KERNEL gdpGate(const uint* flag, const uint* gain, const float* read, const float* gate, float* y, uint heads, uint valueDim, float epsilon) {
    const uint i = itemIndex();
    if (i >= heads * valueDim || stopped(flag)) return;
    const auto gated = [&](uint at) {
        const float g = gate[at];
        return read[at] * (g / (1.0f + expf(-g)));
    };
    const uint first = i - i % valueDim;
    float      sum   = 0.0f;
    for (uint v = 0u; v < valueDim; ++v) {
        const float x = gated(first + v);
        sum += x * x;
    }
    const float inverse = rsqrtf(sum / static_cast<float>(valueDim) + epsilon);
    y[i]                = roundBf16(gated(i) * inverse * halfAt(gain, i));
}

// --- FP8 cache and sparse attention ----------------------------------------------------------------------------------------

__device__ __forceinline__ uint encodeE4M3(float value) {
    const float rounded = roundE4M3(fabsf(value));
    const uint  sign    = bitsOf(value) >> 31 << 7;
    if (rounded == 0.0f) return sign;
    if (rounded < 0.015625f) return sign | static_cast<uint>(rintf(rounded * 512.0f));
    const uint bits = bitsOf(rounded);
    return sign | (((bits >> 23) - 120u) << 3) | ((bits >> 20) & 7u);
}

KERNEL fp8Rows(const uint* flag, const float* x, uint* codes, float* scales, uint blocks, uint block) {
    const uint b = itemIndex();
    if (b >= blocks || stopped(flag)) return;
    const float* const from = x + static_cast<size_t>(b) * block;
    float              amax = 0.0f;
    for (uint i = 0u; i < block; ++i) amax = fmaxf(amax, fabsf(from[i]));
    const float scale = fp8Scale(amax), inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
    scales[b] = scale;
    for (uint w = 0u; w < block / 4u; ++w) {
        uint word = 0u;
        for (uint i = 0u; i < 4u; ++i)
            if (scale != 0.0f) word |= encodeE4M3(from[w * 4u + i] * inverse) << (8u * i);
        codes[static_cast<size_t>(b) * (block / 4u) + w] = word;
    }
}

KERNEL indexerScores(const uint* flag, const byte* codes, const float* scales, const float* queries, const float* weights, float* y, uint positions, uint heads, uint width, float headScale) {
    const uint j = itemIndex();
    if (j >= positions || stopped(flag)) return;
    const byte* const key   = codes + static_cast<size_t>(j) * width;
    const float       scale = scales[j];
    float             score = 0.0f;
    for (uint h = 0u; h < heads; ++h) {
        float dot = 0.0f;
        for (uint first = 0u; first < width; first += 4u) {
            float q[4];
            byte  codes_[4];
            for (uint i = 0u; i < 4u; ++i) codes_[i] = key[first + i];
            for (uint i = 0u; i < 4u; ++i) q[i] = queries[h * width + first + i];
            for (uint i = 0u; i < 4u; ++i) dot += q[i] * (e4m3(codes_[i]) * scale);
        }
        score += (weights[h] * headScale) * fmaxf(0.0f, dot);
    }
    y[j] = score;
}

// The bits of a score in an order of unsigned integers.
__device__ __forceinline__ uint scoreKey(uint bits) {
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;   // -0 and +0 are equal
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

// The k highest scores, by a radix search of the threshold, highest byte first. `scratch`: a histogram (256), the prefix of the
// threshold, how many are left to take at it, a spare word, then per block of 64 its counts above and at the threshold.
KERNEL topKCount(const uint* flag, const uint* scores, uint* scratch, uint count, uint byteIndex) {
    const uint i = itemIndex();
    if (i >= count || stopped(flag)) return;
    const uint value = scoreKey(scores[i]), shift = byteIndex * 8u;
    if (byteIndex != 3u && (value >> (shift + 8u)) != (scratch[256] >> (shift + 8u))) return;
    atomicAdd(&scratch[(value >> shift) & 0xFFu], 1u);
}
KERNEL topKPick(const uint* flag, uint* scratch, uint k, uint byteIndex) {
    if (itemIndex() != 0u || stopped(flag)) return;
    uint left = byteIndex == 3u ? k : scratch[257], bin = 255u;
    while (bin > 0u && scratch[bin] < left) {
        left -= scratch[bin];
        --bin;
    }
    scratch[256] = (byteIndex == 3u ? 0u : scratch[256]) | (bin << (byteIndex * 8u));
    scratch[257] = left;
    for (uint b = 0u; b < 256u; ++b) scratch[b] = 0u;
}
KERNEL topKClear(const uint* flag, uint* scratch) {
    const uint i = itemIndex();
    if (i < 256u && !stopped(flag)) scratch[i] = 0u;
}
KERNEL topKBlocks(const uint* flag, const uint* scores, uint* scratch, uint count) {
    const uint b = itemIndex();
    if (b >= (count + 63u) / 64u || stopped(flag)) return;
    uint above = 0u, equal = 0u;
    for (uint j = b * 64u; j < least(count, b * 64u + 64u); ++j) {
        const uint value = scoreKey(scores[j]);
        above += value > scratch[256] ? 1u : 0u;
        equal += value == scratch[256] ? 1u : 0u;
    }
    scratch[259u + 2u * b]      = above;
    scratch[259u + 2u * b + 1u] = equal;
}
KERNEL topKOffsets(const uint* flag, uint* scratch, uint count) {
    if (itemIndex() != 0u || stopped(flag)) return;
    const uint ties = scratch[257];
    uint       taken = 0u, seen = 0u;
    for (uint b = 0u; b < (count + 63u) / 64u; ++b) {
        uint* const here  = scratch + 259u + 2u * b;
        const uint  above = here[0], equal = here[1], kept = seen < ties ? least(equal, ties - seen) : 0u;
        here[0] = taken;   // where the block writes
        here[1] = kept;    // how many of its ties it takes
        taken += above + kept;
        seen += equal;
    }
}
KERNEL topKWrite(const uint* flag, const uint* scores, const uint* scratch, uint* y, uint count) {
    const uint b = itemIndex();
    if (b >= (count + 63u) / 64u || stopped(flag)) return;
    uint to = scratch[259u + 2u * b], ties = scratch[259u + 2u * b + 1u];
    for (uint j = b * 64u; j < least(count, b * 64u + 64u); ++j) {
        const uint value = scoreKey(scores[j]);
        if (value > scratch[256]) y[to++] = j;
        else if (value == scratch[256] && ties > 0u) {
            y[to++] = j;
            --ties;
        }
    }
}

struct AttendSizes {
    uint heads, width, count;   // width: of a key and of a value, a multiple of 8, one scale per half
};
// `selected` is null when every position is attended.
__device__ __forceinline__ uint positionOf(const uint* selected, uint n) { return selected == nullptr ? n : selected[n]; }

KERNEL sparseScores(const uint* flag, const float* queries, const byte* codes, const float* scales, const uint* selected, float* scratch, AttendSizes z) {
    const uint index = itemIndex();
    if (index >= z.heads * z.count || stopped(flag)) return;
    const uint         h = index / z.count, j = positionOf(selected, index % z.count);
    const float* const query = queries + static_cast<size_t>(h) * z.width;
    const byte* const  key   = codes + static_cast<size_t>(j) * z.width;
    float              dot   = 0.0f;
    const float        halves[2] = {scales[2u * j], scales[2u * j + 1u]};
    for (uint first = 0u; first < z.width; first += 8u) {
        float q[8];
        byte  code[8];
        for (uint i = 0u; i < 8u; ++i) code[i] = key[first + i];
        for (uint i = 0u; i < 8u; ++i) q[i] = query[first + i];
        for (uint i = 0u; i < 8u; ++i) dot += q[i] * (e4m3(code[i]) * halves[first + i >= z.width / 2u ? 1u : 0u]);
    }
    scratch[index] = dot * (1.0f / sqrtf(static_cast<float>(z.width)));
}
KERNEL sparseWeights(const uint* flag, float* scratch, AttendSizes z) {
    const uint h = itemIndex();
    if (h >= z.heads || stopped(flag)) return;
    float* const row     = scratch + static_cast<size_t>(h) * z.count;
    float        highest = row[0], total = 0.0f;
    for (uint first = 0u; first < z.count; first += AHEAD) {
        float each[AHEAD];
        for (uint n = 0u; n < AHEAD; ++n) each[n] = row[least(first + n, z.count - 1u)];
        for (uint n = 0u; n < AHEAD; ++n) highest = fmaxf(highest, each[n]);
    }
    for (uint first = 0u; first < z.count; first += AHEAD) {
        float each[AHEAD];
        for (uint n = 0u; n < AHEAD; ++n) each[n] = row[least(first + n, z.count - 1u)];
        for (uint n = 0u; n < AHEAD && first + n < z.count; ++n) {
            const float weight = expf(each[n] - highest);
            total += weight;
            row[first + n] = roundBf16(weight);
        }
    }
    scratch[static_cast<size_t>(z.heads) * z.count + h] = total;
}
KERNEL sparseSums(const uint* flag, const byte* codes, const float* scales, const uint* selected, const float* scratch, float* y, AttendSizes z) {
    const uint index = itemIndex();
    if (index >= z.heads * z.width || stopped(flag)) return;
    const uint h = index / z.width, i = index % z.width, half = i >= z.width / 2u ? 1u : 0u;
    float      sum = 0.0f;
    for (uint first = 0u; first < z.count; first += AHEAD) {
        float weight[AHEAD], scale[AHEAD];
        uint  at[AHEAD];
        byte  code[AHEAD];
        for (uint n = 0u; n < AHEAD; ++n) weight[n] = scratch[static_cast<size_t>(h) * z.count + least(first + n, z.count - 1u)];
        for (uint n = 0u; n < AHEAD; ++n) at[n] = positionOf(selected, least(first + n, z.count - 1u));
        for (uint n = 0u; n < AHEAD; ++n) code[n] = codes[static_cast<size_t>(at[n]) * z.width + i];
        for (uint n = 0u; n < AHEAD; ++n) scale[n] = scales[2u * at[n] + half];
        for (uint n = 0u; n < AHEAD; ++n)
            if (weight[n] != 0.0f && first + n < z.count) sum += weight[n] * (e4m3(code[n]) * scale[n]);
    }
    y[index] = roundBf16(sum * (1.0f / scratch[static_cast<size_t>(z.heads) * z.count + h]));
}

// --- Routing --------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

struct RouteSizes {
    uint  experts, k, scoreSpace;   // scoreSpace 1: the biases are added to the sigmoid of the logits
    float scale;                    // of the weights
    uint  halt;                     // what a missing expert writes in float 0 of the working memory; 0: nothing
};

// One workgroup. `chosen`: k experts, then their k slots, then their k weights.
KERNEL routeExperts(const uint* flag, uint* work, const float* biases, const float* logitsIn, const uint* table, uint* chosen, RouteSizes z) {
    constexpr uint   none = 0xFFFFFFFFu;
    __shared__ float logits[1024], scores[1024];
    __shared__ uint  candidates[GROUP];   // the best of each invocation's share for one pick
    if (stopped(flag)) return;
    const uint me = threadIdx.x;
    // `e` comes before `of` in the order of decreasing scores, then increasing indices.
    const auto before = [&](uint e, uint of) { return scores[e] > scores[of] || (scores[e] == scores[of] && e < of); };
    for (uint e = me; e < z.experts; e += GROUP) {
        logits[e] = logitsIn[e];
        scores[e] = (z.scoreSpace != 0u ? sigmoid(logitsIn[e]) : logitsIn[e]) + biases[e];
    }
    __syncthreads();
    uint  last    = none;
    float total   = 0.0f;
    bool  missing = false;
    for (uint pick = 0u; pick < z.k; ++pick) {
        uint best = none;
        for (uint e = me; e < z.experts; e += GROUP)
            if ((last == none || before(last, e)) && (best == none || before(e, best))) best = e;
        candidates[me] = best;
        __syncthreads();
        best = none;
        for (uint i = 0u; i < GROUP; ++i)
            if (candidates[i] != none && (best == none || before(candidates[i], best))) best = candidates[i];
        __syncthreads();   // the candidates are read before the next pick writes them
        last = best;
        if (me != 0u || best == none) continue;   // no order between scores that are not numbers
        const float weight = sigmoid(logits[best]);
        total += weight;
        chosen[pick]             = best;
        chosen[z.k + pick]       = table[best];
        chosen[2u * z.k + pick]  = bitsOf(weight);
        missing                  = missing || table[best] == none;
    }
    if (me != 0u) return;
    for (uint pick = 0u; pick < z.k; ++pick) chosen[2u * z.k + pick] = bitsOf(floatOf(chosen[2u * z.k + pick]) / total * z.scale);
    if (missing && z.halt != 0u) work[0] = z.halt;
}

KERNEL mixExperts(const uint* flag, const float* weights, const float* outputs, float* y, uint latent, uint experts) {
    const uint i = itemIndex();
    if (i >= latent || stopped(flag)) return;
    float sum = 0.0f;
    for (uint k = 0u; k < experts; ++k) sum += weights[k] * outputs[static_cast<size_t>(k) * latent + i];
    y[i] = roundBf16(sum);
}
