// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — Direct3D 12 kernels
// Role: The steps of a GPU program that are not products: activation, residual streams, norms, GDP mixer, FP8 cache, selection, sparse attention, routing.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: Each kernel is one step of lm.compute, launched by ComputeStreams.cpp with its arguments in this order; it follows the kernel of the same name in metal/steps.metal, order of sums included. The first address is the flag of a program that may stop. HLSL has no fused operation on floats: mad() may or may not be one, which the rounding to BF16 that follows hides nearly always

#include "shared.hlsl"

struct Counted {
    uint count;
};
ARGUMENTS(Counted);

KERNEL(clampedRelu2) {
    const Words  x     = words1;
    const Floats table = floats2;
    const uint   i     = ITEM;
    if (i >= a_Counted.count || stopped()) return;
    x[i] = asuint(activation(table, asfloat(x[i])));
}

KERNEL(addTo) {
    const Floats from = floats1, to = floats2;
    const uint   i = ITEM;
    if (i < a_Counted.count && !stopped()) to[i] += from[i];
}

// --- Residual streams ---------------------------------------------------------------------------------------------------

struct Streams {
    uint  dim;
    float write0, write1, write2, retention0, retention1, retention2;
};
ARGUMENTS(Streams);

KERNEL(mixStreams) {
    const Floats  streams = floats1, y = floats2;
    const Streams a = a_Streams;
    const uint    i = ITEM;
    if (i >= a.dim || stopped()) return;
    precise float mix = a.write0 * streams[i];
    mix               = mad(a.write1, streams[a.dim + i], mix);
    mix               = mad(a.write2, streams[2u * a.dim + i], mix);
    y[i]              = roundBf16(mix);
}

KERNEL(writeStreams) {
    const Floats  update = floats1, streams = floats2;
    const Streams a = a_Streams;
    const uint    i = ITEM;
    if (i >= a.dim || stopped()) return;
    const float write[3] = {a.write0, a.write1, a.write2}, retention[3] = {a.retention0, a.retention1, a.retention2};
    for (uint k = 0u; k < 3u; ++k) {
        const uint          at   = k * a.dim + i;
        const precise float kept = streams[at] * retention[k];
        streams[at]              = roundBf16(mad(update[i], write[k], kept));
    }
}

// --- Norms --------------------------------------------------------------------------------------------------------------

struct Norm {
    uint  count;
    float epsilon;
};
ARGUMENTS(Norm);

KERNEL(rmsNormSums) {
    const Floats x = floats1, partials = floats2;
    const uint   b = ITEM, count = a_Counted.count;
    if (b * 64u >= count || stopped()) return;
    precise float sum = 0.0f;
    for (uint v = b * 64u; v < min(count, b * 64u + 64u); ++v) sum += x[v] * x[v];
    partials[b] = sum;
}

KERNEL(rmsNorm) {
    const Words  gain = words1;
    const Floats x = floats2, y = floats3, partials = floats4;
    const Norm   a = a_Norm;
    const uint   i = ITEM;
    if (i >= a.count || stopped()) return;
    precise float sum = 0.0f;
    for (uint b = 0u; b * 64u < a.count; ++b) sum += partials[b];
    const float inverse = rsqrt(sum / float(a.count) + a.epsilon);
    y[i]                = roundBf16(x[i] * inverse * bf16At(gain, i));
}

// `pass` 0: the sum of each block of 64 values; 1: that of the squares of what is left without the mean.
struct LayerNormPass {
    uint count, pass;
};
ARGUMENTS(LayerNormPass);
KERNEL(layerNormSums) {
    const Floats        x = floats1, partials = floats2;
    const LayerNormPass a = a_LayerNormPass;
    const uint          b = ITEM, blocks = (a.count + 63u) / 64u;
    if (b >= blocks || stopped()) return;
    precise float mean = 0.0f;
    if (a.pass == 1u) {
        for (uint k = 0u; k < blocks; ++k) mean += partials[k];
        mean /= float(a.count);
    }
    precise float sum = 0.0f;
    for (uint v = b * 64u; v < min(a.count, b * 64u + 64u); ++v) {
        const precise float left = x[v] - mean;
        sum += a.pass == 0u ? left : left * left;
    }
    partials[a.pass * blocks + b] = sum;
}

// `constants`: `count` gains, then as many biases.
KERNEL(layerNorm) {
    const Words  constants = words1;
    const Floats x = floats2, y = floats3, partials = floats4;
    const Norm   a = a_Norm;
    const uint   i = ITEM, blocks = (a.count + 63u) / 64u;
    if (i >= a.count || stopped()) return;
    precise float mean = 0.0f, variance = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        mean += partials[b];
        variance += partials[blocks + b];
    }
    mean /= float(a.count);
    const float         inverse = rsqrt(variance / float(a.count) + a.epsilon);
    const precise float normed  = (x[i] - mean) * inverse * bf16At(constants, i) + bf16At(constants, a.count + i);
    y[i]                        = roundBf16(normed);
}

// --- GDP mixer ----------------------------------------------------------------------------------------------------------

KERNEL(gdpConvolve) {
    const Words  filter = words1;
    const Floats raw = floats2, state = floats3, y = floats4;
    const uint   c = ITEM;
    if (c >= a_Counted.count || stopped()) return;
    const uint    kept = c * 3u;
    const float   s0 = state[kept], s1 = state[kept + 1u], s2 = state[kept + 2u], value = raw[c];
    precise float acc = s0 * bf16At(filter, 4u * c);
    acc += s1 * bf16At(filter, 4u * c + 1u);
    acc += s2 * bf16At(filter, 4u * c + 2u);
    acc += value * bf16At(filter, 4u * c + 3u);
    y[c]             = roundBf16(acc / (1.0f + exp(-acc)));
    state[kept]      = s1;
    state[kept + 1u] = s2;
    state[kept + 2u] = value;
}

struct GdpSizes {
    uint heads, keyDim, valueDim, updates;
};
ARGUMENTS(GdpSizes);

// log(1 + x) without losing a small x in the addition.
float logOnePlus(float x) {
    const precise float u = 1.0f + x;
    const precise float d = u - 1.0f;
    return d == 0.0f ? x : log(u) * (x / d);
}
float inverseNorm(Floats from, uint first, uint count) {
    precise float sum = 0.0f;
    for (uint i = 0u; i < count; ++i) sum += from[first + i] * from[first + i];
    return rsqrt(sum + 1e-6f);
}

// `parameters`: aLog then dtBias, one float per head. `logits`: those of the decay, one per head, then of beta, heads x updates.
KERNEL(gdpRecur) {
    const Floats   parameters = floats1, memory = floats2, query = floats3, keys = floats4, values = floats5, logits = floats6, y = floats7;
    const GdpSizes z = a_GdpSizes;
    const uint     index = ITEM;
    if (index >= z.heads * z.valueDim || stopped()) return;
    const uint          head = index / z.valueDim, v = index % z.valueDim, kept = index * z.keyDim;
    const precise float t     = logits[head] + parameters[z.heads + head];
    const float         plus  = t <= 20.0f ? logOnePlus(exp(t)) : t;
    const float         decay = exp(-exp(parameters[head]) * plus);
    float               row[256];   // the widest key a row can have
    uint                k;
    for (k = 0u; k < z.keyDim; ++k) row[k] = memory[kept + k] * decay;
    for (uint j = 0u; j < z.updates; ++j) {
        const uint    update  = head * z.updates + j, key = update * z.keyDim;
        const float   inverse = inverseNorm(keys, key, z.keyDim);
        const float   value   = values[update * z.valueDim + v];
        const float   beta    = 1.0f / (1.0f + exp(-logits[z.heads + update]));
        precise float read    = 0.0f;
        for (k = 0u; k < z.keyDim; ++k) read += row[k] * (keys[key + k] * inverse);
        const precise float residue = beta * (value - read);
        for (k = 0u; k < z.keyDim; ++k) {
            const precise float next = row[k] + residue * (keys[key + k] * inverse);
            row[k]                   = next;
        }
    }
    const uint    asked   = head * z.keyDim;
    const float   inverse = inverseNorm(query, asked, z.keyDim);
    precise float read    = 0.0f;
    for (k = 0u; k < z.keyDim; ++k) {
        memory[kept + k] = row[k];
        read += row[k] * (query[asked + k] * inverse);
    }
    y[index] = roundBf16(read * rsqrt(float(z.keyDim)));
}

float gated(float read, float gate) { return read * (gate / (1.0f + exp(-gate))); }

struct GateSizes {
    uint  heads, valueDim;
    float epsilon;
};
ARGUMENTS(GateSizes);
KERNEL(gdpGate) {
    const Words     gain = words1;
    const Floats    read = floats2, gate = floats3, y = floats4;
    const GateSizes a = a_GateSizes;
    const uint      i = ITEM;
    if (i >= a.heads * a.valueDim || stopped()) return;
    const uint    first = i - i % a.valueDim;
    precise float sum   = 0.0f;
    for (uint v = 0u; v < a.valueDim; ++v) {
        const float x = gated(read[first + v], gate[first + v]);
        sum += x * x;
    }
    const float inverse = rsqrt(sum / float(a.valueDim) + a.epsilon);
    y[i]                = roundBf16(gated(read[i], gate[i]) * inverse * bf16At(gain, i));
}

// --- FP8 cache and sparse attention ----------------------------------------------------------------------------------------

struct Blocks {
    uint blocks, block;   // how many, and their values
};
ARGUMENTS(Blocks);

// lm::kernels::fakeQuantFp8, in place or not.
KERNEL(fakeQuantFp8) {
    const Floats x = floats1, y = floats2;
    const Blocks a = a_Blocks;
    const uint   b = ITEM;
    if (b >= a.blocks || stopped()) return;
    const uint at   = b * a.block;
    float      amax = 0.0f;
    uint       i;
    for (i = 0u; i < a.block; ++i) amax = max(amax, abs(x[at + i]));
    const float scale = fp8Scale(amax), inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
    for (i = 0u; i < a.block; ++i) y[at + i] = roundE4M3(x[at + i] * inverse) * scale;
}

uint encodeE4M3(float value) {
    const float rounded = roundE4M3(abs(value));
    const uint  sign    = asuint(value) >> 31 << 7;
    if (rounded == 0.0f) return sign;
    if (rounded < 0.015625f) return sign | uint(round(rounded * 512.0f));
    const uint bits = asuint(rounded);
    return sign | (((bits >> 23) - 120u) << 3) | ((bits >> 20) & 7u);
}

KERNEL(fp8Rows) {
    const Floats x = floats1, scales = floats3;
    const Words  codes = words2;
    const Blocks a = a_Blocks;
    const uint   b = ITEM;
    if (b >= a.blocks || stopped()) return;
    const uint from = b * a.block;
    float      amax = 0.0f;
    uint       i;
    for (i = 0u; i < a.block; ++i) amax = max(amax, abs(x[from + i]));
    const float scale = fp8Scale(amax), inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
    scales[b] = scale;
    for (uint w = 0u; w < a.block / 4u; ++w) {
        uint word = 0u;
        for (i = 0u; i < 4u; ++i)
            if (scale != 0.0f) word |= encodeE4M3(x[from + w * 4u + i] * inverse) << (8u * i);
        codes[b * (a.block / 4u) + w] = word;
    }
}

struct Indexer {
    uint  positions, heads, width;
    float headScale;
};
ARGUMENTS(Indexer);
KERNEL(indexerScores) {
    const Words   codes = words1;
    const Floats  scales = floats2, queries = floats3, weights = floats4, y = floats5;
    const Indexer a = a_Indexer;
    const uint    j = ITEM;
    if (j >= a.positions || stopped()) return;
    const uint    key   = j * a.width;
    const float   scale = scales[j];
    precise float score = 0.0f;
    for (uint h = 0u; h < a.heads; ++h) {
        precise float product = 0.0f;
        for (uint i = 0u; i < a.width; ++i) product += queries[h * a.width + i] * (e4m3(byteAt(codes, key + i)) * scale);
        score += (weights[h] * a.headScale) * max(0.0f, product);
    }
    y[j] = score;
}

// The bits of a score in an order of unsigned integers.
uint scoreKey(uint bits) {
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;   // -0 and +0 are equal
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

// The k highest scores, by a radix search of the threshold, highest byte first. `scratch`: a histogram (256), the prefix of the
// threshold, how many are left to take at it, a spare word, then per block of 64 its counts above and at the threshold.
struct Radix {
    uint count, byteIndex;   // for topKPick, how many to keep
};
ARGUMENTS(Radix);
KERNEL(topKCount) {
    const Words scores = words1, scratch = words2;
    const Radix a = a_Radix;
    const uint  i = ITEM;
    if (i >= a.count || stopped()) return;
    const uint value = scoreKey(scores[i]), shift = a.byteIndex * 8u;
    if (a.byteIndex != 3u && (value >> (shift + 8u)) != (scratch[256] >> (shift + 8u))) return;
    InterlockedAdd(scratch[(value >> shift) & 0xFFu], 1u);
}
KERNEL(topKPick) {
    const Words scratch = words1;
    const Radix a = a_Radix;
    if (ITEM != 0u || stopped()) return;
    uint left = a.byteIndex == 3u ? a.count : scratch[257], bin = 255u;
    while (bin > 0u && scratch[bin] < left) {
        left -= scratch[bin];
        --bin;
    }
    scratch[256] = (a.byteIndex == 3u ? 0u : scratch[256]) | (bin << (a.byteIndex * 8u));
    scratch[257] = left;
    for (uint b = 0u; b < 256u; ++b) scratch[b] = 0u;
}
KERNEL(topKClear) {
    const Words scratch = words1;
    const uint  i = ITEM;
    if (i < 256u && !stopped()) scratch[i] = 0u;
}
KERNEL(topKBlocks) {
    const Words scores = words1, scratch = words2;
    const uint  b = ITEM, count = a_Counted.count;
    if (b >= (count + 63u) / 64u || stopped()) return;
    uint above = 0u, equal = 0u;
    for (uint j = b * 64u; j < min(count, b * 64u + 64u); ++j) {
        const uint value = scoreKey(scores[j]);
        above += value > scratch[256] ? 1u : 0u;
        equal += value == scratch[256] ? 1u : 0u;
    }
    scratch[259u + 2u * b]      = above;
    scratch[259u + 2u * b + 1u] = equal;
}
KERNEL(topKOffsets) {
    const Words scratch = words1;
    if (ITEM != 0u || stopped()) return;
    const uint ties = scratch[257];
    uint       taken = 0u, seen = 0u;
    for (uint b = 0u; b < (a_Counted.count + 63u) / 64u; ++b) {
        const uint here  = 259u + 2u * b;
        const uint above = scratch[here], equal = scratch[here + 1u], kept = seen < ties ? min(equal, ties - seen) : 0u;
        scratch[here]      = taken;   // where the block writes
        scratch[here + 1u] = kept;    // how many of its ties it takes
        taken += above + kept;
        seen += equal;
    }
}
KERNEL(topKWrite) {
    const Words scores = words1, scratch = words2, y = words3;
    const uint  b = ITEM, count = a_Counted.count;
    if (b >= (count + 63u) / 64u || stopped()) return;
    uint to = scratch[259u + 2u * b], ties = scratch[259u + 2u * b + 1u];
    for (uint j = b * 64u; j < min(count, b * 64u + 64u); ++j) {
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
ARGUMENTS(AttendSizes);

// Loads made together, so that their waits overlap; the sums keep their order.
#define AHEAD 16u

KERNEL(sparseScores) {
    const Floats      queries = floats1, scales = floats3, scratch = floats5;
    const Words       codes = words2, selected = words4;   // the last: null when every position is attended
    const AttendSizes z = a_AttendSizes;
    const uint        index = ITEM;
    if (index >= z.heads * z.count || stopped()) return;
    const uint    n = index % z.count, j = present(4u) ? selected[n] : n, query = index / z.count * z.width, key = j * (z.width / 4u);
    const float   halves[2] = {scales[2u * j], scales[2u * j + 1u]};
    precise float product = 0.0f;
    for (uint first = 0u; first < z.width; first += 8u) {
        const uint2 code = uint2(codes[key + first / 4u], codes[key + first / 4u + 1u]);
        float       q[8];
        uint        i;
        [unroll] for (i = 0u; i < 8u; ++i) q[i] = queries[query + first + i];
        const float scale = halves[first >= z.width / 2u ? 1u : 0u];   // a half is a multiple of 4
        const float other = halves[first + 4u >= z.width / 2u ? 1u : 0u];
        [unroll] for (i = 0u; i < 4u; ++i) product += q[i] * (e4m3((code.x >> (8u * i)) & 0xFFu) * scale);
        [unroll] for (i = 0u; i < 4u; ++i) product += q[4u + i] * (e4m3((code.y >> (8u * i)) & 0xFFu) * other);
    }
    scratch[index] = product * (1.0f / sqrt(float(z.width)));
}
KERNEL(sparseWeights) {
    const Floats      scratch = floats1;
    const AttendSizes z = a_AttendSizes;
    const uint        h = ITEM;
    if (h >= z.heads || stopped()) return;
    const uint    row     = h * z.count;
    float         highest = scratch[row], each[AHEAD];
    precise float total   = 0.0f;
    uint          first, n;
    for (first = 0u; first < z.count; first += AHEAD) {
        [unroll] for (n = 0u; n < AHEAD; ++n) each[n] = scratch[row + min(first + n, z.count - 1u)];
        [unroll] for (n = 0u; n < AHEAD; ++n) highest = max(highest, each[n]);
    }
    for (first = 0u; first < z.count; first += AHEAD) {
        [unroll] for (n = 0u; n < AHEAD; ++n) each[n] = scratch[row + min(first + n, z.count - 1u)];
        [unroll] for (n = 0u; n < AHEAD; ++n) {
            if (first + n >= z.count) break;
            const float weight = exp(each[n] - highest);
            total += weight;
            scratch[row + first + n] = roundBf16(weight);
        }
    }
    scratch[z.heads * z.count + h] = total;
}
KERNEL(sparseSums) {
    const Words       codes = words1, selected = words3;
    const Floats      scales = floats2, scratch = floats4, y = floats5;
    const AttendSizes z = a_AttendSizes;
    const uint        index = ITEM;
    if (index >= z.heads * z.width || stopped()) return;
    const uint    h = index / z.width, i = index % z.width, upper = i >= z.width / 2u ? 1u : 0u;
    const bool    chosen = present(3u);
    precise float sum = 0.0f;
    for (uint first = 0u; first < z.count; first += AHEAD) {
        float weight[AHEAD], scale[AHEAD];
        uint  at[AHEAD], code[AHEAD], n;
        [unroll] for (n = 0u; n < AHEAD; ++n) weight[n] = scratch[h * z.count + min(first + n, z.count - 1u)];
        [unroll] for (n = 0u; n < AHEAD; ++n) {
            at[n] = min(first + n, z.count - 1u);
            if (chosen) at[n] = selected[at[n]];
        }
        [unroll] for (n = 0u; n < AHEAD; ++n) code[n] = byteAt(codes, at[n] * z.width + i);
        [unroll] for (n = 0u; n < AHEAD; ++n) scale[n] = scales[2u * at[n] + upper];
        [unroll] for (n = 0u; n < AHEAD; ++n)
            if (weight[n] != 0.0f && first + n < z.count) sum += weight[n] * (e4m3(code[n]) * scale[n]);
    }
    y[index] = roundBf16(sum * (1.0f / scratch[z.heads * z.count + h]));
}

// --- Routing --------------------------------------------------------------------------------------------------------------

float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

struct RouteSizes {
    uint  experts, k, scoreSpace;   // scoreSpace 1: the biases are added to the sigmoid of the logits
    float scale;                    // of the weights
    uint  halt;                     // what a missing expert writes in float 0 of the working memory; 0: nothing
};
ARGUMENTS(RouteSizes);

groupshared float routeLogits[1024], routeScores[1024];
groupshared uint  candidates[GROUP];   // the best of each invocation's share for one pick

// `e` comes before `of` in the order of decreasing scores, then increasing indices.
bool before(uint e, uint of) { return routeScores[e] > routeScores[of] || (routeScores[e] == routeScores[of] && e < of); }

// One workgroup. `chosen`: k experts, then their k slots, then their k weights.
KERNEL(routeExperts) {
    const Words      work = words1, table = words4, chosen = words5;
    const Floats     biases = floats2, logitsIn = floats3;
    const RouteSizes z = a_RouteSizes;
    const uint       none = 0xFFFFFFFFu;
    const bool       stop = stopped();   // no invocation leaves before a barrier the others wait at
    uint             e, pick;
    if (!stop)
        for (e = me; e < z.experts; e += GROUP) {
            routeLogits[e] = logitsIn[e];
            routeScores[e] = (z.scoreSpace != 0u ? sigmoid(logitsIn[e]) : logitsIn[e]) + biases[e];
        }
    GroupMemoryBarrierWithGroupSync();
    uint          last    = none;
    precise float total   = 0.0f;
    bool          missing = false;
    for (pick = 0u; pick < z.k; ++pick) {
        uint best = none;
        if (!stop)
            for (e = me; e < z.experts; e += GROUP)
                if ((last == none || before(last, e)) && (best == none || before(e, best))) best = e;
        candidates[me] = best;
        GroupMemoryBarrierWithGroupSync();
        best = none;
        for (uint i = 0u; i < GROUP; ++i)
            if (candidates[i] != none && (best == none || before(candidates[i], best))) best = candidates[i];
        GroupMemoryBarrierWithGroupSync();   // the candidates are read before the next pick writes them
        last = best;
        if (me != 0u || best == none) continue;   // no order between scores that are not numbers
        const float weight = sigmoid(routeLogits[best]);
        total += weight;
        chosen[pick]            = best;
        chosen[z.k + pick]      = table[best];
        chosen[2u * z.k + pick] = asuint(weight);
        missing                 = missing || table[best] == none;
    }
    if (me != 0u || stop) return;
    for (pick = 0u; pick < z.k; ++pick) chosen[2u * z.k + pick] = asuint(asfloat(chosen[2u * z.k + pick]) / total * z.scale);
    if (missing && z.halt != 0u) work[0] = z.halt;
}

struct Mix {
    uint latent, experts;
};
ARGUMENTS(Mix);
KERNEL(mixExperts) {
    const Floats weights = floats1, outputs = floats2, y = floats3;
    const Mix    a = a_Mix;
    const uint   i = ITEM;
    if (i >= a.latent || stopped()) return;
    precise float sum = 0.0f;
    for (uint k = 0u; k < a.experts; ++k) sum += weights[k] * outputs[k * a.latent + i];
    y[i] = roundBf16(sum);
}
