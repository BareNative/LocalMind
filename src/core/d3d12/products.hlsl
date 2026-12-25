// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — Direct3D 12 kernels
// Role: y = W x for the matrices of the trunk: BF16, FP8 and the blocks of a GGUF file; and the rounding of a vector to BF16.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: matvecBf16, matvecFp8, matmatBf16 and matmatFp8 must give the same bits on the same weights: change them together, with their order of sums (that of metal/products.metal). ROWS, TILE_ROWS and TILE_VECTORS come from CMakeLists.txt, which gives them to the traits of D3D12Context.cpp too

#include "common.hlsl"

// The shapes, as unsigned numbers.
static const uint rowsOfGroup = ROWS, tileRows = TILE_ROWS, tileVectors = TILE_VECTORS;

// Of a product by one vector.
RWStructuredBuffer<uint>  flag : register(u0);   // null in a program that does not stop; otherwise float 0 of the working memory
RWStructuredBuffer<uint>  w : register(u1);
RWStructuredBuffer<float> x : register(u2);
RWStructuredBuffer<float> y : register(u3);
struct Matvec {
    uint rows, columns, rounded;   // the last: 1, the results to BF16
};
ConstantBuffer<Matvec> a : register(b0);

bool stopped() { return flag[0] != 0u; }   // a null flag reads a zero

// To the nearest, ties to even; infinities and NaN are kept.
float roundBf16(float value) {
    uint bits = asuint(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) return value;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return asfloat(bits & 0xFFFF0000u);
}
float stored(float value) { return a.rounded != 0u ? roundBf16(value) : value; }

float e4m3(uint code) {
    const uint magnitude = code & 0x7Fu;
    const uint bits      = magnitude < 8u ? asuint(float(magnitude) * 0.001953125f) : (magnitude << 20) + (120u << 23);
    return asfloat(bits | ((code & 0x80u) << 24));
}
float2 bf16Pair(uint both) { return float2(asfloat(both << 16), asfloat(both & 0xFFFF0000u)); }
float2 fp8Pair(uint codes, uint exponent) {
    const float scale = asfloat(exponent << 23);
    return float2(e4m3(codes & 0xFFu) * scale, e4m3((codes >> 8) & 0xFFu) * scale);
}

// A workgroup computes ROWS rows one after the other; its invocations take the columns in turn, a pair each. The last step adds the partial
// sums in the order of the invocations.
groupshared float partial[rowsOfGroup * GROUP];
float gather(uint row) {
    precise float total = 0.0f;
    for (uint i = 0u; i < GROUP; ++i) total += partial[row * GROUP + i];
    return total;
}

KERNEL(matvecBf16) {
    if (stopped()) return;
    const uint firstRow = group.x * rowsOfGroup, mine = min(rowsOfGroup, a.rows - firstRow), pairs = a.columns / 2u;
    for (uint r = 0u; r < mine; ++r) {
        const uint    row = (firstRow + r) * pairs;
        precise float sum = 0.0f;
        for (uint i = me; i < pairs; i += GROUP) {
            const float2 weights = bf16Pair(w[row + i]);
            sum += weights.x * x[2u * i] + weights.y * x[2u * i + 1u];
        }
        partial[r * GROUP + me] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (me < mine) y[firstRow + me] = stored(gather(me));
}

// The codes of the rows, then their scales, one byte each: the exponent field of the float, 0 for a block of zeros.
KERNEL(matvecFp8) {
    if (stopped()) return;
    const uint firstRow = group.x * rowsOfGroup, mine = min(rowsOfGroup, a.rows - firstRow), pairs = a.columns / 2u, blocks = a.columns / 32u;
    const uint scales   = a.rows * (a.columns / 4u);   // in words: a matrix may have more bytes than 32 bits count
    for (uint r = 0u; r < mine; ++r) {
        const uint    row = (firstRow + r) * (a.columns / 4u), first = (firstRow + r) * blocks;
        precise float sum = 0.0f;
        for (uint i = me; i < pairs; i += GROUP) {
            const uint   block   = first + i / 16u;
            const float2 weights = fp8Pair(w[row + i / 2u] >> ((i & 1u) * 16u), (w[scales + block / 4u] >> ((block & 3u) * 8u)) & 0xFFu);
            sum += weights.x * x[2u * i] + weights.y * x[2u * i + 1u];
        }
        partial[r * GROUP + me] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (me < mine) y[firstRow + me] = stored(gather(me));
}

// --- Several vectors by one matrix --------------------------------------------------------------------------------------
// A workgroup reads TILE_ROWS rows once for TILE_VECTORS vectors: alone, each vector reads the whole matrix again. Each sum is that of
// matvecBf16 or of matvecFp8, term by term, so that a prompt read by chunks gives the bits of the same prompt read token by token.

RWStructuredBuffer<uint>  tileWeights : register(u0);
RWStructuredBuffer<float> tileInputs : register(u1);   // one vector after the other
RWStructuredBuffer<float> tileResults : register(u2);
struct Matmat {
    uint rows, columns, vectors;
};
ConstantBuffer<Matmat> tiled : register(b0);

#define TILE (tileRows * tileVectors)
groupshared float partialTile[TILE * GROUP];

float2 tilePair(bool fp8, uint row, uint i) {
    if (!fp8) return bf16Pair(tileWeights[row * (tiled.columns / 2u) + i]);
    const uint block = row * (tiled.columns / 32u) + i / 16u;
    return fp8Pair(tileWeights[row * (tiled.columns / 4u) + i / 2u] >> ((i & 1u) * 16u), (tileWeights[tiled.rows * (tiled.columns / 4u) + block / 4u] >> ((block & 3u) * 8u)) & 0xFFu);
}
void matmat(bool fp8, uint3 group, uint me) {
    const uint    firstRow = group.x * tileRows, firstVector = group.y * tileVectors, pairs = tiled.columns / 2u;
    const uint    rows = min(tileRows, tiled.rows - firstRow), vectors = min(tileVectors, tiled.vectors - firstVector);
    precise float sums[TILE];
    uint          r, v;
    for (r = 0u; r < TILE; ++r) sums[r] = 0.0f;
    for (uint i = me; i < pairs; i += GROUP) {
        float2 inputs[tileVectors];
        for (v = 0u; v < tileVectors; ++v) {   // a tile at the edge computes its last vector and its last row again
            const uint from = (firstVector + min(v, vectors - 1u)) * tiled.columns + 2u * i;
            inputs[v]       = float2(tileInputs[from], tileInputs[from + 1u]);
        }
        for (r = 0u; r < tileRows; ++r) {
            const float2 weights = tilePair(fp8, firstRow + min(r, rows - 1u), i);
            for (v = 0u; v < tileVectors; ++v) sums[r * tileVectors + v] += weights.x * inputs[v].x + weights.y * inputs[v].y;
        }
    }
    for (r = 0u; r < TILE; ++r) partialTile[r * GROUP + me] = sums[r];
    GroupMemoryBarrierWithGroupSync();
    r = me / tileVectors, v = me % tileVectors;
    if (r >= rows || v >= vectors) return;
    precise float total = 0.0f;
    for (uint each = 0u; each < GROUP; ++each) total += partialTile[me * GROUP + each];
    tileResults[(firstVector + v) * tiled.rows + firstRow + r] = total;
}
KERNEL(matmatBf16) { matmat(false, group, me); }
KERNEL(matmatFp8) { matmat(true, group, me); }

// --- Blocks of a GGUF file: one invocation per row, the sums of a block in the order of its shader --------------------

uint  byteAt(uint at) { return (w[at / 4u] >> ((at & 3u) * 8u)) & 0xFFu; }
float signedByteAt(uint at) { return float(int(byteAt(at) << 24) >> 24); }
float halfAt(uint at) { return f16tof32(byteAt(at) | (byteAt(at + 1u) << 8)); }   // little endian, at any address

float blockQ8(uint at, uint from) {
    precise float total = 0.0f;
    for (uint i = 0u; i < 32u; ++i) total += signedByteAt(at + 2u + i) * x[from + i];
    return halfAt(at) * total;
}

float blockQ6(uint at, uint from) {
    precise float total = 0.0f;
    for (uint n = 0u; n < 2u; ++n) {
        const uint     low = at + 64u * n, high = at + 128u + 32u * n, scale = at + 192u + 8u * n;
        precise float4 part = 0.0f;
        for (uint side = 0u; side < 2u; ++side) {
            precise float4 sums = 0.0f;
            for (uint k = 0u; k < 16u; ++k) {
                const uint  l = side * 16u + k, lo = byteAt(low + l), lo2 = byteAt(low + l + 32u), hi = byteAt(high + l), at4 = from + 128u * n + l;
                const uint4 codes = uint4(lo & 0xFu, lo2 & 0xFu, lo >> 4, lo2 >> 4) | ((uint4(hi, hi >> 2, hi >> 4, hi >> 6) & 3u) << 4);
                sums += float4(int4(codes) - 32) * float4(x[at4], x[at4 + 32u], x[at4 + 64u], x[at4 + 96u]);
            }
            part += float4(signedByteAt(scale + side), signedByteAt(scale + side + 2u), signedByteAt(scale + side + 4u), signedByteAt(scale + side + 6u)) * sums;
        }
        total += part.x + part.y + part.z + part.w;
    }
    return halfAt(at + 208u) * total;
}

float blockQ4(uint at, uint from) {
    const float   d = halfAt(at), dmin = halfAt(at + 2u);
    const uint    s = at + 4u, codes = at + 16u;
    precise float total = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        // The scale and the minimum of the sub-blocks 2j and 2j + 1 (get_scale_min_k4 of ggml).
        float2 scales, minima;
        for (uint k = 0u; k < 2u; ++k) {
            const uint i = 2u * j + k;
            if (i < 4u) {
                scales[k] = float(byteAt(s + i) & 63u);
                minima[k] = float(byteAt(s + i + 4u) & 63u);
            }
            else {
                scales[k] = float((byteAt(s + i + 4u) & 0xFu) | ((byteAt(s + i - 4u) >> 6) << 4));
                minima[k] = float((byteAt(s + i + 4u) >> 4) | ((byteAt(s + i) >> 6) << 4));
            }
        }
        precise float2 dots = 0.0f, sums = 0.0f;
        for (uint l = 0u; l < 32u; ++l) {
            const uint   q      = byteAt(codes + 32u * j + l);
            const float2 inputs = float2(x[from + 64u * j + l], x[from + 64u * j + 32u + l]);
            dots += float2(float(q & 0xFu), float(q >> 4)) * inputs;
            sums += inputs;
        }
        total += d * scales.x * dots.x - dmin * minima.x * sums.x + d * scales.y * dots.y - dmin * minima.y * sums.y;
    }
    return total;
}

#define BLOCKS(name, block, weights, bytes)                                                       \
    KERNEL(name) {                                                                                \
        const uint row = ITEM;                                                                    \
        if (row >= a.rows || stopped()) return;                                                   \
        const uint    blocks = a.columns / weights, first = row * blocks * bytes;                 \
        precise float sum    = 0.0f;                                                              \
        for (uint b = 0u; b < blocks; ++b) sum += block(first + b * bytes, b * weights);          \
        y[row] = stored(sum);                                                                     \
    }
BLOCKS(matvecQ8, blockQ8, 32u, 34u)
BLOCKS(matvecQ6, blockQ6, 256u, 210u)
BLOCKS(matvecQ4, blockQ4, 256u, 144u)

RWStructuredBuffer<float> values : register(u1);
struct Values {
    uint count;
};
ConstantBuffer<Values> several : register(b0);
KERNEL(roundValues) {
    const uint i = ITEM;
    if (i < several.count && !stopped()) values[i] = roundBf16(values[i]);
}
