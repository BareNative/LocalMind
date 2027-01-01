// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — Metal kernels
// Role: y = W x for the matrices of the trunk: BF16, FP8 and the blocks of a GGUF file.
// Thread: GPU invocations, 64 per threadgroup | Alloc: none
// LLM: matvecBf16, matvecFp8, matmatBf16 and matmatFp8 must give the same bits on the same weights: change them together, with their order of sums (that of hip/products.hip). matvecWhole8 and matmatWhole8 are those of FP8 with another reading of a code, and give the bits of BF16 too; on six bits, the product of one vector and that of several share an order of their own

// A threadgroup computes ROWS rows one after the other; its invocations take the columns in turn, a pair each. The last step adds the
// partial sums in the order of the invocations. ROWS is defined by MetalContext.cpp, before this text, from the traits it gives the device.

struct Matvec {
    device const uint*  flag;
    device const uint*  w;
    device const float* x;
    device float*       y;
    uint                rows, columns, rounded;   // the last: 1, the results to BF16
};

// The sum of the partial sums of row `me`.
inline float gather(threadgroup const float* partial, uint me) {
    float total = 0.0f;
    for (uint i = 0u; i < GROUP; ++i) total += partial[me * GROUP + i];
    return total;
}

// What a product writes: `rounded`, to BF16, as roundValues would after it.
inline float stored(float value, uint rounded) { return rounded != 0u ? roundBf16(value) : value; }

KERNEL(matvecBf16, Matvec) {
    threadgroup float partial[ROWS * GROUP];
    if (stopped(a.flag)) return;
    const uint firstRow = group.x * ROWS, mine = min(ROWS, a.rows - firstRow), words = a.columns / 2u;
    for (uint r = 0u; r < mine; ++r) {
        device const uint* const row = a.w + ulong(firstRow + r) * words;
        float                    sum = 0.0f;
        for (uint i = me; i < words; i += GROUP) {
            const uint pair = row[i];
            sum += floatOf(pair << 16) * a.x[2u * i] + floatOf(pair & 0xFFFF0000u) * a.x[2u * i + 1u];
        }
        partial[r * GROUP + me] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me < mine) a.y[firstRow + me] = stored(gather(partial, me), a.rounded);
}

/// What a byte of a matrix stands for, without its scale: E4M3, or a whole number (lm::kernels::packWhole8).
template <bool WHOLE>
inline float weightOf(uint code) { return WHOLE ? float(as_type<char>(byte(code))) : e4m3(code); }

// The codes of the rows, then their scales, one byte each: the exponent field of the float, 0 for a block of zeros. `held`: rows of the
// matrix, of which the first `a.rows` are computed; it tells where the scales are.
template <bool WHOLE, class Arguments>
inline void matvecBytes(constant Arguments& a, uint held, uint3 group, uint me, threadgroup float* partial) {
    if (stopped(a.flag)) return;
    const uint               firstRow = group.x * ROWS, mine = min(ROWS, a.rows - firstRow), pairs = a.columns / 2u, blocks = a.columns / 32u;
    device const byte* const scales   = reinterpret_cast<device const byte*>(a.w) + ulong(held) * a.columns;
    for (uint r = 0u; r < mine; ++r) {
        device const uint* const row   = a.w + ulong(firstRow + r) * (a.columns / 4u);
        device const byte* const first = scales + ulong(firstRow + r) * blocks;
        float                    sum   = 0.0f;
        for (uint i = me; i < pairs; i += GROUP) {
            const uint  codes = row[i / 2u] >> ((i & 1u) * 16u);
            const float scale = floatOf(uint(first[i / 16u]) << 23);
            sum += (weightOf<WHOLE>(codes & 0xFFu) * scale) * a.x[2u * i] + (weightOf<WHOLE>((codes >> 8) & 0xFFu) * scale) * a.x[2u * i + 1u];
        }
        partial[r * GROUP + me] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me < mine) a.y[firstRow + me] = stored(gather(partial, me), a.rounded);
}
KERNEL(matvecFp8, Matvec) {
    threadgroup float partial[ROWS * GROUP];
    matvecBytes<false>(a, a.rows, group, me, partial);
}

struct MatvecWhole {
    device const uint*  flag;
    device const uint*  w;
    device const float* x;
    device float*       y;
    uint                rows, columns, rounded;
    uint                held;   // rows of the matrix, of which the first `rows` are computed
};
KERNEL(matvecWhole8, MatvecWhole) {
    threadgroup float partial[ROWS * GROUP];
    matvecBytes<true>(a, a.held, group, me, partial);
}

// --- Several vectors by one matrix --------------------------------------------------------------------------------------
// A threadgroup reads TILE_ROWS rows once for TILE_VECTORS vectors: alone, each vector reads the whole matrix again. Each sum is that of
// matvecBf16 or of matvecFp8, term by term, so that a prompt read by chunks gives the bits of the same prompt read token by token.

constant uint TILE_ROWS = 8u, TILE_VECTORS = 4u, TILE = TILE_ROWS * TILE_VECTORS;   // 8 KiB of partial sums

struct Matmat {
    device const uint*  w;
    device const float* x;   // one vector after the other
    device float*       y;
    uint                rows, columns, vectors;
};

/// The two weights of pair `i` of the rows of a tile: what a format has of its own.
struct RowsBf16 {
    device const uint* from;
    uint               words;
    RowsBf16(constant Matmat& a, uint firstRow) : from(a.w + ulong(firstRow) * (a.columns / 2u)), words(a.columns / 2u) {}
    float2 pair(uint row, uint i) const {
        const uint both = from[row * words + i];
        return float2(floatOf(both << 16), floatOf(both & 0xFFFF0000u));
    }
};
template <bool WHOLE>
struct RowsBytes {
    device const uint* from;
    device const byte* scales;
    uint               words, blocks;
    RowsBytes(constant Matmat& a, uint firstRow)
        : from(a.w + ulong(firstRow) * (a.columns / 4u)), scales(reinterpret_cast<device const byte*>(a.w) + ulong(a.rows) * a.columns + ulong(firstRow) * (a.columns / 32u)),
          words(a.columns / 4u), blocks(a.columns / 32u) {}
    float2 pair(uint row, uint i) const {
        const uint  codes = from[row * words + i / 2u] >> ((i & 1u) * 16u);
        const float scale = floatOf(uint(scales[row * blocks + i / 16u]) << 23);
        return float2(weightOf<WHOLE>(codes & 0xFFu) * scale, weightOf<WHOLE>((codes >> 8) & 0xFFu) * scale);
    }
};

template <class Rows>
inline void matmat(constant Matmat& a, uint3 group, uint me, threadgroup float* partial) {
    const uint firstRow = group.x * TILE_ROWS, firstVector = group.y * TILE_VECTORS, pairs = a.columns / 2u;
    const uint rows = min(TILE_ROWS, a.rows - firstRow), vectors = min(TILE_VECTORS, a.vectors - firstVector);
    const Rows                weights(a, firstRow);
    device const float* const in = a.x + ulong(firstVector) * a.columns;
    float                     sums[TILE_ROWS][TILE_VECTORS];
    for (uint r = 0u; r < TILE_ROWS; ++r)
        for (uint v = 0u; v < TILE_VECTORS; ++v) sums[r][v] = 0.0f;
    for (uint i = me; i < pairs; i += GROUP) {
        float2 x[TILE_VECTORS];
        for (uint v = 0u; v < TILE_VECTORS; ++v) {   // a tile at the edge computes its last vector and its last row again
            device const float* const from = in + min(v, vectors - 1u) * a.columns + 2u * i;
            x[v]                           = float2(from[0], from[1]);
        }
        for (uint r = 0u; r < TILE_ROWS; ++r) {
            const float2 w = weights.pair(min(r, rows - 1u), i);
            for (uint v = 0u; v < TILE_VECTORS; ++v) sums[r][v] += w.x * x[v].x + w.y * x[v].y;
        }
    }
    for (uint r = 0u; r < TILE_ROWS; ++r)
        for (uint v = 0u; v < TILE_VECTORS; ++v) partial[(r * TILE_VECTORS + v) * GROUP + me] = sums[r][v];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = me / TILE_VECTORS, v = me % TILE_VECTORS;
    if (me < TILE && r < rows && v < vectors) a.y[ulong(firstVector + v) * a.rows + firstRow + r] = gather(partial, me);
}
KERNEL(matmatBf16, Matmat) {
    threadgroup float partial[TILE * GROUP];
    matmat<RowsBf16>(a, group, me, partial);
}
KERNEL(matmatFp8, Matmat) {
    threadgroup float partial[TILE * GROUP];
    matmat<RowsBytes<false>>(a, group, me, partial);
}
KERNEL(matmatWhole8, Matmat) {
    threadgroup float partial[TILE * GROUP];
    matmat<RowsBytes<true>>(a, group, me, partial);
}

// --- Matrices of whole numbers on six bits ------------------------------------------------------------------------------
// lm::kernels::packWhole6: a scale for 32 weights of a row, the codes read sixteen at a time. A row sums the sixteen in four lanes,
// then the lanes in their order, then multiplies by the scale: the same for one vector and for several, so that they give the same bits.

/// Sixteen weights of a row, without their scale.
struct Sixteen {
    float4 of[4];
};
struct RowsWhole6 {
    device const uint* low;    // four bits of each code of all the rows
    device const uint* high;   // then the two above
    device const byte* scales;
    uint               sixteens, blocks;
    RowsWhole6(device const uint* w, uint rows, uint columns, uint firstRow)
        : low(w + ulong(firstRow) * (columns / 8u)), high(w + ulong(rows) * (columns / 8u) + ulong(firstRow) * (columns / 16u)),
          scales(reinterpret_cast<device const byte*>(w + ulong(rows) * (columns / 8u + columns / 16u)) + ulong(firstRow) * (columns / 32u)),
          sixteens(columns / 16u), blocks(columns / 32u) {}
    Sixteen codes(uint row, uint i) const {
        const uint at = row * sixteens + i, above = high[at];
        Sixteen    s;
        for (uint g = 0u; g < 4u; ++g) {
            const uint  fours = low[2u * at + g / 2u] >> (16u * (g & 1u)), twos = above >> (8u * g);
            const uint4 code  = ((uint4(fours) >> uint4(0u, 4u, 8u, 12u)) & 15u) | (((uint4(twos) >> uint4(0u, 2u, 4u, 6u)) & 3u) << 4u);
            s.of[g]           = float4(as_type<int4>(code << 26u) >> 26);
        }
        return s;
    }
    float scale(uint row, uint i) const {   // lm::kernels::scaleOfWhole6
        const uint code = scales[row * blocks + i / 2u];
        return code == 0u ? 0.0f : floatOf((code << 21) + (65u << 23));
    }
};
inline float sumOf(thread const Sixteen& w, thread const Sixteen& x, float scale) {
    float4 lanes = w.of[0] * x.of[0];
    for (uint g = 1u; g < 4u; ++g) lanes = fma(w.of[g], x.of[g], lanes);
    return (((lanes.x + lanes.y) + lanes.z) + lanes.w) * scale;
}
inline Sixteen sixteenAt(device const float* x) {
    Sixteen s;
    for (uint g = 0u; g < 4u; ++g) s.of[g] = float4(x[4u * g], x[4u * g + 1u], x[4u * g + 2u], x[4u * g + 3u]);
    return s;
}

inline void matvecSix(constant MatvecWhole& a, uint3 group, uint me, threadgroup float* partial) {
    if (stopped(a.flag)) return;
    const uint firstRow = group.x * ROWS, mine = min(ROWS, a.rows - firstRow);
    const RowsWhole6 weights(a.w, a.held, a.columns, firstRow);
    for (uint r = 0u; r < mine; ++r) partial[r * GROUP + me] = 0.0f;
    for (uint i = me; i < a.columns / 16u; i += GROUP) {
        const Sixteen x = sixteenAt(a.x + 16u * i);
        for (uint r = 0u; r < mine; ++r) {
            const Sixteen w = weights.codes(r, i);
            partial[r * GROUP + me] += sumOf(w, x, weights.scale(r, i));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me < mine) a.y[firstRow + me] = stored(gather(partial, me), a.rounded);
}
KERNEL(matvecWhole6, MatvecWhole) {
    threadgroup float partial[ROWS * GROUP];
    matvecSix(a, group, me, partial);
}

inline void matmatSix(constant Matmat& a, uint3 group, uint me, threadgroup float* partial) {
    const uint firstRow = group.x * TILE_ROWS, firstVector = group.y * TILE_VECTORS;
    const uint rows = min(TILE_ROWS, a.rows - firstRow), vectors = min(TILE_VECTORS, a.vectors - firstVector);
    const RowsWhole6          weights(a.w, a.rows, a.columns, firstRow);
    device const float* const in = a.x + ulong(firstVector) * a.columns;
    float                     sums[TILE_ROWS][TILE_VECTORS];
    for (uint r = 0u; r < TILE_ROWS; ++r)
        for (uint v = 0u; v < TILE_VECTORS; ++v) sums[r][v] = 0.0f;
    for (uint i = me; i < a.columns / 16u; i += GROUP) {
        Sixteen x[TILE_VECTORS];
        for (uint v = 0u; v < TILE_VECTORS; ++v) x[v] = sixteenAt(in + min(v, vectors - 1u) * a.columns + 16u * i);
        for (uint r = 0u; r < TILE_ROWS; ++r) {
            const uint    row   = min(r, rows - 1u);
            const Sixteen w     = weights.codes(row, i);
            const float   scale = weights.scale(row, i);
            for (uint v = 0u; v < TILE_VECTORS; ++v) sums[r][v] += sumOf(w, x[v], scale);
        }
    }
    for (uint r = 0u; r < TILE_ROWS; ++r)
        for (uint v = 0u; v < TILE_VECTORS; ++v) partial[(r * TILE_VECTORS + v) * GROUP + me] = sums[r][v];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = me / TILE_VECTORS, v = me % TILE_VECTORS;
    if (me < TILE && r < rows && v < vectors) a.y[ulong(firstVector + v) * a.rows + firstRow + r] = gather(partial, me);
}
KERNEL(matmatWhole6, Matmat) {
    threadgroup float partial[TILE * GROUP];
    matmatSix(a, group, me, partial);
}

// --- Blocks of a GGUF file: one invocation per row, the sums of a block in the order of its shader --------------------

inline float halfFloat(device const byte* at) {   // IEEE half, little endian, at any address
    return float(as_type<half>(ushort(uint(at[0]) | (uint(at[1]) << 8))));
}

struct BlockQ8 {
    static constexpr constant uint weights = 32u, bytes = 34u;
    static float sum(device const byte* at, device const float* x) {
        float total = 0.0f;
        for (uint i = 0u; i < 32u; ++i) total += float(as_type<char>(at[2u + i])) * x[i];
        return halfFloat(at) * total;
    }
};

struct BlockQ6 {
    static constexpr constant uint weights = 256u, bytes = 210u;
    static float sum(device const byte* at, device const float* x) {
        float total = 0.0f;
        for (uint n = 0u; n < 2u; ++n) {
            device const byte *low = at + 64u * n, *high = at + 128u + 32u * n, *scale = at + 192u + 8u * n;
            float              part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint half16 = 0u; half16 < 2u; ++half16) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint k = 0u; k < 16u; ++k) {
                    const uint l = half16 * 16u + k, lo = low[l], lo2 = low[l + 32u], hi = high[l];
                    device const float* const from = x + 128u * n + l;
                    s[0] += float(int((lo & 0xFu) | ((hi & 3u) << 4)) - 32) * from[0];
                    s[1] += float(int((lo2 & 0xFu) | (((hi >> 2) & 3u) << 4)) - 32) * from[32];
                    s[2] += float(int((lo >> 4) | (((hi >> 4) & 3u) << 4)) - 32) * from[64];
                    s[3] += float(int((lo2 >> 4) | (((hi >> 6) & 3u) << 4)) - 32) * from[96];
                }
                for (uint t = 0u; t < 4u; ++t) part[t] += float(as_type<char>(scale[half16 + 2u * t])) * s[t];
            }
            total += part[0] + part[1] + part[2] + part[3];
        }
        return halfFloat(at + 208u) * total;
    }
};

struct BlockQ4 {
    static constexpr constant uint weights = 256u, bytes = 144u;
    static float sum(device const byte* at, device const float* x) {
        const float              d = halfFloat(at), dmin = halfFloat(at + 2u);
        device const byte *const s = at + 4u, *const codes = at + 16u;
        float                    total = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            // The scale and the minimum of the sub-blocks 2j and 2j + 1 (get_scale_min_k4 of ggml).
            float sc[2], mn[2];
            for (uint k = 0u; k < 2u; ++k) {
                const uint i = 2u * j + k;
                if (i < 4u) {
                    sc[k] = float(s[i] & 63u);
                    mn[k] = float(s[i + 4u] & 63u);
                }
                else {
                    sc[k] = float((s[i + 4u] & 0xFu) | ((s[i - 4u] >> 6) << 4));
                    mn[k] = float((s[i + 4u] >> 4) | ((s[i] >> 6) << 4));
                }
            }
            float lowDot = 0.0f, lowSum = 0.0f, highDot = 0.0f, highSum = 0.0f;
            for (uint l = 0u; l < 32u; ++l) {
                const uint  q = codes[32u * j + l];
                const float low = x[64u * j + l], high = x[64u * j + 32u + l];
                lowDot += float(q & 0xFu) * low;
                lowSum += low;
                highDot += float(q >> 4) * high;
                highSum += high;
            }
            total += d * sc[0] * lowDot - dmin * mn[0] * lowSum + d * sc[1] * highDot - dmin * mn[1] * highSum;
        }
        return total;
    }
};

template <class Block>
inline void matvecBlocks(constant Matvec& a, uint row) {
    if (row >= a.rows || stopped(a.flag)) return;
    const uint         blocks = a.columns / Block::weights;
    device const byte* at     = reinterpret_cast<device const byte*>(a.w) + ulong(row) * blocks * Block::bytes;
    float              sum    = 0.0f;
    for (uint b = 0u; b < blocks; ++b, at += Block::bytes) sum += Block::sum(at, a.x + b * Block::weights);
    a.y[row] = stored(sum, a.rounded);
}
KERNEL(matvecQ8, Matvec) { matvecBlocks<BlockQ8>(a, ITEM); }
KERNEL(matvecQ6, Matvec) { matvecBlocks<BlockQ6>(a, ITEM); }
KERNEL(matvecQ4, Matvec) { matvecBlocks<BlockQ4>(a, ITEM); }
