// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — Metal kernels
// Role: y = W x for the matrices of the trunk: BF16, FP8 and the blocks of a GGUF file.
// Thread: GPU invocations, 64 per threadgroup | Alloc: none
// LLM: Every format goes through tile(): a matrix gives the bits of the BF16 one that holds its weights, and a vector the same alone and among others (docs/adr/0194). Its order of sums is that of hip/products.hip: change them together

// The sum of the partial sums of row `me`.
inline float gather(threadgroup const float* partial, uint me) {
    float total = 0.0f;
    for (uint i = 0u; i < GROUP; ++i) total += partial[me * GROUP + i];
    return total;
}

// What a product writes: `rounded`, to BF16, as roundValues would after it.
inline float stored(float value, uint rounded) { return rounded != 0u ? roundBf16(value) : value; }

// --- The formats: two weights of a row at a time. `held`: rows of the matrix in memory, which tells where the scales are -------

struct RowsBf16 {
    device const uint* from;
    uint               pairs;
    RowsBf16(device const uint* w, uint, uint columns, uint firstRow) : from(w + ulong(firstRow) * (columns / 2u)), pairs(columns / 2u) {}
    float2 pair(uint row, uint i) const {
        const uint both = from[row * pairs + i];
        return as_type<float2>(uint2(both << 16, both & 0xFFFF0000u));
    }
};

/// One byte a weight, E4M3 or a whole number (lm::kernels::packWhole8), then a scale for 32 weights: the exponent field of the float, 0 for a
/// block of zeros.
template <bool WHOLE>
struct RowsBytes {
    device const ushort* from;
    device const byte*   scales;
    uint                 pairs, blocks;
    RowsBytes(device const uint* w, uint held, uint columns, uint firstRow)
        : from(reinterpret_cast<device const ushort*>(w) + ulong(firstRow) * (columns / 2u)),
          scales(reinterpret_cast<device const byte*>(w) + ulong(held) * columns + ulong(firstRow) * (columns / 32u)), pairs(columns / 2u), blocks(columns / 32u) {}
    float2 pair(uint row, uint i) const {
        const ushort both  = from[row * pairs + i];
        const float  scale = floatOf(uint(scales[row * blocks + i / 16u]) << 23);
        if (WHOLE) return float2(as_type<char2>(both)) * scale;
        // e4m3() without a branch: these are the bits of a half whose exponent starts eight higher, its subnormals included.
        const ushort2 codes = ushort2(as_type<uchar2>(both));
        return float2(as_type<half2>(ushort2(((codes & ushort(0x80u)) << 8) | ((codes & ushort(0x7Fu)) << 7)))) * (256.0f * scale);
    }
};
typedef RowsBytes<false> RowsFp8;
typedef RowsBytes<true>  RowsWhole8;

/// lm::kernels::packWhole6: the low four bits of the codes of all the rows, the two above, then the scales.
struct RowsWhole6 {
    device const byte* low;
    device const byte* high;
    device const byte* scales;
    uint               pairs, blocks;
    RowsWhole6(device const uint* w, uint held, uint columns, uint firstRow)
        : low(reinterpret_cast<device const byte*>(w) + ulong(firstRow) * (columns / 2u)),
          high(reinterpret_cast<device const byte*>(w) + ulong(held) * (columns / 2u) + ulong(firstRow) * (columns / 4u)),
          scales(reinterpret_cast<device const byte*>(w) + ulong(held) * (columns / 2u + columns / 4u) + ulong(firstRow) * (columns / 32u)), pairs(columns / 2u), blocks(columns / 32u) {}
    float2 pair(uint row, uint i) const {
        const uint at = row * pairs + i, fours = low[at], twos = uint(high[at / 2u]) >> (4u * (i & 1u)), scale = scales[row * blocks + i / 16u];
        const int2 codes = as_type<int2>(uint2((fours & 15u) | ((twos & 3u) << 4), (fours >> 4) | ((twos & 12u) << 2)) << 26u) >> 26;
        return float2(codes) * (scale == 0u ? 0.0f : floatOf((scale << 21) + (65u << 23)));   // lm::kernels::scaleOfWhole6
    }
};

// --- The product of TILE_ROWS rows by VECTORS vectors -----------------------------------------------------------------------
// The invocations of a threadgroup take the columns in turn, a pair each, of all its rows and vectors; the last step adds the partial sums in
// the order of the invocations. The weights of a pair are read side by side and serve every vector: one row after the other, a vector alone
// takes two to four times as long.

struct Product {
    device const uint*  w;
    device const float* x;
    uint                inputStride;   // floats between two vectors
    device float*       y;
    uint                stride;        // and between their results
    uint                rows, held, columns, vectors, rounded;   // the last: 1, the results to BF16
};

template <class Rows, uint TILE_ROWS, uint VECTORS>
inline void tile(Product a, uint3 group, uint me, threadgroup float* partial) {
    const uint firstRow = group.x * TILE_ROWS, firstVector = group.y * VECTORS, pairs = a.columns / 2u;
    const uint rows = min(TILE_ROWS, a.rows - firstRow), vectors = min(VECTORS, a.vectors - firstVector);
    const Rows                weights(a.w, a.held, a.columns, firstRow);
    device const float* const in = a.x + ulong(firstVector) * a.inputStride;
    float                     sums[TILE_ROWS][VECTORS];
    for (uint r = 0u; r < TILE_ROWS; ++r)
        for (uint v = 0u; v < VECTORS; ++v) sums[r][v] = 0.0f;
    for (uint i = me; i < pairs; i += GROUP) {
        float2 x[VECTORS];
        for (uint v = 0u; v < VECTORS; ++v) {   // a tile at the edge computes its last vector and its last row again
            device const float* const from = in + ulong(min(v, vectors - 1u)) * a.inputStride + 2u * i;
            x[v]                           = float2(from[0], from[1]);
        }
        for (uint r = 0u; r < TILE_ROWS; ++r) {
            const float2 w = weights.pair(min(r, rows - 1u), i);
            for (uint v = 0u; v < VECTORS; ++v) sums[r][v] += w.x * x[v].x + w.y * x[v].y;
        }
    }
    for (uint r = 0u; r < TILE_ROWS; ++r)
        for (uint v = 0u; v < VECTORS; ++v) partial[(r * VECTORS + v) * GROUP + me] = sums[r][v];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = me / VECTORS, v = me % VECTORS;
    if (me < TILE_ROWS * VECTORS && r < rows && v < vectors) a.y[ulong(firstVector + v) * a.stride + firstRow + r] = stored(gather(partial, me), a.rounded);
}

struct Matvec {
    device const uint*  flag;
    device const uint*  w;
    device const float* x;
    device float*       y;
    uint                rows, columns, rounded;
};
struct MatvecWhole {
    device const uint*  flag;
    device const uint*  w;
    device const float* x;
    device float*       y;
    uint                rows, columns, rounded;
    uint                held;   // rows of the matrix, of which the first `rows` are computed
};
// Several vectors. The shapes are those MetalContext.cpp declares: eight rows by four vectors, or four by eight where a weight takes time to decode.
struct Shared {
    device const uint*  flag;
    device const uint*  w;
    device const float* x;
    uint                inputStride;
    device float*       y;
    uint                stride;
    uint                rows, columns, vectors, rounded;
};

#define ALONE(name, Arguments, Rows, HELD)                                                                                \
    KERNEL(name, Arguments) {                                                                                             \
        threadgroup float partial[8u * GROUP];                                                                            \
        if (stopped(a.flag)) return;                                                                                      \
        tile<Rows, 8u, 1u>({a.w, a.x, a.columns, a.y, a.rows, a.rows, HELD, a.columns, 1u, a.rounded}, group, me, partial); \
    }
ALONE(matvecBf16, Matvec, RowsBf16, a.rows)
ALONE(matvecFp8, Matvec, RowsFp8, a.rows)
ALONE(matvecWhole8, MatvecWhole, RowsWhole8, a.held)
ALONE(matvecWhole6, MatvecWhole, RowsWhole6, a.held)

#define SHARED(name, Rows, TILE_ROWS, VECTORS)                                                                            \
    KERNEL(name, Shared) {                                                                                                \
        threadgroup float partial[TILE_ROWS * VECTORS * GROUP];                                                           \
        if (stopped(a.flag)) return;                                                                                      \
        tile<Rows, TILE_ROWS, VECTORS>({a.w, a.x, a.inputStride, a.y, a.stride, a.rows, a.rows, a.columns, a.vectors, a.rounded}, group, me, partial); \
    }
SHARED(sharedBf16, RowsBf16, 8u, 4u)
SHARED(sharedFp8, RowsFp8, 8u, 4u)
SHARED(sharedWhole8, RowsWhole8, 8u, 4u)
SHARED(sharedWhole6, RowsWhole6, 8u, 4u)
SHARED(wideFp8, RowsFp8, 4u, 8u)
SHARED(wideWhole8, RowsWhole8, 4u, 8u)
SHARED(wideWhole6, RowsWhole6, 4u, 8u)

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
