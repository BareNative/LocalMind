// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — CUDA kernels
// Role: The matrices of the trunk rounded to whole numbers, and several vectors by one matrix of any of its formats: the chunks of a prompt, the passes of several tokens and the vision encoder.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: Each sum is that of matvecBf16 or of matvecFp8, term by term: a prompt read by chunks gives the bits of the same prompt read token by token, and a matrix those of the BF16 one that holds its weights. Change them together. The tile is the one CudaContext.cpp tells in its streams::Traits, and the formats are those of metal/products.metal

// A workgroup reads TILE_ROWS rows once for TILE_VECTORS vectors: alone, each vector reads the whole matrix again.
#define TILE_ROWS 8u
#define TILE_VECTORS 8u   // twice those of Metal: on a GeForce RTX 4060 Ti, four take two to five times as long on a large BF16 matrix
#define TILE (TILE_ROWS * TILE_VECTORS)   // 16 KiB of partial sums; one result per invocation, so GROUP at most

struct Pair {
    float first, second;
};

// The two weights of pair `i` of a row of the workgroup: what a format has of its own. `held`: rows of the matrix in memory, which tells where the scales are.
struct RowsBf16 {
    const uint* from;
    uint        words;
    __device__ RowsBf16(const uint* w, uint, uint columns, uint firstRow) : from(w + static_cast<size_t>(firstRow) * (columns / 2u)), words(columns / 2u) {}
    __device__ __forceinline__ Pair pair(uint row, uint i) const {
        const uint both = from[row * words + i];
        return {floatOf(both << 16), floatOf(both & 0xFFFF0000u)};
    }
};
// One byte a weight, E4M3 or a whole number (lm::kernels::packWhole8), then a scale for 32 weights: the exponent field of the float, 0 for a block of zeros.
template <bool WHOLE>
struct RowsBytes {
    const uint* from;
    const byte* scales;
    uint        words, blocks;
    __device__ RowsBytes(const uint* w, uint held, uint columns, uint firstRow)
        : from(w + static_cast<size_t>(firstRow) * (columns / 4u)),
          scales(reinterpret_cast<const byte*>(w) + static_cast<size_t>(held) * columns + static_cast<size_t>(firstRow) * (columns / 32u)), words(columns / 4u), blocks(columns / 32u) {}
    __device__ __forceinline__ static float value(uint code) { return WHOLE ? static_cast<float>(static_cast<signed char>(code)) : e4m3(code); }
    __device__ __forceinline__ Pair pair(uint row, uint i) const {
        const uint  codes = from[row * words + i / 2u] >> ((i & 1u) * 16u);
        const float scale = floatOf(static_cast<uint>(scales[row * blocks + i / 16u]) << 23);
        return {value(codes & 0xFFu) * scale, value((codes >> 8) & 0xFFu) * scale};
    }
};
typedef RowsBytes<false> RowsFp8;
typedef RowsBytes<true>  RowsWhole8;
// lm::kernels::packWhole6: the low four bits of the codes of all the rows, the two above, then the scales.
struct RowsWhole6 {
    const byte *low, *high, *scales;
    uint        pairs, blocks;
    __device__ RowsWhole6(const uint* w, uint held, uint columns, uint firstRow)
        : low(reinterpret_cast<const byte*>(w) + static_cast<size_t>(firstRow) * (columns / 2u)),
          high(reinterpret_cast<const byte*>(w) + static_cast<size_t>(held) * (columns / 2u) + static_cast<size_t>(firstRow) * (columns / 4u)),
          scales(reinterpret_cast<const byte*>(w) + static_cast<size_t>(held) * (columns / 2u + columns / 4u) + static_cast<size_t>(firstRow) * (columns / 32u)), pairs(columns / 2u), blocks(columns / 32u) {}
    __device__ __forceinline__ static float value(uint code) { return static_cast<float>(static_cast<int>(code << 26) >> 26); }
    __device__ __forceinline__ Pair pair(uint row, uint i) const {
        const uint  at = row * pairs + i, fours = low[at], twos = static_cast<uint>(high[at / 2u]) >> (4u * (i & 1u)), exponent = scales[row * blocks + i / 16u];
        const float scale = exponent == 0u ? 0.0f : floatOf((exponent << 21) + (65u << 23));   // lm::kernels::scaleOfWhole6
        return {value((fours & 15u) | ((twos & 3u) << 4)) * scale, value((fours >> 4) | ((twos & 12u) << 2)) * scale};
    }
};

// --- One vector: ROWS rows a workgroup, as matvecFp8. `rows`: those computed, the first of the `held` in memory --------------

template <class Rows>
__device__ __forceinline__ void alone(const uint* flag, const uint* w, const float* x, float* y, uint rows, uint columns, uint rounded, uint held, float* partial) {
    if (stopped(flag)) return;
    const uint firstRow = blockIdx.x * ROWS, mine = least(ROWS, rows - firstRow), pairs = columns / 2u, me = threadIdx.x;
    const Rows weights(w, held, columns, firstRow);
    for (uint r = 0u; r < mine; ++r) {
        float sum = 0.0f;
        for (uint i = me; i < pairs; i += GROUP) {
            const Pair both = weights.pair(r, i);
            sum += both.first * x[2u * i] + both.second * x[2u * i + 1u];
        }
        partial[r * GROUP + me] = sum;
    }
    __syncthreads();
    if (me < mine) y[firstRow + me] = stored(gather(partial, me), rounded);
}
KERNEL matvecWhole8(const uint* flag, const uint* w, const float* x, float* y, uint rows, uint columns, uint rounded, uint held) {
    __shared__ float partial[ROWS * GROUP];
    alone<RowsWhole8>(flag, w, x, y, rows, columns, rounded, held, partial);
}
KERNEL matvecWhole6(const uint* flag, const uint* w, const float* x, float* y, uint rows, uint columns, uint rounded, uint held) {
    __shared__ float partial[ROWS * GROUP];
    alone<RowsWhole6>(flag, w, x, y, rows, columns, rounded, held, partial);
}

// --- Several vectors -------------------------------------------------------------------------------------------------------

// The partial sums of the tile for VECTORS vectors, of which `vectors` are asked: a tile at the edge computes its last vector and its last row
// again. The count is known to the compiler, so that a pass of two tokens does not pay for eight.
template <class Rows, uint VECTORS>
__device__ __forceinline__ void tileSums(const Rows& weights, const float* in, uint inputStride, uint rows, uint vectors, uint pairs, float* partial) {
    const uint me = threadIdx.x;
    float      sums[TILE_ROWS][VECTORS] = {};
    for (uint i = me; i < pairs; i += GROUP) {
        Pair xs[VECTORS];
#pragma unroll
        for (uint v = 0u; v < VECTORS; ++v) {
            const float* const from = in + static_cast<size_t>(least(v, vectors - 1u)) * inputStride + 2u * i;
            xs[v]                   = {from[0], from[1]};
        }
#pragma unroll
        for (uint r = 0u; r < TILE_ROWS; ++r) {
            const Pair both = weights.pair(least(r, rows - 1u), i);
#pragma unroll
            for (uint v = 0u; v < VECTORS; ++v) sums[r][v] += both.first * xs[v].first + both.second * xs[v].second;
        }
    }
#pragma unroll
    for (uint r = 0u; r < TILE_ROWS; ++r)
#pragma unroll
        for (uint v = 0u; v < VECTORS; ++v) partial[(r * TILE_VECTORS + v) * GROUP + me] = sums[r][v];
}

template <class Rows>
__device__ __forceinline__ void shared(const uint* flag, const uint* w, const float* x, uint inputStride, float* y, uint stride, uint allRows, uint columns, uint allVectors, uint rounded, float* partial) {
    if (stopped(flag)) return;
    const uint firstRow = blockIdx.x * TILE_ROWS, firstVector = blockIdx.y * TILE_VECTORS, pairs = columns / 2u, me = threadIdx.x;
    const uint rows = least(TILE_ROWS, allRows - firstRow), vectors = least(TILE_VECTORS, allVectors - firstVector);
    const Rows         weights(w, allRows, columns, firstRow);
    const float* const in = x + static_cast<size_t>(firstVector) * inputStride;
    if (vectors <= 2u) tileSums<Rows, 2u>(weights, in, inputStride, rows, vectors, pairs, partial);
    else if (vectors <= 4u) tileSums<Rows, 4u>(weights, in, inputStride, rows, vectors, pairs, partial);
    else tileSums<Rows, TILE_VECTORS>(weights, in, inputStride, rows, vectors, pairs, partial);
    __syncthreads();
    const uint r = me / TILE_VECTORS, v = me % TILE_VECTORS;
    if (me < TILE && r < rows && v < vectors) y[static_cast<size_t>(firstVector + v) * stride + firstRow + r] = stored(gather(partial, me), rounded);
}

#define SHARED(name, Rows)                                                                                                                                                          \
    KERNEL name(const uint* flag, const uint* w, const float* x, uint inputStride, float* y, uint stride, uint rows, uint columns, uint vectors, uint rounded) {                    \
        __shared__ float partial[TILE * GROUP];                                                                                                                                     \
        shared<Rows>(flag, w, x, inputStride, y, stride, rows, columns, vectors, rounded, partial);                                                                                 \
    }
SHARED(sharedBf16, RowsBf16)
SHARED(sharedFp8, RowsFp8)
SHARED(sharedWhole8, RowsWhole8)
SHARED(sharedWhole6, RowsWhole6)
