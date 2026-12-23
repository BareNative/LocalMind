// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — CUDA kernels
// Role: Several vectors by one matrix, BF16 or FP8: the chunks of a prompt and the vision encoder.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: Each sum is that of matvecBf16 or of matvecFp8, term by term: a prompt read by chunks gives the bits of the same prompt read token by token. Change them together. The tile is the one CudaContext.cpp tells in its streams::Traits, and the arithmetic that of metal/products.metal

// A workgroup reads TILE_ROWS rows once for TILE_VECTORS vectors: alone, each vector reads the whole matrix again.
#define TILE_ROWS 8u
#define TILE_VECTORS 8u   // twice those of Metal: on a GeForce RTX 4060 Ti, four take two to five times as long on a large BF16 matrix
#define TILE (TILE_ROWS * TILE_VECTORS)   // 16 KiB of partial sums; one result per invocation, so GROUP at most

struct Pair {
    float first, second;
};

// The two weights of pair `i` of a row of the tile: what a format has of its own.
struct RowsBf16 {
    const uint* from;
    uint        words;
    __device__ RowsBf16(const uint* w, uint, uint columns, uint firstRow) : from(w + static_cast<size_t>(firstRow) * (columns / 2u)), words(columns / 2u) {}
    __device__ __forceinline__ Pair pair(uint row, uint i) const {
        const uint both = from[row * words + i];
        return {floatOf(both << 16), floatOf(both & 0xFFFF0000u)};
    }
};
struct RowsFp8 {
    const uint* from;
    const byte* scales;
    uint        words, blocks;
    __device__ RowsFp8(const uint* w, uint rows, uint columns, uint firstRow)
        : from(w + static_cast<size_t>(firstRow) * (columns / 4u)),
          scales(reinterpret_cast<const byte*>(w) + static_cast<size_t>(rows) * columns + static_cast<size_t>(firstRow) * (columns / 32u)), words(columns / 4u), blocks(columns / 32u) {}
    __device__ __forceinline__ Pair pair(uint row, uint i) const {
        const uint  codes = from[row * words + i / 2u] >> ((i & 1u) * 16u);
        const float scale = floatOf(static_cast<uint>(scales[row * blocks + i / 16u]) << 23);
        return {e4m3(codes & 0xFFu) * scale, e4m3((codes >> 8) & 0xFFu) * scale};
    }
};

template <class Rows>
__device__ __forceinline__ void matmat(const uint* w, const float* x, float* y, uint allRows, uint columns, uint allVectors, float* partial) {
    const uint firstRow = blockIdx.x * TILE_ROWS, firstVector = blockIdx.y * TILE_VECTORS, pairs = columns / 2u, me = threadIdx.x;
    const uint rows = least(TILE_ROWS, allRows - firstRow), vectors = least(TILE_VECTORS, allVectors - firstVector);
    const Rows         weights(w, allRows, columns, firstRow);
    const float* const in = x + static_cast<size_t>(firstVector) * columns;
    float              sums[TILE_ROWS][TILE_VECTORS] = {};
    for (uint i = me; i < pairs; i += GROUP) {
        Pair xs[TILE_VECTORS];
        for (uint v = 0u; v < TILE_VECTORS; ++v) {   // a tile at the edge computes its last vector and its last row again
            const float* const from = in + static_cast<size_t>(least(v, vectors - 1u)) * columns + 2u * i;
            xs[v]                   = {from[0], from[1]};
        }
        for (uint r = 0u; r < TILE_ROWS; ++r) {
            const Pair both = weights.pair(least(r, rows - 1u), i);
            for (uint v = 0u; v < TILE_VECTORS; ++v) sums[r][v] += both.first * xs[v].first + both.second * xs[v].second;
        }
    }
    for (uint r = 0u; r < TILE_ROWS; ++r)
        for (uint v = 0u; v < TILE_VECTORS; ++v) partial[(r * TILE_VECTORS + v) * GROUP + me] = sums[r][v];
    __syncthreads();
    const uint r = me / TILE_VECTORS, v = me % TILE_VECTORS;
    if (me < TILE && r < rows && v < vectors) y[static_cast<size_t>(firstVector + v) * allRows + firstRow + r] = gather(partial, me);
}
KERNEL matmatBf16(const uint* w, const float* x, float* y, uint rows, uint columns, uint vectors) {
    __shared__ float partial[TILE * GROUP];
    matmat<RowsBf16>(w, x, y, rows, columns, vectors, partial);
}
KERNEL matmatFp8(const uint* w, const float* x, float* y, uint rows, uint columns, uint vectors) {
    __shared__ float partial[TILE * GROUP];
    matmat<RowsFp8>(w, x, y, rows, columns, vectors, partial);
}
