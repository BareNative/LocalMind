// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-26
//
// LocalMind — HIP kernels
// Role: Several vectors by one matrix of the trunk, BF16 or FP8: a row of the weights is read once for up to SHARED_VECTORS of them.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: Each sum is that of matvecBf16 or of matvecFp8, term by term: change them together. Not compiled for CUDA, whose tiles are in cuda/tiles.cu. The shape was measured on RDNA 4 (docs/adr/0104)

// The vectors stay one after the other: interleaving them costs a pass over the inputs and reads the weights no faster.
#define SHARED_ROWS (ROWS < 8u ? ROWS : 8u)   // of a workgroup: a result per invocation, so SHARED_ROWS * SHARED_VECTORS is at most GROUP

// Row `row` of a matrix, two weights at a time: what a format has of its own.
struct RowBf16 {
    const uint* from;
    __device__ __forceinline__ RowBf16(const uint* w, uint, uint columns, uint row) : from(w + static_cast<size_t>(row) * (columns / 2u)) {}
    __device__ __forceinline__ void pair(uint i, float& first, float& second) const {
        const uint both = from[i];
        first = floatOf(both << 16), second = floatOf(both & 0xFFFF0000u);
    }
};
struct RowFp8 {
    const uint* from;
    const byte* scales;
    __device__ __forceinline__ RowFp8(const uint* w, uint rows, uint columns, uint row)
        : from(w + static_cast<size_t>(row) * (columns / 4u)), scales(reinterpret_cast<const byte*>(w) + static_cast<size_t>(rows) * columns + static_cast<size_t>(row) * (columns / 32u)) {}
    __device__ __forceinline__ void pair(uint i, float& first, float& second) const {
        const uint  codes = from[i / 2u] >> ((i & 1u) * 16u);
        const float scale = floatOf(static_cast<uint>(scales[i / 16u]) << 23);
        first = e4m3(codes & 0xFFu) * scale, second = e4m3((codes >> 8) & 0xFFu) * scale;
    }
};

// The partial sums of `mine` rows for exactly VECTORS vectors: the count is known to the compiler, which then unrolls the inner loop.
template <class Row, uint VECTORS>
__device__ __forceinline__ void sharedSums(const uint* w, const float* x, uint inputStride, uint rows, uint columns, uint firstRow, uint mine, float* partial) {
    const uint pairs = columns / 2u, me = threadIdx.x;
    for (uint r = 0u; r < mine; ++r) {
        const Row row(w, rows, columns, firstRow + r);
        float     sum[VECTORS] = {};
        for (uint i = me; i < pairs; i += GROUP) {
            float first, second;
            row.pair(i, first, second);
            for (uint v = 0u; v < VECTORS; ++v) {
                const float* const from = x + static_cast<size_t>(v) * inputStride + 2u * i;
                sum[v] += first * from[0] + second * from[1];
            }
        }
        for (uint v = 0u; v < VECTORS; ++v) partial[(r * VECTORS + v) * GROUP + me] = sum[v];
    }
}

template <class Row>
__device__ __forceinline__ void shared(const uint* flag, const uint* w, const float* x, uint inputStride, float* y, uint stride, uint rows, uint columns, uint vectors, uint rounded, float* partial) {
    if (stopped(flag)) return;
    const uint firstRow = blockIdx.x * SHARED_ROWS, mine = least(SHARED_ROWS, rows - firstRow), me = threadIdx.x;
    const uint firstVector = blockIdx.y * SHARED_VECTORS, count = least(SHARED_VECTORS, vectors - firstVector);
    const float* const in = x + static_cast<size_t>(firstVector) * inputStride;
    switch (count) {
    case 1u: sharedSums<Row, 1u>(w, in, inputStride, rows, columns, firstRow, mine, partial); break;
    case 2u: sharedSums<Row, 2u>(w, in, inputStride, rows, columns, firstRow, mine, partial); break;
    case 3u: sharedSums<Row, 3u>(w, in, inputStride, rows, columns, firstRow, mine, partial); break;
    case 4u: sharedSums<Row, 4u>(w, in, inputStride, rows, columns, firstRow, mine, partial); break;
    case 5u: sharedSums<Row, 5u>(w, in, inputStride, rows, columns, firstRow, mine, partial); break;
    case 6u: sharedSums<Row, 6u>(w, in, inputStride, rows, columns, firstRow, mine, partial); break;
    case 7u: sharedSums<Row, 7u>(w, in, inputStride, rows, columns, firstRow, mine, partial); break;
    default: sharedSums<Row, 8u>(w, in, inputStride, rows, columns, firstRow, mine, partial); break;
    }
    __syncthreads();
    if (me < mine * count) y[static_cast<size_t>(firstVector + me % count) * stride + firstRow + me / count] = stored(gather(partial, me), rounded);
}

KERNEL sharedBf16(const uint* flag, const uint* w, const float* x, uint inputStride, float* y, uint stride, uint rows, uint columns, uint vectors, uint rounded) {
    __shared__ float partial[SHARED_ROWS * SHARED_VECTORS * GROUP];
    shared<RowBf16>(flag, w, x, inputStride, y, stride, rows, columns, vectors, rounded, partial);
}
KERNEL sharedFp8(const uint* flag, const uint* w, const float* x, uint inputStride, float* y, uint stride, uint rows, uint columns, uint vectors, uint rounded) {
    __shared__ float partial[SHARED_ROWS * SHARED_VECTORS * GROUP];
    shared<RowFp8>(flag, w, x, inputStride, y, stride, rows, columns, vectors, rounded, partial);
}
