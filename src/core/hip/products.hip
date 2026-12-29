// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — kernels of HIP and CUDA
// Role: y = W x for the matrices of the trunk: BF16, FP8 and the blocks of a GGUF file.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: matvecBf16 and matvecFp8 must give the same bits on the same weights: change the two together, with their order of sums (not that of matvec_bf16.comp: the last bits differ from Vulkan)

// A workgroup computes ROWS rows one after the other. Its invocations take the columns in turn, a pair each, so that a wavefront
// reads neighbouring words in one access; with a range of columns each, it read as many cache lines as it has invocations, and
// a wide BF16 matrix took seventeen times longer (docs/inference/hip.md). The last step adds the partial sums in the order of the
// invocations.

// The sum of the partial sums of row `me`.
__device__ __forceinline__ float gather(const float* partial, uint me) {
    float total = 0.0f;
    for (uint i = 0u; i < GROUP; ++i) total += partial[me * GROUP + i];
    return total;
}

// What a product writes: `rounded`, to BF16, as roundValues would after it.
__device__ __forceinline__ float stored(float value, uint rounded) { return rounded != 0u ? roundBf16(value) : value; }

KERNEL matvecBf16(const uint* flag, const uint* w, const float* x, float* y, uint rows, uint columns, uint rounded) {
    __shared__ float partial[ROWS * GROUP];
    if (stopped(flag)) return;
    const uint firstRow = blockIdx.x * ROWS, mine = least(ROWS, rows - firstRow), words = columns / 2u, me = threadIdx.x;
    for (uint r = 0u; r < mine; ++r) {
        const uint* const row = w + static_cast<size_t>(firstRow + r) * words;
        float             sum = 0.0f;
        for (uint i = me; i < words; i += GROUP) {
            const uint pair = row[i];
            sum += floatOf(pair << 16) * x[2u * i] + floatOf(pair & 0xFFFF0000u) * x[2u * i + 1u];
        }
        partial[r * GROUP + me] = sum;
    }
    __syncthreads();
    if (me < mine) y[firstRow + me] = stored(gather(partial, me), rounded);
}

// The codes of the rows, then their scales, one byte each: the exponent field of the float, 0 for a block of zeros.
KERNEL matvecFp8(const uint* flag, const uint* w, const float* x, float* y, uint rows, uint columns, uint rounded) {
    __shared__ float partial[ROWS * GROUP];
    if (stopped(flag)) return;
    const uint firstRow = blockIdx.x * ROWS, mine = least(ROWS, rows - firstRow), pairs = columns / 2u, blocks = columns / 32u, me = threadIdx.x;
    const byte* const scales = reinterpret_cast<const byte*>(w) + static_cast<size_t>(rows) * columns;
    for (uint r = 0u; r < mine; ++r) {
        const uint* const row   = w + static_cast<size_t>(firstRow + r) * (columns / 4u);
        const byte* const first = scales + static_cast<size_t>(firstRow + r) * blocks;
        float             sum   = 0.0f;
        for (uint i = me; i < pairs; i += GROUP) {
            const uint  codes = row[i / 2u] >> ((i & 1u) * 16u);
            const float scale = floatOf(static_cast<uint>(first[i / 16u]) << 23);
            sum += (e4m3(codes & 0xFFu) * scale) * x[2u * i] + (e4m3((codes >> 8) & 0xFFu) * scale) * x[2u * i + 1u];
        }
        partial[r * GROUP + me] = sum;
    }
    __syncthreads();
    if (me < mine) y[firstRow + me] = stored(gather(partial, me), rounded);
}

// --- Blocks of a GGUF file: one invocation per row, the sums of a block in the order of its shader --------------------

__device__ __forceinline__ float halfFloat(const byte* at) {   // IEEE half, little endian, at any address
    return halfValue(static_cast<uint>(at[0]) | (static_cast<uint>(at[1]) << 8));
}

struct BlockQ8 {
    static constexpr uint weights = 32u, bytes = 34u;
    __device__ static float sum(const byte* at, const float* x) {
        float total = 0.0f;
        for (uint i = 0u; i < 32u; ++i) total += static_cast<float>(static_cast<signed char>(at[2u + i])) * x[i];
        return halfFloat(at) * total;
    }
};

struct BlockQ6 {
    static constexpr uint weights = 256u, bytes = 210u;
    __device__ static float sum(const byte* at, const float* x) {
        float total = 0.0f;
        for (uint n = 0u; n < 2u; ++n) {
            const byte *low = at + 64u * n, *high = at + 128u + 32u * n, *scale = at + 192u + 8u * n;
            float       part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint half16 = 0u; half16 < 2u; ++half16) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint k = 0u; k < 16u; ++k) {
                    const uint l = half16 * 16u + k, lo = low[l], lo2 = low[l + 32u], hi = high[l];
                    const float* const from = x + 128u * n + l;
                    s[0] += static_cast<float>(static_cast<int>((lo & 0xFu) | ((hi & 3u) << 4)) - 32) * from[0];
                    s[1] += static_cast<float>(static_cast<int>((lo2 & 0xFu) | (((hi >> 2) & 3u) << 4)) - 32) * from[32];
                    s[2] += static_cast<float>(static_cast<int>((lo >> 4) | (((hi >> 4) & 3u) << 4)) - 32) * from[64];
                    s[3] += static_cast<float>(static_cast<int>((lo2 >> 4) | (((hi >> 6) & 3u) << 4)) - 32) * from[96];
                }
                for (uint t = 0u; t < 4u; ++t) part[t] += static_cast<float>(static_cast<signed char>(scale[half16 + 2u * t])) * s[t];
            }
            total += part[0] + part[1] + part[2] + part[3];
        }
        return halfFloat(at + 208u) * total;
    }
};

struct BlockQ4 {
    static constexpr uint weights = 256u, bytes = 144u;
    __device__ static float sum(const byte* at, const float* x) {
        const float       d = halfFloat(at), dmin = halfFloat(at + 2u);
        const byte *const s = at + 4u, *const codes = at + 16u;
        float             total = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            // The scale and the minimum of the sub-blocks 2j and 2j + 1 (get_scale_min_k4 of ggml).
            float sc[2], mn[2];
            for (uint k = 0u; k < 2u; ++k) {
                const uint i = 2u * j + k;
                if (i < 4u) {
                    sc[k] = static_cast<float>(s[i] & 63u);
                    mn[k] = static_cast<float>(s[i + 4u] & 63u);
                }
                else {
                    sc[k] = static_cast<float>((s[i + 4u] & 0xFu) | ((s[i - 4u] >> 6) << 4));
                    mn[k] = static_cast<float>((s[i + 4u] >> 4) | ((s[i] >> 6) << 4));
                }
            }
            float lowDot = 0.0f, lowSum = 0.0f, highDot = 0.0f, highSum = 0.0f;
            for (uint l = 0u; l < 32u; ++l) {
                const uint  q = codes[32u * j + l];
                const float a = x[64u * j + l], b = x[64u * j + 32u + l];
                lowDot += static_cast<float>(q & 0xFu) * a;
                lowSum += a;
                highDot += static_cast<float>(q >> 4) * b;
                highSum += b;
            }
            total += d * sc[0] * lowDot - dmin * mn[0] * lowSum + d * sc[1] * highDot - dmin * mn[1] * highSum;
        }
        return total;
    }
};

template <class Block>
__device__ __forceinline__ void matvecBlocks(const uint* flag, const byte* w, const float* x, float* y, uint rows, uint columns, uint rounded) {
    const uint row = itemIndex();
    if (row >= rows || stopped(flag)) return;
    const uint  blocks = columns / Block::weights;
    const byte* at     = w + static_cast<size_t>(row) * blocks * Block::bytes;
    float       sum    = 0.0f;
    for (uint b = 0u; b < blocks; ++b, at += Block::bytes) sum += Block::sum(at, x + b * Block::weights);
    y[row] = stored(sum, rounded);
}
KERNEL matvecQ8(const uint* flag, const byte* w, const float* x, float* y, uint rows, uint columns, uint rounded) { matvecBlocks<BlockQ8>(flag, w, x, y, rows, columns, rounded); }
KERNEL matvecQ6(const uint* flag, const byte* w, const float* x, float* y, uint rows, uint columns, uint rounded) { matvecBlocks<BlockQ6>(flag, w, x, y, rows, columns, rounded); }
KERNEL matvecQ4(const uint* flag, const byte* w, const float* x, float* y, uint rows, uint columns, uint rounded) { matvecBlocks<BlockQ4>(flag, w, x, y, rows, columns, rounded); }
