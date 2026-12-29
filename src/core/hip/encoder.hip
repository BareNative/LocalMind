// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — kernels of HIP and CUDA
// Role: The two operations of the vision encoder: a matrix by many vectors, and full attention over one head.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: The arithmetic of encoder_matmul.comp and encoder_attend.comp; the order of the sums is free (Device::matmul)

// Four rows by four vectors per invocation, 32 by 32 per workgroup.
KERNEL encoderMatmul(const uint2* w, const float4* x, float* y, uint rows, uint columns, uint vectors) {
    const uint row = (blockIdx.x * 8u + threadIdx.x % 8u) * 4u, vector = (blockIdx.y * 8u + threadIdx.x / 8u) * 4u;
    if (row >= rows || vector >= vectors) return;
    const uint quads = columns / 4u;
    // Past the last row or vector the same one is read again, and not written.
    size_t r[4], v[4];
    for (uint k = 0u; k < 4u; ++k) {
        r[k] = static_cast<size_t>(least(row + k, rows - 1u)) * quads;
        v[k] = static_cast<size_t>(least(vector + k, vectors - 1u)) * quads;
    }
    float sums[4][4] = {};   // [vector][row]
    for (uint i = 0u; i < quads; ++i) {
        float4 xs[4];
        for (uint j = 0u; j < 4u; ++j) xs[j] = x[v[j] + i];
        for (uint k = 0u; k < 4u; ++k) {
            const uint2 pair = w[r[k] + i];
            const float a = floatOf(pair.x << 16), b = floatOf(pair.x & 0xFFFF0000u), c = floatOf(pair.y << 16), d = floatOf(pair.y & 0xFFFF0000u);
            for (uint j = 0u; j < 4u; ++j) sums[j][k] = fmaf(d, xs[j].w, fmaf(c, xs[j].z, fmaf(b, xs[j].y, fmaf(a, xs[j].x, sums[j][k]))));
        }
    }
    for (uint j = 0u; j < least(4u, vectors - vector); ++j)
        for (uint k = 0u; k < least(4u, rows - row); ++k) y[static_cast<size_t>(vector + j) * rows + row + k] = sums[j][k];
}

// One query per workgroup. `x` holds the queries, the keys then the values, `count` rows of each.
KERNEL encoderAttend(const float4* x, float4* y, uint count, uint width, uint first, float scale) {
    __shared__ float4 query[64];
    __shared__ float  score[64], weight[64];
    const uint        quads = width / 4u, me = first + blockIdx.x, t = threadIdx.x;
    const float4 *const keys = x + static_cast<size_t>(count) * quads, *const values = keys + static_cast<size_t>(count) * quads;
    if (t < quads) query[t] = x[static_cast<size_t>(me) * quads + t];
    float4 sum     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);   // of the t-th four values of the output, for t < quads
    float  highest = -3.0e38f, total = 0.0f;
    for (uint block = 0u; block < count; block += 64u) {
        const uint n = least(64u, count - block);
        __syncthreads();   // the query is written, or the weights of the last block are read
        if (t < n) {
            const float4* const key     = keys + static_cast<size_t>(block + t) * quads;
            float               product = 0.0f;
            for (uint i = 0u; i < quads; ++i) product = fmaf(query[i].w, key[i].w, fmaf(query[i].z, key[i].z, fmaf(query[i].y, key[i].y, fmaf(query[i].x, key[i].x, product))));
            score[t] = product * scale;
        }
        __syncthreads();
        float top = highest;
        for (uint a = 0u; a < n; ++a) top = fmaxf(top, score[a]);
        const float shrink = expf(highest - top);
        highest            = top;
        if (t < n) weight[t] = expf(score[t] - top);
        __syncthreads();
        total *= shrink;
        sum.x *= shrink, sum.y *= shrink, sum.z *= shrink, sum.w *= shrink;
        for (uint a = 0u; a < n; ++a) total += weight[a];
        if (t < quads)
            for (uint a = 0u; a < n; ++a) {
                const float4 value = values[static_cast<size_t>(block + a) * quads + t];
                sum.x += weight[a] * value.x, sum.y += weight[a] * value.y, sum.z += weight[a] * value.z, sum.w += weight[a] * value.w;
            }
    }
    if (t < quads) y[static_cast<size_t>(me) * quads + t] = make_float4(sum.x / total, sum.y / total, sum.z / total, sum.w / total);
}
