// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — Metal kernels
// Role: The two operations of the vision encoder: a matrix by many vectors, and full attention over one head.
// Thread: GPU invocations, 64 per threadgroup | Alloc: none
// LLM: The arithmetic of encoder_matmul.comp and encoder_attend.comp; the order of the sums is free (Device::matmul)

struct EncoderMatmul {
    device const uint2*  w;
    device const float4* x;
    device float*        y;
    uint                 rows, columns, vectors;
};
// Four rows by four vectors per invocation, 32 by 32 per threadgroup.
KERNEL(encoderMatmul, EncoderMatmul) {
    const uint row = (group.x * 8u + me % 8u) * 4u, vector_ = (group.y * 8u + me / 8u) * 4u;
    if (row >= a.rows || vector_ >= a.vectors) return;
    const uint quads = a.columns / 4u;
    // Past the last row or vector the same one is read again, and not written.
    ulong r[4], v[4];
    for (uint k = 0u; k < 4u; ++k) {
        r[k] = ulong(min(row + k, a.rows - 1u)) * quads;
        v[k] = ulong(min(vector_ + k, a.vectors - 1u)) * quads;
    }
    float4 sums[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};   // of a vector, by row
    for (uint i = 0u; i < quads; ++i) {
        float4x4 weights;   // a row of the matrix in each row
        for (uint k = 0u; k < 4u; ++k) {
            const uint2  pair = a.w[r[k] + i];
            const float4 four = as_type<float4>(uint4(pair.x << 16, pair.x & 0xFFFF0000u, pair.y << 16, pair.y & 0xFFFF0000u));
            for (uint c = 0u; c < 4u; ++c) weights[c][k] = four[c];
        }
        for (uint j = 0u; j < 4u; ++j) {
            const float4 four = a.x[v[j] + i];
            sums[j]           = fma(weights[3], float4(four.w), fma(weights[2], float4(four.z), fma(weights[1], float4(four.y), fma(weights[0], float4(four.x), sums[j]))));
        }
    }
    for (uint j = 0u; j < min(4u, a.vectors - vector_); ++j)
        for (uint k = 0u; k < min(4u, a.rows - row); ++k) a.y[ulong(vector_ + j) * a.rows + row + k] = sums[j][k];
}

struct EncoderAttend {
    device const float4* x;
    device float4*       y;
    uint                 count, width, first;
    float                scale;
};
// One query per threadgroup. `x` holds the queries, the keys then the values, `count` rows of each.
KERNEL(encoderAttend, EncoderAttend) {
    threadgroup float4 query[64];
    threadgroup float  score[64], weight[64];
    const uint         quads = a.width / 4u, position = a.first + group.x;
    device const float4 *const keys = a.x + ulong(a.count) * quads, *const values = keys + ulong(a.count) * quads;
    if (me < quads) query[me] = a.x[ulong(position) * quads + me];
    float4 sum     = float4(0.0f);   // of the me-th four values of the output, for me < quads
    float  highest = -3.0e38f, total = 0.0f;
    for (uint block = 0u; block < a.count; block += 64u) {
        const uint n = min(64u, a.count - block);
        threadgroup_barrier(mem_flags::mem_threadgroup);   // the query is written, or the weights of the last block are read
        if (me < n) {
            device const float4* const key     = keys + ulong(block + me) * quads;
            float4                     product = float4(0.0f);
            for (uint i = 0u; i < quads; ++i) product = fma(query[i], key[i], product);
            score[me] = (product.x + product.y + product.z + product.w) * a.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float top = highest;
        for (uint k = 0u; k < n; ++k) top = fmax(top, score[k]);
        const float shrink = exp(highest - top);
        highest            = top;
        if (me < n) weight[me] = exp(score[me] - top);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total *= shrink;
        sum *= shrink;
        for (uint k = 0u; k < n; ++k) total += weight[k];
        if (me < quads)
            for (uint k = 0u; k < n; ++k) sum += weight[k] * values[ulong(block + k) * quads + me];
    }
    if (me < quads) a.y[ulong(position) * quads + me] = sum / total;
}
