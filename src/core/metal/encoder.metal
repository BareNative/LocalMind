// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — Metal kernels
// Role: The full attention of the vision encoder over one head. Its matrices are computed by matmatBf16 (products.metal).
// Thread: GPU invocations, 64 per threadgroup | Alloc: none
// LLM: The arithmetic of encoder_attend.comp; the order of the sums is free (Device::attend)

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
