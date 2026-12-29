// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — Direct3D 12 kernels
// Role: Full attention of the vision encoder. Its matrices take the kernel of a prompt, matmatBf16 (products.hlsl).
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: One dispatch per head: a workgroup computes one query against every key by blocks of 64, whose scores and weights lie in the shared memory. The softmax follows the largest score as it grows, so no pass reads the scores twice

#include "shared.hlsl"

struct Attention {
    uint  count, width, first;
    float scale;
};
ARGUMENTS(Attention);

groupshared float4 query[64];
groupshared float  score[64], weight[64];

float4 fourAt(Floats from, uint i) { return float4(from[4u * i], from[4u * i + 1u], from[4u * i + 2u], from[4u * i + 3u]); }

// One query per workgroup. `x` holds the queries, the keys then the values, `count` rows of each.
KERNEL(encoderAttend) {
    const Floats    x = floats0, y = floats1;
    const Attention a = a_Attention;
    const uint      quads = a.width / 4u, position = a.first + group.x, keys = a.count * quads, values = 2u * keys;
    if (me < quads) query[me] = fourAt(x, position * quads + me);
    float4 sum     = 0.0f;   // of the me-th four values of the output, for me < quads
    float  highest = -3.0e38f, total = 0.0f;
    uint   k;
    for (uint block = 0u; block < a.count; block += 64u) {
        const uint n = min(64u, a.count - block);
        GroupMemoryBarrierWithGroupSync();   // the query is written, or the weights of the last block are read
        if (me < n) {
            const uint key     = keys + (block + me) * quads;
            float4     product = 0.0f;
            for (uint i = 0u; i < quads; ++i) product = mad(query[i], fourAt(x, key + i), product);
            score[me] = (product.x + product.y + product.z + product.w) * a.scale;
        }
        GroupMemoryBarrierWithGroupSync();
        float top = highest;
        for (k = 0u; k < n; ++k) top = max(top, score[k]);
        const float shrink = exp(highest - top);
        highest            = top;
        if (me < n) weight[me] = exp(score[me] - top);
        GroupMemoryBarrierWithGroupSync();
        total *= shrink;
        sum *= shrink;
        for (k = 0u; k < n; ++k) total += weight[k];
        if (me < quads)
            for (k = 0u; k < n; ++k) sum += weight[k] * fourAt(x, values + (block + k) * quads + me);
    }
    if (me >= quads) return;
    const float4 mean = sum / total;
    const uint   to   = 4u * (position * quads + me);
    for (k = 0u; k < 4u; ++k) y[to + k] = mean[k];
}
