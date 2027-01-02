// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-26
//
// LocalMind — HIP and CUDA kernels
// Role: Routed experts, each over the tokens that chose it: a row of the MXFP4 weights is read once for up to eight of them.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: The bits of expertProduct for each token, whichever tokens share its group: same terms, same order of the sums. Change them together (docs/adr/0105)

// Where the experts of the host are once copied: `count` of them, side by side from `at`; those of `slots`, in this order.
struct Passing {
    const uint* at;
    uint        count;
    uint        slots[16];
};

__device__ __forceinline__ const uint* expertAt(const Slots& all, const Passing& passing, uint slot) {
    if (passing.count == 0u) return slotAt(all, slot);
    for (uint i = 0u; i < passing.count; ++i)
        if (passing.slots[i] == slot) return passing.at + static_cast<size_t>(i) * all.slotWords;
    return nullptr;
}

// The partial sums of `mine` rows for USES tokens; those past `count` do the last one again, and nobody reads them.
template <uint USES, uint GROUPED>
__device__ __forceinline__ void groupedSums(const uint* slot, const ExpertMatrix& m, const float* const* in, uint count, uint firstRow, uint mine, float* partial) {
    const uint words = m.groups * 4u;   // eight codes each
    SHARE(words);
    const float* from[USES];
    for (uint u = 0u; u < USES; ++u) from[u] = in[least(u, count - 1u)];
    for (uint r = 0u; r < mine; ++r) {
        const uint* const codes  = slot + m.codes + (firstRow + r) * words;
        const uint        scales = (firstRow + r) * m.groups;
        float             sum[USES] = {};
        for (uint i = begin; i < end; ++i) {
            const uint exponent = exponentAt(slot + m.scales, scales + (i >> 2));
            if (exponent == 0u) continue;
            const uint  word  = codes[i];
            const float scale = floatOf(exponent << 23);
            float       w[8];
            for (uint k = 0u; k < 8u; ++k) w[k] = E2M1[(word >> (4u * k)) & 15u];
            for (uint u = 0u; u < USES; ++u) {
                const float* const v     = from[u] + i * 8u;
                const float        eight = w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3] + w[4] * v[4] + w[5] * v[5] + w[6] * v[6] + w[7] * v[7];
                sum[u] += eight * scale;
            }
        }
        for (uint u = 0u; u < USES; ++u) partial[(r * GROUPED + u) * GROUP + me] = sum[u];
    }
}

// Jobs of three words (slot, first use, uses), `parts` layers of the dispatch each, a layer taking GROUPED of the uses. `rowsOf`: for each use the
// row it reads (first matrix, whose results follow the uses) or writes (second, whose inputs do).
template <uint GROUPED, uint GROUPED_ROWS>
__device__ __forceinline__ void grouped(const uint* flag, const Slots& all, const ExpertMatrix& m, const Passing& passing, const uint* jobs, uint parts, const uint* rowsOf, const float* x, float* y,
                                        const float* table, float* partial) {
    if (stopped(flag)) return;
    const uint* const job  = jobs + (blockIdx.y / parts) * 3u;
    const uint        done = (blockIdx.y % parts) * GROUPED;
    if (done >= job[2]) return;
    const uint* const slot = expertAt(all, passing, job[0]);
    if (slot == nullptr) return;
    const bool second = table == nullptr;
    const uint first = job[1] + done, count = least(GROUPED, job[2] - done), firstRow = blockIdx.x * GROUPED_ROWS, mine = least(GROUPED_ROWS, m.rows - firstRow), here = threadIdx.x;
    const float* in[GROUPED];
    for (uint u = 0u; u < count; ++u) in[u] = x + static_cast<size_t>(second ? first + u : rowsOf[first + u]) * m.groups * 32u;
    if (count == 1u) groupedSums<1u, GROUPED>(slot, m, in, count, firstRow, mine, partial);
    else if (count == 2u) groupedSums<2u, GROUPED>(slot, m, in, count, firstRow, mine, partial);
    else if (GROUPED == 4u || count <= 4u) groupedSums<4u, GROUPED>(slot, m, in, count, firstRow, mine, partial);
    else groupedSums<GROUPED, GROUPED>(slot, m, in, count, firstRow, mine, partial);
    __syncthreads();
    const uint r = here / GROUPED, u = here % GROUPED;
    if (r >= mine || u >= count) return;
    const float total = gather(partial, here);
    y[static_cast<size_t>(second ? rowsOf[first + u] : first + u) * m.rows + firstRow + r] = second ? total : activation(table, roundBf16(total));
}

// The two matrices of an expert have the same weights the other way round: long rows are read best two at a time for four tokens, short ones one
// at a time for eight (docs/adr/0105).
KERNEL groupedShort(const uint* flag, Slots all, ExpertMatrix m, Passing passing, const uint* jobs, uint parts, const uint* rowsOf, const float* x, float* y, const float* table) {
    __shared__ float partial[8u * GROUP];
    grouped<8u, 1u>(flag, all, m, passing, jobs, parts, rowsOf, x, y, table, partial);
}
KERNEL groupedLong(const uint* flag, Slots all, ExpertMatrix m, Passing passing, const uint* jobs, uint parts, const uint* rowsOf, const float* x, float* y, const float* table) {
    __shared__ float partial[2u * 4u * GROUP];
    grouped<4u, 2u>(flag, all, m, passing, jobs, parts, rowsOf, x, y, table, partial);
}
