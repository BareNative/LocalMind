// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — HIP kernels
// Role: Routed experts: products with MXFP4 weights on floats or int8 activations, the activation between them and its roundings.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: The arithmetic and the order of sums of matvec_mxfp4.comp, routed_expert.comp, matvec_w4a8.comp and quantize_int8.comp. An expert outside the cache computes nothing: its slot is not an address

__constant__ float E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Where the experts are: arenas of `perArena` slots of `slotWords` words, `count` slots in all.
struct Slots {
    const uint* const* arenas;
    uint               count, perArena, slotWords;
};
__device__ __forceinline__ const uint* slotAt(const Slots& all, uint slot) {
    return slot < all.count ? all.arenas[slot / all.perArena] + static_cast<size_t>(slot % all.perArena) * all.slotWords : nullptr;
}

// One of the two matrices of an expert: where its codes and its scales start in the slot, in words.
struct ExpertMatrix {
    uint codes, scales, rows, groups;   // groups: columns / 32
};

__device__ __forceinline__ uint exponentAt(const uint* scales, uint i) { return reinterpret_cast<const byte*>(scales)[i]; }

// The invocations share the columns, a range each: the rows of an expert are short.
#define SHARE(count) const uint me = threadIdx.x, share = ((count) + GROUP - 1u) / GROUP, begin = least(count, me * share), end = least(count, begin + share)

// The experts of `slots`, one per layer of the dispatch: y[expert] = W x[expert], with the activation when `table` is given.
KERNEL expertProduct(const uint* flag, Slots all, ExpertMatrix m, const uint* slots, const float* x, uint inputStride, float* y, const float* table) {
    __shared__ float partial[ROWS * GROUP];
    if (stopped(flag)) return;
    const uint  expert = blockIdx.y;
    const uint* slot   = slotAt(all, slots[expert]);
    if (slot == nullptr) return;
    const uint         firstRow = blockIdx.x * ROWS, mine = least(ROWS, m.rows - firstRow), words = m.groups * 4u;   // eight codes each
    const float* const input    = x + static_cast<size_t>(expert) * inputStride;
    SHARE(words);
    for (uint r = 0u; r < mine; ++r) {
        const uint* const codes  = slot + m.codes + (firstRow + r) * words;
        const uint        scales = (firstRow + r) * m.groups;
        float             sum    = 0.0f;
        for (uint i = begin; i < end; ++i) {
            const uint exponent = exponentAt(slot + m.scales, scales + (i >> 2));
            if (exponent == 0u) continue;
            const uint         word = codes[i];
            const float* const v    = input + i * 8u;
            const float eight = E2M1[word & 15u] * v[0] + E2M1[(word >> 4) & 15u] * v[1] + E2M1[(word >> 8) & 15u] * v[2] + E2M1[(word >> 12) & 15u] * v[3] + E2M1[(word >> 16) & 15u] * v[4] +
                                E2M1[(word >> 20) & 15u] * v[5] + E2M1[(word >> 24) & 15u] * v[6] + E2M1[(word >> 28) & 15u] * v[7];
            sum += eight * floatOf(exponent << 23);
        }
        partial[r * GROUP + me] = sum;
    }
    __syncthreads();
    if (me >= mine) return;
    const float total = gather(partial, me);
    y[static_cast<size_t>(expert) * m.rows + firstRow + me] = table != nullptr ? activation(table, roundBf16(total)) : total;
}

// --- int8 activations --------------------------------------------------------------------------------------------------

// Four codes (16 bits, low nibble first) as four int8: twice their E2M1 value, 0 1 2 3 4 6 8 12 with the sign in bit 3.
// All four bytes at once; no byte borrows from or carries into its neighbour.
__device__ __forceinline__ int doubled(uint codes) {
    uint x = (codes | (codes << 8)) & 0x00FF00FFu;
    x      = (x | (x << 4)) & 0x0F0F0F0Fu;                            // one code per byte
    const uint m       = x & 0x07070707u;
    const uint upper   = (m >> 2) & 0x01010101u;                      // 4 to 7 double their step
    const uint seven   = m & (m >> 1) & (m >> 2) & 0x01010101u;       // and 7 takes one more
    const uint size    = m + (m & (upper * 0xFFu)) + seven * 2u - upper * 4u;
    const uint nonZero = ((size + 0x7F7F7F7Fu) >> 7) & 0x01010101u;   // -0 stays 0
    const uint minus   = (x >> 3) & nonZero;
    return static_cast<int>((size ^ (minus * 0xFFu)) + minus);        // two's complement, byte by byte
}

// sum + the four products of signed bytes. GFX11 replaced the instruction by one that takes the signs as operands.
__device__ __forceinline__ int dot4(int a, int b, int sum) {
#if MIXED_SIGN_DOT
    return __builtin_amdgcn_sudot4(true, a, true, b, sum, false);
#else
    return __builtin_amdgcn_sdot4(a, b, sum, false);
#endif
}

// `x`: eight words of int8 per group and expert, `scales` one float per group.
KERNEL expertProductInt8(Slots all, ExpertMatrix m, const uint* slots, const int* x, const float* xScales, uint perExpert, float* y, const float* table) {
    __shared__ float partial[ROWS * GROUP];
    const uint       expert = blockIdx.y;
    const uint*      slot   = slotAt(all, slots[expert]);
    if (slot == nullptr) return;
    const uint         firstRow = blockIdx.x * ROWS, mine = least(ROWS, m.rows - firstRow);
    const int* const   values   = x + static_cast<size_t>(expert) * perExpert * 8u;
    const float* const factors  = xScales + static_cast<size_t>(expert) * perExpert;
    SHARE(m.groups);
    for (uint r = 0u; r < mine; ++r) {
        const uint* const codes  = slot + m.codes + (firstRow + r) * m.groups * 4u;
        const uint        scales = (firstRow + r) * m.groups;
        float             sum    = 0.0f;
        for (uint g = begin; g < end; ++g) {
            const uint exponent = exponentAt(slot + m.scales, scales + g);
            if (exponent == 0u) continue;
            int products = 0;
            for (uint i = 0u; i < 4u; ++i) {   // eight codes per word
                const uint word = codes[g * 4u + i];
                products        = dot4(doubled(word & 0xFFFFu), values[g * 8u + i * 2u], products);
                products        = dot4(doubled(word >> 16), values[g * 8u + i * 2u + 1u], products);
            }
            // 2^(e - 127) / 2 as a float (the factor two of the doubled codes), then the scale of the activation.
            sum += static_cast<float>(products) * (floatOf((exponent - 1u) << 23) * factors[g]);
        }
        partial[r * GROUP + me] = sum;
    }
    __syncthreads();
    if (me >= mine) return;
    const float total = gather(partial, me);
    y[static_cast<size_t>(expert) * m.rows + firstRow + me] = table != nullptr ? activation(table, roundBf16(total)) : total;
}

// lm::kernels::quantizeInt8 on blocks of 32 BF16 values.
KERNEL quantizeInt8(const float* x, uint* values, float* scales, uint blocks) {
    const uint block = itemIndex();
    if (block >= blocks) return;
    const float* const from = x + static_cast<size_t>(block) * 32u;
    float              amax = 0.0f;
    for (uint i = 0u; i < 32u; ++i) amax = fmaxf(amax, fabsf(from[i]));
    const float divisor = fmaxf(amax, 127e-12f);
    for (uint word = 0u; word < 8u; ++word) {
        uint packed = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            const float t   = fminf(fmaxf(from[word * 4u + j] * 127.0f / divisor, -127.0f), 127.0f);
            const float low = floorf(t);
            // For BF16 x and amax, 127 x / amax is a tie or at least |t| / 65000 away from one, and the rounding of the product and of
            // the division is far below: between the two, what is this close is a tie.
            const bool tie = fabsf(t - low - 0.5f) <= fabsf(t) * 4e-6f;
            const int  q   = tie ? static_cast<int>(low) + (static_cast<int>(low) & 1) : static_cast<int>(rintf(t));
            packed |= (static_cast<uint>(q) & 0xFFu) << (8u * j);
        }
        values[static_cast<size_t>(block) * 8u + word] = packed;
    }
    scales[block] = divisor / 127.0f;
}

// lm::kernels::fakeQuantFp8: blocks of `block` values, in place or not.
KERNEL fakeQuantFp8(const uint* flag, const float* x, float* y, uint blocks, uint block) {
    const uint b = itemIndex();
    if (b >= blocks || stopped(flag)) return;
    const size_t at   = static_cast<size_t>(b) * block;
    float        amax = 0.0f;
    for (uint i = 0u; i < block; ++i) amax = fmaxf(amax, fabsf(x[at + i]));
    const float scale = fp8Scale(amax), inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
    for (uint i = 0u; i < block; ++i) y[at + i] = roundE4M3(x[at + i] * inverse) * scale;
}
