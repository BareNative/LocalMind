// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — Metal kernels
// Role: Routed experts: products with MXFP4 weights on floats or int8 activations, the activation between them and its roundings.
// Thread: GPU invocations, 64 per threadgroup | Alloc: none
// LLM: The arithmetic and the order of sums of hip/experts.hip. An expert outside the cache computes nothing: its slot is not an address

constant float E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Where the experts are: a table of the addresses of the arenas, each of `perArena` slots of `slotWords` words; `count` slots in all.
struct Slots {
    device const ulong* arenas;
    uint                count, perArena, slotWords;
};
inline device const uint* slotAt(constant Slots& all, uint slot) {
    if (slot >= all.count) return nullptr;
    return reinterpret_cast<device const uint*>(all.arenas[slot / all.perArena]) + ulong(slot % all.perArena) * all.slotWords;
}

// One of the two matrices of an expert: where its codes and its scales start in the slot, in words.
struct ExpertMatrix {
    uint codes, scales, rows, groups;   // groups: columns / 32
};

inline uint exponentAt(device const uint* scales, uint i) { return reinterpret_cast<device const byte*>(scales)[i]; }

// The invocations share the columns, a range each: the rows of an expert are short.
#define SHARE(count) const uint share = ((count) + GROUP - 1u) / GROUP, begin = min(count, me * share), end = min(count, begin + share)

// The experts of `slots`, one per layer of the dispatch: y[expert] = W x[expert], with the activation when `table` is given.
struct ExpertProduct {
    device const uint* flag;
    Slots all;
    ExpertMatrix m;
    device const uint* slots;
    device const float* x;
    uint inputStride;
    device float* y;
    device const float* table;
};
KERNEL(expertProduct, ExpertProduct) {
    threadgroup float partial[ROWS * GROUP];
    if (stopped(a.flag)) return;
    const uint expert = group.y;
    device const uint* slot   = slotAt(a.all, a.slots[expert]);
    if (slot == nullptr) return;
    const uint firstRow = group.x * ROWS, mine = min(ROWS, a.m.rows - firstRow), words = a.m.groups * 4u;   // eight codes each
    device const float* const input    = a.x + ulong(expert) * a.inputStride;
    SHARE(words);
    for (uint r = 0u; r < mine; ++r) {
        device const uint* const codes  = slot + a.m.codes + (firstRow + r) * words;
        const uint scales = (firstRow + r) * a.m.groups;
        float sum    = 0.0f;
        for (uint i = begin; i < end; ++i) {
            const uint exponent = exponentAt(slot + a.m.scales, scales + (i >> 2));
            if (exponent == 0u) continue;
            const uint word = codes[i];
            device const float* const v    = input + i * 8u;
            const float eight = E2M1[word & 15u] * v[0] + E2M1[(word >> 4) & 15u] * v[1] + E2M1[(word >> 8) & 15u] * v[2] + E2M1[(word >> 12) & 15u] * v[3] + E2M1[(word >> 16) & 15u] * v[4] +
                                E2M1[(word >> 20) & 15u] * v[5] + E2M1[(word >> 24) & 15u] * v[6] + E2M1[(word >> 28) & 15u] * v[7];
            sum += eight * floatOf(exponent << 23);
        }
        partial[r * GROUP + me] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me >= mine) return;
    const float total = gather(partial, me);
    a.y[ulong(expert) * a.m.rows + firstRow + me] = a.table != nullptr ? activation(a.table, roundBf16(total)) : total;
}

// --- int8 activations --------------------------------------------------------------------------------------------------

// Four codes (16 bits, low nibble first) as four int8: twice their E2M1 value, 0 1 2 3 4 6 8 12 with the sign in bit 3.
// All four bytes at once; no byte borrows from or carries into its neighbour.
inline int doubled(uint codes) {
    uint x = (codes | (codes << 8)) & 0x00FF00FFu;
    x      = (x | (x << 4)) & 0x0F0F0F0Fu;                            // one code per byte
    const uint m       = x & 0x07070707u;
    const uint upper   = (m >> 2) & 0x01010101u;                      // 4 to 7 double their step
    const uint seven   = m & (m >> 1) & (m >> 2) & 0x01010101u;       // and 7 takes one more
    const uint size    = m + (m & (upper * 0xFFu)) + seven * 2u - upper * 4u;
    const uint nonZero = ((size + 0x7F7F7F7Fu) >> 7) & 0x01010101u;   // -0 stays 0
    const uint minus   = (x >> 3) & nonZero;
    return int((size ^ (minus * 0xFFu)) + minus);        // two's complement, byte by byte
}

// sum + the four products of signed bytes.
inline int dot4(int left, int right, int sum) {
    const int4 products = int4(as_type<char4>(left)) * int4(as_type<char4>(right));
    return sum + products.x + products.y + products.z + products.w;
}

// `x`: eight words of int8 per group and expert, `scales` one float per group.
struct ExpertProductInt8 {
    Slots all;
    ExpertMatrix m;
    device const uint* slots;
    device const int* x;
    device const float* xScales;
    uint perExpert;
    device float* y;
    device const float* table;
};
KERNEL(expertProductInt8, ExpertProductInt8) {
    threadgroup float partial[ROWS * GROUP];
    const uint expert = group.y;
    device const uint* slot   = slotAt(a.all, a.slots[expert]);
    if (slot == nullptr) return;
    const uint firstRow = group.x * ROWS, mine = min(ROWS, a.m.rows - firstRow);
    device const int* const values   = a.x + ulong(expert) * a.perExpert * 8u;
    device const float* const factors  = a.xScales + ulong(expert) * a.perExpert;
    SHARE(a.m.groups);
    for (uint r = 0u; r < mine; ++r) {
        device const uint* const codes  = slot + a.m.codes + (firstRow + r) * a.m.groups * 4u;
        const uint scales = (firstRow + r) * a.m.groups;
        float sum    = 0.0f;
        for (uint g = begin; g < end; ++g) {
            const uint exponent = exponentAt(slot + a.m.scales, scales + g);
            if (exponent == 0u) continue;
            int products = 0;
            for (uint i = 0u; i < 4u; ++i) {   // eight codes per word
                const uint word = codes[g * 4u + i];
                products        = dot4(doubled(word & 0xFFFFu), values[g * 8u + i * 2u], products);
                products        = dot4(doubled(word >> 16), values[g * 8u + i * 2u + 1u], products);
            }
            // 2^(e - 127) / 2 as a float (the factor two of the doubled codes), then the scale of the activation.
            sum += float(products) * (floatOf((exponent - 1u) << 23) * factors[g]);
        }
        partial[r * GROUP + me] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me >= mine) return;
    const float total = gather(partial, me);
    a.y[ulong(expert) * a.m.rows + firstRow + me] = a.table != nullptr ? activation(a.table, roundBf16(total)) : total;
}

// lm::kernels::quantizeInt8 on blocks of 32 BF16 values.
struct QuantizeInt8 {
    device const float* x;
    device uint* values;
    device float* scales;
    uint blocks;
};
KERNEL(quantizeInt8, QuantizeInt8) {
    const uint block = ITEM;
    if (block >= a.blocks) return;
    device const float* const from = a.x + ulong(block) * 32u;
    float amax = 0.0f;
    for (uint i = 0u; i < 32u; ++i) amax = fmax(amax, fabs(from[i]));
    const float divisor = fmax(amax, 127e-12f);
    for (uint word = 0u; word < 8u; ++word) {
        uint packed = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            const float t   = fmin(fmax(from[word * 4u + j] * 127.0f / divisor, -127.0f), 127.0f);
            const float low = floor(t);
            // For BF16 x and amax, 127 x / amax is a tie or at least |t| / 65000 away from one, and the rounding of the product and of
            // the division is far below: between the two, what is this close is a tie.
            const bool tie = fabs(t - low - 0.5f) <= fabs(t) * 4e-6f;
            const int q   = tie ? int(low) + (int(low) & 1) : int(rint(t));
            packed |= (uint(q) & 0xFFu) << (8u * j);
        }
        a.values[ulong(block) * 8u + word] = packed;
    }
    a.scales[block] = divisor / 127.0f;
}

// lm::kernels::fakeQuantFp8: blocks of `block` values, in place or not.
struct FakeQuantFp8 {
    device const uint* flag;
    device const float* x;
    device float* y;
    uint blocks;
    uint block;
};
KERNEL(fakeQuantFp8, FakeQuantFp8) {
    const uint b = ITEM;
    if (b >= a.blocks || stopped(a.flag)) return;
    const ulong at   = ulong(b) * a.block;
    float amax = 0.0f;
    for (uint i = 0u; i < a.block; ++i) amax = fmax(amax, fabs(a.x[at + i]));
    const float scale = fp8Scale(amax), inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
    for (uint i = 0u; i < a.block; ++i) a.y[at + i] = roundE4M3(a.x[at + i] * inverse) * scale;
}
