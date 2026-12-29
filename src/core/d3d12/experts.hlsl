// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — Direct3D 12 kernels
// Role: The routed experts in MXFP4: y[expert] = W x[expert] for the slots of a list, with float or int8 activations, and the int8 rounding between the two matrices.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: The arenas of the experts are found through the heap of descriptors: Context::kernelAddress() gives an index in it, for the table as for each arena, and D3D12Context.cpp must know which kernels do so (readsTables). expertProduct and expertProductInt8 must share their columns alike. ROWS comes from CMakeLists.txt, which gives it to the traits of D3D12Context.cpp too

#include "shared.hlsl"

static const uint  rowsOfGroup = ROWS;
static const float E2M1[16]    = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Where the experts are: a table of the arenas, each of `perArena` slots of `slotWords` words; `count` slots in all. Then one of the two
// matrices of an expert: where its codes and its scales start in the slot, in words, its rows and its columns / 32.
struct Expert {
    uint arenas, arenasHigh, count, perArena, slotWords, unused;
    uint codes, scales, rows, groups;
    uint stride;   // between the inputs of two experts: floats, or groups of 32 for expertProductInt8
};
ARGUMENTS(Expert);

groupshared float partial[rowsOfGroup * GROUP];
float gather(uint row) {
    precise float total = 0.0f;
    for (uint i = 0u; i < GROUP; ++i) total += partial[row * GROUP + i];
    return total;
}

uint arenaOf(uint slot) {
    const Words table = ResourceDescriptorHeap[a_Expert.arenas];
    return table[2u * (slot / a_Expert.perArena)];   // 64 bits each, for the APIs that have addresses
}

// The invocations share the columns, a range each: the rows of an expert are short.
#define SHARE(count) const uint share = ((count) + GROUP - 1u) / GROUP, begin = min(count, me * share), end = min(count, begin + share)

// The experts of `slots`, one per layer of the dispatch, with the activation when `table` is given.
KERNEL(expertProduct) {
    const Words  slots = words1;
    const Floats x = floats2, y = floats3, table = floats4;
    const Expert a = a_Expert;
    const uint   expert = group.y, slot = slots[expert];
    if (stopped() || slot >= a.count) return;
    const Words weights  = ResourceDescriptorHeap[NonUniformResourceIndex(arenaOf(slot))];
    const uint  at       = slot % a.perArena * a.slotWords;
    const uint  firstRow = group.x * rowsOfGroup, mine = min(rowsOfGroup, a.rows - firstRow), words = a.groups * 4u;   // eight codes each
    const uint  input    = expert * a.stride;
    SHARE(words);
    for (uint r = 0u; r < mine; ++r) {
        const uint    codes = at + a.codes + (firstRow + r) * words, scales = 4u * (at + a.scales) + (firstRow + r) * a.groups;
        precise float sum   = 0.0f;
        for (uint i = begin; i < end; ++i) {
            const uint exponent = byteAt(weights, scales + (i >> 2));
            if (exponent == 0u) continue;
            const uint    word = weights[codes + i], v = input + i * 8u;
            precise float eight = E2M1[word & 15u] * x[v] + E2M1[(word >> 4) & 15u] * x[v + 1u] + E2M1[(word >> 8) & 15u] * x[v + 2u] + E2M1[(word >> 12) & 15u] * x[v + 3u] +
                                  E2M1[(word >> 16) & 15u] * x[v + 4u] + E2M1[(word >> 20) & 15u] * x[v + 5u] + E2M1[(word >> 24) & 15u] * x[v + 6u] + E2M1[(word >> 28) & 15u] * x[v + 7u];
            sum += eight * asfloat(exponent << 23);
        }
        partial[r * GROUP + me] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (me >= mine) return;
    const float total = gather(me);
    y[expert * a.rows + firstRow + me] = present(4u) ? activation(table, roundBf16(total)) : total;
}

// --- int8 activations --------------------------------------------------------------------------------------------------

// Four codes (16 bits, low nibble first) as four int8: twice their E2M1 value, 0 1 2 3 4 6 8 12 with the sign in bit 3.
// All four bytes at once; no byte borrows from or carries into its neighbour.
uint doubled(uint codes) {
    uint x = (codes | (codes << 8)) & 0x00FF00FFu;
    x      = (x | (x << 4)) & 0x0F0F0F0Fu;                            // one code per byte
    const uint m       = x & 0x07070707u;
    const uint upper   = (m >> 2) & 0x01010101u;                      // 4 to 7 double their step
    const uint seven   = m & (m >> 1) & (m >> 2) & 0x01010101u;       // and 7 takes one more
    const uint size    = m + (m & (upper * 0xFFu)) + seven * 2u - upper * 4u;
    const uint nonZero = ((size + 0x7F7F7F7Fu) >> 7) & 0x01010101u;   // -0 stays 0
    const uint minus   = (x >> 3) & nonZero;
    return (size ^ (minus * 0xFFu)) + minus;   // two's complement, byte by byte
}

// `x`: eight words of int8 per group and expert, `factors` one float per group.
KERNEL(expertProductInt8) {
    const Words  slots = words0, x = words1;
    const Floats factors = floats2, y = floats3, table = floats4;
    const Expert a = a_Expert;
    const uint   expert = group.y, slot = slots[expert];
    if (slot >= a.count) return;
    const Words weights  = ResourceDescriptorHeap[NonUniformResourceIndex(arenaOf(slot))];
    const uint  at       = slot % a.perArena * a.slotWords;
    const uint  firstRow = group.x * rowsOfGroup, mine = min(rowsOfGroup, a.rows - firstRow);
    const uint  input    = expert * a.stride;   // in groups
    SHARE(a.groups);
    for (uint r = 0u; r < mine; ++r) {
        const uint    codes = at + a.codes + (firstRow + r) * a.groups * 4u, scales = 4u * (at + a.scales) + (firstRow + r) * a.groups;
        precise float sum   = 0.0f;
        for (uint g = begin; g < end; ++g) {
            const uint exponent = byteAt(weights, scales + g);
            if (exponent == 0u) continue;
            int products = 0;
            for (uint i = 0u; i < 4u; ++i) {   // eight codes per word
                const uint word = weights[codes + g * 4u + i], v = (input + g) * 8u + i * 2u;
                products        = dot4add_i8packed(doubled(word & 0xFFFFu), x[v], products);
                products        = dot4add_i8packed(doubled(word >> 16), x[v + 1u], products);
            }
            // 2^(e - 127) / 2 as a float (the factor two of the doubled codes), then the scale of the activation.
            sum += float(products) * (asfloat((exponent - 1u) << 23) * factors[input + g]);
        }
        partial[r * GROUP + me] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (me >= mine) return;
    const float total = gather(me);
    y[expert * a.rows + firstRow + me] = present(4u) ? activation(table, roundBf16(total)) : total;
}

// lm::kernels::quantizeInt8 on blocks of 32 BF16 values.
struct Blocks {
    uint blocks;
};
ARGUMENTS(Blocks);
KERNEL(quantizeInt8) {
    const Floats x = floats0, scales = floats2;
    const Words  values = words1;
    const uint   block = ITEM;
    if (block >= a_Blocks.blocks) return;
    const uint from = block * 32u;
    float      amax = 0.0f;
    for (uint i = 0u; i < 32u; ++i) amax = max(amax, abs(x[from + i]));
    const float divisor = max(amax, 127e-12f);
    for (uint word = 0u; word < 8u; ++word) {
        uint packed = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            const precise float t   = min(max(x[from + word * 4u + j] * 127.0f / divisor, -127.0f), 127.0f);
            const float         low = floor(t);
            // For BF16 x and amax, 127 x / amax is a tie or at least |t| / 65000 away from one, and the rounding of the product and of
            // the division is far below: between the two, what is this close is a tie.
            const bool tie = abs(t - low - 0.5f) <= abs(t) * 4e-6f;
            const int  q   = tie ? int(low) + (int(low) & 1) : int(round(t));
            packed |= (uint(q) & 0xFFu) << (8u * j);
        }
        values[block * 8u + word] = packed;
    }
    scales[block] = divisor / 127.0f;
}
