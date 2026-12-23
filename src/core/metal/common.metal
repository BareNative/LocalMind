// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — Metal kernels
// Role: What the Metal kernels share: the bits of floats, the roundings of the formats, the values of FP8 codes, the stop of a program.
// Thread: GPU invocations | Alloc: none
// LLM: These files are embedded as text, joined in the order of CMakeLists.txt and compiled by Metal on the machine (docs/adr/0072). A kernel takes its arguments in one structure whose members follow the order and the types of the launch in ComputeStreams.cpp. Compiled without fast math nor contraction: a product and a sum are never fused unless fma() says so

#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

typedef uchar byte;

// Invocations of a threadgroup: two SIMD-groups of 32.
constant uint GROUP = 64u;

#define KERNEL(name, Arguments) kernel void name(constant Arguments& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]])

inline uint  bitsOf(float value) { return as_type<uint>(value); }
inline float floatOf(uint bits) { return as_type<float>(bits); }

// The index of the invocation in a dispatch over one dimension.
#define ITEM (group.x * GROUP + me)

// `flag` is null in a program that does not stop; otherwise float 0 of the working memory.
inline bool stopped(device const uint* flag) { return flag != nullptr && *flag != 0u; }

// The BF16 value `i` of constants packed two to a word.
inline float halfAt(device const uint* words, uint i) {
    const uint pair = words[i / 2u];
    return floatOf((i & 1u) == 0u ? pair << 16 : pair & 0xFFFF0000u);
}

// To the nearest, ties to even; infinities and NaN are kept.
inline float roundBf16(float value) {
    uint bits = bitsOf(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) return value;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return floatOf(bits & 0xFFFF0000u);
}

inline float e4m3(uint code) {
    const uint magnitude = code & 0x7Fu;
    const uint bits      = magnitude < 8u ? bitsOf(float(magnitude) * 0.001953125f) : (magnitude << 20) + (120u << 23);
    return floatOf(bits | ((code & 0x80u) << 24));
}

inline float roundE4M3(float value) {
    const float magnitude = fabs(value);
    float       rounded;
    if (!(magnitude < 448.0f)) rounded = 448.0f;
    else if (magnitude < 0.015625f) rounded = rint(magnitude * 512.0f) * (1.0f / 512.0f);
    else {
        // The step of the binade: 2^(floor(log2) - 3).
        const float step = floatOf((bitsOf(magnitude) & 0x7F800000u) - (3u << 23));
        rounded          = fmin(448.0f, rint(magnitude / step) * step);
    }
    return value < 0.0f ? -rounded : rounded;
}

// The power of two that brings the largest magnitude of a block within E4M3; 0 for a block of zeros.
inline float fp8Scale(float largest) { return floatOf((bitsOf(largest * (1.0f / 448.0f)) + 0x007FFFFFu) & 0x7F800000u); }

// lm::kernels::clampedRelu2 of a BF16 value, read from the table the CPU made: the tanh of a device would not give its bits.
inline float activation(device const float* table, float x) {
    const uint bits = bitsOf(x);
    return (bits >> 31) != 0u ? 0.0f : table[bits >> 16];
}

struct CopyWords {
    device const uint* from;
    device uint*       to;
    uint               count;
};
// Words from one place to another: for the small transfers of a program, which stay in its pass.
KERNEL(copyWords, CopyWords) {
    const uint i = ITEM;
    if (i < a.count) a.to[i] = a.from[i];
}
