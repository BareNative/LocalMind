// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — Direct3D 12 kernels
// Role: What the steps, the experts and the encoder share: their views of the memory, the roundings of the formats, the values of FP8 codes.
// Thread: GPU invocations | Alloc: none
// LLM: The addresses of a launch are words0 to words7, or floats0 to floats7 for the same ones: a kernel names those it takes, in the order of ComputeStreams.cpp. Its other arguments are one structure of scalars, without a member that HLSL would align further than C++ does. A null flag reads a zero, any other null address is asked for with present()

#include "common.hlsl"

typedef RWStructuredBuffer<uint>  Words;
typedef RWStructuredBuffer<float> Floats;
Words  words0 : register(u0);
Words  words1 : register(u1);
Words  words2 : register(u2);
Words  words3 : register(u3);
Words  words4 : register(u4);
Words  words5 : register(u5);
Words  words6 : register(u6);
Words  words7 : register(u7);
Floats floats0 : register(u0);
Floats floats1 : register(u1);
Floats floats2 : register(u2);
Floats floats3 : register(u3);
Floats floats4 : register(u4);
Floats floats5 : register(u5);
Floats floats6 : register(u6);
Floats floats7 : register(u7);

// The other arguments of a kernel, as `a_<name>`.
#define ARGUMENTS(name) ConstantBuffer<name> a_##name : register(b0)

// Float 0 of the working memory, or null in a program that does not stop.
bool stopped() { return words0[0] != 0u; }

uint byteAt(Words from, uint i) { return (from[i / 4u] >> ((i & 3u) * 8u)) & 0xFFu; }

// The BF16 value `i` of constants packed two to a word.
float bf16At(Words from, uint i) {
    const uint pair = from[i / 2u];
    return asfloat((i & 1u) == 0u ? pair << 16 : pair & 0xFFFF0000u);
}

// To the nearest, ties to even; infinities and NaN are kept.
float roundBf16(float value) {
    uint bits = asuint(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) return value;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return asfloat(bits & 0xFFFF0000u);
}

float e4m3(uint code) {
    const uint magnitude = code & 0x7Fu;
    const uint bits      = magnitude < 8u ? asuint(float(magnitude) * 0.001953125f) : (magnitude << 20) + (120u << 23);
    return asfloat(bits | ((code & 0x80u) << 24));
}

// round() takes ties to even.
float roundE4M3(float value) {
    const float magnitude = abs(value);
    float       rounded;
    if (!(magnitude < 448.0f)) rounded = 448.0f;
    else if (magnitude < 0.015625f) rounded = round(magnitude * 512.0f) * (1.0f / 512.0f);
    else {
        // The step of the binade: 2^(floor(log2) - 3).
        const float step = asfloat((asuint(magnitude) & 0x7F800000u) - (3u << 23));
        rounded          = min(448.0f, round(magnitude / step) * step);
    }
    return value < 0.0f ? -rounded : rounded;
}

// The power of two that brings the largest magnitude of a block within E4M3; 0 for a block of zeros.
float fp8Scale(float largest) { return asfloat((asuint(largest * (1.0f / 448.0f)) + 0x007FFFFFu) & 0x7F800000u); }

// lm::kernels::clampedRelu2 of a BF16 value, read from the table the CPU made: the tanh of a device would not give its bits.
float activation(Floats table, float x) {
    const uint bits = asuint(x);
    return (bits >> 31) != 0u ? 0.0f : table[bits >> 16];
}
