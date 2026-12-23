// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — kernels of HIP and CUDA
// Role: What the kernels share: the bits of floats, the roundings of the formats, the values of FP8 codes, the stop of a program.
// Thread: GPU invocations | Alloc: none
// LLM: These files are joined in the order CMakeLists.txt gives, after the platform.* of the API. HIP embeds the text and compiles it on the machine (docs/adr/0060), with ROWS from lm::hip::targetOf; CUDA compiles it during the build (docs/adr/0077). Both keep a product and a sum apart unless fmaf() says otherwise

typedef unsigned int  uint;
typedef unsigned char byte;

#define KERNEL extern "C" __global__ void

// Invocations of a workgroup, whatever the wavefront: two waves of 32 or one of 64.
#define GROUP 64u

__device__ __forceinline__ uint  bitsOf(float value) { return __float_as_uint(value); }
__device__ __forceinline__ float floatOf(uint bits) { return __uint_as_float(bits); }
__device__ __forceinline__ uint  least(uint a, uint b) { return a < b ? a : b; }

// The index of the invocation in a dispatch over one dimension.
__device__ __forceinline__ uint itemIndex() { return blockIdx.x * GROUP + threadIdx.x; }

// `flag` is null in a program that does not stop; otherwise float 0 of the working memory.
__device__ __forceinline__ bool stopped(const uint* flag) { return flag != nullptr && *flag != 0u; }

// The BF16 value `i` of constants packed two to a word.
__device__ __forceinline__ float halfAt(const uint* words, uint i) {
    const uint pair = words[i / 2u];
    return floatOf((i & 1u) == 0u ? pair << 16 : pair & 0xFFFF0000u);
}

// To the nearest, ties to even; infinities and NaN are kept.
__device__ __forceinline__ float roundBf16(float value) {
    uint bits = bitsOf(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) return value;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return floatOf(bits & 0xFFFF0000u);
}

// The value of an E4M3 code: below 8 a subnormal, a multiple of 2^-9; above, only the bias moves.
__device__ __forceinline__ float e4m3(uint code) {
    const uint magnitude = code & 0x7Fu;
    const uint bits      = magnitude < 8u ? bitsOf(static_cast<float>(magnitude) * 0.001953125f) : (magnitude << 20) + (120u << 23);
    return floatOf(bits | ((code & 0x80u) << 24));
}

__device__ __forceinline__ float roundE4M3(float value) {
    const float magnitude = fabsf(value);
    float       rounded;
    if (!(magnitude < 448.0f)) rounded = 448.0f;
    else if (magnitude < 0.015625f) rounded = rintf(magnitude * 512.0f) * (1.0f / 512.0f);
    else {
        // The step of the binade: 2^(floor(log2) - 3).
        const float step = floatOf((bitsOf(magnitude) & 0x7F800000u) - (3u << 23));
        rounded          = fminf(448.0f, rintf(magnitude / step) * step);
    }
    return value < 0.0f ? -rounded : rounded;
}

// The power of two that brings the largest magnitude of a block within E4M3; 0 for a block of zeros.
__device__ __forceinline__ float fp8Scale(float largest) { return floatOf((bitsOf(largest * (1.0f / 448.0f)) + 0x007FFFFFu) & 0x7F800000u); }

// lm::kernels::clampedRelu2 of a BF16 value, read from the table the CPU made: the tanh of a device would not give its bits.
__device__ __forceinline__ float activation(const float* table, float x) {
    const uint bits = bitsOf(x);
    return (bits >> 31) != 0u ? 0.0f : table[bits >> 16];
}

// Words from one place to another, host or device: for the small transfers of a program, which stay on its stream.
KERNEL copyWords(const uint* from, uint* to, uint count) {
    const uint i = itemIndex();
    if (i < count) to[i] = from[i];
}
