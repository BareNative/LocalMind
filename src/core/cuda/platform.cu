// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — CUDA kernels
// Role: What the kernels take from CUDA, under the names hip/platform.hip gives too: half floats and products of packed bytes.
// Thread: GPU invocations | Alloc: none
// LLM: Joined before the files of hip/, which CUDA and HIP share, and compiled during the build by CudaKernels.cpp without fused products. No header: nvrtc has none to give

// The value of an IEEE half, in the low 16 bits.
__device__ __forceinline__ float halfValue(unsigned int half) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(static_cast<unsigned short>(half)));
    return value;
}

// sum + the four products of signed bytes.
__device__ __forceinline__ int dot4(int a, int b, int sum) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sum));
    return out;
}

