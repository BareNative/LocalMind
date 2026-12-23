// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — HIP kernels
// Role: What the kernels take from HIP, under the names cuda/platform.cu gives too: half floats and products of packed bytes.
// Thread: GPU invocations | Alloc: none
// LLM: The other files of hip/ are compiled for CUDA as well (cmake/Cuda.cmake): what only one of the two platforms has belongs here and in cuda/platform.cu

#include <hip/hip_runtime.h>

// The value of an IEEE half, in the low 16 bits.
__device__ __forceinline__ float halfValue(unsigned int half) { return __half2float(*reinterpret_cast<const __half*>(&half)); }

// sum + the four products of signed bytes. GFX11 replaced the instruction by one that takes the signs as operands.
__device__ __forceinline__ int dot4(int a, int b, int sum) {
#if MIXED_SIGN_DOT
    return __builtin_amdgcn_sudot4(true, a, true, b, sum, false);
#else
    return __builtin_amdgcn_sdot4(a, b, sum, false);
#endif
}

