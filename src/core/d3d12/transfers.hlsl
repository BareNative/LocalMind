// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — Direct3D 12 kernels
// Role: Words copied from one place to another, and words set to zero.
// Thread: GPU invocations, 64 per workgroup | Alloc: none
// LLM: copyWords takes the arguments ComputeStreams.cpp gives; zeroWords is only launched by D3D12Context.cpp, as a compute queue clears no buffer without a descriptor

#include "common.hlsl"

RWStructuredBuffer<uint> first : register(u0);
RWStructuredBuffer<uint> second : register(u1);
struct Words {
    uint count;
};
ConstantBuffer<Words> a : register(b0);

// From `first` to `second`: for the small transfers of a program.
KERNEL(copyWords) {
    const uint i = ITEM;
    if (i < a.count) second[i] = first[i];
}

KERNEL(zeroWords) {
    const uint i = ITEM;
    if (i < a.count) first[i] = 0u;
}
