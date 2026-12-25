// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — Direct3D 12 kernels
// Role: How a kernel receives its arguments, and what the kernels share.
// Thread: GPU invocations | Alloc: none
// LLM: SIGNATURE is the root signature of every kernel, and D3D12Context.cpp fills it: the addresses of a launch take u0 to u7 in their order, its other arguments follow one another in b0 as C++ aligns them, and b1 says which addresses are not null. Change the three together. Compiled during the build by the dxc of the Windows SDK (cmake/D3D12.cmake), with IEEE rules: a product and a sum are never fused

#define SIGNATURE \
    "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED)," \
    "RootConstants(num32BitConstants = 32, b0), RootConstants(num32BitConstants = 1, b1)," \
    "UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7)"

// Invocations of a workgroup.
#define GROUP 64u

#define KERNEL(name) [RootSignature(SIGNATURE)] [numthreads(64, 1, 1)] void name(uint3 group : SV_GroupID, uint me : SV_GroupIndex)

// The index of the workgroup, then of the invocation, in a launch over one dimension. Direct3D 12 takes 65535 workgroups along an axis:
// D3D12Context.cpp folds a longer launch into lines of that many. The last line may go past the end, so a kernel checks its index.
#define LINE_GROUPS 65535u
#define GROUP_INDEX (group.y * LINE_GROUPS + group.x)
#define ITEM (GROUP_INDEX * GROUP + me)

struct Presence {
    uint mask;   // bit i: the address of u<i> is not null. A null one reads a buffer of zeros
};
ConstantBuffer<Presence> given : register(b1);
bool present(uint address) { return ((given.mask >> address) & 1u) != 0u; }
