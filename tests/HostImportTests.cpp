// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of host memory given to a Vulkan device: what the adapter reports, the bytes it copies from it.
// Thread: main thread | Alloc: heap
// LLM: LOCALMIND_TEST_SOFTWARE_GPU=1 runs them on lavapipe and fails when none is found (the CI does); name a new scenario in .github/scripts/test-lavapipe.sh

#include <cstdio>
#include <cstdlib>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.hw;
import lm.json;

using namespace webfront::bdd;

namespace {

const Scenario hostImport{"A device copies what the host wrote in the memory it imports or allocates for it", [] {
    given("every adapter, and a region of host memory of a few MiB", [] {});
    then("those with the extension copy the region as it is, and the others say they lack it", [] {
        const bool softwareGpu    = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
        int        tested         = 0;
        int        softwareTested = 0;
        for (const auto& gpu : lm::hw::enumerateVulkan()) {
            if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
            const auto probe = lm::hw::probeHostImport(gpu.vulkanIndex, 8 << 20);
            std::printf("host import on %s: %s\n", gpu.name.c_str(), lm::hw::toJson(probe).dump().c_str());
            expect(!probe.allocated || (probe.allocatedVerified && probe.submissionMsAllocated > 0), "what the host writes in the memory of the driver reaches the device");
            if (gpu.kind == lm::hw::GpuKind::software) expect(probe.allocated, "a software rasteriser has cached host memory to give");
            if (!probe.extension) continue;
            if (!probe.error.empty()) std::printf("host import failed: %s\n", probe.error.c_str());
            expect(probe.error.empty(), "the probe runs through");
            expect(probe.alignment > 0 && probe.arenaBytes % probe.alignment == 0, "the region respects the alignment");
            expect(probe.imported && probe.verified, "both writes made after the import reach the device");
            expect(!probe.points.empty() && probe.points.front().bytes == (3456 << 10), "an expert is timed both ways");
            ++tested;
            if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
        }
        if (softwareGpu) expect(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
        else if (tested == 0) skip("no Vulkan adapter other than a software rasteriser imports host memory");
    });
}};

}   // namespace
