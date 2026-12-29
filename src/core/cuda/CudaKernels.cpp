// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — build
// Role: Compiles the CUDA kernels with nvrtc, once per generation of cards, and writes their code as C++ (cuda_kernels.inc). Runs during the build, and is not part of LocalMind.
// Thread: main thread | Alloc: heap
// LLM: The driver takes compiled code of its own major version, but no PTX of a newer minor one: only compiled code is written (docs/adr/0077). nvrtc needs no C++ compiler of the host, which nvcc does

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <nvrtc.h>

namespace {

// The first of each generation LocalMind takes: its code runs on the whole generation.
constexpr int generations[] = {75, 80, 90, 100, 120};

int fail(const std::string& what) {
    std::fprintf(stderr, "CudaKernels: %s\n", what.c_str());
    return 1;
}

}   // namespace

/// CudaKernels <output> <rows of a workgroup> <sources, joined in this order...>
int main(int count, char** given) {
    if (count < 4) return fail("usage: CudaKernels <output> <rows> <sources...>");
    std::string source;
    for (int i = 3; i < count; ++i) {
        std::ifstream file(given[i], std::ios::binary);
        if (!file) return fail(std::string("cannot read ") + given[i]);
        source += "#line 1 \"" + std::string(given[i]).substr(std::string(given[i]).find_last_of("/\\") + 1) + "\"\n";
        source.append(std::istreambuf_iterator<char>(file), {});
    }
    int known = 0;
    if (nvrtcGetNumSupportedArchs(&known) != NVRTC_SUCCESS) return fail("nvrtc does not say what it compiles for");
    std::vector<int> supported(static_cast<std::size_t>(known));
    if (nvrtcGetSupportedArchs(supported.data()) != NVRTC_SUCCESS) return fail("nvrtc does not say what it compiles for");

    std::string out, table;
    for (const int generation : generations) {
        if (std::ranges::find(supported, generation) == supported.end()) continue;   // newer than this toolkit, or dropped by it
        const std::string name      = std::to_string(generation);
        const std::string options[] = {"--gpu-architecture=sm_" + name, "--std=c++17", "--fmad=false", std::string("-DROWS=") + given[2] + "u"};
        std::vector<const char*> each;
        for (const auto& option : options) each.push_back(option.c_str());
        nvrtcProgram program = nullptr;
        if (const auto result = nvrtcCreateProgram(&program, source.c_str(), "localmind.cu", 0, nullptr, nullptr); result != NVRTC_SUCCESS) return fail(nvrtcGetErrorString(result));
        const auto  result = nvrtcCompileProgram(program, static_cast<int>(each.size()), each.data());
        std::size_t size   = 0;
        if (nvrtcGetProgramLogSize(program, &size) == NVRTC_SUCCESS && size > 1) {
            std::string log(size, '\0');
            if (nvrtcGetProgramLog(program, log.data()) == NVRTC_SUCCESS) std::fprintf(stderr, "sm_%s:\n%s\n", name.c_str(), log.c_str());
        }
        if (result != NVRTC_SUCCESS) return fail("sm_" + name + ": " + nvrtcGetErrorString(result));
        if (const auto got = nvrtcGetCUBINSize(program, &size); got != NVRTC_SUCCESS || size == 0) return fail("sm_" + name + " gives no code");
        std::vector<char> code((size + 7) / 8 * 8);
        if (const auto got = nvrtcGetCUBIN(program, code.data()); got != NVRTC_SUCCESS) return fail(nvrtcGetErrorString(got));
        (void)nvrtcDestroyProgram(&program);
        out += "alignas(8) constexpr std::uint64_t code" + name + "[] = {";
        for (std::size_t at = 0; at < code.size(); at += 8) {
            std::uint64_t word = 0;
            std::memcpy(&word, code.data() + at, 8);
            char text[24];
            std::snprintf(text, sizeof text, "%s0x%llx,", at % 128 == 0 ? "\n" : "", static_cast<unsigned long long>(word));
            out += text;
        }
        out += "};\n";
        table += "{" + name + "u, code" + name + "}, ";
    }
    if (table.empty()) return fail("this toolkit compiles for none of the cards LocalMind takes");
    out += "constexpr Code codes[] = {" + table + "};\n";
    std::ofstream file(given[1], std::ios::binary | std::ios::trunc);
    file << out;
    return file.flush() ? 0 : fail(std::string("cannot write ") + given[1]);
}
