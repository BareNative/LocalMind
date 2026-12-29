// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — experiments
// Role: Says which of the facilities #207 names this compiler and library offer.
// Thread: single | Alloc: heap
// LLM: A feature is reported from its test macro only

#include <version>
#include <cstdio>
#if __has_include(<experimental/simd>)
#include <experimental/simd>
#endif

int main() {
    const auto say = [](const char* name, long value) { std::printf("%-28s %s %ld\n", name, value ? "yes" : "no ", value); };
    say("__cplusplus", __cplusplus);
#ifdef __cpp_lib_simd
    say("std::simd", __cpp_lib_simd);
#else
    say("std::simd", 0);
#endif
#ifdef __cpp_lib_experimental_parallel_simd
    say("std::experimental::simd", __cpp_lib_experimental_parallel_simd);
#else
    say("std::experimental::simd", 0);
#endif
#ifdef __cpp_lib_aligned_accessor
    say("std::aligned_accessor", __cpp_lib_aligned_accessor);
#else
    say("std::aligned_accessor", 0);
#endif
#ifdef __cpp_lib_submdspan
    say("padded layouts, submdspan", __cpp_lib_submdspan);
#else
    say("padded layouts, submdspan", 0);
#endif
#ifdef __cpp_lib_senders
    say("std::execution senders", __cpp_lib_senders);
#else
    say("std::execution senders", 0);
#endif
}
