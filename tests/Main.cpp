// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — tests
// Role: Runner of the scenarios (webfront::bdd).
// Thread: main thread | Alloc: none
// LLM: New scenarios go in the file of their subject and are listed in CMakeLists.txt (docs/adr/0006)

#include <webfront/testing/bdd/Runner.hpp>

int main(int argc, char** argv) { return webfront::bdd::run(argc, argv); }
