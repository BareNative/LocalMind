// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the expert usage profile: what is kept between sessions, and what the planner makes of it.
// Thread: main thread | Alloc: heap
// LLM: Each scenario writes in a temporary directory of its own, never in the data directory of the machine

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.plan;
import lm.profile;

using namespace webfront::bdd;

namespace {

struct Directory {
    Directory() {
        std::mt19937 random(std::random_device{}());
        path = std::filesystem::temp_directory_path() / ("localmind-profile-" + std::to_string(random()));
        std::filesystem::create_directories(path);
    }
    ~Directory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
    std::filesystem::path path;
};

const Scenario profileKept{"The expert profile is kept between sessions and follows the workload", [] {
    given("sessions that select different experts", [&] {
        then("each is added to what was saved, which fades with the volume that follows it", [&] {
            const Directory directory;
            const auto      path = lm::profile::pathOf(directory.path, "owner/name");
            expect(path.parent_path().filename() == "profiles" && path.filename() == "owner--name.json", "one file per repository");
            expect(!lm::profile::load(path), "nothing before the first session");
            lm::profile::record(path, {{0, 0}, {0, 0}});
            expect(!std::filesystem::exists(path), "a session without an expert leaves no profile");

            lm::profile::record(path, {{30, 0}, {0, 10}});
            const auto first = lm::profile::load(path);
            expect(first && first->layers == 2 && first->experts == 2 && first->weight == std::vector<float>{30, 0, 0, 10}, "the first session, as counted");
            lm::profile::record(path, {{0, 5}, {0, 0}});
            const auto second = lm::profile::load(path);
            expect(second && second->weight[1] == 5 && second->weight[0] > 29, "the next session replaces the file with the sum");
            expect(!lm::profile::save(directory.path, *first), "a profile that cannot take its place is reported");

            lm::profile::Profile profile = *first;
            profile.merge({{0, 40}, {0, 0}}, 40);   // a half-life of the volume of the session
            expect(profile.weight == std::vector<float>{15, 40, 0, 5}, "the old selections weigh half as much after as many as the half-life");
            profile.merge({{1, 0, 0}});
            expect(profile.layers == 1 && profile.experts == 3, "a model of another shape starts over");

            std::ofstream(path, std::ios::trunc) << "{\"version\":1,\"layers\":2,\"experts\":2,\"weights\":[1,2]}";
            expect(!lm::profile::load(path), "a profile that is not whole is ignored");
            std::ofstream(path, std::ios::trunc) << "not json";
            expect(!lm::profile::load(path), "and one that is not JSON");
        });
    });
}};

const Scenario profilePlanned{"The planner takes its hit rates from the profile", [] {
    given("Mistral 5 Nano on a machine whose memory does not hold every expert, and a profile that concentrates on few", [&] {
        then("the plan says what that profile serves from each tier, and keeps the model of the hit rate while there is none", [&] {
            const auto info    = nano();
            const auto machine = lm::plan::presets()[2];   // 16 GiB unified
            const auto guessed = lm::plan::place(info, machine);
            expect(guessed.expertsSsd > 0 && !guessed.profiled, "some experts stay on the SSD");

            lm::profile::Profile profile;
            profile.layers  = 28;
            profile.experts = 512;
            profile.weight.assign(28 * 512, 1.0F);
            expect(profile.cumulativeShare().empty(), "a profile that has seen too little says nothing");
            for (std::size_t i = 0; i < 100; ++i) profile.weight[i] = 100000.0F;
            const auto measured = lm::plan::place(info, machine, {.expertShare = profile.cumulativeShare()});
            expect(measured.profiled && measured.hitVram + measured.hitRam > 0.99 && measured.hitVram + measured.hitRam > guessed.hitVram + guessed.hitRam,
                   "a hundred experts that take nearly every selection are all held in memory");
            expect(std::fabs(measured.hitVram + measured.hitRam + measured.hitSsd - 1.0) < 1e-6, "hit shares sum to one");
            expect(!lm::plan::place(info, machine, {.expertShare = std::vector<float>(10, 1.0F)}).profiled, "the profile of another model is ignored");
        });
    });
}};

}   // namespace
