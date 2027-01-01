// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2027-01-01
//
// LocalMind — tests
// Role: Scenarios of the models proposed for a machine: their order, the quantisation chosen, and the memory they are judged on.
// Thread: main thread | Alloc: heap
// LLM: Nothing here asks the hub: the plans are written by hand, or made by the planner for its reference machines

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.hw;
import lm.json;
import lm.plan;
import lm.suggest;

using namespace webfront::bdd;
using lm::Json;
namespace plan    = lm::plan;
namespace suggest = lm::suggest;

namespace {

constexpr std::uint64_t GiB = std::uint64_t{1} << 30;

std::size_t titled(std::string_view name) {
    const auto& shelf = suggest::shelf();
    for (std::size_t i = 0; i < shelf.size(); ++i)
        if (shelf[i].name == name) return i;
    return shelf.size();
}

suggest::Option option(std::string_view name, const char* quantisation, std::uint64_t gib, plan::Verdict verdict, double speed) {
    suggest::Option o{.title = titled(name), .quantisation = quantisation, .downloadBytes = gib * GiB};
    o.plan.verdict         = verdict;
    o.plan.tokensPerSecond = speed;
    o.plan.fits            = verdict != plan::Verdict::impractical;
    if (!o.plan.fits) o.plan.notes = {"Trop grand."};
    return o;
}

const Scenario order{"The models proposed are those the machine answers with at a usable pace, the most capable first", [] {
    using enum plan::Verdict;
    given("a machine that runs a large model slowly and small ones well", [&] {
        const auto models = suggest::rank({
            option("Mistral 5 Flash", "", 240, impractical, 0.1),
            option("Mistral 5 Nano", "", 59, slow, 2),
            option("Mistral Nemo 12B", "Q8_0", 12, slow, 4),
            option("Mistral Nemo 12B", "Q6_K", 9, usable, 7),
            option("Mistral Nemo 12B", "Q4_K_M", 7, usable, 11),
            option("Mistral 7B", "Q8_0", 7, usable, 12),
            option("Mistral 7B", "Q4_K_M", 4, fluent, 24),
        });
        const auto& all = models.items();
        then("those it answers with come first, then the slow one, then the one it cannot run", [&] {
            expect(all.size() == 4, "one entry per model");
            expect(all[0]["name"].asString() == "Mistral Nemo 12B" && all[1]["name"].asString() == "Mistral 7B", "a fluent small model does not pass a usable larger one");
            expect(all[2]["name"].asString() == "Mistral 5 Nano" && all[3]["name"].asString() == "Mistral 5 Flash", "then those that are not at ease");
            expect(all[0]["recommended"].asBool(false) && !all[1]["recommended"].asBool(true), "one is recommended");
            expect(all[3]["why"].asString() == "Trop grand." && all[0]["why"].asString().empty(), "what does not run says why");
            auto crawls           = option("Mistral Small 4", "", 112, impractical, 0.5);
            crawls.plan.fits      = true;
            crawls.plan.notes     = {"Une note du plan."};
            const auto& slow      = suggest::rank({crawls}).items()[0]["why"].asString();
            expect(slow.find("lent") != std::string::npos, "one that fits and crawls says that");
        });
        then("each takes its least compressed quantisation of the best pace, and lists the others", [&] {
            expect(all[0]["quantisation"].asString() == "Q6_K" && all[0]["others"].items().size() == 2, "the eight bits are too slow, six are enough");
            expect(all[1]["quantisation"].asString() == "Q4_K_M", "fluent passes usable");
            expect(all[0]["repository"].asString().ends_with(":Q6_K") && all[2]["repository"].asString().find(':') == std::string::npos, "named as the other calls name them");
        });
    });
    given("a machine that runs none of them", [&] {
        then("none is recommended", [&] {
            expect(!suggest::rank({option("Mistral 7B", "Q4_K_M", 4, impractical, 0)}).items()[0]["recommended"].asBool(true), "nothing is promised");
            expect(suggest::rank({}).items().empty(), "without an answer of the hub there is nothing to rank");
        });
    });
}};

const Scenario shelf{"Each model of the shelf is named once, with what the user is told of it", [] {
    given("the shelf", [&] {
        then("names and repositories are unique, and each says something", [&] {
            std::set<std::string_view> names, repositories;
            bool                       told = true;
            for (const auto& title : suggest::shelf()) {
                names.insert(title.name), repositories.insert(title.repository);
                told = told && !title.about.empty() && title.repository.find('/') != std::string_view::npos && title.repository.find(':') == std::string_view::npos;
            }
            expect(told && names.size() == suggest::shelf().size() && repositories.size() == suggest::shelf().size(), "all of them");
        });
    });
}};

const Scenario rest{"A machine is judged on the memory it has once its other programs are closed", [] {
    given("sixteen gibibytes of which four are free, and a card half taken", [&] {
        lm::hw::Inventory inventory;
        inventory.memory.totalBytes = 16 * GiB;
        lm::hw::Gpu card;
        card.kind           = lm::hw::GpuKind::discrete;
        card.vramTotalBytes = 20 * GiB;
        inventory.gpus.push_back(card);
        lm::hw::Sample now;
        now.memoryAvailableBytes = 4 * GiB;
        now.gpus.resize(1);
        now.gpus[0].vramUsedBytes       = 10 * GiB;
        now.gpus[0].vramBudgetLeftBytes = 10 * GiB;
        then("most of both counts", [&] {
            const auto sample = suggest::atRest(inventory, now);
            expect(sample.memoryAvailableBytes > 11 * GiB && sample.memoryAvailableBytes < 12 * GiB, "the system keeps its share");
            expect(sample.gpus[0].vramUsedBytes == GiB && sample.gpus[0].vramBudgetLeftBytes == 19 * GiB, "and the screen its own");
        });
        then("a driver that offers less than the card has still does", [&] {
            auto bounded                        = now;
            bounded.gpus[0].vramBudgetLeftBytes = 2 * GiB;
            expect(suggest::atRest(inventory, bounded).gpus[0].vramBudgetLeftBytes == 11 * GiB, "only what was given back is added");
            bounded.gpus[0].vramBudgetLeftBytes = UINT64_MAX;
            expect(suggest::atRest(inventory, bounded).gpus[0].vramBudgetLeftBytes == UINT64_MAX, "and what was not asked stays unknown");
        });
        then("never less than what is free now", [&] {
            now.memoryAvailableBytes  = 15 * GiB;
            now.gpus[0].vramUsedBytes = 0;
            const auto sample         = suggest::atRest(inventory, now);
            expect(sample.memoryAvailableBytes == 15 * GiB && sample.gpus[0].vramUsedBytes == 0, "what is free is free");
        });
    });
}};

}   // namespace
