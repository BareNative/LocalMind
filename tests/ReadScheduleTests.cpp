// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the analysis of read scheduling: what coalescing and prefetch count on a recording written by hand.
// Thread: main thread | Alloc: heap
// LLM: Two layers of four experts; the expert k of the recording is layer * 4 + expert and lies at k * 100

#include <stdexcept>
#include <string>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.json;
import lm.readsched;

using namespace webfront::bdd;

namespace {

const std::string header = R"({"format":"localmind.routes","version":1,"model":{"layers":2,"experts":4,"expertsPerToken":2,"expertBytes":100},)"
                           R"("cache":{"slots":0,"used":0,"drawn":0,"owners":[]},"arena":{"slots":4,"used":0,"drawn":0,"experts":[-1,-1,-1,-1]},)"
                           R"("usage":[],"prior":[],"extents":[[0,0,100],[0,100,100],[0,200,100],[0,300,100],[0,400,100],[0,500,100],[0,600,100],[0,700,100]]})";

/// Two tokens taking the same experts at both layers; what the first taught, the second meets.
std::string twoTokens() {
    std::string text = header;
    text += "\n" R"({"e":"lookup","p":0,"l":0,"x":[1,0],"h":[],"t":0.000})";
    text += "\n" R"({"e":"arena","k":[1,0],"r":[[0,1,-1],[1,0,-1]],"t":0.001})";
    text += "\n" R"({"e":"lookup","p":0,"l":1,"x":[2,3],"h":[],"t":0.002})";
    text += "\n" R"({"e":"arena","k":[6,7],"r":[[2,6,-1],[3,7,-1]],"t":0.003})";
    // The second layer gives its two experts up, the first is asked again: the prefetch of layer 1 is made here.
    text += "\n" R"({"e":"lookup","p":1,"l":0,"x":[1,0],"h":[],"t":0.010})";
    text += "\n" R"({"e":"arena","k":[2],"r":[[2,2,6],[3,3,7]],"t":0.011})";
    text += "\n" R"({"e":"lookup","p":1,"l":1,"x":[2,3],"h":[],"t":0.012})";
    text += "\n" R"({"e":"arena","k":[6,7],"r":[[0,6,1],[1,7,0]],"t":0.020})";
    return text + "\n";
}

const Scenario scheduleAnalysis{"The analysis of a recording counts what coalescing and prefetch would have done", [] {
    given("two tokens choosing the same experts at both layers, the second layer evicted between them", [] {});
    then("adjacent reads are counted, and what followed the first token is found for the second", [] {
        const auto result = lm::readsched::analyse(twoTokens(), {{2}, 0.0007});
        expect(result["requests"].asInt() == 4 && result["reads"].asInt() == 8, "the reads of the run");
        expect(result["coalescing"]["adjacent"].asInt() == 4, "each request reads two neighbouring experts");
        expect(result["order"]["requestsByPosition"].asInt() == 3, "one of them was asked against the order of the file");
        const auto& follow = result["prefetch"].items().at(1);
        expect(follow["predictor"].asString() == "follow" && follow["depth"].asInt() == 2, "the second predictor");
        expect(follow["used"].asInt() == 2 && follow["late"].asInt() == 0, "both experts of the second token were fetched in time");
        expect(follow["usedBytes"].asInt() == 200, "and are not waste");
        const auto late = lm::readsched::analyse(twoTokens(), {{2}, 1.0});
        expect(late["prefetch"].items().at(1)["late"].asInt() == 2 && late["prefetch"].items().at(1)["readsAvoided"].asNumber() == 0, "with slow reads they come too late");
        // A third token finds layer 1 on the device: what was fetched for it is waste, not a later token's gain.
        std::string skipped = twoTokens();
        skipped += R"({"e":"lookup","p":2,"l":0,"x":[1,0],"h":[],"t":0.030})" "\n";
        skipped += R"({"e":"arena","k":[2],"r":[[2,2,6],[3,3,7]],"t":0.031})" "\n";
        skipped += R"({"e":"lookup","p":2,"l":1,"x":[2,3],"h":[],"t":0.032})" "\n";
        skipped += R"({"e":"lookup","p":3,"l":0,"x":[1,0],"h":[],"t":0.040})" "\n";
        skipped += R"({"e":"lookup","p":3,"l":1,"x":[2,3],"h":[],"t":0.042})" "\n";
        const auto after = lm::readsched::analyse(skipped, {{2}, 0.0007})["prefetch"].items().at(1);
        expect(after["used"].asInt() == 2, "a layer that asked the arena nothing uses nothing");
        expect(after["unused"].asInt() == after["issued"].asInt() - 2 && after["unusedBytes"].asInt() == 100 * after["unused"].asInt(), "each prediction is counted once");
        // Layer 0 asks the arena nothing: the prefetch of layer 1 is still made before what layer 1 chose is known.
        std::string unseen = header;
        unseen += "\n" R"({"e":"lookup","p":0,"l":0,"x":[1,0],"h":[],"t":0.000})";
        unseen += "\n" R"({"e":"lookup","p":0,"l":1,"x":[2,3],"h":[],"t":0.001})";
        unseen += "\n" R"({"e":"arena","k":[6,7],"r":[[0,6,-1],[1,7,-1]],"t":0.002})" "\n";
        for (const auto& trial : lm::readsched::analyse(unseen, {{2}, 0.0007})["prefetch"].items()) expect(trial["issued"].asInt() == 0, "nothing had been seen of layer 1");
        bool refused = false;
        try {
            lm::readsched::analyse("{}\n");
        }
        catch (const std::runtime_error&) {
            refused = true;
        }
        expect(refused, "not a recording");
    });
}};

}   // namespace
