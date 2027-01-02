// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the NemoChonk engine on the synthetic checkpoint of TinyModel.hpp: the paths that must give the result of the token-by-token one, and the GPU engine against the CPU one.
// Thread: main thread | Alloc: heap
// LLM: The weights are random: a scenario compares paths of the engine with each other, never an answer with an expected text; LOCALMIND_TEST_SOFTWARE_GPU=1 runs the GPU one on lavapipe and fails when none is found

// Every standard header TinyModel.hpp uses comes before the first import (GCC rejects them after it).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyModel.hpp"

import lm.compute;
import lm.engine;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.tokenizer;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "EngineOnAdapter.hpp"
#include "ConversationChecks.hpp"

namespace {

const std::string tinySystem = "You are the assistant of a small library. Answer briefly and plainly.";

struct Generation {
    lm::engine::Stats         stats;
    std::vector<std::int32_t> ids;
};

/// A greedy generation of at most `tokens` tokens after the system prompt and a question.
Generation ask(lm::engine::Engine& engine, const std::string& question, std::uint32_t tokens = 12, lm::engine::SamplingOptions options = {.temperature = 0}) {
    Generation g;
    options.maxTokens = tokens;
    g.stats           = engine.generate({{"system", tinySystem}, {"user", question}}, options, [&](const lm::engine::TokenEvent& event) {
        g.ids.push_back(event.id);
        return true;
    });
    return g;
}

const Scenario tinyCheckpoint{"The engine on a synthetic checkpoint", [] {
    given("a NemoChonk checkpoint of random weights in a temporary directory", [&] {
        then("it loads, generates, and its faster paths give what the token-by-token path gives", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info = checkpoint.info();
            expect(info.complete && info.architecture.engineSupported, "the synthetic checkpoint is read as a complete NemoChonk model");
            const auto engine = loadAsAsked(info);

            engine->setPromptChunk(1);
            const auto reference = ask(*engine, "When is the library open?");
            std::printf("greedy ids of the synthetic model (%zu):", reference.ids.size());
            for (const auto id : reference.ids) std::printf(" %d", id);
            std::printf("\n");
            expect(reference.ids.size() >= 8 && reference.stats.indexerRuns > 0 && reference.stats.selectionFaults == 0, "the prompt is long enough for the indexer to select positions");
            expect(reference.stats.expertReads > 0, "the mixtures of experts route tokens");

            engine->reset();
            engine->setPromptChunk(7);
            const auto chunked = ask(*engine, "When is the library open?");
            expect(chunked.ids == reference.ids && chunked.stats.expertReads == reference.stats.expertReads, "a prompt read in chunks gives the generation of the prompt read token by token");

            const auto other = ask(*engine, "How long may I keep a book?");   // the live state follows the other conversation
            expect(other.stats.reusedTokens > 16, "another conversation with the same system prompt starts from the kept prefix");
            engine->reset();
            const auto again = ask(*engine, "How long may I keep a book?");
            expect(other.ids == again.ids, "starting from the kept prefix gives the generation of a full reading");
        });
    });
}};

/// Feeds `ids` one by one, asking the drafter for its proposals before each token from the second on when `drafting`.
std::pair<std::vector<std::vector<float>>, std::vector<std::vector<std::int32_t>>> feed(lm::engine::Engine& engine, const std::vector<std::int32_t>& ids, bool drafting) {
    std::vector<std::vector<float>>        logits;
    std::vector<std::vector<std::int32_t>> drafts;
    engine.reset();
    for (const auto id : ids) {
        if (drafting) drafts.push_back(engine.draft(id));
        logits.push_back(*engine.forward(id, true));
    }
    return {logits, drafts};
}

const Scenario keptConversations{"A conversation left for another is taken up again without being read", [] {
    given("a synthetic checkpoint, two long conversations and a short question in between", [&] {
        then("each goes on from its last prompt, with the tokens of a full reading", [&] {
            const tiny::Checkpoint checkpoint;
            std::string            shelves;
            for (int i = 0; i < 24; ++i) shelves += "Shelf " + std::to_string(i * 7) + " holds the books on rivers and stones. ";
            const auto check = [&](const lm::engine::LoadOptions& load) {
                const auto engine = loadAsAsked(checkpoint.info(), load);
                const auto ask = [&](const std::string& first, bool goesOn, std::uint32_t keptMiB) {
                    std::vector<lm::ChatMessage> messages{{"user", first}};
                    if (goesOn) messages.push_back({"assistant", "Yes."}), messages.push_back({"user", "And the others?"});
                    lm::engine::SamplingOptions options;
                    options.temperature = 0;
                    options.maxTokens   = 10;
                    options.keptMiB     = keptMiB;
                    Generation g;
                    g.stats = engine->generate(messages, options, [&](const lm::engine::TokenEvent& event) {
                        g.ids.push_back(event.id);
                        return true;
                    });
                    return g;
                };
                const std::string one = shelves + "Is that all?", other = "Hello. " + shelves + "Which is the first?";
                engine->reset();
                const auto reference = ask(one, true, 0);
                engine->reset();
                const auto otherReference = ask(other, true, 0);
                expect(reference.stats.promptTokens > 600, "the prompts are long enough to be kept");

                engine->reset();
                const auto read = ask(one, false, 64);
                ask(other, false, 64);
                expect(ask("What is the capital?", false, 64).stats.reusedTokens == 0, "a question that starts like none of them is read from its start");
                const auto again = ask(one, true, 64);
                expect(again.stats.reusedTokens + 1 == read.stats.promptTokens, "the first goes on after all of its last prompt but one token");
                expect(again.ids == reference.ids, "and gives the tokens of a full reading");
                const auto second = ask(other, true, 64);
                expect(second.stats.reusedTokens > 600 && second.ids == otherReference.ids, "so does the second");
                ask(other, false, 64);   // an earlier turn of the one it leaves: both are kept
                expect(ask(other, true, 64).stats.reusedTokens > 600, "an earlier turn taken up again does not forget it");
                const auto more = ask(one, true, 64);
                expect(more.stats.reusedTokens + 1 == again.stats.promptTokens || more.stats.reusedTokens + 1 == read.stats.promptTokens, "its latest turn is the one kept");
                expect(more.ids == reference.ids, "and the same prompt gives the same answer");

                engine->reset();
                std::vector<std::string> many;   // more than a MiB of them, whatever the bytes of one
                for (int i = 0; i < 10; ++i) many.push_back("Reader " + std::to_string(i) + ". " + shelves + "Is that all?");
                for (const auto& each : many) ask(each, false, 1);
                expect(ask(many[8], true, 1).stats.reusedTokens > 600 && ask(many[7], true, 1).stats.reusedTokens > 600, "the latest ones fit in a MiB");
                expect(ask(many[0], true, 1).stats.reusedTokens == 0, "the oldest does not");
                ask(other, false, 0);
                expect(ask(one, true, 0).stats.reusedTokens == 0, "without memory for them, a conversation left is read again");
                engine->reset();
                ask(one, false, 64);
                engine->reset();
                expect(ask(one, true, 64).stats.reusedTokens == 0, "a reset forgets them");
            };
            check({});
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            if (lm::compute::available())
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    lm::engine::LoadOptions load;
                    load.gpu       = gpu.vulkanIndex;
                    load.deviceApi = gpu.api;
                    load.drafter   = true;
                    check(load);
                }
        });
    });
}};

const Scenario marksInsideAPrompt{"A prompt that leaves a conversation midway goes on from the last state kept before", [] {
    given("a synthetic checkpoint and a long text followed by one question or another", [&] {
        then("only what follows that state is read, with the tokens of a full reading", [&] {
            const tiny::Checkpoint checkpoint;
            std::string            shelves;
            for (int i = 0; i < 24; ++i) shelves += "Shelf " + std::to_string(i * 7) + " holds the books on rivers and stones. ";
            const auto check = [&](lm::engine::LoadOptions load) {
                load.promptChunk  = 64;   // a state is kept at the start of a chunk
                const auto engine = loadAsAsked(checkpoint.info(), load);
                const auto ask = [&](const std::vector<lm::ChatMessage>& messages, std::uint32_t keptMiB, std::uint64_t stopAt = 0) {
                    lm::engine::SamplingOptions options;
                    options.temperature = 0;
                    options.maxTokens   = 10;
                    options.keptMiB     = keptMiB;
                    if (stopAt != 0) options.cancelled = [&engine, stopAt] { return engine->position() >= stopAt; };
                    Generation g;
                    g.stats = engine->generate(messages, options, [&](const lm::engine::TokenEvent& event) {
                        g.ids.push_back(event.id);
                        return true;
                    });
                    return g;
                };
                const auto full = [&](const std::vector<lm::ChatMessage>& messages) {
                    engine->reset();
                    return ask(messages, 0).ids;
                };
                const std::vector<lm::ChatMessage> all{{"user", shelves + "Is that all?"}}, first{{"user", shelves + "Which is the first?"}}, other{{"user", "Hello. " + shelves + "Which is the last?"}};
                auto                               next = all, reworded = all;
                next.push_back({"assistant", "Yes."}), next.push_back({"user", "And the others?"});
                reworded.push_back({"assistant", "Yes."}), reworded.push_back({"user", "Where are the maps?"});
                const auto ofAll = full(all), ofFirst = full(first), ofNext = full(next), ofReworded = full(reworded);

                engine->reset();
                const auto read = ask(all, 64);
                const auto asked = ask(first, 64);
                expect(asked.stats.reusedTokens >= 256 && asked.stats.reusedTokens < read.stats.promptTokens, "another question on the same text goes on from inside of it");
                expect(asked.ids == ofFirst, "and gives the tokens of a full reading");
                const auto again = ask(all, 64);
                expect(again.stats.reusedTokens >= 256 && again.ids == ofAll, "so does the first question, asked again");
                expect(ask(next, 64).ids == ofNext, "the conversation goes on");
                const auto changed = ask(reworded, 64);
                expect(changed.stats.reusedTokens + 1 >= read.stats.promptTokens && changed.ids == ofReworded, "its last question in other words goes on from the end of the prompt before");
                ask(other, 64);
                const auto back = ask(first, 64);
                expect(back.stats.reusedTokens >= 256 && back.ids == ofFirst, "a conversation left for another keeps these states");

                std::string readers;
                for (int i = 0; i < 24; ++i) readers += "Reader " + std::to_string(i * 5) + " came back late with a map of the coast. ";
                const auto goingOn = [&](const std::string& text) {
                    auto messages = all;
                    messages.push_back({"assistant", "Yes."}), messages.push_back({"user", text});
                    return messages;
                };
                const auto ofLate = full(goingOn(readers + "Who was the last?"));
                engine->reset();
                ask(all, 64);
                const auto stopped = ask(goingOn(shelves + "Once more."), 64, read.stats.promptTokens + 400);
                expect(stopped.ids.empty() && stopped.stats.promptTokens > read.stats.promptTokens, "a longer prompt is stopped while it is read");
                ask(goingOn(readers + "Who was the first?"), 64);
                const auto late = ask(goingOn(readers + "Who was the last?"), 64);
                expect(late.stats.reusedTokens > read.stats.promptTokens && late.ids == ofLate, "what was kept of it does not pass for a state of the prompt read in its place");

                engine->reset();
                ask(all, 64);
                const auto without = ask(first, 0);
                expect(without.stats.reusedTokens == 0 && without.ids == ofFirst, "without memory for them, the prompt is read from its start");
            };
            check({});
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            if (lm::compute::available())
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    lm::engine::LoadOptions load;
                    load.gpu       = gpu.vulkanIndex;
                    load.deviceApi = gpu.api;
                    load.drafter   = true;
                    check(load);
                }
        });
    });
}};

const Scenario misalignedCheckpoint{"A checkpoint whose tensors are at odd addresses computes the same", [] {
    given("the same synthetic checkpoint written on a multiple of 8 and one byte off it", [] {
        then("both load and generate the same tokens with the same experts", [] {
            const tiny::Checkpoint aligned;
            tiny::Shape            shape;
            shape.misalignment = 1;
            const tiny::Checkpoint shifted(shape);
            const auto             first = loadAsAsked(aligned.info()), second = loadAsAsked(shifted.info());
            const auto             one = ask(*first, "When is the library open?"), other = ask(*second, "When is the library open?");
            expect(one.ids == other.ids && one.stats.expertReads == other.stats.expertReads, "the same generation");
            expect(first->stats().alignmentCopyBytes == 0 && second->stats().alignmentCopyBytes > 0, "only the shifted file costs copies, and they are counted");
            expect(first->stats().convertedBytes > 0 && first->stats().convertedBytes == second->stats().convertedBytes, "the FP8 matrices rebuilt at load are counted");
            expect(lm::engine::toJson(second->stats())["alignmentCopyBytes"].asInt() == static_cast<std::int64_t>(second->stats().alignmentCopyBytes), "and they are in the statistics of the API");
        });
    });
}};

const Scenario temporaryBuffers{"The temporaries of a session are reserved once and counted", [] {
    given("a synthetic checkpoint and two generations of one conversation from the same state", [] {
        then("the second reserves nothing more and gives the same tokens", [] {
            const tiny::Checkpoint checkpoint;
            const auto             engine = loadAsAsked(checkpoint.info());
            const auto             first  = ask(*engine, "When is the library open?");
            const auto             held   = engine->stats();
            expect(held.scratchPeakBytes > 0 && held.scratchPaddingBytes < held.scratchPeakBytes && held.scratchReservedBytes >= held.scratchPeakBytes, "the figures of the arena");
            expect(lm::engine::toJson(held)["scratchPeakBytes"].asInt() == static_cast<std::int64_t>(held.scratchPeakBytes), "and they are in the statistics of the API");
            engine->reset();
            const auto again = ask(*engine, "When is the library open?");
            expect(again.ids == first.ids, "the same tokens from buffers used before");
            expect(engine->stats().scratchReservedBytes == held.scratchReservedBytes, "nothing more is reserved");
        });
    });
}};

const Scenario tinyWarmUp{"The expert caches are filled from the profile before anything is asked", [] {
    given("a synthetic checkpoint and the profile an earlier session left of it", [&] {
        then("warm() brings the experts in a few at a time, what is computed stays the same, and the arena serves them without reading again", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info    = checkpoint.info();
            const auto             earlier = loadAsAsked(info);
            expect(!earlier->warm(4), "without a profile there is nothing to bring in");
            const auto reference = ask(*earlier, "When is the library open?");
            std::vector<float> profile;
            for (const auto& layer : earlier->expertUsage())
                for (const auto count : layer) profile.push_back(static_cast<float>(count));

            lm::engine::LoadOptions options;
            options.expertProfile    = profile;
            options.expertArenaBytes = std::uint64_t{1} << 24;   // room for every expert of the tiny model
            const auto engine        = loadAsAsked(info, options);
            std::size_t calls = 1;
            while (engine->warm(3)) ++calls;
            expect(calls > 1 && !engine->warm(3), "the experts come in several calls, then there are none left");
            const auto again = ask(*engine, "When is the library open?");
            expect(again.ids == reference.ids, "the generation is that of a cold engine");
            expect(again.stats.ssdReads == 0 && again.stats.expertBytesRam > 0, "every expert this session needs was already in the arena");

            options.expertArenaBytes = 0;
            const auto mapped        = loadAsAsked(info, options);
            while (mapped->warm(3)) {
            }
            expect(ask(*mapped, "When is the library open?").ids == reference.ids, "with mapped files, whose pages are brought in, too");

            // An arena that only a device would read is not taken where none does.
            options.expertArenaBytes     = std::uint64_t{1} << 24;
            options.expertArenaForDevice = true;
            const auto alone             = loadAsAsked(info, options);
            expect(alone->description()["expertArenaSlots"].asInt() == 0, "without a device, the files stay mapped");
            expect(ask(*alone, "When is the library open?").ids == reference.ids, "and the generation is the same");
            options.expertArenaForDevice = false;

            // A checkpoint whose experts are not in one piece cannot go through the arena: it stays mapped, and warms up too.
            tiny::Shape shape;
            shape.scattered = true;
            const tiny::Checkpoint scattered(shape);
            options.expertArenaBytes = 1;
            const auto apart         = loadAsAsked(scattered.info(), options);
            expect(apart->description()["expertArenaSlots"].asInt() == 0, "no arena for scattered experts");
            while (apart->warm(3)) {
            }
            expect(ask(*apart, "When is the library open?").ids == reference.ids, "the same weights in another layout give the same generation");

            options.expertProfile.resize(3);
            expect(!loadAsAsked(info, options)->warm(3), "the profile of another model is ignored");
        });
    });
}};

const Scenario tinyPrefetch{"Starting the experts before the mixer computes the same bit for bit", [] {
    given("a synthetic checkpoint", [&] {
        then("token by token, with mapped files and with the arena, it generates the same ids from the same experts", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info = checkpoint.info();
            for (const std::uint64_t arena : {std::uint64_t{0}, std::uint64_t{1} << 16}) {
                lm::engine::LoadOptions options;
                options.expertArenaBytes = arena;
                options.prefetch         = false;
                const auto after         = loadAsAsked(info, options);
                options.prefetch         = true;
                const auto beside        = loadAsAsked(info, options);
                const auto reference     = ask(*after, "When is the library open?");
                const auto ahead         = ask(*beside, "When is the library open?");
                expect(ahead.ids == reference.ids, "the same generation");
                expect(ahead.stats.expertReads == reference.stats.expertReads && beside->expertUsage() == after->expertUsage(), "from the same experts");
            }
        });
    });
}};

const Scenario tinyDrafter{"The drafter proposes three tokens after each position", [] {
    given("a synthetic checkpoint with a drafter, loaded on request", [&] {
        then("it proposes three tokens at every position, without changing what the trunk computes, however the prompt was read", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info  = checkpoint.info();
            const auto             plain = loadAsAsked(info);
            expect(plain->draft(1).empty() && !plain->description()["drafter"].asBool(true), "without asking for it there is no drafter");

            lm::engine::LoadOptions options;
            options.drafter    = true;
            const auto engine  = loadAsAsked(info, options);
            expect(engine->description()["drafter"].asBool(false), "the drafter is loaded");
            expect(engine->draft(1).empty(), "nothing is proposed before a token was fed");

            const auto ids       = engine->tokenizer().encode("A library opens at nine and closes at five.");
            const auto reference = feed(*plain, ids, false);
            const auto drafting  = feed(*engine, ids, true);
            expect(ids.size() > checkpoint.s.topK + 4, "the sequence goes beyond the positions the indexer keeps");
            expect(drafting.first == reference.first, "the trunk computes the same logits, bit for bit, with a drafter that is asked at every position");
            bool three = drafting.second.front().empty();
            for (std::size_t i = 1; i < drafting.second.size(); ++i) three = three && drafting.second[i].size() == 3;
            expect(three, "three tokens are proposed after each position");
            expect(engine->draft(ids.back()) == engine->draft(ids.back()), "drafting leaves the state of the drafter as it was");
            expect(drafting.second[5] != drafting.second[drafting.second.size() - 1], "what is proposed follows the context");

            // The drafter's cache follows the state through chunks, checkpoints and kept prefixes.
            const auto after = [&](std::size_t chunk, const std::string& question) {
                engine->setPromptChunk(chunk);
                const auto generation = ask(*engine, question, 1);
                return std::make_pair(generation.ids, engine->draft(generation.ids.front()));
            };
            engine->reset();
            const auto oneByOne = after(1, "When is the library open?");
            engine->reset();
            expect(after(7, "When is the library open?") == oneByOne, "a prompt read in chunks leaves the drafter as token by token does");
            expect(after(1, "When is the library open?") == oneByOne, "the same prompt again, from the checkpoint of the turn");
            const auto resumed = after(1, "How long may I keep a book?");
            engine->reset();
            expect(after(1, "How long may I keep a book?") == resumed, "starting from a kept prefix leaves the drafter as a full reading does");
        });
    });
}};

/// The largest difference between the logits of two readings of the same tokens, relative to the largest logit of the first.
double difference(const std::vector<std::vector<float>>& reference, const std::vector<std::vector<float>>& other) {
    double worst = 0, scale = 0;
    for (std::size_t t = 0; t < reference.size(); ++t)
        for (std::size_t i = 0; i < reference[t].size(); ++i) {
            // std::max would skip a NaN difference and let it pass as no difference at all.
            if (!std::isfinite(reference[t][i]) || !std::isfinite(other[t][i])) return std::numeric_limits<double>::infinity();
            worst = std::max(worst, static_cast<double>(std::fabs(reference[t][i] - other[t][i])));
            scale = std::max(scale, static_cast<double>(std::fabs(reference[t][i])));
        }
    return scale > 0 ? worst / scale : 1;
}

const Scenario tinyOnGpu{"The GPU engine against the CPU on a synthetic checkpoint", [] {
    given("every Vulkan adapter of the machine and a NemoChonk checkpoint of random weights", [&] {
        then("the engine on the adapter computes what the CPU computes, with every expert cached and with some of them", [&] {
            const bool softwareGpu    = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            int        tested         = 0;   // the adapters that went through the comparison
            int        softwareTested = 0;
            if (lm::compute::available()) {
                const tiny::Checkpoint checkpoint;
                const auto             info      = checkpoint.info();
                const auto             cpu       = loadAsAsked(info);
                const auto             ids       = cpu->tokenizer().encode("A library opens at nine and closes at five.");
                const auto             reference = feed(*cpu, ids, false).first;
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    lm::engine::LoadOptions options;
                    options.gpu            = gpu.vulkanIndex;
                    options.deviceApi      = gpu.api;
                    const auto all         = loadAsAsked(info, options);
                    const auto description = all->description();
                    const auto slots       = description["expertSlots"].asNumber();
                    expect(description["backend"].asString() == lm::compute::nameOf(gpu.api) && description["matricesOnDevice"].asNumber() > 0, "the trunk is on the adapter");
                    expect(slots > 0 && slots == description["expertsTotal"].asNumber(), "every expert is cached");

                    // A budget that the trunk and a few experts fill: the CPU computes the experts the cache does not hold.
                    const double expertBytes = static_cast<double>(checkpoint.s.hidden * checkpoint.s.latent) * 17 / 16;
                    options.vramBudgetBytes  = budgetOfFewExperts(info, options, expertBytes);
                    const auto some          = loadAsAsked(info, options);
                    const auto cached        = some->description()["expertSlots"].asNumber();
                    expect(cached > 0 && cached < slots, "only some experts have a place on the adapter");

                    lm::engine::LoadOptions capped;
                    capped.gpu               = gpu.vulkanIndex;
                    capped.deviceApi         = gpu.api;
                    capped.vramLimitBytes    = 1;
                    const auto none          = loadAsAsked(info, capped);
                    expect(none->description()["matricesOnDevice"].asNumber() == 0 && none->description()["expertSlots"].asNumber() == 0, "a cap under the size of anything leaves the model on the host");
                    expect(difference(reference, feed(*none, ids, false).first) < 1e-3, "and it computes what the CPU engine does");

                    const double differenceAll  = difference(reference, feed(*all, ids, false).first);
                    const double differenceSome = difference(reference, feed(*some, ids, false).first);

                    // The same adapter with its mapped memory flushed and invalidated by hand, as memory that is not coherent asks.
                    lm::engine::LoadOptions byHand;
                    byHand.gpu             = gpu.vulkanIndex;
                    byHand.deviceApi       = gpu.api;
                    byHand.flushHostMemory = true;
                    const auto flushed     = loadAsAsked(info, byHand);
                    expect(difference(reference, feed(*flushed, ids, false).first) == differenceAll, "flushing and invalidating changes no logit");
                    std::printf("GPU engine on %s: logits differ from the CPU's by %.2e (every expert cached), %.2e (%.0f of %.0f)\n", gpu.name.c_str(), differenceAll, differenceSome, cached, slots);
                    expect(differenceAll < 1e-3 && differenceSome < 1e-3, "the logits are those of the CPU engine");

                    // generate() reads the prompt in chunks, the device and the CPU working at once on the experts.
                    some->reset();
                    some->setPromptChunk(7);
                    const auto generation = ask(*some, "When is the library open?");
                    expect(generation.stats.expertHits > 0 && generation.stats.expertMisses > 0, "both the adapter and the CPU computed experts");
                    ++tested;
                    if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
                }
            }
            if (softwareGpu) expect(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
            else if (tested == 0) skip("no Vulkan adapter other than a software rasteriser");
        });
    });
}};

const Scenario tinySpeculationOnGpu{"A device that holds only some experts judges one proposal at a time, layer by layer", [] {
    given("every Vulkan adapter of the machine and a NemoChonk checkpoint with its drafter", [&] {
        then("the whole cache takes three proposals, a partial one takes one and computes what the CPU does, and judged tokens are those of the plain generation", [&] {
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            int        tested      = 0;
            if (lm::compute::available()) {
                const tiny::Checkpoint checkpoint;
                const auto             info = checkpoint.info();
                lm::engine::LoadOptions plain;
                plain.drafter       = true;
                const auto cpu      = loadAsAsked(info, plain);
                const auto together = cpu->tokenizer().encode(" Shut");
                std::vector<std::vector<float>> oneByOne;
                for (const auto id : together) oneByOne.push_back(*cpu->forward(id, true));
                const auto proposals = [](lm::engine::Engine& engine) {
                    lm::engine::SamplingOptions options;
                    options.temperature = 0;
                    options.maxTokens   = 8;
                    std::size_t most    = 0;
                    options.reviseDraft = [&](std::vector<std::int32_t>& drafted) { most = std::max(most, drafted.size()); };
                    engine.reset();
                    engine.generate({{"user", "When is the library open?"}}, options, [](const lm::engine::TokenEvent&) { return true; });
                    return most;
                };
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    lm::engine::LoadOptions options = plain;
                    options.gpu            = gpu.vulkanIndex;
                    options.deviceApi      = gpu.api;
                    const auto all         = loadAsAsked(info, options);
                    const auto description = all->description();
                    const double expertBytes = static_cast<double>(checkpoint.s.hidden * checkpoint.s.latent) * 17 / 16;
                    options.vramBudgetBytes  = budgetOfFewExperts(info, options, expertBytes);
                    const auto some          = loadAsAsked(info, options);
                    expect(some->description()["expertSlots"].asNumber() < description["expertSlots"].asNumber(), "only some experts have a place on the adapter");

                    expect(proposals(*all) == 3, "three proposals where every expert is cached");
                    expect(proposals(*some) == 1, "one where the CPU computes some");

                    some->reset();
                    const auto before = some->stats().tokenPrograms;
                    const auto logits = some->forwardMany(together);
                    expect(some->stats().tokenPrograms == before, "the tokens of a pass go layer by layer");
                    expect(logits.size() == oneByOne.size(), "a pass gives the logits of each token");
                    expect(difference(oneByOne, logits) < 1e-3, "they are those of the CPU engine");

                    // Without an expert on the adapter the arithmetic is the same with and without proposals, and so are the tokens.
                    options.vramBudgetBytes = 0;
                    options.deviceExperts   = 0;
                    const auto none         = loadAsAsked(info, options);
                    const auto greedy       = [&](std::uint32_t draftTokens, const auto& revise) {
                        lm::engine::SamplingOptions sampling;
                        sampling.temperature = 0;
                        sampling.maxTokens   = 16;
                        sampling.draftTokens = draftTokens;
                        sampling.reviseDraft = revise;
                        std::vector<std::int32_t> ids;
                        none->reset();
                        const auto stats = none->generate({{"user", "When is the library open?"}}, sampling, [&](const lm::engine::TokenEvent& event) {
                            ids.push_back(event.id);
                            return true;
                        });
                        return std::make_pair(ids, stats);
                    };
                    const auto alone = greedy(0, [](std::vector<std::int32_t>&) {});
                    for (const bool right : {true, false}) {   // each proposal is the token that comes, or never is
                        std::size_t at      = 1;   // where the proposal goes: a pass keeps the token it knows, and a right proposal
                        const auto  drafted = greedy(1, [&](std::vector<std::int32_t>& proposed) {
                            const std::int32_t coming = at < alone.first.size() ? alone.first[at] : 0;
                            proposed.front()          = right ? coming : (coming == 20 ? 21 : 20);
                            at += right ? 2 : 1;
                        });
                        expect(drafted.first == alone.first, right ? "the tokens after a proposal that is right are those of the plain generation" : "and so are those after a wrong one");
                        expect(drafted.second.draftedTokens > 0 && (drafted.second.acceptedTokens > 0) == right, "every proposal was judged as it was made");
                    }
                    ++tested;
                }
            }
            if (softwareGpu) expect(tested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
            else if (tested == 0) skip("no Vulkan adapter other than a software rasteriser");
        });
    });
}};

// Times the sparse attention of the engine, on the CPU, where #311 asks for it: the sizes of its attention are those of Mistral 5 Nano,
// everything else is tiny. It takes minutes: only run when asked.
const Scenario longAttention{"Time of the sparse attention of the engine as the context grows", [] {
    const bool asked = std::getenv("LOCALMIND_TEST_TIMING") != nullptr;
    given("a synthetic checkpoint with the attention sizes of Mistral 5 Nano", [&] {
        then("the time per token and layer is printed at 2 048, 8 192 and 32 768 positions", [&] {
            if (!asked) skip("LOCALMIND_TEST_TIMING is not set");
            tiny::Shape shape;
            shape.queryHeads = 16, shape.headDim = 256, shape.topK = 2048, shape.indexHeads = 4, shape.indexDim = 128;
            shape.pattern = "*E", shape.maxPositions = 40000;
            const tiny::Checkpoint checkpoint(shape);
            const auto             engine = loadAsAsked(checkpoint.info(), {});
            std::mt19937           random(47);
            const auto             token = [&] { return static_cast<std::int32_t>(16 + random() % 256); };
            for (const std::size_t positions : {std::size_t{2048}, std::size_t{8192}, std::size_t{32768}}) {
                while (engine->position() < positions) (void)engine->forward(token(), false);
                constexpr int tokens = 64;
                const auto    before = engine->stats();
                for (int i = 0; i < tokens; ++i) (void)engine->forward(token(), false);
                const auto after = engine->stats();
                std::printf("sparse attention of the engine after %zu positions: %.0f us per token and layer\n", positions, (after.sparseAttentionSeconds - before.sparseAttentionSeconds) / tokens * 1e6);
                std::fflush(stdout);
                expect(after.indexerRuns - before.indexerRuns == tokens && after.selectionFaults == 0, "every token selected topK distinct cached positions");
            }
        });
    });
}};

const Scenario tinyRollBack{"Tokens read together can be taken back", [] {
    given("a synthetic checkpoint and a sequence longer than the positions the indexer keeps", [&] {
        then("the logits and the state after a partly taken back pass are, bit for bit, those of the token-by-token path", [&] {
            const tiny::Checkpoint  checkpoint;
            lm::engine::LoadOptions options;
            options.drafter       = true;
            const auto engine     = loadAsAsked(checkpoint.info(), options);
            const auto prefix     = engine->tokenizer().encode("The library opens at nine.");
            const auto together   = engine->tokenizer().encode(" Shut");
            const auto afterwards = engine->tokenizer().encode("on Sunday.");
            expect(prefix.size() > checkpoint.s.topK && together.size() == 5, "a prefix beyond dsa.topk and five tokens to read together");

            for (std::size_t kept = 1; kept <= together.size(); ++kept) {
                // The reference: the prefix and the tokens kept, one by one, then what follows.
                auto reference = prefix;
                reference.insert(reference.end(), together.begin(), together.begin() + static_cast<std::ptrdiff_t>(kept));
                const auto oneByOne = feed(*engine, reference, false).first;
                std::vector<std::vector<float>> expectedAfter;
                const auto                      expectedDraft = engine->draft(afterwards.front());
                for (const auto id : afterwards) expectedAfter.push_back(*engine->forward(id, true));

                feed(*engine, prefix, false);
                const auto logits = engine->forwardMany(together);
                bool       same   = logits.size() == together.size();
                for (std::size_t t = 0; t < kept; ++t) same = same && logits[t] == oneByOne[prefix.size() + t];
                expect(same, "the pass gives after each token the logits of reading it alone");
                engine->rollBack(kept);
                expect(engine->position() == reference.size(), "the tokens taken back are forgotten");
                expect(engine->draft(afterwards.front()) == expectedDraft, "the drafter is where it was after the tokens kept");
                std::vector<std::vector<float>> after;
                for (const auto id : afterwards) after.push_back(*engine->forward(id, true));
                expect(after == expectedAfter, "what follows is computed as if the tokens taken back had never been read");
            }

            bool refused = false;
            try {
                engine->rollBack(1);
            }
            catch (const std::exception&) {
                refused = true;
            }
            expect(refused, "there is nothing to take back after a token read alone");
        });
    });
}};

const Scenario heldConversations{"The engine holds several conversations, and each goes on as if it were alone", [] {
    given("a synthetic checkpoint with its drafter and three texts", [&] {
        then("reading them in turns changes nothing to what each one gives", [&] {
            const tiny::Checkpoint  checkpoint;
            lm::engine::LoadOptions options;
            options.drafter = true;
            conversationsInTurns(*loadAsAsked(checkpoint.info(), options));
        });
    });
}};

const Scenario largestLogit{"The most likely token is the first of the largest logits", [] {
    given("logits of every length around the lanes of the search, with ties, negative values and some that are not numbers", [&] {
        then("its place is the one a search from first to last gives", [&] {
            std::mt19937_64 random(5);
            bool            same = true;
            for (std::size_t size = 1; size <= 200; ++size)
                for (int round = 0; round < 20; ++round) {
                    std::vector<float> values(size);
                    for (auto& v : values) v = static_cast<float>(random() % 9) - 12.0F;   // few values: most lists have ties
                    if (round % 4 == 0) values[random() % size] = std::numeric_limits<float>::quiet_NaN();
                    // One value after the other, as the rule reads. std::max_element promises nothing of a list with a NaN: that of MSVC,
                    // many values at a time, gives another place.
                    std::size_t largest = 0;
                    for (std::size_t i = 1; i < size; ++i)
                        if (values[i] > values[largest]) largest = i;
                    same = same && lm::engine::placeOfLargest(values) == largest;
                }
            expect(same, "for every list");
        });
    });
}};

const Scenario repeats{"A passage already read proposes what followed it", [] {
    given("tokens read, some of them twice", [&] {
        then("what followed the latest of the longest passages comes, more of it after a longer one", [&] {
            using Ids       = std::vector<std::int32_t>;
            const auto next = [](const Ids& read, std::int32_t id, std::size_t most = 3) { return lm::engine::afterRepeat(read, id, most, 1000); };
            expect(next({1, 2, 3, 4, 50, 51, 52, 1, 2, 3}, 4) == Ids{50}, "one token after four that are the same");
            expect(next({9, 1, 2, 3, 4, 50, 51, 52, 9, 1, 2, 3}, 4) == Ids{50, 51}, "two after five");
            expect(next({8, 9, 1, 2, 3, 4, 50, 51, 52, 53, 8, 9, 1, 2, 3}, 4) == Ids{50, 51, 52}, "three after six, as many as asked");
            expect(next({8, 9, 1, 2, 3, 4, 50, 51, 52, 53, 8, 9, 1, 2, 3}, 4, 1) == Ids{50}, "and no more");
            expect(next({1, 2, 3, 4, 50, 60, 2, 3}, 4).empty() && next({}, 4).empty() && next({4, 4, 4}, 4).empty(), "nothing after fewer than four");
            expect(next({1, 2, 3, 4, 50, 1, 2, 3, 4, 60, 1, 2, 3}, 4) == Ids{60}, "the latest passage, of two as long");
            expect(next({7, 1, 2, 3, 4, 50, 51, 1, 2, 3, 4, 60, 7, 1, 2, 3}, 4) == Ids{50, 51}, "the longest, wherever it is");
            expect(next({5, 5, 5, 5, 5, 5}, 5) == Ids{5, 5, 5} && next({5, 6, 5, 6, 5, 6, 5}, 6) == Ids{5, 6, 5}, "a passage goes on into itself");
            expect(lm::engine::afterRepeat(Ids{4, 50, 51, 52, 3}, 4, 3, 1000, 0) == Ids{50, 51, 52}, "without a least length, as many as asked after one token");
            expect(next({8, 9, 1, 2, 3, 4, 50, 1000, 52, 8, 9, 1, 2, 3}, 4) == Ids{50}, "not the pieces of an image");
        });
    });
}};

const Scenario likelihood{"The probability of the most likely token is that of the softmax", [] {
    given("logits of every length around the lanes of the sum, spread or close, and one that is not a number", [&] {
        then("it is the one that std::exp gives, to a few millionths", [&] {
            std::mt19937_64 random(7);
            double          worst = 0;
            for (std::size_t size = 1; size <= 200; ++size)
                for (const float spread : {0.1F, 3.0F, 15.0F, 60.0F}) {
                    std::uniform_real_distribution<float> value(-spread, spread);
                    std::vector<float>                    logits(size);
                    for (auto& v : logits) v = value(random);
                    if (size > 40) logits[37] = std::numeric_limits<float>::quiet_NaN();
                    const float best = logits[lm::engine::placeOfLargest(logits)];
                    double      sum  = 0;
                    for (const float l : logits)
                        if (!std::isnan(l)) sum += std::exp(static_cast<double>(l) - best);
                    worst = std::max(worst, std::fabs(lm::engine::likelihoodOfBest(logits) * sum - 1));
                }
            std::printf("likelihood: at most %.1e from that of std::exp\n", worst);
            expect(worst < 5e-6, "for every list");
            expect(lm::engine::likelihoodOfBest(std::vector<float>(65536, -3.0F)) == 1.0 / 65536, "equal logits share it");
        });
    });
}};

const Scenario drawnFromTheBest{"A token is drawn from the best logits as from all of them", [] {
    given("logits with equal ones among the best, and the options of several requests", [] {
        then("the candidates, their weights and their order are the same", [] {
            std::mt19937                    random(3);
            std::normal_distribution<float> value(0.0F, 3.0F);
            std::vector<float>              logits(5000);
            for (auto& l : logits) l = std::round(value(random) * 8) / 8;
            logits[4000] = logits[1200] = *std::ranges::max_element(logits) + 0.5F;
            for (const float temperature : {0.0F, 0.3F, 1.0F})
                for (const float minP : {0.005F, 0.2F, 1.0F})
                    for (const float topP : {0.9F, 1.0F}) {
                        lm::engine::SamplingOptions options;
                        options.temperature = temperature, options.minP = minP, options.topP = topP;
                        const auto reach = lm::engine::reachOf(options);
                        if (!reach) return expect(false, "these options bound how far a token may be");
                        std::vector<std::pair<std::int32_t, float>> some;
                        for (std::size_t i = 0; i < logits.size(); ++i)
                            if (logits[i] >= logits[1200] - *reach - 0.5F) some.emplace_back(static_cast<std::int32_t>(i), logits[i]);   // some too many
                        const auto all = lm::engine::distribution(logits, options), best = lm::engine::distribution(some, options);
                        expect(all.candidates == best.candidates && all.total == best.total && all.greedy == best.greedy, "the same distribution");
                        expect(all.candidates.front().second == 1200 || temperature > 0, "the first of the largest when greedy");
                    }
            lm::engine::SamplingOptions open;
            open.minP = 0;
            expect(!lm::engine::reachOf(open), "without a smallest probability, every token may be drawn");
        });
    });
}};

const Scenario acceptanceRule{"The acceptance rule keeps the distribution of the trunk", [] {
    given("logits of the trunk and of a drafter that disagree, filtered as a request asks", [&] {
        then("a token drawn from the drafter and judged by the rule is distributed as one drawn from the trunk", [&] {
            const std::vector<float> trunkLogits{2.0F, 1.0F, 0.5F, 0.0F, -1.0F, -6.0F}, draftLogits{0.0F, 2.0F, -1.0F, 1.5F, 0.5F, 1.0F};
            for (const float temperature : {1.0F, 0.6F}) {
                lm::engine::SamplingOptions options;
                options.temperature = temperature;
                options.topP        = 0.98F;
                options.minP        = 0.01F;
                const auto          target = lm::engine::distribution(trunkLogits, options), proposal = lm::engine::distribution(draftLogits, options);
                std::mt19937_64     random(7);
                std::vector<double> seen(trunkLogits.size(), 0);
                constexpr int       draws    = 200000;
                int                 accepted = 0;
                bool                kept     = true;
                for (int i = 0; i < draws; ++i) {
                    const auto drafted = lm::engine::draw(proposal, random);
                    const auto verdict = lm::engine::speculate(drafted, proposal, target, random);
                    kept = kept && (!verdict.accepted || verdict.token == drafted);
                    accepted += verdict.accepted ? 1 : 0;
                    seen[static_cast<std::size_t>(verdict.token)] += 1.0 / draws;
                }
                double worst = 0;
                for (std::size_t t = 0; t < seen.size(); ++t) worst = std::max(worst, std::fabs(seen[t] - target.probability(static_cast<std::int32_t>(t))));
                expect(kept, "an accepted token is the drafted one");
                expect(worst < 0.006, "the frequencies are those of the trunk");
                expect(accepted > 0 && accepted < draws, "some proposals are accepted and some refused");
            }
            {   // a token copied from an earlier passage is proposed for certain
                const auto          target = lm::engine::distribution(trunkLogits, {.temperature = 1.0F});
                std::mt19937_64     random(11);
                std::vector<double> seen(trunkLogits.size(), 0);
                constexpr int       draws = 200000;
                for (int i = 0; i < draws; ++i) seen[static_cast<std::size_t>(lm::engine::speculate(1, {.candidates = {{1.0F, 1}}, .total = 1}, target, random).token)] += 1.0 / draws;
                double worst = 0;
                for (std::size_t t = 0; t < seen.size(); ++t) worst = std::max(worst, std::fabs(seen[t] - target.probability(static_cast<std::int32_t>(t))));
                expect(worst < 0.006, "the frequencies are those of the trunk after a proposal made for certain too");
            }
            lm::engine::SamplingOptions greedy;
            greedy.temperature = 0;
            std::mt19937_64 random(7), untouched(7);
            const auto      target = lm::engine::distribution(trunkLogits, greedy);
            const auto      right = lm::engine::speculate(0, lm::engine::distribution(trunkLogits, greedy), target, random);
            const auto      wrong = lm::engine::speculate(1, lm::engine::distribution(draftLogits, greedy), target, random);
            expect(right.accepted && right.token == 0 && !wrong.accepted && wrong.token == 0, "greedy: accepted on an exact match, otherwise the choice of the trunk");
            expect(random() == untouched(), "a greedy verdict draws no random number");
        });
    });
}};

const Scenario tinySpeculation{"Greedy generation is the same with and without multi-token prediction", [] {
    given("a synthetic checkpoint with its drafter", [&] {
        then("whatever share of the proposals is accepted, the tokens are those of the trunk alone", [&] {
            const tiny::Checkpoint  checkpoint;
            lm::engine::LoadOptions load;
            load.drafter       = true;
            const auto plain   = loadAsAsked(checkpoint.info());
            const auto engine  = loadAsAsked(checkpoint.info(), load);
            const std::string question = "When is the library open?";
            const auto        reference = ask(*plain, question, 24);
            expect(reference.ids.size() == 24 && reference.stats.draftedTokens == 0, "without a drafter nothing is proposed");

            engine->reset();
            const auto drafted = ask(*engine, question, 24);
            expect(drafted.ids == reference.ids && drafted.stats.draftedTokens > 0, "with the drafter of the checkpoint");
            {   // what followed a token the last time it came: seldom right, and often proposed
                const auto alone = ask(*plain, question, 120);
                for (const bool copies : {true, false}) {
                    lm::engine::SamplingOptions options;
                    options.temperature  = 0;
                    options.draftRepeats = copies;
                    options.repeatLength = 1;
                    engine->reset();
                    const auto reply = ask(*engine, question, 120, options);
                    std::printf("repeats: %llu tokens proposed from what was read, %llu of %llu proposals accepted\n", static_cast<unsigned long long>(reply.stats.repeatedTokens),
                                static_cast<unsigned long long>(reply.stats.acceptedTokens), static_cast<unsigned long long>(reply.stats.draftedTokens));
                    expect(reply.ids == alone.ids, "with repeats or without, the tokens of the trunk alone");
                    expect((reply.stats.repeatedTokens > 0) == copies && reply.stats.repeatedTokens <= reply.stats.draftedTokens, "they are proposed as the setting says, and count among the proposals");
                }
            }

            // Proposals taken from the reference: all right, then right up to a depth that changes from one pass to the next.
            const auto promptTokens = static_cast<std::size_t>(reference.stats.promptTokens);
            // A token the trunk does not choose here: what it does choose depends on the last bits of the platform's libm.
            std::int32_t wrong = 16;
            while (std::find(reference.ids.begin(), reference.ids.end(), wrong) != reference.ids.end()) ++wrong;
            for (const std::size_t pattern : {3U, 0U, 1U, 2U, 7U}) {
                lm::engine::SamplingOptions options;
                options.temperature = 0;
                std::size_t passes  = 0;
                options.reviseDraft = [&](std::vector<std::int32_t>& proposals) {
                    // The next token to choose follows the one the trunk is about to read.
                    const std::size_t next  = engine->position() - promptTokens + 2;
                    const std::size_t right = pattern == 7 ? passes++ % 4 : pattern;
                    for (std::size_t i = 0; i < proposals.size(); ++i)
                        proposals[i] = i < right && next - 1 + i < reference.ids.size() ? reference.ids[next - 1 + i] : wrong;
                };
                engine->reset();
                const auto judged = ask(*engine, question, 24, options);
                expect(judged.ids == reference.ids, "the tokens of the trunk alone");
                if (pattern == 3) expect(judged.stats.acceptedTokens > 12, "right proposals are accepted");
                if (pattern == 0) expect(judged.stats.acceptedTokens == 0, "wrong proposals are refused");
                if (pattern != 0) expect(judged.stats.acceptedTokens > 0 && judged.stats.acceptedTokens <= judged.stats.draftedTokens, "drafted and accepted tokens are counted");

                // The state after the turn serves the next one as a full reading does.
                const auto follow = ask(*engine, "How long may I keep a book?", 8);
                plain->reset();
                expect(follow.ids == ask(*plain, "How long may I keep a book?", 8).ids, "the next turn after a speculative one");
            }
            for (std::uint32_t tokens = 1; tokens <= 6; ++tokens) {
                engine->reset();
                const auto limited = ask(*engine, question, tokens);
                expect(limited.ids.size() == tokens && std::equal(limited.ids.begin(), limited.ids.end(), reference.ids.begin()) && limited.stats.generatedTokens == tokens,
                       "a limit on the length falls where it falls without the drafter");
            }
        });
    });
}};

const Scenario engineIntegerExperts{"The integer experts give the same outputs token by token, in chunks and through the arena", [] {
    given("a synthetic checkpoint read with integer experts", [&] {
        then("its paths agree bit for bit with each other, and not with the float reference", [&] {
            const tiny::Checkpoint  checkpoint;
            const auto              info = checkpoint.info();
            lm::engine::LoadOptions options;
            options.integerExperts = true;
            const auto integer     = loadAsAsked(info, options);
            options.expertArenaBytes = 1;
            const auto streamed      = loadAsAsked(info, options);
            const auto reference     = loadAsAsked(info);
            expect(integer->description()["integerExperts"].asBool(false) && !reference->description()["integerExperts"].asBool(true), "the description says which path computes the experts");

            const auto prefix = integer->tokenizer().encode("The library opens at nine and closes at five.");
            std::vector<std::vector<float>> oneByOne;
            bool                            same = true, differs = false;
            double                          worst = 0, largest = 0;
            for (const auto id : prefix) {
                oneByOne.push_back(*integer->forward(id, true));
                same                = same && *streamed->forward(id, true) == oneByOne.back();
                const auto& inFloat = *reference->forward(id, true);
                differs             = differs || inFloat != oneByOne.back();
                for (std::size_t i = 0; i < inFloat.size(); ++i) {
                    worst   = std::max(worst, static_cast<double>(std::fabs(inFloat[i] - oneByOne.back()[i])));
                    largest = std::max(largest, static_cast<double>(std::fabs(inFloat[i])));
                }
            }
            expect(same, "the arena gives the logits of the mapped file");
            expect(differs && worst < 0.5 * largest, "the integer path is a different arithmetic, not a different model");

            const auto ask = [](lm::engine::Engine& engine, std::size_t chunk) {
                engine.reset();
                engine.setPromptChunk(chunk);
                lm::engine::SamplingOptions sampling;
                sampling.temperature = 0;
                sampling.maxTokens   = 12;
                std::vector<std::int32_t> ids;
                engine.generate({{"user", "How long may I keep a book?"}}, sampling, [&](const lm::engine::TokenEvent& event) {
                    ids.push_back(event.id);
                    return true;
                });
                return ids;
            };
            const auto expected = ask(*integer, 1);
            expect(ask(*integer, 7) == expected && ask(*streamed, 1) == expected && ask(*streamed, 7) == expected, "in chunks and through the arena, the same tokens");

            integer->reset();
            const auto together = integer->forwardMany(prefix);
            expect(together == oneByOne, "tokens read together have the logits of tokens read one by one");

            // On an adapter with integer dot products: every expert on the device, then only a few, the rest on the CPU.
            if (!lm::compute::available()) return;
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            for (const auto& gpu : adapters()) {
                if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                const bool              dot = gpu.open()->integerDotProduct();
                lm::engine::LoadOptions onGpu;
                onGpu.integerExperts = true;
                onGpu.gpu            = gpu.vulkanIndex;
                onGpu.deviceApi      = gpu.api;
                const auto   all         = loadAsAsked(info, onGpu);
                const auto   description = all->description();
                const double expertBytes = static_cast<double>(checkpoint.s.hidden * checkpoint.s.latent) * 17 / 16;
                onGpu.vramBudgetBytes    = budgetOfFewExperts(info, onGpu, expertBytes);
                const auto some          = loadAsAsked(info, onGpu);
                expect(description["integerExperts"].asBool(!dot) == dot, "the integer path stays when the adapter has integer dot products, and only then");
                if (!dot) continue;
                for (const auto engine : {all.get(), some.get()}) {
                    engine->reset();
                    double first = 0, worst = 0;
                    for (std::size_t t = 0; t < prefix.size(); ++t) {
                        const auto& logits = *engine->forward(prefix[t], true);
                        for (std::size_t i = 0; i < logits.size(); ++i) worst = std::max(worst, static_cast<double>(std::fabs(logits[i] - oneByOne[t][i])));
                        if (t == 0) first = worst;
                    }
                    std::printf("integer experts on %s: logits differ from the CPU by %.2e of the largest at the first token, %.2e over all\n", gpu.name.c_str(), first / largest, worst / largest);
                    // The experts agree as closely as the float ones (scenario "Vulkan products against the CPU"). Later tokens
                    // carry what a last bit of a trunk product changes once it is rounded to BF16, which these random weights
                    // of a few values each amplify.
                    expect(first / largest < 1e-4, "the adapter computes the logits of the CPU");
                    expect(worst / largest < 0.1, "and stays with them");
                }
                expect(some->stats().expertBytesVram > 0 && some->stats().expertBytesRam > 0, "with a small cache, experts were computed on both sides");
            }
        });
    });
}};

const Scenario engineThroughTheArena{"The engine reading experts through the arena computes what the mapped one does", [] {
    given("a synthetic checkpoint and an arena far smaller than its experts", [&] {
        then("the generations are the same, token by token and in chunks, and the experts come from direct reads", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info   = checkpoint.info();
            const auto             mapped = loadAsAsked(info);
            lm::engine::LoadOptions options;
            options.expertArenaBytes = 1;   // the smallest the engine takes: the experts of one token and one layer
            const auto direct        = loadAsAsked(info, options);
            expect(direct->description()["expertArenaSlots"].asInt() == static_cast<std::int64_t>(checkpoint.s.expertsPerToken), "an arena of the experts of one token");

            const auto prefix = mapped->tokenizer().encode("The library opens at nine and closes at five.");
            bool       same   = true;
            for (const auto id : prefix) same = same && *mapped->forward(id, true) == *direct->forward(id, true);
            expect(same, "the logits of every token are bit for bit those of the mapped file");

            const auto ask = [](lm::engine::Engine& engine, std::size_t chunk) {
                engine.reset();
                engine.setPromptChunk(chunk);
                lm::engine::SamplingOptions sampling;
                sampling.temperature = 0;
                sampling.maxTokens   = 12;
                std::vector<std::int32_t> ids;
                engine.generate({{"user", "How long may I keep a book?"}}, sampling, [&](const lm::engine::TokenEvent& event) {
                    ids.push_back(event.id);
                    return true;
                });
                return ids;
            };
            expect(ask(*mapped, 1) == ask(*direct, 1), "token by token");
            expect(ask(*mapped, 7) == ask(*direct, 7), "with a prompt read in chunks, more experts per layer than the arena holds");
            const auto fromMemory = mapped->stats(), fromStorage = direct->stats();
            expect(fromMemory.expertBytesSsd == 0 && fromMemory.ssdReads == 0 && fromMemory.expertBytesRam > 0 && fromMemory.expertBytesVram == 0, "the mapped files count as memory");
            expect(fromStorage.expertBytesRam == fromMemory.expertBytesRam, "the CPU computes the same experts either way");
            expect(fromStorage.ssdReads > 0 && fromStorage.expertBytesSsd >= fromStorage.ssdReads * fromStorage.expertBytes / fromStorage.expertReads && fromStorage.ssdReadSeconds > 0,
                   "and what the arena read from the storage is counted, with the time it took");

            // On an adapter whose memory holds the trunk and only a few experts, the others are read through the arena and uploaded from it.
            if (!lm::compute::available()) return;
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            for (const auto& gpu : adapters()) {
                if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                lm::engine::LoadOptions onGpu;
                onGpu.gpu                = gpu.vulkanIndex;
                onGpu.deviceApi          = gpu.api;
                const auto   all         = loadAsAsked(info, onGpu);
                const auto   description = all->description();
                const double expertBytes = static_cast<double>(checkpoint.s.hidden * checkpoint.s.latent) * 17 / 16;
                const double slots       = description["expertSlots"].asNumber();
                onGpu.vramBudgetBytes    = budgetOfFewExperts(info, onGpu, expertBytes);
                const auto some          = loadAsAsked(info, onGpu);
                onGpu.expertArenaBytes   = 1;
                const auto streamed      = loadAsAsked(info, onGpu);
                const bool sameTokenByToken = ask(*some, 1) == ask(*streamed, 1);
                // Of the cold cache: once it holds what these questions ask for most, a generation may upload nothing.
                const auto cold = streamed->stats();
                expect(sameTokenByToken && ask(*some, 7) == ask(*streamed, 7), "the generations of the adapter are the same with its experts read through the arena");
                auto inTurn     = onGpu;
                inTurn.prefetch = false;
                expect(ask(*loadAsAsked(info, inTurn), 1) == ask(*streamed, 1), "and those of experts started before the mixer, whose products run meanwhile");
                const auto figures = streamed->stats();
                expect(cold.expertUploads > 0, "experts were uploaded from the arena");
                const bool driver = streamed->description()["expertArenaFromDriver"].asBool(false);
                expect((streamed->deviceActivity().straight > 0) == driver, "without the transfer buffer when the driver gave the arena, and only then");
                std::printf("expert arena on %s: %s\n", gpu.name.c_str(), driver ? "from the driver" : "of the process");
                expect(figures.expertBytesVram > 0 && figures.expertBytesRam > 0 && figures.expertBytesSsd > 0, "each of the three tiers was read");

                // The same adapter, its cache filled from the profile of the session above.
                onGpu.expertProfile.clear();
                for (const auto& layer : streamed->expertUsage())
                    for (const auto count : layer) onGpu.expertProfile.push_back(static_cast<float>(count));
                const auto warmedUp = loadAsAsked(info, onGpu);
                while (warmedUp->warm(3)) {
                }
                const auto before = ask(*some, 1);
                expect(ask(*warmedUp, 1) == before && warmedUp->stats().expertUploads <= cold.expertUploads, "a cache filled from the profile generates the same");
            }
        });
    });
}};

}   // namespace

const Scenario tinyPackedTrunk{"The trunk on one byte per weight computes what BF16 computes, bit for bit", [] {
    given("a synthetic checkpoint with a scale drawn for each block of its FP8 matrices", [&] {
        then("on the CPU and on the device, token by token, in chunks and with the drafter, every logit is the same", [&] {
            const tiny::Checkpoint checkpoint{tiny::Shape{.variedScales = true}};
            const auto             info = checkpoint.info();
            std::vector<std::int32_t> ids;
            for (std::int32_t i = 0; i < 24; ++i) ids.push_back(16 + (i * 37) % 250);

            // The CPU first, then every adapter the tests use.
            std::vector<Adapter> devices{{{}, lm::compute::Api::vulkan}};
            devices.front().vulkanIndex = -1;
            const bool       softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            if (lm::compute::available())
                for (const auto& gpu : adapters())
                    if (gpu.kind != lm::hw::GpuKind::software || softwareGpu) devices.push_back(gpu);

            for (const auto& gpu : devices) {
                lm::engine::LoadOptions options;
                options.gpu         = gpu.vulkanIndex;
                options.deviceApi   = gpu.api;
                options.drafter     = true;
                options.packedTrunk = false;
                const auto halves   = loadAsAsked(info, options);
                options.packedTrunk = true;
                const auto bytes    = loadAsAsked(info, options);

                const auto reference = feed(*halves, ids, true);
                const auto packed    = feed(*bytes, ids, true);
                expect(packed.first == reference.first && packed.second == reference.second, "token by token, the same logits and the same proposals");
                halves->reset();
                bytes->reset();
                expect(bytes->forwardMany(ids) == halves->forwardMany(ids), "in one chunk, the same logits");

                if (gpu.vulkanIndex >= 0) {
                    const auto onHalves = halves->description(), onBytes = bytes->description();
                    expect(onBytes["matricesOnDevice"].asInt() == onHalves["matricesOnDevice"].asInt() && onBytes["matricesOnDevice"].asInt() > 0, "the same matrices are on the device");
                    expect(onBytes["matrixBytes"].asInt() < onHalves["matrixBytes"].asInt(), "and they take less of its memory");
                }
            }
        });
    });
}};

const Scenario tinyWholeTrunk{"The matrices of the trunk rounded to whole numbers compute what those numbers compute in BF16", [] {
    given("a synthetic checkpoint whose BF16 weights are such numbers already, so that nothing is lost", [&] {
        then("on every device that has these products, token by token and with the drafter, every logit is the same", [&] {
            const tiny::Checkpoint    checkpoint{tiny::Shape{.coarse = true}};
            const auto                info = checkpoint.info();
            std::vector<std::int32_t> ids;
            for (std::int32_t i = 0; i < 24; ++i) ids.push_back(16 + (i * 37) % 250);
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            bool       some        = false;
            if (lm::compute::available())
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    lm::engine::LoadOptions options;
                    options.gpu        = gpu.vulkanIndex;
                    options.deviceApi  = gpu.api;
                    options.drafter    = true;
                    const auto halves  = loadAsAsked(info, options);
                    options.wholeTrunk = true;
                    const auto whole   = loadAsAsked(info, options);
                    const auto before = halves->description(), after = whole->description();
                    expect(after["matricesOnDevice"].asInt() == before["matricesOnDevice"].asInt(), "the same matrices are on the device");
                    expect(feed(*whole, ids, true) == feed(*halves, ids, true), "token by token, the same logits and the same proposals");
                    // A device without these products keeps BF16. A chunk has its own scenario, "The products of a prompt on a GPU…": the
                    // cooperative matrices add these numbers in another order than those of BF16.
                    some = some || after["matrixBytes"].asInt() < before["matrixBytes"].asInt();
                }
            if (!some) skip("no device with these products");
        });
    });
}};

const Scenario sixBitTrunk{"The trunk on six bits on a GPU", [] {
    given("the small model with weights that whole numbers on six bits hold", [] {
        then("each GPU answers as with a byte per weight, with fewer bytes", [] {
            const tiny::Checkpoint    checkpoint{tiny::Shape{.fewLevels = true}};
            const auto                info = checkpoint.info();
            std::vector<std::int32_t> ids;
            for (std::int32_t i = 0; i < 24; ++i) ids.push_back(16 + (i * 37) % 250);
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            bool       some        = false;
            if (lm::compute::available())
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    lm::engine::LoadOptions options;
                    options.gpu          = gpu.vulkanIndex;
                    options.deviceApi    = gpu.api;
                    options.wholeTrunk   = true;
                    const auto byte      = loadAsAsked(info, options);
                    options.sixBitTrunk = true;
                    const auto six       = loadAsAsked(info, options);
                    const auto before = byte->description(), after = six->description();
                    expect(after["matricesOnDevice"].asInt() == before["matricesOnDevice"].asInt(), "the same matrices are on the device");
                    if (after["matrixBytes"].asInt() >= before["matrixBytes"].asInt()) continue;   // a device without these products
                    some = true;
                    expect(difference(feed(*byte, ids, false).first, feed(*six, ids, false).first) < 2e-3, "the same logits, but for the order of the sums");
                    byte->reset();
                    six->reset();
                    expect(difference(byte->forwardMany(ids), six->forwardMany(ids)) < 2e-3, "and with every token in one pass");
                    expect(after["sixBitTrunk"].asBool(false) && !before["sixBitTrunk"].asBool(true), "the engine says which");
                    expect(before["wholeTrunk"].asBool(false), "and that it rounds them at all");
                    lm::engine::LoadOptions alone = options;
                    alone.gpu = -1;   // the processor has no such product
                    expect(!lm::engine::inUse(alone, *loadAsAsked(info, alone))["wholeTrunk"].asBool(true), "what was asked for and did not happen is not said to be in use");
                    options.sixBitTrunk.reset();
                    const auto chosen = loadAsAsked(info, options);
                    const auto told   = chosen->description();
                    const bool reads  = told["promptProductRows"]["whole6"].asInt() > 0 || gpu.api == lm::compute::Api::cuda;
                    std::printf("%s: six bits when nobody chose: %s\n", gpu.name.c_str(), reads ? "yes" : "no");
                    expect(told["sixBitTrunk"].asBool(!reads) == reads && told["matrixBytes"].asInt() == (reads ? after : before)["matrixBytes"].asInt(), "when nobody chose, only where a prompt is read that way too");
                    expect(lm::engine::inUse(options, *chosen)["sixBitTrunk"].asString() == (reads ? "on" : "off"), "and the settings in use say so");
                    options.wholeTrunk = false;
                    expect(loadAsAsked(info, options)->description()["matrixBytes"].asInt() > before["matrixBytes"].asInt(), "nothing is rounded without wholeTrunk");
                }
            if (!some) skip("no device with these products");
        });
    });
}};
