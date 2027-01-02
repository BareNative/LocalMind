// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2027-01-01
//
// LocalMind — tests
// Role: Reads several conversations in turns, then together, on one engine, and expects of each what it gives alone.
// Thread: main thread | Alloc: heap
// LLM: Include it after the imports (lm.engine, lm.tokenizer) and the using directive of the BDD framework, and every standard header it uses before them (MSVC rejects them later); the turns have to mix tokens read alone, together, taken back and drafted

#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

/// What a conversation gives in one of its turns.
struct Turn {
    std::vector<std::vector<float>> scores;
    std::vector<std::int32_t>       drafted;
    bool                            operator==(const Turn&) const = default;
};

inline constexpr std::size_t turnTokens = 8;

/// Reads the eight tokens of turn number `turn`: one by one, then four together of which two are taken back, then the others.
inline Turn takeTurn(lm::engine::Engine& engine, std::span<const std::int32_t> ids, std::size_t turn) {
    const auto these = ids.subspan(turn * turnTokens, turnTokens);
    Turn       found;
    for (std::size_t t = 0; t < 2; ++t) found.scores.push_back(*engine.forward(these[t], true));
    auto pass = engine.forwardMany(these.subspan(2, 4));
    engine.rollBack(2);
    pass.resize(2);
    found.scores.insert(found.scores.end(), pass.begin(), pass.end());
    found.drafted = engine.draft(these[4]);
    for (std::size_t t = 4; t < turnTokens; ++t) found.scores.push_back(*engine.forward(these[t], true));
    return found;
}

/// Three texts of a whole number of turns.
inline std::vector<std::vector<std::int32_t>> textsFor(const lm::engine::Engine& engine) {
    std::vector<std::vector<std::int32_t>> texts;
    for (const char* const text : {"The library opens at nine and closes at five; a book is lent for three weeks and renewed once, unless a reader waits for it.",
                                   "Rain fell on the harbour all night, and by the morning the boats lay low in the grey water, tied two by two along the wall.",
                                   "def area(width, height): return width * height  # of a rectangle, in the unit of its sides, which have to be the same one"}) {
        texts.push_back(engine.tokenizer().encode(text));
        texts.back().resize(texts.back().size() / turnTokens * turnTokens);
    }
    return texts;
}

inline void conversationsInTurns(lm::engine::Engine& engine) {
    const auto texts   = textsFor(engine);
    const auto turnsOf = [&](std::size_t text) { return texts[text].size() / turnTokens; };
    std::vector<std::vector<Turn>> alone(texts.size());
    for (std::size_t i = 0; i < texts.size(); ++i) {
        engine.reset();
        for (std::size_t turn = 0; turn < turnsOf(i); ++turn) alone[i].push_back(takeTurn(engine, texts[i], turn));
    }
    engine.reset();

    // The first is well on its way when the others come, and the second leaves before the end: its room goes to those that stay.
    std::vector<std::size_t> numbers{0}, turns(texts.size(), 0);
    bool                     same = true;
    const auto               next = [&](std::size_t i) {
        if (turns[i] == turnsOf(i)) return;
        engine.useConversation(numbers[i]);
        same = same && engine.position() == turns[i] * turnTokens && takeTurn(engine, texts[i], turns[i]) == alone[i][turns[i]];
        ++turns[i];
    };
    next(0);
    next(0);
    for (std::size_t i = 1; i < texts.size(); ++i) {
        const auto opened = engine.openConversation();
        expect(opened.has_value() && engine.position() == 2 * turnTokens, "a conversation opens beside the one in use, which stays in use");
        numbers.push_back(opened.value_or(0));
    }
    for (std::size_t i = 0; i < texts.size(); ++i) next(i);
    while (turns[0] + 1 < turnsOf(0)) next(0);   // it needs more room than its first part, and the others hold something already
    for (std::size_t round = 0; round < 4; ++round)
        for (std::size_t i = texts.size(); i-- > 0;) next(i);
    expect(same, "each conversation gets the scores and the drafts it gets alone");

    engine.useConversation(numbers[0]);
    expect(engine.position() == texts[0].size(), "the first is read to its end");
    engine.closeConversation(numbers[1]);
    bool refused = false;
    try {
        engine.useConversation(numbers[1]);
    }
    catch (const std::runtime_error&) {
        refused = true;
    }
    expect(refused, "a conversation that was closed is gone");
    while (turns[2] < turnsOf(2)) next(2);
    expect(same, "and the one that was left half way goes on");

    engine.useConversation(numbers[2]);
    engine.closeConversation(numbers[0]);
    std::size_t opened = 1;
    while (engine.openConversation()) ++opened;
    expect(opened == engine.mostConversations(), "the engine holds as many as it says");
    engine.reset();
    Turn again = takeTurn(engine, texts[0], 0);
    expect(again == alone[0][0], "and one that starts over there reads as in a new engine");
}

/// Passes that carry a few tokens of each conversation, of which some are taken back. Returns how many passes were shared.
inline std::size_t conversationsTogether(lm::engine::Engine& engine, std::size_t most) {
    const auto                                   texts = textsFor(engine);
    std::vector<std::vector<std::vector<float>>> scores(texts.size());
    std::vector<std::vector<std::vector<std::int32_t>>> drafts(texts.size());   // before each token
    for (std::size_t i = 0; i < texts.size(); ++i) {
        engine.reset();
        for (const auto id : texts[i]) {
            drafts[i].push_back(engine.draft(id));
            scores[i].push_back(*engine.forward(id, true));
        }
    }
    engine.reset();
    std::vector<std::size_t> numbers{0}, read(texts.size(), 0);
    while (numbers.size() < texts.size()) numbers.push_back(engine.openConversation().value_or(0));
    bool same = true, drafted = true;
    // Each starts with a few tokens of its own; the one in use changes now and then.
    for (std::size_t i = 0; i < texts.size(); ++i) {
        engine.useConversation(numbers[i]);
        for (std::size_t t = 0; t <= i; ++t) same = same && *engine.forward(texts[i][read[i]], true) == scores[i][read[i]], ++read[i];
    }
    std::mt19937                    random(11);
    std::size_t                     shared = 0;
    std::vector<std::vector<float>> after;
    for (int round = 0; round < 60; ++round) {
        std::vector<lm::engine::Engine::Feeding> feedings;
        std::vector<std::size_t>                 who;
        std::size_t                              room = most;
        const bool                               steady = round < 12;   // a token each, as answers go: the next pass is then known
        const std::size_t                        from   = steady ? 0 : random() % texts.size();
        for (std::size_t k = 0; k < texts.size(); ++k) {
            const std::size_t i = (from + k) % texts.size(), left = texts[i].size() - read[i], count = std::min({left, room, steady ? std::size_t{1} : std::size_t{1} + random() % 3});
            if (count == 0 || (!steady && random() % 6 == 0)) continue;
            room -= count;
            feedings.push_back({numbers[i], std::span(texts[i]).subspan(read[i], count)});
            who.push_back(i);
        }
        if (feedings.empty()) continue;
        if (!engine.forwardTogether(feedings, after)) break;
        ++shared;
        std::size_t at = 0;
        for (std::size_t q = 0; q < feedings.size(); ++q) {
            const std::size_t count = feedings[q].tokens.size(), kept = 1 + random() % count;
            for (std::size_t t = 0; t < count; ++t) same = same && after[at + t] == scores[who[q]][read[who[q]] + t];
            at += count;
            engine.rollBackOf(feedings[q].conversation, kept);
            read[who[q]] += kept;
        }
        if (steady || random() % 4 != 0) continue;
        const std::size_t i = random() % texts.size();
        engine.useConversation(numbers[i]);
        expect(engine.position() == read[i], "a conversation is where its passes left it");
        if (read[i] < texts[i].size()) drafted = drafted && engine.draft(texts[i][read[i]]) == drafts[i][read[i]];
    }
    expect(same, "each conversation gets from a shared pass the scores it gets alone");
    expect(drafted, "and its drafter proposes the same tokens");
    return shared;
}
