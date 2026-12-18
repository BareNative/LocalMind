// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Mistral "Tekken" tokeniser (tekken.json): a byte-pair encoder over a Unicode-aware pre-split, with the control tokens of the chat format.
// Thread: any (read-only after construction) | Alloc: heap
// LLM: Written from the file format, no dependency; checked token by token against mistral-common (tests/data/tokenizer_reference.json)

module;
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
export module lm.tokenizer;
import lm.json;
import lm.util;

export namespace lm {

/// A call the assistant makes: `arguments` is the JSON text of the arguments.
struct ToolCall {
    std::string id, name, arguments;
};

struct ChatMessage {
    std::string           role;   // system, user, assistant, tool
    std::string           content;
    std::vector<ToolCall> toolCalls;    // assistant: the calls it made after its text
    std::string           toolCallId;   // tool: the call this is the result of
};

class Tokenizer {
public:
    /// Loads a tekken.json file; throws std::runtime_error when it cannot be read.
    explicit Tokenizer(const std::string& path);

    /// Plain text to token ids (no control token added).
    std::vector<std::int32_t> encode(std::string_view text) const;
    /// Token ids to bytes (UTF-8, possibly cut in the middle of a character when `ids` stops there).
    /// Control tokens are skipped unless `withControl`.
    std::string decode(const std::vector<std::int32_t>& ids, bool withControl = false) const;
    std::string piece(std::int32_t id, bool withControl = false) const;

    /// A conversation in the instruct format of the tokeniser version (v15: model settings before the first user
    /// message, `[SYSTEM_PROMPT]`, `[INST]`), ready for the model to continue as the assistant.
    /// `reasoningEffort`: low, high or max; empty for the default of the model.
    /// `tools`: the functions the model may call, an array of {type: "function", function: {name, description, parameters}}
    /// (null: none); they are written as the model settings are, before the first user message.
    std::vector<std::int32_t> encodeChat(const std::vector<ChatMessage>& messages, const std::string& reasoningEffort = {}, const Json& tools = {}) const;

    std::int32_t control(std::string_view name) const;   // id of "[INST]", "</s>", ...; -1 when absent
    std::int32_t bos() const { return bosId; }
    std::int32_t eos() const { return eosId; }
    std::size_t  vocabularySize() const { return specials.size() + tokens.size(); }
    const std::string& version() const { return versionName; }
    const std::string& defaultReasoningEffort() const { return defaultEffort; }

private:
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    std::vector<std::string>                                             specials;   // id = index
    std::vector<std::string>                                             tokens;     // id = index + specials.size()
    std::unordered_map<std::string, std::uint32_t, Hash, std::equal_to<>> ranks;     // bytes -> rank
    std::string                                                          versionName, defaultEffort;
    std::int32_t                                                         bosId = 1, eosId = 2;

    void encodePiece(std::string_view piece, std::vector<std::int32_t>& out) const;
};

/// Splits text as the Tekken pattern does; exposed for the tests. Each piece is a view into `text`.
std::vector<std::string_view> tekkenSplit(std::string_view text);

}   // namespace lm

// --- Implementation --------------------------------------------------------------------------------------------------

// Not an unnamed namespace: GCC 16 refuses an unnamed namespace in a module interface unit whose entities are reachable from it.
namespace lm::tokenizerDetail {

struct CategoryRange {
    std::uint32_t first, last;
    std::uint8_t  category;
};
constexpr CategoryRange categoryRanges[] = {
#include "UnicodeCategories.inc"
};

enum Category : std::uint8_t { other = 0, Lu = 1, Ll = 2, Lt = 3, Lm = 4, Lo = 5, mark = 6, number = 7 };

Category categoryOf(std::uint32_t cp) {
    if (cp < 0x80) {
        if (cp >= 'a' && cp <= 'z') return Ll;
        if (cp >= 'A' && cp <= 'Z') return Lu;
        if (cp >= '0' && cp <= '9') return number;
        return other;
    }
    const auto* end   = std::end(categoryRanges);
    const auto* found = std::upper_bound(std::begin(categoryRanges), end, cp, [](std::uint32_t value, const CategoryRange& r) { return value < r.first; });
    if (found == std::begin(categoryRanges)) return other;
    --found;
    return cp <= found->last ? static_cast<Category>(found->category) : other;
}

bool isSpace(std::uint32_t cp) {   // Unicode White_Space
    return (cp >= 0x9 && cp <= 0xD) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

/// One decoded character of the input: its code point, class and byte span.
struct Char {
    std::uint32_t cp;
    std::uint32_t offset;
    Category      category;
    bool          space;
    bool isLetter() const { return category >= Lu && category <= Lo; }
    bool isNumber() const { return category == number; }
    bool isNewline() const { return cp == '\r' || cp == '\n'; }
    bool upperLike() const { return category == Lu || category == Lt || category == Lm || category == Lo || category == mark; }   // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    bool lowerLike() const { return category == Ll || category == Lm || category == Lo || category == mark; }                      // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    bool prefix() const { return !isNewline() && !isLetter() && !isNumber(); }                                                     // [^\r\n\p{L}\p{N}]
    bool symbol() const { return !space && !isLetter() && !isNumber(); }                                                           // [^\s\p{L}\p{N}]
};

std::vector<Char> decodeUtf8(std::string_view text) {
    std::vector<Char> chars;
    chars.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        const auto    b0     = static_cast<unsigned char>(text[i]);
        std::uint32_t cp     = b0;
        std::size_t   length = 1;
        if (b0 >= 0xF0 && i + 3 < text.size()) cp = (b0 & 0x07U) << 18 | (text[i + 1] & 0x3FU) << 12 | (text[i + 2] & 0x3FU) << 6 | (text[i + 3] & 0x3FU), length = 4;
        else if (b0 >= 0xE0 && b0 < 0xF0 && i + 2 < text.size()) cp = (b0 & 0x0FU) << 12 | (text[i + 1] & 0x3FU) << 6 | (text[i + 2] & 0x3FU), length = 3;
        else if (b0 >= 0xC0 && b0 < 0xE0 && i + 1 < text.size()) cp = (b0 & 0x1FU) << 6 | (text[i + 1] & 0x3FU), length = 2;
        else if (b0 >= 0x80) cp = 0xFFFD;   // stray byte: kept as one piece of its own class
        chars.push_back({cp, static_cast<std::uint32_t>(i), cp == 0xFFFD ? other : categoryOf(cp), isSpace(cp)});
        i += length;
    }
    return chars;
}

/// Length (in characters) of the match of the Tekken pattern at `at`: the first alternative that matches, as a
/// backtracking regex engine decides it.
///
///   1  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
///   2  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
///   3  \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
///   4  \p{N}{1,2}
///   5   ?[^\s\p{L}\p{N}]+[\r\n/]*
///   6  \s*[\r\n]+
///   7  \s+(?!\S)
///   8  \s+
std::size_t matchAt(const std::vector<Char>& c, std::size_t at) {
    const std::size_t n = c.size();
    // 1 and 2: a word, with an optional leading symbol or space. The optional prefix is tried first, then without.
    for (int alternative = 1; alternative <= 2; ++alternative) {
        for (int withPrefix = 1; withPrefix >= 0; --withPrefix) {
            std::size_t start = at;
            if (withPrefix) {
                if (!c[at].prefix()) continue;
                start = at + 1;
            }
            std::size_t upperEnd = start;
            while (upperEnd < n && c[upperEnd].upperLike()) ++upperEnd;
            if (alternative == 1) {
                // The greedy upper-like run gives characters back until a lower-like run of at least one follows.
                for (std::size_t split = upperEnd + 1; split-- > start;) {
                    std::size_t end = split;
                    while (end < n && c[end].lowerLike()) ++end;
                    if (end > split) return end - at;
                }
            }
            else if (upperEnd > start) {
                std::size_t end = upperEnd;
                while (end < n && c[end].lowerLike()) ++end;
                return end - at;
            }
        }
    }
    if (c[at].isNumber()) {
        std::size_t digits = 0;
        while (at + digits < n && c[at + digits].isNumber()) ++digits;
        // 3: groups of three counted from the end of the number; 4: otherwise at most two digits.
        for (std::size_t take = std::min<std::size_t>(3, digits); take >= 1; --take)
            if ((digits - take) % 3 == 0) return take;
        return std::min<std::size_t>(2, digits);
    }
    {   // 5: symbols, with an optional leading space and trailing newlines or slashes
        for (int withSpace = 1; withSpace >= 0; --withSpace) {
            std::size_t start = at;
            if (withSpace) {
                if (c[at].cp != ' ') continue;
                start = at + 1;
            }
            std::size_t end = start;
            while (end < n && c[end].symbol()) ++end;
            if (end == start) continue;
            while (end < n && (c[end].isNewline() || c[end].cp == '/')) ++end;
            return end - at;
        }
    }
    if (c[at].space) {
        std::size_t run = at;
        while (run < n && c[run].space) ++run;
        // 6: whitespace up to its last newline
        for (std::size_t i = run; i-- > at;)
            if (c[i].isNewline()) return i + 1 - at;
        // 7: whitespace not followed by a visible character: all of it at the end of the text, else all but one
        if (run == n) return run - at;
        if (run - at >= 2) return run - at - 1;
        return run - at;   // 8
    }
    return 1;
}

std::string base64Decode(std::string_view in) {
    std::string   out;
    std::uint32_t buffer = 0;
    int           bits   = 0;
    for (const char ch : in) {
        int v;
        if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
        else if (ch == '+') v = 62;
        else if (ch == '/') v = 63;
        else continue;
        buffer = buffer << 6 | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += static_cast<char>(buffer >> bits & 0xFF);
        }
    }
    return out;
}

}   // namespace lm::tokenizerDetail

namespace lm {

using namespace tokenizerDetail;

std::vector<std::string_view> tekkenSplit(std::string_view text) {
    const auto                    chars = decodeUtf8(text);
    std::vector<std::string_view> pieces;
    for (std::size_t at = 0; at < chars.size();) {
        const std::size_t length = matchAt(chars, at);
        const std::size_t begin  = chars[at].offset;
        const std::size_t end    = at + length < chars.size() ? chars[at + length].offset : text.size();
        pieces.push_back(text.substr(begin, end - begin));
        at += length;
    }
    return pieces;
}

Tokenizer::Tokenizer(const std::string& path) {
    const auto text = util::readFile(path);
    if (!text) throw std::runtime_error("cannot read " + path);
    const Json document = Json::parse(*text);
    versionName         = document["config"]["version"].asString();
    defaultEffort       = document["model_settings_builder"]["reasoning_effort"]["default"].asString();
    const auto specialCount = static_cast<std::size_t>(document["config"]["default_num_special_tokens"].asInt(0));
    specials.assign(specialCount, {});
    for (const auto& s : document["special_tokens"].items()) {
        const auto rank = static_cast<std::size_t>(s["rank"].asInt());
        if (rank >= specials.size()) specials.resize(rank + 1);
        specials[rank] = s["token_str"].asString();
    }
    const auto  vocabularySize = static_cast<std::size_t>(document["config"]["default_vocab_size"].asInt(0));
    const auto& vocabulary     = document["vocab"].items();
    const auto  keep           = vocabularySize > specials.size() ? std::min(vocabulary.size(), vocabularySize - specials.size()) : vocabulary.size();
    tokens.reserve(keep);
    ranks.reserve(keep * 2);
    for (std::size_t i = 0; i < keep; ++i) {
        tokens.push_back(base64Decode(vocabulary[i]["token_bytes"].str()));
        ranks.emplace(tokens.back(), static_cast<std::uint32_t>(i));
    }
    if (tokens.empty()) throw std::runtime_error("empty vocabulary in " + path);
    bosId = control("<s>");
    eosId = control("</s>");
}

std::int32_t Tokenizer::control(std::string_view name) const {
    for (std::size_t i = 0; i < specials.size(); ++i)
        if (specials[i] == name) return static_cast<std::int32_t>(i);
    return -1;
}

void Tokenizer::encodePiece(std::string_view piece, std::vector<std::int32_t>& out) const {
    const auto offset = static_cast<std::int32_t>(specials.size());
    if (const auto whole = ranks.find(piece); whole != ranks.end()) {
        out.push_back(static_cast<std::int32_t>(whole->second) + offset);
        return;
    }
    // Byte-pair merging: start from single bytes, merge the adjacent pair of lowest rank until none is a token.
    struct Part {
        std::uint32_t begin, end;
    };
    std::vector<Part> parts(piece.size());
    for (std::uint32_t i = 0; i < piece.size(); ++i) parts[i] = {i, i + 1};
    constexpr std::uint32_t none = UINT32_MAX;
    const auto              pairRank = [&](std::size_t i) {
        const auto found = ranks.find(piece.substr(parts[i].begin, parts[i + 1].end - parts[i].begin));
        return found == ranks.end() ? none : found->second;
    };
    std::vector<std::uint32_t> pairs(parts.size() > 1 ? parts.size() - 1 : 0);
    for (std::size_t i = 0; i + 1 < parts.size(); ++i) pairs[i] = pairRank(i);
    while (!pairs.empty()) {
        const auto best = std::min_element(pairs.begin(), pairs.end());
        if (*best == none) break;
        const auto i = static_cast<std::size_t>(best - pairs.begin());
        parts[i].end = parts[i + 1].end;
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(i) + 1);
        pairs.erase(pairs.begin() + static_cast<std::ptrdiff_t>(i));
        if (i < pairs.size()) pairs[i] = pairRank(i);
        if (i > 0) pairs[i - 1] = pairRank(i - 1);
    }
    for (const auto& part : parts) {
        const auto found = ranks.find(piece.substr(part.begin, part.end - part.begin));
        if (found == ranks.end()) throw std::runtime_error("tokeniser: byte missing from the vocabulary");
        out.push_back(static_cast<std::int32_t>(found->second) + offset);
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<std::int32_t> ids;
    for (const auto piece : tekkenSplit(text)) encodePiece(piece, ids);
    return ids;
}

std::string Tokenizer::piece(std::int32_t id, bool withControl) const {
    if (id < 0) return {};
    const auto index = static_cast<std::size_t>(id);
    if (index < specials.size()) return withControl ? specials[index] : std::string{};
    return index - specials.size() < tokens.size() ? tokens[index - specials.size()] : std::string{};
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids, bool withControl) const {
    std::string out;
    for (const auto id : ids) out += piece(id, withControl);
    return out;
}

std::vector<std::int32_t> Tokenizer::encodeChat(const std::vector<ChatMessage>& messages, const std::string& reasoningEffort, const Json& tools) const {
    std::vector<std::int32_t> ids{bosId};
    const auto                append = [&](std::string_view text) {
        const auto encoded = encode(text);
        ids.insert(ids.end(), encoded.begin(), encoded.end());
    };
    const auto need = [&](std::string_view name) {
        const auto id = control(name);
        if (id < 0) throw std::runtime_error("tokeniser without the control token " + std::string(name));
        return id;
    };
    const bool settings = control("[MODEL_SETTINGS]") >= 0 && !defaultEffort.empty();   // v15 and later
    bool       firstUser = true;
    // The results of parallel calls are written in the order of the calls, whichever order they came back in (as mistral-common
    // does): the format does not carry the id of the call a result answers.
    std::vector<const ChatMessage*> ordered;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        ordered.push_back(&messages[i]);
        if (messages[i].role != "assistant" || messages[i].toolCalls.empty()) continue;
        std::size_t end = i + 1;
        while (end < messages.size() && messages[end].role == "tool") ++end;
        std::vector<const ChatMessage*> results;
        for (std::size_t r = i + 1; r < end; ++r) results.push_back(&messages[r]);
        const auto position = [&](const ChatMessage* result) {
            for (std::size_t c = 0; c < messages[i].toolCalls.size(); ++c)
                if (messages[i].toolCalls[c].id == result->toolCallId) return c;
            return messages[i].toolCalls.size();   // not a call of this message: after the others
        };
        std::stable_sort(results.begin(), results.end(), [&](const ChatMessage* l, const ChatMessage* r) { return position(l) < position(r); });
        ordered.insert(ordered.end(), results.begin(), results.end());
        i = end - 1;
    }
    for (const auto* current : ordered) {
        const auto& message = *current;
        if (message.role == "system") {
            ids.push_back(need("[SYSTEM_PROMPT]"));
            append(message.content);
            ids.push_back(need("[/SYSTEM_PROMPT]"));
        }
        else if (message.role == "user") {
            if (firstUser && !tools.items().empty()) {
                ids.push_back(need("[AVAILABLE_TOOLS]"));
                append(tools.dumpSpaced());
                ids.push_back(need("[/AVAILABLE_TOOLS]"));
            }
            if (firstUser && settings) {
                // The settings are the JSON text json.dumps() writes: one space after the colon.
                ids.push_back(need("[MODEL_SETTINGS]"));
                append("{\"reasoning_effort\": \"" + (reasoningEffort.empty() ? defaultEffort : reasoningEffort) + "\"}");
                ids.push_back(need("[/MODEL_SETTINGS]"));
            }
            firstUser = false;
            ids.push_back(need("[INST]"));
            append(message.content);
            ids.push_back(need("[/INST]"));
        }
        else if (message.role == "assistant") {
            append(message.content);
            for (const auto& call : message.toolCalls) {   // [TOOL_CALLS]name[ARGS]{arguments}, one block per call
                ids.push_back(need("[TOOL_CALLS]"));
                append(call.name);
                ids.push_back(need("[ARGS]"));
                append(call.arguments);
            }
            ids.push_back(eosId);
        }
        else if (message.role == "tool") {
            ids.push_back(need("[TOOL_RESULTS]"));
            append(message.content);
            ids.push_back(need("[/TOOL_RESULTS]"));
        }
        else
            throw std::runtime_error("unknown role: " + message.role);
    }
    return ids;
}

}   // namespace lm
