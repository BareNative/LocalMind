// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Minimal JSON value, parser and writer (params.json, safetensors headers, Hugging Face API, interface).
// Thread: thread-safe (a value type, no shared state) | Alloc: heap
// LLM: No dependency: keep the number formatting stable, the tests and the API compare the text

module;
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
export module lm.json;

export namespace lm {

class Json {
public:
    using Array  = std::vector<Json>;
    using Object = std::vector<std::pair<std::string, Json>>;   // insertion order is kept

    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool b) : value(b) {}
    Json(double d) : value(d) {}
    Json(int i) : value(static_cast<double>(i)) {}
    Json(unsigned i) : value(static_cast<double>(i)) {}
    Json(long i) : value(static_cast<double>(i)) {}
    Json(unsigned long i) : value(static_cast<double>(i)) {}
    Json(long long i) : value(static_cast<double>(i)) {}
    Json(unsigned long long i) : value(static_cast<double>(i)) {}
    Json(const char* s) : value(std::string(s)) {}
    Json(std::string s) : value(std::move(s)) {}
    Json(std::string_view s) : value(std::string(s)) {}
    Json(Array a) : value(std::move(a)) {}
    Json(Object o) : value(std::move(o)) {}

    static Json object() { return Json(Object{}); }
    static Json array() { return Json(Array{}); }

    bool isNull() const { return std::holds_alternative<std::monostate>(value); }
    bool isBool() const { return std::holds_alternative<bool>(value); }
    bool isNumber() const { return std::holds_alternative<double>(value); }
    bool isString() const { return std::holds_alternative<std::string>(value); }
    bool isArray() const { return std::holds_alternative<Array>(value); }
    bool isObject() const { return std::holds_alternative<Object>(value); }

    bool               asBool(bool fallback = false) const { return isBool() ? std::get<bool>(value) : fallback; }
    double             asNumber(double fallback = 0) const { return isNumber() ? std::get<double>(value) : fallback; }
    std::int64_t       asInt(std::int64_t fallback = 0) const { return isNumber() ? static_cast<std::int64_t>(std::get<double>(value)) : fallback; }
    std::string        asString(std::string fallback = {}) const { return isString() ? std::get<std::string>(value) : fallback; }
    const std::string& str() const { return std::get<std::string>(value); }
    const Array&       items() const {
        static const Array empty;
        return isArray() ? std::get<Array>(value) : empty;
    }
    const Object& members() const {
        static const Object empty;
        return isObject() ? std::get<Object>(value) : empty;
    }

    /// Member of an object; a null value when absent or when this is not an object.
    const Json& operator[](std::string_view key) const {
        static const Json null;
        if (!isObject()) return null;
        for (const auto& [k, v] : std::get<Object>(value))
            if (k == key) return v;
        return null;
    }
    bool contains(std::string_view key) const {
        if (!isObject()) return false;
        for (const auto& [k, v] : std::get<Object>(value))
            if (k == key) return true;
        return false;
    }
    /// Sets (or replaces) a member; turns a null value into an object.
    Json& set(std::string key, Json v) {
        if (!isObject()) value = Object{};
        auto& object = std::get<Object>(value);
        for (auto& [k, existing] : object)
            if (k == key) {
                existing = std::move(v);
                return *this;
            }
        object.emplace_back(std::move(key), std::move(v));
        return *this;
    }
    /// Appends to an array; turns a null value into an array.
    Json& push(Json v) {
        if (!isArray()) value = Array{};
        std::get<Array>(value).push_back(std::move(v));
        return *this;
    }
    std::size_t size() const { return isArray() ? std::get<Array>(value).size() : isObject() ? std::get<Object>(value).size() : 0; }

    std::string dump() const {
        std::string out;
        write(out, false);
        return out;
    }
    /// The text Python's json.dumps(ensure_ascii=False) writes: a space after each comma and colon. Mistral's chat format
    /// puts such text in the prompt (tools, model settings), and the model was trained on it.
    std::string dumpSpaced() const {
        std::string out;
        write(out, true);
        return out;
    }

    /// Parses a document; throws std::runtime_error with the byte offset on malformed input.
    static Json parse(std::string_view text) {
        Parser parser{text, 0};
        parser.skip();
        Json result = parser.value(0);
        parser.skip();
        if (parser.pos != text.size()) parser.fail("trailing characters");
        return result;
    }

private:
    std::variant<std::monostate, bool, double, std::string, Array, Object> value;

    static void writeString(std::string& out, std::string_view s) {
        out += '"';
        for (const char c : s) {
            switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof buffer, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += buffer;
                }
                else
                    out += c;
            }
        }
        out += '"';
    }

    void write(std::string& out, bool spaced) const {
        if (isNull()) out += "null";
        else if (isBool()) out += std::get<bool>(value) ? "true" : "false";
        else if (isNumber()) {
            const double d = std::get<double>(value);
            if (!std::isfinite(d)) out += "null";
            else if (d == std::floor(d) && std::fabs(d) < 9.0e15) out += std::to_string(static_cast<long long>(d));
            else {
                char buffer[32];
                const auto result = std::to_chars(buffer, buffer + sizeof buffer, d);
                out.append(buffer, result.ptr);
            }
        }
        else if (isString()) writeString(out, std::get<std::string>(value));
        else if (isArray()) {
            out += '[';
            bool first = true;
            for (const auto& item : std::get<Array>(value)) {
                if (!first) out += spaced ? ", " : ",";
                first = false;
                item.write(out, spaced);
            }
            out += ']';
        }
        else {
            out += '{';
            bool first = true;
            for (const auto& [k, v] : std::get<Object>(value)) {
                if (!first) out += spaced ? ", " : ",";
                first = false;
                writeString(out, k);
                out += spaced ? ": " : ":";
                v.write(out, spaced);
            }
            out += '}';
        }
    }

    struct Parser {
        std::string_view text;
        std::size_t      pos;

        [[noreturn]] void fail(const char* what) const { throw std::runtime_error(std::string("JSON: ") + what + " at offset " + std::to_string(pos)); }
        void skip() {
            while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\n' || text[pos] == '\t' || text[pos] == '\r')) ++pos;
        }
        bool consume(std::string_view literal) {
            if (text.substr(pos, literal.size()) != literal) return false;
            pos += literal.size();
            return true;
        }
        static void appendUtf8(std::string& out, unsigned cp) {
            if (cp < 0x80) out += static_cast<char>(cp);
            else if (cp < 0x800) {
                out += static_cast<char>(0xC0 | (cp >> 6));
                out += static_cast<char>(0x80 | (cp & 0x3F));
            }
            else if (cp < 0x10000) {
                out += static_cast<char>(0xE0 | (cp >> 12));
                out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                out += static_cast<char>(0x80 | (cp & 0x3F));
            }
            else {
                out += static_cast<char>(0xF0 | (cp >> 18));
                out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                out += static_cast<char>(0x80 | (cp & 0x3F));
            }
        }
        unsigned hex4() {
            if (pos + 4 > text.size()) fail("truncated \\u escape");
            unsigned cp = 0;
            const auto result = std::from_chars(text.data() + pos, text.data() + pos + 4, cp, 16);
            if (result.ptr != text.data() + pos + 4) fail("bad \\u escape");
            pos += 4;
            return cp;
        }
        std::string string() {
            ++pos;   // opening quote
            std::string out;
            while (true) {
                const std::size_t run = text.find_first_of("\"\\", pos);
                if (run == std::string_view::npos) fail("unterminated string");
                out.append(text.substr(pos, run - pos));
                pos = run;
                if (text[pos++] == '"') return out;
                if (pos >= text.size()) fail("unterminated escape");
                switch (const char e = text[pos++]) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && consume("\\u")) {
                        const unsigned low = hex4();
                        cp                 = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default: out += e;
                }
            }
        }
        Json value(int depth) {
            if (depth > 256) fail("nesting too deep");
            if (pos >= text.size()) fail("unexpected end");
            const char c = text[pos];
            if (c == '{') {
                ++pos;
                Object object;
                skip();
                if (pos < text.size() && text[pos] == '}') {
                    ++pos;
                    return Json(std::move(object));
                }
                while (true) {
                    skip();
                    if (pos >= text.size() || text[pos] != '"') fail("expected a member name");
                    std::string key = string();
                    skip();
                    if (pos >= text.size() || text[pos] != ':') fail("expected ':'");
                    ++pos;
                    skip();
                    object.emplace_back(std::move(key), value(depth + 1));
                    skip();
                    if (pos < text.size() && text[pos] == ',') {
                        ++pos;
                        continue;
                    }
                    if (pos < text.size() && text[pos] == '}') {
                        ++pos;
                        return Json(std::move(object));
                    }
                    fail("expected ',' or '}'");
                }
            }
            if (c == '[') {
                ++pos;
                Array array;
                skip();
                if (pos < text.size() && text[pos] == ']') {
                    ++pos;
                    return Json(std::move(array));
                }
                while (true) {
                    skip();
                    array.push_back(value(depth + 1));
                    skip();
                    if (pos < text.size() && text[pos] == ',') {
                        ++pos;
                        continue;
                    }
                    if (pos < text.size() && text[pos] == ']') {
                        ++pos;
                        return Json(std::move(array));
                    }
                    fail("expected ',' or ']'");
                }
            }
            if (c == '"') return Json(string());
            if (consume("true")) return Json(true);
            if (consume("false")) return Json(false);
            if (consume("null")) return Json();
            double     number = 0;
            const auto result = std::from_chars(text.data() + pos, text.data() + text.size(), number);
            if (result.ec != std::errc{}) fail("unexpected character");
            pos = static_cast<std::size_t>(result.ptr - text.data());
            return Json(number);
        }
    };
};

}   // namespace lm
