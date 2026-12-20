// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Writes GGUF files for the scenarios: what the reader takes, and what it must refuse.
// Thread: any | Alloc: heap
// LLM: The container only: tests/data/gguf/reference.gguf, written by the library of llama.cpp, is what says it is read as published

#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

/// A GGUF file built in memory: metadata first, then tensors, their data aligned on 32 bytes.
class GgufWriter {
public:
    void entry(std::string_view key, std::uint32_t value) { header(key, 4), number(entries, value); }
    void entry(std::string_view key, float value) { header(key, 6), number(entries, value); }
    void entry(std::string_view key, bool value) { header(key, 7), number(entries, static_cast<std::uint8_t>(value)); }
    void entry(std::string_view key, std::string_view value) { header(key, 8), text(entries, value); }
    void entry(std::string_view key, const char* value) { entry(key, std::string_view(value)); }
    /// An entry written by hand: its type code and the bytes of its value.
    void raw(std::string_view key, std::uint32_t type, std::string_view bytes) { header(key, type), entries += bytes; }

    /// `shape` outermost first ({rows, columns}); `bytes` as the type lays them out.
    void tensor(std::string_view name, std::uint32_t type, const std::vector<std::uint64_t>& shape, const void* data, std::size_t bytes) {
        text(table, name);
        number(table, static_cast<std::uint32_t>(shape.size()));
        for (std::size_t d = shape.size(); d > 0; --d) number(table, shape[d - 1]);
        number(table, type);
        number(table, static_cast<std::uint64_t>(payload.size()));
        payload.append(static_cast<const char*>(data), bytes);
        while (payload.size() % 32 != 0) payload += '\0';
        ++tensors;
    }

    std::string file(std::uint32_t version = 3) const {
        std::string out = "GGUF";
        number(out, version);
        number(out, tensors);
        number(out, count);
        out += entries;
        out += table;
        while (out.size() % 32 != 0) out += '\0';
        return out + payload;
    }

    template <class T>
    static void number(std::string& out, T value) {
        char bytes[sizeof value];
        std::memcpy(bytes, &value, sizeof value);
        out.append(bytes, sizeof value);
    }
    static void text(std::string& out, std::string_view value) {
        number(out, static_cast<std::uint64_t>(value.size()));
        out += value;
    }

private:
    void header(std::string_view key, std::uint32_t type) {
        text(entries, key);
        number(entries, type);
        ++count;
    }

    std::string   entries, table, payload;
    std::uint64_t count = 0, tensors = 0;
};
