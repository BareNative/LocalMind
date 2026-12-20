// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: The GGUF container: a file written by the library of llama.cpp, and the headers that must be refused.
// Thread: single | Alloc: heap
// LLM: tests/data/gguf/reference.gguf is written by tools/gen_gguf_reference.py

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "GgufWriter.hpp"
#include "Support.hpp"

import lm.gguf;
import lm.json;
import lm.util;

using namespace webfront::bdd;

namespace {

std::string referenceFile() {
    const auto file = lm::util::readFile(std::string(LOCALMIND_TEST_DATA) + "/gguf/reference.gguf");
    expect(file.has_value(), "the reference file is read");
    return *file;
}

/// Whether the reader refuses the file, rather than accepting it or asking for more.
bool refused(const std::string& file) {
    try {
        (void)lm::gguf::parseHeader(file);
    }
    catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

}   // namespace

const Scenario ggufReference{"A GGUF file written by the library of llama.cpp is read", [] {
    given("a file with metadata of every kind and tensors of the three quantised types", [] {});
    then("the metadata and the tensor table are those that were written", [] {
        const std::string file   = referenceFile();
        const auto        header = lm::gguf::parseHeader(file);
        expect(header.has_value(), "the header is whole");
        const auto& m = header->metadata;
        expect(header->version == 3, "version");
        expect(m["general.architecture"].asString() == "llama" && m["llama.block_count"].asInt() == 2, "a string and an integer");
        expect(m["test.flag"].asBool() && m["test.negative"].asInt() == -5, "a boolean and a negative integer");
        expect(m["llama.attention.layer_norm_rms_epsilon"].asNumber() == static_cast<double>(1e-5F), "a float");
        expect(m["test.list"].items().size() == 3 && m["test.list"].items()[2].asInt() == 4, "an array");
        expect(m["test.nested"].items().size() == 2 && m["test.nested"].items()[0].items()[1].asInt() == 2, "an array of arrays");
        expect(!m.contains("tokenizer.ggml.tokens"), "the tokeniser of the file is not kept");

        expect(header->tensors.size() == 7, "tensors");
        const auto& norm = header->tensors.front();
        expect(norm.name == "norm" && norm.type == lm::gguf::Type::f32 && norm.shape == std::vector<std::uint64_t>{8} && norm.size == 32, "a vector");
        const auto& q4 = header->tensors[5];
        expect(q4.name == "q4_k" && q4.type == lm::gguf::Type::q4_k && q4.shape == std::vector<std::uint64_t>{3, 512}, "rows then columns");
        expect(q4.size == 3 * 2 * 144, "six blocks of 256 weights");
        expect(header->tensors[1].size == 3 * 16 * 34 && header->tensors[3].size == 3 * 2 * 210, "the blocks of Q8_0 and Q6_K");
        for (const auto& t : header->tensors) expect(t.offset % 32 == 0 && t.offset >= header->dataOffset && t.offset + t.size <= file.size(), "the data lie in the file");
        float values[2];
        std::memcpy(values, file.data() + norm.offset + 4, sizeof values);
        expect(values[0] == 0.25F && values[1] == 0.5F, "the data are where the table says");
    });
}};

const Scenario ggufPartial{"A GGUF header that stops early asks for more of the file", [] {
    given("every beginning of a file", [] {});
    then("none is read or refused until the header is whole", [] {
        const std::string file   = referenceFile();
        const auto        header = lm::gguf::parseHeader(file);
        std::size_t       first  = 0;
        while (first <= file.size() && !lm::gguf::parseHeader(std::string_view(file).substr(0, first))) ++first;
        expect(first <= header->dataOffset && header->dataOffset - first < 32, "what is missing is only the padding before the data");
    });
}};

const Scenario ggufRefusals{"A GGUF header that contradicts itself is refused", [] {
    given("files that are not GGUF files LocalMind can trust", [] {});
    then("each is refused", [] {
        expect(refused("PK\x03\x04 not a model"), "another format");
        GgufWriter plain;
        plain.entry("general.architecture", "llama");
        expect(!refused(plain.file()) && !refused(plain.file(2)), "versions 2 and 3 are read");
        expect(refused(plain.file(1)), "version 1");
        expect(refused(plain.file(0x03000000)), "a big-endian file");

        GgufWriter alignment;
        alignment.entry("general.alignment", std::uint32_t{48});
        expect(refused(alignment.file()), "an alignment that is not a power of two");

        GgufWriter twice;
        twice.entry("a", true);
        twice.entry("a", false);
        expect(refused(twice.file()), "a key given twice");

        GgufWriter unknown;
        unknown.raw("a", 13, "");
        expect(refused(unknown.file()), "a metadata type that does not exist");

        std::string emptyOfUnknown;
        GgufWriter::number(emptyOfUnknown, std::uint32_t{99});
        GgufWriter::number(emptyOfUnknown, std::uint64_t{0});
        GgufWriter empty;
        empty.raw("a", 9, emptyOfUnknown);
        expect(refused(empty.file()), "an empty array of a type that does not exist");

        GgufWriter wide;   // fields that are small, together beyond the limit of a header
        std::string kilobyte(1 << 10, 'x');
        for (std::uint32_t i = 0; i < (1U << 18) + 16; ++i) wide.entry("k" + std::to_string(i), kilobyte);
        expect(refused(wide.file()), "a header past 256 MiB made of small fields");

        std::string deep;
        for (int i = 0; i < 8; ++i) GgufWriter::number(deep, std::uint32_t{9}), GgufWriter::number(deep, std::uint64_t{1});
        GgufWriter nested;
        nested.raw("a", 9, deep);
        expect(refused(nested.file()), "arrays nested without end");

        std::string huge;
        GgufWriter::number(huge, std::uint64_t{1} << 60);
        GgufWriter text;
        text.raw("a", 8, huge);
        expect(refused(text.file()), "a string longer than any header");

        const auto many = [&](const char* key) {
            std::string array;
            GgufWriter::number(array, std::uint32_t{0});                  // of bytes
            GgufWriter::number(array, std::uint64_t{(1U << 20) + 1});    // more of them than are kept
            array.append((1U << 20) + 1, '\0');
            GgufWriter writer;
            writer.raw(key, 9, array);
            return writer.file();
        };
        expect(refused(many("a")) && !refused(many("tokenizer.a")), "an array too large to keep, which the tokeniser's may be");

        const std::vector<char> data(1024);
        const auto tensor = [&](std::uint32_t type, const std::vector<std::uint64_t>& shape) {
            GgufWriter writer;
            writer.tensor("t", type, shape, data.data(), data.size());
            return writer.file();
        };
        expect(!refused(tensor(12, {2, 256})), "a tensor of whole blocks");
        expect(refused(tensor(12, {2, 128})), "rows that are not whole blocks");
        expect(refused(tensor(0, {0, 4})), "an empty tensor");
        expect(refused(tensor(0, {std::uint64_t{1} << 32, std::uint64_t{1} << 32})), "a shape that overflows");
        expect(refused(tensor(0, {1, 1, 1, 1, 1})), "five dimensions");

        GgufWriter same;
        same.tensor("t", 0, {4}, data.data(), 16);
        same.tensor("t", 0, {4}, data.data(), 16);
        expect(refused(same.file()), "a tensor given twice");

        GgufWriter pair;
        pair.tensor("a", 0, {16}, data.data(), 64);
        pair.tensor("b", 0, {16}, data.data(), 64);
        std::string overlapping = pair.file();
        // The offset of "b" is the last field of the table: move it back into "a".
        const std::size_t offsetOfB = overlapping.find(std::string("\1\0\0\0\0\0\0\0b", 9)) + 9 + 4 + 8 + 4;
        std::uint64_t     moved     = 32;
        std::memcpy(overlapping.data() + offsetOfB, &moved, sizeof moved);
        expect(!refused(pair.file()) && refused(overlapping), "tensors that share bytes");

        const auto other = lm::gguf::parseHeader(tensor(2, {2, 128}));
        expect(other && other->tensors.front().size == 0 && lm::gguf::typeName(other->tensors.front().type) == "Q4_0", "a type that is not read is named, without a size");
    });
}};
