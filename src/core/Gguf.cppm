// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: The GGUF container: its metadata and the table of its tensors, read from the first bytes of a file (docs/adr/0019).
// Thread: any (values and pure functions) | Alloc: heap
// LLM: The header is untrusted input: every length, count and size is checked before use. The metadata of the tokeniser is skipped, the tokeniser is
//      read from the files of the original repository

module;
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
export module lm.gguf;
import lm.json;

export namespace lm::gguf {

/// The tensor types of ggml LocalMind reads. A file may hold others: they keep their code, without a size.
enum class Type : std::uint32_t { f32 = 0, f16 = 1, q8_0 = 8, q4_k = 12, q6_k = 14, bf16 = 30 };

/// Weights of one block and the bytes it takes: a row of a tensor is a whole number of blocks.
struct BlockShape {
    std::uint32_t weights = 0, bytes = 0;
};
/// {0, 0} for a type LocalMind does not read.
BlockShape blockOf(Type type);
/// "Q4_K", "F32", ... or "type 17" for a type without a name here.
std::string typeName(Type type);

struct Tensor {
    std::string                name;
    Type                       type = Type::f32;
    std::vector<std::uint64_t> shape;        // outermost first: {rows, columns} for a matrix
    std::uint64_t              offset = 0;   // from the start of the file
    std::uint64_t              size   = 0;   // bytes; 0 for a type without a block shape
};

struct Header {
    std::uint32_t       version = 0;
    Json                metadata = Json::object();   // without the keys of the tokeniser
    std::vector<Tensor> tensors;
    std::uint64_t       dataOffset = 0;   // where the first tensor starts
};

/// Whether the file starts as a GGUF file does.
bool isGguf(std::string_view data);
/// Reads the header. Nothing when `data` stops before its end: call again with more of the file. Throws std::runtime_error
/// for a file that is not a little-endian GGUF of version 2 or 3, or whose header contradicts itself.
std::optional<Header> parseHeader(std::string_view data);

}   // namespace lm::gguf

namespace lm::gguf {

// Not an unnamed namespace: GCC 16 refuses one in a module interface unit whose entities are reachable from it.
namespace detail {
    /// The header stops here: not an error while the file is being fetched.
    struct Truncated {};

    // Far beyond any published file: what exceeds it is not a header to be waited for.
    constexpr std::uint64_t maxHeaderBytes = std::uint64_t{256} << 20;
    constexpr std::uint64_t maxTensors     = std::uint64_t{1} << 20;
    constexpr std::uint64_t maxEntries     = std::uint64_t{1} << 16;
    constexpr std::uint32_t maxArrayDepth  = 4;
    // Elements of the arrays that are kept, all together: each takes far more memory than in the file.
    constexpr std::uint64_t maxKeptElements = std::uint64_t{1} << 20;

    enum ValueType : std::uint32_t { uint8, int8, uint16, int16, uint32, int32, float32, boolean, string, array, uint64, int64, float64 };

    class Cursor {
    public:
        explicit Cursor(std::string_view data) : data(data) {}
        std::uint64_t position() const { return at; }

        std::string_view take(std::uint64_t count) {
            // The limit holds for the header as a whole: many fields that are each small do not get past it.
            if (count > maxHeaderBytes || at + count > maxHeaderBytes) throw std::runtime_error("GGUF: implausible length in the header");
            if (count > data.size() - at) throw Truncated{};
            const std::string_view taken = data.substr(at, count);
            at += count;
            return taken;
        }
        /// A number of the file, little-endian whatever the host is.
        template <class T>
        T number() {
            const std::string_view bytes = take(sizeof(T));
            std::uint64_t          bits  = 0;
            for (std::size_t i = 0; i < sizeof(T); ++i) bits |= std::uint64_t{static_cast<unsigned char>(bytes[i])} << (8 * i);
            if constexpr (std::is_same_v<T, float>) return std::bit_cast<float>(static_cast<std::uint32_t>(bits));
            else if constexpr (std::is_same_v<T, double>) return std::bit_cast<double>(bits);
            else return static_cast<T>(bits);
        }
        std::string_view text() { return take(number<std::uint64_t>()); }

        /// One value of the metadata; `keep` false only walks over it.
        Json value(std::uint32_t type, bool keep, std::uint32_t depth = 0) {
            switch (type) {
            case uint8: return Json(static_cast<std::uint32_t>(number<std::uint8_t>()));
            case int8: return Json(static_cast<int>(number<std::int8_t>()));
            case uint16: return Json(static_cast<std::uint32_t>(number<std::uint16_t>()));
            case int16: return Json(static_cast<int>(number<std::int16_t>()));
            case uint32: return Json(number<std::uint32_t>());
            case int32: return Json(number<std::int32_t>());
            case float32: return Json(static_cast<double>(number<float>()));
            case boolean: return Json(number<std::uint8_t>() != 0);
            case string: {
                const auto s = text();
                return keep ? Json(std::string(s)) : Json();
            }
            case uint64: return Json(static_cast<unsigned long long>(number<std::uint64_t>()));
            case int64: return Json(static_cast<long long>(number<std::int64_t>()));
            case float64: return Json(number<double>());
            case array: {
                if (depth >= maxArrayDepth) throw std::runtime_error("GGUF: arrays nested too deep");
                const auto element = number<std::uint32_t>();
                if (element > float64) throw std::runtime_error("GGUF: unknown metadata type " + std::to_string(element));   // even for an empty array
                const auto count = number<std::uint64_t>();
                if (count > maxHeaderBytes) throw std::runtime_error("GGUF: implausible array length");
                Json out = Json::array();
                if (keep && count > maxKeptElements - kept) throw std::runtime_error("GGUF: too many array elements in the metadata");
                if (keep) kept += count;
                for (std::uint64_t i = 0; i < count; ++i) {
                    Json item = this->value(element, keep, depth + 1);
                    if (keep) out.push(std::move(item));
                }
                return out;
            }
            default: throw std::runtime_error("GGUF: unknown metadata type " + std::to_string(type));
            }
        }

    private:
        std::string_view data;
        std::uint64_t    at = 0, kept = 0;
    };

    inline Header read(std::string_view data) {
        Cursor cursor(data);
        cursor.take(4);   // the magic, checked by the caller
        Header header;
        header.version = cursor.number<std::uint32_t>();
        // A big-endian file reads its version as a huge number.
        if (header.version != 2 && header.version != 3) throw std::runtime_error("GGUF: version " + std::to_string(header.version) + " is not read (2 and 3 are, little-endian)");
        const auto tensorCount = cursor.number<std::uint64_t>();
        const auto entryCount  = cursor.number<std::uint64_t>();
        if (tensorCount > maxTensors || entryCount > maxEntries) throw std::runtime_error("GGUF: implausible number of tensors or metadata entries");

        std::uint64_t         alignment = 32;
        std::set<std::string> keys;
        for (std::uint64_t i = 0; i < entryCount; ++i) {
            const std::string key(cursor.text());
            const auto        type = cursor.number<std::uint32_t>();
            const bool        keep = !key.starts_with("tokenizer.");
            Json              value = cursor.value(type, keep);
            if (!keys.insert(key).second) throw std::runtime_error("GGUF: metadata key given twice: " + key);
            if (key == "general.alignment") {
                const std::int64_t given = value.asInt();
                if (type != uint32 || given <= 0 || !std::has_single_bit(static_cast<std::uint64_t>(given))) throw std::runtime_error("GGUF: the alignment is not a power of two");
                alignment = static_cast<std::uint64_t>(given);
            }
            if (keep) header.metadata.set(key, std::move(value));
        }

        std::set<std::string_view> names;
        for (std::uint64_t i = 0; i < tensorCount; ++i) {
            Tensor                 tensor;
            const std::string_view name = cursor.text();
            tensor.name                 = name;
            if (!names.insert(name).second) throw std::runtime_error("GGUF: tensor given twice: " + tensor.name);
            const auto dimensions = cursor.number<std::uint32_t>();
            if (dimensions == 0 || dimensions > 4) throw std::runtime_error("GGUF: " + tensor.name + " has " + std::to_string(dimensions) + " dimensions");
            // The file gives the dimensions innermost first.
            std::uint64_t elements = 1;
            for (std::uint32_t d = 0; d < dimensions; ++d) {
                const auto extent = cursor.number<std::uint64_t>();
                if (extent == 0 || extent > (std::uint64_t{1} << 40) / elements) throw std::runtime_error("GGUF: implausible shape of " + tensor.name);
                elements *= extent;
                tensor.shape.push_back(extent);
            }
            const std::uint64_t columns = tensor.shape.front();
            std::reverse(tensor.shape.begin(), tensor.shape.end());
            tensor.type   = static_cast<Type>(cursor.number<std::uint32_t>());
            tensor.offset = cursor.number<std::uint64_t>();   // from the start of the data for now
            if (const BlockShape block = blockOf(tensor.type); block.weights != 0) {
                if (columns % block.weights != 0) throw std::runtime_error("GGUF: the rows of " + tensor.name + " are not whole blocks of " + typeName(tensor.type));
                tensor.size = elements / block.weights * block.bytes;
            }
            header.tensors.push_back(std::move(tensor));
        }

        header.dataOffset = (cursor.position() + alignment - 1) / alignment * alignment;
        for (auto& tensor : header.tensors) {
            if (tensor.offset % alignment != 0 || tensor.offset > (std::uint64_t{1} << 50)) throw std::runtime_error("GGUF: misplaced data of " + tensor.name);
            tensor.offset += header.dataOffset;
        }
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;   // offset and size of the tensors whose size is known
        for (const auto& tensor : header.tensors)
            if (tensor.size != 0) ranges.emplace_back(tensor.offset, tensor.size);
        std::sort(ranges.begin(), ranges.end());
        for (std::size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i - 1].first + ranges[i - 1].second > ranges[i].first) throw std::runtime_error("GGUF: the data of two tensors overlap");
        return header;
    }
}   // namespace detail

BlockShape blockOf(Type type) {
    switch (type) {
    case Type::f32: return {1, 4};
    case Type::f16:
    case Type::bf16: return {1, 2};
    case Type::q8_0: return {32, 34};     // one FP16 scale, 32 int8
    case Type::q4_k: return {256, 144};   // two FP16 scales, 8 pairs of 6-bit scales and minima, 256 codes of 4 bits
    case Type::q6_k: return {256, 210};   // 256 codes of 6 bits, 16 int8 scales, one FP16 scale
    default: return {};
    }
}

std::string typeName(Type type) {
    // The names of the other types too: a file that is not run says which one it holds.
    switch (static_cast<std::uint32_t>(type)) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 30: return "BF16";
    default: return "type " + std::to_string(static_cast<std::uint32_t>(type));
    }
}

bool isGguf(std::string_view data) {
    return data.starts_with("GGUF");
}

std::optional<Header> parseHeader(std::string_view data) {
    if (data.size() < 4) {
        if (std::string_view("GGUF").starts_with(data)) return std::nullopt;
        throw std::runtime_error("GGUF: not a GGUF file");
    }
    if (!isGguf(data)) throw std::runtime_error("GGUF: not a GGUF file");
    try {
        return detail::read(data);
    }
    catch (const detail::Truncated&) {
        if (data.size() >= detail::maxHeaderBytes) throw std::runtime_error("GGUF: implausibly long header");
        return std::nullopt;
    }
}

}   // namespace lm::gguf
