// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: PNG files (every colour type and bit depth, interlaced or not) and the DEFLATE stream they carry.
// Thread: any (pure) | Alloc: heap
// LLM: The inflated size is known from the header and never exceeded; the conversion to RGB follows PIL mode by mode (tests/data/image)

module;
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
module lm.image;

namespace lm::image {

namespace {

    [[noreturn]] void bad(const char* why) { throw std::runtime_error(std::string("PNG: ") + why); }

    // --- DEFLATE (RFC 1951) in a zlib stream (RFC 1950) --------------------------------------------------------------

    struct Bits {
        const std::uint8_t* at;
        const std::uint8_t* end;
        std::uint32_t       buffer = 0;
        int                 count  = 0;

        std::uint32_t get(int number) {
            while (count < number) {
                if (at == end) bad("the compressed data is cut short");
                buffer |= static_cast<std::uint32_t>(*at++) << count;
                count += 8;
            }
            const std::uint32_t value = buffer & ((1U << number) - 1U);
            buffer >>= number;
            count -= number;
            return value;
        }
    };

    /// A canonical Huffman code, decoded bit by bit: codes of each length follow one another.
    struct Code {
        std::array<std::uint16_t, 16>  counts{};
        std::array<std::uint16_t, 288> symbols{};

        Code(const std::uint8_t* lengths, std::size_t number) {
            for (std::size_t i = 0; i < number; ++i) ++counts[lengths[i]];
            counts[0] = 0;
            int left  = 1;
            for (int length = 1; length < 16; ++length) {
                left = left * 2 - counts[static_cast<std::size_t>(length)];
                if (left < 0) bad("an over-subscribed Huffman code");
            }
            std::array<std::uint16_t, 16> offsets{};
            for (std::size_t length = 1; length < 15; ++length) offsets[length + 1] = static_cast<std::uint16_t>(offsets[length] + counts[length]);
            for (std::size_t i = 0; i < number; ++i)
                if (lengths[i] != 0) symbols[offsets[lengths[i]]++] = static_cast<std::uint16_t>(i);
        }

        std::uint32_t decode(Bits& bits) const {
            std::uint32_t code = 0, first = 0, index = 0;
            for (std::size_t length = 1; length < 16; ++length) {
                code |= bits.get(1);
                const std::uint32_t number = counts[length];
                if (code - first < number) return symbols[index + (code - first)];
                index += number;
                first = (first + number) << 1;
                code <<= 1;
            }
            bad("an unknown Huffman code");
        }
    };

    /// Fills `out`, whose size is that of the image: a stream that holds more or less is refused.
    void inflate(const std::string& stream, std::vector<std::uint8_t>& out) {
        if (stream.size() < 6) bad("the compressed data is cut short");
        const auto header = static_cast<unsigned>(static_cast<std::uint8_t>(stream[0])) << 8 | static_cast<std::uint8_t>(stream[1]);
        if (header % 31 != 0 || (header >> 8 & 0x0F) != 8 || (header & 0x20) != 0) bad("not a zlib stream");
        const auto* data = reinterpret_cast<const std::uint8_t*>(stream.data());
        Bits        bits{data + 2, data + stream.size()};
        std::size_t written = 0;

        static constexpr std::uint16_t lengthBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
        static constexpr std::uint8_t  lengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        static constexpr std::uint16_t distanceBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
        static constexpr std::uint8_t  distanceExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

        bool last = false;
        while (!last) {
            last            = bits.get(1) != 0;
            const auto type = bits.get(2);
            if (type == 0) {   // stored
                bits.buffer = 0, bits.count = 0;
                const auto length = bits.get(16), complement = bits.get(16);
                if ((length ^ 0xFFFFU) != complement) bad("a stored block of two lengths");
                if (length > out.size() - written) bad("more data than the image holds");
                if (length > static_cast<std::size_t>(bits.end - bits.at)) bad("the compressed data is cut short");
                if (length != 0) std::memcpy(out.data() + written, bits.at, length);
                bits.at += length;
                written += length;
                continue;
            }
            if (type == 3) bad("an unknown block type");
            std::array<std::uint8_t, 320> lengths{};
            std::size_t                   literals = 288, distances = 30;
            if (type == 1) {   // fixed codes
                for (std::size_t i = 0; i < 288; ++i) lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
                for (std::size_t i = 0; i < 30; ++i) lengths[288 + i] = 5;
            }
            else {   // codes written in the block, themselves coded
                literals           = bits.get(5) + 257;
                distances          = bits.get(5) + 1;
                const auto ordered = bits.get(4) + 4;
                if (literals > 286 || distances > 30) bad("too many codes");
                static constexpr std::uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
                std::array<std::uint8_t, 19>  codeLengths{};
                for (std::uint32_t i = 0; i < ordered; ++i) codeLengths[order[i]] = static_cast<std::uint8_t>(bits.get(3));
                const Code codes(codeLengths.data(), codeLengths.size());
                std::array<std::uint8_t, 320> read{};
                for (std::size_t i = 0; i < literals + distances;) {
                    const auto symbol = codes.decode(bits);
                    if (symbol < 16) {
                        read[i++] = static_cast<std::uint8_t>(symbol);
                        continue;
                    }
                    std::uint8_t  value  = 0;
                    std::uint32_t repeat = 0;
                    if (symbol == 16) {
                        if (i == 0) bad("a repeated length without one before it");
                        value  = read[i - 1];
                        repeat = bits.get(2) + 3;
                    }
                    else
                        repeat = symbol == 17 ? bits.get(3) + 3 : bits.get(7) + 11;
                    if (repeat > literals + distances - i) bad("too many code lengths");
                    for (; repeat > 0; --repeat) read[i++] = value;
                }
                for (std::size_t i = 0; i < literals; ++i) lengths[i] = read[i];
                for (std::size_t i = 0; i < distances; ++i) lengths[288 + i] = read[literals + i];
            }
            const Code literal(lengths.data(), literals), distance(lengths.data() + 288, distances);
            while (true) {
                const auto symbol = literal.decode(bits);
                if (symbol == 256) break;
                if (symbol < 256) {
                    if (written == out.size()) bad("more data than the image holds");
                    out[written++] = static_cast<std::uint8_t>(symbol);
                    continue;
                }
                if (symbol > 285) bad("an unknown length code");
                std::size_t length = lengthBase[symbol - 257] + bits.get(lengthExtra[symbol - 257]);
                const auto  where  = distance.decode(bits);
                if (where > 29) bad("an unknown distance code");
                const std::size_t back = distanceBase[where] + bits.get(distanceExtra[where]);
                if (back > written) bad("a copy from before the data");
                if (length > out.size() - written) bad("more data than the image holds");
                for (; length > 0; --length, ++written) out[written] = out[written - back];   // the two ranges may overlap
            }
        }
        if (written != out.size()) bad("less data than the image holds");
        std::uint32_t a = 1, b = 0;
        for (std::size_t i = 0; i < out.size();) {
            const std::size_t chunk = std::min<std::size_t>(5552, out.size() - i);   // the most sums that fit before a modulo
            for (const std::size_t end = i + chunk; i < end; ++i) a += out[i], b += a;
            a %= 65521, b %= 65521;
        }
        // The checksum follows the last block, on a byte boundary.
        if (bits.end - bits.at < 4) bad("the compressed data is cut short");
        std::uint32_t expected = 0;
        for (int i = 0; i < 4; ++i) expected = expected << 8 | bits.at[i];
        if (expected != (b << 16 | a)) bad("the checksum of the compressed data is wrong");
    }

    // --- PNG ------------------------------------------------------------------------------------------------------

    std::uint32_t big32(const char* at) {
        const auto* b = reinterpret_cast<const std::uint8_t*>(at);
        return static_cast<std::uint32_t>(b[0]) << 24 | static_cast<std::uint32_t>(b[1]) << 16 | static_cast<std::uint32_t>(b[2]) << 8 | b[3];
    }

    std::uint32_t crc32(std::string_view data) {
        static const auto table = [] {
            std::array<std::uint32_t, 256> t{};
            for (std::uint32_t n = 0; n < 256; ++n) {
                std::uint32_t c = n;
                for (int k = 0; k < 8; ++k) c = (c & 1) != 0 ? 0xEDB88320U ^ (c >> 1) : c >> 1;
                t[n] = c;
            }
            return t;
        }();
        std::uint32_t c = 0xFFFFFFFFU;
        for (const char byte : data) c = table[(c ^ static_cast<std::uint8_t>(byte)) & 0xFF] ^ (c >> 8);
        return c ^ 0xFFFFFFFFU;
    }

    struct Header {
        std::uint32_t width = 0, height = 0;
        int           depth = 0, colour = 0, interlace = 0;
        int           channels() const { return colour == 0 || colour == 3 ? 1 : colour == 2 ? 3 : colour == 4 ? 2 : 4; }
        std::size_t   rowBytes(std::uint32_t pixels) const { return (std::size_t{pixels} * static_cast<std::size_t>(channels() * depth) + 7) / 8; }
    };

    std::uint8_t paeth(int a, int b, int c) {
        const int p = a + b - c, pa = p > a ? p - a : a - p, pb = p > b ? p - b : b - p, pc = p > c ? p - c : c - p;
        return static_cast<std::uint8_t>(pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
    }

    /// Undoes the filter of `count` rows of `bytes` bytes that follow one another, each behind the byte that names its filter.
    void unfilter(std::uint8_t* data, std::size_t bytes, std::size_t count, std::size_t pixel) {
        const std::uint8_t* above = nullptr;
        for (std::size_t y = 0; y < count; ++y) {
            const auto filter = data[y * (bytes + 1)];
            auto*      row    = data + y * (bytes + 1) + 1;
            if (filter > 4) bad("an unknown row filter");
            for (std::size_t x = 0; x < bytes; ++x) {
                const int a = x >= pixel ? row[x - pixel] : 0;
                const int b = above ? above[x] : 0;
                const int c = above && x >= pixel ? above[x - pixel] : 0;
                if (filter == 1) row[x] = static_cast<std::uint8_t>(row[x] + a);
                else if (filter == 2) row[x] = static_cast<std::uint8_t>(row[x] + b);
                else if (filter == 3) row[x] = static_cast<std::uint8_t>(row[x] + (a + b) / 2);
                else if (filter == 4) row[x] = static_cast<std::uint8_t>(row[x] + paeth(a, b, c));
            }
            above = row;
        }
    }

    /// The sample `index` of a row, as the file has it (1 to 16 bits).
    unsigned sample(const std::uint8_t* row, std::size_t index, int depth) {
        if (depth == 8) return row[index];
        if (depth == 16) return static_cast<unsigned>(row[2 * index]) << 8 | row[2 * index + 1];
        const std::size_t bit = index * static_cast<std::size_t>(depth);
        return row[bit / 8] >> (8 - static_cast<std::size_t>(depth) - bit % 8) & ((1U << depth) - 1U);
    }

    /// What PIL's alpha_composite over white keeps of one sample: its rounding of value * alpha + 255 * (255 - alpha).
    std::uint8_t overWhite(unsigned value, unsigned alpha) {
        const unsigned t = value * alpha + 255U * (255U - alpha) + 128U;
        return static_cast<std::uint8_t>(((t >> 8) + t) >> 8);
    }

}   // namespace

Picture decodePng(std::string_view file) {
    Header                        header;
    std::string                   compressed;
    std::array<std::uint8_t, 768> palette{};
    std::array<std::uint8_t, 256> paletteAlpha;
    paletteAlpha.fill(255);
    std::array<unsigned, 3> transparent{};
    bool                    hasTransparent = false, hasPalette = false, ended = false;
    std::size_t             colours        = 0;

    std::size_t at = 8;
    while (!ended) {
        if (file.size() - at < 12) bad("the file is cut short");
        const std::uint32_t length = big32(file.data() + at);
        if (length > file.size() - at - 12) bad("the file is cut short");
        const auto type = file.substr(at + 4, 4);
        const auto body = file.substr(at + 8, length);
        // An unknown chunk that may be skipped is, whatever its checksum says: what PIL checks are those it reads.
        const bool critical = (static_cast<std::uint8_t>(type[0]) & 0x20) == 0;
        if (critical && crc32(file.substr(at + 4, length + 4)) != big32(file.data() + at + 8 + length)) bad("a damaged chunk");
        at += 12 + length;
        if (header.width == 0 && type != "IHDR") bad("the header does not come first");
        if (type == "IHDR") {
            if (header.width != 0 || length != 13) bad("a wrong header");
            header.width     = big32(body.data());
            header.height    = big32(body.data() + 4);
            header.depth     = static_cast<std::uint8_t>(body[8]);
            header.colour    = static_cast<std::uint8_t>(body[9]);
            header.interlace = static_cast<std::uint8_t>(body[12]);
            checkDimensions(header.width, header.height);
            const int  d    = header.depth;
            const bool wide = d == 8 || d == 16, narrow = d == 1 || d == 2 || d == 4;
            const bool allowed = (header.colour == 0 && (wide || narrow)) || (header.colour == 3 && (d == 8 || narrow)) || ((header.colour == 2 || header.colour == 4 || header.colour == 6) && wide);
            if (!allowed || body[10] != 0 || body[11] != 0 || header.interlace > 1) bad("an unknown format");
        }
        else if (type == "PLTE") {
            if (length == 0 || length % 3 != 0 || length > 768) bad("a wrong palette");
            colours = length / 3;
            for (std::size_t i = 0; i < length; ++i) palette[i] = static_cast<std::uint8_t>(body[i]);
            hasPalette = true;
        }
        else if (type == "tRNS") {
            if (header.colour == 3) {
                if (length > 256) bad("a wrong transparency");
                for (std::size_t i = 0; i < length; ++i) paletteAlpha[i] = static_cast<std::uint8_t>(body[i]);
            }
            else if (header.colour == 0 || header.colour == 2) {
                const std::size_t number = header.colour == 0 ? 1 : 3;
                if (length != 2 * number) bad("a wrong transparency");
                for (std::size_t i = 0; i < number; ++i)
                    transparent[i] = static_cast<unsigned>(static_cast<std::uint8_t>(body[2 * i])) << 8 | static_cast<std::uint8_t>(body[2 * i + 1]);
                hasTransparent = true;
            }
        }
        else if (type == "IDAT")
            compressed += body;
        else if (type == "IEND")
            ended = true;
        else if (critical)
            bad("an unknown critical chunk");
    }
    if (compressed.empty()) bad("no image data");
    if (header.colour == 3 && !hasPalette) bad("no palette");

    // The passes of Adam7, or the image in one.
    struct Pass {
        std::uint32_t x0, y0, dx, dy;
    };
    static constexpr Pass adam7[7] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};
    static constexpr Pass whole[1] = {{0, 0, 1, 1}};
    const Pass*           passes   = header.interlace ? adam7 : whole;
    const std::size_t     number   = header.interlace ? 7 : 1;
    const auto            width    = [&](const Pass& p) { return header.width > p.x0 ? (header.width - p.x0 + p.dx - 1) / p.dx : 0U; };
    const auto            height   = [&](const Pass& p) { return header.height > p.y0 ? (header.height - p.y0 + p.dy - 1) / p.dy : 0U; };
    std::size_t           total    = 0;
    for (std::size_t i = 0; i < number; ++i)
        if (width(passes[i]) != 0) total += std::size_t{height(passes[i])} * (header.rowBytes(width(passes[i])) + 1);
    std::vector<std::uint8_t> raw(total);
    inflate(compressed, raw);
    compressed = {};

    Picture picture{header.width, header.height, std::vector<std::uint8_t>(std::size_t{header.width} * header.height * 3)};
    const std::size_t pixel    = std::max<std::size_t>(1, static_cast<std::size_t>(header.channels() * header.depth) / 8);
    const int         depth    = header.depth;
    // The 8 bits PIL keeps of a sample: it scales the narrow greys, and reads the high byte of 16-bit colours.
    const auto narrow = [&](unsigned v) { return static_cast<std::uint8_t>(depth == 16 ? v >> 8 : depth == 8 ? v : v * 255U / ((1U << depth) - 1U)); };
    std::size_t offset = 0;
    for (std::size_t i = 0; i < number; ++i) {
        const Pass&         p    = passes[i];
        const std::uint32_t w    = width(p), h = height(p);
        const std::size_t   bytes = header.rowBytes(w);
        if (w == 0 || h == 0) continue;
        unfilter(raw.data() + offset, bytes, h, pixel);
        for (std::uint32_t y = 0; y < h; ++y) {
            const std::uint8_t* row = raw.data() + offset + y * (bytes + 1) + 1;
            std::uint8_t*       out = picture.rgb.data() + (std::size_t{p.y0 + y * p.dy} * header.width + p.x0) * 3;
            for (std::uint32_t x = 0; x < w; ++x, out += std::size_t{p.dx} * 3) {
                switch (header.colour) {
                case 0: {
                    const unsigned v = sample(row, x, depth);
                    // A 16-bit grey is a PIL image of integers: its conversion clips what does not fit, it does not scale.
                    std::uint8_t grey = depth == 16 ? static_cast<std::uint8_t>(std::min(v, 255U)) : narrow(v);
                    // PIL compares the low byte of the transparent grey with the 8 bits it keeps of the pixel; for one bit, the key
                    // is first scaled as the pixels are.
                    const unsigned key = depth == 1 ? (transparent[0] != 0 ? 255U : 0U) : transparent[0] & 255U;
                    if (hasTransparent && grey == key) grey = 255;
                    out[0] = out[1] = out[2] = grey;
                    break;
                }
                case 2: {
                    // An RGB image stays as it is: PIL keeps its transparent colour aside and mistral-common does not read it.
                    for (int c = 0; c < 3; ++c) out[c] = narrow(sample(row, std::size_t{x} * 3 + static_cast<std::size_t>(c), depth));
                    break;
                }
                case 3: {
                    const unsigned index = sample(row, x, depth);
                    if (index >= colours) bad("a colour beyond the palette");
                    for (std::size_t c = 0; c < 3; ++c) out[c] = overWhite(palette[std::size_t{index} * 3 + c], paletteAlpha[index]);
                    break;
                }
                case 4: {
                    const unsigned v = narrow(sample(row, std::size_t{x} * 2, depth)), a = narrow(sample(row, std::size_t{x} * 2 + 1, depth));
                    out[0] = out[1] = out[2] = overWhite(v, a);
                    break;
                }
                default: {
                    const unsigned a = narrow(sample(row, std::size_t{x} * 4 + 3, depth));
                    for (int c = 0; c < 3; ++c) out[c] = overWhite(narrow(sample(row, std::size_t{x} * 4 + static_cast<std::size_t>(c), depth)), a);
                    break;
                }
                }
            }
        }
        offset += std::size_t{h} * (bytes + 1);
    }
    return picture;
}

}   // namespace lm::image
