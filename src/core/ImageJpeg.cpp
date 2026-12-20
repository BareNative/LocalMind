// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: JPEG files (8 bits, Huffman coded, baseline or progressive; greyscale, YCbCr or RGB) with the arithmetic of libjpeg.
// Thread: any (pure) | Alloc: heap
// LLM: The inverse transform, the upsampling and the colour conversion are those of libjpeg (the "islow" and "fancy" defaults): PIL gives the same pixels, keep them bit for bit

module;
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
module lm.image;

namespace lm::image {

namespace {

    [[noreturn]] void bad(const char* why) { throw std::runtime_error(std::string("JPEG: ") + why); }

    /// The position in a block of the coefficient read k-th.
    constexpr std::uint8_t zigzag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                                         35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

    struct Huffman {
        bool                           present = false;
        std::array<std::uint32_t, 17>  counts{};
        std::array<std::uint8_t, 256>  symbols{};
    };

    struct Component {
        int                       id = 0, h = 1, v = 1, table = 0;
        std::uint32_t             width = 0, height = 0;           // samples of the component, the padding of the blocks aside
        std::uint32_t             across = 0, down = 0;            // blocks held: those of the whole minimum coded units
        std::vector<std::int16_t> coefficients;                    // across * down blocks of 64, in natural order
        std::vector<std::uint8_t> samples;                         // across * 8 by down * 8
        std::array<std::uint16_t, 64> quantization{};              // of the table in force at the first scan of the component
        bool                      scanned = false;
        int                       predictor = 0;
        std::size_t               dcTable = 0, acTable = 0;        // of the current scan
    };

    /// The bits of an entropy-coded segment: a byte 0xFF is followed by a 0x00 that is not data, and any other one is a marker.
    struct Bits {
        std::string_view file;
        std::size_t      at     = 0;
        std::uint32_t    buffer = 0;
        int              count  = 0;
        bool             marker = false;   // the segment ended: a correct file asks for no further bit

        std::uint32_t get(int number) {
            while (count < number) {
                if (marker || at >= file.size()) bad("the image data is cut short");
                const auto byte = static_cast<std::uint8_t>(file[at]);
                if (byte == 0xFF) {
                    if (at + 1 >= file.size()) bad("the image data is cut short");
                    if (static_cast<std::uint8_t>(file[at + 1]) != 0x00) {
                        marker = true;
                        continue;
                    }
                    at += 2;
                }
                else
                    ++at;
                buffer = buffer << 8 | byte;
                count += 8;
            }
            count -= number;
            return buffer >> count & ((1U << number) - 1U);
        }
    };

    int decodeSymbol(Bits& bits, const Huffman& table) {
        std::uint32_t code = 0, first = 0, index = 0;
        for (std::size_t length = 1; length <= 16; ++length) {
            code |= bits.get(1);
            const std::uint32_t number = table.counts[length];
            if (code - first < number) return table.symbols[index + (code - first)];
            index += number;
            first = (first + number) << 1;
            code <<= 1;
        }
        bad("an unknown Huffman code");
    }

    /// The value of `size` bits that follow a symbol (ITU T.81, F.2.2.1).
    int receive(Bits& bits, int size) {
        if (size == 0) return 0;
        const int value = static_cast<int>(bits.get(size));
        return value < (1 << (size - 1)) ? value - (1 << size) + 1 : value;
    }

    struct Scan {
        std::vector<std::size_t> components;
        int                      start = 0, end = 63, high = 0, low = 0;
        std::uint32_t            run = 0;   // blocks left of an end-of-band run
    };

    struct Decoder {
        std::string_view                             file;
        std::array<std::array<std::uint16_t, 64>, 4> quantization{};
        std::array<bool, 4>                          quantizationPresent{};
        std::array<Huffman, 4>                       dc{}, ac{};
        std::vector<Component>                       components;
        std::uint32_t                                width = 0, height = 0, mcusAcross = 0, mcusDown = 0, restart = 0;
        int                                          hmax = 1, vmax = 1, adobe = -1;
        bool                                         progressive = false, jfif = false;

        void quantizationTables(std::string_view body) {
            std::size_t at = 0;
            while (at < body.size()) {
                const int info = static_cast<std::uint8_t>(body[at++]), precision = info >> 4, index = info & 15;
                if (index > 3 || precision > 1) bad("a wrong quantization table");
                if (body.size() - at < 64U * static_cast<std::size_t>(precision + 1)) bad("a wrong quantization table");
                for (std::size_t k = 0; k < 64; ++k) {
                    unsigned value = static_cast<std::uint8_t>(body[at++]);
                    if (precision) value = value << 8 | static_cast<std::uint8_t>(body[at++]);
                    quantization[static_cast<std::size_t>(index)][zigzag[k]] = static_cast<std::uint16_t>(value);
                }
                quantizationPresent[static_cast<std::size_t>(index)] = true;
            }
        }

        void huffmanTables(std::string_view body) {
            std::size_t at = 0;
            while (at < body.size()) {
                const int info = static_cast<std::uint8_t>(body[at++]), kind = info >> 4, index = info & 15;
                if (kind > 1 || index > 3 || body.size() - at < 16) bad("a wrong Huffman table");
                Huffman&    table = (kind ? ac : dc)[static_cast<std::size_t>(index)];
                std::size_t total = 0;
                int         left  = 1;
                for (std::size_t length = 1; length <= 16; ++length) {
                    table.counts[length] = static_cast<std::uint8_t>(body[at++]);
                    total += table.counts[length];
                    left = left * 2 - static_cast<int>(table.counts[length]);
                    if (left < 0) bad("a wrong Huffman table");
                }
                if (total > 256 || body.size() - at < total) bad("a wrong Huffman table");
                for (std::size_t i = 0; i < total; ++i) table.symbols[i] = static_cast<std::uint8_t>(body[at++]);
                table.present = true;
            }
        }

        void frame(std::string_view body, bool isProgressive) {
            if (!components.empty()) bad("two frames");
            if (body.size() < 6) bad("a wrong frame header");
            const auto byte = [&](std::size_t i) { return static_cast<std::uint32_t>(static_cast<std::uint8_t>(body[i])); };
            if (byte(0) != 8) bad("only 8 bits per sample are read");
            height                  = byte(1) << 8 | byte(2);
            width                   = byte(3) << 8 | byte(4);
            const std::size_t count = byte(5);
            progressive             = isProgressive;
            checkDimensions(width, height);
            if (count != 1 && count != 3) bad("only greyscale and three-colour images are read");
            if (body.size() != 6 + 3 * count) bad("a wrong frame header");
            for (std::size_t i = 0; i < count; ++i) {
                Component c;
                c.id    = static_cast<int>(byte(6 + 3 * i));
                c.h     = static_cast<int>(byte(7 + 3 * i) >> 4);
                c.v     = static_cast<int>(byte(7 + 3 * i) & 15);
                c.table = static_cast<int>(byte(8 + 3 * i));
                if (c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4 || c.table > 3) bad("a wrong frame header");
                hmax = std::max(hmax, c.h), vmax = std::max(vmax, c.v);
                components.push_back(std::move(c));
            }
            // A single component is coded block by block, whatever factors the header gives it.
            if (count == 1) components[0].h = components[0].v = hmax = vmax = 1;
            mcusAcross = (width + 8U * static_cast<std::uint32_t>(hmax) - 1) / (8U * static_cast<std::uint32_t>(hmax));
            mcusDown   = (height + 8U * static_cast<std::uint32_t>(vmax) - 1) / (8U * static_cast<std::uint32_t>(vmax));
            for (auto& c : components) {
                if (hmax % c.h != 0 || vmax % c.v != 0) bad("sampling factors that do not divide the largest");
                c.width  = (width * static_cast<std::uint32_t>(c.h) + static_cast<std::uint32_t>(hmax) - 1) / static_cast<std::uint32_t>(hmax);
                c.height = (height * static_cast<std::uint32_t>(c.v) + static_cast<std::uint32_t>(vmax) - 1) / static_cast<std::uint32_t>(vmax);
                c.across = mcusAcross * static_cast<std::uint32_t>(c.h);
                c.down   = mcusDown * static_cast<std::uint32_t>(c.v);
                c.coefficients.assign(std::size_t{c.across} * c.down * 64, 0);
            }
        }

        // --- Entropy decoding of one block ----------------------------------------------------------------------------

        void sequential(Bits& bits, Component& c, std::int16_t* block) {
            const int size = decodeSymbol(bits, dc[c.dcTable]);
            if (size > 15) bad("a wrong coefficient");
            c.predictor = static_cast<std::int16_t>(c.predictor + receive(bits, size));
            block[0]    = static_cast<std::int16_t>(c.predictor);
            for (int k = 1; k < 64; ++k) {
                const int symbol = decodeSymbol(bits, ac[c.acTable]), run = symbol >> 4, length = symbol & 15;
                if (length == 0) {
                    if (run != 15) return;   // end of block
                    k += 15;
                    continue;
                }
                k += run;
                if (k > 63) bad("a coefficient beyond the block");
                block[zigzag[k]] = static_cast<std::int16_t>(receive(bits, length));
            }
        }

        void firstDc(Bits& bits, Component& c, std::int16_t* block, const Scan& scan) {
            const int size = decodeSymbol(bits, dc[c.dcTable]);
            if (size > 15) bad("a wrong coefficient");
            c.predictor = static_cast<std::int16_t>(c.predictor + receive(bits, size));
            block[0]    = static_cast<std::int16_t>(c.predictor * (1 << scan.low));
        }

        void firstAc(Bits& bits, Component& c, std::int16_t* block, Scan& scan) {
            if (scan.run > 0) {
                --scan.run;
                return;
            }
            for (int k = scan.start; k <= scan.end; ++k) {
                const int symbol = decodeSymbol(bits, ac[c.acTable]), run = symbol >> 4, length = symbol & 15;
                if (length == 0) {
                    if (run != 15) {   // a run of blocks without further coefficients, this one the first
                        scan.run = (1U << run) - 1;
                        if (run) scan.run += bits.get(run);
                        return;
                    }
                    k += 15;
                    continue;
                }
                k += run;
                if (k > scan.end) bad("a coefficient beyond the band");
                block[zigzag[k]] = static_cast<std::int16_t>(receive(bits, length) * (1 << scan.low));
            }
        }

        /// The next bit of a coefficient that is not zero yet (ITU T.81, G.1.2.3).
        static void correct(Bits& bits, std::int16_t& value, int bit) {
            if (bits.get(1) != 0 && (value & bit) == 0) value = static_cast<std::int16_t>(value + (value >= 0 ? bit : -bit));
        }

        void refineAc(Bits& bits, Component& c, std::int16_t* block, Scan& scan) {
            const int bit = 1 << scan.low;
            int       k   = scan.start;
            if (scan.run == 0) {
                for (; k <= scan.end; ++k) {
                    const int symbol = decodeSymbol(bits, ac[c.acTable]);
                    int       run    = symbol >> 4;
                    const int length = symbol & 15;
                    int       value  = 0;
                    if (length == 0) {
                        if (run != 15) {
                            scan.run = 1U << run;
                            if (run) scan.run += bits.get(run);
                            break;
                        }
                    }
                    else {
                        if (length != 1) bad("a wrong refinement");
                        value = bits.get(1) != 0 ? bit : -bit;
                    }
                    for (; k <= scan.end; ++k) {
                        std::int16_t& here = block[zigzag[k]];
                        if (here != 0) correct(bits, here, bit);
                        else if (run-- == 0)
                            break;
                    }
                    if (value != 0) {
                        if (k > scan.end) bad("a coefficient beyond the band");
                        block[zigzag[k]] = static_cast<std::int16_t>(value);
                    }
                }
            }
            if (scan.run > 0) {
                for (; k <= scan.end; ++k)
                    if (std::int16_t& here = block[zigzag[k]]; here != 0) correct(bits, here, bit);
                --scan.run;
            }
        }

        void decodeBlock(Bits& bits, Component& c, std::size_t x, std::size_t y, Scan& scan) {
            std::int16_t* block = c.coefficients.data() + (y * c.across + x) * 64;
            if (!progressive) sequential(bits, c, block);
            else if (scan.start == 0) {
                if (scan.high == 0) firstDc(bits, c, block, scan);
                else if (bits.get(1) != 0)
                    block[0] = static_cast<std::int16_t>(block[0] | (1 << scan.low));
            }
            else if (scan.high == 0)
                firstAc(bits, c, block, scan);
            else
                refineAc(bits, c, block, scan);
        }

        /// Reads a scan header and its entropy-coded data; returns where the next marker is.
        std::size_t scan(std::string_view body, std::size_t dataAt) {
            if (components.empty() || body.empty()) bad("a scan without a frame");
            const auto        byte  = [&](std::size_t i) { return static_cast<int>(static_cast<std::uint8_t>(body[i])); };
            const std::size_t count = static_cast<std::size_t>(byte(0));
            if (count < 1 || count > components.size() || body.size() != 4 + 2 * count) bad("a wrong scan header");
            Scan scan;
            scan.start = byte(1 + 2 * count);
            scan.end   = byte(2 + 2 * count);
            scan.high  = byte(3 + 2 * count) >> 4;
            scan.low   = byte(3 + 2 * count) & 15;
            if (progressive) {
                const bool band = scan.start == 0 ? scan.end == 0 : scan.start <= scan.end && scan.end <= 63 && count == 1;
                if (!band || scan.high > 13 || scan.low > 13 || (scan.high != 0 && scan.high != scan.low + 1)) bad("a wrong progressive scan");
            }
            else
                scan.start = 0, scan.end = 63, scan.high = 0, scan.low = 0;
            for (std::size_t i = 0; i < count; ++i) {
                std::size_t which = 0;
                while (which < components.size() && components[which].id != byte(1 + 2 * i)) ++which;
                if (which == components.size() || std::ranges::find(scan.components, which) != scan.components.end()) bad("a wrong scan header");
                Component& c = components[which];
                c.dcTable    = static_cast<std::size_t>(byte(2 + 2 * i) >> 4);
                c.acTable    = static_cast<std::size_t>(byte(2 + 2 * i) & 15);
                if (c.dcTable > 3 || c.acTable > 3) bad("a wrong scan header");
                const bool needsDc = scan.start == 0 && scan.high == 0, needsAc = scan.end > 0;
                if ((needsDc && !dc[c.dcTable].present) || (needsAc && !ac[c.acTable].present)) bad("a Huffman table is missing");
                if (!c.scanned) {
                    if (!quantizationPresent[static_cast<std::size_t>(c.table)]) bad("a quantization table is missing");
                    c.quantization = quantization[static_cast<std::size_t>(c.table)];
                    c.scanned      = true;
                }
                c.predictor = 0;
                scan.components.push_back(which);
            }

            Bits bits{file, dataAt};
            // One component alone is coded block by block over its own samples; several are interleaved in coded units.
            const bool          alone  = count == 1;
            const Component&    first  = components[scan.components[0]];
            const std::uint32_t across = alone ? (first.width + 7) / 8 : mcusAcross;
            const std::uint32_t down   = alone ? (first.height + 7) / 8 : mcusDown;
            std::uint32_t       since  = 0;
            int                 next   = 0;
            for (std::uint32_t y = 0; y < down; ++y)
                for (std::uint32_t x = 0; x < across; ++x) {
                    if (restart != 0 && since == restart) {   // the restart marker: the predictions start over
                        bits.buffer = 0, bits.count = 0, bits.marker = false;
                        while (bits.at + 1 < file.size() && static_cast<std::uint8_t>(file[bits.at]) == 0xFF && static_cast<std::uint8_t>(file[bits.at + 1]) == 0xFF) ++bits.at;
                        if (bits.at + 1 >= file.size() || static_cast<std::uint8_t>(file[bits.at]) != 0xFF || static_cast<std::uint8_t>(file[bits.at + 1]) != 0xD0 + next) bad("a restart marker is missing");
                        bits.at += 2;
                        next  = (next + 1) & 7;
                        since = 0;
                        scan.run = 0;
                        for (const auto which : scan.components) components[which].predictor = 0;
                    }
                    ++since;
                    if (alone) decodeBlock(bits, components[scan.components[0]], x, y, scan);
                    else
                        for (const auto which : scan.components) {
                            Component& c = components[which];
                            for (int v = 0; v < c.v; ++v)
                                for (int h = 0; h < c.h; ++h) decodeBlock(bits, c, std::size_t{x} * static_cast<std::size_t>(c.h) + static_cast<std::size_t>(h), std::size_t{y} * static_cast<std::size_t>(c.v) + static_cast<std::size_t>(v), scan);
                        }
                }
            // Up to the next marker: the padding of the last byte, and whatever a lenient writer left.
            std::size_t at = bits.at;
            while (at + 1 < file.size()) {
                if (static_cast<std::uint8_t>(file[at]) == 0xFF) {
                    const auto marker = static_cast<std::uint8_t>(file[at + 1]);
                    if (marker != 0x00 && marker != 0xFF && !(marker >= 0xD0 && marker <= 0xD7)) return at;
                }
                ++at;
            }
            return file.size();
        }

        void read() {
            std::size_t at = 2;   // after SOI
            int         scans = 0;
            while (true) {
                // Fill bytes, and garbage between segments, as libjpeg skips them.
                while (at < file.size() && static_cast<std::uint8_t>(file[at]) != 0xFF) ++at;
                while (at < file.size() && static_cast<std::uint8_t>(file[at]) == 0xFF) ++at;
                if (at >= file.size()) bad("the file is cut short");
                const int marker = static_cast<std::uint8_t>(file[at++]);
                if (marker == 0xD9) break;   // EOI
                if (marker == 0x00 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) continue;
                if (file.size() - at < 2) bad("the file is cut short");
                const std::size_t length = static_cast<std::size_t>(static_cast<std::uint8_t>(file[at])) << 8 | static_cast<std::uint8_t>(file[at + 1]);
                if (length < 2 || length > file.size() - at) bad("the file is cut short");
                const auto body = file.substr(at + 2, length - 2);
                at += length;
                if (marker == 0xDB) quantizationTables(body);
                else if (marker == 0xC4) huffmanTables(body);
                else if (marker == 0xC0 || marker == 0xC1) frame(body, false);
                else if (marker == 0xC2) frame(body, true);
                else if (marker >= 0xC3 && marker <= 0xCF && marker != 0xC8 && marker != 0xCC) bad("lossless, hierarchical and arithmetic coding are not read");
                else if (marker == 0xDD) {
                    if (body.size() != 2) bad("a wrong restart interval");
                    restart = static_cast<std::uint32_t>(static_cast<std::uint8_t>(body[0])) << 8 | static_cast<std::uint8_t>(body[1]);
                }
                else if (marker == 0xDA) {
                    // A progressive file has about ten scans; each one walks every block, so many would make a small file cost minutes.
                    if (++scans > 100) bad("too many scans");
                    at = scan(body, at);
                }
                else if (marker == 0xE0 && body.starts_with(std::string_view("JFIF\0", 5)))
                    jfif = true;
                else if (marker == 0xEE && body.size() >= 12 && body.starts_with("Adobe"))
                    adobe = static_cast<std::uint8_t>(body[11]);
            }
            if (components.empty()) bad("no image");
            for (const auto& c : components)
                if (!c.scanned) bad("a colour is missing");
        }
    };

    // --- Inverse transform: the accurate integer one of libjpeg (jidctint.c) ----------------------------------------

    constexpr std::int64_t fix_0_298631336 = 2446, fix_0_390180644 = 3196, fix_0_541196100 = 4433, fix_0_765366865 = 6270, fix_0_899976223 = 7373, fix_1_175875602 = 9633,
                           fix_1_501321110 = 12299, fix_1_847759065 = 15137, fix_1_961570560 = 16069, fix_2_053119869 = 16819, fix_2_562915447 = 20995, fix_3_072711026 = 25172;

    /// One transform of 8 values, `step` apart; each result is shifted down by `shift` with rounding.
    template<class Out>
    void transform(const std::int64_t* in, std::size_t step, int shift, Out&& out) {
        std::int64_t z2 = in[2 * step], z3 = in[6 * step];
        std::int64_t z1   = (z2 + z3) * fix_0_541196100;
        std::int64_t tmp2 = z1 - z3 * fix_1_847759065, tmp3 = z1 + z2 * fix_0_765366865;
        z2                = in[0];
        z3                = in[4 * step];
        std::int64_t tmp0 = (z2 + z3) * (std::int64_t{1} << 13), tmp1 = (z2 - z3) * (std::int64_t{1} << 13);
        const std::int64_t tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
        tmp0                 = in[7 * step];
        tmp1                 = in[5 * step];
        tmp2                 = in[3 * step];
        tmp3                 = in[1 * step];
        z1                   = tmp0 + tmp3;
        z2                   = tmp1 + tmp2;
        z3                   = tmp0 + tmp2;
        std::int64_t       z4 = tmp1 + tmp3;
        const std::int64_t z5 = (z3 + z4) * fix_1_175875602;
        tmp0 *= fix_0_298631336, tmp1 *= fix_2_053119869, tmp2 *= fix_3_072711026, tmp3 *= fix_1_501321110;
        z1 *= -fix_0_899976223, z2 *= -fix_2_562915447, z3 *= -fix_1_961570560, z4 *= -fix_0_390180644;
        z3 += z5, z4 += z5;
        tmp0 += z1 + z3, tmp1 += z2 + z4, tmp2 += z2 + z3, tmp3 += z1 + z4;
        const std::int64_t half = std::int64_t{1} << (shift - 1);
        out(0, (tmp10 + tmp3 + half) >> shift);
        out(7, (tmp10 - tmp3 + half) >> shift);
        out(1, (tmp11 + tmp2 + half) >> shift);
        out(6, (tmp11 - tmp2 + half) >> shift);
        out(2, (tmp12 + tmp1 + half) >> shift);
        out(5, (tmp12 - tmp1 + half) >> shift);
        out(3, (tmp13 + tmp0 + half) >> shift);
        out(4, (tmp13 - tmp0 + half) >> shift);
    }

    void inverse(const std::int16_t* coefficients, const std::array<std::uint16_t, 64>& quantization, std::uint8_t* out, std::size_t stride) {
        std::int64_t values[64], workspace[64];
        for (std::size_t i = 0; i < 64; ++i) values[i] = std::int64_t{coefficients[i]} * quantization[i];
        for (std::size_t x = 0; x < 8; ++x) transform(values + x, 8, 11, [&](std::size_t y, std::int64_t v) { workspace[y * 8 + x] = v; });
        for (std::size_t y = 0; y < 8; ++y)
            transform(workspace + y * 8, 1, 18, [&](std::size_t x, std::int64_t v) { out[y * stride + x] = static_cast<std::uint8_t>(std::clamp<std::int64_t>(v + 128, 0, 255)); });
    }

    // --- Upsampling, as jdsample.c does by default --------------------------------------------------------------------

    /// The samples of a component for row `y` of the image, `width` of them in `out` (which holds a little more).
    void upsample(const Component& c, int hmax, int vmax, std::uint32_t y, std::uint32_t width, std::uint8_t* out, std::vector<int>& sums) {
        const int           hfactor = hmax / c.h, vfactor = vmax / c.v;
        const std::size_t   stride  = std::size_t{c.across} * 8;
        const std::uint32_t row     = y / static_cast<std::uint32_t>(vfactor);
        const std::uint8_t* near    = c.samples.data() + std::size_t{row} * stride;
        // libjpeg filters only components wider than two samples; narrower ones are repeated.
        const bool          fancyAcross = hfactor == 2 && vfactor <= 2 && c.width > 2;
        const bool          fancyDown   = vfactor == 2 && (hfactor == 1 || fancyAcross);   // other factors are repeated
        const bool          below       = y % 2 != 0;
        const std::uint8_t* far         = near;
        if (fancyDown) {
            const std::uint32_t other = below ? std::min(row + 1, c.height - 1) : row == 0 ? 0 : row - 1;
            far                       = c.samples.data() + std::size_t{other} * stride;
        }
        const std::uint32_t n = c.width;
        if (!fancyAcross) {
            if (fancyDown) {   // 4:4:0, down only
                const int bias = below ? 2 : 1;
                for (std::uint32_t x = 0; x < width; ++x) out[x] = static_cast<std::uint8_t>((3 * near[x] + far[x] + bias) >> 2);
            }
            else
                for (std::uint32_t x = 0; x < width; ++x) out[x] = near[x / static_cast<std::uint32_t>(hfactor)];
        }
        else if (!fancyDown) {   // 4:2:2
            out[0] = near[0];
            out[1] = static_cast<std::uint8_t>((3 * near[0] + near[1] + 2) >> 2);
            for (std::uint32_t i = 1; i + 1 < n; ++i) {
                out[2 * i]     = static_cast<std::uint8_t>((3 * near[i] + near[i - 1] + 1) >> 2);
                out[2 * i + 1] = static_cast<std::uint8_t>((3 * near[i] + near[i + 1] + 2) >> 2);
            }
            out[2 * n - 2] = static_cast<std::uint8_t>((3 * near[n - 1] + near[n - 2] + 1) >> 2);
            out[2 * n - 1] = near[n - 1];
        }
        else {   // 4:2:0: the nearer row weighs three quarters, then the nearer column
            sums.resize(n);
            for (std::uint32_t i = 0; i < n; ++i) sums[i] = 3 * near[i] + far[i];
            out[0] = static_cast<std::uint8_t>((4 * sums[0] + 8) >> 4);
            out[1] = static_cast<std::uint8_t>((3 * sums[0] + sums[1] + 7) >> 4);
            for (std::uint32_t i = 1; i + 1 < n; ++i) {
                out[2 * i]     = static_cast<std::uint8_t>((3 * sums[i] + sums[i - 1] + 8) >> 4);
                out[2 * i + 1] = static_cast<std::uint8_t>((3 * sums[i] + sums[i + 1] + 7) >> 4);
            }
            out[2 * n - 2] = static_cast<std::uint8_t>((3 * sums[n - 1] + sums[n - 2] + 8) >> 4);
            out[2 * n - 1] = static_cast<std::uint8_t>((4 * sums[n - 1] + 7) >> 4);
        }
    }

}   // namespace

Picture decodeJpeg(std::string_view file) {
    Decoder decoder{file};
    decoder.read();
    for (auto& c : decoder.components) {
        const std::size_t stride = std::size_t{c.across} * 8;
        c.samples.assign(stride * c.down * 8, 0);
        for (std::size_t y = 0; y < c.down; ++y)
            for (std::size_t x = 0; x < c.across; ++x) inverse(c.coefficients.data() + (y * c.across + x) * 64, c.quantization, c.samples.data() + y * 8 * stride + x * 8, stride);
        c.coefficients = {};
    }

    const std::uint32_t width = decoder.width, height = decoder.height;
    Picture             picture{width, height, std::vector<std::uint8_t>(std::size_t{width} * height * 3)};
    const std::size_t   count = decoder.components.size();
    // Three components are RGB when an Adobe marker says so or, without one or JFIF, when they are named R, G and B.
    const bool rgb = count == 3 && !decoder.jfif &&
                     (decoder.adobe == 0 || (decoder.adobe < 0 && decoder.components[0].id == 'R' && decoder.components[1].id == 'G' && decoder.components[2].id == 'B'));
    std::array<std::vector<std::uint8_t>, 3> rows;
    for (std::size_t i = 0; i < count; ++i) rows[i].resize(std::size_t{width} + 8);
    std::vector<int> sums;
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::size_t i = 0; i < count; ++i) {
            const Component& c = decoder.components[i];
            upsample(c, decoder.hmax, decoder.vmax, y, width, rows[i].data(), sums);
        }
        std::uint8_t* out = picture.rgb.data() + std::size_t{y} * width * 3;
        for (std::uint32_t x = 0; x < width; ++x, out += 3) {
            if (count == 1) out[0] = out[1] = out[2] = rows[0][x];
            else if (rgb)
                out[0] = rows[0][x], out[1] = rows[1][x], out[2] = rows[2][x];
            else {   // jdcolor.c: 16 bits after the point
                const int luma = rows[0][x], cb = rows[1][x] - 128, cr = rows[2][x] - 128;
                out[0] = static_cast<std::uint8_t>(std::clamp(luma + ((91881 * cr + 32768) >> 16), 0, 255));
                out[1] = static_cast<std::uint8_t>(std::clamp(luma + ((-22554 * cb - 46802 * cr + 32768) >> 16), 0, 255));
                out[2] = static_cast<std::uint8_t>(std::clamp(luma + ((116130 * cb + 32768) >> 16), 0, 255));
            }
        }
    }
    return picture;
}

}   // namespace lm::image
