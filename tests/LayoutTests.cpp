// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the checked sizes, file windows, matrix layouts and aligned views: offsets around an alignment, overflow, truncation and sentinels; on request, what packed layouts cost.
// Thread: main thread | Alloc: heap
// LLM: The offsets 0, 1, 4, A-1 and A are the cases issue #197 names; keep them

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.kernels;
import lm.layout;
import lm.model;

using namespace webfront::bdd;

#include "Adapters.hpp"
namespace layout = lm::layout;

namespace {

constexpr std::uint64_t largest = std::numeric_limits<std::uint64_t>::max();

const Scenario checkedSizes{"Sizes that do not fit are reported, never truncated", [] {
    given("sums, products, roundings and narrowings at the limits of their types", [] {
        then("each gives its exact value or nothing", [] {
            expect(layout::add(largest - 1, 1) == largest && !layout::add(largest, 1), "a sum");
            expect(layout::multiply(largest, 1) == largest && !layout::multiply(largest / 2 + 1, 2) && layout::multiply(0, largest) == 0, "a product");
            expect(!layout::alignUp(8, 0) && !layout::common(0, 4) && !layout::common(4, 0), "an alignment of zero is refused");
            expect(layout::alignUp(6000, 128) == 6016 && layout::alignUp(6016, 128) == 6016 && !layout::alignUp(largest - 1, 4096), "rounding up");
            expect(layout::common(4, 4096) == 4096 && layout::common(34, 4) == 68 && !layout::common(largest, largest - 1), "the common alignment");
            expect(layout::narrow<std::uint32_t>(0xFFFFFFFFULL) == 0xFFFFFFFFU && !layout::narrow<std::uint32_t>(0x100000000ULL), "narrowing to a shader word");
        });
    });
}};

const Scenario fileWindows{"A file window holds its slice at every offset around the alignment", [] {
    given("slices of 6000 bytes at the offsets 0, 1, 4, A-1 and A of a file read by blocks of A = 4096", [] {
        then("the window is aligned, the slice starts at its prefix and a short read is complete as long as the slice arrived", [] {
            constexpr std::uint64_t a = 4096, bytes = 6000;
            for (const std::uint64_t offset : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{4}, a - 1, a}) {
                const auto w = layout::window(offset, bytes, a);
                expect(w.has_value(), "a window");
                expect(w->offset % a == 0 && w->length % a == 0, "aligned on both ends");
                expect(w->offset + w->prefix == offset && w->prefix < a, "the slice starts at the prefix");
                expect(w->needed == w->prefix + bytes && w->needed <= w->length, "what must arrive");
                expect(w->covered(w->needed) && !w->covered(w->needed - 1), "one byte less is a truncation");
            }
            const auto example = layout::window(4100, bytes, a);
            expect(example->offset == 4096 && example->length == 8192 && example->prefix == 4 && example->needed == 6004, "the example of docs/inference/placement.md");
            expect(!layout::window(largest - 10, 20, a) && !layout::window(1, largest - 1, a) && !layout::window(0, 1, 0), "an end that does not fit");
        });
    });
}};

const Scenario byteSlices{"A byte slice never leaves its buffer", [] {
    given("a buffer of sixteen bytes", [] {
        then("a slice inside it is given, one that reaches beyond is not, even when the end wraps around", [] {
            const std::vector<std::uint8_t> bytes(16, 7);
            expect(layout::slice(bytes, 4, 12).has_value() && layout::slice(bytes, 16, 0).has_value(), "up to the end");
            expect(!layout::slice(bytes, 4, 13) && !layout::slice(bytes, 17, 0) && !layout::slice(bytes, 8, largest - 4), "beyond the end");
        });
    });
}};

const Scenario matrixLayouts{"Matrix layouts give the planes of each format", [] {
    given("matrices of 3 rows and 512 columns, compact and padded to 128 bytes", [] {
        then("data and scale planes have the sizes of the checkpoint, and padding is counted", [] {
            using layout::Format;
            const auto size = [](Format f, std::uint64_t alignment) { return *layout::sizeOf(*layout::layoutOf(f, 3, 512, alignment)); };
            expect(size(Format::bf16, 1) == 3 * 1024, "BF16");
            expect(size(Format::fp8, 1) == 3 * (512 + 16), "FP8 and its exponents");
            expect(size(Format::mxfp4, 1) == 3 * (256 + 16), "MXFP4 and its exponents");
            expect(size(Format::q8_0, 1) == 3 * 16 * 34 && size(Format::q6_k, 1) == 3 * 2 * 210 && size(Format::q4_k, 1) == 3 * 2 * 144, "GGUF blocks");
            const auto padded = *layout::layoutOf(Format::q4_k, 3, 512, 128);
            expect(padded.data.rowBytes == 288 && padded.data.stride == 384 && !padded.scales.present(), "a padded row");
            const auto planes = *layout::layoutOf(Format::mxfp4, 3, 512, 128);
            expect(planes.scales.offset == 3 * 256 && planes.scales.stride == 128, "the scales follow the codes");
            expect(!layout::layoutOf(Format::fp8, 3, 48) && !layout::layoutOf(Format::q6_k, 3, 128), "a partial block");
            expect(!layout::layoutOf(Format::bf16, 0, 8) && !layout::layoutOf(Format::bf16, 8, 8, 0), "nothing to lay out");
            expect(layout::sizeOf({Format::bf16, 2, 8, {64, 2, 16, 16}, {}}) == 96, "the offset of the data counts");
            expect(!layout::sizeOf({Format::bf16, 2, 8, {0, largest, 16, 16}, {}}) && !layout::sizeOf({Format::fp8, 1, 32, {0, 1, 32, 32}, {largest - 8, 1, 1, 16}}), "a size that does not fit");
            expect(!layout::layoutOf(Format::bf16, largest / 4, 8) && !layout::layoutOf(Format::bf16, 1, largest), "a matrix too large for a size");
        });
    });
}};

const Scenario viewChecks{"A view is refused when its address, pitch or last transaction is wrong", [] {
    given("planes checked at the base offsets 0, 1, 4, A-1 and A of a binding aligned on A = 256", [] {
        then("the effective address decides, and the last transaction must stay within the capacity", [] {
            using layout::Fault;
            constexpr std::uint64_t a = 256;
            const layout::Plane     rows{0, 4, 40, 64}, wide{0, 4, 40, a};
            for (const std::uint64_t base : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{4}, a - 1, a}) {
                expect(layout::check(wide, base, 4096, a, 4) == (base % a == 0 ? Fault::none : Fault::misaligned), "the base decides for an aligned pitch");
                expect(layout::check(rows, base, 4096, 4, 4) == (base % 4 == 0 ? Fault::none : Fault::misaligned), "words ask a multiple of four");
            }
            expect(layout::check(rows, 0, 4096, a, 4) == Fault::misaligned, "a pitch of 64 bytes is not one of 256");
            expect(layout::check({1, 4, 40, 64}, 3, 4096, 4, 4) == Fault::none, "base and offset are added before they are checked");
            expect(layout::check(rows, 0, 3 * 64 + 40, 4, 4) == Fault::none, "the last row ends at the capacity");
            expect(layout::check(rows, 0, 3 * 64 + 39, 4, 4) == Fault::outOfBounds, "one byte short");
            expect(layout::check(rows, 0, 3 * 64 + 40, 4, 32) == Fault::outOfBounds, "a wider transaction reads past the row");
            expect(layout::check(rows, 0, 3 * 64 + 64, 4, 32) == Fault::none, "and needs that tail");
            expect(layout::check({0, 2, 40, 39}, 0, 4096, 1, 1) == Fault::pitch, "rows closer than they are wide");
            expect(layout::check({0, 0, 40, 64}, 0, 4096, 1, 1) == Fault::empty && layout::check(rows, 0, 4096, 0, 4) == Fault::empty, "nothing to check");
            expect(layout::check({0, largest / 8, 40, 64}, 0, largest, 1, 1) == Fault::overflow, "a pitch times its rows");
            expect(layout::check({largest - 8, 1, 16, 16}, 0, largest, 1, 1) == Fault::overflow, "an offset plus its row");
            expect(layout::check(rows, largest - 16, largest, 1, 1) == Fault::overflow, "a base plus the last byte");

            auto matrix = *layout::layoutOf(layout::Format::mxfp4, 4, 64);
            expect(layout::check(matrix, 0, *layout::sizeOf(matrix), 1, 1) == Fault::none, "a compact matrix fits its own size");
            expect(layout::check(matrix, 0, *layout::sizeOf(matrix) - 1, 1, 1) == Fault::outOfBounds, "truncated data");
            matrix.scales.offset += 1;
            expect(layout::check(matrix, 0, 4096, 4, 4) == Fault::misaligned, "unaligned scales");
            matrix.scales.offset = 8;
            expect(layout::check(matrix, 0, 4096, 1, 1) == Fault::overlap, "scales over the codes");
            matrix = *layout::layoutOf(layout::Format::mxfp4, 4, 64, 64);
            matrix.scales.offset = 3 * 64 + 32;   // right after the last useful byte, inside the padding of the last row
            expect(layout::check(matrix, 0, 4096, 1, 1) == Fault::overlap, "scales in the padding the data owns");
            matrix = *layout::layoutOf(layout::Format::mxfp4, 4, 64);
            matrix.columns = 80;
            expect(layout::check(matrix, 0, 4096, 1, 1) == Fault::partialBlock, "a width that is no whole block");
            matrix.columns = 128;
            expect(layout::check(matrix, 0, 4096, 1, 1) == Fault::shape, "planes of another width");
        });
    });
}};

const Scenario repackKeepsSentinels{"Repacking rows writes their padding and nothing around them", [] {
    given("rows of 34 bytes repacked to a pitch of 64 bytes in a buffer filled with sentinels", [] {
        then("every row arrives, its padding is zero, and the sentinels before and after are intact", [] {
            constexpr std::size_t     rows = 5, row = 34, pitch = 64, guard = 24;
            std::vector<std::uint8_t> source(rows * row);
            std::iota(source.begin(), source.end(), std::uint8_t{1});
            std::vector<std::uint8_t> destination(guard + rows * pitch + guard, 0xA5);
            const layout::Plane       from{0, rows, row, row}, to{0, rows, row, pitch};
            const auto                inside = std::span(destination).subspan(guard, rows * pitch);
            expect(layout::repack(source, from, inside, to), "the rows fit");
            for (std::size_t r = 0; r < rows; ++r) {
                expect(std::equal(source.begin() + static_cast<std::ptrdiff_t>(r * row), source.begin() + static_cast<std::ptrdiff_t>((r + 1) * row), inside.begin() + static_cast<std::ptrdiff_t>(r * pitch)), "a row");
                expect(std::all_of(inside.begin() + static_cast<std::ptrdiff_t>(r * pitch + row), inside.begin() + static_cast<std::ptrdiff_t>((r + 1) * pitch), [](std::uint8_t b) { return b == 0; }), "its padding");
            }
            const auto sentinel = [](std::uint8_t b) { return b == 0xA5; };
            expect(std::all_of(destination.begin(), destination.begin() + guard, sentinel) && std::all_of(destination.end() - guard, destination.end(), sentinel), "the sentinels");

            std::fill(destination.begin(), destination.end(), std::uint8_t{0xA5});
            const auto exact = std::span(destination).subspan(guard, (rows - 1) * pitch + row);
            expect(layout::repack(source, from, exact, to), "a destination that ends with the last row");
            expect(std::all_of(destination.begin() + static_cast<std::ptrdiff_t>(guard + exact.size()), destination.end(), sentinel), "no padding beyond it");

            std::fill(destination.begin(), destination.end(), std::uint8_t{0xA5});
            expect(!layout::repack(std::span(source).first(source.size() - 1), from, inside, to), "a truncated source");
            expect(!layout::repack(source, from, inside.first(exact.size() - 1), to), "a destination too short");
            expect(!layout::repack(source, {0, rows - 1, row, row}, inside, to), "planes of different shapes");
            std::vector<std::uint8_t> shared(rows * pitch, 0xA5);
            expect(!layout::repack(std::span(shared).first(rows * row), from, shared, to), "buffers that share memory");
            expect(std::all_of(shared.begin(), shared.end(), sentinel), "and it is left as it was");
            expect(std::all_of(destination.begin(), destination.end(), sentinel), "a refused copy writes nothing");
        });
    });
}};

const Scenario alignedViews{"A typed view of bytes at any offset reads them, copied only when the address does not suit", [] {
    given("sixteen bytes viewed for 32-bit values at the offsets 0, 1, 4, A-1 and A of a buffer aligned on 8", [] {
        then("an address that suits is given as it is, another is copied once and counted", [] {
            alignas(8) std::uint8_t buffer[64];
            std::iota(std::begin(buffer), std::end(buffer), std::uint8_t{0});
            layout::AlignedViews views;
            std::uint64_t        copied = 0;
            for (const std::size_t offset : {0, 1, 4, 3}) {
                const auto* given = views.view({buffer + offset, 16}, 4);
                expect(reinterpret_cast<std::uintptr_t>(given) % 4 == 0 && std::equal(given, given + 16, buffer + offset), "the same bytes on a multiple of four");
                if (offset % 4 == 0) expect(given == buffer + offset, "no copy of a view that suits");
                else copied += 16;
                expect(views.copiedBytes() == copied, "the copies are counted");
            }
            const auto* first = views.view({buffer + 1, 16}, 4);
            views.view({buffer + 5, 16}, 8);
            expect(std::equal(first, first + 16, buffer + 1), "an earlier copy stays");
            bool refused = false;
            try {
                views.view({buffer, 16}, 64);
            }
            catch (const std::runtime_error&) {
                refused = true;
            }
            expect(refused, "no copy promises more than it can give");
        });
    });
}};

const Scenario tensorRanges{"A safetensors header whose ranges contradict its shapes is refused", [] {
    given("headers with reversed, negative or short data_offsets and a shape too large for any file", [] {
        then("each is refused, a consistent one and an unknown type are read", [] {
            const auto parse = [](const std::string& entry) {
                const std::string             json = "{\"t\":" + entry + "}";
                std::string                   data(8, '\0');
                data[0] = static_cast<char>(json.size());
                std::vector<lm::model::Tensor> tensors;
                try {
                    return lm::model::parseSafetensorsHeader(data + json, 0, tensors) != 0 && tensors.size() == 1;
                }
                catch (const std::runtime_error&) {
                    return false;
                }
            };
            expect(parse(R"({"dtype":"F32","shape":[2,3],"data_offsets":[0,24]})"), "a consistent tensor");
            expect(parse(R"({"dtype":"U64","shape":[2],"data_offsets":[0,16]})"), "a type without a name here");
            expect(!parse(R"({"dtype":"F32","shape":[2,3],"data_offsets":[24,0]})"), "reversed offsets");
            expect(!parse(R"({"dtype":"F32","shape":[2,3],"data_offsets":[-4,20]})"), "a negative offset");
            expect(!parse(R"({"dtype":"F32","shape":[2,3],"data_offsets":[0,23]})"), "data one byte short");
            expect(!parse(R"({"dtype":"F32","shape":[-2,3],"data_offsets":[0,24]})"), "a negative dimension");
            expect(!parse(R"({"dtype":"BF16","shape":[4294967296,4294967296],"data_offsets":[0,2]})"), "a shape whose size wraps around");
        });
    });
}};

const Scenario atomRanges{"Ranges of memory that is not coherent cover whole atoms and stay in the allocation", [] {
    given("writes at the offsets 0, 1, 4, A-1 and A of an allocation of 1000 bytes with atoms of A = 64", [] {
        then("each range starts and ends on an atom, or at the end of the allocation, and covers the bytes written", [] {
            constexpr std::uint64_t a = 64, capacity = 1000;
            for (const std::uint64_t offset : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{4}, a - 1, a}) {
                const auto range = layout::atomRange(offset, 100, a, capacity);
                expect(range && range->offset % a == 0 && range->offset <= offset && offset + 100 <= range->offset + range->length, "the bytes are covered");
                expect((range->offset + range->length) % a == 0, "whole atoms");
            }
            const auto last = layout::atomRange(990, 10, a, capacity);
            expect(last->offset == 960 && last->length == 40, "cut at the end of the allocation");
            expect(!layout::atomRange(990, 11, a, capacity) && !layout::atomRange(0, 0, a, capacity) && !layout::atomRange(0, 1, 0, capacity) && !layout::atomRange(largest, 2, a, largest), "bytes that are not there");
        });
    });
}};

// The best of several passes, in milliseconds: a disturbance can only slow one down.
template <class Pass>
double fastest(const Pass& pass) {
    double best = 1e12;
    for (int i = 0; i < 12; ++i) {
        const auto start = std::chrono::steady_clock::now();
        pass();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    return best;
}

/// One line of the report: what a form costs to make, what one product with it takes, and from how many products it pays.
void report(const char* form, std::size_t bytes, std::size_t baseline, double made, double product, double compactProduct) {
    std::printf("| %s | %.2f | %+.1f %% | %.2f | %.3f |", form, static_cast<double>(bytes) / (1 << 20), 100.0 * (static_cast<double>(bytes) / static_cast<double>(baseline) - 1.0), made, product);
    if (made <= 0) std::printf(" - |\n");
    else if (product < compactProduct) std::printf(" %.0f |\n", made / (compactProduct - product) + 1);
    else std::printf(" never |\n");
}

// Measures, it does not judge: nothing here can fail a build. The figures are in docs/inference/dispositions.md.
const Scenario packedCosts{"Cost and break-even of packed layouts against compact BF16", [] {
    const bool asked = std::getenv("LOCALMIND_TEST_TIMING") != nullptr;
    given("a BF16 matrix of 4096 x 4096, its FP8 form, rows on wider pitches and a misaligned copy", [&] {
        then("bytes, the time to make each form and the time of a product are printed", [&] {
            if (!asked) skip("LOCALMIND_TEST_TIMING is not set");
            constexpr std::size_t      rows = 4096, columns = 4096, weights = rows * columns;
            std::mt19937               random(61);
            std::vector<std::uint16_t> compact(weights);
            for (auto& w : compact) w = static_cast<std::uint16_t>(0x3C00 + random() % 0x100);   // between 2^-7 and 2^-6
            const std::vector<float>  scales(weights / 32, 1.0F / 16), x(columns, 0.5F);
            std::vector<float>        y(rows);
            std::vector<std::uint8_t> codes(weights), exponents(weights / 32);
            const std::size_t         baseline = weights * 2;
            const std::span           bytes(reinterpret_cast<const std::uint8_t*>(compact.data()), baseline);

            const double plain  = fastest([&] { lm::kernels::matvecBf16(compact.data(), rows, columns, x.data(), y.data()); });
            const double pack   = fastest([&] { expect(lm::kernels::packFp8(compact.data(), scales.data(), rows, columns, codes.data(), exponents.data()), "packed"); });
            const double packed = fastest([&] { lm::kernels::matvecFp8(codes.data(), exponents.data(), rows, columns, x.data(), y.data()); });
            std::printf("| CPU | MiB | against compact | made in ms | product in ms | pays from |\n|---|---|---|---|---|---|\n");
            report("compact BF16, mapped", baseline, baseline, 0, plain, plain);
            report("FP8", weights + weights / 32, baseline, pack, packed, plain);

            // A pitch changes what is stored, not what the CPU kernels read: they take compact rows.
            for (const std::size_t pitch : {std::size_t{64}, std::size_t{4096}}) {
                const auto                from = layout::layoutOf(layout::Format::bf16, rows, columns), to = layout::layoutOf(layout::Format::bf16, rows, columns + 8, pitch);
                const auto                wide = layout::Plane{0, rows, columns * 2, to->data.stride};
                std::vector<std::uint8_t> repacked(static_cast<std::size_t>(rows * wide.stride));
                const double              copy = fastest([&] { expect(layout::repack(bytes, from->data, repacked, wide), "repacked"); });
                std::printf("repacked to a pitch of %llu bytes: %+.1f %% bytes, %.2f ms\n", static_cast<unsigned long long>(wide.stride), 100.0 * (static_cast<double>(repacked.size()) / static_cast<double>(baseline) - 1.0), copy);
            }

            std::vector<std::uint8_t> shifted(baseline + 1);
            std::copy(bytes.begin(), bytes.end(), shifted.begin() + 1);
            const double copied = fastest([&] {
                lm::layout::AlignedViews views;
                expect(views.view(std::span<const std::uint8_t>(shifted).subspan(1), 2) != nullptr, "copied");
            });
            std::printf("private aligned copy of a misaligned tensor: +100 %% bytes, %.2f ms, once\n", copied);

            if (lm::compute::available())
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software) continue;
                    const auto device = gpu.open();
                    // Every upload takes fresh memory of the adapter: three of each.
                    double                upload = 1e12, uploadFp8 = 1e12;
                    lm::compute::MatrixId id, idFp8;
                    for (int i = 0; i < 3; ++i) {
                        auto start = std::chrono::steady_clock::now();
                        id         = device->addMatrix(compact.data(), rows, columns);
                        upload     = std::min(upload, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
                        start      = std::chrono::steady_clock::now();
                        idFp8      = device->addMatrixFp8(codes.data(), exponents.data(), rows, columns);
                        uploadFp8  = std::min(uploadFp8, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
                    }
                    const auto product = [&](lm::compute::MatrixId m) {
                        const lm::compute::Operation one[1] = {{m, x.data(), y.data()}};
                        return fastest([&] { device->run(one); });
                    };
                    const double onBf16 = product(id), onFp8 = product(idFp8);
                    std::printf("| %s | MiB | against compact | made in ms | product in ms | pays from |\n|---|---|---|---|---|---|\n", gpu.name.c_str());
                    report("compact BF16 through staging", baseline, baseline, 0, onBf16, onBf16);
                    report("FP8 (packing and upload)", weights + weights / 32, baseline, pack + uploadFp8 - upload, onFp8, onBf16);
                    std::printf("upload through the staging buffer: BF16 %.2f ms, FP8 %.2f ms\n", upload, uploadFp8);
                }
        });
    });
}};

const Scenario uploadRoutes{"Every route from a host arena to the device gives the bytes of the arena", [] {
    given("every Vulkan adapter of the machine", [] {});
    then("each route either transfers them exactly or says why it cannot", [] {
        const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
        const bool timing      = std::getenv("LOCALMIND_TEST_TIMING") != nullptr;
        int        tested      = 0;
        for (const auto& gpu : lm::hw::enumerateVulkan()) {
            if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
            // The size of an expert of Mistral 5 Nano and of a large part of a weight upload, when timed.
            for (const std::uint64_t bytes : timing ? std::vector<std::uint64_t>{3456 << 10, std::uint64_t{64} << 20} : std::vector<std::uint64_t>{(1 << 20) + 4}) {
                const auto routes = lm::hw::measureUploadRoutes(gpu.vulkanIndex, bytes, timing ? 64 : 3);
                expect(routes.size() == 3 && routes[0].available, "the path of the engine is measured");
                for (const auto& route : routes) {
                    expect(route.available ? route.exact && route.p50Seconds > 0 : !route.reason.empty(), "exact bytes, or a reason");
                    if (!timing) continue;
                    constexpr const char* names[] = {"staging, pageable", "staging, locked", "imported pages"};
                    if (route.available)
                        std::printf("| %s | %llu KiB | %s | p50 %.3f ms | p95 %.3f ms | %.2f GB/s | setup %.2f ms |\n", gpu.name.c_str(), static_cast<unsigned long long>(bytes >> 10), names[static_cast<int>(route.route)],
                                    1000 * route.p50Seconds, 1000 * route.p95Seconds, static_cast<double>(bytes) / route.p50Seconds / 1e9, 1000 * route.setupSeconds);
                    else std::printf("| %s | %s | %s |\n", gpu.name.c_str(), names[static_cast<int>(route.route)], route.reason.c_str());
                }
            }
            ++tested;
        }
        if (softwareGpu) expect(tested > 0, "a Vulkan adapter is found for the software job");
        else if (tested == 0) skip("no hardware GPU");
    });
}};

}   // namespace
