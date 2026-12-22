// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: HIP compute device (AMD): weights in device memory, matrix products and the operations of the vision encoder.
// Thread: single (the engine serialises its calls) | Alloc: heap-init (arenas at load)
// LLM: The kernels are in hip/*.hip and follow the shaders of shaders/*.comp, order of sums included; no type of the HIP SDK comes here (lm.hip hides it), so this unit builds everywhere

module;
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
module lm.compute;
import lm.execution;
import lm.hip;
import lm.kernels;
import lm.layout;
import lm.timeline;
import lm.util;

namespace lm::compute {

namespace {

    /// Memory of the device or of the host, given back when it goes.
    class Memory {
    public:
        Memory() = default;
        static Memory onDevice(hip::Context& context, std::uint64_t bytes) { return {context, context.allocate(bytes), bytes, false}; }
        static Memory onHost(hip::Context& context, std::uint64_t bytes) { return {context, context.allocateHost(bytes), bytes, true}; }
        Memory(Memory&& other) noexcept { *this = std::move(other); }
        Memory& operator=(Memory&& other) noexcept {
            std::swap(owner, other.owner);
            std::swap(at, other.at);
            std::swap(size, other.size);
            std::swap(host, other.host);
            return *this;
        }
        ~Memory() {
            if (at == nullptr) return;
            if (host) owner->releaseHost(at);
            else owner->release(at);
        }
        explicit operator bool() const { return at != nullptr; }
        template <class T = std::uint8_t>
        T* as(std::uint64_t byteOffset = 0) const {
            return reinterpret_cast<T*>(static_cast<std::uint8_t*>(at) + byteOffset);
        }
        std::uint64_t bytes() const { return size; }

    private:
        Memory(hip::Context& context, void* memory, std::uint64_t bytes, bool onHostSide) : owner(&context), at(memory), size(bytes), host(onHostSide) {}
        hip::Context* owner = nullptr;
        void*         at    = nullptr;
        std::uint64_t size  = 0;
        bool          host  = false;
    };

    class HipDevice final : public Device {
    public:
        explicit HipDevice(std::unique_ptr<hip::Context> opened) : context(std::move(opened)) {
            rowsPerGroup = context->target().rowsPerGroup;
            main         = context->openStream();
            mainOver     = context->makeEvent();
            staging      = hostMemory(stagingBytes);
            inputs       = deviceMemory(std::uint64_t{ioFloats} * sizeof(float));
            results      = hostMemory(std::uint64_t{ioFloats} * sizeof(float));
        }
        ~HipDevice() override {
            try {
                finishMain();
            }
            catch (const std::exception&) {   // a lost device: what follows only gives back what the runtime still holds
            }
            context->dropEvent(mainOver);
            context->closeStream(main);
        }
        HipDevice(const HipDevice&)            = delete;
        HipDevice& operator=(const HipDevice&) = delete;

        // --- Matrices --------------------------------------------------------------------------------------------------

        MatrixId addMatrix(const std::uint16_t* weights, std::size_t rows, std::size_t columns) override {
            if (columns % 8 != 0) throw std::runtime_error("matrix width must be a multiple of 8");
            const Part whole{weights, matrixBytes(layout::Format::bf16, rows, columns)};
            return place(std::span(&whole, 1), rows, columns, Kind::bf16);
        }
        MatrixId addMatrixFp8(const std::uint8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns) override {
            if (columns % 32 != 0) throw std::runtime_error("the width of an FP8 matrix must be a multiple of 32");
            matrixBytes(layout::Format::fp8, rows, columns);
            const Part parts[] = {{codes, rows * columns}, {exponents, rows * (columns / 32)}};
            return place(parts, rows, columns, Kind::fp8);
        }
        MatrixId addMatrixBlocks(BlockFormat format, const std::uint8_t* blocks, std::size_t rows, std::size_t columns) override {
            const layout::Format layoutFormat = format == BlockFormat::q8_0 ? layout::Format::q8_0 : format == BlockFormat::q6_k ? layout::Format::q6_k : layout::Format::q4_k;
            if (rows == 0 || columns == 0 || columns % layout::blockOf(layoutFormat).weights != 0) throw std::runtime_error("the width of a matrix of blocks must be a whole number of blocks");
            const Part whole{blocks, matrixBytes(layoutFormat, rows, columns)};
            return place(std::span(&whole, 1), rows, columns, format == BlockFormat::q8_0 ? Kind::q8 : format == BlockFormat::q6_k ? Kind::q6 : Kind::q4);
        }
        MatrixId addData(const void* data, std::size_t bytes) override {
            const Part whole{data, bytes};
            return place(std::span(&whole, 1), 1, bytes, Kind::data);
        }

        void run(std::span<const Operation> operations) override {
            // An input given twice to matrices of the same width is sent once.
            struct Placed {
                const float*  x;
                std::uint32_t offset, columns;
            };
            std::vector<Placed>        placed;
            std::vector<std::uint32_t> from(operations.size()), to(operations.size());
            std::uint64_t              sent = 0, received = 0;
            for (std::size_t i = 0; i < operations.size(); ++i) {
                const Matrix& m     = matrices.at(operations[i].matrix.value);
                const auto    known = std::ranges::find_if(placed, [&](const Placed& p) { return p.x == operations[i].x && p.columns == m.columns; });
                if (known != placed.end()) from[i] = known->offset;
                else {
                    if (sent + m.columns > ioFloats) throw std::runtime_error("too many inputs in one submission");
                    from[i] = static_cast<std::uint32_t>(sent);
                    placed.push_back({operations[i].x, from[i], m.columns});
                    sent += m.columns;
                }
                if (received + m.rows > ioFloats) throw std::runtime_error("too many outputs in one submission");
                to[i] = static_cast<std::uint32_t>(received);
                received += m.rows;
            }
            begin();
            for (const Placed& p : placed) std::memcpy(staging.as<float>() + p.offset, p.x, std::size_t{p.columns} * sizeof(float));
            transfer(inputs.as<float>(), staging.as<float>(), sent);
            for (std::size_t i = 0; i < operations.size(); ++i) product(main, matrices[operations[i].matrix.value], nullptr, inputs.as<float>() + from[i], results.as<float>() + to[i]);
            finishImmediate();
            const double began = util::seconds();
            for (std::size_t i = 0; i < operations.size(); ++i) std::memcpy(operations[i].y, results.as<float>() + to[i], std::size_t{matrices[operations[i].matrix.value].rows} * sizeof(float));
            done.readback += util::seconds() - began;
        }

        // --- The vision encoder ----------------------------------------------------------------------------------------

        void matmul(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y) override {
            const std::uint64_t weightBytes = layout::multiply(rows, layout::multiply(columns, 2).value_or(UINT64_MAX)).value_or(UINT64_MAX);
            if (rows == 0 || columns == 0 || columns % 4 != 0 || weightBytes > encoderWeightBytes || rows * sizeof(float) > encoderIoBytes || columns * sizeof(float) > encoderIoBytes)
                throw std::runtime_error("unsupported matrix of the encoder");
            reserveEncoder();
            // A submission takes what fits the two regions, and no more work than a slow adapter does well within a second.
            const std::size_t fit = std::min<std::size_t>(encoderIoBytes / (std::max(rows, columns) * sizeof(float)), std::max<std::size_t>(32, encoderWork / (rows * columns)));
            for (std::size_t at = 0; at < count; at += fit) {
                const std::size_t part = std::min(fit, count - at);
                begin();
                if (at == 0) {
                    std::memcpy(encoderUpload.as(), weights, weightBytes);
                    context->copy(main, encoder.as(), encoderUpload.as(), weightBytes);
                }
                std::memcpy(encoderUpload.as(encoderWeightBytes), x + at * columns, part * columns * sizeof(float));
                context->copy(main, encoder.as(encoderWeightBytes), encoderUpload.as(encoderWeightBytes), part * columns * sizeof(float));
                launch(main, "encoderMatmul", groups(rows, 32), groups(part, 32), encoder.as<const void>(), encoder.as<const void>(encoderWeightBytes), encoder.as<void>(encoderWeightBytes + encoderIoBytes),
                       narrow(rows), narrow(columns), narrow(part));
                context->copy(main, encoderDownload.as(), encoder.as(encoderWeightBytes + encoderIoBytes), part * rows * sizeof(float));
                finishImmediate();
                std::memcpy(y + at * rows, encoderDownload.as(), part * rows * sizeof(float));
            }
        }

        void attend(const float* q, const float* k, const float* v, std::size_t count, std::size_t width, std::size_t headDim, float* out) override {
            const std::size_t head = count * headDim * sizeof(float);
            if (count == 0 || headDim == 0 || headDim % 4 != 0 || headDim > 256 || width % headDim != 0 || 3 * head > encoderIoBytes) throw std::runtime_error("unsupported attention of the encoder");
            reserveEncoder();
            const float        scale    = 1.0F / std::sqrt(static_cast<float>(headDim));
            const std::size_t  queries  = std::max<std::size_t>(64, encoderWork / (count * 2 * headDim));
            float* const       sent     = encoderUpload.as<float>(encoderWeightBytes);
            const float* const received = encoderDownload.as<float>();
            for (std::size_t at = 0; at < width; at += headDim) {
                const float* const from[3] = {q, k, v};
                begin();
                for (std::size_t m = 0; m < 3; ++m)
                    for (std::size_t n = 0; n < count; ++n) std::memcpy(sent + (m * count + n) * headDim, from[m] + n * width + at, headDim * sizeof(float));
                context->copy(main, encoder.as(encoderWeightBytes), encoderUpload.as(encoderWeightBytes), 3 * head);
                for (std::size_t first = 0; first < count; first += queries)
                    launch(main, "encoderAttend", narrow(std::min(queries, count - first)), 1, encoder.as<const void>(encoderWeightBytes), encoder.as<void>(encoderWeightBytes + encoderIoBytes), narrow(count),
                           narrow(headDim), narrow(first), scale);
                context->copy(main, encoderDownload.as(), encoder.as(encoderWeightBytes + encoderIoBytes), head);
                finishImmediate();
                for (std::size_t n = 0; n < count; ++n) std::memcpy(out + n * width + at, received + n * headDim, headDim * sizeof(float));
            }
        }

        void releaseEncoder() override {
            encoder         = {};
            encoderUpload   = {};
            encoderDownload = {};
        }

        // --- Programs and experts ----------------------------------------------------------------------------------------

        void                                 reserveWorkingMemory(std::size_t) override { absent(); }
        StoreId                              addStore(std::size_t) override { absent(); }
        void                                 run(const Program&) override { absent(); }
        execution::Ticket                    submit(const Program&) override { absent(); }
        bool                                 complete(const execution::Ticket&) override { absent(); }
        void                                 wait(const execution::Ticket&) override { absent(); }
        void                                 cancel(const execution::Ticket&) override { absent(); }
        std::array<double, Program::parts>   partSeconds() const override { return {}; }
        void                                 configureExperts(std::size_t, std::size_t, float, bool, std::uint32_t, bool) override { absent(); }
        bool                                 integerDotProduct() const override { return false; }
        std::uint32_t                        expertSlots() const override { return 0; }
        void                                 storeExperts(std::span<const ExpertUpload>) override { absent(); }
        execution::Ticket                    submitExperts(std::span<const std::uint32_t>, const float*) override { absent(); }
        void                                 collectExperts(float*) override { absent(); }

        timeline::DeviceActivity activity() override {
            idleSince = 0;
            return done;
        }
        Geometry geometry() const override {
            Geometry out;
            out.matrix = [this](MatrixId id) {
                const Matrix& m = matrices.at(id.value);
                return Geometry::Matrix{m.rows, m.columns, m.kind == Kind::q8 || m.kind == Kind::q6 || m.kind == Kind::q4};
            };
            return out;
        }
        std::uint64_t allocatedBytes() const override { return total; }
        std::string   name() const override { return context->device().name + " (HIP " + context->device().instructionSet + ")"; }

    private:
        enum class Kind : std::uint8_t { bf16, fp8, q8, q6, q4, data };
        struct Matrix {
            const void*   at = nullptr;
            std::uint32_t rows = 0, columns = 0;
            Kind          kind = Kind::bf16;
        };
        struct Arena {
            Memory        memory;
            std::uint64_t used = 0;
        };
        struct Part {
            const void* data;
            std::size_t bytes;
        };
        static constexpr std::uint64_t arenaBytes = std::uint64_t{1} << 30;
        // The buffer of the encoder: its weights, its inputs then its outputs.
        static constexpr std::size_t encoderWeightBytes = std::size_t{64} << 20;
        static constexpr std::size_t encoderIoBytes     = std::size_t{32} << 20;
        static constexpr std::size_t encoderWork        = std::size_t{4} << 30;   // products of one submission
        /// Floats a kernel copies faster than the copy engine starts.
        static constexpr std::uint64_t smallTransfer = std::uint64_t{1} << 18;

        [[noreturn]] static void absent() { throw std::runtime_error("the HIP backend does not compute this yet"); }

        static std::uint32_t narrow(std::size_t value) {
            const auto out = layout::narrow<std::uint32_t>(value);
            if (!out) throw std::runtime_error("a count beyond 32 bits");
            return *out;
        }
        static std::uint32_t groups(std::size_t items, std::size_t perGroup) { return narrow((items + perGroup - 1) / perGroup); }

        Memory deviceMemory(std::uint64_t bytes) {
            Memory out = Memory::onDevice(*context, bytes);
            if (!out) throw std::runtime_error("device memory exhausted");
            return out;
        }
        Memory hostMemory(std::uint64_t bytes) {
            Memory out = Memory::onHost(*context, bytes);
            if (!out) throw std::runtime_error("no locked host memory left");
            return out;
        }

        static std::size_t matrixBytes(layout::Format format, std::size_t rows, std::size_t columns) {
            const auto matrix = layout::layoutOf(format, rows, columns);
            const auto bytes  = matrix ? layout::sizeOf(*matrix) : std::nullopt;
            if (!bytes || !layout::narrow<std::uint32_t>(rows) || !layout::narrow<std::uint32_t>(columns) || !layout::narrow<std::size_t>(*bytes)) throw std::runtime_error("unsupported shape of a matrix");
            return static_cast<std::size_t>(*bytes);
        }

        /// Copies the parts of a matrix, one after the other, to the end of the last arena. An address has 64 bits here: a matrix is never cut.
        MatrixId place(std::span<const Part> parts, std::size_t rows, std::size_t columns, Kind kind) {
            std::uint64_t bytes = 0;
            for (const auto& part : parts) bytes += part.bytes;
            const std::uint64_t words = (bytes + 3) / 4 * 4;   // the kernels read whole words
            if (arenas.empty() || arenas.back().used + words > arenas.back().memory.bytes()) {
                Memory memory = Memory::onDevice(*context, std::max(words, arenaBytes));
                if (!memory) memory = deviceMemory(words);   // less than an arena is left
                arenas.push_back({std::move(memory), 0});
            }
            Arena&              arena = arenas.back();
            const std::uint64_t first = arena.used;
            std::uint64_t       at    = first;
            for (const auto& part : parts)
                for (std::size_t copied = 0; copied < part.bytes;) {
                    const std::size_t chunk = std::min<std::size_t>(stagingBytes, part.bytes - copied);
                    begin();
                    std::memcpy(staging.as(), static_cast<const std::uint8_t*>(part.data) + copied, chunk);
                    context->copy(main, arena.memory.as(at), staging.as(), chunk);
                    finishImmediate();
                    copied += chunk;
                    at += chunk;
                }
            arena.used += (bytes + 255) / 256 * 256;
            total += bytes;
            matrices.push_back({arena.memory.as(first), narrow(rows), narrow(columns), kind});
            return {static_cast<std::uint32_t>(matrices.size() - 1)};
        }

        void reserveEncoder() {
            if (encoderDownload) return;
            constexpr std::size_t sent = encoderWeightBytes + encoderIoBytes;
            encoder         = deviceMemory(sent + encoderIoBytes);
            encoderUpload   = hostMemory(sent);
            encoderDownload = hostMemory(encoderIoBytes);   // last: the buffers are whole
        }

        hip::Kernel kernel(const char* name) {
            const auto known = std::ranges::find(kernels, name, &std::pair<const char*, hip::Kernel>::first);   // by address: a name is one literal here
            if (known != kernels.end()) return known->second;
            return kernels.emplace_back(name, context->kernel(name)).second;
        }
        template <class... Arguments>
        void launch(hip::Stream stream, const char* name, std::uint32_t across, std::uint32_t down, Arguments... arguments) {
            void* const pointers[] = {const_cast<void*>(static_cast<const void*>(&arguments))...};
            context->launch(stream, kernel(name), across, down, pointers);
        }

        /// y = W x. `flag`: see hip/common.hip.
        void product(hip::Stream stream, const Matrix& m, const void* flag, const float* x, float* y) {
            switch (m.kind) {
            case Kind::bf16: launch(stream, "matvecBf16", groups(m.rows, rowsPerGroup), 1, flag, m.at, x, y, m.rows, m.columns); return;
            case Kind::fp8: launch(stream, "matvecFp8", groups(m.rows, rowsPerGroup), 1, flag, m.at, x, y, m.rows, m.columns); return;
            case Kind::q8: launch(stream, "matvecQ8", groups(m.rows, 64), 1, flag, m.at, x, y, m.rows, m.columns); return;
            case Kind::q6: launch(stream, "matvecQ6", groups(m.rows, 64), 1, flag, m.at, x, y, m.rows, m.columns); return;
            case Kind::q4: launch(stream, "matvecQ4", groups(m.rows, 64), 1, flag, m.at, x, y, m.rows, m.columns); return;
            case Kind::data: throw std::runtime_error("constants are not a matrix");
            }
        }
        void transfer(float* to, const float* from, std::uint64_t floats) {
            if (floats == 0) return;
            if (floats > smallTransfer) context->copy(main, to, from, floats * sizeof(float));
            else launch(main, "copyWords", groups(floats, 64), 1, static_cast<const void*>(from), static_cast<void*>(to), narrow(floats));
        }

        // --- Submissions waited for at once -----------------------------------------------------------------------------

        void begin() {
            finishMain();
            recordingSince = util::seconds();
        }
        void finishImmediate() {
            context->record(main, mainOver);
            mainBusy = true;
            const double sent = util::seconds();
            done.recording += sent - recordingSince;
            if (idleSince > 0) done.idle += sent - idleSince;
            ++done.immediate;
            finishMain();
            done.immediateWait += util::seconds() - sent;
        }
        void finishMain() {
            if (!mainBusy) return;
            context->wait(mainOver);
            mainBusy  = false;
            idleSince = util::seconds();
        }

        std::unique_ptr<hip::Context>                    context;
        std::vector<std::pair<const char*, hip::Kernel>> kernels;
        hip::Stream                                      main     = nullptr;
        hip::Event                                       mainOver = nullptr;
        bool                                             mainBusy = false;
        std::uint32_t                                    rowsPerGroup = 64;
        Memory                                           staging, inputs, results;
        Memory                                           encoder, encoderUpload, encoderDownload;
        std::vector<Arena>                               arenas;
        std::vector<Matrix>                              matrices;
        std::uint64_t                                    total = 0;
        timeline::DeviceActivity                         done;
        double                                           recordingSince = 0, idleSince = 0;
    };

}   // namespace

std::unique_ptr<Device> openHip(int hipIndex) {
    return std::make_unique<HipDevice>(hip::openContext(hipIndex));
}

}   // namespace lm::compute
