// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: HIP compute device (AMD): weights in device memory, matrix products, routed experts and the operations of the vision encoder.
// Thread: single (the engine serialises its calls) | Alloc: heap-init (arenas at load)
// LLM: The kernels are in hip/*.hip and follow the shaders of shaders/*.comp, order of sums included; no type of the HIP SDK comes here (lm.hip hides it), so this unit builds everywhere

module;
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>
module lm.compute;
import lm.execution;
import lm.hip;
import lm.kernels;
import lm.layout;
import lm.segment;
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

    class HipDevice final : public Device, private execution::Driver {
    public:
        explicit HipDevice(std::unique_ptr<hip::Context> opened) : context(std::move(opened)) {
            rowsPerGroup = context->target().rowsPerGroup;
            main         = context->openStream();
            mainOver     = context->makeEvent();
            staging      = hostMemory(stagingBytes);
            inputs       = deviceMemory(std::uint64_t{ioFloats} * sizeof(float));
            results      = hostMemory(std::uint64_t{ioFloats} * sizeof(float));
            activations  = deviceMemory(std::uint64_t{maxActivations} * activationEntries * sizeof(float));
        }
        ~HipDevice() override {
            try {
                tickets.drain();
                finishMain();
            }
            catch (const std::exception&) {   // a lost device: what follows only gives back what the runtime still holds
            }
            context->dropEvent(expertOver);
            context->closeStream(expertStream);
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

        bool complete(const execution::Ticket& ticket) override {
            if (ticket.value == 0) return true;
            const auto state = tickets.poll(ticket);
            if (!state) throw std::runtime_error(state.error().what);
            return *state == execution::Status::complete;
        }
        void wait(const execution::Ticket& ticket) override {
            if (ticket.value == 0) return;
            if (const auto over = tickets.wait(ticket); !over) throw std::runtime_error(over.error().what);
        }
        void cancel(const execution::Ticket& ticket) override {
            if (ticket.value == 0) return;
            tickets.cancel(ticket);
            if (ticket == expertTicket) {   // collectExperts() then gives nothing
                pendingExperts = 0;
                expertTicket   = {};
            }
        }

        void                                 reserveWorkingMemory(std::size_t) override { absent(); }
        StoreId                              addStore(std::size_t) override { absent(); }
        void                                 run(const Program&) override { absent(); }
        execution::Ticket                    submit(const Program&) override { absent(); }
        std::array<double, Program::parts>   partSeconds() const override { return {}; }

        bool          integerDotProduct() const override { return context->target().integerDot; }
        std::uint32_t expertSlots() const override { return slotCount; }

        void configureExperts(std::size_t latentSize, std::size_t hiddenSize, float clamp, bool quantizeActivation, std::uint32_t slots, bool integer) override {
            if (!expertArenas.empty()) throw std::runtime_error("the expert cache is already configured");
            if (integer && !integerDotProduct()) throw std::runtime_error("the adapter has no packed integer dot products");
            // Of what a slot takes, computed wide: a geometry whose words do not fit the staging buffer is refused.
            if (latentSize == 0 || hiddenSize == 0 || latentSize % 32 != 0 || hiddenSize % 32 != 0 || latentSize > ioFloats / maxBatch || hiddenSize > stagingBytes / latentSize)
                throw std::runtime_error("unsupported expert geometry");
            const auto latentWide = static_cast<std::uint32_t>(latentSize), hiddenWide = static_cast<std::uint32_t>(hiddenSize);
            const std::uint32_t codes = hiddenWide * latentWide / 8, scales = codes / 16;   // words of one matrix: 4 bits per weight, a byte per 32
            const std::uint64_t slotBytes = 2 * std::uint64_t{codes + scales} * 4;
            if (slotBytes > stagingBytes) throw std::runtime_error("an expert is larger than the transfer buffer");
            integerExperts = integer, quantize = quantizeActivation;
            latent = latentWide, hidden = hiddenWide, codeWords = codes, scaleWords = scales;
            first        = {0, codes, hidden, latent / 32};
            second       = {codes + scales, 2 * codes + scales, latent, hidden / 32};
            expertTable  = activationTable(clamp);
            expertInputs = hostMemory(latent * sizeof(float) + maxBatch * sizeof(std::uint32_t));
            expertOutputs = hostMemory(std::uint64_t{maxBatch} * latent * sizeof(float));
            // The input and the slots, as the host sends them; then per expert its hidden activation, raw and quantised, and its output; then
            // the int8 latent and its scales (the hidden ones take the place of the FP8 ones).
            scratch      = deviceMemory((2 * std::uint64_t{latent} + maxBatch + maxBatch * (2 * std::uint64_t{hidden} + latent)) * sizeof(float));
            arenaTable   = deviceMemory(Program::maxExpertArenas * sizeof(void*));
            expertStream = context->openStream();
            expertOver   = context->makeEvent();
            slotsPerArena = static_cast<std::uint32_t>(arenaBytes / slotBytes);
            while (slotCount < slots && expertArenas.size() < Program::maxExpertArenas) {
                const std::uint32_t wanted = std::min(slotsPerArena, slots - slotCount);
                Memory              arena  = Memory::onDevice(*context, wanted * slotBytes);
                if (!arena) break;   // the device memory is full: the cache is as large as it could get
                expertArenas.push_back(std::move(arena));
                slotCount += wanted;
                total += wanted * slotBytes;
            }
            begin();
            for (std::size_t a = 0; a < expertArenas.size(); ++a) staging.as<const void*>()[a] = expertArenas[a].as();
            if (!expertArenas.empty()) context->copy(main, arenaTable.as(), staging.as(), expertArenas.size() * sizeof(void*));
            finishImmediate();
        }

        void storeExperts(std::span<const ExpertUpload> uploads) override {
            const std::size_t matrixCodes = std::size_t{codeWords} * 4, matrixScales = std::size_t{scaleWords} * 4, slotBytes = 2 * (matrixCodes + matrixScales);
            if (uploads.empty()) return;
            if (std::ranges::any_of(uploads, [this](const ExpertUpload& u) { return u.slot >= slotCount; })) throw std::runtime_error("no such expert slot");
            const std::size_t perBatch = stagingBytes / slotBytes;
            for (std::size_t done_ = 0; done_ < uploads.size(); done_ += perBatch) {
                const std::size_t count = std::min(perBatch, uploads.size() - done_);
                begin();
                for (std::size_t i = 0; i < count; ++i) {
                    const ExpertUpload& u  = uploads[done_ + i];
                    std::uint8_t* const to = staging.as(i * slotBytes);
                    std::memcpy(to, u.w1, matrixCodes);
                    std::memcpy(to + matrixCodes, u.scale1, matrixScales);
                    std::memcpy(to + matrixCodes + matrixScales, u.w2, matrixCodes);
                    std::memcpy(to + 2 * matrixCodes + matrixScales, u.scale2, matrixScales);
                    context->copy(main, expertArenas[u.slot / slotsPerArena].as(u.slot % slotsPerArena * std::uint64_t{slotBytes}), to, slotBytes);
                }
                finishImmediate();
            }
        }

        execution::Ticket submitExperts(std::span<const std::uint32_t> slots, const float* latentInput) override {
            if (slots.size() > maxBatch) throw std::runtime_error("too many experts in one submission");
            pendingExperts = 0;   // of a submission nobody collected: its outputs are not wanted
            expertTicket   = {};
            if (slots.empty()) return {};
            if (std::ranges::any_of(slots, [this](std::uint32_t slot) { return slot >= slotCount; })) throw std::runtime_error("no such expert slot");
            auto run       = std::make_shared<ExpertRun>();
            run->slots     = slots;
            run->latent    = latentInput;
            expertTicket   = dispatchTicket(expertQueue, std::move(run));
            pendingExperts = static_cast<std::uint32_t>(slots.size());
            return expertTicket;
        }

        void collectExperts(float* out) override {
            if (pendingExperts == 0) return;
            if (const auto over = tickets.wait(expertTicket); !over) throw std::runtime_error(over.error().what);
            const double began = util::seconds();
            std::memcpy(out, expertOutputs.as(), std::size_t{pendingExperts} * latent * sizeof(float));
            done.readback += util::seconds() - began;
            pendingExperts = 0;
        }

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
            out.latent = latent;
            out.hidden = hidden;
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
        struct ExpertRun final : execution::Executable {
            std::span<const std::uint32_t> slots;
            const float*                   latent = nullptr;
        };
        static constexpr execution::QueueId programQueue = 0, expertQueue = 1;
        /// The structures of hip/experts.hip, passed by value.
        struct Slots {
            const void*   arenas;
            std::uint32_t count, perArena, slotWords;
        };
        struct ExpertMatrix {
            std::uint32_t codes = 0, scales = 0, rows = 0, groups = 0;
        };
        static constexpr std::uint32_t maxBatch          = 16;        // experts of one submission
        static constexpr std::uint32_t activationEntries = 1U << 15;  // every positive BF16 value
        static constexpr std::uint32_t maxActivations    = 4;         // clamps of the activation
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
        Slots allSlots() const { return {arenaTable.as(), slotCount, slotsPerArena, 2 * (codeWords + scaleWords)}; }

        /// The table of the activation clamped at `scale`; made by the CPU kernel the first time it is asked for, so that the device gives its
        /// bits whatever the precision of its tanh. The first call for a scale waits for the device.
        const float* activationTable(float scale) {
            const auto known = std::ranges::find(activationScales, scale);
            const auto index = static_cast<std::uint64_t>(known - activationScales.begin());
            float* const table = activations.as<float>(index * activationEntries * sizeof(float));
            if (known != activationScales.end()) return table;
            if (index == maxActivations) throw std::runtime_error("too many clamps of the activation on one device");
            begin();
            float* const values = staging.as<float>();
            for (std::uint32_t i = 0; i < activationEntries; ++i) values[i] = std::bit_cast<float>(i << 16);
            kernels::clampedRelu2(values, activationEntries, scale);
            context->copy(main, table, values, activationEntries * sizeof(float));
            finishImmediate();
            activationScales.push_back(scale);
            return table;
        }

        void copyWords(hip::Stream stream, void* to, const void* from, std::size_t words) {
            launch(stream, "copyWords", groups(words, 64), 1, from, to, narrow(words));
        }
        void transfer(float* to, const float* from, std::uint64_t floats) {
            if (floats == 0) return;
            if (floats > smallTransfer) context->copy(main, to, from, floats * sizeof(float));
            else copyWords(main, to, from, floats);
        }

        // --- The driver of the tickets (lm.execution) ----------------------------------------------------------------------

        std::shared_ptr<execution::Allocation> allocate(std::uint64_t) override { return nullptr; }   // the arenas are the device's own
        execution::Result<std::shared_ptr<execution::Executable>> prepare(segment::Segment, segment::Order) override {
            return std::unexpected(execution::Error{execution::Fault::unsupported, "a program is recorded when it is submitted"});
        }
        execution::Result<void> launch(const execution::Ticket& ticket, const execution::Executable& executable, const execution::Bindings&) override {
            try {
                const auto& run = static_cast<const ExpertRun&>(executable);
                startExperts(ticket, run.slots, run.latent);
            }
            catch (const std::exception& error) {
                lostWhen(error);
                return std::unexpected(execution::Error{execution::Fault::executionFailed, error.what()});
            }
            return {};
        }
        void report() override {
            try {
                if (expertsRunning && context->over(expertOver)) finishExperts();
            }
            catch (const std::exception& error) {
                lostWhen(error);
                throw;
            }
        }
        void block(const execution::Ticket& ticket, std::stop_token stop) override {
            if (!(expertsRunning && *expertsRunning == ticket)) return;
            if (waitFor(expertOver, done.expertWait, stop)) finishExperts();
        }
        /// A lost device ends every ticket; the call that saw it still throws.
        void lostWhen(const std::exception& error) {
            if (const auto* failure = dynamic_cast<const hip::Failure*>(&error); failure != nullptr && failure->lost) tickets.lost(failure->what());
        }
        /// Waits for an event, the time it takes being added to `spent`; false when the stop came first.
        bool waitFor(hip::Event event, double& spent, const std::stop_token& stop = {}) {
            const double began = util::seconds();
            bool         ended = true;
            try {
                if (!stop.stop_possible()) context->wait(event);
                else   // the runtime waits without a limit: polled, so that a stop is heard
                    while (!context->over(event)) {
                        if (stop.stop_requested()) {
                            ended = false;
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
            }
            catch (const std::exception& error) {
                spent += util::seconds() - began;
                lostWhen(error);
                throw;
            }
            spent += util::seconds() - began;
            return ended;
        }
        execution::Ticket dispatchTicket(execution::QueueId on, std::shared_ptr<execution::Executable> executable) {
            tickets.adopt(*executable);
            const auto ticket = tickets.submit(on, std::move(executable), {});
            if (!ticket) throw std::runtime_error(ticket.error().what);
            return *ticket;
        }

        void sent(bool& out) {
            if (!mainBusy && !expertsOut && idleSince > 0) done.idle += util::seconds() - idleSince;
            out = true;
        }
        /// The host has seen the end of what was on one of the two streams.
        void ended(bool& out) {
            out = false;
            if (!mainBusy && !expertsOut) idleSince = util::seconds();
        }

        // --- Experts -------------------------------------------------------------------------------------------------------

        void startExperts(const execution::Ticket& ticket, std::span<const std::uint32_t> slots, const float* latentInput) {
            if (expertsRunning) {   // one input and one scratch: the submission before must be over
                waitFor(expertOver, done.expertWait);
                finishExperts();
            }
            const double began = util::seconds();
            const auto   count = static_cast<std::uint32_t>(slots.size());
            std::memcpy(expertInputs.as(), latentInput, latent * sizeof(float));
            std::memcpy(expertInputs.as(latent * sizeof(float)), slots.data(), slots.size_bytes());
            copyWords(expertStream, scratch.as(), expertInputs.as(), latent + count);
            const float* const input  = scratch.as<float>();
            const void* const  chosen = input + latent;
            float* const       raw = scratch.as<float>() + latent + maxBatch, *const rounded = raw + std::size_t{maxBatch} * hidden, *const out = rounded + std::size_t{maxBatch} * hidden;
            const void* const  running = nullptr;   // never stopped
            const float* const none    = nullptr;
            const auto         across  = [this](std::uint32_t rows) { return groups(rows, rowsPerGroup); };
            const std::uint32_t blocks = count * (hidden / 32);
            if (integerExperts) {
                float* const latentValues = out + std::size_t{maxBatch} * latent, *const latentScales = latentValues + latent / 4;
                float* const hiddenScales = rounded + std::size_t{maxBatch} * hidden / 4;
                launch(expertStream, "quantizeInt8", groups(latent / 32, 64), 1, input, latentValues, latentScales, latent / 32);
                launch(expertStream, "expertProductInt8", across(hidden), count, allSlots(), first, chosen, latentValues, latentScales, std::uint32_t{0}, raw, expertTable);
                launch(expertStream, "quantizeInt8", groups(blocks, 64), 1, raw, rounded, hiddenScales, blocks);
                launch(expertStream, "expertProductInt8", across(latent), count, allSlots(), second, chosen, rounded, hiddenScales, hidden / 32, out, none);
            }
            else {
                launch(expertStream, "expertProduct", across(hidden), count, running, allSlots(), first, chosen, input, std::uint32_t{0}, raw, expertTable);
                if (quantize) launch(expertStream, "fakeQuantFp8", groups(blocks, 64), 1, running, raw, raw, blocks, std::uint32_t{32});
                launch(expertStream, "expertProduct", across(latent), count, running, allSlots(), second, chosen, raw, hidden, out, none);
            }
            copyWords(expertStream, expertOutputs.as(), out, std::size_t{count} * latent);
            context->record(expertStream, expertOver);
            sent(expertsOut);
            done.recording += util::seconds() - began;
            ++done.expertBatches;
            expertsRunning = ticket;
        }
        void finishExperts() {
            if (!expertsRunning) return;
            const auto ticket = *expertsRunning;
            expertsRunning.reset();
            ended(expertsOut);
            tickets.finished(ticket);
        }

        // --- Submissions waited for at once -----------------------------------------------------------------------------

        void begin() {
            if (mainOpen) {   // a refused call left work on the stream: it may still read the staging buffer
                context->record(main, mainOver);
                sent(mainBusy);
            }
            finishMain();
            mainOpen       = true;
            recordingSince = util::seconds();
        }
        void finishImmediate() {
            context->record(main, mainOver);
            sent(mainBusy);
            mainOpen = false;
            done.recording += util::seconds() - recordingSince;
            ++done.immediate;
            finishMain();
        }
        void finishMain() {
            if (!mainBusy) return;
            waitFor(mainOver, done.immediateWait);
            ended(mainBusy);
        }

        std::unique_ptr<hip::Context>                    context;
        std::vector<std::pair<const char*, hip::Kernel>> kernels;
        hip::Stream                                      main     = nullptr;
        hip::Event                                       mainOver = nullptr;
        bool                                             mainBusy = false, mainOpen = false;   // sent and not seen over; being given work
        std::uint32_t                                    rowsPerGroup = 64;
        Memory                                           staging, inputs, results;
        Memory                                           encoder, encoderUpload, encoderDownload;
        std::vector<Arena>                               arenas;
        std::vector<Matrix>                              matrices;
        std::uint64_t                                    total = 0;
        timeline::DeviceActivity                         done;
        double                                           recordingSince = 0, idleSince = 0;
        // Experts
        hip::Stream                                      expertStream = nullptr;
        hip::Event                                       expertOver   = nullptr;
        Memory                                           activations, expertInputs, expertOutputs, scratch, arenaTable;
        std::vector<float>                               activationScales;
        std::vector<Memory>                              expertArenas;
        const float*                                     expertTable = nullptr;
        ExpertMatrix                                     first, second;
        std::uint32_t                                    latent = 0, hidden = 0, codeWords = 0, scaleWords = 0, slotCount = 0, slotsPerArena = 1, pendingExperts = 0;
        bool                                             integerExperts = false, quantize = false, expertsOut = false;
        execution::Ticket                                expertTicket;      // of the outputs collectExperts() will give
        std::optional<execution::Ticket>                 expertsRunning;    // until its event has been seen
        execution::Scheduler                             tickets{*this, 0, 2, UINT64_MAX};
    };

}   // namespace

std::unique_ptr<Device> openHip(int hipIndex) {
    return std::make_unique<HipDevice>(hip::openContext(hipIndex));
}

}   // namespace lm::compute
