// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: Compute device over the streams of lm.streams (HIP, CUDA, Metal, Direct3D 12): weights in device memory, matrix products, programs of steps, routed experts and the operations of the vision encoder.
// Thread: single (the engine serialises its calls) | Alloc: heap-init (arenas at load)
// LLM: Nothing here depends on the API: each backend gives a kernel of every name used here (hip/*.hip, which CUDA compiles too, cuda/*.cu, metal/*.metal and d3d12/*.hlsl), which follows the shader of shaders/*.comp, order of sums included except in the BF16 and FP8 products. No type of an SDK comes here, so this unit builds everywhere

module;
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
module lm.compute;
import lm.cuda;
import lm.d3d12;
import lm.execution;
import lm.hip;
import lm.hw;
import lm.kernels;
import lm.layout;
import lm.metal;
import lm.segment;
import lm.streams;
import lm.timeline;
import lm.util;

namespace lm::compute {

namespace {

    /// Memory of the device or of the host, given back when it goes.
    class Memory {
    public:
        Memory() = default;
        static Memory onDevice(streams::Context& context, std::uint64_t bytes) { return {context, context.allocate(bytes), bytes, false}; }
        static Memory shared(streams::Context& context, std::uint64_t bytes) { return {context, context.allocateShared(bytes), bytes, false}; }
        static Memory onHost(streams::Context& context, std::uint64_t bytes) { return {context, context.allocateHost(bytes), bytes, true}; }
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
        Memory(streams::Context& context, void* memory, std::uint64_t bytes, bool onHostSide) : owner(&context), at(memory), size(bytes), host(onHostSide) {}
        streams::Context* owner = nullptr;
        void*         at    = nullptr;
        std::uint64_t size  = 0;
        bool          host  = false;
    };

    class StreamDevice final : public Device, private execution::Driver {
    public:
        /// `share`: experts in memory the processor writes in place, where the device has some.
        explicit StreamDevice(std::unique_ptr<streams::Context> opened, bool share = false) : context(std::move(opened)), shareExperts(share && context->traits().sharedMemory) {
            rowsOfGroup  = context->traits().rowsPerGroup;
            rowsAlone    = context->traits().aloneRows != 0 ? context->traits().aloneRows : rowsOfGroup;
            main         = context->openStream();
            mainOver     = context->makeEvent();
            staging      = hostMemory(stagingBytes);
            inputs       = deviceMemory(std::uint64_t{ioFloats} * sizeof(float));
            results      = hostMemory(std::uint64_t{ioFloats} * sizeof(float));
            activations  = deviceMemory(std::uint64_t{maxActivations} * activationEntries * sizeof(float));
        }
        ~StreamDevice() override {
            try {
                tickets.drain();
                finishMain();
            }
            catch (const std::exception&) {   // a lost device: what follows only gives back what the runtime still holds
            }
            try {
                if (copyStream != nullptr) drainCopies();
            }
            catch (const std::exception&) {
            }
            for (ProgramSlot& slot : programSlots) {
                context->dropEvent(slot.over);
                for (streams::Event mark : slot.marks) context->dropEvent(mark);
                for (streams::Event mark : slot.waits) context->dropEvent(mark);
            }
            for (const Half& half : halves) {
                context->dropEvent(half.filled);
                context->dropEvent(half.read);
            }
            context->dropEvent(copiesOver);
            context->closeStream(copyStream);
            context->dropEvent(expertOver);
            context->closeStream(expertStream);
            context->dropEvent(mainOver);
            context->closeStream(main);
        }
        StreamDevice(const StreamDevice&)            = delete;
        StreamDevice& operator=(const StreamDevice&) = delete;

        // --- Matrices --------------------------------------------------------------------------------------------------

        MatrixId addMatrix(const std::uint16_t* weights, std::size_t rows, std::size_t columns) override {
            if (columns % 8 != 0) throw std::runtime_error("matrix width must be a multiple of 8");
            const Part whole{weights, matrixBytes(layout::Format::bf16, rows, columns)};
            return place(std::span(&whole, 1), rows, columns, MatrixKind::bf16);
        }
        MatrixId addMatrixFp8(const std::uint8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns) override {
            if (columns % 32 != 0) throw std::runtime_error("the width of an FP8 matrix must be a multiple of 32");
            matrixBytes(layout::Format::fp8, rows, columns);
            const Part parts[] = {{codes, rows * columns}, {exponents, rows * (columns / 32)}};
            return place(parts, rows, columns, MatrixKind::fp8);
        }
        bool     takesWhole8() const override { return context->traits().wholeNumbers; }
        MatrixId addMatrixWhole8(const std::int8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns) override {
            if (!takesWhole8()) return Device::addMatrixWhole8(codes, exponents, rows, columns);
            if (columns % 32 != 0) throw std::runtime_error("the width of a matrix of whole numbers must be a multiple of 32");
            matrixBytes(layout::Format::fp8, rows, columns);   // the same bytes
            const Part parts[] = {{codes, rows * columns}, {exponents, rows * (columns / 32)}};
            return place(parts, rows, columns, MatrixKind::whole8);
        }
        bool     takesWhole6() const override { return context->traits().wholeNumbers; }
        bool     prefersWhole6() const override { return takesWhole6() && context->traits().sixBitsFirst; }
        MatrixId addMatrixWhole6(const std::uint8_t* low, const std::uint8_t* high, const std::uint8_t* scales, std::size_t rows, std::size_t columns) override {
            if (!takesWhole6()) return Device::addMatrixWhole6(low, high, scales, rows, columns);
            if (columns % 32 != 0) throw std::runtime_error("the width of a matrix of whole numbers must be a multiple of 32");
            matrixBytes(layout::Format::fp8, rows, columns);   // more bytes than it takes
            const Part parts[] = {{low, rows * (columns / 2)}, {high, rows * (columns / 4)}, {scales, rows * (columns / 32)}};
            return place(parts, rows, columns, MatrixKind::whole6);
        }
        MatrixId addMatrixBlocks(BlockFormat format, const std::uint8_t* blocks, std::size_t rows, std::size_t columns) override {
            const layout::Format layoutFormat = format == BlockFormat::q8_0 ? layout::Format::q8_0 : format == BlockFormat::q6_k ? layout::Format::q6_k : layout::Format::q4_k;
            if (rows == 0 || columns == 0 || columns % layout::blockOf(layoutFormat).weights != 0) throw std::runtime_error("the width of a matrix of blocks must be a whole number of blocks");
            const Part whole{blocks, matrixBytes(layoutFormat, rows, columns)};
            return place(std::span(&whole, 1), rows, columns, format == BlockFormat::q8_0 ? MatrixKind::q8 : format == BlockFormat::q6_k ? MatrixKind::q6 : MatrixKind::q4);
        }
        MatrixId addData(const void* data, std::size_t bytes) override {
            const Part whole{data, bytes};
            return place(std::span(&whole, 1), 1, bytes, MatrixKind::data);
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
            for (std::size_t i = 0, next = 0; i < operations.size(); i = next) {
                const Matrix& m = matrices[operations[i].matrix.value];
                // The results follow one another; so do inputs that are not given twice.
                for (next = i + 1; next < operations.size() && operations[next].matrix.value == operations[i].matrix.value && from[next] == from[next - 1] + m.columns;) ++next;
                products(m, inputs.as<float>() + from[i], results.as<float>() + to[i], narrow(next - i));
            }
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
            const bool        tiles = context->traits().manyVectors;   // the kernel of a prompt serves here too
            const std::size_t deep  = std::size_t{context->traits().mostDown} * (context->traits().sharedEncoder ? context->traits().sharedVectors : tiles ? context->traits().tileVectors : 32);
            const std::size_t fit   = std::min({encoderIoBytes / (std::max(rows, columns) * sizeof(float)), std::max<std::size_t>(32, encoderWork / (rows * columns)), deep});
            for (std::size_t at = 0; at < count; at += fit) {
                const std::size_t part = std::min(fit, count - at);
                begin();
                if (at == 0) {
                    std::memcpy(encoderUpload.as(), weights, weightBytes);
                    context->copy(main, encoder.as(), encoderUpload.as(), weightBytes);
                }
                std::memcpy(encoderUpload.as(encoderWeightBytes), x + at * columns, part * columns * sizeof(float));
                context->copy(main, encoder.as(encoderWeightBytes), encoderUpload.as(encoderWeightBytes), part * columns * sizeof(float));
                if (context->traits().sharedEncoder)
                    shareProducts({encoder.as<const void>(), narrow(rows), narrow(columns)}, nullptr, encoder.as<const float>(encoderWeightBytes), narrow(columns), encoder.as<float>(encoderWeightBytes + encoderIoBytes), narrow(rows), narrow(part), 0);
                else
                    launch(main, tiles ? "matmatBf16" : "encoderMatmul", groups(rows, tiles ? context->traits().tileRows : 32), groups(part, tiles ? context->traits().tileVectors : 32), encoder.as<const void>(),
                           encoder.as<const void>(encoderWeightBytes), encoder.as<void>(encoderWeightBytes + encoderIoBytes), narrow(rows), narrow(columns), narrow(part));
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
            deliver(ticket);
        }
        void cancel(const execution::Ticket& ticket) override {
            if (ticket.value == 0) return;
            tickets.cancel(ticket);
            if (ticket == expertTicket) {   // collectExperts() then gives nothing
                pendingExperts = 0;
                expertTicket   = {};
            }
            for (ProgramSlot& slot : programSlots)
                if (slot.run.ticket == ticket) slot.run.to.clear();
            std::erase_if(unclaimed, [&](const Run& run) { return run.ticket == ticket; });
        }

        void reserveWorkingMemory(std::size_t floats) override {
            if (work) throw std::runtime_error("the working memory is already allocated");
            if (floats == 0 || floats > UINT32_MAX) throw std::runtime_error("unsupported size of working memory");   // an address of a program has 32 bits
            work       = deviceMemory(std::uint64_t{floats} * sizeof(float));
            workFloats = floats;
            total += work.bytes();
        }
        StoreId addStore(std::size_t floats) override {
            stores.push_back({deviceMemory(std::uint64_t{std::max<std::size_t>(floats, 1)} * sizeof(float)), floats});
            total += stores.back().memory.bytes();
            return {static_cast<std::uint32_t>(stores.size() - 1)};
        }
        std::array<double, Program::parts> partSeconds() const override { return seconds; }

        void              run(const Program& program) override { wait(submit(program)); }
        execution::Ticket submit(const Program& program) override {
            if (program.empty()) return {};
            // Results held for their wait() are bounded: a caller that does not want some says so with cancel().
            const bool gives = std::ranges::any_of(program.steps(), [](const Program::Step& step) { return step.kind == Program::Kind::download && step.count != 0; });
            const auto held  = unclaimed.size() + static_cast<std::size_t>(std::ranges::count_if(programSlots, [](const ProgramSlot& slot) { return !slot.run.to.empty(); }));
            if (gives && held >= mostUnwaited) throw std::runtime_error("too many programs with downloads are waiting to be waited for");
            auto run     = std::make_shared<ProgramRun>();
            run->program = &program;
            return dispatchTicket(programQueue, std::move(run));
        }
        /// The launches go to the stream one by one as they are made: nothing of them can be ready before the values they take.
        void              prepare(Program program, std::uint32_t place) override { ready.at(place) = std::move(program); }
        execution::Ticket submitPrepared(std::uint32_t place) override {
            auto& waiting = ready.at(place);
            if (!waiting) throw std::runtime_error("no program was prepared");
            const auto ticket = submit(*waiting);
            waiting.reset();
            return ticket;
        }

        bool          integerDotProduct() const override { return context->traits().integerDot; }
        bool          productTiles() const override { return context->traits().manyVectors || context->traits().sharedVectors > 1; }
        std::uint32_t tilesFrom(bool) const override { return productTiles() ? 2 : 0; }   // as products() does
        bool          groupedExperts(std::size_t, std::size_t) const override { return context->traits().groupedExperts; }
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
            arenaTable   = deviceMemory(Program::maxExpertArenas * sizeof(std::uint64_t));
            expertStream = context->openStream();
            expertOver   = context->makeEvent();
            slotsPerArena = static_cast<std::uint32_t>(arenaBytes / slotBytes);
            while (slotCount < slots && expertArenas.size() < Program::maxExpertArenas) {
                const std::uint32_t wanted = std::min(slotsPerArena, slots - slotCount);
                Memory              arena  = shareExperts ? Memory::shared(*context, wanted * slotBytes) : Memory::onDevice(*context, wanted * slotBytes);
                if (!arena) break;   // the device memory is full: the cache is as large as it could get
                expertArenas.push_back(std::move(arena));
                slotCount += wanted;
                total += wanted * slotBytes;
            }
            tellArenas();
        }

        void releaseHostBlocks() override {
            settle();
            if (passingSlots != 0) total -= passing.bytes();
            passingSlots = 0;   // no slot is in them any more
            passing      = {};
            hostArenas.clear();
        }

        std::vector<std::uint8_t*> hostBlocks(std::size_t bytes, std::size_t count) override {
            if (!context->traits().groupedExperts || bytes == 0 || count == 0 || !hostArenas.empty() || std::getenv("LOCALMIND_NO_DRIVER_ARENA") != nullptr) return {};
            // Blocks of the size of a slot are laid out as an arena of the cache, for the kernels to find the experts where they are.
            const bool                 asSlots  = codeWords != 0 && bytes == slotSize() && !integerExperts;
            const std::size_t          perPiece = asSlots ? slotsPerArena : std::max<std::size_t>(arenaBytes / bytes, 1);
            std::vector<std::uint8_t*> blocks;
            while (blocks.size() < count) {
                const std::size_t here  = std::min(perPiece, count - blocks.size());
                Memory            piece = Memory::onHost(*context, here * bytes);
                if (!piece) {   // not enough: the caller has its own memory
                    hostArenas.clear();
                    return {};
                }
                for (std::size_t b = 0; b < here; ++b) blocks.push_back(piece.as(b * bytes));
                hostArenas.push_back(std::move(piece));
            }
            if (asSlots) reachBlocks();
            return blocks;
        }
        std::uint32_t hostSlot(const std::uint8_t* block) const override {
            if (passingSlots == 0) return noSlot;
            for (std::size_t a = 0; a < hostArenas.size(); ++a) {
                const std::uint8_t* const at = hostArenas[a].as();
                if (std::less<>{}(block, at) || !std::less<>{}(block, at + hostArenas[a].bytes())) continue;
                const auto offset = static_cast<std::size_t>(block - at);
                return offset % slotSize() != 0 ? noSlot : static_cast<std::uint32_t>((expertArenas.size() + a) * slotsPerArena + offset / slotSize());
            }
            return noSlot;
        }

        void exchangeExperts(std::span<const ExpertExchange> exchanges) override {
            for (const ExpertExchange& e : exchanges)
                if (e.slot >= slotCount || hostSlot(e.block) == noSlot) throw std::runtime_error("an exchange takes a slot of the cache and a block of the host");
            const std::size_t bytes = slotSize();
            for (std::size_t first = 0; first < exchanges.size(); first += passingSlots) {
                const auto batch = exchanges.subspan(first, std::min<std::size_t>(passingSlots, exchanges.size() - first));
                begin();
                // On the stream of the products, after whatever still reads the slots or the experts on their way, and in the order given.
                for (std::size_t i = 0; i < batch.size(); ++i) {
                    void* const slot = slotAt(batch[i].slot);
                    context->copy(main, passing.as(i * bytes), slot, bytes);
                    context->copy(main, slot, batch[i].block, bytes);
                    context->copy(main, batch[i].block, passing.as(i * bytes), bytes);
                }
                finishImmediate();
                done.straight += batch.size();
            }
        }

        void storeExperts(std::span<const ExpertUpload> uploads) override {
            const std::size_t slotBytes = slotSize();
            if (uploads.empty()) return;
            if (std::ranges::any_of(uploads, [this](const ExpertUpload& u) { return u.slot >= slotCount; })) throw std::runtime_error("no such expert slot");
            if (shareExperts) {
                settle();
                for (const ExpertUpload& u : uploads) pack(expertDestination(u.slot).data(), u);
                return;
            }
            const std::size_t perBatch = stagingBytes / slotBytes;
            for (std::size_t done_ = 0; done_ < uploads.size(); done_ += perBatch) {
                const std::size_t count = std::min(perBatch, uploads.size() - done_);
                begin();
                for (std::size_t i = 0; i < count; ++i) {
                    const ExpertUpload& u = uploads[done_ + i];
                    if (inHostArena(u)) {   // as it is, in memory the device copies from
                        context->copy(main, slotAt(u.slot), u.w1, slotBytes);
                        ++done.straight;
                        continue;
                    }
                    std::uint8_t* const to = staging.as(i * slotBytes);
                    pack(to, u);
                    context->copy(main, slotAt(u.slot), to, slotBytes);
                }
                finishImmediate();
            }
        }

        std::span<std::uint8_t> expertDestination(std::uint32_t slot) override {
            if (slot >= slotCount) throw std::runtime_error("no such expert slot");
            if (!shareExperts) return {};
            return {static_cast<std::uint8_t*>(context->hostView(expertArenas[slot / slotsPerArena].as(slot % slotsPerArena * std::uint64_t{slotSize()}))), slotSize()};
        }

        execution::Ticket submitExperts(std::span<const std::uint32_t> slots, const float* latentInput) override {
            if (slots.size() > maxBatch) throw std::runtime_error("too many experts in one submission");
            pendingExperts = 0;   // of a submission nobody collected: its outputs are not wanted
            expertTicket   = {};
            if (slots.empty()) return {};
            if (!std::ranges::all_of(slots, [this](std::uint32_t slot) { return reaches(slot); })) throw std::runtime_error("no such expert slot");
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
                return Geometry::Matrix{m.rows, m.columns, m.kind == MatrixKind::q8 || m.kind == MatrixKind::q6 || m.kind == MatrixKind::q4};
            };
            out.stores.reserve(stores.size());
            for (const Store& s : stores) out.stores.push_back(s.floats);
            out.workFloats = workFloats;
            out.latent = latent;
            out.hidden = hidden;
            return out;
        }
        std::uint64_t allocatedBytes() const override { return total; }
        std::uint32_t rowsPerGroup() const override { return rowsOfGroup; }
        std::string   name() const override { return context->name(); }

    private:
        enum class MatrixKind : std::uint8_t { bf16, fp8, whole8, whole6, q8, q6, q4, data };
        struct Matrix {
            const void*   at = nullptr;
            std::uint32_t rows = 0, columns = 0;
            MatrixKind    kind = MatrixKind::bf16;
            std::uint32_t held = 0;   // rows in memory, when only the first `rows` are computed
        };
        struct Arena {
            Memory        memory;
            std::uint64_t used = 0;
        };
        struct Part {
            const void* data;
            std::size_t bytes;
        };
        struct Store {
            Memory      memory;
            std::size_t floats = 0;
        };
        /// What a ticket of each queue runs. The pointers are read while submit() launches it, which it does at once.
        struct ProgramRun final : execution::Executable {
            const Program* program = nullptr;
        };
        /// A program on the stream or just over: where its downloads go, and they themselves once their buffer is needed.
        struct Run {
            execution::Ticket                             ticket;
            std::vector<std::pair<float*, std::uint32_t>> to;
            std::vector<float>                            kept;
            std::vector<std::uint32_t>                    marked;
            std::size_t                                   received = 0;
        };
        /// What one program on the stream holds until it is over.
        struct ProgramSlot {
            Memory                  uploads, downloads;
            streams::Event              over = nullptr;
            std::vector<streams::Event> marks;
            std::vector<streams::Event> waits;       // around each wait for a copy, two by two, when they are measured
            std::size_t                 waited = 0;  // of those, the ones of this program
            Run                     run;
            bool                    out = false;
        };
        static constexpr std::size_t programsAhead = 1;   // programs on the stream at once: the engine waits for each before it writes the next
        static constexpr std::size_t mostUnwaited  = 4;   // programs whose downloads are held
        struct ExpertRun final : execution::Executable {
            std::span<const std::uint32_t> slots;
            const float*                   latent = nullptr;
        };
        static constexpr execution::QueueId programQueue = 0, expertQueue = 1;
        /// The structures of the kernels, passed by value (GdpSizes is that of lm.compute).
        struct Factors {
            float write[3], retention[3];
        };
        static Factors factorsOf(const Program::Step& step) {
            const float* const f = step.factors;
            return {{f[0], f[1], f[2]}, {f[3], f[4], f[5]}};
        }
        struct AttendSizes {
            std::uint32_t heads, width, count;
        };
        struct RouteSizes {
            std::uint32_t experts, k, scoreSpace;
            float         scale;
            std::uint32_t halt;
        };
        struct Slots {
            std::uint64_t arenas;   // the address of their table
            std::uint32_t count, perArena, slotWords;
        };
        struct ExpertMatrix {
            std::uint32_t codes = 0, scales = 0, rows = 0, groups = 0;
        };
        /// Experts of the host copied for a step: `slots` side by side from `at` (Passing of hip/grouped.hip).
        struct Passing {
            std::uint64_t at    = 0;
            std::uint32_t count = 0, slots[16]{};
        };
        /// Half of the room of the experts on their way. The copies fill it while the products read the other one.
        struct Half {
            streams::Event filled = nullptr, read = nullptr;
            bool           used   = false;   // `read` was recorded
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

        static std::uint32_t narrow(std::size_t value) {
            const auto out = layout::narrow<std::uint32_t>(value);
            if (!out) throw std::runtime_error("a count beyond 32 bits");
            return *out;
        }
        static std::uint32_t groups(std::size_t items, std::size_t perGroup) { return narrow((items + perGroup - 1) / perGroup); }

        std::size_t slotSize() const { return 2 * (std::size_t{codeWords} + scaleWords) * 4; }
        void        pack(std::uint8_t* to, const ExpertUpload& u) const {
            const std::size_t codes = std::size_t{codeWords} * 4, scales = std::size_t{scaleWords} * 4;
            std::memcpy(to, u.w1, codes);
            std::memcpy(to + codes, u.scale1, scales);
            std::memcpy(to + codes + scales, u.w2, codes);
            std::memcpy(to + 2 * codes + scales, u.scale2, scales);
        }
        void* slotAt(std::uint32_t slot) const { return expertArenas[slot / slotsPerArena].as(slot % slotsPerArena * std::uint64_t{slotSize()}); }
        /// Where the block of a slot that hostSlot() gave is, or null.
        const void* blockAt(std::uint32_t slot) const {
            const std::size_t arena = slot / slotsPerArena, at = slot % slotsPerArena * slotSize();
            if (passingSlots == 0 || arena < expertArenas.size() || arena - expertArenas.size() >= hostArenas.size()) return nullptr;
            const Memory& memory = hostArenas[arena - expertArenas.size()];
            return at < memory.bytes() ? memory.as(at) : nullptr;
        }
        bool reaches(std::uint32_t slot) const { return slot < slotCount || blockAt(slot) != nullptr; }
        /// Whether the four tensors of an expert follow one another in memory hostBlocks() gave.
        bool inHostArena(const ExpertUpload& u) const {
            const std::size_t codes = std::size_t{codeWords} * 4, scales = std::size_t{scaleWords} * 4;
            if (u.scale1 != u.w1 + codes || u.w2 != u.scale1 + scales || u.scale2 != u.w2 + codes) return false;
            return std::ranges::any_of(hostArenas, [&](const Memory& m) { return !std::less<>{}(u.w1, m.as()) && std::less<>{}(u.w1, m.as() + m.bytes()) && slotSize() <= static_cast<std::size_t>(m.as() + m.bytes() - u.w1); });
        }

        /// Gives the kernels the addresses of the arenas: those of the device, then those of the host.
        void tellArenas() {
            begin();
            std::size_t told = 0;
            for (const Memory& arena : expertArenas) staging.as<std::uint64_t>()[told++] = context->kernelAddress(arena.as());
            for (const Memory& arena : hostArenas) staging.as<std::uint64_t>()[told++] = context->kernelAddress(arena.as());
            if (told > 0) context->copy(main, arenaTable.as(), staging.as(), told * sizeof(std::uint64_t));
            finishImmediate();
        }
        /// Makes the blocks slots that the kernels read, with room of the device for those a step copies first. Without that room they stay the
        /// source of copies into the cache, and hostSlot() gives none of them.
        void reachBlocks() {
            if (expertArenas.empty() || expertArenas.size() + hostArenas.size() > Program::maxExpertArenas) return;
            if ((expertArenas.size() + hostArenas.size()) * std::uint64_t{slotsPerArena} >= noSlot) return;
            std::uint32_t slots = passingExperts;   // two halves
            for (; slots >= 2; slots /= 2)
                if (passing = Memory::onDevice(*context, slots * std::uint64_t{slotSize()}); passing) break;
            if (!passing) return;
            try {
                copyStream = context->openStream();
                copiesOver = context->makeEvent();
                for (Half& half : halves) half.filled = context->makeEvent(), half.read = context->makeEvent();
                tellArenas();
            }
            catch (const std::exception& error) {   // the experts are then computed as without these blocks
                lostWhen(error);
                passing = {};
                return;
            }
            // To compare the two ways on one machine (docs/adr/0105): the copies in the stream of the products, and the time these wait.
            const char* const asked = std::getenv("LOCALMIND_EXPERT_COPIES");
            serialCopies            = asked != nullptr && std::string_view(asked).contains("serial");
            timedCopies             = asked != nullptr && std::string_view(asked).contains("timed");
            total += passing.bytes();
            passingSlots = slots;
        }
        /// Waits for the copies of a step that did not come to its end: they still write the room of the experts on their way.
        void drainCopies() {
            context->record(copyStream, copiesOver);
            context->wait(copiesOver);
        }

        /// Before the processor writes in place: a write comes before whatever still runs, on either stream.
        void settle() {
            begin();
            mainOpen = false;
            for (std::size_t i = 0; i < programSlots.size(); ++i) {
                ProgramSlot& slot = programSlots[(nextSlot + i) % programSlots.size()];
                if (!slot.out) continue;
                waitFor(slot.over, done.programWait);
                finishProgram(slot);
            }
            if (expertsRunning) {
                waitFor(expertOver, done.expertWait);
                finishExperts();
            }
        }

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
        MatrixId place(std::span<const Part> parts, std::size_t rows, std::size_t columns, MatrixKind kind) {
            std::uint64_t bytes = 0;
            for (const auto& part : parts) bytes += part.bytes;
            const std::uint64_t words = (bytes + 3) / 4 * 4;   // the kernels read whole words
            if (arenas.empty() || arenas.back().used + words > arenas.back().memory.bytes()) {
                Memory memory = Memory::onDevice(*context, std::max(words, expected.block(arenaBytes)));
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
            expected.add((bytes + 255) / 256 * 256);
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

        streams::Kernel kernel(const char* name) {
            const auto known = std::ranges::find(kernels, name, &std::pair<const char*, streams::Kernel>::first);   // by address: a name is one literal here
            if (known != kernels.end()) return known->second;
            return kernels.emplace_back(name, context->kernel(name)).second;
        }
        template <class... Arguments>
        void launch(streams::Stream stream, const char* name, std::uint32_t across, std::uint32_t down, Arguments... arguments) {
            const streams::Argument each[] = {{&arguments, static_cast<std::uint32_t>(sizeof(Arguments)), static_cast<std::uint32_t>(alignof(Arguments)), std::is_pointer_v<Arguments>}...};
            context->launch(stream, kernel(name), across, down, each);
            ++launches;
        }

        /// y = W x, each result to BF16 if `rounded`. `flag`: null, or float 0 of the working memory, which stops a program (Program::stopAtFlag).
        void product(streams::Stream stream, const Matrix& m, const void* flag, const float* x, float* y, std::uint32_t rounded = 0) {
            switch (m.kind) {
            case MatrixKind::bf16: launch(stream, "matvecBf16", groups(m.rows, rowsAlone), 1, flag, m.at, x, y, m.rows, m.columns, rounded); return;
            case MatrixKind::fp8: launch(stream, "matvecFp8", groups(m.rows, rowsAlone), 1, flag, m.at, x, y, m.rows, m.columns, rounded); return;
            case MatrixKind::whole8: launch(stream, "matvecWhole8", groups(m.rows, rowsAlone), 1, flag, m.at, x, y, m.rows, m.columns, rounded, m.held != 0 ? m.held : m.rows); return;
            case MatrixKind::whole6: launch(stream, "matvecWhole6", groups(m.rows, rowsAlone), 1, flag, m.at, x, y, m.rows, m.columns, rounded, m.held != 0 ? m.held : m.rows); return;
            case MatrixKind::q8: launch(stream, "matvecQ8", groups(m.rows, 64), 1, flag, m.at, x, y, m.rows, m.columns, rounded); return;
            case MatrixKind::q6: launch(stream, "matvecQ6", groups(m.rows, 64), 1, flag, m.at, x, y, m.rows, m.columns, rounded); return;
            case MatrixKind::q4: launch(stream, "matvecQ4", groups(m.rows, 64), 1, flag, m.at, x, y, m.rows, m.columns, rounded); return;
            case MatrixKind::data: throw std::runtime_error("constants are not a matrix");
            }
        }
        /// Whether shareProducts() takes this product: several vectors, by kernels that read a row of the weights once for them.
        bool shares(const Matrix& m, std::uint32_t vectors) const {
            const streams::Traits traits = context->traits();
            return vectors > 1 && traits.sharedVectors > 1 &&
                   (m.kind == MatrixKind::bf16 || m.kind == MatrixKind::fp8 || (traits.wholeNumbers && (m.kind == MatrixKind::whole8 || m.kind == MatrixKind::whole6)));
        }
        void shareProducts(const Matrix& m, const void* flag, const float* x, std::uint32_t inputStride, float* y, std::uint32_t stride, std::uint32_t vectors, std::uint32_t rounded) {
            const streams::Traits traits = context->traits();
            const bool            wide   = traits.wideVectors > 1 && vectors > traits.sharedVectors && m.kind != MatrixKind::bf16;
            const char* const     name   = m.kind == MatrixKind::bf16    ? "sharedBf16"
                                           : m.kind == MatrixKind::fp8    ? (wide ? "wideFp8" : "sharedFp8")
                                           : m.kind == MatrixKind::whole8 ? (wide ? "wideWhole8" : "sharedWhole8")
                                                                          : (wide ? "wideWhole6" : "sharedWhole6");
            launch(main, name, groups(m.rows, wide ? traits.wideRows : traits.sharedRows), groups(vectors, wide ? traits.wideVectors : traits.sharedVectors), flag, m.at, x, inputStride, y, stride, m.rows,
                   m.columns, vectors, rounded);
        }
        /// The same matrix by vectors that follow one another, whose results do too.
        void products(const Matrix& m, const float* x, float* y, std::uint32_t vectors) {
            if (shares(m, vectors)) shareProducts(m, nullptr, x, m.columns, y, m.rows, vectors, 0);
            else if (vectors > 1 && context->traits().manyVectors && (m.kind == MatrixKind::bf16 || m.kind == MatrixKind::fp8))
                launch(main, m.kind == MatrixKind::bf16 ? "matmatBf16" : "matmatFp8", groups(m.rows, context->traits().tileRows), groups(vectors, context->traits().tileVectors), m.at, x, y, m.rows, m.columns, vectors);
            else
                for (std::size_t v = 0; v < vectors; ++v) product(main, m, nullptr, x + v * m.columns, y + v * m.rows);
        }
        Slots allSlots() const { 
            const std::size_t beyond = passingSlots == 0 ? 0 : (expertArenas.size() + hostArenas.size() - 1) * slotsPerArena + hostArenas.back().bytes() / slotSize();   // a router's table only gives slots that exist
            return {context->kernelAddress(arenaTable.as()), std::max(slotCount, static_cast<std::uint32_t>(beyond)), slotsPerArena, 2 * (codeWords + scaleWords)};
        }

        /// Experts each computed for all the tokens that chose it. Those of the cache first, while the copies fill the first half of the room
        /// of the others; then a half is computed while the other is filled. A half is filled once its last readers are over.
        void groupedProducts(const Program::Step& step, const void* flag, ProgramSlot& slot) {
            const auto*         at   = step.at;
            const std::uint32_t uses = step.count, jobCount = at[5];
            const auto          in   = [this](std::uint64_t address) { return work.as<float>(address * sizeof(float)); };
            const auto          word = [&](std::uint32_t job, std::uint32_t i) { return std::bit_cast<std::uint32_t>(step.from[3 * std::size_t{job} + i]); };
            const auto          product = [&](bool secondMatrix, std::uint32_t firstJob, std::uint32_t end, const Passing& from) {
                std::uint32_t most = 0;
                for (std::uint32_t j = firstJob; j < end; ++j) most = std::max(most, word(j, 2));
                const float* const table = secondMatrix ? nullptr : expertTable;
                const ExpertMatrix m     = secondMatrix ? second : first;
                const std::uint32_t parts = groups(most, secondMatrix ? 4 : 8);
                launch(main, secondMatrix ? "groupedLong" : "groupedShort", groups(m.rows, secondMatrix ? 2 : 1), (end - firstJob) * parts, flag, allSlots(), m, from, in(at[0] + 3 * std::uint64_t{firstJob}), parts,
                       in(at[1] + (secondMatrix ? std::uint64_t{uses} : 0)), in(at[secondMatrix ? 3 : 2]), in(at[secondMatrix ? 4 : 3]), table);
            };
            const auto experts = [&](std::uint32_t firstJob, std::uint32_t end, const Passing& from) {
                product(false, firstJob, end, from);
                if (quantize) {
                    const std::uint32_t use = word(firstJob, 1), blocks = (word(end - 1, 1) + word(end - 1, 2) - use) * (hidden / 32);
                    float* const        raw = in(at[3] + std::uint64_t{use} * hidden);
                    launch(main, "fakeQuantFp8", groups(blocks, 64), 1, flag, raw, raw, blocks, std::uint32_t{32});
                }
                product(true, firstJob, end, from);
            };
            struct Batch {
                Passing       experts;
                std::uint32_t firstJob = 0, end = 0;
            };
            std::uint32_t here = 0;   // jobs of the experts of the cache
            while (here < jobCount && word(here, 0) < slotCount) ++here;
            const std::uint32_t room = passingSlots / 2;
            std::vector<Batch>  batches;
            for (std::uint32_t j = here; j < jobCount; ++j) {
                const std::uint32_t expert = word(j, 0);
                if (j == here || expert != word(j - 1, 0)) {
                    if (batches.empty() || batches.back().experts.count == room) batches.push_back({{context->kernelAddress(passing.as(batches.size() % 2 * room * slotSize())), 0, {}}, j, j});
                    Passing& into             = batches.back().experts;
                    into.slots[into.count++] = expert;
                }
                batches.back().end = j + 1;
            }
            const auto fill = [&](std::size_t b) {
                if (b >= batches.size()) return;
                Half&                 half = halves[b % 2];
                const streams::Stream on   = serialCopies ? main : copyStream;
                if (!serialCopies && half.used) context->follow(copyStream, half.read);
                for (std::uint32_t i = 0; i < batches[b].experts.count; ++i) context->copy(on, passing.as((b % 2 * room + i) * slotSize()), blockAt(batches[b].experts.slots[i]), slotSize());
                context->record(on, half.filled);
                done.passed += batches[b].experts.count;
            };
            const auto mark = [&] {
                if (!timedCopies) return;
                if (slot.waited == slot.waits.size()) slot.waits.push_back(context->makeEvent());
                context->stamp(main, slot.waits[slot.waited++]);
            };
            if (!serialCopies) fill(0);
            if (here > 0) experts(0, here, {});
            for (std::size_t b = 0; b < batches.size(); ++b) {
                mark();
                if (serialCopies) fill(b);
                else {
                    context->follow(main, halves[b % 2].filled);
                    fill(b + 1);
                }
                mark();
                experts(batches[b].firstJob, batches[b].end, batches[b].experts);
                context->record(main, halves[b % 2].read);
                halves[b % 2].used = true;
            }
        }
        /// Refuses a step whose jobs are not as Program::groupedProducts asks, before anything is launched.
        void verifyGrouped(const Program::Step& step) const {
            const auto* at = step.at;
            if (expertArenas.empty() || integerExperts || !context->traits().groupedExperts) throw std::runtime_error("this device computes no expert for several tokens at once");
            struct Range {
                std::uint64_t first, count;
            };
            const std::uint64_t n = step.count;
            const Range jobs{at[0], 3 * std::uint64_t{at[5]}}, uses{at[1], 2 * n}, inputs_{at[2], std::uint64_t{at[6]} * latent}, activations_{at[3], n * hidden}, outputs{at[4], std::uint64_t{at[7]} * latent};
            const auto  meet = [](const Range& a, const Range& b) { return a.first < b.first + b.count && b.first < a.first + a.count; };
            for (const Range& read : {jobs, uses, inputs_})
                if (meet(read, activations_) || meet(read, outputs)) throw std::runtime_error("grouped experts write over what they read");
            if (meet(activations_, outputs)) throw std::runtime_error("grouped experts write over what they read");
            const auto word = [&](std::uint32_t job, std::uint32_t i) { return std::bit_cast<std::uint32_t>(step.from[3 * std::size_t{job} + i]); };
            std::uint64_t next = 0;
            for (std::uint32_t j = 0; j < at[5]; ++j) {
                if (!reaches(word(j, 0)) || (j > 0 && word(j, 0) < word(j - 1, 0)) || word(j, 1) != next || word(j, 2) == 0 || word(j, 2) > Program::usesPerJob)
                    throw std::runtime_error("a job of grouped experts is out of range, or out of order");
                next += word(j, 2);
            }
            if (next != n) throw std::runtime_error("the jobs of grouped experts do not make their uses");
        }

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

        void copyWords(streams::Stream stream, void* to, const void* from, std::size_t words) {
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
                if (ticket.queue == programQueue) startProgram(ticket, *static_cast<const ProgramRun&>(executable).program);
                else {
                    const auto& run = static_cast<const ExpertRun&>(executable);
                    startExperts(ticket, run.slots, run.latent);
                }
            }
            catch (const std::exception& error) {
                lostWhen(error);
                return std::unexpected(execution::Error{execution::Fault::executionFailed, error.what()});
            }
            return {};
        }
        void report() override {
            try {
                for (std::size_t i = 0; i < programSlots.size(); ++i) {   // the oldest first: they end in order
                    ProgramSlot& slot = programSlots[(nextSlot + i) % programSlots.size()];
                    if (slot.out && context->over(slot.over)) finishProgram(slot);
                }
                if (expertsRunning && context->over(expertOver)) finishExperts();
            }
            catch (const std::exception& error) {
                lostWhen(error);
                throw;
            }
        }
        void block(const execution::Ticket& ticket, std::stop_token stop) override {
            if (ticket.queue == programQueue) {
                for (std::size_t i = 0; i < programSlots.size(); ++i) {   // those before it end first
                    ProgramSlot& slot = programSlots[(nextSlot + i) % programSlots.size()];
                    if (!slot.out || slot.run.ticket.value > ticket.value) continue;
                    if (!waitFor(slot.over, done.programWait, stop)) return;
                    finishProgram(slot);
                }
                return;
            }
            if (!(expertsRunning && *expertsRunning == ticket)) return;
            if (waitFor(expertOver, done.expertWait, stop)) finishExperts();
        }
        /// A lost device ends every ticket; the call that saw it still throws.
        void lostWhen(const std::exception& error) {
            if (const auto* failure = dynamic_cast<const streams::Failure*>(&error); failure != nullptr && failure->lost) tickets.lost(failure->what());
        }
        /// Waits for an event, the time it takes being added to `spent`; false when the stop came first.
        bool waitFor(streams::Event event, double& spent, const std::stop_token& stop = {}) {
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
            if (nothingOut() && idleSince > 0) done.idle += util::seconds() - idleSince;
            out = true;
        }
        /// The host has seen the end of a submission.
        void ended(bool& out) {
            out = false;
            if (nothingOut()) idleSince = util::seconds();
        }
        bool nothingOut() const {
            return !mainBusy && !expertsOut && std::ranges::none_of(programSlots, &ProgramSlot::out);
        }

        // --- Programs ------------------------------------------------------------------------------------------------------

        /// Starts the steps of a program on the stream, which runs them in order. A kernel starts as soon as it is launched: whatever the program
        /// is refused for is found before the first one.
        void startProgram(const execution::Ticket& ticket, const Program& program) {
            using Kind = Program::Kind;
            if (!work) throw std::runtime_error("the working memory is not allocated");
            const Geometry shapes = geometry();
            std::size_t    uploaded = 0, downloaded = 0;
            for (const auto& step : program.steps()) {
                verify(step, shapes, program.stops());
                if ((step.kind == Kind::matvec || step.kind == Kind::matmat) && matrices.at(step.matrix.value).kind == MatrixKind::data) throw std::runtime_error("constants are not a matrix");
                if (step.kind == Kind::routedProducts && (expertArenas.empty() || integerExperts || step.count > maxBatch)) throw std::runtime_error("a program computes float experts of a configured cache");
                if (step.kind == Kind::groupedProducts) verifyGrouped(step);
                if (step.kind == Kind::route && (step.gdp.keyDim & Program::routeImposed) != 0) throw std::runtime_error("the router of this device cannot be overruled");
                if (step.kind == Kind::upload) uploaded += step.count;
                if (step.kind == Kind::download) downloaded += step.count;
            }
            for (const auto& step : program.steps())   // a new table of the activation is a submission of its own
                if (step.kind == Kind::clampedRelu2) activationTable(step.epsilon);

            ProgramSlot& slot = programSlots[nextSlot];
            free(slot);
            grow(slot.uploads, uploaded);
            grow(slot.downloads, downloaded);
            if (slot.over == nullptr) slot.over = context->makeEvent();
            const double began = util::seconds();
            slot.run.ticket    = ticket;
            std::size_t gone   = 0;
            const auto  before = launches;
            try {
                for (const auto& step : program.steps()) start(step, program.stops(), slot, gone);
                context->record(main, slot.over);
            }
            catch (const std::exception&) {   // what was launched may still read the buffers of the slot
                slot.run    = {};
                slot.waited = 0;
                try {
                    if (copyStream != nullptr) drainCopies();   // first: the products may follow them
                    context->record(main, slot.over);
                    context->wait(slot.over);
                }
                catch (const std::exception&) {   // lost: the first error says why
                }
                throw;
            }
            sent(slot.out);
            nextSlot = (nextSlot + 1) % programSlots.size();
            done.recording += util::seconds() - began;
            ++done.programs;
            done.steps += launches - before;
        }

        /// The event of a program has been seen: its figures are read and its ticket is over.
        void finishProgram(ProgramSlot& slot) {
            if (!slot.out) return;
            ended(slot.out);
            seconds = {};
            try {
                for (std::size_t i = 0; i + 1 < slot.run.marked.size(); ++i) seconds[slot.run.marked[i]] += context->secondsBetween(slot.marks[i], slot.marks[i + 1]);
                for (std::size_t i = 0; i + 1 < slot.waited; i += 2) done.copyWait += context->secondsBetween(slot.waits[i], slot.waits[i + 1]);
            }
            catch (const std::exception&) {   // a runtime without the clock: no figure, but a result
                seconds = {};
            }
            slot.waited = 0;
            tickets.finished(slot.run.ticket);
        }

        /// Ends the program of a slot and keeps what it gave back, before its buffers are used again.
        void free(ProgramSlot& slot) {
            if (slot.out) {
                waitFor(slot.over, done.programWait);
                finishProgram(slot);
            }
            if (!slot.run.to.empty()) {
                const double began = util::seconds();
                slot.run.kept.assign(slot.downloads.as<float>(), slot.downloads.as<float>() + slot.run.received);
                done.readback += util::seconds() - began;
                unclaimed.push_back(std::move(slot.run));
            }
            slot.run = {};
        }

        /// Writes the downloads of a ticket where its program asked.
        void deliver(const execution::Ticket& ticket) {
            const auto copy = [this](const Run& run, const float* from) {
                const double began = util::seconds();
                for (const auto& [to, count] : run.to) {
                    std::memcpy(to, from, std::size_t{count} * sizeof(float));
                    from += count;
                }
                done.readback += util::seconds() - began;
            };
            for (ProgramSlot& slot : programSlots)
                if (slot.run.ticket == ticket) {
                    copy(slot.run, slot.downloads.as<float>());
                    slot.run.to.clear();
                    return;
                }
            const auto known = std::ranges::find(unclaimed, ticket, &Run::ticket);
            if (known == unclaimed.end()) return;
            copy(*known, known->kept.data());
            unclaimed.erase(known);
        }

        /// Makes a host buffer of the programs hold at least `floats` floats.
        void grow(Memory& memory, std::size_t floats) {
            const std::uint64_t bytes = std::uint64_t{floats} * sizeof(float);
            if (bytes <= memory.bytes()) return;
            memory = {};
            memory = hostMemory(std::bit_ceil(std::max<std::uint64_t>(bytes, 1U << 18)));
        }

        /// Launches a verified step. `gone`: floats of the uploads already placed.
        void start(const Program::Step& step, bool stops, ProgramSlot& slot, std::size_t& gone) {
            using Kind             = Program::Kind;
            const auto*       at   = step.at;
            const std::uint32_t n  = step.count;
            const auto        in   = [this](std::uint64_t address) { return work.as<float>(address * sizeof(float)); };
            const void* const flag = stops ? work.as() : nullptr;
            const auto        data = [this](MatrixId id) { return matrices.at(id.value).at; };
            const auto        each = [&](const char* name, std::uint32_t items, auto... arguments) { launch(main, name, groups(items, 64), 1, flag, arguments...); };
            if (step.tokens > 1) {   // the kernels of a mixer take a token at a time here
                for (std::uint32_t t = 0; t < step.tokens; ++t) start(Program::alone(step, t), stops, slot, gone);
                return;
            }
            if (n == 0 && step.kind != Kind::matvec && step.kind != Kind::gdpRecur && step.kind != Kind::gdpGate && step.kind != Kind::mark) return;
            switch (step.kind) {
            case Kind::upload: {
                float* const from = slot.uploads.as<float>() + gone;
                std::memcpy(from, step.from, std::size_t{n} * sizeof(float));
                transfer(in(at[0]), from, n);
                gone += n;
                return;
            }
            case Kind::download:
                transfer(slot.downloads.as<float>() + slot.run.received, in(at[0]), n);
                slot.run.to.emplace_back(step.to, n);
                slot.run.received += n;
                return;
            case Kind::zero: context->zero(main, in(at[0]), std::uint64_t{n} * sizeof(float)); return;
            case Kind::copy: copyWords(main, in(at[1]), in(at[0]), n); return;
            case Kind::save: copyWords(main, stores.at(step.store.value).memory.as<float>(std::uint64_t{at[1]} * sizeof(float)), in(at[0]), n); return;
            case Kind::restore: copyWords(main, in(at[1]), stores.at(step.store.value).memory.as<float>(std::uint64_t{at[0]} * sizeof(float)), n); return;
            case Kind::matvec: {
                Matrix m = matrices.at(step.matrix.value);
                if (n != 0) {
                    if ((m.kind != MatrixKind::bf16 && m.kind != MatrixKind::whole8 && m.kind != MatrixKind::whole6) || n > m.rows) throw std::runtime_error("this matrix does not give its first rows");
                    m.held = m.rows;
                    m.rows = n;
                }
                product(main, m, flag, in(at[0]), in(at[1]), at[2]);
                return;
            }
            case Kind::matmat: {
                const Matrix& m = matrices.at(step.matrix.value);
                const std::uint32_t stride = at[2] != 0 ? at[2] : m.rows, inputStride = at[3] != 0 ? at[3] : m.columns;
                if (shares(m, n)) {
                    shareProducts(m, flag, in(at[0]), inputStride, in(at[1]), stride, n, at[5]);
                    return;
                }
                // Tokens that follow one another go to the tiles of a context that has them, which keep the bits of a product alone;
                // those kernels read no flag, so a program that stops takes a product per token, as do strides.
                if (flag == nullptr && stride == m.rows && inputStride == m.columns) {
                    products(m, in(at[0]), in(at[1]), n);
                    if (at[5] != 0) each("roundValues", n * m.rows, in(at[1]), n * m.rows);   // the tiles do not round: the step a rounded product spares
                }
                else
                    for (std::uint32_t t = 0; t < n; ++t) product(main, m, flag, in(at[0] + std::uint64_t{t} * inputStride), in(at[1] + std::uint64_t{t} * stride), at[5]);
                return;
            }
            case Kind::roundBf16: each("roundValues", n, in(at[0]), n); return;
            case Kind::fakeQuantFp8: each("fakeQuantFp8", n / at[2], in(at[0]), in(at[1]), n / at[2], at[2]); return;
            case Kind::clampedRelu2: each("clampedRelu2", n, in(at[0]), n, activationTable(step.epsilon)); return;
            case Kind::add: each("addTo", n, in(at[0]), in(at[1]), n); return;
            case Kind::mixStreams: each("mixStreams", n, in(at[0]), in(at[1]), n, factorsOf(step)); return;
            case Kind::writeStreams: each("writeStreams", n, in(at[0]), in(at[1]), n, factorsOf(step)); return;
            case Kind::rmsNorm:
                if (step.exact) throw std::runtime_error("this device has no exact norm");
                each("rmsNormSums", (n + 63) / 64, in(at[0]), in(at[2]), n);
                each("rmsNorm", n, data(step.matrix), in(at[0]), in(at[1]), in(at[2]), n, step.epsilon);
                return;
            case Kind::layerNorm:
                for (std::uint32_t pass = 0; pass < 2; ++pass) each("layerNormSums", (n + 63) / 64, in(at[0]), in(at[2]), n, pass);
                each("layerNorm", n, data(step.matrix), in(at[0]), in(at[1]), in(at[2]), n, step.epsilon);
                return;
            case Kind::gdpConvolve: each("gdpConvolve", n, data(step.matrix), in(at[0]), in(at[1]), in(at[2]), n); return;
            case Kind::gdpRecur:
                each("gdpRecur", step.gdp.heads * step.gdp.valueDim, data(step.matrix), in(at[0]), in(at[1]), in(at[2]), in(at[3]), in(at[4]), in(at[5]), step.gdp);
                return;
            case Kind::gdpGate: each("gdpGate", step.gdp.heads * step.gdp.valueDim, data(step.matrix), in(at[0]), in(at[1]), in(at[2]), step.gdp.heads, step.gdp.valueDim, step.epsilon); return;
            case Kind::fp8Rows: each("fp8Rows", n, in(at[0]), in(at[1]), in(at[2]), n, at[3]); return;
            case Kind::indexerScores: each("indexerScores", n, in(at[0]), in(at[1]), in(at[2]), in(at[3]), in(at[4]), n, at[5], at[6], step.epsilon); return;
            case Kind::topK: {
                float *const scores = in(at[0]), *const scratch_ = in(at[1]);
                each("topKClear", 256, scratch_);
                for (std::uint32_t byte = 4; byte-- > 0;) {
                    each("topKCount", n, scores, scratch_, n, byte);
                    each("topKPick", 1, scratch_, at[3], byte);
                }
                each("topKBlocks", (n + 63) / 64, scores, scratch_, n);
                each("topKOffsets", 1, scratch_, n);
                each("topKWrite", (n + 63) / 64, scores, scratch_, in(at[2]), n);
                return;
            }
            case Kind::sparseAttend: {
                const std::uint32_t heads = step.gdp.heads, width = step.gdp.valueDim;
                const AttendSizes   sizes{heads, width, n};
                const void* const   selected = at[5] == Program::everyPosition ? nullptr : in(at[5]);
                each("sparseScores", heads * n, in(at[0]), in(at[1]), in(at[2]), selected, in(at[6]), sizes);
                each("sparseWeights", heads, in(at[6]), sizes);
                each("sparseSums", heads * width, in(at[3]), in(at[4]), selected, in(at[6]), in(at[7]), sizes);
                return;
            }
            case Kind::route:
                each("routeExperts", 1, work.as(), data(step.matrix), in(at[0]), in(at[1]), in(at[2]), RouteSizes{n, step.gdp.heads, step.gdp.keyDim, step.epsilon, step.gdp.valueDim});
                return;
            case Kind::routedProducts: {
                const float* const  chosen = in(std::uint64_t{at[0]} + n), *const none = nullptr;
                float* const        raw    = in(at[2]);
                const std::uint32_t blocks = n * (hidden / 32);
                launch(main, "expertProduct", groups(hidden, rowsOfGroup), n, flag, allSlots(), first, chosen, in(at[1]), std::uint32_t{0}, raw, expertTable);
                if (quantize) each("fakeQuantFp8", blocks, raw, raw, blocks, std::uint32_t{32});
                launch(main, "expertProduct", groups(latent, rowsOfGroup), n, flag, allSlots(), second, chosen, raw, hidden, in(at[3]), none);
                return;
            }
            case Kind::mixExperts: each("mixExperts", n, in(std::uint64_t{at[0]} + 2 * std::uint64_t{at[3]}), in(at[1]), in(at[2]), n, at[3]); return;
            case Kind::groupedProducts: groupedProducts(step, flag, slot); return;
            case Kind::mark:
                if (slot.run.marked.size() == slot.marks.size()) slot.marks.push_back(context->makeEvent());
                context->stamp(main, slot.marks[slot.run.marked.size()]);
                slot.run.marked.push_back(n);
                return;
            case Kind::shortlist: throw std::runtime_error("this device does not list the largest values");
            case Kind::milestone: return;   // waitMilestone() waits for the whole program
            }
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
            const auto         across  = [this](std::uint32_t rows) { return groups(rows, rowsOfGroup); };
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

        std::unique_ptr<streams::Context>                    context;
        std::vector<std::pair<const char*, streams::Kernel>> kernels;
        streams::Stream                                      main     = nullptr;
        streams::Event                                       mainOver = nullptr;
        bool                                             mainBusy = false, mainOpen = false;   // sent and not seen over; being given work
        std::uint32_t                                    rowsOfGroup = 64, rowsAlone = 64;
        Memory                                           staging, inputs, results;
        Memory                                           encoder, encoderUpload, encoderDownload;
        std::vector<Arena>                               arenas;
        std::vector<Matrix>                              matrices;
        std::uint64_t                                    total = 0;
        timeline::DeviceActivity                         done;
        std::uint64_t launches = 0;   // of kernels since the device was opened
        double                                           recordingSince = 0, idleSince = 0;
        // Experts
        streams::Stream                                      expertStream = nullptr;
        streams::Event                                       expertOver   = nullptr;
        Memory                                           activations, expertInputs, expertOutputs, scratch, arenaTable;
        std::vector<float>                               activationScales;
        std::vector<Memory>                              expertArenas;
        std::vector<Memory>                              hostArenas;         // blocks the engine fills, after those of the device in the table when slots reach them
        Memory                                           passing;            // where a step copies experts of the host
        std::uint32_t                                    passingSlots = 0;   // of both halves; 0: hostSlot() gives none
        std::array<Half, 2>                              halves;
        streams::Stream                                  copyStream = nullptr;
        streams::Event                                   copiesOver = nullptr;
        bool                                             serialCopies = false, timedCopies = false;
        const float*                                     expertTable = nullptr;
        ExpertMatrix                                     first, second;
        bool                                             shareExperts = false;
        std::uint32_t                                    latent = 0, hidden = 0, codeWords = 0, scaleWords = 0, slotCount = 0, slotsPerArena = 1, pendingExperts = 0;
        bool                                             integerExperts = false, quantize = false, expertsOut = false;
        execution::Ticket                                expertTicket;      // of the outputs collectExperts() will give
        std::array<std::optional<Program>, preparedPlaces> ready;           // what submitPrepared() sends
        std::optional<execution::Ticket>                 expertsRunning;    // until its event has been seen
        // Programs
        Memory                                           work;
        std::size_t                                      workFloats = 0;
        std::vector<Store>                               stores;
        std::array<ProgramSlot, programsAhead>           programSlots;
        std::size_t                                      nextSlot = 0;      // the oldest, taken by the next program
        std::vector<Run>                                 unclaimed;         // programs over that nobody has waited for yet
        std::array<double, Program::parts>               seconds{};
        execution::Scheduler                             tickets{*this, 0, 2, UINT64_MAX};
    };

}   // namespace

std::unique_ptr<Device> openHip(int hipIndex) {
    return std::make_unique<StreamDevice>(hip::openContext(hipIndex));
}

std::unique_ptr<Device> openCuda(int cudaIndex) {
    return std::make_unique<StreamDevice>(cuda::openContext(cudaIndex));
}

std::unique_ptr<Device> openMetal(int metalIndex, bool shareExperts) {
    return std::make_unique<StreamDevice>(metal::openContext(metalIndex), shareExperts);
}

std::unique_ptr<Device> openD3d12(int d3d12Index) {
    return std::make_unique<StreamDevice>(d3d12::openContext(d3d12Index));
}

std::string_view nameOf(Api api) {
    return api == Api::hip ? "hip" : api == Api::cuda ? "cuda" : api == Api::metal ? "metal" : api == Api::d3d12 ? "d3d12" : "vulkan";
}
Api apiNamed(std::string_view name) {
    return name == "hip" ? Api::hip : name == "cuda" ? Api::cuda : name == "metal" ? Api::metal : name == "d3d12" ? Api::d3d12 : Api::vulkan;
}

hw::BackgroundLoad deviceLoad(int vulkanIndex) {
    return {hw::LinkLoad::deviceCompute, [vulkanIndex](const std::atomic<bool>& stop, std::atomic<bool>& ready) {
        try {
            constexpr std::size_t            side = 4096;
            const auto                       device = open(vulkanIndex);
            const std::vector<std::uint16_t> weights(side * side, std::uint16_t{0x3C00});   // 2^-7
            const auto                       matrix = device->addMatrix(weights.data(), side, side);
            const std::vector<float>         x(side, 1.0F);
            // Enough products in a submission for the way back to the host to be a small part of the time.
            constexpr std::size_t   products = 32;
            std::vector<float>      y(side * products);
            std::vector<Operation>  batch;
            for (std::size_t i = 0; i < products; ++i) batch.push_back({matrix, x.data(), y.data() + i * side});
            do {
                device->run(batch);
                ready = true;
            } while (!stop);
            return true;
        }
        catch (const std::exception&) {
            return false;
        }
    }};
}

namespace {
    /// The index the runtime of `api` gives to that adapter; throws std::runtime_error with the reason when it cannot compute on it.
    int nativeIndex(Api api, int vulkanIndex) {
        const auto adapters = hw::enumerateVulkan();
        const auto asked    = std::ranges::find(adapters, vulkanIndex, &hw::Gpu::vulkanIndex);
        const bool known    = asked != adapters.end();
        const auto indexIn  = [](const auto& runtime, const auto& find, const char* absent) {
            if (!runtime.unavailable.empty()) throw std::runtime_error(runtime.unavailable);
            const auto* device = find(runtime);
            if (device == nullptr) throw std::runtime_error(absent);
            return device->index;
        };
        if (api == Api::metal)
            return indexIn(metal::runtime(), [&](const auto& runtime) { return known ? metal::named(runtime, asked->name) : nullptr; },
                           "Metal ne montre pas ce GPU, ou LocalMind n'a pas de noyaux pour lui");
        if (api == Api::cuda)
            return indexIn(cuda::runtime(), [&](const auto& runtime) { return known ? cuda::at(runtime, asked->pciAddress) : nullptr; }, "CUDA ne montre pas cette carte");
        if (api == Api::d3d12) {
            const auto* card = known ? d3d12::at(d3d12::runtime(), asked->luid, asked->nodeMask) : nullptr;
            if (card != nullptr && !card->unsupported.empty()) throw std::runtime_error(card->unsupported);
            if (!d3d12::hasKernels()) throw std::runtime_error("LocalMind a été construit sans les noyaux Direct3D 12.");
            return indexIn(d3d12::runtime(), [&](const auto&) { return card; }, "Direct3D 12 ne montre pas cette carte");
        }
        return indexIn(hip::runtime(), [&](const auto& runtime) { return known ? hip::at(runtime, asked->pciAddress) : nullptr; }, "HIP ne montre pas cette carte");
    }
}   // namespace

Api preferredApi(int vulkanIndex, bool drafts) {
    if (vulkanIndex < 0 || drafts) return Api::vulkan;
    for (const auto& [api, built] : {std::pair{Api::metal, metal::built()}, std::pair{Api::cuda, cuda::built()}}) {
        if (!built) continue;
        try {
            (void)nativeIndex(api, vulkanIndex);
            return api;
        }
        catch (const std::exception&) {   // a virtual GPU, a chip without kernels, the card of another vendor, no driver
        }
    }
    return Api::vulkan;
}

std::vector<Api> nativeApis(int vulkanIndex) {
    std::vector<Api> out;
    for (const auto& [api, built] : {std::pair{Api::cuda, cuda::built()}, std::pair{Api::hip, hip::built()}, std::pair{Api::metal, metal::built()}, std::pair{Api::d3d12, d3d12::hasKernels()}}) {
        if (!built) continue;
        try {
            (void)nativeIndex(api, vulkanIndex);
            out.push_back(api);
        }
        catch (const std::exception&) {   // that runtime does not drive this adapter
        }
    }
    return out;
}

Opened openWith(Api wanted, int vulkanIndex, HostMemory hostMemory, std::uint32_t rowsPerGroup, bool showCopyEngines) {
    std::string instead;
    if (wanted != Api::vulkan) {
        try {
            const int index = nativeIndex(wanted, vulkanIndex);
            return {wanted == Api::metal ? openMetal(index) : wanted == Api::cuda ? openCuda(index) : wanted == Api::d3d12 ? openD3d12(index) : openHip(index), wanted, {}};
        }
        catch (const std::exception& error) {
            instead = error.what();
        }
    }
    return {open(vulkanIndex, 0, hostMemory, rowsPerGroup, showCopyEngines), Api::vulkan, std::move(instead)};
}

}   // namespace lm::compute
