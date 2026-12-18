// LocalMind - unit tests of the core (no framework: each check prints its failure and the process exit code tells).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

import lm.compute;
import lm.engine;
import lm.hub;
import lm.hw;
import lm.json;
import lm.kernels;
import lm.model;
import lm.openai;
import lm.plan;
import lm.tokenizer;
import lm.util;

namespace {
int failures = 0;
void check(bool condition, const char* what) {
    if (!condition) {
        ++failures;
        std::printf("FAILED: %s\n", what);
    }
}

const char* const nanoParameters = R"({"dim":3072,"n_layers":72,"vocab_size":262144,"max_position_embeddings":1048576,"tied_embeddings":false,
 "moe":{"num_experts":512,"num_experts_per_tok":10,"num_shared_experts":1,"expert_hidden_dim":4096,"expert_latent_dim":768},
 "vision_encoder":{"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":30},
 "mtp":{"n_layers":1,"depth":3},"gdp":{"n_qk_heads":24},
 "hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"})";

lm::model::ModelInfo nano() {
    lm::model::ModelInfo info;
    info.repository   = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    info.parameters   = lm::Json::parse(nanoParameters);
    info.files        = {{"consolidated-00001-of-00001.safetensors", 63283851710ULL}, {"params.json", 3908}};
    info.architecture = lm::model::detectArchitecture(info.parameters, info.files);
    info.weights      = lm::model::estimate(info.architecture, info.parameters, info.files);
    info.complete     = true;
    return info;
}

/// SHA-256 of a text (FIPS 180-4), to tell which tekken.json the reference ids were made from.
std::string sha256(const std::string& message) {
    static const std::uint32_t k[64] = {0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74,
        0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70,
        0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f,
        0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string   data = message;
    data += '\x80';
    while (data.size() % 64 != 56) data += '\0';
    const std::uint64_t bits = static_cast<std::uint64_t>(message.size()) * 8;
    for (int i = 7; i >= 0; --i) data += static_cast<char>(bits >> (8 * i) & 0xFF);
    const auto rotate = [](std::uint32_t x, int n) { return x >> n | x << (32 - n); };
    for (std::size_t block = 0; block < data.size(); block += 64) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = static_cast<std::uint32_t>(static_cast<unsigned char>(data[block + 4 * i])) << 24 | static_cast<std::uint32_t>(static_cast<unsigned char>(data[block + 4 * i + 1])) << 16 |
                   static_cast<std::uint32_t>(static_cast<unsigned char>(data[block + 4 * i + 2])) << 8 | static_cast<unsigned char>(data[block + 4 * i + 3]);
        for (int i = 16; i < 64; ++i)
            w[i] = w[i - 16] + (rotate(w[i - 15], 7) ^ rotate(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (rotate(w[i - 2], 17) ^ rotate(w[i - 2], 19) ^ w[i - 2] >> 10);
        std::uint32_t v[8];
        std::copy(h, h + 8, v);
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t t1 = v[7] + (rotate(v[4], 6) ^ rotate(v[4], 11) ^ rotate(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
            const std::uint32_t t2 = (rotate(v[0], 2) ^ rotate(v[0], 13) ^ rotate(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            std::copy_backward(v, v + 7, v + 8);
            v[4] += t1;
            v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return out;
}
}   // namespace

int main() {
    using lm::Json;
    {   // JSON round trip
        const auto j = Json::parse(R"({"a":[1,2.5,true,null,"x\n\u00e9\ud83d\ude00"],"b":{"c":-3}})");
        check(j["a"].items().size() == 5, "json array size");
        check(j["a"].items()[1].asNumber() == 2.5, "json number");
        check(j["b"]["c"].asInt() == -3, "json nested");
        check(j["a"].items()[4].asString() == "x\n\xc3\xa9\xf0\x9f\x98\x80", "json unicode escapes");
        check(Json::parse(j.dump()).dump() == j.dump(), "json round trip");
        bool threw = false;
        try {
            Json::parse("{\"a\":}");
        }
        catch (const std::exception&) {
            threw = true;
        }
        check(threw, "json rejects malformed input");
    }
    {   // safetensors header
        const std::string   header = R"({"__metadata__":{"format":"pt"},"layers.3.experts.7.w1.weight":{"dtype":"U8","shape":[4096,384],"data_offsets":[0,1572864]},"norm.weight":{"dtype":"BF16","shape":[3072],"data_offsets":[1572864,1579008]}})";
        std::string         file(8, '\0');
        const std::uint64_t n = header.size();
        std::memcpy(file.data(), &n, 8);
        file += header;
        std::vector<lm::model::Tensor> tensors;
        check(lm::model::parseSafetensorsHeader(file.substr(0, 20), 0, tensors) == 0, "safetensors asks for more bytes");
        check(lm::model::parseSafetensorsHeader(file, 0, tensors) == 8 + n, "safetensors header size");
        check(tensors.size() == 2 && tensors[0].offset == 8 + n && tensors[1].size == 6144, "safetensors tensors");
        check(lm::model::classify(tensors[0], lm::model::Family::nemochonk) == lm::model::WeightClass::expert, "expert class");
        check(lm::model::classify(tensors[1], lm::model::Family::nemochonk) == lm::model::WeightClass::trunk, "trunk class");
    }
    {   // architecture and placement of Mistral 5 Nano
        const auto info = nano();
        const auto& a   = info.architecture;
        check(a.family == lm::model::Family::nemochonk, "nemochonk detected");
        check(a.layers == 40 && a.moeLayers == 28 && a.expertsPerLayer == 512 && a.expertsPerToken == 10, "nemochonk geometry");
        check(info.weights.expertCount == 14336, "expert count");
        check(info.weights.bytesPerExpert == 4096ULL * 768 + 4096ULL * 768 / 16, "bytes per expert");
        for (const auto& machine : lm::plan::presets()) {
            const auto plan = lm::plan::place(info, machine);
            check(plan.expertsVram + plan.expertsRam + plan.expertsSsd == info.weights.expertCount, "every expert is placed once");
            check(std::fabs(plan.hitVram + plan.hitRam + plan.hitSsd - 1.0) < 1e-9, "hit shares sum to one");
            check(plan.vramBytes <= plan.vramBudget || machine.unified, "VRAM budget respected");
            check(machine.unified ? plan.vramBytes + plan.ramBytes <= plan.ramBudget : plan.ramBytes <= plan.ramBudget, "RAM budget respected");
            check(plan.tokensPerSecond > 0, "speed estimated");
        }
        const auto presets = lm::plan::presets();
        check(lm::plan::place(info, presets[1]).tokensPerSecond > lm::plan::place(info, presets[0]).tokensPerSecond, "32 GiB card beats 16 GiB card");
        check(lm::plan::place(info, presets[2]).expertsSsd > 0, "a 16 GiB machine streams experts from the SSD");
    }
    {   // an integrated GPU: unified memory, or a carve-out reserved by the firmware that the system does not count
        constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
        lm::hw::Inventory inventory;
        inventory.cpu.physicalCores     = 16;
        inventory.memory.totalBytes     = 32 * GiB;
        inventory.memory.availableBytes = 7 * GiB;
        lm::hw::Gpu gpu;
        gpu.name        = "Radeon 8060S";
        gpu.kind        = lm::hw::GpuKind::integrated;
        gpu.vulkanIndex = 0;
        gpu.vramTotalBytes   = 96 * GiB;   // Windows, 96 GiB set aside in the firmware
        gpu.sharedTotalBytes = 16 * GiB;
        inventory.gpus.push_back(gpu);
        const lm::hw::Sample now;
        const auto carveOut = lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json());
        check(!carveOut.unified && carveOut.vramBytes == 96 * GiB, "a firmware carve-out is the GPU's own memory");
        check(lm::plan::place(nano(), carveOut).expertsVram > 0, "experts go to a firmware carve-out");
        inventory.gpus[0].vramTotalBytes   = 512 << 20;   // Linux, small carve-out and a large GTT
        inventory.gpus[0].sharedTotalBytes = 24 * GiB;
        const auto unified = lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json());
        check(unified.unified && unified.vramBytes == 7 * GiB, "a small carve-out with a large GTT is unified memory");
        inventory.gpus[0].vramTotalBytes   = 16 * GiB;   // one device-local heap that is part of the system memory
        inventory.gpus[0].sharedTotalBytes = 0;
        const auto single = lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json());
        check(single.unified && single.vramBytes == 7 * GiB, "a single device-local heap inside the system memory is unified memory");
    }
    {   // the space a download needs is looked for on the volume of the hub cache, not on the roomiest one
        constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
        lm::hw::Inventory inventory;
        lm::hw::Disk cache, other;
        cache.mountPoint = "C:\\";
        cache.freeBytes  = 100 * GiB;
        cache.holdsModelCache = true;
        other.mountPoint = "D:\\";
        other.freeBytes  = 900 * GiB;
        inventory.disks  = {other, cache};
        const lm::hw::Sample now;
        check(lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json()).ssdFreeBytes == 100 * GiB, "free space is the one of the cache volume");
        inventory.disks[1].freeBytes = 0;
        check(lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json()).ssdFreeBytes > 0, "a full cache volume is not an unknown one");
        inventory.disks[1].freeBytes = 100 * GiB;
        inventory.disks[1].holdsModelCache = false;
        check(lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json()).ssdFreeBytes == 900 * GiB, "without a cache volume, the roomiest one");
    }
    {   // resuming a conversation: which tokens of the new prompt the state already holds
        using Ids         = std::vector<std::int32_t>;
        const auto resume = [](const Ids& fed, std::size_t checkpoint, const Ids& prompt) { return lm::engine::resumePoint(fed, checkpoint, prompt); };
        check(resume({}, 0, {1, 2, 3}) == 0, "resume: nothing was fed");
        check(resume({1, 2, 3, 4}, 2, {1, 2, 3, 4, 5}) == 4, "resume: the prompt extends the live state");
        check(resume({1, 2, 3, 90, 91, 4}, 2, {1, 2, 3, 4, 5}) == 2, "resume: dropped reasoning goes back to the checkpoint");
        check(resume({1, 2, 3, 4}, 2, {1, 2, 3}) == 2, "resume: the same prompt again feeds its last token");
        check(resume({1, 2, 3}, 0, {1, 2, 3}) == 0, "resume: no logits are kept for a prompt already read");
        check(resume({1, 2, 3, 4}, 3, {1, 2, 9, 4, 5}) == 0, "resume: a change before the checkpoint starts over");
        check(resume({1, 2}, 1, {7, 8, 9}) == 0, "resume: another conversation starts over");
        check(resume({1, 2}, 1, {}) == 0, "resume: empty prompt");
    }
    {   // Tekken pre-split: the pieces a backtracking regex engine gives for the published pattern
        const auto same = [](std::string_view text, std::vector<std::string_view> expected) { return lm::tekkenSplit(text) == expected; };
        check(same("Hello world", {"Hello", " world"}), "split words");
        check(same("Hello, World!", {"Hello", ",", " World", "!"}), "split punctuation");
        check(same("1234567", {"1", "234", "567"}), "split digits by thousands");
        check(same("12345", {"12", "345"}), "split five digits");
        check(same("12 345", {"12", " ", "345"}), "split digits around a space");
        check(same("a  b", {"a", " ", " b"}), "split double space");
        check(same("x\n\ny", {"x", "\n\n", "y"}), "split newlines");
        check(same("a \n b", {"a", " \n", " b"}), "split whitespace up to its last newline");
        check(same("foo_bar", {"foo", "_bar"}), "split identifier");
        check(same("HTTPServer", {"HTTPServer"}), "split capitals then lower case");
        check(same("ABC", {"ABC"}), "split capitals");
        check(same("na\xc3\xafve caf\xc3\xa9", {"na\xc3\xafve", " caf\xc3\xa9"}), "split accented words");
        check(same("end.\n", {"end", ".\n"}), "split symbol with trailing newline");
        check(same("a ...", {"a", " ..."}), "split space before symbols");
        check(same("tail  ", {"tail", "  "}), "split trailing spaces");
    }
    {   // number formats
        using namespace lm::kernels;
        check(roundBf16(1.0F) == 1.0F && roundBf16(1.00390625F) == 1.0F && roundBf16(1.01171875F) == 1.015625F, "bf16 rounds to nearest even");
        check(roundE4M3(448.0F) == 448.0F && roundE4M3(1000.0F) == 448.0F && roundE4M3(-3.3F) == -3.25F && roundE4M3(0.001F) == 0.001953125F, "e4m3 rounding");
        check(pow2Scale(448.0F) == 1.0F && pow2Scale(449.0F) == 2.0F && pow2Scale(0.0F) == 0.0F && pow2Scale(100.0F) == 0.25F, "power-of-two scale rounds up");
        // MXFP4 product against a scalar decode of the same bytes
        std::mt19937 random(7);
        const std::size_t rows = 5, columns = 96;
        std::vector<std::uint8_t> codes(rows * columns / 2), scales(rows * columns / 32);
        std::vector<float> x(columns), y(rows);
        for (auto& c : codes) c = static_cast<std::uint8_t>(random());
        for (auto& sc : scales) sc = static_cast<std::uint8_t>(120 + random() % 12);
        for (auto& v : x) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 500.0F;
        matvecMxfp4(codes.data(), scales.data(), rows, columns, x.data(), y.data());
        {   // the product of several vectors at once gives each of them exactly its own product
            bool identical = true;
            for (const std::size_t count : {1U, 5U, 8U, 11U}) {
                std::vector<float> many(count * columns), together(count * rows), alone(rows);
                for (auto& v : many) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 500.0F;
                lm::kernels::matmulMxfp4(codes.data(), scales.data(), rows, columns, many.data(), count, together.data());
                for (std::size_t t = 0; t < count; ++t) {
                    matvecMxfp4(codes.data(), scales.data(), rows, columns, many.data() + t * columns, alone.data());
                    identical = identical && std::equal(alone.begin(), alone.end(), together.begin() + static_cast<std::ptrdiff_t>(t * rows));
                }
            }
            check(identical, "matmulMxfp4 gives every vector the result of matvecMxfp4, bit for bit");
        }
        static const float e2m1[8] = {0, 0.5F, 1, 1.5F, 2, 3, 4, 6};
        bool close = true;
        for (std::size_t r = 0; r < rows; ++r) {
            double expected = 0;
            for (std::size_t c = 0; c < columns; ++c) {
                const std::uint8_t byte = codes[r * columns / 2 + c / 2];
                const unsigned code = c % 2 == 0 ? byte & 0x0FU : byte >> 4;
                const double weight = (code & 8U ? -1.0 : 1.0) * e2m1[code & 7U] * std::ldexp(1.0, static_cast<int>(scales[r * columns / 32 + c / 32]) - 127);
                expected += weight * x[c];
            }
            close = close && std::fabs(expected - y[r]) <= 1e-5 * (1.0 + std::fabs(expected));
        }
        check(close, "MXFP4 product matches the scalar decode");
        std::vector<std::uint16_t> w(3 * 40);
        std::vector<float> in(40), out(3);
        for (auto& v : w) v = static_cast<std::uint16_t>(0x3C00 + random() % 0x400);
        for (auto& v : in) v = static_cast<float>(random() % 100) / 50.0F - 1.0F;
        matvecBf16(w.data(), 3, 40, in.data(), out.data());
        double expected = 0;
        for (std::size_t c = 0; c < 40; ++c) expected += static_cast<double>(bf16ToFloat(w[40 + c])) * in[c];
        check(std::fabs(expected - out[1]) < 1e-4, "BF16 product");
    }
    // The GPU product against the CPU one, on every adapter that is not a software rasteriser. With LOCALMIND_TEST_SOFTWARE_GPU=1 (the
    // lavapipe job of the CI) the software rasterisers are tested too, and a missing or unusable one is a failure, not a skip.
    const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
    int        softwareTested = 0;   // the software rasterisers that went through the tests
    if (lm::compute::available()) {
        for (const auto& gpu : lm::hw::enumerateVulkan()) {
            if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
            try {
                const auto device = lm::compute::open(gpu.vulkanIndex);
                std::mt19937 random(11);
                const std::size_t rows = 1000, columns = 3072;
                std::vector<std::uint16_t> w(rows * columns);
                std::vector<float> x(columns), cpu(rows), fromDevice(rows), second(rows);
                for (auto& v : w) v = static_cast<std::uint16_t>((random() & 0x8000U) | (0x3800U + random() % 0x800U));
                for (auto& v : x) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 700.0F;
                const auto padding = device->addMatrix(w.data(), 7, columns);   // so that the tested matrix does not start at offset 0
                const auto id      = device->addMatrix(w.data(), rows, columns);
                (void)padding;
                const lm::compute::Operation operations[] = {{id, x.data(), fromDevice.data()}, {id, x.data(), second.data()}};
                device->run(operations);
                lm::kernels::matvecBf16(w.data(), rows, columns, x.data(), cpu.data());
                double worst = 0;
                for (std::size_t r = 0; r < rows; ++r) worst = std::max({worst, static_cast<double>(std::fabs(cpu[r] - fromDevice[r])), static_cast<double>(std::fabs(cpu[r] - second[r]))});
                check(worst < 2e-3, "GPU BF16 product matches the CPU");
                std::printf("GPU product on %s: largest difference %.2e\n", device->name().c_str(), worst);

                // Experts: two MXFP4 matrices with the activation and its FP8 rounding in between.
                const std::size_t latent = 768, hidden = 4096;
                device->configureExperts(latent, hidden, 16.0F, true, 5);
                check(device->expertSlots() == 5, "expert slots allocated");
                std::vector<std::vector<std::uint8_t>> w1(2), s1(2), w2(2), s2(2);
                for (int e = 0; e < 2; ++e) {
                    w1[e].resize(hidden * latent / 2), s1[e].resize(hidden * latent / 32), w2[e].resize(latent * hidden / 2), s2[e].resize(latent * hidden / 32);
                    for (auto* codes : {&w1[e], &w2[e]})
                        for (auto& c : *codes) c = static_cast<std::uint8_t>(random());
                    for (auto& sc : s1[e]) sc = static_cast<std::uint8_t>(118 + random() % 6);
                    for (auto& sc : s2[e]) sc = static_cast<std::uint8_t>(116 + random() % 6);
                }
                const lm::compute::Device::ExpertUpload uploads[] = {{4, w1[0].data(), s1[0].data(), w2[0].data(), s2[0].data()}, {1, w1[1].data(), s1[1].data(), w2[1].data(), s2[1].data()}};
                device->storeExperts(uploads);
                std::vector<float> input(latent), fromGpu(2 * latent), expected(latent), mid(hidden);
                for (auto& v : input) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 300.0F;
                lm::kernels::fakeQuantFp8(input.data(), latent, 32);
                const std::uint32_t slots[] = {1, 4};
                device->submitExperts(slots, input.data());
                device->collectExperts(fromGpu.data());
                double worstExpert = 0, scale = 0;
                for (int k = 0; k < 2; ++k) {
                    const int e = k == 0 ? 1 : 0;
                    lm::kernels::matvecMxfp4(w1[e].data(), s1[e].data(), hidden, latent, input.data(), mid.data());
                    for (auto& v : mid) v = lm::kernels::roundBf16(v);
                    lm::kernels::clampedRelu2(mid.data(), hidden, 16.0F);
                    lm::kernels::fakeQuantFp8(mid.data(), hidden, 32);
                    lm::kernels::matvecMxfp4(w2[e].data(), s2[e].data(), latent, hidden, mid.data(), expected.data());
                    for (std::size_t i = 0; i < latent; ++i) {
                        worstExpert = std::max(worstExpert, static_cast<double>(std::fabs(expected[i] - fromGpu[k * latent + i])));
                        scale       = std::max(scale, static_cast<double>(std::fabs(expected[i])));
                    }
                }
                check(scale > 0 && worstExpert / scale < 2e-2, "GPU experts match the CPU");
                std::printf("GPU experts: largest difference %.2e for outputs up to %.2e\n", worstExpert, scale);
                if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
            }
            catch (const std::exception& e) {
                if (softwareGpu) check(false, "the GPU tests ran on the software rasteriser");
                std::printf("GPU test skipped on %s: %s\n", gpu.name.c_str(), e.what());
            }
        }
    }
    if (softwareGpu) check(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
    {   // OpenAI chat completions requests
        using lm::openai::Error;
        const auto refused = [](const char* body) {
            try {
                (void)lm::openai::parseChatRequest(Json::parse(body));
            }
            catch (const Error& e) {
                return e.status;
            }
            return 0;
        };
        const auto request = lm::openai::parseChatRequest(Json::parse(
            R"({"model":"m","messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"Hel"},{"type":"text","text":"lo"}]}],
                "stream":true,"stream_options":{"include_usage":true},"reasoning_effort":"medium","min_p":0.05,"temperature":0.2,"top_p":0.9,"seed":7,"max_completion_tokens":50})"));
        check(request.messages.size() == 2 && request.messages[0].role == "system" && request.messages[1].content == "Hello", "messages: developer is system, text parts are joined");
        check(request.stream && request.includeUsage && request.sampling.reasoningEffort == "high" && request.sampling.maxTokens == 50 && request.sampling.seed == 7, "stream, usage, effort, limits");
        check(std::fabs(request.sampling.minP - 0.05F) < 1e-6F && std::fabs(request.sampling.temperature - 0.2F) < 1e-6F && std::fabs(request.sampling.topP - 0.9F) < 1e-6F, "sampling options");
        check(lm::openai::parseChatRequest(Json::parse(R"({"messages":[{"role":"user","content":"x"}]})")).sampling.reasoningEffort.empty(), "no effort asked: the default of the model");
        check(refused("[]") == 400 && refused(R"({"messages":[]})") == 400 && refused(R"({"messages":[{"role":"user","content":"x"}],"temperature":-1})") == 400 &&
                  refused(R"({"messages":[{"role":"user","content":"x"}],"min_p":1})") == 400 && refused(R"({"messages":[{"role":"user","content":"x"}],"n":2})") == 400 &&
                  refused(R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"extreme"})") == 400 && refused(R"({"messages":[{"role":"assistant","content":"x"}]})") == 400 &&
                  refused(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})") == 400 && refused(R"({"messages":[{"role":"robot","content":"x"}]})") == 400,
              "invalid requests are refused with 400");
        check(refused(R"({"messages":[{"role":"user","content":"x"}]})") == 0, "a valid request is accepted");
        {   // tools: normalised as mistral-common writes them, tool_choice, tool messages
            const auto withTools = lm::openai::parseChatRequest(Json::parse(
                R"({"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":null,"tool_calls":[{"id":"abc123xyz","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}}]},
                    {"role":"tool","tool_call_id":"abc123xyz","content":"sunny"}],
                    "tools":[{"type":"function","function":{"parameters":{"type":"object"},"name":"get_weather","strict":false}},{"type":"function","function":{"name":"ping"}}]})"));
            check(withTools.messages.size() == 3 && withTools.messages[1].toolCalls.size() == 1 && withTools.messages[1].toolCalls[0].name == "get_weather" &&
                      withTools.messages[1].toolCalls[0].arguments == "{\"city\": \"Paris\"}" && withTools.messages[2].role == "tool" && withTools.messages[2].toolCallId == "abc123xyz",
                  "assistant tool calls and tool results are read");
            check(withTools.sampling.tools.dump() == R"([{"type":"function","function":{"name":"get_weather","description":"","parameters":{"type":"object"}}},{"type":"function","function":{"name":"ping","description":"","parameters":{}}}])",
                  "tools are normalised: name, description, parameters");
            check(refused(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","strict":true}}]})") == 400,
                  "a function that asks for strict schema adherence is refused: the server does not constrain the arguments");
            check(lm::openai::parseChatRequest(Json::parse(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none"})")).sampling.tools.isNull(), "tool_choice none offers no tool");
            check(refused(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"})") == 400 &&
                      refused(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"f"}}})") == 400 &&
                      refused(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{}}]})") == 400 &&
                      refused(R"({"messages":[{"role":"tool","content":"x"}]})") == 400,
                  "a forced tool choice, a nameless function and a tool message without its call are refused");
            const char* calls = R"({"role":"assistant","content":null,"tool_calls":[{"id":"a1","function":{"name":"f","arguments":"{}"}},{"id":"b2","function":{"name":"g","arguments":"{}"}}]})";
            check(refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"b2","content":"r"},{"role":"tool","tool_call_id":"a1","content":"r"}]})").c_str()) == 0,
                  "results of parallel calls may come back in any order");
            check(refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"zz","content":"r"}]})").c_str()) == 400 &&
                      refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"a1","content":"r"},{"role":"tool","tool_call_id":"a1","content":"r"}]})").c_str()) == 400 &&
                      refused(R"({"messages":[{"role":"user","content":"x"},{"role":"tool","tool_call_id":"a1","content":"r"}]})") == 400,
                  "a result for a call that is not waiting for one is refused");
            check(refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"b2","content":"r"}]})").c_str()) == 400 &&
                      refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"a1","content":"r"},{"role":"user","content":"y"}]})").c_str()) == 400 &&
                      refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"user","content":"y"}]})").c_str()) == 400,
                  "a batch of calls with a result missing is refused, before the next message and at the end");
        }
    }
    {   // FP8 attention cache: every code round trips, and a stored row reads back as fakeQuantFp8 makes it
        bool codesRoundTrip = true;
        for (int code = 0; code < 256; ++code) {
            if (code == 0x7F || code == 0xFF) continue;
            const float v = lm::kernels::decodeE4M3(static_cast<std::uint8_t>(code));
            codesRoundTrip = codesRoundTrip && lm::kernels::roundE4M3(v) == v && (v == 0.0F || lm::kernels::encodeE4M3(v) == code);
        }
        check(codesRoundTrip, "E4M3 codes decode and encode back");
        check(lm::kernels::encodeE4M3(1.0F) == 0x38 && lm::kernels::encodeE4M3(-448.0F) == 0xFE && lm::kernels::decodeE4M3(0x01) == 1.0F / 512.0F, "E4M3 known codes");
        std::mt19937                          random(7);
        std::normal_distribution<float>       normal(0.0F, 3.0F);
        for (const bool fp8 : {true, false}) {
            lm::kernels::QuantizedRows rows(256, 128, fp8);
            std::vector<std::vector<float>> original;
            for (int r = 0; r < 20; ++r) {
                std::vector<float> row(256);
                for (auto& v : row) v = lm::kernels::roundBf16(normal(random) * (r % 3 == 0 ? 100.0F : r % 3 == 1 ? 1.0F : 0.001F));
                if (r == 5) std::fill(row.begin(), row.begin() + 128, 0.0F);   // a block of zeros has no scale
                original.push_back(row);
                rows.push(row.data());
            }
            bool exact = rows.rows() == 20;
            for (std::size_t r = 0; r < 20; ++r) {
                std::vector<float> expected = original[r], actual(256);
                if (fp8) lm::kernels::fakeQuantFp8(expected.data(), 256, 128);
                rows.decode(r, actual.data());
                exact = exact && expected == actual;
            }
            check(exact, fp8 ? "FP8 cache rows read back as fakeQuantFp8 makes them" : "BF16 cache rows read back unchanged");
            check(rows.bytes() == 20 * rows.bytesPerRow() && rows.bytesPerRow() == (fp8 ? 258U : 512U), "cache row sizes");
        }
    }
    {   // The sparse attention indexer beyond dsa.topk: size, causality, ranking, and agreement with a plain evaluation
        constexpr std::size_t width = 128, heads = 4, topK = 64;
        std::mt19937                    random(11);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::vector<float>              query(heads * width), weights(heads);
        for (auto& v : query) v = lm::kernels::roundE4M3(normal(random));
        for (auto& v : weights) v = normal(random) * 0.1F;
        lm::kernels::QuantizedRows keys(width, width, true);
        const auto selectAfter = [&](std::size_t positions) {
            while (keys.rows() < positions) {
                std::vector<float> key(width);
                for (auto& v : key) v = lm::kernels::roundBf16(normal(random));
                keys.push(key.data());
            }
            return lm::kernels::indexerSelect(query.data(), weights.data(), heads, keys, topK);
        };
        const auto atMost = selectAfter(topK - 1);
        check(atMost.size() == topK - 1 && atMost.front() == 0 && atMost.back() == topK - 2, "below topK every position is attended");
        check(selectAfter(topK).size() == topK, "exactly topK positions are all attended");
        bool sizeRight = true, causal = true, increasing = true, matchesPlain = true;
        for (const std::size_t positions : {topK + 1, 3 * topK, 10 * topK + 7, std::size_t{5000}}) {
            const auto selected = selectAfter(positions);
            sizeRight           = sizeRight && selected.size() == topK;
            causal              = causal && selected.back() < positions;
            increasing          = increasing && std::adjacent_find(selected.begin(), selected.end(), std::greater_equal<>{}) == selected.end();
            // The same ranking from dequantised keys in plain float arithmetic.
            std::vector<std::pair<float, std::uint32_t>> ranked;
            std::vector<float>                           key(width);
            for (std::uint32_t j = 0; j < positions; ++j) {
                keys.decode(j, key.data());
                float score = 0;
                for (std::size_t h = 0; h < heads; ++h) score += weights[h] * std::max(0.0F, lm::kernels::dot(query.data() + h * width, key.data(), width));
                ranked.emplace_back(score, j);
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto& l, const auto& r) { return l.first != r.first ? l.first > r.first : l.second < r.second; });
            std::vector<std::uint32_t> expected;
            for (std::size_t i = 0; i < topK; ++i) expected.push_back(ranked[i].second);
            std::sort(expected.begin(), expected.end());
            matchesPlain = matchesPlain && expected == selected;
        }
        check(sizeRight, "the indexer keeps topK positions");
        check(causal && increasing, "the indexer selection is causal, distinct and increasing");
        check(matchesPlain, "the indexer keeps the topK best scores");
        // A key that matches the query best is always selected, wherever it sits.
        lm::kernels::QuantizedRows planted(width, width, true);
        std::vector<float>         flat(width, 0.0F), strong(width);
        for (std::size_t i = 0; i < width; ++i) strong[i] = lm::kernels::roundBf16(query[i]);
        std::vector<float> oneHead(weights.begin(), weights.begin() + 1);
        oneHead[0] = 1.0F;
        for (std::size_t j = 0; j < 1000; ++j) planted.push(j == 321 ? strong.data() : flat.data());
        const auto found = lm::kernels::indexerSelect(query.data(), oneHead.data(), 1, planted, topK);
        check(std::binary_search(found.begin(), found.end(), 321U), "the best key is selected");
    }
    if (const char* path = std::getenv("LOCALMIND_TEST_TEKKEN")) {   // with a real tokeniser file: lossless round trips
        const lm::Tokenizer tokenizer(path);
        for (const char* text : {"Bonjour, qui es-tu ?", "Hello world!  Two  spaces\n\nNew para\r\n\tTab 1234567 12 345,67", "x = foo_bar(a[1], \"s\") // comment\n    return 3.14e-10;",
                                 "L'\xc3\xa9t\xc3\xa9 2026 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e \xf0\x9f\x99\x82", "   leading and trailing   "}) {
            const auto ids = tokenizer.encode(text);
            check(tokenizer.decode(ids) == text, "tokeniser round trip");
        }
        check(tokenizer.encode("Hello").size() == 1 && tokenizer.encode(" world").size() == 1, "common words are single tokens");
        const auto chat = tokenizer.encodeChat({{"user", "Hi"}}, "low");
        check(chat.front() == tokenizer.bos() && chat.back() == tokenizer.control("[/INST]"), "chat frame");
        std::printf("tokeniser %s, %zu tokens; chat:", tokenizer.version().c_str(), tokenizer.vocabularySize());
        for (const auto id : chat) std::printf(" %d", id);
        std::printf("\n  %s\n", tokenizer.decode(chat, true).c_str());

        {   // The scripted model, through the assembler of the API: reasoning apart from the answer, whole answer or deltas
            const auto                  mock = lm::engine::loadMock(path);
            lm::openai::Assembler       assembler;
            std::string                 streamedAnswer, streamedReasoning;
            const auto                  stats = mock->generate({{"user", "Hello there"}}, {}, [&](const lm::engine::TokenEvent& event) {
                for (const auto& delta : assembler.feed(event, mock->tokenizer())) {
                    streamedAnswer += delta["content"].asString();
                    streamedReasoning += delta["reasoning_content"].asString();
                }
                return true;
            });
            check(assembler.content() == "You said: Hello there" && streamedAnswer == assembler.content(), "the answer is assembled from the deltas");
            check(assembler.reasoning() == "Looking at: Hello there." && streamedReasoning == assembler.reasoning(), "the reasoning is kept apart");
            const auto whole = lm::openai::completion("chatcmpl-x", 1, "m", assembler, stats);
            check(whole["choices"].items()[0]["message"]["reasoning_content"].asString() == assembler.reasoning() && whole["choices"].items()[0]["finish_reason"].asString() == "stop" &&
                      whole["usage"]["total_tokens"].asInt() == whole["usage"]["prompt_tokens"].asInt() + whole["usage"]["completion_tokens"].asInt(),
                  "the completion carries the message, the finish reason and the usage");
            lm::engine::SamplingOptions limited;
            limited.maxTokens = 3;
            lm::openai::Assembler cut;
            const auto            cutStats = mock->generate({{"user", "Hello there"}}, limited, [&](const lm::engine::TokenEvent& event) {
                (void)cut.feed(event, mock->tokenizer());
                return true;
            });
            check(cutStats.generatedTokens == 3 && cut.finishReason(cutStats) == "length", "the token limit ends with finish_reason length");
            {   // the model calls a function: [TOOL_CALLS]name[ARGS]{arguments}
                const Json tools = Json::parse(R"([{"type":"function","function":{"name":"get_weather","description":"","parameters":{}}}])");
                lm::engine::SamplingOptions withTools;
                withTools.tools = tools;
                lm::openai::Assembler calling;
                std::vector<Json>     deltas;
                const auto            callStats = mock->generate({{"user", "What is the weather?"}}, withTools, [&](const lm::engine::TokenEvent& event) {
                    for (auto& delta : calling.feed(event, mock->tokenizer())) deltas.push_back(std::move(delta));
                    return true;
                });
                check(calling.calls().size() == 1 && calling.calls()[0].name == "get_weather" && calling.calls()[0].arguments == "{\"city\": \"Paris\"}" && calling.calls()[0].id.size() == 9, "a function call is assembled");
                check(calling.finishReason(callStats) == "tool_calls" && calling.message()["content"].isNull() && calling.message()["tool_calls"].items().size() == 1, "the message carries the call, finish_reason tool_calls");
                bool cutShortSaysLength = true;   // a limit reached anywhere in the call, control tokens included, is a length stop
                for (std::uint32_t limit = 1; limit < callStats.generatedTokens; ++limit) {
                    auto limited      = withTools;
                    limited.maxTokens = limit;
                    cutShortSaysLength = cutShortSaysLength && mock->generate({{"user", "What is the weather?"}}, limited, [](const lm::engine::TokenEvent&) { return true; }).stopReason == "length";
                }
                check(cutShortSaysLength, "a call cut short by max_tokens is a length stop");
                std::string streamedArguments, announcedName;
                for (const auto& delta : deltas)
                    for (const auto& call : delta["tool_calls"].items()) {
                        streamedArguments += call["function"]["arguments"].asString();
                        announcedName += call["function"]["name"].asString();
                    }
                check(streamedArguments == calling.calls()[0].arguments && announcedName == "get_weather", "the call is streamed: the name once, then the arguments piece by piece");
                // The result of the function goes back, and the model answers from it.
                lm::openai::Assembler answering;
                (void)mock->generate({{"user", "What is the weather?"}, {"assistant", "", {{calling.calls()[0].id, "get_weather", calling.calls()[0].arguments}}}, {"tool", "sunny", {}, calling.calls()[0].id}}, withTools,
                                     [&](const lm::engine::TokenEvent& event) {
                                         (void)answering.feed(event, mock->tokenizer());
                                         return true;
                                     });
                check(answering.content() == "The function said: sunny" && answering.calls().empty(), "the model answers from the result of the function");
                // A call that stops after [ARGS], or before it, is completed with an empty object, whole and streamed alike.
                for (const bool withArgs : {false, true}) {
                    lm::openai::Assembler cutShort;
                    std::string           streamed;
                    const auto            feedControl = [&](const char* name) {
                        for (const auto& delta : cutShort.feed({mock->tokenizer().control(name), {}, false}, mock->tokenizer()))
                            for (const auto& call : delta["tool_calls"].items()) streamed += call["function"]["arguments"].asString();
                    };
                    feedControl("[TOOL_CALLS]");
                    for (const auto& delta : cutShort.feed({mock->tokenizer().encode("f")[0], "f", false}, mock->tokenizer())) (void)delta;
                    if (withArgs) feedControl("[ARGS]");
                    for (const auto& delta : cutShort.finish())
                        for (const auto& call : delta["tool_calls"].items()) streamed += call["function"]["arguments"].asString();
                    check(cutShort.calls().size() == 1 && cutShort.calls()[0].arguments == "{}" && streamed == "{}", "an interrupted call has {} arguments, whole and streamed");
                }
            }
            check(lm::openai::serverSentEvent(Json::object().set("a", 1)) == "data: {\"a\":1}\n\n", "server-sent event framing");
        }

        // Token by token against mistral-common (tools/gen_tokenizer_reference.py): the corpus of texts, then the chat requests.
        const auto referenceText = lm::util::readFile(std::string(LOCALMIND_TEST_DATA) + "/tokenizer_reference.json");
        check(referenceText.has_value(), "tokeniser reference data is readable");
        const auto tekkenText = lm::util::readFile(path);
        const auto reference  = referenceText ? Json::parse(*referenceText) : Json();
        // The ids belong to one tekken.json; another valid vocabulary would fail the comparison for reasons that are not the tokenizer's.
        const bool sameFile = referenceText && tekkenText && sha256(*tekkenText) == reference["tekken_sha256"].asString();
        if (referenceText && !sameFile) std::printf("tokeniser reference skipped: %s is not the tekken.json it was made from (%s)\n", path, reference["tekken_sha256"].asString().c_str());
        if (sameFile) {
            const auto idsOf     = [](const Json& list) {
                std::vector<std::int32_t> ids;
                for (const auto& id : list.items()) ids.push_back(static_cast<std::int32_t>(id.asInt()));
                return ids;
            };
            const auto show = [](const std::vector<std::int32_t>& ids) {
                std::string out;
                for (const auto id : ids) out += (out.empty() ? "" : " ") + std::to_string(id);
                return out;
            };
            const auto firstDifference = [](const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
                std::size_t i = 0;
                while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
                return i;
            };
            std::size_t texts = 0, textMismatches = 0, chats = 0, chatMismatches = 0;
            for (const auto& entry : reference["texts"].items()) {
                ++texts;
                const auto expected = idsOf(entry["ids"]);
                const auto actual   = tokenizer.encode(entry["text"].asString());
                if (actual != expected) {
                    ++textMismatches;
                    std::printf("MISMATCH text %s\n  first difference at token %zu\n  expected %s\n  actual   %s\n", entry["text"].dump().c_str(), firstDifference(actual, expected),
                                show(expected).c_str(), show(actual).c_str());
                }
            }
            for (const auto& entry : reference["chats"].items()) {
                ++chats;
                std::vector<lm::ChatMessage> messages;
                for (const auto& m : entry["messages"].items()) {
                    lm::ChatMessage message{m["role"].asString(), m["content"].asString(), {}, m["tool_call_id"].asString()};
                    for (const auto& call : m["tool_calls"].items()) message.toolCalls.push_back({call["id"].asString(), call["name"].asString(), call["arguments"].asString()});
                    messages.push_back(std::move(message));
                }
                const auto expected = idsOf(entry["ids"]);
                const auto actual   = tokenizer.encodeChat(messages, entry["reasoning_effort"].asString(), entry["tools"]);
                if (actual != expected) {
                    ++chatMismatches;
                    std::printf("MISMATCH chat %s\n  first difference at token %zu\n  expected %s\n  actual   %s\n", entry["text"].dump().c_str(), firstDifference(actual, expected),
                                show(expected).c_str(), show(actual).c_str());
                }
            }
            check(texts >= 100 && textMismatches == 0, "texts tokenise as mistral-common does");
            check(chats >= 20 && chatMismatches == 0, "chat requests tokenise as mistral-common does");
            std::printf("tokeniser reference (mistral-common %s): %zu texts, %zu mismatches; %zu chat requests, %zu mismatches\n", reference["mistral_common"].asString().c_str(), texts,
                        textMismatches, chats, chatMismatches);
        }
    }
    // A long-context run with the real model (LOCALMIND_TEST_MODEL=<owner/name>; LOCALMIND_TEST_GPU=<Vulkan index>, default the CPU;
    // LOCALMIND_TEST_CONTEXT=<tokens>, default 2600): the indexer path of the sparse attention layers, which a context of at most
    // dsa.topk (2,048) tokens never takes. A fact is hidden near the end of a long text; the model must find it again.
    if (const char* repository = std::getenv("LOCALMIND_TEST_MODEL")) {
        const char*      gpu     = std::getenv("LOCALMIND_TEST_GPU");
        const char*      context = std::getenv("LOCALMIND_TEST_CONTEXT");
        const auto       target  = static_cast<std::size_t>(context ? std::atoi(context) : 2600);
        lm::hub::Hub     hub(lm::util::env("LOCALMIND_MODELS"));
        lm::model::ModelInfo info;
        check(hub.findLocal(repository, info), "the model of the long-context run is on this machine");
        if (info.complete) {
            lm::engine::LoadOptions load;
            load.gpu          = gpu ? std::atoi(gpu) : -1;
            const auto engine = lm::engine::load(info, load);
            std::string text;
            for (int paragraph = 1; engine->tokenizer().encode(text).size() < target; ++paragraph) {
                text += "Report " + std::to_string(paragraph) + ": the market of town " + std::to_string(paragraph * 7 % 101) + " opened at " + std::to_string(6 + paragraph % 4) +
                        " o'clock and sold " + std::to_string(100 + paragraph * 13 % 89) + " baskets of apples.\n";
                if (engine->tokenizer().encode(text).size() + 200 >= target && text.find("vault") == std::string::npos) text += "Note: the access code of the vault is TULIP-4917.\n";
            }
            text += "\nWhat is the access code of the vault? Answer with the code only.";
            lm::engine::SamplingOptions sampling;
            sampling.temperature     = 0;
            sampling.maxTokens       = 400;
            sampling.reasoningEffort = "low";
            std::string answer;
            const auto  stats = engine->generate({{"user", text}}, sampling, [&](const lm::engine::TokenEvent& event) {
                if (!event.reasoning) answer += event.text;
                return true;
            });
            std::printf("long context: %u prompt tokens, %u generated, answer: %s\n  attention cache %.1f MiB (%.0f bytes per token), %llu indexer selections, %llu faults\n", stats.promptTokens,
                        stats.generatedTokens, answer.c_str(), static_cast<double>(stats.attentionCacheBytes) / (1 << 20),
                        static_cast<double>(stats.attentionCacheBytes) / static_cast<double>(engine->position()), static_cast<unsigned long long>(stats.indexerRuns),
                        static_cast<unsigned long long>(stats.selectionFaults));
            check(stats.promptTokens > 2048, "the prompt is longer than dsa.topk");
            check(stats.indexerRuns > 0, "the indexer ran");
            check(stats.selectionFaults == 0, "every indexer selection is topK distinct cached positions");
            // 8 sparse layers x (keys + values: 2 x 258 bytes, indexer key: 129 bytes) per token, against 20 kB as 32-bit floats.
            check(stats.attentionCacheBytes > 0 && stats.attentionCacheBytes < 6000 * engine->position(), "the attention cache is stored in FP8");
            check(answer.find("4917") != std::string::npos, "the answer found the fact again");
            check(stats.generatedTokens > 0 && answer.size() < 400, "the generation stayed on topic");

            // Prompts in chunks, and the prefix kept between conversations (#9). The same greedy generation is made with the prompt read
            // token by token (the reference), in chunks, and after another conversation with the same system prompt.
            const std::string system = "You are a careful assistant for a small library. Answer briefly and plainly. The opening hours are nine to five on weekdays "
                                       "and ten to two on Saturdays; the library is closed on Sundays and on public holidays. Borrowed books are due after three weeks.";
            const auto        ask    = [&](std::size_t chunk, const std::string& question) {
                engine->setPromptChunk(chunk);
                lm::engine::SamplingOptions options;
                options.temperature     = 0;
                options.maxTokens       = 6;
                options.reasoningEffort = "low";
                std::vector<std::int32_t> ids;
                const auto                result = engine->generate({{"system", system}, {"user", question}}, options, [&](const lm::engine::TokenEvent& event) {
                    ids.push_back(event.id);
                    return true;
                });
                return std::make_pair(result, ids);
            };
            engine->reset();
            const auto reference = ask(1, "When is the library open on Saturday?");
            engine->reset();
            const char* chunkEnv = std::getenv("LOCALMIND_TEST_CHUNK");   // default 32; a larger one exercises the split of device submissions
            const std::size_t chunkSize = chunkEnv ? static_cast<std::size_t>(std::atoi(chunkEnv)) : 32;
            const auto chunked = ask(chunkSize, "When is the library open on Saturday?");
            check(chunked.second == reference.second && !reference.second.empty(), "a prompt read in chunks gives the generation of the prompt read token by token");
            check(chunked.first.expertReads == reference.first.expertReads && chunked.first.promptTokens == reference.first.promptTokens, "the chunks read the same tokens and route the same experts");
            std::printf("prompt of %u tokens: %.1f s token by token, %.1f s in chunks of %zu (%.2fx); %llu expert reads\n", reference.first.promptTokens, reference.first.promptSeconds,
                        chunked.first.promptSeconds, chunkSize, reference.first.promptSeconds / std::max(chunked.first.promptSeconds, 1e-9), static_cast<unsigned long long>(chunked.first.expertReads));
            {
                std::string ids;
                for (const auto id : reference.second) ids += std::to_string(id) + " ";
                std::printf("  greedy ids: %s\n", ids.c_str());
            }
            for (const auto* r : {&reference, &chunked})
                std::printf("  %s: linear attention %.1f s, sparse attention %.1f s, routed experts %.1f s, shared experts %.1f s, head %.1f s, residual %.1f s\n", r == &reference ? "one by one" : "in chunks",
                            r->first.linearAttentionSeconds, r->first.sparseAttentionSeconds, r->first.routedExpertSeconds, r->first.sharedExpertSeconds, r->first.headSeconds, r->first.residualSeconds);
            const auto another = ask(32, "How long can I keep a book?");   // the live state follows the other conversation: the kept prefix is used
            check(another.first.reusedTokens > 16, "another conversation with the same system prompt starts from the kept prefix");
            engine->reset();
            const auto again = ask(1, "How long can I keep a book?");
            check(another.second == again.second, "starting from the kept prefix gives the generation of a full reading");
            std::printf("kept system prompt: %u of %u tokens not read again\n", another.first.reusedTokens, another.first.promptTokens);
        }
    }
    if (failures == 0) std::puts("all tests passed");
    return failures == 0 ? 0 : 1;
}
