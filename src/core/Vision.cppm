// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: The vision tower of Mistral 5: the Pixtral encoder, the patch merger and the language adapter, on the CPU. From the pixels
//       of an image to one vector of the trunk's width for each of its [IMG] tokens; and the gallery of the images an engine was shown.
// Thread: one encode at a time, parallel inside | Alloc: heap (the activations of one image); the weights stay where they are mapped
// LLM: This is the reference path (FP32 arithmetic, BF16 weights); it follows vLLM's pixtral.py and is compared with it
//      (tests/data/vision, tools/gen_vision_reference.py). A rotation pairs adjacent values, as the Mistral weights expect

module;
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

export module lm.vision;
import lm.image;
import lm.json;
import lm.kernels;

export namespace lm::vision {

struct Config {
    std::uint32_t patch = 14, merge = 2;
    std::uint32_t dim = 0, hidden = 0, layers = 0, heads = 0;   // of the encoder
    std::uint32_t textDim = 0;                                  // of the trunk
    float         theta = 10000, epsilon = 1e-5F, projectorEpsilon = 1e-5F;
};

/// The configuration a params.json describes. Throws std::runtime_error without a vision encoder, or for one built otherwise
/// than the tower of Mistral 5.
Config configOf(const Json& parameters);

/// Where the weights are: the BF16 values of a tensor of the checkpoint, of the given shape. Throws when it has none such.
using Weights = std::function<const std::uint16_t*(const std::string& name, const std::vector<std::uint64_t>& shape)>;

class Tower {
public:
    /// Looks every weight up; reads none. `weights` pointers must outlive the tower.
    Tower(const Config& config, const Weights& weights);

    /// The embeddings of the image tokens: rows x columns vectors of textDim values, row by row, rounded to BF16. `keepGoing`
    /// is asked between two layers; once it says no, the result is empty.
    std::vector<float> encode(const image::Pixels& pixels, const std::function<bool()>& keepGoing = {}) const;

    const Config& config() const { return cfg; }

private:
    struct Layer {
        const std::uint16_t *attentionNorm, *wq, *wk, *wv, *wo, *ffnNorm, *w1, *w2, *w3;
    };

    Config               cfg;
    const std::uint16_t *patchConv, *inputNorm, *projectorNorm, *merging, *wIn, *wOut;
    std::vector<Layer>   layers;
};

/// The images an engine was shown, and the ids that stand for their [IMG] tokens in its state. An id names one place of one image:
/// what a conversation shares with another is compared token by token, so two images never pass for one another, and an image
/// shown again is recognised and not encoded again. Ids are never used twice.
class Gallery {
public:
    /// `firstId`: beyond the vocabulary of the model.
    Gallery(Tower tower, image::Tiling tiling, std::int32_t firstId) : tower(std::move(tower)), tiling(tiling), next(firstId) {}

    /// Writes in the place of each `imageToken` of `prompt` the id of what it shows, `pictures` in order; encodes those not seen.
    /// False when `keepGoing` said no: the prompt is then not to be read.
    bool place(std::vector<std::int32_t>& prompt, std::int32_t imageToken, const std::vector<std::shared_ptr<const image::Picture>>& pictures,
               const std::function<bool()>& keepGoing = {});
    /// The embedding of an id of the last prompt placed, textDim BF16 values; null for an id it does not hold.
    const std::uint16_t* row(std::int32_t id) const;

private:
    /// How many images stay encoded beyond those of the prompt at hand: a few turns of a few conversations.
    static constexpr std::size_t kept = 8;
    struct Entry {
        std::vector<float>         pixels;   // what the tower read: two pictures that give it the same are one
        std::uint32_t              width = 0;
        std::vector<std::uint16_t> embeddings;
        std::int32_t               first = 0, count = 0;
        std::uint64_t              lastUse = 0;
    };
    Tower              tower;
    image::Tiling      tiling;
    std::int32_t       next;
    std::uint64_t      clock = 0;
    std::vector<Entry> entries;
};

}   // namespace lm::vision

namespace lm::vision {

bool Gallery::place(std::vector<std::int32_t>& prompt, std::int32_t imageToken, const std::vector<std::shared_ptr<const image::Picture>>& pictures,
                    const std::function<bool()>& keepGoing) {
    const std::uint64_t now   = ++clock;
    std::size_t         token = 0;
    for (const auto& picture : pictures) {
        image::Pixels pixels = image::prepare(*picture, tiling);
        Entry*        found  = nullptr;
        for (auto& entry : entries)
            if (entry.width == pixels.width && entry.pixels == pixels.values) found = &entry;
        if (found == nullptr) {
            const auto embeddings = tower.encode(pixels, keepGoing);
            if (embeddings.empty()) return false;
            const auto count = embeddings.size() / tower.config().textDim;
            if (count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max() - next)) throw std::runtime_error("too many images since the model was loaded: load it again");
            Entry entry{std::move(pixels.values), pixels.width, {}, next, static_cast<std::int32_t>(count), now};
            entry.embeddings.reserve(embeddings.size());
            for (const float value : embeddings) entry.embeddings.push_back(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16));   // already BF16
            next += entry.count;
            entries.push_back(std::move(entry));
            found = &entries.back();
        }
        found->lastUse = now;
        for (std::int32_t i = 0; i < found->count; ++i) {
            while (token < prompt.size() && prompt[token] != imageToken) ++token;
            if (token == prompt.size()) throw std::runtime_error("fewer image tokens in the prompt than its images have");
            prompt[token++] = found->first + i;
        }
    }
    // The least recently shown leave; never one of this prompt.
    while (entries.size() > kept) {
        const auto oldest = std::min_element(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.lastUse < b.lastUse; });
        if (oldest->lastUse == now) break;
        entries.erase(oldest);
    }
    return true;
}

const std::uint16_t* Gallery::row(std::int32_t id) const {
    for (const auto& entry : entries)
        if (id >= entry.first && id - entry.first < entry.count) return entry.embeddings.data() + std::size_t(id - entry.first) * tower.config().textDim;
    return nullptr;
}

Config configOf(const Json& parameters) {
    const Json& v = parameters["vision_encoder"];
    if (!v.isObject()) throw std::runtime_error("the model has no vision encoder");
    const auto number = [](const Json& from, const char* key) { return static_cast<std::uint32_t>(std::clamp<std::int64_t>(from[key].asInt(0), 0, 1 << 20)); };
    Config     c;
    c.patch   = number(v, "patch_size");
    c.merge   = number(v, "spatial_merge_size");
    c.dim     = number(v, "hidden_size");
    c.hidden  = number(v, "intermediate_size");
    c.layers  = number(v, "num_hidden_layers");
    c.heads   = number(v, "num_attention_heads");
    c.textDim = number(parameters, "dim");
    c.theta   = static_cast<float>(v["rope_theta"].asNumber(10000));
    // The norms of the encoder are those of its reference; the one before the merger takes the epsilon of the text model.
    c.projectorEpsilon = static_cast<float>(parameters["norm_eps"].asNumber(1e-5));
    if (c.patch == 0 || c.merge == 0 || c.dim == 0 || c.hidden == 0 || c.layers == 0 || c.heads == 0 || c.textDim == 0 || c.dim % c.heads != 0 || c.dim / c.heads % 4 != 0 ||
        number(v, "num_channels") != 3 || v["mm_projector_id"].asString() != "patch_merge" || v["adapter_bias"].asBool(true) ||
        !v["add_pre_mm_projector_layer_norm"].asBool(false) || !v["projector_gelu_tanh_approximate"].asBool(false))
        throw std::runtime_error("unsupported vision encoder");
    return c;
}

Tower::Tower(const Config& config, const Weights& weights) : cfg(config) {
    const std::uint64_t dim = cfg.dim, hidden = cfg.hidden, text = cfg.textDim;
    const std::string   encoder = "vision_encoder.";
    patchConv = weights(encoder + "patch_conv.weight", {dim, 3, cfg.patch, cfg.patch});
    inputNorm = weights(encoder + "ln_pre.weight", {dim});
    for (std::uint32_t i = 0; i < cfg.layers; ++i) {
        const std::string at = encoder + "transformer.layers." + std::to_string(i) + ".";
        layers.push_back({weights(at + "attention_norm.weight", {dim}), weights(at + "attention.wq.weight", {dim, dim}),
                          weights(at + "attention.wk.weight", {dim, dim}), weights(at + "attention.wv.weight", {dim, dim}),
                          weights(at + "attention.wo.weight", {dim, dim}), weights(at + "ffn_norm.weight", {dim}),
                          weights(at + "feed_forward.w1.weight", {hidden, dim}), weights(at + "feed_forward.w2.weight", {dim, hidden}),
                          weights(at + "feed_forward.w3.weight", {hidden, dim})});
    }
    projectorNorm = weights("pre_mm_projector_norm.weight", {dim});
    merging       = weights("patch_merger.merging_layer.weight", {dim, dim * cfg.merge * cfg.merge});
    wIn           = weights("vision_language_adapter.w_in.weight", {text, dim});
    wOut          = weights("vision_language_adapter.w_out.weight", {text, text});
}

namespace detail {

    /// W x for `count` vectors, a few at a time: every weight is read once for them, and they stay in the cache meanwhile.
    std::vector<float> product(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const std::vector<float>& x, std::size_t count) {
        constexpr std::size_t block = 64;
        std::vector<float>    y(rows * count);
        for (std::size_t at = 0; at < count; at += block)
            kernels::matmulBf16(weights, rows, columns, x.data() + at * columns, std::min(block, count - at), y.data() + at * rows);
        return y;
    }

    std::vector<float> rmsNorm(const std::vector<float>& x, const std::uint16_t* gain, std::size_t dim, float epsilon) {
        std::vector<float> y(x.size());
        kernels::parallelFor(x.size() / dim, 64, [&](std::size_t begin, std::size_t end) {
            for (std::size_t n = begin; n < end; ++n) {
                const float* in      = x.data() + n * dim;
                const float  inverse = 1.0F / std::sqrt(kernels::dot(in, in, dim) / static_cast<float>(dim) + epsilon);
                for (std::size_t i = 0; i < dim; ++i) y[n * dim + i] = in[i] * inverse * kernels::bf16ToFloat(gain[i]);
            }
        });
        return y;
    }

    /// The angles of the two-dimensional rotary embedding for each patch: a head's pairs turn by its row, then by its column.
    struct Rotation {
        std::vector<float> cosine, sine;   // patches x headDim / 2
    };

    Rotation rotationOf(std::size_t rows, std::size_t columns, std::size_t headDim, float theta) {
        const std::size_t half = headDim / 2, quarter = half / 2;
        Rotation          r{std::vector<float>(rows * columns * half), std::vector<float>(rows * columns * half)};
        for (std::size_t patch = 0; patch < rows * columns; ++patch)
            for (std::size_t i = 0; i < half; ++i) {
                // The row takes the even frequencies, the column the odd ones.
                const std::size_t index     = i < quarter ? 2 * i : 2 * (i - quarter) + 1;
                const float       frequency = 1.0F / std::pow(theta, static_cast<float>(2 * index) / static_cast<float>(headDim));
                const float       angle     = static_cast<float>(i < quarter ? patch / columns : patch % columns) * frequency;
                r.cosine[patch * half + i]  = std::cos(angle);
                r.sine[patch * half + i]    = std::sin(angle);
            }
        return r;
    }

    void rotate(std::vector<float>& x, const Rotation& rotation, std::size_t dim, std::size_t headDim) {
        const std::size_t half = headDim / 2;
        kernels::parallelFor(x.size() / dim, 64, [&](std::size_t begin, std::size_t end) {
            for (std::size_t n = begin; n < end; ++n)
                for (std::size_t head = 0; head < dim / headDim; ++head)
                    for (std::size_t i = 0; i < half; ++i) {
                        float* const pair = x.data() + n * dim + head * headDim + 2 * i;
                        const float  a = pair[0], b = pair[1], c = rotation.cosine[n * half + i], s = rotation.sine[n * half + i];
                        pair[0] = a * c - b * s;
                        pair[1] = a * s + b * c;
                    }
        });
    }

    /// Every patch attends to every patch of the image, head by head.
    std::vector<float> attend(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, std::size_t dim, std::size_t headDim) {
        const std::size_t  count = q.size() / dim;
        const float        scale = 1.0F / std::sqrt(static_cast<float>(headDim));
        std::vector<float> out(q.size()), columns(headDim * count);
        for (std::size_t at = 0; at < dim; at += headDim) {
            for (std::size_t j = 0; j < count; ++j)   // the values of the head by column, for dot products
                for (std::size_t d = 0; d < headDim; ++d) columns[d * count + j] = v[j * dim + at + d];
            kernels::parallelFor(count, 8, [&](std::size_t begin, std::size_t end) {
                std::vector<float> weights(count);
                for (std::size_t i = begin; i < end; ++i) {
                    for (std::size_t j = 0; j < count; ++j) weights[j] = kernels::dot(q.data() + i * dim + at, k.data() + j * dim + at, headDim) * scale;
                    const float highest = *std::max_element(weights.begin(), weights.end());
                    float       total   = 0;
                    for (float& w : weights) total += w = std::exp(w - highest);
                    for (std::size_t d = 0; d < headDim; ++d) out[i * dim + at + d] = kernels::dot(weights.data(), columns.data() + d * count, count) / total;
                }
            });
        }
        return out;
    }

}   // namespace detail

std::vector<float> Tower::encode(const image::Pixels& pixels, const std::function<bool()>& keepGoing) const {
    using namespace detail;
    const std::size_t patch = cfg.patch, merge = cfg.merge, dim = cfg.dim, headDim = cfg.dim / cfg.heads;
    const std::size_t rows = pixels.height / patch, columns = pixels.width / patch, count = rows * columns;
    if (count == 0 || pixels.width % (patch * merge) != 0 || pixels.height % (patch * merge) != 0 ||
        pixels.values.size() != std::size_t{3} * pixels.width * pixels.height)
        throw std::runtime_error("the pixels are not those of whole image tokens");

    // Each patch as the kernel of the convolution reads it: channel, then line, then column.
    const std::size_t  plane = std::size_t{pixels.width} * pixels.height, area = 3 * patch * patch;
    std::vector<float> patches(count * area);
    for (std::size_t n = 0; n < count; ++n)
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t line = 0; line < patch; ++line) {
                const float* from = pixels.values.data() + c * plane + (n / columns * patch + line) * pixels.width + n % columns * patch;
                std::copy(from, from + patch, patches.begin() + static_cast<std::ptrdiff_t>(n * area + (c * patch + line) * patch));
            }

    std::vector<float> x        = rmsNorm(product(patchConv, dim, area, patches, count), inputNorm, dim, cfg.epsilon);
    const Rotation     rotation = rotationOf(rows, columns, headDim, cfg.theta);
    for (const Layer& layer : layers) {
        if (keepGoing && !keepGoing()) return {};
        {
            const auto normed = rmsNorm(x, layer.attentionNorm, dim, cfg.epsilon);
            auto       q = product(layer.wq, dim, dim, normed, count), k = product(layer.wk, dim, dim, normed, count);
            const auto v = product(layer.wv, dim, dim, normed, count);
            rotate(q, rotation, dim, headDim);
            rotate(k, rotation, dim, headDim);
            const auto update = product(layer.wo, dim, dim, attend(q, k, v, dim, headDim), count);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] += update[i];
        }
        const auto normed = rmsNorm(x, layer.ffnNorm, dim, cfg.epsilon);
        auto       gate   = product(layer.w1, cfg.hidden, dim, normed, count);
        const auto up     = product(layer.w3, cfg.hidden, dim, normed, count);
        for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = gate[i] / (1.0F + std::exp(-gate[i])) * up[i];
        const auto update = product(layer.w2, dim, cfg.hidden, gate, count);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += update[i];
    }

    // The patch merger reads each block of merge x merge patches as one vector: channel, then line, then column of the block.
    const auto         normed = rmsNorm(x, projectorNorm, dim, cfg.projectorEpsilon);
    const std::size_t  tokens = count / (merge * merge), across = columns / merge;
    std::vector<float> blocks(tokens * dim * merge * merge);
    for (std::size_t t = 0; t < tokens; ++t)
        for (std::size_t i = 0; i < merge; ++i)
            for (std::size_t j = 0; j < merge; ++j) {
                const float* from = normed.data() + ((t / across * merge + i) * columns + t % across * merge + j) * dim;
                for (std::size_t c = 0; c < dim; ++c) blocks[t * dim * merge * merge + c * merge * merge + i * merge + j] = from[c];
            }

    auto hidden = product(wIn, cfg.textDim, dim, product(merging, dim, dim * merge * merge, blocks, tokens), tokens);
    for (float& value : hidden) {   // GELU, the approximation by tanh
        const float cube = value * value * value;
        value            = 0.5F * value * (1.0F + std::tanh(std::numbers::sqrt2_v<float> * std::numbers::inv_sqrtpi_v<float> * (value + 0.044715F * cube)));
    }
    auto out = product(wOut, cfg.textDim, cfg.textDim, hidden, tokens);
    for (float& value : out) value = kernels::roundBf16(value);
    return out;
}

}   // namespace lm::vision
