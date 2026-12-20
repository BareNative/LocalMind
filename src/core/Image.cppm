// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: Images as the model receives them: PNG and JPEG files decoded to the RGB pixels mistral-common gives the reference, and
//       those pixels resized and normalised for the vision encoder.
// Thread: any (pure functions) | Alloc: heap
// LLM: Implemented by ImagePng.cpp, ImageJpeg.cpp and ImagePrepare.cpp; the files come from clients, so every read is bounded; the pixels are those of PIL (tests/data/image)

module;
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
export module lm.image;

export namespace lm::image {

/// An image of 8-bit red, green and blue samples, row by row.
struct Picture {
    std::uint32_t             width = 0, height = 0;
    std::vector<std::uint8_t> rgb;   // width * height * 3
};

/// The largest image that is decoded, in pixels: what PIL accepts without a warning.
inline constexpr std::uint64_t maxPixels = 89'478'485;

/// Decodes a PNG or a JPEG file (baseline and progressive, greyscale or colour) into what PIL gives followed by the conversion
/// to RGB of mistral-common: transparent pixels become white, and the orientation of the camera is not applied. Throws
/// std::runtime_error for another format, a damaged or cut file, or an image of more than maxPixels.
Picture decode(std::string_view file);

/// How a model cuts an image (the `image` section of its tekken.json): it reads square patches of `patch` pixels and makes one
/// token of merge x merge of them; a longer side is brought down to `maxSize` pixels.
struct Tiling {
    std::uint32_t patch = 14, merge = 2, maxSize = 1540;
};

/// The tokens of an image: `rows` rows of `columns` tokens.
struct Grid {
    std::uint32_t columns = 0, rows = 0;
    bool          operator==(const Grid&) const = default;
};

/// The grid of an image of these dimensions, as mistral-common computes it: a small image is enlarged to whole tokens, too.
Grid gridOf(std::uint32_t width, std::uint32_t height, const Tiling& tiling);

/// What the vision encoder reads: three planes (red, green, blue) of height x width normalised values.
struct Pixels {
    std::uint32_t      width = 0, height = 0;
    std::vector<float> values;   // 3 * height * width
};

/// Resizes the picture to the pixels of its grid (bicubic, as OpenCV does, without antialiasing) and normalises each plane with
/// the mean and deviation of the training set.
Pixels prepare(const Picture& picture, const Tiling& tiling);

}   // namespace lm::image

// What the decoders share, not exported.
namespace lm::image {

/// Throws when an image of these dimensions is not to be decoded.
inline void checkDimensions(std::uint64_t width, std::uint64_t height) {
    if (width == 0 || height == 0) throw std::runtime_error("image of no pixel");
    if (width > maxPixels || height > maxPixels || width * height > maxPixels) throw std::runtime_error("image of more than " + std::to_string(maxPixels) + " pixels");
}

Picture decodePng(std::string_view file);
Picture decodeJpeg(std::string_view file);

}   // namespace lm::image

namespace lm::image {

Picture decode(std::string_view file) {
    if (file.starts_with("\x89PNG\r\n\x1a\n")) return decodePng(file);
    if (file.starts_with("\xFF\xD8\xFF")) return decodeJpeg(file);
    throw std::runtime_error("unsupported image format: PNG and JPEG are read");
}

}   // namespace lm::image
