// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: GPU compute device: weight matrices kept in VRAM and the products the engine runs on them, Vulkan for every vendor.
// Thread: single (the engine serialises its calls) | Alloc: heap-init (arenas at load)
// LLM: Implemented by ComputeVulkan.cpp; every product must match the CPU kernels of Kernels.cppm (scenario "Vulkan products against the CPU")

module;
#include <cstdint>
#include <memory>
#include <span>
#include <string>
export module lm.compute;

export namespace lm::compute {

struct MatrixId {
    std::uint32_t value = UINT32_MAX;
    bool          valid() const { return value != UINT32_MAX; }
};

/// y = W x. Several operations of one run() may share their input (same pointer): it is sent once.
struct Operation {
    MatrixId     matrix;
    const float* x = nullptr;
    float*       y = nullptr;
};

class Device {
public:
    virtual ~Device() = default;

    /// Copies a row-major BF16 matrix to the device memory. `columns` must be a multiple of 8.
    /// Throws std::runtime_error when the device memory is exhausted.
    virtual MatrixId addMatrix(const std::uint16_t* weights, std::size_t rows, std::size_t columns) = 0;
    /// The same for a matrix held as FP8 (lm::kernels::packFp8): rows x columns codes and rows x columns / 32 scale
    /// exponents. `columns` must be a multiple of 32. Its products give the bits of those of the same weights in BF16.
    virtual MatrixId addMatrixFp8(const std::uint8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns) = 0;
    /// Runs the products in one submission and waits for their results.
    virtual void run(std::span<const Operation> operations) = 0;

    // --- Routed experts: a cache of MXFP4 experts in device memory --------------------------------------------------

    /// Reserves `slots` expert slots (fewer when the memory runs out; see expertSlots()). An expert is two MXFP4
    /// matrices: hidden x latent then latent x hidden, with the clamped squared-ReLU activation in between.
    /// `quantize`: round the activation entering the second matrix to FP8, as the model was trained.
    /// `integer`: W4A8 products (both activations quantised to int8 on the device, `quantize` then plays no part); only
    /// when integerDotProduct() is true.
    virtual void          configureExperts(std::size_t latent, std::size_t hidden, float clampScale, bool quantize, std::uint32_t slots, bool integer = false) = 0;
    /// True when the driver exposes packed integer dot products in compute shaders, accelerated or not.
    virtual bool          integerDotProduct() const = 0;
    virtual std::uint32_t expertSlots() const = 0;
    /// Copies experts into slots, in one transfer. Each expert is given as its four tensors.
    struct ExpertUpload {
        std::uint32_t       slot;
        const std::uint8_t *w1, *scale1, *w2, *scale2;
    };
    virtual void storeExperts(std::span<const ExpertUpload> uploads) = 0;
    /// Starts the evaluation of the experts in `slots` on `latent` (already quantised when the model asks for it)
    /// and returns at once; collectExperts() waits and gives one output of `latent` floats per slot, in order.
    /// Between the two, run() may be called: the experts share nothing with the products.
    virtual void submitExperts(std::span<const std::uint32_t> slots, const float* latent) = 0;
    virtual void collectExperts(float* outputs) = 0;

    virtual std::uint64_t allocatedBytes() const = 0;
    virtual std::string   name() const           = 0;
};

/// Opens the adapter of that Vulkan index (see lm.hw); throws std::runtime_error with the reason when it cannot.
std::unique_ptr<Device> open(int vulkanIndex);
/// True when LocalMind was built with the GPU engine.
bool available();

}   // namespace lm::compute
