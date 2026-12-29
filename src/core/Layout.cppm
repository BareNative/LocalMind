// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: Checked sizes, byte slices, file windows, matrix layouts (BF16, FP8, MXFP4, GGUF blocks) and aligned views: what a view of weights asks of the memory that holds it.
// Thread: any (values and pure functions; an AlignedViews has one owner) | Alloc: heap (the copies of AlignedViews)
// LLM: No result may wrap around: a size that does not fit is reported, never truncated. A layout describes the bytes of the checkpoint, it does not change them (docs/adr/0042)

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
export module lm.layout;

export namespace lm::layout {

// --- Sizes ------------------------------------------------------------------------------------------------------------

inline constexpr std::optional<std::uint64_t> add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) return std::nullopt;
    return a + b;
}
inline constexpr std::optional<std::uint64_t> multiply(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return std::nullopt;
    return a * b;
}
/// `n` rounded up to a multiple of `alignment`, which need not be a power of two; nothing for an alignment of zero.
inline constexpr std::optional<std::uint64_t> alignUp(std::uint64_t n, std::uint64_t alignment) {
    if (alignment == 0) return std::nullopt;
    return add(n, (alignment - n % alignment) % alignment);
}
/// The alignment that satisfies both (their least common multiple).
inline constexpr std::optional<std::uint64_t> common(std::uint64_t a, std::uint64_t b) {
    if (a == 0 || b == 0) return std::nullopt;
    std::uint64_t x = a, y = b;
    while (y != 0) {
        const std::uint64_t r = x % y;
        x = y;
        y = r;
    }
    return multiply(a / x, b);
}
/// `value` as a narrower unsigned type, such as the 32-bit word indices of the shaders; nothing when it does not fit.
template <class To>
constexpr std::optional<To> narrow(std::uint64_t value) {
    if (value > std::numeric_limits<To>::max()) return std::nullopt;
    return static_cast<To>(value);
}

/// `bytes` bytes at `offset`, or nothing when they are not all there.
inline constexpr std::optional<std::span<const std::uint8_t>> slice(std::span<const std::uint8_t> from, std::uint64_t offset, std::uint64_t bytes) {
    if (offset > from.size() || bytes > from.size() - offset) return std::nullopt;
    return from.subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(bytes));
}

// --- File windows -----------------------------------------------------------------------------------------------------

/// The aligned range of a file that a direct read asks for to obtain a slice of it.
struct Window {
    std::uint64_t offset = 0;   // where the read starts, a multiple of the alignment
    std::uint64_t length = 0;   // what it asks, a multiple of the alignment
    std::uint64_t prefix = 0;   // bytes before the slice: the useful data starts there in the buffer, whatever the buffer's alignment
    std::uint64_t needed = 0;   // bytes that must arrive; past them the buffer may hold anything

    /// A read may be short at the end of the file: it is complete as long as the slice arrived.
    constexpr bool covered(std::uint64_t received) const { return received >= needed; }
};
inline constexpr std::optional<Window> window(std::uint64_t offset, std::uint64_t bytes, std::uint64_t alignment) {
    const auto end = add(offset, bytes);
    if (!end || alignment == 0) return std::nullopt;
    const auto last = alignUp(*end, alignment);
    if (!last) return std::nullopt;
    const std::uint64_t first = offset - offset % alignment;
    return Window{first, *last - first, offset - first, offset - first + bytes};
}

// --- Memory the device does not keep coherent ----------------------------------------------------------------------------

/// The range to flush or to invalidate for `bytes` bytes written at `offset` of an allocation of `capacity` bytes, when the
/// memory is not coherent: whole atoms of `atom` bytes, cut at the end of the allocation. Nothing when the bytes are not in it.
/// Writers that must not undo each other's work get ranges that start `alignUp(size, atom)` apart.
struct AtomRange {
    std::uint64_t offset = 0, length = 0;
};
inline constexpr std::optional<AtomRange> atomRange(std::uint64_t offset, std::uint64_t bytes, std::uint64_t atom, std::uint64_t capacity) {
    const auto end = add(offset, bytes);
    if (atom == 0 || bytes == 0 || !end || *end > capacity) return std::nullopt;
    const std::uint64_t first = offset - offset % atom, last = alignUp(*end, atom).value_or(capacity);
    return AtomRange{first, (last < capacity ? last : capacity) - first};
}

// --- Matrices ---------------------------------------------------------------------------------------------------------

/// Rows of `rowBytes` useful bytes, `stride` bytes apart, the first at `offset`.
struct Plane {
    std::uint64_t offset = 0, rows = 0, rowBytes = 0, stride = 0;
    constexpr bool present() const { return rows != 0; }
};

/// The representations of weights the kernels read.
enum class Format { bf16, fp8, mxfp4, q8_0, q6_k, q4_k };

/// How many weights one block holds, and the bytes it takes in the data and in the plane of scales (GGUF blocks carry their own).
struct Block {
    std::uint32_t weights = 0, bytes = 0, scaleBytes = 0;
};
inline constexpr Block blockOf(Format format) {
    switch (format) {
    case Format::bf16: return {1, 2, 0};
    case Format::fp8: return {32, 32, 1};     // a byte per weight, one power-of-two exponent per 32
    case Format::mxfp4: return {32, 16, 1};   // two codes per byte, one E8M0 exponent per 32
    case Format::q8_0: return {32, 34, 0};
    case Format::q6_k: return {256, 210, 0};
    case Format::q4_k: return {256, 144, 0};
    }
    return {};
}

struct Matrix {
    Format        format = Format::bf16;
    std::uint64_t rows = 0, columns = 0;
    Plane         data, scales;   // `scales` is absent for the formats without a plane of their own
};

enum class Fault {
    none,
    empty,         // no row, no column, no access
    partialBlock,  // the width is not a whole number of blocks
    overflow,      // a size does not fit its type
    misaligned,    // an effective address or a pitch is not a multiple of what the access asks
    pitch,         // rows closer than they are wide
    shape,         // the planes do not describe the rows and columns of the matrix
    outOfBounds,   // the last transaction leaves the capacity
    overlap,       // the two planes share bytes
};
inline constexpr const char* describe(Fault fault) {
    switch (fault) {
    case Fault::none: return "valid";
    case Fault::empty: return "empty view";
    case Fault::partialBlock: return "the width is not a whole number of blocks";
    case Fault::overflow: return "size overflow";
    case Fault::misaligned: return "misaligned address or pitch";
    case Fault::pitch: return "pitch narrower than a row";
    case Fault::shape: return "planes of another shape than the matrix";
    case Fault::outOfBounds: return "access beyond the capacity";
    case Fault::overlap: return "planes overlap";
    }
    return "unknown";
}

/// One past the last byte a kernel touches when it reads each row in whole transactions of `width` bytes.
inline constexpr std::optional<std::uint64_t> accessEnd(const Plane& plane, std::uint64_t width) {
    if (!plane.present()) return plane.offset;
    const auto last = multiply(plane.rows - 1, plane.stride);
    const auto row  = alignUp(plane.rowBytes, width);
    if (!last || !row) return std::nullopt;
    const auto start = add(plane.offset, *last);
    if (!start) return std::nullopt;
    return add(*start, *row);
}

/// One past the last byte a plane owns: its rows and the padding after each of them, the last one included.
inline constexpr std::optional<std::uint64_t> ownedEnd(const Plane& plane) {
    if (!plane.present()) return plane.offset;
    const auto last = multiply(plane.rows - 1, plane.stride);
    const auto start = last ? add(plane.offset, *last) : std::nullopt;
    return start ? add(*start, plane.stride > plane.rowBytes ? plane.stride : plane.rowBytes) : std::nullopt;
}

/// The layout of a matrix whose rows start every multiple of `rowAlignment` bytes, from the start of its allocation: the data
/// plane, then the scales. With `rowAlignment` 1 it is the compact layout of the checkpoint.
inline constexpr std::optional<Matrix> layoutOf(Format format, std::uint64_t rows, std::uint64_t columns, std::uint64_t rowAlignment = 1) {
    const Block block = blockOf(format);
    if (rows == 0 || columns == 0 || columns % block.weights != 0 || rowAlignment == 0) return std::nullopt;
    const std::uint64_t blocks = columns / block.weights;
    const auto          row    = multiply(blocks, block.bytes);
    if (!row) return std::nullopt;
    const auto stride = alignUp(*row, rowAlignment);
    if (!stride) return std::nullopt;
    Matrix m{format, rows, columns, {0, rows, *row, *stride}, {}};
    const auto data = multiply(rows, *stride);
    if (!data) return std::nullopt;
    if (block.scaleBytes != 0) {
        const auto scaleRow    = multiply(blocks, block.scaleBytes);
        const auto scaleStride = scaleRow ? alignUp(*scaleRow, rowAlignment) : std::nullopt;
        const auto scales      = scaleStride ? multiply(rows, *scaleStride) : std::nullopt;
        if (!scales || !add(*data, *scales)) return std::nullopt;
        m.scales = {*data, rows, *scaleRow, *scaleStride};
    }
    return m;
}

/// Bytes an allocation must hold for the layout, from where its offsets count: the end of its last plane, the padding of the
/// last row included. Nothing when it does not fit.
inline constexpr std::optional<std::uint64_t> sizeOf(const Matrix& m) {
    const auto data = ownedEnd(m.data);
    if (!data || !m.scales.present()) return data;
    const auto scales = ownedEnd(m.scales);
    if (!scales) return std::nullopt;
    return *scales > *data ? *scales : *data;
}

/// Whether a plane can be read at `base` (the address, or the offset in a binding, its offsets count from) within
/// `capacity` bytes from there: `alignment` is what every row start must be a multiple of, `width` what one transaction reads.
/// A base that is off by one stays off by one however aligned the offsets are, so the effective address is what is checked.
inline constexpr Fault check(const Plane& plane, std::uint64_t base, std::uint64_t capacity, std::uint64_t alignment, std::uint64_t width) {
    if (!plane.present() || plane.rowBytes == 0 || alignment == 0 || width == 0) return Fault::empty;
    if (plane.rows > 1 && plane.stride < plane.rowBytes) return Fault::pitch;
    const auto start = add(base, plane.offset);
    if (!start) return Fault::overflow;
    if (*start % alignment != 0 || (plane.rows > 1 && plane.stride % alignment != 0)) return Fault::misaligned;
    const auto end = accessEnd(plane, width);
    if (!end || !add(base, *end)) return Fault::overflow;
    return *end <= capacity ? Fault::none : Fault::outOfBounds;
}

/// The same for a whole matrix: both planes, neither of which may own bytes of the other (ownedEnd). A read transaction may run past a row into
/// the other plane: it is allocated, initialised memory that the kernel masks, and the checkpoint packs them that closely.
inline constexpr Fault check(const Matrix& m, std::uint64_t base, std::uint64_t capacity, std::uint64_t alignment, std::uint64_t width) {
    const Block block = blockOf(m.format);
    if (m.rows == 0 || m.columns == 0) return Fault::empty;
    if (m.columns % block.weights != 0) return Fault::partialBlock;
    const auto row = multiply(m.columns / block.weights, block.bytes);
    if (!row) return Fault::overflow;
    if (m.data.rows != m.rows || m.data.rowBytes != *row || m.scales.present() != (block.scaleBytes != 0)) return Fault::shape;
    if (const Fault fault = check(m.data, base, capacity, alignment, width); fault != Fault::none) return fault;
    if (!m.scales.present()) return Fault::none;
    const auto scaleRow = multiply(m.columns / block.weights, block.scaleBytes);
    if (!scaleRow) return Fault::overflow;
    if (m.scales.rows != m.rows || m.scales.rowBytes != *scaleRow) return Fault::shape;
    if (const Fault fault = check(m.scales, base, capacity, alignment, width); fault != Fault::none) return fault;
    const auto dataEnd = ownedEnd(m.data), scalesEnd = ownedEnd(m.scales);
    if (!dataEnd || !scalesEnd) return Fault::overflow;
    const bool apart = *dataEnd <= m.scales.offset || *scalesEnd <= m.data.offset;
    return apart ? Fault::none : Fault::overlap;
}

/// Copies the useful bytes of the rows of one plane into another layout of them and clears the padding of the destination, so
/// that a transaction that reads past a row reads zeros (code and scale zero are the value zero in every format above).
/// False, with nothing written, when either plane does not fit its buffer, the two do not describe the same rows, or the
/// buffers share memory.
inline bool repack(std::span<const std::uint8_t> source, const Plane& from, std::span<std::uint8_t> destination, const Plane& to) {
    if (from.rows != to.rows || from.rowBytes != to.rowBytes) return false;
    if (check(from, 0, source.size(), 1, 1) != Fault::none || check(to, 0, destination.size(), 1, 1) != Fault::none) return false;
    const std::less<const std::uint8_t*> before;   // a total order, whatever the two pointers come from
    if (before(source.data(), destination.data() + destination.size()) && before(destination.data(), source.data() + source.size())) return false;
    for (std::uint64_t r = 0; r < from.rows; ++r) {
        std::uint8_t* out = destination.data() + to.offset + r * to.stride;
        // Not memcpy and memset: GCC 16 fails on their fortified forms in an inline function imported from a module.
        std::copy_n(source.data() + from.offset + r * from.stride, static_cast<std::size_t>(from.rowBytes), out);
        // Only the padding the plane owns, and of the last row only as far as the buffer goes.
        const std::uint64_t end     = to.offset + r * to.stride + to.rowBytes;
        const std::uint64_t padding = to.stride > to.rowBytes ? to.stride - to.rowBytes : 0;
        const std::uint64_t room    = destination.size() - end;
        std::fill_n(out + to.rowBytes, static_cast<std::size_t>(padding < room ? padding : room), std::uint8_t{0});
    }
    return true;
}

// --- Views of arbitrary bytes -------------------------------------------------------------------------------------------

/// The views a consumer reads through typed pointers: bytes at an address that suits it are given as they are, others
/// are copied once, and the copy is kept as long as this object. Not for concurrent use.
class AlignedViews {
public:
    /// `alignment` is a power of two, at most that of std::uint64_t.
    const std::uint8_t* view(std::span<const std::uint8_t> bytes, std::size_t alignment) {
        if (alignment > alignof(std::uint64_t)) throw std::runtime_error("no kept copy is aligned on " + std::to_string(alignment) + " bytes");
        if (alignment <= 1 || reinterpret_cast<std::uintptr_t>(bytes.data()) % alignment == 0) return bytes.data();
        auto& copy = copies.emplace_back((bytes.size() + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t));
        std::copy_n(bytes.data(), bytes.size(), reinterpret_cast<std::uint8_t*>(copy.data()));
        total += copy.size() * sizeof(std::uint64_t);
        return reinterpret_cast<const std::uint8_t*>(copy.data());
    }
    /// What the copies take, their padding included.
    std::uint64_t copiedBytes() const { return total; }

private:
    std::deque<std::vector<std::uint64_t>> copies;
    std::uint64_t                          total = 0;
};

}   // namespace lm::layout
