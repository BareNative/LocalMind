#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR CECILL-B
# Author: Ambroise Leclerc
# Created: 2026-12-20
#
# LocalMind — tools
# Role: Writes small PNG and JPEG files of every kind LocalMind reads, with the digest of the RGB pixels the reference gives for each, and
#       samples of what mistral-common hands the vision encoder for some of them.
# Thread: single | Alloc: heap
# LLM: The files of tests/data/image are its output: change them by running it

"""The reference is PIL, then the conversion to RGB of mistral-common (reference.json) and its image encoder (prepared.json).

    pip install "mistral-common[image]" pillow
    python3 tools/gen_image_reference.py tests/data/image
"""

import hashlib
import io
import json
import random
import struct
import sys
import zlib
from pathlib import Path

from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs, _convert_to_rgb
from PIL import Image

ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def pack_row(samples, depth):
    if depth == 16:
        return b"".join(struct.pack(">H", v) for v in samples)
    if depth == 8:
        return bytes(samples)
    out = bytearray((len(samples) * depth + 7) // 8)
    for i, v in enumerate(samples):
        out[i * depth // 8] |= v << (8 - depth - i * depth % 8)
    return bytes(out)


def filtered(rows, pixel, rng):
    """Each row behind a filter drawn at random, so that the five of them are read."""
    out, above = bytearray(), bytes(len(rows[0]))
    for row in rows:
        kind = rng.randrange(5)
        out.append(kind)
        for x, value in enumerate(row):
            a = row[x - pixel] if x >= pixel else 0
            b = above[x]
            c = above[x - pixel] if x >= pixel else 0
            p = a + b - c
            paeth = a if abs(p - a) <= abs(p - b) and abs(p - a) <= abs(p - c) else b if abs(p - b) <= abs(p - c) else c
            out.append((value - [0, a, b, (a + b) // 2, paeth][kind]) & 255)
        above = row
    return bytes(out)


def png(width, height, colour, depth, seed, interlace=False, palette=None, transparency=None, level=6, strategy=zlib.Z_DEFAULT_STRATEGY):
    rng = random.Random(seed)
    top = (len(palette) // 3 if colour == 3 else 1 << depth)
    channels = CHANNELS[colour]
    # Smooth runs and noise: matches and literals both occur in the compressed stream.
    image = [[[(x // 3 * 7 + y // 2 * 5 + c * 11) % top if rng.random() < 0.7 else rng.randrange(top) for c in range(channels)] for x in range(width)] for y in range(height)]
    raw = bytearray()
    for x0, y0, dx, dy in ADAM7 if interlace else [(0, 0, 1, 1)]:
        rows = [pack_row([v for x in range(x0, width, dx) for v in image[y][x]], depth) for y in range(y0, height, dy)]
        if rows and rows[0]:
            raw += filtered(rows, max(1, channels * depth // 8), rng)
    compressor = zlib.compressobj(level, zlib.DEFLATED, 15, 8, strategy)
    data = compressor.compress(bytes(raw)) + compressor.flush()
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, int(interlace)))
    if palette:
        out += chunk(b"PLTE", bytes(palette))
    if transparency is not None:
        out += chunk(b"tRNS", transparency)
    out += chunk(b"tEXt", b"Comment\x00two chunks of data follow")
    half = len(data) // 2
    return out + chunk(b"IDAT", data[:half]) + chunk(b"IDAT", data[half:]) + chunk(b"IEND", b"")


def picture(width, height, mode, seed):
    rng = random.Random(seed)
    image = Image.new("RGB", (width, height))
    image.putdata([((x * 255 // max(1, width - 1)), (y * 255 // max(1, height - 1)), rng.randrange(256) if (x // 8 + y // 8) % 2 else 40)
                   for y in range(height) for x in range(width)])
    return image.convert(mode)


def jpeg(image, **options):
    out = io.BytesIO()
    image.save(out, "JPEG", **options)
    return out.getvalue()


def gradient():
    """A gradient wider than the largest side of the model, which compresses to little."""
    image = Image.new("RGB", (1700, 45))
    image.putdata([((x // 7) % 256, (y * 5) % 256, ((x + y) // 3) % 256) for y in range(45) for x in range(1700)])
    out = io.BytesIO()
    image.save(out, "PNG", compress_level=9)
    return out.getvalue()


def cases():
    palette = [v for i in range(16) for v in (i * 16, 255 - i * 13, (i * 71) % 256)]
    for colour, depths in [(0, [1, 2, 4, 8, 16]), (2, [8, 16]), (3, [1, 2, 4, 8]), (4, [8, 16]), (6, [8, 16])]:
        for depth in depths:
            for interlace in (False, True):
                name = f"c{colour}d{depth}{'i' if interlace else ''}"
                yield f"{name}.png", png(19, 13, colour, depth, len(name) + colour + depth, interlace, palette=palette[:3 * min(16, 1 << depth)] if colour == 3 else None)
    yield "one.png", png(1, 1, 2, 8, 1)
    yield "narrow.png", png(3, 9, 6, 8, 2, interlace=True)
    yield "stored.png", png(31, 17, 2, 8, 3, level=0)
    yield "fixed.png", png(31, 17, 2, 8, 4, strategy=zlib.Z_FIXED)
    yield "large.png", png(300, 221, 2, 8, 5, level=9)
    yield "wide.png", gradient()
    yield "palette-alpha.png", png(19, 13, 3, 4, 6, palette=palette, transparency=bytes([0, 40, 90, 128, 200, 255, 17]))
    yield "grey-key.png", png(19, 13, 0, 8, 7, transparency=struct.pack(">H", 5))
    yield "grey-key4.png", png(19, 13, 0, 4, 8, transparency=struct.pack(">H", 5))
    yield "grey-key1.png", png(19, 13, 0, 1, 8, transparency=struct.pack(">H", 0))
    yield "grey-key2.png", png(19, 13, 0, 2, 8, transparency=struct.pack(">H", 0))
    yield "grey-key16.png", png(19, 13, 0, 16, 8, transparency=struct.pack(">H", 0x5605))
    yield "rgb-key.png", png(19, 13, 2, 8, 9, transparency=struct.pack(">HHH", 7, 12, 29))

    for subsampling in (0, 1, 2):
        for progressive in (False, True):
            suffix = f"{['444', '422', '420'][subsampling]}{'p' if progressive else ''}"
            yield f"{suffix}.jpg", jpeg(picture(67, 45, "RGB", subsampling), quality=88, subsampling=subsampling, progressive=progressive)
    for width, height in [(1, 1), (2, 2), (3, 5), (5, 3), (16, 16), (17, 8), (8, 17)]:
        yield f"edge{width}x{height}.jpg", jpeg(picture(width, height, "RGB", width), quality=95, subsampling=2)
        yield f"edge{width}x{height}h.jpg", jpeg(picture(width, height, "RGB", height), quality=95, subsampling=1)
    yield "grey.jpg", jpeg(picture(41, 29, "L", 1), quality=80)
    yield "greyp.jpg", jpeg(picture(41, 29, "L", 2), quality=80, progressive=True)
    yield "restart.jpg", jpeg(picture(100, 60, "RGB", 3), quality=85, subsampling=2, restart_marker_blocks=3)
    yield "restartp.jpg", jpeg(picture(100, 60, "RGB", 4), quality=85, subsampling=2, restart_marker_rows=1, progressive=True)
    yield "optimised.jpg", jpeg(picture(120, 80, "RGB", 5), quality=100, subsampling=0, optimize=True)
    yield "coarse.jpg", jpeg(picture(120, 80, "RGB", 6), quality=10, subsampling=2)
    yield "kept-rgb.jpg", jpeg(picture(40, 24, "RGB", 7), quality=90, keep_rgb=True)


# The images whose prepared pixels are compared: enlarged, reduced, and brought under the largest side of the model (1540).
PREPARED = ["one.png", "narrow.png", "c2d8.png", "c6d8i.png", "large.png", "420.jpg", "grey.jpg", "optimised.jpg", "wide.png"]
SAMPLES = 512


def prepared(target):
    encoder = ImageEncoder(ImageConfig(14, 1540, 2), SpecialImageIDs(10, 12, 13))
    entries = []
    for name in PREPARED:
        encoded = encoder(ImageChunk(image=Image.open(io.BytesIO((target / name).read_bytes()))))
        planes = encoded.image
        values = planes.reshape(-1)
        stride = max(1, values.size // SAMPLES) | 1   # odd, so that the samples visit every plane and column
        entries.append({"file": name, "width": planes.shape[2], "height": planes.shape[1], "stride": stride,
                        "values": [round(float(v), 6) for v in values[::stride]]})
    return entries


def main(target):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    references = []
    for name, data in cases():
        (target / name).write_bytes(data)
        image = _convert_to_rgb(Image.open(io.BytesIO(data)))
        references.append({"file": name, "width": image.width, "height": image.height, "sha256": hashlib.sha256(image.tobytes()).hexdigest()})
    (target / "reference.json").write_text(json.dumps(references, separators=(",", ":")) + "\n")
    (target / "prepared.json").write_text(json.dumps(prepared(target), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
