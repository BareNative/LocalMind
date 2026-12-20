#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR CECILL-B
# Author: Ambroise Leclerc
# Created: 2026-12-20
#
# LocalMind — tools
# Role: Writes a small GGUF file with the writer of llama.cpp: metadata of every kind, random blocks of Q8_0, Q6_K and Q4_K, and what it dequantises them to.
# Thread: single | Alloc: heap
# LLM: tests/data/gguf/reference.gguf is its output: change it by running it. The library is the reference, not LocalMind

"""The reference is the gguf package of llama.cpp (writer and dequantisation), run on blocks of random codes.

    python3 tools/gen_gguf_reference.py tests/data/gguf
"""

import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFValueType, GGUFWriter
from gguf.quants import dequantize

ROWS, COLUMNS = 3, 512


def half(values):
    return np.frombuffer(np.asarray(values, dtype=np.float16).tobytes(), dtype=np.uint8)


def blocks(kind, random):
    """Rows of random blocks: any codes are valid, the FP16 scales are kept small and finite."""
    per_block, size = {GGMLQuantizationType.Q8_0: (32, 34), GGMLQuantizationType.Q6_K: (256, 210), GGMLQuantizationType.Q4_K: (256, 144)}[kind]
    count = ROWS * COLUMNS // per_block
    data = random.integers(0, 256, size=(count, size), dtype=np.uint8)
    for block in data:
        if kind == GGMLQuantizationType.Q8_0:
            block[0:2] = half([random.uniform(0.001, 0.05)])
        elif kind == GGMLQuantizationType.Q4_K:
            block[0:4] = half([random.uniform(0.0005, 0.01), random.uniform(0.0005, 0.01)])
        else:
            block[208:210] = half([random.uniform(-0.002, 0.002)])
    # Some blocks of zeros, as a quantiser writes them.
    data[0] = 0
    return data.reshape(ROWS, -1)


def main():
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(1)
    writer = GGUFWriter(directory / "reference.gguf", "llama")
    writer.add_uint32("llama.block_count", 2)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_string("general.name", "reference")
    writer.add_bool("test.flag", True)
    writer.add_int64("test.negative", -5)
    writer.add_array("test.list", [3, 1, 4])
    writer.add_key_value("test.nested", [[1, 2], [3]], GGUFValueType.ARRAY, GGUFValueType.ARRAY)
    writer.add_array("tokenizer.ggml.tokens", ["<unk>", "<s>", "</s>"])
    writer.add_tensor("norm", np.arange(8, dtype=np.float32) / 4)
    for name, kind in (("q8_0", GGMLQuantizationType.Q8_0), ("q6_k", GGMLQuantizationType.Q6_K), ("q4_k", GGMLQuantizationType.Q4_K)):
        data = blocks(kind, random)
        writer.add_tensor(name, data, raw_dtype=kind)
        writer.add_tensor(name + ".dequantised", np.ascontiguousarray(dequantize(data, kind), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
