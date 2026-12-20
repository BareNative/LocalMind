#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR CECILL-B
# Author: Ambroise Leclerc
# Created: 2026-12-20
#
# LocalMind — tools
# Role: A tiny vision tower with random weights, and what the reference's own classes make of two inputs with it.
# Thread: single process | Alloc: heap
# LLM: Writes tests/data/vision/tiny.safetensors; the tower's sizes are repeated in tests/VisionTests.cpp
"""The reference is the Mistral 5 fork of vLLM (github.com/mistral/Mistral5-NemoChonk-Preview, commit 16916ca): the classes of
vllm/model_executor/models/pixtral.py that make the tower are taken from the file and run with plain torch layers, so that
vLLM itself is not needed.

    pip install torch numpy
    python3 tools/gen_vision_reference.py <fork>/vllm/model_executor/models/pixtral.py tests/data/vision
"""
import ast
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIM, HIDDEN, LAYERS, HEADS, TEXT, PATCH, MERGE = 64, 96, 2, 4, 80, 14, 2
THETA, TEXT_EPSILON = 10000.0, 1e-5
GRIDS = [(4, 6), (2, 2)]  # patches: rows, columns

TAKEN = ["_patch_grid_positions", "precompute_freqs_cis_2d", "_apply_rotary_emb_vit_complex", "_apply_rotary_emb_vit_real", "apply_rotary_emb_vit",
         "FeedForward", "Attention", "TransformerBlock", "Transformer", "VisionLanguageAdapter", "PatchMerger", "get_sub_grids", "pack_image_patches"]


class Projection(nn.Linear):
    """vLLM's parallel linear layers on one device: they return the output and the bias they did not add."""

    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs, bias=False)

    def forward(self, x):
        return super().forward(x), None


class Attend(nn.Module):
    def __init__(self, num_heads, head_size, prefix=""):
        super().__init__()

    def forward(self, q, k, v, **unused):
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2)


class Silu(nn.Module):
    def forward(self, x):
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up


def reference(path):
    """The classes of the fork's file, in a namespace where vLLM's layers are torch's."""
    tree = ast.parse(Path(path).read_text())
    taken = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in TAKEN]
    assert len(taken) == len(TAKEN), "the file does not define what is expected"
    for node in taken:
        node.decorator_list = []
    space = {
        "torch": torch, "nn": nn, "F": F, "np": np, "Sequence": list, "VisionEncoderArgs": SimpleNamespace, "QuantizationConfig": type(None),
        "async_tensor_h2d": lambda array, device: torch.from_numpy(array),
        "divide": lambda a, b: a // b, "get_tensor_model_parallel_world_size": lambda: 1,
        "MergedColumnParallelLinear": lambda input_size, output_sizes, **unused: Projection(input_size, sum(output_sizes)),
        "QKVParallelLinear": lambda hidden_size, head_size, total_num_heads, **unused: Projection(hidden_size, 3 * head_size * total_num_heads),
        "RowParallelLinear": lambda input_size, output_size, **unused: Projection(input_size, output_size),
        "ReplicatedLinear": lambda inputs, outputs, bias=False, **unused: nn.Linear(inputs, outputs, bias=bias),
        "MMEncoderAttention": Attend, "SiluAndMul": Silu, "maybe_fused_act_quant": lambda act, x, layer: act(x),
        "RMSNorm": lambda size, eps: nn.RMSNorm(size, eps=eps),
    }
    future = ast.parse("from __future__ import annotations").body  # the annotations name types of vLLM
    exec(compile(ast.Module(body=future + taken, type_ignores=[]), path, "exec"), space)
    return space


def bf16(generator, shape, mean=0.0, deviation=1.0):
    """Random values that a BF16 tensor holds exactly."""
    return (mean + deviation * torch.randn(shape, generator=generator)).bfloat16().float()


def write(path, tensors):
    header, data = {}, bytearray()
    for name, tensor in tensors.items():
        dtype = "BF16" if tensor.dtype == torch.bfloat16 else "F32"
        raw = tensor.contiguous().view(torch.int16 if dtype == "BF16" else torch.int32).numpy().tobytes()
        header[name] = {"dtype": dtype, "shape": list(tensor.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(data))


@torch.no_grad()
def main():
    space = reference(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(62)
    args = SimpleNamespace(hidden_size=DIM, intermediate_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=HEADS, adapter_bias=False)
    weights = {}

    def matrix(name, rows, columns):
        weights[name] = bf16(g, (rows, columns), deviation=columns**-0.5)
        return weights[name]

    def gain(name, size):
        weights[name] = bf16(g, (size,), mean=1.0, deviation=0.2)
        return weights[name]

    # The tensors are named as in the checkpoint.
    encoder = "vision_encoder."
    weights[encoder + "patch_conv.weight"] = patch_conv = bf16(g, (DIM, 3, PATCH, PATCH), deviation=(3 * PATCH * PATCH) ** -0.5)
    input_norm = nn.RMSNorm(DIM, eps=1e-5)
    input_norm.weight.copy_(gain(encoder + "ln_pre.weight", DIM))
    transformer = space["Transformer"](args)
    for i, layer in enumerate(transformer.layers):
        at = f"{encoder}transformer.layers.{i}."
        layer.attention_norm.weight.copy_(gain(at + "attention_norm.weight", DIM))
        layer.ffn_norm.weight.copy_(gain(at + "ffn_norm.weight", DIM))
        layer.attention.qkv_proj.weight.copy_(torch.cat([matrix(at + f"attention.{n}.weight", DIM, DIM) for n in ("wq", "wk", "wv")]))
        layer.attention.o_proj.weight.copy_(matrix(at + "attention.wo.weight", DIM, DIM))
        layer.feed_forward.gate_up_proj.weight.copy_(torch.cat([matrix(at + f"feed_forward.{n}.weight", HIDDEN, DIM) for n in ("w1", "w3")]))
        layer.feed_forward.down_proj.weight.copy_(matrix(at + "feed_forward.w2.weight", DIM, HIDDEN))
    projector_norm = nn.RMSNorm(DIM, eps=TEXT_EPSILON)
    projector_norm.weight.copy_(gain("pre_mm_projector_norm.weight", DIM))
    merger = space["PatchMerger"](DIM, MERGE)
    merger.merging_layer.weight.copy_(matrix("patch_merger.merging_layer.weight", DIM, DIM * MERGE * MERGE))
    adapter = space["VisionLanguageAdapter"](args, TEXT)
    adapter.gelu = nn.GELU(approximate="tanh")  # as the Mistral 5 model of the fork sets it
    adapter.w_in.weight.copy_(matrix("vision_language_adapter.w_in.weight", TEXT, DIM))
    adapter.w_out.weight.copy_(matrix("vision_language_adapter.w_out.weight", TEXT, TEXT))

    stored = {name: tensor.bfloat16() for name, tensor in weights.items()}
    freqs = torch.view_as_real(space["precompute_freqs_cis_2d"](DIM // HEADS, 16, 16, THETA))
    for number, (rows, columns) in enumerate(GRIDS):
        image = torch.randn((3, rows * PATCH, columns * PATCH), generator=g)
        patches, sizes = space["pack_image_patches"]([image], (PATCH, PATCH))
        positions = space["_patch_grid_positions"](sizes, patches.device)
        x = input_norm(F.linear(patches, patch_conv.reshape(DIM, -1)).unsqueeze(0))
        x = transformer(x, freqs_cis=freqs[positions[:, 0], positions[:, 1]], cu_seqlens=None, max_seqlen=None, sequence_lengths=None).squeeze(0)
        embeddings = adapter(merger(projector_norm(x), image_sizes=sizes))
        stored[f"input.{number}"] = image
        stored[f"output.{number}"] = embeddings.clone()
    write(out / "tiny.safetensors", stored)
    print(f"{len(weights)} weights, {len(GRIDS)} images -> {out / 'tiny.safetensors'}")


if __name__ == "__main__":
    main()
