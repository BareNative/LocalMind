#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR CECILL-B
# Author: Ambroise Leclerc
# Created: 2026-12-19
#
# LocalMind — tools
# Role: Writes tiny dense Mistral checkpoints, in the Mistral and the Hugging Face layouts, with the logits of the reference implementation.
# Thread: single | Alloc: heap
# LLM: The files of tests/data/dense are its output: change them by running it, and keep the two layouts the same model

"""The reference is MistralForCausalLM (MinistralForCausalLM for a sliding window) of transformers, run in float32 on weights stored in BF16.

    python3 tools/gen_dense_reference.py tests/data/dense
"""

import base64
import json
import struct
import sys
from pathlib import Path

import torch
from transformers import MinistralConfig, MinistralForCausalLM, MistralConfig, MistralForCausalLM

SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
VOCABULARY = len(SPECIALS) + 256
TOKENS = [1, 72, 101, 108, 111, 44, 200, 33, 90, 17, 250, 3, 64, 128, 4, 42]


def save_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, tensor in tensors.items():
        blob = tensor.contiguous().view(torch.int16).numpy().tobytes()
        header[name] = {"dtype": "BF16", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
        blobs.append(blob)
    text = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def tekken():
    return json.dumps({"config": {"version": "v15", "default_num_special_tokens": len(SPECIALS), "default_vocab_size": VOCABULARY},
                       "special_tokens": [{"rank": i, "token_str": s} for i, s in enumerate(SPECIALS)],
                       "vocab": [{"token_bytes": base64.b64encode(bytes([b])).decode()} for b in range(256)]},
                      separators=(",", ":"))


def mistral_rows(matrix, heads):
    """transformers orders the rows of wq and wk so that rotate_half applies; the Mistral layout interleaves the pairs."""
    rows, columns = matrix.shape
    head_dim = rows // heads
    return matrix.view(heads, 2, head_dim // 2, columns).transpose(1, 2).reshape(rows, columns)


def build(dim, heads, kv_heads, head_dim, hidden, layers, windows, window, tied, theta, seed):
    torch.manual_seed(seed)
    types = ["sliding_attention" if w else "full_attention" for w in windows]
    # MistralForCausalLM applies its window to every layer: the alternation of full and sliding layers is that of Ministral.
    configuration, causal = (MinistralConfig, MinistralForCausalLM) if any(windows) else (MistralConfig, MistralForCausalLM)
    config = configuration(vocab_size=VOCABULARY, hidden_size=dim, intermediate_size=hidden, num_hidden_layers=layers,
                           num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
                           max_position_embeddings=4096, rms_norm_eps=1e-5, rope_theta=theta,
                           sliding_window=window if any(windows) else None, tie_word_embeddings=tied,
                           attn_implementation="eager")
    config.layer_types = types
    model = causal(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            spread = 0.35 if parameter.dim() > 1 else 0.2
            parameter.normal_(0, spread) if parameter.dim() > 1 else parameter.uniform_(1 - spread, 1 + spread)
            parameter.copy_(parameter.bfloat16())
    return model.eval(), config


def write(directory, name, *, windows, window, tied=False, **shape):
    layers = len(windows)
    model, config = build(layers=layers, windows=windows, window=window, tied=tied, theta=10000.0, **shape)
    with torch.no_grad():
        logits = model(torch.tensor([TOKENS]), use_cache=False).logits[0]
    state = {k: v.detach().bfloat16() for k, v in model.state_dict().items()}
    if tied:
        state.pop("lm_head.weight", None)

    hf = directory / name / "hf"
    hf.mkdir(parents=True, exist_ok=True)
    save_safetensors(hf / "model.safetensors", state)
    description = {"architectures": ["MistralForCausalLM"], "model_type": "mistral", "hidden_size": shape["dim"],
                   "intermediate_size": shape["hidden"], "num_hidden_layers": layers, "num_attention_heads": shape["heads"],
                   "num_key_value_heads": shape["kv_heads"], "head_dim": shape["head_dim"], "vocab_size": VOCABULARY,
                   "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 4096,
                   "tie_word_embeddings": tied, "sliding_window": window if any(windows) else None}
    if any(windows):
        description["layer_types"] = config.layer_types
    (hf / "config.json").write_text(json.dumps(description) + "\n")
    (hf / "tekken.json").write_text(tekken())

    mistral = directory / name / "mistral"
    mistral.mkdir(parents=True, exist_ok=True)
    weights = {"tok_embeddings.weight": state["model.embed_tokens.weight"], "norm.weight": state["model.norm.weight"]}
    if not tied:
        weights["output.weight"] = state["lm_head.weight"]
    names = {"input_layernorm": "attention_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_proj": "attention.wq",
             "self_attn.k_proj": "attention.wk", "self_attn.v_proj": "attention.wv", "self_attn.o_proj": "attention.wo",
             "mlp.gate_proj": "feed_forward.w1", "mlp.down_proj": "feed_forward.w2", "mlp.up_proj": "feed_forward.w3"}
    for layer in range(layers):
        for theirs, ours in names.items():
            tensor = state[f"model.layers.{layer}.{theirs}.weight"]
            if theirs == "self_attn.q_proj":
                tensor = mistral_rows(tensor, shape["heads"])
            elif theirs == "self_attn.k_proj":
                tensor = mistral_rows(tensor, shape["kv_heads"])
            weights[f"layers.{layer}.{ours}.weight"] = tensor
    save_safetensors(mistral / "consolidated.safetensors", weights)
    parameters = {"dim": shape["dim"], "n_layers": layers, "head_dim": shape["head_dim"], "hidden_dim": shape["hidden"],
                  "n_heads": shape["heads"], "n_kv_heads": shape["kv_heads"], "norm_eps": 1e-5, "vocab_size": VOCABULARY,
                  "rope_theta": 10000.0, "max_position_embeddings": 4096}
    if tied:
        parameters["tied_embeddings"] = True
    if any(windows):
        # The pattern repeats over the layers, null standing for a layer that attends to everything.
        parameters["sliding_window"] = [window if w else None for w in windows]
    (mistral / "params.json").write_text(json.dumps(parameters) + "\n")
    (mistral / "tekken.json").write_text(tekken())

    values = [[round(float(v), 5) for v in row] for row in logits]
    (directory / name / "reference.json").write_text(json.dumps({"tokens": TOKENS, "logits": values}, separators=(",", ":")) + "\n")


def main():
    directory = Path(sys.argv[1])
    # Heads wider than dim / n_heads, as Mistral Nemo has them, and two layers that see only the last positions.
    write(directory, "window", dim=64, heads=4, kv_heads=2, head_dim=24, hidden=96, windows=[False, True, True], window=5, seed=1)
    write(directory, "tied", dim=64, heads=2, kv_heads=2, head_dim=32, hidden=96, windows=[False, False], window=0, tied=True, seed=2)


if __name__ == "__main__":
    main()
