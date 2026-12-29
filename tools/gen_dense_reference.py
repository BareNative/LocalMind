#!/usr/bin/env python3
# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
# Created: 2026-12-19
#
# LocalMind — tools
# Role: Writes tiny dense Mistral checkpoints, in the Mistral and the Hugging Face layouts, with the logits of the reference implementation.
# Thread: single | Alloc: heap
# LLM: The files of tests/data/dense are its output: change them by running it, and keep the two layouts the same model

"""The reference is MistralForCausalLM (MinistralForCausalLM for a sliding window) of transformers, run in float32 on weights stored in BF16.
For the FP8 weights, YaRN and the scaled queries of Ministral 3 it is Ministral3ForCausalLM, run in float32 on the values the FP8 codes stand for.
For the latent attention and the routed experts of Mistral Small 4 it is Mistral4ForCausalLM, in the same way, with and without the YaRN factor of its attention scores.

    python3 tools/gen_dense_reference.py tests/data/dense
"""

import base64
import json
import struct
import sys
from pathlib import Path

import torch
from transformers import (Ministral3Config, Ministral3ForCausalLM, MinistralConfig, MinistralForCausalLM, Mistral4Config, Mistral4ForCausalLM,
                          MistralConfig, MistralForCausalLM)

SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
VOCABULARY = len(SPECIALS) + 256
TOKENS = [1, 72, 101, 108, 111, 44, 200, 33, 90, 17, 250, 3, 64, 128, 4, 42]


def save_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, tensor in tensors.items():
        eight = tensor.dtype == torch.float8_e4m3fn
        blob = tensor.contiguous().view(torch.uint8 if eight else torch.int16).numpy().tobytes()
        header[name] = {"dtype": "F8_E4M3" if eight else "BF16", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(blob)]}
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


def fp8(values, scale):
    """The codes of values / scale, the largest ones clamped: the cast alone would make them NaN."""
    return (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn)


def write_fp8(directory, name, *, dim, heads, kv_heads, head_dim, hidden, layers, trained, seed):
    """Ministral 3: FP8 weights with one scale per matrix, activations rounded with one scale per matrix, YaRN and scaled queries."""
    torch.manual_seed(seed)
    config = Ministral3Config(vocab_size=VOCABULARY, hidden_size=dim, intermediate_size=hidden, num_hidden_layers=layers,
                              num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim, rms_norm_eps=1e-5,
                              max_position_embeddings=4096, sliding_window=None, tie_word_embeddings=False,
                              attn_implementation="eager",
                              rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0, "factor": 16.0, "beta_fast": 32.0,
                                               "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1,
                                               "original_max_position_embeddings": trained})
    model = Ministral3ForCausalLM(config).eval()
    names = {"input_layernorm": "attention_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_proj": "attention.wq",
             "self_attn.k_proj": "attention.wk", "self_attn.v_proj": "attention.wv", "self_attn.o_proj": "attention.wo",
             "mlp.gate_proj": "feed_forward.w1", "mlp.down_proj": "feed_forward.w2", "mlp.up_proj": "feed_forward.w3"}
    products = {f"model.layers.{layer}.{theirs}": f"layers.{layer}.{ours}" for layer in range(layers)
                for theirs, ours in names.items() if "norm" not in theirs}
    weights, largest = {}, {}
    with torch.no_grad():
        for key, parameter in model.named_parameters():
            parameter.normal_(0, 0.2) if parameter.dim() > 1 else parameter.uniform_(0.8, 1.2)   # an attention less sharp: FP8 amplifies what the cache rounds
            parameter.copy_(parameter.bfloat16())
        for theirs, ours in products.items():
            module = model.get_submodule(theirs)
            scale = (module.weight.abs().max() / 448).bfloat16()
            codes = fp8(module.weight, scale.float())
            module.weight.copy_(codes.float() * scale.float())
            if theirs.endswith("q_proj"):
                codes = mistral_rows(codes.view(torch.uint8), heads).contiguous().view(torch.float8_e4m3fn)
            elif theirs.endswith("k_proj"):
                codes = mistral_rows(codes.view(torch.uint8), kv_heads).contiguous().view(torch.float8_e4m3fn)
            weights[f"{ours}.weight"], weights[f"{ours}.qscale_weight"] = codes, scale
        # The scale of an activation is static: from a first run, a little short so that some values are clamped.
        hooks = [model.get_submodule(theirs).register_forward_pre_hook(
            lambda _, inputs, key=theirs: largest.__setitem__(key, inputs[0].abs().max())) for theirs in products]
        model(torch.tensor([TOKENS]), use_cache=False)
        for hook in hooks:
            hook.remove()
        for theirs, ours in products.items():
            scale = (largest[theirs] * 0.9 / 448).bfloat16()
            weights[f"{ours}.qscale_act"] = scale
            model.get_submodule(theirs).register_forward_pre_hook(
                lambda _, inputs, s=scale.float(): (fp8(inputs[0], s).float() * s, *inputs[1:]))
        logits = model(torch.tensor([TOKENS]), use_cache=False).logits[0]
        state = {k: v.detach() for k, v in model.state_dict().items()}
        for layer in range(layers):
            for theirs, ours in names.items():
                if "norm" in theirs:
                    weights[f"layers.{layer}.{ours}.weight"] = state[f"model.layers.{layer}.{theirs}.weight"].bfloat16()
        for theirs, ours in {"model.embed_tokens": "tok_embeddings", "model.norm": "norm", "lm_head": "output"}.items():
            weights[f"{ours}.weight"] = state[f"{theirs}.weight"].bfloat16()
    mistral = directory / name / "mistral"
    mistral.mkdir(parents=True, exist_ok=True)
    save_safetensors(mistral / "consolidated.safetensors", weights)
    (mistral / "params.json").write_text(json.dumps({
        "dim": dim, "n_layers": layers, "head_dim": head_dim, "hidden_dim": hidden, "n_heads": heads, "n_kv_heads": kv_heads,
        "norm_eps": 1e-5, "vocab_size": VOCABULARY, "rope_theta": 10000.0, "max_position_embeddings": 4096, "tied_embeddings": False,
        "llama_4_scaling": {"original_max_position_embeddings": trained, "beta": 0.1}, "q_lora_rank": None, "kv_lora_rank": None,
        "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_act": "TENSOR"},
        "yarn": {"original_max_position_embeddings": trained, "factor": 16, "apply_scale": False, "beta": 32, "alpha": 1}}) + "\n")
    (mistral / "tekken.json").write_text(tekken())
    values = [[round(float(v), 5) for v in row] for row in logits]
    (directory / name / "reference.json").write_text(json.dumps({"tokens": TOKENS, "logits": values}, separators=(",", ":")) + "\n")


def write_mixture(directory, name, *, dim, heads, q_rank, kv_rank, rope_dim, nope_dim, value_dim, experts, chosen, hidden, layers, trained, seed):
    """Mistral Small 4: latent attention, routed experts beside a shared one, and what Ministral 3 has (FP8, YaRN, scaled queries)."""
    torch.manual_seed(seed)
    config = Mistral4Config(vocab_size=VOCABULARY, hidden_size=dim, intermediate_size=hidden, moe_intermediate_size=hidden, num_hidden_layers=layers,
                            num_attention_heads=heads, num_key_value_heads=heads, n_shared_experts=1, n_routed_experts=experts, num_experts_per_tok=chosen,
                            q_lora_rank=q_rank, kv_lora_rank=kv_rank, qk_rope_head_dim=rope_dim, qk_nope_head_dim=nope_dim, v_head_dim=value_dim,
                            max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False, attn_implementation="eager",
                            rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0, "factor": 128.0, "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0,
                                             "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1, "original_max_position_embeddings": trained})
    model = Mistral4ForCausalLM(config).eval()
    names = {"self_attn.q_a_proj": "attention.wq_a", "self_attn.q_b_proj": "attention.wq_b", "self_attn.kv_a_proj_with_mqa": "attention.wkv_a_with_mqa",
             "self_attn.kv_b_proj": "attention.wkv_b", "self_attn.o_proj": "attention.wo", "mlp.shared_experts.gate_proj": "shared_experts.w1",
             "mlp.shared_experts.down_proj": "shared_experts.w2", "mlp.shared_experts.up_proj": "shared_experts.w3"}
    plain = {"input_layernorm": "attention_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_a_layernorm": "attention.q_a_norm",
             "self_attn.kv_a_layernorm": "attention.kv_a_norm", "mlp.gate": "gate"}
    products = {f"model.layers.{layer}.{theirs}": f"layers.{layer}.{ours}" for layer in range(layers) for theirs, ours in names.items()}
    weights, largest, scales = {}, {}, {}

    def encode(weight, ours):
        scale = (weight.abs().max() / 448).bfloat16()
        codes = fp8(weight, scale.float())
        weights[f"{ours}.weight"], weights[f"{ours}.qscale_weight"] = codes, scale
        weight.copy_(codes.float() * scale.float())

    def rounded(ours, x):
        """What the product reads: x itself in the first run, which measures it, then x rounded with the scale of the matrix."""
        if ours not in scales:
            largest[ours] = max(largest.get(ours, 0.0), float(x.abs().max()))
            return x
        return fp8(x, scales[ours]).float() * scales[ours]

    def mix(module, layer, x, indices, shares):
        # The experts of the reference are one tensor each way: the products are written out, for each has the scale of its activation.
        out = torch.zeros_like(x)
        for token in range(x.shape[0]):
            for expert, share in zip(indices[token].tolist(), shares[token]):
                at = f"layers.{layer}.experts.{expert}"
                gate_weight, up_weight = module.gate_up_proj[expert].chunk(2, dim=0)
                inner = torch.nn.functional.silu(gate_weight @ rounded(f"{at}.w1", x[token])) * (up_weight @ rounded(f"{at}.w3", x[token]))
                out[token] += share * (module.down_proj[expert] @ rounded(f"{at}.w2", inner))
        return out

    with torch.no_grad():
        for key, parameter in model.named_parameters():
            parameter.normal_(0, 0.2) if parameter.dim() > 1 else parameter.uniform_(0.8, 1.2)
            parameter.copy_(parameter.bfloat16())
        for theirs, ours in products.items():
            encode(model.get_submodule(theirs).weight, ours)
            model.get_submodule(theirs).register_forward_pre_hook(lambda _, inputs, key=ours: (rounded(key, inputs[0]), *inputs[1:]))
        for layer in range(layers):
            module = model.model.layers[layer].mlp.experts
            for expert in range(experts):
                gate_weight, up_weight = module.gate_up_proj[expert].chunk(2, dim=0)   # views: encode() writes into the module
                for ours, weight in {"w1": gate_weight, "w3": up_weight, "w2": module.down_proj[expert]}.items():
                    encode(weight, f"layers.{layer}.experts.{expert}.{ours}")
        plain_run = model(torch.tensor([TOKENS]), use_cache=False).logits
        for layer in range(layers):
            module = model.model.layers[layer].mlp.experts
            module.forward = lambda x, indices, shares, module=module, layer=layer: mix(module, layer, x, indices, shares)
        written_out = model(torch.tensor([TOKENS]), use_cache=False).logits
        assert (plain_run - written_out).abs().max() < 1e-4 * plain_run.abs().max(), "the experts written out are not those of the reference"
        for ours in [key[:-len(".qscale_weight")] for key in list(weights) if key.endswith(".qscale_weight")]:
            scale = torch.tensor(largest.get(ours, 4.0) * 0.9 / 448).bfloat16()   # an expert no token of the first run chose still has one
            weights[f"{ours}.qscale_act"], scales[ours] = scale, scale.float()
        # transformers multiplies the scores by the square of the YaRN magnitude, whatever `apply_scale` says in params.json. Mistral Small 4 says false,
        # and its published weights predict better without that factor (ADR 0097): both readings are kept.
        scaled = model(torch.tensor([TOKENS]), use_cache=False).logits[0]
        for layer in model.model.layers:
            assert layer.self_attn.scaling > 2 * layer.self_attn.qk_head_dim ** -0.5, "the reference no longer scales the scores"
            layer.self_attn.scaling = layer.self_attn.qk_head_dim ** -0.5
        logits = model(torch.tensor([TOKENS]), use_cache=False).logits[0]
        state = {k: v.detach() for k, v in model.state_dict().items()}
        for layer in range(layers):
            for theirs, ours in plain.items():
                weights[f"layers.{layer}.{ours}.weight"] = state[f"model.layers.{layer}.{theirs}.weight"].bfloat16()
        for theirs, ours in {"model.embed_tokens": "tok_embeddings", "model.norm": "norm", "lm_head": "output"}.items():
            weights[f"{ours}.weight"] = state[f"{theirs}.weight"].bfloat16()
    mistral = directory / name / "mistral"
    mistral.mkdir(parents=True, exist_ok=True)
    save_safetensors(mistral / "consolidated.safetensors", weights)
    (mistral / "params.json").write_text(json.dumps({
        "dim": dim, "n_layers": layers, "head_dim": rope_dim + nope_dim, "hidden_dim": hidden, "n_heads": heads, "n_kv_heads": heads, "norm_eps": 1e-6,
        "vocab_size": VOCABULARY, "rope_theta": 10000.0, "max_position_embeddings": 4096, "tied_embeddings": False,
        "llama_4_scaling": {"original_max_position_embeddings": trained, "beta": 0.1}, "q_lora_rank": q_rank, "qk_rope_head_dim": rope_dim,
        "qk_nope_head_dim": nope_dim, "kv_lora_rank": kv_rank, "v_head_dim": value_dim,
        "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_act": "TENSOR"},
        "yarn": {"original_max_position_embeddings": trained, "factor": 128, "apply_scale": False, "beta": 32, "alpha": 1},
        "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0, "num_experts": experts,
                "num_experts_per_tok": chosen, "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 1.0,
                "expert_hidden_dim": hidden, "num_shared_experts": 1}}) + "\n")
    (mistral / "tekken.json").write_text(tekken())
    values, scaled_values = ([[round(float(v), 5) for v in row] for row in rows] for rows in (logits, scaled))
    (directory / name / "reference.json").write_text(json.dumps({"tokens": TOKENS, "logits": values, "scaled": scaled_values}, separators=(",", ":")) + "\n")


def main():
    directory = Path(sys.argv[1])
    # Heads wider than dim / n_heads, as Mistral Nemo has them, and two layers that see only the last positions.
    write(directory, "window", dim=64, heads=4, kv_heads=2, head_dim=24, hidden=96, windows=[False, True, True], window=5, seed=1)
    write(directory, "tied", dim=64, heads=2, kv_heads=2, head_dim=32, hidden=96, windows=[False, False], window=0, tied=True, seed=2)
    # The 16 tokens go past the trained context three times: the queries grow, and the slow pairs of the heads are slowed.
    write_fp8(directory, "fp8", dim=64, heads=4, kv_heads=2, head_dim=32, hidden=96, layers=3, trained=5, seed=3)
    write_mixture(directory, "mixture", dim=64, heads=4, q_rank=32, kv_rank=32, rope_dim=8, nope_dim=8, value_dim=16, experts=8, chosen=2, hidden=32, layers=3,
                  trained=5, seed=4)


if __name__ == "__main__":
    main()
