<div align="center">

# LocalMind

**Run Mistral 5 and other large language models locally, on any hardware.**

Local Mistral 5 inference engine in C++23 · Vulkan GPU · OpenAI-compatible API · no Python

[![CI](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml/badge.svg)](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/BareNative/LocalMind)](https://github.com/BareNative/LocalMind/releases)
[![Licence](https://img.shields.io/badge/licence-EUPL--1.2%20OR%20commercial-blue)](LICENSE)

**English** · [Français](docs/README.fr.md) · [Deutsch](docs/README.de.md) · [Español](docs/README.es.md)

</div>

LocalMind is an open-source engine and interface for **local LLM inference** whose goal is to **run on any hardware**: with a
large graphics card, a small one or none. A model does not have to fit in the graphics card: LocalMind measures what the machine can really do (memory, PCIe and SSD
throughput), spreads the weights across VRAM, RAM and SSD from those measurements, and shows all of it live.

The primary target is **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`: 95 billion parameters, of which
6.7 billion are active for each token, 59 GiB). It is a mixture of experts in which each token reads only 280 of the
14,336 experts, which is what makes three storage tiers practical. It also runs the dense Mistral models (7B v0.3, Nemo, Small, Ministral, Ministral 3) and Mistral Small 4.

Written in C++23 (modules), with [WebFront](https://github.com/ambroise-leclerc/WebFront) for the interface and
[cppmcache](https://github.com/ambroise-leclerc/cppmcache) as compiler cache.

## Why LocalMind

- **Models larger than your VRAM**: three storage tiers, with the most used experts closest to the compute.
- **Measured placement**: the plan starts from the throughput of your machine, not from its data sheet.
- **Mistral 5 first**: Mistral 5 Nano, a 95B mixture of experts, is the primary target.
- **Vulkan today, more backends next**: ROCm, CUDA and others are the next step; without a GPU, the CPU engine does the work.
- **Drop-in API**: OpenAI-compatible, with streaming, separate reasoning and function calling.
- **Private by design**: inference runs on your machine; the model is downloaded once from Hugging Face.
- **You see what happens**: a live view of the hardware, the placement, the engine and every request.
- **Checked against references**: tokenisers against `mistral-common`, dense models against `transformers`.

## A tour

The interface is currently in French.

**The benchmark mode**: opened without options, LocalMind shows what the machine is worth. It tries its optimisations one by one, gives a score, and ranks the best configurations to choose from. What makes answers less faithful is measured apart, says how many tokens it changes, and is never switched on by itself. It then proposes the models and quantisations that suit the machine.

![Benchmark mode: the drawn machine, the optimisation being tried against the one in place, and the ranking so far (sample figures)](docs/images/benchmark.png)

**The machine**: components, buses and measured throughput, updated live.

![Machine view: SSD, processor, memory and GPU linked by their buses, with measured throughput](docs/images/machine.png)

**The placement**: what a model is made of, and where each part of it would go.

![Model sheet: weight breakdown and placement across VRAM, RAM and SSD](docs/images/models.png)

**The conversation**: the answer, the time spent in each part of the model and the expert cache.

![Conversation with Mistral 5 Nano beside the engine figures](docs/images/chat.png)

**Live tracking**: reasoning, engine timeline and tool calls, for requests from the interface or the API.

![Panels following a request: reasoning, engine and tools](docs/images/live.png)

**Inside the model**: on request, the experts each token goes through, where they were computed, and the strength of each residual stream along the layers. A second switch adds the latent space: a cloud of the tokens from their hidden states, and what the model would answer if it stopped at each layer. It shows the text of the tokens; the states stay in memory and are forgotten when the view closes. Any of these panels can move to a window of its own.

## Status

| Part | Status |
| --- | --- |
| Hardware inventory, telemetry, throughput probes (RAM, PCIe, SSD) | works on Linux and Windows (on Windows, no processor temperature); on macOS, the probes were run on an Apple M2 |
| Hugging Face: search, reading a repository without downloading it, resumable downloads | works |
| VRAM / RAM / SSD placement planner | works; speeds are estimated from the throughput figures |
| Tekken (v3 to v15) and SentencePiece (v3) tokenisers, with their conversation formats | works; compared token by token with `mistral-common` |
| Mistral 5 Nano engine on the CPU (reference) | works: text, reasoning, FP8 emulation of the training |
| OpenAI-compatible HTTP API (streaming, separate reasoning, function calling) | works locally; tested with OpenAI's Python client |
| Vulkan GPU engine: trunk and head in VRAM, expert cache filled on demand, missing experts computed by the CPU | works on Radeon (RADV), on a GeForce RTX 4060 Ti (Windows) and on an Apple M2 with 16 GB (MoltenVK), without expert cache on the last; not yet tried on Intel |
| HIP engine for AMD cards, chosen with `--device-api hip` ([measurements](docs/inference/hip.md), in French) | optional, Linux only, built with `-DLOCALMIND_HIP=ON`; tried on a Radeon AI PRO R9700 alone; goes back to Vulkan, and says why, when it cannot run |
| CUDA engine for NVIDIA cards, used by default where it is built, unless the card checks the drafter's tokens; `--device-api vulkan` for Vulkan ([measurements](docs/inference/cuda.md), in French) | optional, Linux and Windows, built with `-DLOCALMIND_CUDA=ON`; tried on a GeForce RTX 4060 Ti alone; goes back to Vulkan, and says why, when it cannot run |
| Metal engine for Apple silicon, the default there (`--device-api vulkan` for the other) ([measurements](docs/inference/metal.md), in French) | built by default on macOS 15 and later; tried on an M2 alone; goes back to Vulkan, and says why, when it cannot run |
| Direct3D 12 engine for Windows, chosen with `--device-api d3d12` ([measurements](docs/inference/d3d12.md), in French) | built by default on Windows; tried on a GeForce RTX 4060 Ti alone; goes back to Vulkan, and says why, when it cannot run |
| Multi-token prediction (MTP): three drafted tokens judged by the trunk | works; faster on the CPU, and with Vulkan on a graphics card that reads every expert in RAM; not loaded elsewhere ([ADR 0122](docs/adr/0122-charger-le-drafter-a-cote-d-une-carte-qui-lit-tous-les-experts.md), [ADR 0010](docs/adr/0010-charger-le-drafter-la-ou-il-accelere.md), [ADR 0025](docs/adr/0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md)) |
| SSD tier: experts that do not fit in RAM read with direct I/O into a RAM arena ([ADR 0013](docs/adr/0013-lectures-directes-des-experts.md)) | works on Linux, Windows and macOS |
| Expert usage profile kept from one session to the next used by the planner and to fill the expert caches at load ([ADR 0014](docs/adr/0014-profil-d-usage-des-experts.md)) | works |
| Routed experts of a block started before its mixer, while generating ([ADR 0015](docs/adr/0015-experts-lances-avant-le-melangeur.md)) | works; 8 to 14 % more tokens/s with a GPU, no gain without |
| Images (PNG, JPEG) with Mistral 5 Nano, in the interface, the API and `--run --image` | works; for a 1024×768 image on the development machine, the answer starts after about 75 s, 12 of them in the vision encoder on the GPU; on the CPU the encoder alone takes about two and a half minutes |
| Dense Mistral models (7B v0.3, Nemo, Small, Ministral) | run on the CPU, the layers that fit in VRAM on the GPU; logits compared with `transformers`. GGUF files of these models (Q8_0, Q6_K, Q4_K, [ADR 0019](docs/adr/0019-lire-les-gguf-des-modeles-denses.md)) run too, picked as `repository:quantisation`; Mistral 7B Instruct v0.3 in Q4_K_M gives the same words on the CPU and on the GPU. Ministral 3 runs from its published FP8 weights ([ADR 0087](docs/adr/0087-lire-ministral-3-en-fp8.md)), text only |
| Mistral Small 4 (119B, 128 experts per layer) | text only; checked against `transformers` on a tiny random model, then run with its published weights (121 GB); the experts that do not fit in VRAM are computed by the CPU: 2 to 3.5 tokens/s with 32 GB of VRAM and 96 GB of RAM ([ADR 0096](docs/adr/0096-mistral-small-4-dans-le-moteur-dense.md), [ADR 0097](docs/adr/0097-suivre-apply-scale-pour-l-attention-latente.md)) |

## Performance

Measured on the development machine (Ryzen 9 3900X, 96 GiB of DDR4, Radeon AI PRO R9700 32 GB, Linux, RADV), Mistral 5
Nano, 256 tokens at temperature 0 through the API, with the default settings of version 0.7 and the copy engines of the card (three runs each, 20 seconds after the model was ready):

| Prompt | First token | Generation (tokens/s) |
| --- | --- | --- |
| Prose, 2,077 tokens | 1.1 to 1.2 s | 94 to 95 |
| Code, 2,077 tokens | 1.2 to 1.3 s | 101 |
| Prose, 11,439 tokens | 5.3 to 5.4 s | 102 to 103 |

Two requests answered together, with short prompts, give 125 to 129 tokens/s in all, and four give 175 to 182 ([measurements](docs/adr/0199-repondre-a-plusieurs-demandes-a-la-fois.md), in French).

The defaults round some matrices of the card to six bits per weight, where the card has cooperative matrices for them or is driven by CUDA, and to one byte elsewhere. This changes the answers;
`--six-bit-trunk off` keeps one byte: 3 % faster to 14 % slower depending on the text, with answers a little closer to those of the model ([ADR 0175](docs/adr/0175-arrondir-sur-six-bits-par-defaut.md)).
`--whole-trunk off` gives the values of the model back, at 59 to 68 tokens/s with version 0.4 ([ADR 0152](docs/adr/0152-arrondir-par-defaut-les-matrices-bf16-de-la-carte.md)).
The CPU alone (12 cores) gives 3.0 to 3.2 tokens/s, and 3.3 to 3.8 with multi-token prediction.

On a GeForce RTX 4060 Ti 16 GB, whose memory holds a sixth of the experts, a pass goes layer by layer with a single
proposal: multi-token prediction there is level with reading one token at a time (3.5 to 3.9 tokens/s either way), where it
used to halve the speed ([ADR 0025](docs/adr/0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md)).

`--mtp on|off` overrides the choice otherwise made by the placement plan.

### On the target machines

Mistral 5 Nano, greedy generation. The runs differ in length and prompt: read them as orders of magnitude, not as a benchmark of the machines.

| Machine | tokens/s | What was run |
| --- | --- | --- |
| Ryzen 9 3900X, 96 GiB, Radeon AI PRO R9700 32 GB (Linux) | 94 to 103 | 256 tokens, about 7,000 experts cached on the GPU, the others read from RAM |
| Core i7-8700, 16 GB, GeForce RTX 4060 Ti 16 GB (Windows) | 3.6 | 100 tokens, about 2,300 experts cached on the GPU, the rest from RAM and SSD |
| MacBook Air M2, 16 GB (macOS, Metal) | 2.6 | 200 tokens, trunk and head on the GPU (4.3 GB, rounded to 8 bits), no expert cache |

## Getting started

### Download

The [releases page](https://github.com/BareNative/LocalMind/releases) has test binaries for Linux, macOS and Windows.
The model itself is not included: LocalMind downloads it from Hugging Face.

- **Linux**: built on Ubuntu 26.04, so it needs a glibc at least as recent, the Vulkan loader (`libvulkan1`) and, for the
  native window, WebKitGTK 6.0.
  With a dedicated AMD card, `--copy-engines` has the Mesa driver show the copy engines of the card, which it calls an experiment: prompts
  were read 5 to 10% faster on ours. It is off by default; the benchmark mode measures what it brings on your machine, and switches it on if you say so ([ADR 0134](docs/adr/0134-copier-les-experts-par-les-moteurs-de-copie.md)).
- **macOS**: the LLVM libraries, the Vulkan loader and MoltenVK are in the archive. The binaries are not notarised; after
  unpacking, run `xattr -dr com.apple.quarantine .` in that folder.
- **Windows**: the Vulkan driver is the graphics card's own.

### Build from source

You need CMake ≥ 3.31, Ninja and a C++23 compiler with modules (GCC 16, Clang 20+, MSVC 19.40+). The Vulkan SDK is
optional (probes and GPU engine). `curl` must be in the PATH (downloads). The native window uses WebKitGTK 6.0 on Linux,
WebView2 on Windows and WKWebView on macOS. When the window cannot open (no web engine), LocalMind says why and serves the
interface for a web browser instead.

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build
```

WebFront is taken from `../WebFront` if it exists, and downloaded otherwise. cppmcache is used as compiler launcher if it
is found (`-DLOCALMIND_CPPMCACHE=<path>` to point to it, `OFF` to do without).

`-DLOCALMIND_HIP=ON` adds the HIP backend for AMD cards on Linux: it needs the
HIP 7 headers (`libamdhip64-dev`) to build, and ROCm only when it is used.

`-DLOCALMIND_CUDA=ON` adds the CUDA backend for NVIDIA cards on Linux and Windows: it needs
the CUDA 12 or 13 toolkit to build, and only the driver of the card to run.

### Run

```sh
build/localmind                      # interface in a native window, on the benchmark mode
build/localmind --headless           # server only: open http://127.0.0.1:9002/ in a browser
build/localmind --probe              # hardware inventory as JSON
build/localmind --bench              # throughput probes
build/localmind --inspect mistralai/NemoChonk-Nano-95B-A7B-Preview    # content and placement of a repository
build/localmind --suggest                                             # the models proposed for this machine
build/localmind --run mistralai/NemoChonk-Nano-95B-A7B-Preview --prompt "Hello" --effort low
build/localmind --run mistralai/NemoChonk-Nano-95B-A7B-Preview --image photo.jpg --prompt "What is in this picture?"
```

In headless mode the interface listens on the local machine only. For remote access, use an SSH tunnel or pass
`--address 0.0.0.0 --allow-origin http://host:9002` (the interface has no authentication; the API does require a token,
see below). `--allow-origin` is the address the other machines write: the server answers under no other name but the local ones.

Models are looked up in the Hugging Face cache (`~/.cache/huggingface/hub`) and in LocalMind's folder (`--models <dir>`
or `LOCALMIND_MODELS`). An `HF_TOKEN` is passed on for gated repositories.

When the routed experts do not all fit in memory, they are read with direct I/O, as the placement plan says;
`--expert-ram <GiB>` sets the size of that arena for `--run` (0: leave the weight files memory-mapped). When memory allows, a
discrete card reads the experts it lacks in such an arena, locked in memory: about 45 GiB with Mistral 5 Nano.
The driver limits the memory that a card reaches, for all the programs together (half of it by default with `amdgpu`): LocalMind
leaves an eighth of it to them, and then reads fewer experts there ([ADR 0150](docs/adr/0150-laisser-de-la-memoire-partagee-aux-autres-programmes.md)).

`--vram <GiB>` limits the device memory `--run` gives to the weights; what does not fit stays on the CPU.

`localmind --help` lists every setting of speed and memory `--run` accepts (threads, context, prompt chunk, draft length…), and
`--settings` prints them as JSON: they are declared in one place ([ADR 0028](docs/adr/0028-reglages-declares-et-choix-automatique.md)).
What is not given is left to LocalMind.

`--int8-experts` computes the routed experts with integer W4A8 products (int8 activations), faster on the processor but not
the arithmetic the model was trained with: the outputs differ. An adapter whose driver has packed integer
dot products computes them the same way; with any other, the experts stay in floats. The float products stay the default
and the reference.

### Benchmark

```sh
build/localmind --benchmark <owner/name> [--level quick|thorough] [settings]
```

measures the settings given (without any, what LocalMind would do) after the reference (processor alone, no multi-token
prediction) with a fixed set of prompts, and prints JSON: load time, tokens per second on the prompt and in generation
(median, least and greatest of the runs), time to the first token, the median and 95th percentile of the gap between tokens,
tokens per second of a whole answer, memory by domain, expert cache hit rate, accepted drafts, and where the outputs leave those
of the reference ([ADR 0029](docs/adr/0029-mesurer-les-configurations.md)). Ctrl+C stops it. On the development machine a
quick benchmark of Mistral 5 Nano takes about five minutes.

The results are kept in LocalMind's data directory with what they were measured on: machine, GPU drivers, model revision,
version of LocalMind and how it was compiled. `--benchmark-results <owner/name>` prints them, and says of each why it no longer applies when one of
those has changed. Nothing leaves the machine.

`--benchmark <owner/name> [settings] --against <id>=<value>` compares two configurations in paired runs, A B then B A, and
`--trace-overhead` measures what recording a trace costs. With `--quality tests/data/quality/workload.json`, the two are judged on what they
compute rather than on their speed. The [protocol](docs/inference/mesures.md), the [quality gates](docs/inference/qualite.md) and the
[reports](docs/inference/rapports.md) are in French.

`--benchmark <owner/name> --optimise` searches the fastest settings, one at a time, and keeps a value only when it is faster
beyond the spread of the runs. Later loads apply that choice, under whatever you set yourself, and only while the machine, the
drivers, the model and the version are those it was measured with. Settings that change the answers are never chosen for you.
The search also tries HIP, CUDA, Metal or Direct3D 12 where LocalMind was built with them and they drive the chosen GPU.

The Settings section of the interface shows every setting on the part of the machine it acts on (processor, memory, GPU,
storage), with a drawing of what it does, whether it can change the answers, the value in use, and what the last search
measured of it, losses included. Each is automatic or chosen by hand, kept per model; going back to automatic is one click, and
a choice that needs a reload says so. `--settings <owner/name>` prints the same list and `--choose <owner/name> id=value` sets one.

The Benchmark section starts a measurement from the interface, with the time it expects (an estimate, said to be one), its
progress and a cancel button. Its charts compare the configurations measured: speed of generation and of reading the prompt with
the spread of the runs, memory, and the effect of each setting alone, losses included, with the reference and the chosen
configuration marked. Every chart has a table of the same values, results that no longer apply are flagged, and two runs can be
compared or exported.

### Tools

The interface can offer the model a few built-in, read-only functions: the date and time and, with `--tools-dir <folder>`,
the listing and reading of that folder (links are not followed). Each call waits until you approve or refuse it; a refused
call never runs. They are switched off when the server listens beyond this machine. Functions of your own, written in the
tools panel, are only shown: an API client runs its own.

```sh
build/localmind --tools-dir ~/notes
```

## OpenAI-compatible API

The loaded model is served on the same port, under `/v1`:

```sh
build/localmind --headless --model mistralai/NemoChonk-Nano-95B-A7B-Preview   # or load a model in the interface
```
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:9002/v1", api_key="unused")
for chunk in client.chat.completions.create(model="mistralai/NemoChonk-Nano-95B-A7B-Preview", stream=True,
                                            messages=[{"role": "user", "content": "Hello"}], reasoning_effort="low"):
    delta = chunk.choices[0].delta
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="")
```

<details>
<summary><b>API details</b>: endpoints, settings, function calling, security</summary>

- `GET /v1/models`: the loaded model. `POST /v1/chat/completions`: whole answer or stream (`stream`, `stream_options.include_usage`).
- The model's reasoning (`[THINK]`) is returned separately, in `reasoning_content` (message or delta), never in `content`.
- Settings: `reasoning_effort` (`minimal` and `low` mean `low`, `medium` and `high` mean `high`, `xhigh` and `max` mean
  `max`; absent: the model's default), `temperature`, `top_p`, `min_p` (not part of OpenAI's API:
  `extra_body={"min_p": 0.01}` with the Python client), `seed`, `max_tokens` or `max_completion_tokens` (4,096 by default).
- `model` is the name of the loaded model (that of `/v1/models`, or its last part); any other name gets a 404 rather than
  an answer from the wrong model.
- A client that leaves (or whose request times out) stops the generation, even while the prompt is being read: the server
  sends an SSE comment (`: keep-alive`) or a space every 5 s of silence in order to notice.
- Function calling in Mistral's format: `tools` is written into the prompt (`[AVAILABLE_TOOLS]`), the model's calls
  (`[TOOL_CALLS]name[ARGS]{arguments}`) come back in `tool_calls` (when streaming: the name once, then the arguments in
  pieces; `finish_reason` is `tool_calls`), and results are sent back in `tool` messages (`[TOOL_RESULTS]`). The model
  alone decides whether to call a function: `tool_choice` is `auto` or `none` (no function offered), never a forced
  function; `strict: true` is refused (400), as the arguments are not constrained to the schema. The prompt format is
  compared token by token with `mistral-common`.
- A single choice (`n = 1`); answers are text, and images are given as `data:` URLs in `image_url` parts. With Mistral 5 on a Vulkan GPU, up to four requests are answered together; those with an image or a `seed`, and any other model, take turns.
- On the local machine (the default), the API is open to its clients but not to web pages of other sites (`Origin` header)
  nor to names pointing here (`Host` header). With `--address 0.0.0.0` (or any address other than the local machine) an
  access token is required: `--api-token <token>` or `LOCALMIND_API_TOKEN`, otherwise LocalMind makes one up and prints it
  at start-up. The client gives it as the API key (`Authorization: Bearer <token>`); a missing or wrong token gets a 401.
  `--api-token` can also protect the API on the local machine. The token protects `/v1` only: the interface stays
  unauthenticated (see above), and the API has neither TLS nor CORS (use an SSH tunnel or a TLS proxy to leave a trusted
  network).
- `--mock-model <tekken.json>` serves a scripted model (the real tokeniser, canned answers) to try a client or run CI
  without the 59 GiB: `tools/check_openai_client.py` holds conversations with it through OpenAI's Python client.

</details>

## Testing

The tests are scenarios of WebFront's BDD framework; CTest counts one per scenario and skips those the machine cannot run.
`build/localmind_tests --list` lists them, `--exact "<title>"` runs one. Extra checks are enabled by environment variables:

- `LOCALMIND_TEST_TEKKEN=<tekken.json>`: the tokeniser is compared token by token with the ids of `mistral-common` (CI does this);
- `LOCALMIND_TEST_TEKKEN_DIR=<folder>`: the same for the versions v3 to v13, each read from `<version>/tekken.json`;
- `LOCALMIND_TEST_SPM=<tokenizer.model.v3>`: the same for the SentencePiece tokeniser of Mistral 7B Instruct v0.3;
- `LOCALMIND_TEST_SOFTWARE_GPU=1`: the Vulkan products are also compared with the CPU ones on a software rasteriser
  (lavapipe, with `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`), which is what CI does on Linux;
- `LOCALMIND_TEST_MODEL=<owner/name>`: a long run with the real model (2,600 tokens by default, past `dsa.topk`, where the
  sparse attention indexer comes into play). `LOCALMIND_TEST_GPU=<Vulkan index>` (otherwise the CPU) and
  `LOCALMIND_TEST_CONTEXT=<tokens>` tune it; it checks the indexer selection, the FP8 cache and the answer.

## Documentation

The documentation below is written in French.

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): code layout, placement, engine, roadmap.
- [docs/inference/](docs/inference): design of a multi-backend engine (CUDA, ROCm, Metal and others), tracked in the issues.
- [docs/adr/](docs/adr): architecture decisions and their reasons.
- [docs/spec/](docs/spec): model specifications drawn from Mistral's reference implementation (GDP linear attention,
  sparse attention, MXFP8, MTP).
- [AGENTS.md](AGENTS.md): how to contribute.

## Licence

LocalMind is available under the [European Union Public Licence 1.2](LICENSE) (`SPDX-License-Identifier: EUPL-1.2`), or under
separate commercial terms: see [LICENSING.md](LICENSING.md) and [ADR 0038](docs/adr/0038-double-licence-eupl-ou-commerciale.md).
Releases up to v0.2 remain under Apache-2.0 OR CECILL-B. Contributions are by invitation
([CONTRIBUTING.md](CONTRIBUTING.md)). Model weights carry their authors' licence.
