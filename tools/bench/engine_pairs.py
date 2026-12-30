#!/usr/bin/env python3
# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
# Created: 2026-12-26
#
# LocalMind — tools
# Role: Compares inference servers on the frozen workload, in paired rounds, through the API of OpenAI they all serve: raw timings, then ratios with their interval.
# Thread: the caller's, and one that samples memory and clocks | Alloc: heap
# LLM: Nothing here knows an engine: an arm is a command in a file. A request that reused a prefix, or read another number of tokens than the workload says, is a failure in the report and never a figure
"""Paired comparison of inference servers on the frozen workload (docs/inference/comparaison.md).

    python3 tools/bench/engine_pairs.py run arms.json --out raw.json [--pairs 10] [--settle SECONDS] [--arm NAME]... [--prompt NAME]...
    python3 tools/bench/engine_pairs.py summary raw.json --reference NAME --candidate NAME [--quality verdict.json --quality-by build/localmind]
    python3 tools/bench/engine_pairs.py answers arms.json --out answers.json [--arm NAME]... [--added --control earlier-answers.json]
    python3 tools/bench/engine_pairs.py quality judged.json --reference NAME --candidate NAME [--earlier judged.json] > verdict.json

`answers` asks every prompt and every question once, for `localmind --benchmark MODEL --device cpu --quality workload.json --judge answers.json`, whose
output is judged.json: how far the choices of each server are from those of the reference path. `quality` then says whether one is as good as another.
A version of the workload that extends another keeps its texts: with `--added` only the new ones are asked, and `--earlier` takes what was judged of the
others, from the same engines and by the same judge (docs/adr/0130). `--control` puts some answers given earlier among the new ones, for the
judge to read them again: it is the same judge as before when it gives them the same figures, to the last bit.

One card holds one model: a round starts each server in turn, warms it up, asks every prompt once and stops it. The order of the
arms is reversed from one round to the next, so that a drift of the machine falls on all alike. The arms file:

    {"arms": [{"name": "...", "command": ["..."], "port": 9101, "revision": "...", "weights": "...", "precision": "...",
               "cwd": "...", "environment": {}, "ready": "/v1/models", "executable": "...", "model": "", "request": {},
               "settings": {}, "checkpoint": {"repository": "...", "revision": "..."}, "noPrefixReuse": "..."}]}

`ready` is a path that answers 200 once the model is loaded, or [path, key]: the JSON then has a true `key`. `settings` and
`checkpoint` are those of the quality report that clears the arm: the clearance of other settings, or of other weights, is not its own. The
report does not name the executable that made it: --quality-by does, and it has to be the one measured. A server that does not tell how
many tokens of a prompt it had kept fails every request, unless `noPrefixReuse` says how it is known that it keeps none.
"""
import argparse
import hashlib
import http.client
import json
import os
import platform
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
WORKLOAD = ROOT / "tests/data/quality/workload.json"
# Read before each measured request: a server that keeps the state of the last conversation then has another one to keep.
WARM_UP = ["Name three rivers of Europe, and nothing else.", "Cite trois outils de menuiserie, sans rien ajouter d'autre."]
REQUEST_OPTIONS = {"cache_prompt"}  # what an arm may add to its requests: what does not change the answer
TARGETS = [(1000, 60), (1400, 90), (1600, 100)]  # tokens per second, reading and generating
RESAMPLES = 10000
# What "as good as the reference" allows (ADR 0106), written before any engine was judged: nats per token, share of the tokens, questions.
REFERENCE_PATH = {"device": "cpu", "mtp": "off", "fp8Emulation": True, "integerExperts": False}  # the settings of a judge that change its arithmetic
AS_GOOD = {"regret": 0.002, "sameChoice": 0.01, "tasksLost": 1}


# --- One request --------------------------------------------------------------------------------------------------------


def ask(port, text, max_tokens, model="", extra=None, timeout=1800, effort=""):
    """Streams one greedy answer; every time is the caller's, in seconds from the request."""
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    if taken := sorted(set(extra or {}) - REQUEST_OPTIONS):
        raise RuntimeError(f"an arm does not choose {', '.join(taken)}: the workload does")
    body |= extra or {}
    if model:
        body["model"] = model
    if effort:
        body["reasoning_effort"] = effort
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    start = time.perf_counter()
    arrivals, reasoning, content, usage, finish, ended = [], [], [], None, None, None
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(500).decode(errors='replace')}")
        while line := response.readline():
            now = time.perf_counter() - start
            if line[:5] == b"data:" and line[5:].strip() == b"[DONE]":
                break  # the server may keep the connection open
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError(f"the server says {event['error']}")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                thought, said = delta.get("reasoning_content") or delta.get("reasoning") or "", delta.get("content") or ""
                if thought or said:
                    arrivals.append(now)
                    reasoning.append(thought)
                    content.append(said)
                if choice.get("finish_reason"):
                    finish, ended = choice["finish_reason"], now
    finally:
        connection.close()
    if not arrivals or not usage:
        raise RuntimeError("the answer has no text or no usage")
    if finish is None:
        raise RuntimeError("the answer was cut before its end")
    return {
        "promptTokens": usage["prompt_tokens"],
        "cachedTokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "generatedTokens": usage["completion_tokens"],
        "arrivals": [round(a, 6) for a in arrivals],
        "ended": round(max(ended, arrivals[-1]), 6),
        "finish": finish,
        "reasoning": "".join(reasoning),
        "content": "".join(content),
    }


def figures(answer):
    """The first token belongs to the reading of the prompt; the generation is what comes after it, up to the end of the answer: its last
    tokens may have no text. The tokens of a drafter that guessed well come together: `burstShare` is the part of the gaps under a millisecond."""
    arrivals, generated = answer["arrivals"], answer["generatedTokens"]
    lasted = answer["ended"] - arrivals[0]
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    return {
        "firstTokenSeconds": arrivals[0],
        "promptTokensPerSecond": answer["promptTokens"] / arrivals[0],
        "tokensPerSecond": (generated - 1) / lasted if generated > 1 and lasted > 0 else None,
        "gapP50Seconds": percentile(gaps, 0.50),
        "gapP95Seconds": percentile(gaps, 0.95),
        "gapP99Seconds": percentile(gaps, 0.99),
        "piecesPerToken": len(arrivals) / generated if generated else None,
        "burstShare": sum(g < 0.001 for g in gaps) / len(gaps) if gaps else None,
    }


# --- Statistics, those of lm.paired -------------------------------------------------------------------------------------


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    at = q * (len(values) - 1)
    low = int(at)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (at - low)


def estimate(reference, candidate):
    """The median of candidate / reference over the pairs, and the bounds of its 95 % bootstrap interval."""
    ratios = [c / r for r, c in zip(reference, candidate) if r and c is not None]
    if not ratios:
        return None
    draw = random.Random(1)
    medians = sorted(statistics.median(draw.choices(ratios, k=len(ratios))) for _ in range(RESAMPLES))
    return {"ratio": statistics.median(ratios), "low": medians[int(0.025 * (RESAMPLES - 1))], "high": medians[int(0.975 * (RESAMPLES - 1))], "pairs": len(ratios)}


# --- The machine --------------------------------------------------------------------------------------------------------


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cards():
    """The cards whose driver tells their memory (amdgpu)."""
    return sorted(p.parent for p in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total"))


def clock(card, name):
    active = [line for line in (read(card / name) or "").splitlines() if line.endswith("*")]
    return active[0].split()[1] if active else None


def machine():
    cpu = next((line.split(":", 1)[1].strip() for line in (read("/proc/cpuinfo") or "").splitlines() if line.startswith("model name")), platform.processor())
    memory = next((int(line.split()[1]) * 1024 for line in (read("/proc/meminfo") or "").splitlines() if line.startswith("MemTotal")), 0)
    return {
        "system": platform.release(),
        "processor": cpu,
        "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "ramBytes": memory,
        "cards": [{"device": read(c / "device"), "vramBytes": int(read(c / "mem_info_vram_total") or 0), "performanceLevel": read(c / "power_dpm_force_performance_level")} for c in cards()],
    }


class Sampler(threading.Thread):
    """The peak of the memory of a server and its children, that of the cards, and the clocks while it works."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.over = pid, threading.Event()
        self.cards = cards()
        self.ram = 0
        self.vram = [0] * len(self.cards)
        self.clocks = {}

    def resident(self):
        parents = {}
        for status in Path("/proc").glob("[0-9]*/stat"):
            text = read(status)
            if text:
                parents.setdefault(int(text.rsplit(")", 1)[1].split()[1]), []).append(int(status.parent.name))
        total, pending = 0, [self.pid]
        while pending:
            pid = pending.pop()
            pending += parents.get(pid, [])
            # Locked and shared pages included: what an engine keeps in memory counts, however it got it.
            total += next((int(line.split()[1]) * 1024 for line in (read(f"/proc/{pid}/status") or "").splitlines() if line.startswith("VmRSS")), 0)
        return total

    def run(self):
        while not self.over.wait(0.5):
            self.ram = max(self.ram, self.resident())
            for i, card in enumerate(self.cards):
                self.vram[i] = max(self.vram[i], int(read(card / "mem_info_vram_used") or 0))
                for name in ("pp_dpm_sclk", "pp_dpm_mclk"):
                    if value := clock(card, name):
                        seen = self.clocks.setdefault(f"{card.parent.name}.{name[7:]}", {})
                        seen[value] = seen.get(value, 0) + 1

    def stop(self):
        self.over.set()
        self.join()
        # Clocks that change all the time give one entry per value: the three seen most are enough.
        clocks = {name: dict(sorted(seen.items(), key=lambda kv: -kv[1])[:3]) for name, seen in self.clocks.items()}
        return {"peakRamBytes": self.ram, "peakVramBytes": self.vram, "clocks": clocks}


# --- A server -----------------------------------------------------------------------------------------------------------


def is_ready(arm):
    path, key = arm.get("ready", "/v1/models"), None
    if not isinstance(path, str):
        path, key = path
    connection = http.client.HTTPConnection("127.0.0.1", arm["port"], timeout=5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        content = response.read()
        return response.status == 200 and (key is None or bool(json.loads(content).get(key)))
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        connection.close()


class Server:
    def __init__(self, arm, log):
        self.arm = arm
        # Whatever holds the port, ready or not: it could be measured in place of the server started here.
        with socket.socket() as probe:
            probe.settimeout(5)
            if probe.connect_ex(("127.0.0.1", arm["port"])) == 0:
                raise RuntimeError(f"something already listens on port {arm['port']}")
        self.before = [int(read(c / "mem_info_vram_used") or 0) for c in cards()]
        self.log = open(log, "ab")
        self.start = time.perf_counter()
        self.process = subprocess.Popen(arm["command"], cwd=arm.get("cwd"), env={**os.environ, **arm.get("environment", {})}, stdout=self.log, stderr=self.log, stdin=subprocess.DEVNULL, start_new_session=True)
        self.sampler = Sampler(self.process.pid)
        self.sampler.start()

    def wait(self, limit=900):
        while True:
            ready = is_ready(self.arm)
            if self.process.poll() is not None:
                raise RuntimeError(f"the server stopped with status {self.process.returncode}")
            if ready:
                return
            if time.perf_counter() - self.start > limit:
                raise RuntimeError(f"the server is not ready after {limit} s")
            time.sleep(0.2)

    def stop(self):
        """Stops the group this server was started in, and nothing else."""
        for how, patience in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
            if self.process.poll() is None:
                os.killpg(self.process.pid, how)
            try:
                self.process.wait(patience)
                break
            except subprocess.TimeoutExpired:
                continue
        try:
            os.killpg(self.process.pid, signal.SIGKILL)  # a child that outlived it
        except ProcessLookupError:
            pass
        self.log.close()
        measured = self.sampler.stop()
        measured["vramBytesBefore"] = self.before
        # The next server measures what this one left: wait for the driver to take the memory back.
        for _ in range(100):
            if all(int(read(c / "mem_info_vram_used") or 0) < b + (512 << 20) for c, b in zip(cards(), self.before)):
                break
            time.sleep(0.2)
        return measured


# --- Rounds -------------------------------------------------------------------------------------------------------------


def judged(answer, prompt, arm):
    """Why a request does not count, or nothing."""
    if answer["promptTokens"] != prompt["tokens"]:
        return f"read {answer['promptTokens']} tokens, not {prompt['tokens']}"
    if answer["cachedTokens"]:
        return f"{answer['cachedTokens']} tokens of the prompt came from a kept prefix"
    if answer["cachedTokens"] is None and not arm.get("noPrefixReuse"):
        return "the server does not tell whether it reused a prefix"
    if len(answer["arrivals"]) < 2 or len(answer["arrivals"]) * 8 < answer["generatedTokens"]:
        return f"{answer['generatedTokens']} tokens came in {len(answer['arrivals'])} pieces: their times are not known"
    return None


def round_of(arm, prompts, max_tokens, log, settle=0):
    out = {"arm": arm["name"], "requests": []}
    server = None
    try:
        server = Server(arm, log)
        server.wait()
        cold = time.perf_counter() - server.start
        first = ask(arm["port"], WARM_UP[0], 32, arm.get("model", ""), arm.get("request"))
        out["cold"] = {"loadSeconds": cold, "firstTokenSeconds": first["arrivals"][0]}
        # Every length once before it is timed: kernels are compiled and memory is taken on the way. Not the start of a prompt, which a
        # server could keep and give back to the measured request.
        for length in sorted({p["tokens"] for p in prompts}):
            text = next(p for p in prompts if p["tokens"] == length)["text"]
            ask(arm["port"], text[len(text) // 2 :], 32, arm.get("model", ""), arm.get("request"))
        # A server may say it is ready and go on filling its caches while nothing is asked. The first answer after the start is another question.
        time.sleep(settle)
        for i, prompt in enumerate(prompts):
            entry = {"prompt": prompt["name"]}
            try:
                ask(arm["port"], WARM_UP[i % 2], 8, arm.get("model", ""), arm.get("request"))  # takes the place of the kept state
                answer = ask(arm["port"], prompt["text"], max_tokens, arm.get("model", ""), arm.get("request"))
                entry.update(answer)
                entry["sha256"] = hashlib.sha256((answer["reasoning"] + answer["content"]).encode()).hexdigest()
                if problem := judged(answer, prompt, arm):
                    entry["failure"] = problem
                else:
                    entry["figures"] = figures(answer)
            except Exception as problem:  # a failure is a result, and the other prompts are still asked
                entry["failure"] = f"{type(problem).__name__}: {problem}"
            out["requests"].append(entry)
    except Exception as problem:
        out["failure"] = f"{type(problem).__name__}: {problem}"
    finally:
        if server is not None:
            out["memory"] = server.stop()
    return out


def described(arm):
    known = {k: arm.get(k) for k in ("name", "command", "cwd", "environment", "port", "ready", "model", "request", "settings", "checkpoint", "noPrefixReuse", "revision", "weights", "precision", "driver")}
    # As the process is found: from its working directory when its path is relative, else along PATH.
    name = arm.get("executable") or arm["command"][0]
    executable = Path(arm.get("cwd") or ".") / name if os.sep in name else Path(shutil.which(name, path=arm.get("environment", {}).get("PATH")) or name)
    if not executable.is_file():
        raise SystemExit(f"{arm['name']}: there is no executable {name}")
    known["launchSha256"] = hashlib.sha256(json.dumps([known[k] for k in ("command", "cwd", "environment", "model")], sort_keys=True).encode()).hexdigest()
    known["executableSha256"] = hashlib.sha256(executable.read_bytes()).hexdigest()
    return known


def run(options):
    if not sys.platform.startswith("linux"):
        raise SystemExit("the comparison runs on Linux: memory, clocks and process groups are read there")
    content = WORKLOAD.read_bytes()
    workload, fingerprint = json.loads(content), hashlib.sha256(content).hexdigest()
    arms = [a for a in json.loads(Path(options.arms).read_text(encoding="utf-8"))["arms"] if not options.arm or a["name"] in options.arm]
    prompts = [p for p in workload["prompts"] if not options.prompt or p["name"] in options.prompt]
    if not arms or not prompts:
        raise SystemExit("no arm or no prompt of that name")
    out = Path(options.out)
    document = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    description = [described(a) for a in arms]
    if document is None:
        document = {
            "format": "localmind.engine-pairs", "version": 1, "workloadVersion": workload["version"], "workloadSha256": fingerprint, "workloadPrompts": [p["name"] for p in workload["prompts"]], "prompts": [{k: p[k] for k in ("name", "family", "tokens", "sha256")} for p in prompts],
            "decoding": {"temperature": 0, "maxTokens": workload["decoding"]["maxTokens"]}, "machine": machine(), "arms": description, "settleSeconds": options.settle, "rounds": [],
        }
    elif document["arms"] != description or document["workloadSha256"] != fingerprint or [p["name"] for p in document["prompts"]] != [p["name"] for p in prompts]:
        raise SystemExit(f"{out} was made with other arms, prompts or decoding settings")  # rounds only add to those of the same comparison
    elif document.get("settleSeconds", 0) != options.settle:
        raise SystemExit(f"{out} was made with another --settle")
    elif document["machine"] != machine():
        raise SystemExit(f"{out} was made on another machine, or on this one set otherwise")
    for index in range(len(document["rounds"]), options.pairs):
        order = arms if index % 2 == 0 else arms[::-1]
        runs = []
        for arm in order:
            print(f"round {index + 1}/{options.pairs}: {arm['name']}", file=sys.stderr, flush=True)
            runs.append(round_of(arm, prompts, workload["decoding"]["maxTokens"], out.with_suffix(f".{arm['name']}.log"), options.settle))
        document["rounds"].append({"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": runs})
        # Written after each round: an interruption loses one, and the next call goes on from there.
        partial = out.with_suffix(".partial")
        partial.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        partial.replace(out)


# --- Quality ------------------------------------------------------------------------------------------------------------


def answers(options):
    """Every prompt and question of the workload, asked once of each arm: what an engine says, for a judge."""
    content = WORKLOAD.read_bytes()
    workload = json.loads(content)
    decoding = workload["decoding"]
    arms = [a for a in json.loads(Path(options.arms).read_text(encoding="utf-8"))["arms"] if not options.arm or a["name"] in options.arm]
    if not arms:
        raise SystemExit("no arm of that name")
    asked = [(p["name"], p["text"], decoding["maxTokens"], decoding["reasoningEffort"]) for p in workload["prompts"]]
    asked += [(t["name"], t["question"], decoding["taskTokens"], decoding["taskReasoningEffort"]) for t in workload["tasks"]]
    if options.added:
        kept = extended(workload)[1]
        asked = [a for a in asked if a[0] not in kept]
        earlier = json.loads(Path(options.control).read_text(encoding="utf-8"))
        if earlier["workloadSha256"] != extended(workload)[0]:
            raise SystemExit("the control answers another workload than the one this version extends")
        short = [t["name"] for f in ("french", "prose", "code") for t in [t for t in workload["tasks"] if t["family"] == f and t["name"] in kept][:2]]
        control = [a for a in earlier["answers"] if a["name"] in short and a["arm"] in [x["name"] for x in arms]]
        if not control:
            raise SystemExit("the control has no answer of these arms")
    document = {"format": "localmind.engine-answers", "version": 1, "workloadVersion": workload["version"], "workloadSha256": hashlib.sha256(content).hexdigest(), "arms": [described(a) for a in arms], "answers": control if options.added else []}
    for arm in arms:
        server = Server(arm, Path(options.out).with_suffix(f".{arm['name']}.log"))
        try:
            server.wait()
            for i, (name, text, tokens, effort) in enumerate(asked):
                print(f"{arm['name']}: {name}", file=sys.stderr, flush=True)
                ask(arm["port"], WARM_UP[i % 2], 8, arm.get("model", ""), arm.get("request"))  # as when it is timed: no kept state of the last answer
                given = ask(arm["port"], text, tokens, arm.get("model", ""), arm.get("request"), effort=effort)
                document["answers"].append({"arm": arm["name"], "name": name, **{k: given[k] for k in ("reasoning", "content", "finish", "promptTokens", "generatedTokens")}})
        finally:
            server.stop()
    Path(options.out).write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def identity(arm):
    """What the answers of an arm depend on: a verdict holds for that and nothing else."""
    return {k: arm.get(k) for k in ("name", "executableSha256", "revision", "settings", "checkpoint", "weights", "precision", "request", "launchSha256")}


def extended(workload):
    """The version that a workload extends, as the hash of its file and the names of its texts: written again from this one, so that a text
    that changed since is seen."""
    before = workload.get("extends")
    if not before:
        raise SystemExit("this version of the workload extends none")
    first = {k: v for k, v in workload.items() if k != "extends"}
    first = {**first, "version": before["version"], "tasks": workload["tasks"][:before["tasks"]]}
    if hashlib.sha256((json.dumps(first, ensure_ascii=False, indent=1) + "\n").encode()).hexdigest() != before["sha256"]:
        raise SystemExit(f"the workload no longer holds version {before['version']} as it was")
    return before["sha256"], [x["name"] for x in first["prompts"] + first["tasks"]]


FIGURES = ("tokens", "sameChoice", "regret", "worstRegret", "loss", "promptTokens", "samePrompt", "right")  # of a text that was judged


def with_earlier(judged, earlier, names):
    """What was judged of two arms, and before that of the texts their workload already had. Nothing else may have changed."""
    content, kept = extended(json.loads(WORKLOAD.read_bytes()))
    if earlier.get("answersTo") != content or earlier.get("cancelled"):
        raise SystemExit("the earlier answers are not all those to the version this workload extends")
    for key in REFERENCE_PATH:
        if earlier["judge"]["inUse"].get(key) != judged["judge"]["inUse"].get(key):
            raise SystemExit(f"the earlier judge had another {key}")
    models = [{k: document.get("context", {}).get("model", {}).get(k) for k in ("repository", "revision")} for document in (earlier, judged)]
    if models[0] != models[1] or not all(models[0].values()):
        raise SystemExit("the earlier judge had another model, or does not say which")
    # Nothing in these files tells one build of the judge from another: what the later one says of answers already judged does.
    control = [t for t in judged["texts"] if t["name"] in kept]
    before = {(t["arm"], t["name"]): [t.get(k) for k in FIGURES] for t in earlier["texts"]}
    # Of either engine: the judge is not told whose answer it reads. Of every family: they do not take the same paths of the tokenizer.
    if missing := sorted({n.split("-")[0] for n in kept} - {t["name"].split("-")[0] for t in control if t["arm"] in names}):
        raise SystemExit(f"the later judge read no earlier answer of these engines again in: {', '.join(missing)}")
    if any(before.get((t["arm"], t["name"])) != [t.get(k) for k in FIGURES] for t in control):
        raise SystemExit("the later judge does not give the figures of the earlier one")
    sides = [{a["name"]: identity(a) for a in document["arms"]} for document in (earlier, judged)]
    for name in names:
        if name not in sides[0] or sides[0][name] != sides[1].get(name):
            raise SystemExit(f"{name} is not the same engine in both")
    return {**judged, "texts": [t for t in earlier["texts"] if t["arm"] in names and t["name"] in kept] + [t for t in judged["texts"] if t["name"] not in kept]}


def as_good(judged, reference, candidate):
    """Whether the choices of the candidate are as close to those of the judge as the reference's are. The texts are drawn again, not the
    positions: those of one text go together."""
    arms = {a["name"]: a for a in judged["arms"]}
    if reference not in arms or candidate not in arms:
        raise SystemExit(f"the arms are {', '.join(sorted(arms))}")
    content = WORKLOAD.read_bytes()
    workload = json.loads(content)
    names, asked = [x["name"] for x in workload["prompts"] + workload["tasks"]], hashlib.sha256(content).hexdigest()
    if judged["workload"]["version"] == workload.get("extends", {}).get("version"):  # a verdict on the version before still reads as it was
        asked, names = extended(workload)
    elif judged["workload"]["version"] != workload["version"]:
        asked = None
    sides = [{t["name"]: t for t in judged["texts"] if t["arm"] == arm} for arm in (reference, candidate)]
    both = [n for n in names if all(side.get(n, {}).get("tokens") for side in sides)]
    if not both:
        raise SystemExit("no text was judged for both")
    rate = lambda side, drawn, key: sum(side[n][key] for n in drawn) / sum(side[n]["tokens"] for n in drawn)
    draw = random.Random(1)
    draws = [draw.choices(both, k=len(both)) for _ in range(RESAMPLES)]

    def difference(key):
        values = sorted(rate(sides[1], d, key) - rate(sides[0], d, key) for d in draws)
        return {"reference": rate(sides[0], both, key), "candidate": rate(sides[1], both, key), "difference": rate(sides[1], both, key) - rate(sides[0], both, key),
                "low": values[int(0.025 * (RESAMPLES - 1))], "high": values[int(0.975 * (RESAMPLES - 1))]}

    regret, same = difference("regret"), difference("sameChoice")
    right = [[n for n in both if side[n].get("right")] for side in sides]
    lost = len(set(right[0]) - set(right[1])) - len(set(right[1]) - set(right[0]))
    failures, open_ = [], []
    if regret["difference"] > AS_GOOD["regret"]:
        failures.append("its choices are further from those of the judge")
    elif regret["high"] > AS_GOOD["regret"]:
        open_.append("the interval of the regret goes beyond its margin")
    if -same["difference"] > AS_GOOD["sameChoice"]:
        failures.append("it agrees with the judge less often")
    elif -same["low"] > AS_GOOD["sameChoice"]:
        open_.append("the interval of the agreement goes beyond its margin")
    if lost > AS_GOOD["tasksLost"]:
        failures.append("it answers fewer questions")
    if missing := sorted(set(names) - set(both)):
        open_.append(f"not judged: {', '.join(missing)}")
    if other := sorted({t["name"] for side in sides for t in side.values() if not t["samePrompt"]}):
        open_.append(f"another prompt was read: {', '.join(other)}")
    if judged.get("cancelled"):
        open_.append("the judge was stopped")
    if any(judged["judge"]["inUse"].get(k) != v for k, v in REFERENCE_PATH.items()):  # what it ran with, defaults included
        open_.append("the judge is not the reference path")
    if asked is None or judged.get("answersTo") != asked:
        open_.append("the answers are to another workload")
    arm = arms[candidate]
    judge = {k: judged.get("context", {}).get("model", {}).get(k) for k in ("repository", "revision")}
    if not arm.get("checkpoint") or arm["checkpoint"] != judge:
        open_.append("the judge does not read the weights of the candidate")
    return {"format": "localmind.as-good", "verdict": "fail" if failures else "undecided" if open_ else "pass", "failures": failures, "undecided": open_, "margins": AS_GOOD, "texts": len(both),
            "regret": regret, "sameChoice": same, "questions": {"asked": sum(n in both for n in (t["name"] for t in workload["tasks"])), "reference": len(right[0]), "candidate": len(right[1])},
            "workload": {**judged["workload"], "sha256": judged.get("answersTo")}, "reference": identity(arms[reference]),
            # What a summary checks before it takes this for the clearance of the arm it measured.
            "candidate": identity(arm), "context": {"model": judge}}


# --- Summary ------------------------------------------------------------------------------------------------------------


def cell(document, arm, prompt):
    """The figures of one prompt for one arm, round after round; None where a round has none."""
    found = []
    for one in document["rounds"]:
        requests = [r for run in one["runs"] if run["arm"] == arm for r in run["requests"] if r["prompt"] == prompt]
        found.append(requests[0].get("figures") if requests else None)
    return found


def summarise(document, reference, candidate, quality=None, quality_by=None):
    names = {a["name"] for a in document["arms"]}
    if reference not in names or candidate not in names:
        raise SystemExit(f"the arms are {', '.join(sorted(names))}")
    cells, failures = [], []
    for one, entry in enumerate(document["rounds"]):
        for r in entry["runs"]:
            if r["arm"] in (reference, candidate):
                failures += [{"round": one + 1, "arm": r["arm"], "prompt": q["prompt"] if q else None, "why": why}
                             for q, why in [(None, r.get("failure"))] + [(q, q.get("failure")) for q in r["requests"]] if why]
    for prompt in document["prompts"]:
        sides = cell(document, reference, prompt["name"]), cell(document, candidate, prompt["name"])
        column = lambda side, key: [f and f[key] for f in side]
        median = lambda side, key: statistics.median(v) if (v := [x for x in column(side, key) if x is not None]) else None
        ratio = lambda key: estimate(column(sides[0], key), column(sides[1], key))
        texts = [{r["sha256"] for one in document["rounds"] for run in one["runs"] if run["arm"] == arm for r in run["requests"] if r["prompt"] == prompt["name"] and "sha256" in r} for arm in (reference, candidate)]
        keys = ("promptTokensPerSecond", "tokensPerSecond", "firstTokenSeconds", "gapP50Seconds", "gapP95Seconds", "gapP99Seconds", "piecesPerToken", "burstShare")
        read_rate, rate = median(sides[1], "promptTokensPerSecond"), median(sides[1], "tokensPerSecond")
        cells.append({
            "prompt": prompt["name"], "tokens": prompt["tokens"],
            "reference": {k: median(sides[0], k) for k in keys}, "candidate": {k: median(sides[1], k) for k in keys},
            "ratios": {k: ratio(k) for k in keys if k != "burstShare"},
            "generatedTokens": [sorted({r["generatedTokens"] for one in document["rounds"] for run in one["runs"] if run["arm"] == arm for r in run["requests"] if r["prompt"] == prompt["name"] and "figures" in r}) for arm in (reference, candidate)],
            "sameText": len(texts[0]) == len(texts[1]) == 1 and texts[0] == texts[1], "stable": [len(t) == 1 for t in texts],
            "targets": [{"prompt": p, "generation": g, "promptMet": bool(read_rate and read_rate >= p), "generationMet": bool(rate and rate >= g)} for p, g in TARGETS],
        })
    reasons = []
    for c in cells:
        ratios = c["ratios"]
        for key, what in (("promptTokensPerSecond", "reading"), ("tokensPerSecond", "generation")):
            if ratios[key] is None or ratios[key]["pairs"] < 10:
                reasons.append(f"{c['prompt']}: fewer than ten pairs for {what}")
            elif ratios[key]["low"] <= 1:
                reasons.append(f"{c['prompt']}: the interval of {what} does not exclude 1")
        # The gaps of a drafter come by bursts: they are told, and guard nothing (docs/inference/mesures.md). Pieces of several tokens hide the gaps: that is no pass.
        sides = (c["reference"], c["candidate"])
        if not all(side["piecesPerToken"] and side["piecesPerToken"] > 0.9 and side["burstShare"] is not None for side in sides):
            reasons.append(f"{c['prompt']}: the gaps between tokens cannot be told from the pieces received")
        each = all(side["burstShare"] is not None and side["burstShare"] < 0.1 for side in sides)
        for key in ("firstTokenSeconds", "gapP95Seconds") if each else ("firstTokenSeconds",):
            if ratios[key] is None:
                reasons.append(f"{c['prompt']}: {key} has no ratio")
            elif ratios[key]["ratio"] > 1.05:
                reasons.append(f"{c['prompt']}: {key} is more than 5 % above the reference")
        if len({tuple(g) for g in c["generatedTokens"]}) != 1 or len(c["generatedTokens"][0]) != 1:
            reasons.append(f"{c['prompt']}: the answers do not all have the same number of tokens")
    arm = next(a for a in document["arms"] if a["name"] == candidate)
    if not (quality and quality.get("verdict") == "pass"):
        reasons.append("no quality clearance")
    elif not (quality_by := quality_by or quality["candidate"].get("executableSha256")) or quality_by != arm.get("executableSha256"):
        reasons.append("the quality clearance is not known to come from the executable that was measured")
    elif arm.get("settings") is None or quality["candidate"]["settings"] != arm["settings"] or quality["workload"]["version"] != document["workloadVersion"]:
        reasons.append("the quality clearance is that of other settings, or of another workload")
    elif quality.get("format") == "localmind.as-good" and quality["workload"].get("sha256") != document["workloadSha256"]:
        reasons.append("the quality clearance is that of another workload")
    # As good as another engine says nothing beside the one measured here.
    elif quality.get("format") == "localmind.as-good" and quality["reference"] != identity(next(a for a in document["arms"] if a["name"] == reference)):
        reasons.append("the quality clearance is against another reference")
    elif quality.get("format") == "localmind.as-good" and quality["candidate"] != identity(arm):
        reasons.append("the quality clearance is that of another candidate")
    elif not arm.get("checkpoint") or {k: quality.get("context", {}).get("model", {}).get(k) for k in ("repository", "revision")} != arm["checkpoint"]:
        reasons.append("the quality clearance is that of other weights")
    if missing := sorted(set(document["workloadPrompts"]) - {p["name"] for p in document["prompts"]}):
        reasons.append(f"not measured: {', '.join(missing)}")
    if failures:
        reasons.append("some requests failed")
    memory = {arm: {"peakRamBytes": max((r["memory"]["peakRamBytes"] for one in document["rounds"] for r in one["runs"] if r["arm"] == arm and "memory" in r), default=0),
                    "peakVramBytes": max((max(r["memory"]["peakVramBytes"], default=0) for one in document["rounds"] for r in one["runs"] if r["arm"] == arm and "memory" in r), default=0),
                    "tellsReuse": all(q["cachedTokens"] is not None for one in document["rounds"] for r in one["runs"] if r["arm"] == arm for q in r["requests"] if "cachedTokens" in q),
                    "loadSeconds": statistics.median(loads) if (loads := [r["cold"]["loadSeconds"] for one in document["rounds"] for r in one["runs"] if r["arm"] == arm and "cold" in r]) else None}
              for arm in (reference, candidate)}
    return {"reference": reference, "candidate": candidate, "cells": cells, "memory": memory, "failures": failures,
            # Two texts are not the same work: such a win stands apart from that of a path which changes no token.
            "settleSeconds": document.get("settleSeconds", 0),
            "sameAnswers": all(c["sameText"] for c in cells), "win": not reasons, "reasons": reasons}


def table(summary):
    def shown(e):
        return "—" if e is None else f"{e['ratio']:.2f} [{e['low']:.2f} ; {e['high']:.2f}]"

    def value(x, scale=1, digits=1):
        return "—" if x is None else f"{x * scale:.{digits}f}"

    lines = [f"| Prompt | Lecture (jetons/s) : {summary['reference']} → {summary['candidate']} | Rapport | Génération (jetons/s) | Rapport | Premier jeton (s) | Écarts p50 / p95 / p99 (ms) | Même texte |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for c in summary["cells"]:
        a, b, r = c["reference"], c["candidate"], c["ratios"]
        gaps = lambda f: " / ".join(value(f[k], 1000) for k in ("gapP50Seconds", "gapP95Seconds", "gapP99Seconds"))
        lines.append(f"| {c['prompt']} | {value(a['promptTokensPerSecond'])} → {value(b['promptTokensPerSecond'])} | {shown(r['promptTokensPerSecond'])} | {value(a['tokensPerSecond'])} → {value(b['tokensPerSecond'])} "
                     f"| {shown(r['tokensPerSecond'])} | {value(a['firstTokenSeconds'], digits=2)} → {value(b['firstTokenSeconds'], digits=2)} | {gaps(a)} → {gaps(b)} | {'oui' if c['sameText'] else 'non'} |")
    if summary.get("settleSeconds"):
        lines += ["", f"Chaque serveur a été laissé en repos {summary['settleSeconds']:g} s avant les mesures."]
    met = lambda yes: "atteinte" if yes else "non atteinte"
    lines += ["", f"Cibles absolues, pour {summary['candidate']} :", ""]
    for c in summary["cells"]:
        lines.append(f"- {c['prompt']} : " + " ; ".join(f"lecture {t['prompt']} {met(t['promptMet'])}, génération {t['generation']} {met(t['generationMet'])}" for t in c["targets"]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("run")
    measure.add_argument("arms")
    measure.add_argument("--out", required=True)
    measure.add_argument("--pairs", type=int, default=10)
    measure.add_argument("--settle", type=float, default=0, help="seconds every server is left alone before what is timed")
    measure.add_argument("--arm", action="append")
    measure.add_argument("--prompt", action="append")
    told = commands.add_parser("summary")
    told.add_argument("raw")
    told.add_argument("--reference", required=True)
    told.add_argument("--candidate", required=True)
    told.add_argument("--quality", help="what localmind --quality printed for the candidate")
    told.add_argument("--quality-by", help="the executable that printed it, which has to be the one measured")
    told.add_argument("--json", action="store_true")
    asked = commands.add_parser("answers")
    asked.add_argument("arms")
    asked.add_argument("--out", required=True)
    asked.add_argument("--arm", action="append")
    asked.add_argument("--added", action="store_true", help="only the texts that the version before did not have")
    asked.add_argument("--control", help="with --added: the answers to the version before, some of which the judge reads again")
    good = commands.add_parser("quality")
    good.add_argument("judged")
    good.add_argument("--reference", required=True)
    good.add_argument("--candidate", required=True)
    good.add_argument("--earlier", help="what was judged of the same engines on the version that the workload extends")
    options = parser.parse_args()
    if options.command == "answers":
        if options.added != bool(options.control):
            raise SystemExit("--added and --control go together")
        return answers(options)
    if options.command == "quality":
        judged = json.loads(Path(options.judged).read_text(encoding="utf-8"))
        if options.earlier:
            judged = with_earlier(judged, json.loads(Path(options.earlier).read_text(encoding="utf-8")), (options.reference, options.candidate))
        verdict = as_good(judged, options.reference, options.candidate)
        print(json.dumps(verdict, ensure_ascii=False, indent=1))
        return 0 if verdict["verdict"] == "pass" else 1
    if options.command == "run":
        return run(options)
    quality = json.loads(Path(options.quality).read_text(encoding="utf-8")) if options.quality else None
    summary = summarise(json.loads(Path(options.raw).read_text(encoding="utf-8")), options.reference, options.candidate, quality, hashlib.sha256(Path(options.quality_by).read_bytes()).hexdigest() if options.quality_by else None)
    print(json.dumps(summary, ensure_ascii=False, indent=1) if options.json else table(summary) + "\n\n" + (("win, the answers being the same" if summary["sameAnswers"] else "win, with other answers") if summary["win"] else "no win: " + "; ".join(summary["reasons"])))


if __name__ == "__main__":
    sys.exit(main())
