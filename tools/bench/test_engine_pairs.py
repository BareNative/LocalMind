#!/usr/bin/env python3
# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
# Created: 2026-12-26
#
# LocalMind — tools
# Role: Tests of the comparison between servers, with servers made up here: no model and no card.
# Thread: main thread, and the processes of the made-up servers | Alloc: heap
# LLM: Run it with python3 tools/bench/test_engine_pairs.py; the CI does. The speeds of the made-up servers are far apart, so that a busy machine does not change the verdict
import json
import socket
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_pairs as pairs  # noqa: E402

SERVER = '''
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port, gap, cached = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
tokens = {p["text"]: p["tokens"] for p in json.load(open(sys.argv[4], encoding="utf-8"))["prompts"]}
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"loaded": true}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200); self.end_headers()
        def send(event): self.wfile.write(b"data: " + json.dumps(event).encode() + b"\\n\\n"); self.wfile.flush()
        for i in range(5):
            time.sleep(gap)
            send({"choices": [{"delta": {"reasoning_content" if i < 2 else "content": str(i)}}]})
        if len(sys.argv) < 7: send({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        send({"choices": [], "usage": {"prompt_tokens": tokens.get(body["messages"][0]["content"], 9), "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": cached} if cached >= 0 else None}})
        self.wfile.write(b"data: [DONE]\\n\\n"); self.wfile.flush()
        time.sleep(float(sys.argv[5]))  # the connection stays open
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


CHECKPOINT = {"repository": "owner/name", "revision": "1"}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def arm(directory, name, gap, cached=0):
    script = Path(directory) / "server.py"
    script.write_text(SERVER)
    port = free_port()
    return {"name": name, "command": [sys.executable, str(script), str(port), str(gap), str(cached), str(pairs.WORKLOAD), "0.05"], "port": port, "ready": ["/health", "loaded"], "settings": {"arm": name}, "checkpoint": CHECKPOINT}


def clearance(name):
    return {"verdict": "pass", "context": {"model": {**CHECKPOINT, "bytes": 1}}, "candidate": {"settings": {"arm": name}}, "workload": {"version": json.loads(pairs.WORKLOAD.read_text(encoding="utf-8"))["version"]}}


class Comparison(unittest.TestCase):
    def measured(self, arms, count, prompts=("french-short",)):
        with tempfile.TemporaryDirectory() as directory:
            file, out = Path(directory) / "arms.json", Path(directory) / "raw.json"
            made = [arm(directory, *a) for a in arms]
            file.write_text(json.dumps({"arms": made}))
            for total in (1, count):  # the second call goes on from the first
                pairs.run(types.SimpleNamespace(arms=str(file), arm=None, prompt=list(prompts), out=str(out), pairs=total, settle=0))
            return json.loads(out.read_text())

    def test_a_faster_server_wins_with_its_quality_clearance_only(self):
        raw = self.measured([("slow", 0.02), ("fast", 0.002)], 10)
        self.assertEqual([r["arm"] for r in raw["rounds"][0]["runs"]], ["slow", "fast"])
        self.assertEqual([r["arm"] for r in raw["rounds"][1]["runs"]], ["fast", "slow"])
        by = raw["arms"][1]["executableSha256"]
        self.assertIn("not measured", pairs.summarise(raw, "slow", "fast", clearance("fast"), by)["reasons"][-1])
        raw["workloadPrompts"] = ["french-short"]
        summary = pairs.summarise(raw, "slow", "fast", clearance("fast"), by)
        self.assertTrue(summary["win"], summary["reasons"])
        self.assertTrue(summary["cells"][0]["sameText"])
        self.assertFalse(pairs.summarise(raw, "slow", "fast")["win"])
        self.assertFalse(pairs.summarise(raw, "fast", "slow", clearance("slow"), by)["win"])
        self.assertIn("other settings", pairs.summarise(raw, "slow", "fast", clearance("slow"), by)["reasons"][-1])
        self.assertIn("french-short", pairs.table(summary))
        self.assertIn("génération 60 atteinte", pairs.table(summary))
        self.assertIn("other weights", pairs.summarise(raw, "slow", "fast", {**clearance("fast"), "context": {}}, by)["reasons"][-1])
        for other in (None, "0" * 64):
            self.assertIn("executable", pairs.summarise(raw, "slow", "fast", clearance("fast"), other)["reasons"][-1])
        # A verdict of "as good as" clears against the engine it was given for, and no other.
        good = {**clearance("fast"), "format": "localmind.as-good", "reference": pairs.identity(raw["arms"][0]), "candidate": pairs.identity(raw["arms"][1])}
        good["workload"] = {**good["workload"], "sha256": raw["workloadSha256"]}
        self.assertTrue(pairs.summarise(raw, "slow", "fast", good)["win"])
        for other in (pairs.identity(raw["arms"][1]), {**good["reference"], "executableSha256": "0"}, {**good["reference"], "weights": "another conversion"}, {**good["reference"], "launchSha256": "0"}):
            self.assertIn("another reference", pairs.summarise(raw, "slow", "fast", {**good, "reference": other})["reasons"][-1])
        self.assertIn("another workload", pairs.summarise(raw, "slow", "fast", {**good, "workload": {**good["workload"], "sha256": "0"}})["reasons"][-1])
        self.assertIn("another candidate", pairs.summarise(raw, "slow", "fast", {**good, "candidate": {**good["candidate"], "revision": "other"}})["reasons"][-1])
        for one in raw["rounds"]:
            for run in one["runs"]:
                for request in run["requests"]:
                    request["figures"]["piecesPerToken"] = 0.5
        self.assertIn("cannot be told", pairs.summarise(raw, "slow", "fast", clearance("fast"), by)["reasons"][-1])

    def test_a_request_that_reused_a_prefix_is_a_failure(self):
        raw = self.measured([("a", 0.001), ("b", 0.001, 7)], 1)
        summary = pairs.summarise(raw, "a", "b", clearance("b"))
        self.assertFalse(summary["win"])
        self.assertIn("kept prefix", summary["failures"][0]["why"])

    def test_a_server_that_does_not_tell_what_it_kept_is_a_failure_unless_the_arm_says_why(self):
        answer = {"promptTokens": 9, "cachedTokens": None, "arrivals": [1, 2], "generatedTokens": 2}
        self.assertIn("does not tell", pairs.judged(answer, {"tokens": 9}, {}))
        self.assertIsNone(pairs.judged(answer, {"tokens": 9}, {"noPrefixReuse": "it keeps none"}))
        self.assertIn("pieces", pairs.judged({**answer, "cachedTokens": 0, "generatedTokens": 40}, {"tokens": 9}, {}))

    def test_rounds_are_only_added_to_the_same_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            file, out, made = Path(directory) / "arms.json", Path(directory) / "raw.json", arm(directory, "a", 0.001)
            options = types.SimpleNamespace(arms=str(file), arm=None, prompt=["french-short"], out=str(out), pairs=1, settle=0)
            for request in ({}, {"cache_prompt": False}):
                file.write_text(json.dumps({"arms": [{**made, "request": request}]}))
                if request:
                    self.assertRaises(SystemExit, pairs.run, options)
                else:
                    pairs.run(options)
                    options.settle = 1   # what the servers did before a timed request is part of the comparison
                    self.assertRaises(SystemExit, pairs.run, options)
                    options.settle = 0
                    self.assertEqual(json.loads(out.read_text())["settleSeconds"], 0)

    def test_an_answer_cut_before_its_end_is_no_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            made = arm(directory, "cut", 0.001)
            made["command"].append("cut")
            prompt = json.loads(pairs.WORKLOAD.read_text(encoding="utf-8"))["prompts"][0]
            self.assertIn("cut before its end", pairs.round_of(made, [prompt], 8, Path(directory) / "log")["failure"])

    def test_the_executable_is_the_one_that_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "bin").mkdir()
            (Path(directory) / "bin/server").write_text("one")
            told = pairs.described({"name": "a", "command": ["bin/server"], "cwd": directory})
            self.assertEqual(told["executableSha256"], pairs.hashlib.sha256(b"one").hexdigest())
            self.assertRaises(SystemExit, pairs.described, {"name": "a", "command": ["bin/nothing"], "cwd": directory})

    def test_a_port_that_is_taken_is_refused_even_by_a_server_that_is_not_ready(self):
        with tempfile.TemporaryDirectory() as directory, socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            made = {**arm(directory, "a", 0.001), "port": taken.getsockname()[1]}
            self.assertIn("already listens", pairs.round_of(made, [], 8, Path(directory) / "log")["failure"])

    def test_an_arm_does_not_choose_the_decoding(self):
        for chosen in ({"temperature": 1}, {"max_completion_tokens": 9}, {"messages": []}, {"stop": ["."]}):
            self.assertRaisesRegex(RuntimeError, "the workload does", pairs.ask, 1, "text", 8, "", chosen)

    def judged(self, regret=0.02, same=0.95, **changed):
        workload = json.loads(pairs.WORKLOAD.read_text(encoding="utf-8"))
        texts = []
        for name, r, s in (("other", 0.02, 0.95), ("mine", regret, same)):
            for i, text in enumerate(workload["prompts"] + workload["tasks"]):
                wobble = 1 + (i % 5 - 2) / 100
                texts.append({"arm": name, "name": text["name"], "tokens": 1000, "regret": 1000 * r * wobble, "sameChoice": 1000 * s, "samePrompt": True, "right": "question" in text})
        arms = [{"name": n, "settings": {"arm": n}, "checkpoint": CHECKPOINT, "executableSha256": n} for n in ("other", "mine")]
        return {"arms": arms, "texts": texts, "cancelled": False, "judge": {"inUse": pairs.REFERENCE_PATH}, "workload": {"version": workload["version"]},
                "answersTo": pairs.hashlib.sha256(pairs.WORKLOAD.read_bytes()).hexdigest(), "context": {"model": {**CHECKPOINT, "bytes": 1}}, **changed}

    def test_an_engine_is_as_good_as_another_within_the_margins_only(self):
        told = lambda *a, **k: pairs.as_good(self.judged(*a, **k), "other", "mine")
        self.assertEqual(told()["verdict"], "pass")
        self.assertEqual(told(0.001, 0.999)["verdict"], "pass")  # better is as good
        self.assertIn("further", told(0.03)["failures"][0])
        self.assertIn("less often", told(0.02, 0.93)["failures"][0])
        self.assertEqual(told(cancelled=True)["verdict"], "undecided")
        for other in ({"device": 0}, {"integerExperts": True}, {"fp8Emulation": False}):
            self.assertIn("reference path", told(judge={"inUse": {**pairs.REFERENCE_PATH, **other}})["undecided"][0])
        self.assertIn("another workload", told(answersTo="0")["undecided"][0])
        self.assertIn("weights of the candidate", told(context={"model": {**CHECKPOINT, "revision": "2"}})["undecided"][0])
        part = self.judged()
        part["texts"].pop()
        self.assertIn("not judged", pairs.as_good(part, "other", "mine")["undecided"][0])
        # One text far off: the difference is small, and nothing says it is not chance.
        odd = self.judged()
        odd["texts"][-1]["regret"] += 1000 * 0.05
        self.assertIn("interval", pairs.as_good(odd, "other", "mine")["undecided"][0])
        wrong = self.judged()
        for text in wrong["texts"][-2:]:
            text["right"] = False
        self.assertIn("fewer questions", pairs.as_good(wrong, "other", "mine")["failures"][0])

    def test_the_published_figures_give_the_published_verdicts(self):
        judged = json.loads((pairs.ROOT / "docs/inference/donnees/justesse-2026-12-27.json").read_text(encoding="utf-8"))
        self.assertEqual([pairs.as_good(judged, "strata", c)["verdict"] for c in ("vulkan", "hip")], ["pass", "undecided"])
        judged = json.loads((pairs.ROOT / "docs/inference/donnees/justesse-2026-12-28.json").read_text(encoding="utf-8"))
        self.assertEqual(pairs.as_good(judged, "strata", "vulkan")["verdict"], "undecided")
        judged = json.loads((pairs.ROOT / "docs/inference/donnees/justesse-2026-12-28-60-textes.json").read_text(encoding="utf-8"))
        self.assertEqual(pairs.as_good(judged, "strata", "vulkan")["verdict"], "pass")

    def test_what_was_judged_before_the_workload_grew_still_counts(self):
        content, kept = pairs.extended(json.loads(pairs.WORKLOAD.read_text(encoding="utf-8")))
        self.assertEqual(len(kept), 30)
        whole = self.judged()
        part = lambda document, first: {**document, "texts": [t for t in document["texts"] if (t["name"] in kept) == first]}
        earlier, later = {**part(whole, True), "answersTo": content, "workload": {"version": 1}}, part(whole, False)
        control = [t for t in whole["texts"] if t["name"] in ("french-1", "prose-9", "code-17")]
        later["texts"] = control + later["texts"]
        both = pairs.with_earlier(later, earlier, ("other", "mine"))
        self.assertEqual(pairs.as_good(both, "other", "mine")["texts"], 60)
        self.assertEqual(len(both["texts"]), 120)  # what was read again counts once
        self.assertEqual(pairs.as_good(both, "other", "mine")["verdict"], "pass")
        self.assertIn("not judged", pairs.as_good(later, "other", "mine")["undecided"][0])
        other = [{**a, "executableSha256": "another"} for a in earlier["arms"]]
        for wrong, why in (({"arms": other}, "not the same engine"), ({"answersTo": "0"}, "extends"), ({"cancelled": True}, "extends"), ({"judge": {"inUse": {**pairs.REFERENCE_PATH, "device": "gpu"}}}, "another device"),
                           ({"context": {"model": {**CHECKPOINT, "revision": "2"}}}, "another model"), ({"context": {}}, "another model")):
            self.assertRaisesRegex(SystemExit, why, pairs.with_earlier, later, {**earlier, **wrong}, ("other", "mine"))
        new = later["texts"][len(control):]
        for few, why in (([], "code, french, prose"), ([t for t in control if t["name"] != "prose-9"], "in: prose"), ([{**t, "arm": "third"} for t in control], "code, french, prose")):
            third = {**earlier, "texts": earlier["texts"] + [{**t, "arm": "third"} for t in control]}
            self.assertRaisesRegex(SystemExit, why, pairs.with_earlier, {**later, "texts": few + new}, third, ("other", "mine"))
        for wrong in ({"regret": control[0]["regret"] + 1e-9}, {"right": not control[0]["right"]}):
            self.assertRaisesRegex(SystemExit, "does not give", pairs.with_earlier, {**later, "texts": [{**control[0], **wrong}, *control[1:], *new]}, earlier, ("other", "mine"))

    def test_only_the_added_questions_are_asked_and_a_control_goes_with_them(self):
        content, kept = pairs.extended(json.loads(pairs.WORKLOAD.read_text(encoding="utf-8")))
        with tempfile.TemporaryDirectory() as directory:
            file, out, before = (Path(directory) / f for f in ("arms.json", "answers.json", "before.json"))
            file.write_text(json.dumps({"arms": [arm(directory, "a", 0.0001)]}))
            earlier = {"workloadSha256": content, "answers": [{"arm": "a", "name": n, "content": "before"} for n in kept]}
            before.write_text(json.dumps(earlier))
            options = types.SimpleNamespace(arms=str(file), arm=None, out=str(out), added=True, control=str(before))
            pairs.answers(options)
            told = json.loads(out.read_text())["answers"]
            self.assertEqual(sorted(a["name"] for a in told if a["name"] in kept), ["code-17", "code-18", "french-1", "french-2", "prose-10", "prose-9"])
            self.assertEqual(len([a for a in told if a["name"] not in kept]), 30)
            before.write_text(json.dumps({**earlier, "workloadSha256": "0"}))
            self.assertRaisesRegex(SystemExit, "another workload", pairs.answers, options)

    def test_every_prompt_and_question_is_asked_for_the_judge(self):
        with tempfile.TemporaryDirectory() as directory:
            file, out = Path(directory) / "arms.json", Path(directory) / "answers.json"
            file.write_text(json.dumps({"arms": [arm(directory, "a", 0.0001)]}))
            pairs.answers(types.SimpleNamespace(arms=str(file), arm=None, out=str(out), added=False))
            told = json.loads(out.read_text())
            self.assertEqual(len(told["answers"]), 60)
            self.assertEqual({k: told["answers"][0][k] for k in ("arm", "reasoning", "content", "finish")}, {"arm": "a", "reasoning": "01", "content": "234", "finish": "stop"})

    def test_the_first_token_belongs_to_the_reading(self):
        told = pairs.figures({"arrivals": [2.0, 2.1, 2.2, 2.5], "ended": 2.6, "promptTokens": 100, "generatedTokens": 4})
        self.assertAlmostEqual(told["promptTokensPerSecond"], 50)
        self.assertAlmostEqual(told["tokensPerSecond"], 5)
        self.assertAlmostEqual(told["gapP50Seconds"], 0.1)
        self.assertEqual(told["burstShare"], 0)
        self.assertAlmostEqual(pairs.figures({"arrivals": [2.0, 2.0001, 2.0002, 2.5], "ended": 2.5, "promptTokens": 9, "generatedTokens": 4})["burstShare"], 2 / 3)

    def test_a_server_that_does_not_start_is_told(self):
        log = Path(tempfile.mkdtemp()) / "log"
        told = pairs.round_of({"name": "none", "command": [sys.executable, "-c", "raise SystemExit(3)"], "port": free_port()}, [], 8, log)
        self.assertIn("status 3", told["failure"])

    def test_the_interval_holds_the_median(self):
        told = pairs.estimate([1.0] * 10, [1.1, 1.2, 1.3, 1.2, 1.1, 1.2, 1.4, 1.2, 1.1, 1.3])
        self.assertLessEqual(told["low"], told["ratio"])
        self.assertLessEqual(told["ratio"], told["high"])
        self.assertEqual(told["pairs"], 10)
        self.assertIsNone(pairs.estimate([None], [1.0]))


if __name__ == "__main__":
    unittest.main()
