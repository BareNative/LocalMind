#!/usr/bin/env python3
# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
# Created: 2026-12-26
#
# LocalMind — tools
# Role: The frozen workload of the quality gates and of the comparisons between engines: prompts of an exact length, what follows them in their source, and questions with one right answer.
# Thread: single process | Alloc: heap
# LLM: tests/data/quality/workload.json is frozen: a change of a text, a margin or a decoding setting is a new `version`, never an edit under results already published (docs/inference/qualite.md)
"""The frozen workload of the quality gates (tests/data/quality/workload.json).

    pip install "mistral-common==1.13.1"
    python3 tools/gen_quality_workload.py path/to/tekken.json

The texts are those of this repository at a fixed revision, written after the model was trained: its decision records (French), its
commit messages (English prose) and its sources (code). They are read with git, so the output only depends on the revision, the
tokenizer and this script; `--check` compares without writing.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from mistral_common import __version__ as mistral_common_version
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests/data/quality/workload.json"
SHORT, LONG = 2077, 11439  # tokens of a whole prompt, chat format included
CONTINUATION = 128  # tokens of the source that follow a prompt
# What an answer without reasoning starts with: a text forced right after the prompt, where the model expects to reason, says more
# about that surprise than about the arithmetic.
LEAD = ["[THINK]", "[/THINK]"]

INSTRUCTIONS = {
    "french": "Voici un extrait d'un document technique. Continue-le dans le même style, sans rien ajouter d'autre.\n\n",
    "prose": "Here is an excerpt from the history of a project. Continue it in the same style, and add nothing else.\n\n",
    "code": "Here is an excerpt from a C++ source file. Continue it in the same style, and add nothing else.\n\n",
}

# What a later version keeps of the one before: its texts and what they are asked, so that what was judged of them still holds.
EXTENDS = {"version": 1, "tasks": 24, "sha256": "5a1517bd914e90e0f0a8a740a7744ddbd76e1aca654e215f1e936cec7081335c"}

# One right answer each, asked for on the last line. None is taken from a public benchmark.
TASKS = [
    ("french", "Dans la phrase « Les lettres que Camille a écrites sont arrivées hier », quel est l'infinitif du verbe conjugué au passé composé avec l'auxiliaire avoir ?", ["écrire"]),
    ("french", "Un train part de Nantes à 9 h 47 et arrive à Lyon à 14 h 12. Combien de minutes dure le trajet ?", ["265"]),
    ("french", "Range ces mots dans l'ordre alphabétique et donne le troisième : tamis, tabouret, tambour, taille, tableau.", ["taille"]),
    ("french", "Le prix d'un manteau de 240 euros baisse de 15 %, puis le nouveau prix augmente de 10 %. Quel est le prix final en euros ?", ["224,4", "224.4", "224,40", "224.40"]),
    ("french", "Dans une boîte il y a 7 billes rouges, 5 bleues et 4 vertes. Combien faut-il en tirer au minimum, sans regarder, pour être sûr d'en avoir deux de la même couleur ?", ["4", "quatre"]),
    ("french", "Quel est le pluriel de « un chou-fleur bleu foncé » ? Commence par « des ».", ["des choux-fleurs bleu foncé"]),
    ("french", "Jeanne est plus âgée que Paul. Paul est plus âgé que Rémi. Lucie est plus jeune que Rémi. Qui est la personne la plus jeune ?", ["lucie"]),
    ("french", "Combien de fois la lettre « e », sans accent, apparaît-elle dans le mot « nettement » ?", ["3", "trois"]),
    ("prose", "A recipe for 6 people needs 450 g of flour. How many grams are needed for 10 people?", ["750"]),
    ("prose", "Mara put the key in the blue box. Tom moved it to the red box while Mara was out. Mara comes back. In which box will she look first?", ["blue", "the blue box", "blue box"]),
    ("prose", "A meeting starts on Thursday 28 February 2030. On which day of the week is 3 March 2030?", ["sunday"]),
    ("prose", "What is the past participle of the verb 'to forsake'?", ["forsaken"]),
    ("prose", "A tank loses a third of its water each day. It holds 81 litres on Monday morning. How many litres does it hold on Thursday morning?", ["24"]),
    ("prose", "All the glims are tarns. No tarn is a vosk. Can a glim be a vosk? Answer yes or no.", ["no"]),
    ("prose", "Which word is the odd one out: violin, cello, harp, trumpet, viola?", ["trumpet"]),
    ("prose", "A shop opens at 08:30 and closes at 17:15, with a break of 45 minutes. How many hours is it open, as a decimal number?", ["8", "8.0"]),
    ("code", "What does this Python program print?\n\nx = [3, 1, 4, 1, 5, 9, 2, 6]\nprint(sum(v for i, v in enumerate(x) if i % 3 == 1))", ["12"]),
    ("code", "What does this C++ expression give, with 32-bit unsigned arithmetic? (0xF0u >> 3) ^ 0x11u, in decimal", ["15"]),
    ("code", "What does this Python program print?\n\ndef f(n):\n    return n if n < 2 else f(n - 1) + 2 * f(n - 2)\nprint(f(7))", ["43"]),
    ("code", "What does this JavaScript expression give? [10, 9, 1].sort().join('-')", ["1-10-9"]),
    ("code", "How many times does the body of this C loop run?\n\nfor (int i = 1; i < 200; i *= 3) { work(); }", ["5"]),
    ("code", "What does this Python program print?\n\ns = 'interlacing'\nprint(s[2:9:3])", ["tli"]),
    ("code", "In C++, std::vector<int> v{1, 2, 3, 4}; std::rotate(v.begin(), v.begin() + 1, v.end()); What is v[3]?", ["1"]),
    ("code", "What does this SQL query return on a table t whose column a holds 1, NULL, 3, NULL, 5? SELECT COUNT(a) FROM t;", ["3"]),
    # Version 2, written before any engine was asked them (docs/adr/0130): those above, and what they are asked, do not change.
    ("french", "Un cycliste parcourt 36 km en 1 h 30. Quelle est sa vitesse moyenne en km/h ? Donne le nombre seul.", ["24"]),
    ("french", "Quel est le féminin de l'adjectif « malin » ?", ["maligne"]),
    ("french", "Conjugue « résoudre » à la troisième personne du pluriel du présent de l'indicatif. Donne le verbe seul, sans pronom.", ["résolvent"]),
    ("french", "Nous sommes un mardi. Quel jour de la semaine serons-nous dans 100 jours ?", ["jeudi"]),
    ("french", "Dans une classe de 28 élèves, les trois quarts font du sport, et un tiers de ceux-là font du judo. Combien d'élèves font du judo ? Donne le nombre seul.", ["7", "sept"]),
    ("french", "Quel mot est l'intrus : chêne, hêtre, bouleau, tulipe, érable ?", ["tulipe"]),
    ("french", "Un rectangle a un périmètre de 50 cm et une longueur de 16 cm. Quelle est son aire en cm² ? Donne le nombre seul.", ["144"]),
    ("french", "Quelle heure est-il 200 minutes après 22 h 15 ? Écris l'heure comme dans « 7 h 05 ».", ["1 h 35", "1h35", "01 h 35", "01h35"]),
    ("french", "Tous les membres de la chorale portent une écharpe. Nadia porte une écharpe. Peut-on en déduire que Nadia est membre de la chorale ? Réponds par oui ou non.", ["non"]),
    ("french", "Écris en chiffres, sans espace : quatre mille quatre-vingt-dix-sept.", ["4097"]),
    ("prose", "The sum of three consecutive whole numbers is 111. What is the largest of them?", ["38"]),
    ("prose", "What is the plural of the noun 'criterion'?", ["criteria"]),
    ("prose", "A car uses 6.5 litres of fuel per 100 km. How many litres does it use for 320 km?", ["20.8"]),
    ("prose", "It is 15:40 in a city that is 7 hours ahead of New York. What time is it in New York, on a 24-hour clock?", ["08:40", "8:40"]),
    ("prose", "Ann finished the race before Bob. Bob finished before Dev. Dev finished before Cara. Who finished last?", ["cara"]),
    ("prose", "How many edges does a triangular prism have?", ["9", "nine"]),
    ("prose", "Which number comes next: 2, 6, 12, 20, 30?", ["42"]),
    ("prose", "A shirt costs 36 dollars after a discount of 25%. What was its price in dollars before the discount? Give the number alone.", ["48"]),
    ("prose", "Write the word 'drawer' backwards.", ["reward"]),
    ("prose", "A box holds 12 eggs. How many boxes are needed to pack 150 eggs? Give the number alone.", ["13"]),
    ("code", "What does this Python program print?\n\nd = {}\nfor w in 'a b a c b a'.split():\n    d[w] = d.get(w, 0) + 1\nprint(max(d, key=d.get), d['b'])", ["a 2"]),
    ("code", "What does this Python program print?\n\nprint(-7 // 2, -7 % 2)", ["-4 1"]),
    ("code", "In C++, what is the value of d after these lines, as a whole number?\n\nint a = 7, b = 2;\ndouble d = a / b;", ["3", "3.0"]),
    ("code", "What does this JavaScript expression give? [1, 2, 3, 4].reduce((a, b) => a * b) - '5'", ["19"]),
    ("code", "What does this Python program print?\n\nprint(len([x for x in range(20) if x % 4 == 3]))", ["5"]),
    ("code", "What does this SQL query return on a table t whose column a holds 4, 8, 15, 16, 23, 42? SELECT COUNT(*) FROM t WHERE a > (SELECT AVG(a) FROM t);", ["2"]),
    ("code", "What does this shell command print? echo 'one two three four' | cut -d' ' -f2-3", ["two three"]),
    ("code", "Write the hexadecimal number 0x2A in binary, without a prefix or leading zeros.", ["101010"]),
    ("code", "In Rust, let v: Vec<i32> = (1..=5).filter(|n| n % 2 == 1).map(|n| n * n).collect(); What is the sum of the elements of v?", ["35"]),
    ("code", "What does this Python program print?\n\ndef g(s):\n    return s if len(s) < 2 else g(s[1:]) + s[0]\nprint(g('strand'))", ["dnarts"]),
]
ASK = {
    "french": "\n\nTermine par une dernière ligne de la forme « Réponse : … », avec la réponse seule.",
    "prose": "\n\nEnd with a last line of the form 'Answer: …', with the answer alone.",
    "code": "\n\nEnd with a last line of the form 'Answer: …', with the answer alone.",
}

# Declared before any trial (docs/inference/qualite.md). Divergences are Kullback-Leibler, in nats per position.
MARGINS = {
    "meanDivergence": 0.01,
    "p99Divergence": 0.2,
    "sameChoice": 0.97,
    "lossIncrease": 0.01,
    "drift": 0.01,
    "tasksLost": 1,
}


def git(*arguments):
    return subprocess.run(["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def sources(revision):
    """For each family, two disjoint texts: that of the short prompt, and that of the long one."""
    records = [f for f in git("ls-tree", "-r", "--name-only", revision, "docs/adr").splitlines() if re.search(r"/\d{4}-", f) and "0000-" not in f]
    french = lambda numbers: "\n\n".join(git("show", f"{revision}:{f}").strip() for f in records if int(Path(f).name[:4]) in numbers)
    log = git("log", "--no-merges", "--reverse", "--format=%s%n%n%b%x00", revision).split("\0")
    messages = [m.strip() for m in log if len(m.strip()) > 200]
    code = lambda *files: "\n".join(git("show", f"{revision}:{f}") for f in files)
    return {
        "french": (french(range(60, 65)), french(range(70, 90))),
        "prose": ("\n\n".join(messages[10:60]), "\n\n".join(messages[60:260])),
        "code": (code("src/core/ExpertStore.cppm"), code("src/core/EngineDense.cpp")),
    }


def fingerprint(ids):
    """That of lm::quality::fingerprint: FNV-1a of 64 bits over the ids, four bytes each from the lowest."""
    value = 0xCBF29CE484222325
    for byte in b"".join(i.to_bytes(4, "little") for i in ids):
        value = (value ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def main():
    arguments = [a for a in sys.argv[1:] if a != "--check"]
    tekken = Path(arguments[0])
    revision = git("rev-parse", "bd575d5^{commit}").strip()
    tokenizer = MistralTokenizer.from_file(str(tekken))
    raw = tokenizer.instruct_tokenizer.tokenizer
    encoded = lambda text: tokenizer.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=text)])).tokens

    prompts = []
    for family, texts in sources(revision).items():
        for name, wanted, source in (("short", SHORT, texts[0]), ("long", LONG, texts[1])):
            ids = raw.encode(source, bos=False, eos=False)
            instruction = INSTRUCTIONS[family]
            spare = wanted - len(encoded(instruction + "x")) + 1
            # Cut at a token, then a few more or fewer: a text cut and encoded again does not always give the same number.
            for cut in sorted(range(spare - 24, spare + 25), key=lambda c: abs(c - spare)):
                text = instruction + raw.decode(ids[:cut])
                if "\ufffd" not in text and len(encoded(text)) == wanted:
                    break
            else:
                raise SystemExit(f"{family} {name}: no cut gives {wanted} tokens")
            following = ids[cut:cut + CONTINUATION]
            if len(following) != CONTINUATION:
                raise SystemExit(f"{family} {name}: the source is too short")
            whole = encoded(text)
            prompts.append({"name": f"{family}-{name}", "family": family, "tokens": wanted, "sha256": hashlib.sha256(",".join(map(str, whole)).encode()).hexdigest(), "fingerprint": fingerprint(whole), "text": text, "lead": [raw.get_special_token(name) for name in LEAD], "continuation": following})
    document = {
        "format": "localmind.quality",
        "version": 2,
        "extends": EXTENDS,
        "generator": "tools/gen_quality_workload.py",
        "sourceRevision": revision,
        "referenceRevision": revision,
        "mistral_common": mistral_common_version,
        "tekken_sha256": hashlib.sha256(tekken.read_bytes()).hexdigest(),
        "decoding": {"temperature": 0, "maxTokens": 256, "taskTokens": 1024, "reasoningEffort": "", "taskReasoningEffort": "low"},
        "margins": MARGINS,
        "prompts": prompts,
        "tasks": [{"name": f"{family}-{i + 1}", "family": family, "question": question + ASK[family], "answers": answers} for i, (family, question, answers) in enumerate(TASKS)],
    }
    text = json.dumps(document, ensure_ascii=False, indent=1) + "\n"
    if "--check" in sys.argv[1:]:
        if OUT.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{OUT} is not what this script gives")
        return
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{OUT}: {len(prompts)} prompts, {len(TASKS)} questions, {len(text)} bytes")


if __name__ == "__main__":
    main()
