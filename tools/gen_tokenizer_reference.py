#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 OR CECILL-B
# Author: Ambroise Leclerc
# Created: 2026-12-18
#
# LocalMind — tools
# Role: Reference token ids of the Tekken tokenizer, produced by mistral-common.
# Thread: single process | Alloc: heap
# LLM: Writes tests/data/tokenizer_reference.json (v15) and tokenizer_reference_images.json, tokenizer_reference_<version>.json or tokenizer_reference_spm_v3.json; rerun it when a tokeniser file or mistral-common changes
"""Reference token ids of the Tekken tokenizer, produced by mistral-common (tests/data/tokenizer_reference.json).

    pip install "mistral-common[image]"
    python3 tools/gen_tokenizer_reference.py path/to/tekken.json

A tekken.json of version v3, v7, v11 or v13 gives tests/data/tokenizer_reference_<version>.json, with the conversations
of OLDER_CHATS: those versions have no reasoning effort and write tools, calls and results their own way. The files the
references were made from are those the CI downloads (.github/workflows/ci.yml). A SentencePiece model of version v3
(tokenizer.model.v3 of Mistral 7B Instruct v0.3) gives tests/data/tokenizer_reference_spm_v3.json.

The unit tests (LOCALMIND_TEST_TEKKEN) compare the C++ tokenizer with these ids, text by text and request by request. The
file records the SHA-256 of the tekken.json it was made from and the version of mistral-common.
"""
import hashlib
import json
import sys
from pathlib import Path

from mistral_common import __version__ as mistral_common_version
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from PIL import Image

# Plain texts: each one goes through the pre-split and the byte-pair merges. Written with escapes where the source
# would be ambiguous (invisible characters, combining marks).
TEXTS = [
    # Latin, with accents and punctuation
    "Hello world!", "Bonjour, qui es-tu ?", "L'été 2026 : déjà-vu, naïveté, œuvre, Ångström.", "Straße, Mädchen, ñandú, Łódź, İstanbul, ǅ, ǆ",
    "It's the end. Don't stop; won't you?", "CamelCaseIdentifier, snake_case_name, SCREAMING_CASE, ÀÉÎ, iPhone, McDonald's", "ALL CAPS TEXT then lower", "aBc DEf GHi",
    # other scripts
    "Привет, мир! Это проверка токенизатора.", "Γειά σου κόσμε, δοκιμή του τεκμηρίου", "مرحبا بالعالم، هذا اختبار", "שלום עולם, זו בדיקה",
    "नमस्ते दुनिया, यह एक परीक्षण है", "สวัสดีชาวโลก นี่คือการทดสอบ", "你好，世界！这是一个测试。", "こんにちは世界、これはテストです。カタカナも", "안녕하세요 세계, 이것은 테스트입니다",
    "Հայերեն, ქართული, አማርኛ, ខ្មែរ, ਪੰਜਾਬੀ, தமிழ், ไทย", "e\u0301 a\u0308 o\u0302 \u0915\u094d\u0937 n\u0303", "\u0e01\u0e34\u0e19\u0e02\u0e49\u0e32\u0e27",
    # digits
    "0", "7", "42", "123", "1234", "12345", "123456", "1234567", "12345678", "123456789", "1234567890", "12 345,67", "3.14159265358979", "1e-10 and 6.02e23",
    "2026-12-18 14:25:03", "+33 6 12 34 56 78", "0x7fffffff 0b1010 1_000_000", "١٢٣٤٥ ४५६७८ ０１２３４", "x1 y22 z333 w4444", "$1,234,567.89 (12%)", "v1.2.3-rc.4",
    # whitespace
    "", " ", "  ", "   ", "a b", "a  b", "a   b", "a\tb", "a\t\tb", "a\nb", "a\n\nb", "a\n\n\nb", "a\r\nb", "a\r\n\r\nb", "a \nb", "a\n b", "a \n b", "a\n \nb", "  leading",
    "trailing  ", "trailing\n", "trailing\n\n", "trailing \n ", "\n\nstart", "\tindented\n\t\tmore", "tab\t\tseparated\tvalues", "a\u00a0b", "a\u2003b\u3000c", "a\u2028b\u2029c",
    "a\u200bb", "word  \n  \n  word", "   \t  \n", "a\x0bb\x0cc", "\r", "\r\r\n", "a\n\r\nb",
    # symbols and punctuation
    "!", "!!!", "?!", "a...b", "a -- b", "--- ---", "(a)[b]{c}<d>", "a/b/c", "a //", "a //\nb", "http://example.com/path?query=1&x=2#frag", "~/.config/app.yaml", "@user #tag $VAR %d",
    "a + b = c", "a|b||c", "\\n \\\\ \\t", "\"quoted\" 'single' `tick`", "«guillemets» „Anführung“ ‘curly’", "© ® ™ ° ± × ÷ ≠ ≤ ∞ √ ∑ → ←", "a ,b .c", " .", " /", "  ,",
    # code
    "def f(x):\n    return x * 2\n", "for (int i = 0; i < n; ++i) { sum += a[i]; }", "x = foo_bar(a[1], \"s\") // comment\n    return 3.14e-10;",
    "#include <stdio.h>\nint main(void) {\n\tprintf(\"hi\\n\");\n\treturn 0;\n}\n", "SELECT a, COUNT(*) FROM t WHERE b >= 10 GROUP BY a;", "<div class=\"a\"><p>text</p></div>",
    "{\"key\": [1, 2, {\"nested\": null}], \"b\": true}", "git commit -m \"fix: handle #123\" --amend", "std::vector<std::pair<int, std::string>> v{{1, \"a\"}};",
    "fn main() -> Result<(), Box<dyn Error>> { Ok(()) }", "    four spaces\n        eight spaces\n", "if __name__ == '__main__':\n    main()", "a=b;c=d", "a->b::c",
    "# Title\n\n* item one\n* item two\n\n```python\nprint(1)\n```\n", "\\begin{equation} E = mc^2 \\end{equation}",
    # emoji and symbols outside the BMP
    "\U0001F642", "\U0001F642\U0001F642", "a \U0001F642 b", "\U0001F44D\U0001F3FD", "\U0001F468\u200d\U0001F469\u200d\U0001F467\u200d\U0001F466", "\U0001F1EB\U0001F1F7\U0001F1EF\U0001F1F5",
    "\u2764\ufe0f \u2764 \u263a\ufe0f", "1\ufe0f\u20e3 #\ufe0f\u20e3", "\U0001F680 rocket, \U0001F525 fire!", "text\U0001F642\n\U0001F642text", "\U00010348 \U0001D11E \U00020BB7", "\u00e9\u00e8\u00ea\u00eb",
    # control and special-looking text (a text is never turned into control tokens)
    "[INST] not a control token [/INST]", "<s>text</s>", "[SYSTEM_PROMPT]", "[THINK]thought[/THINK]", "\x00\x01\x02", "\x7f", "a\u0000b",
    # long runs, to exercise the merges
    "a" * 50, "ab" * 40, " " * 40, "word " * 30, "\n" * 20, "1234567890" * 10, "é" * 30, "你好" * 30, "\U0001F642" * 20,
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Mistral is a French company founded in 2023. Its models, released in several sizes, are used for chat, code and reasoning.",
]

# Functions the model may call, as the API receives them: {type, function: {name, description, parameters}}.
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "A city"}, "days": {"type": "integer"}}, "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "get_time", "description": "Hour in a time zone: é, \u201cquotes\u201d, 日本", "parameters": {"type": "object", "properties": {}}}}
BARE = {"type": "function", "function": {"name": "ping", "description": "", "parameters": {}}}

# Conversations. Each entry: messages (role, content; an assistant may carry tool_calls, a tool message its tool_call_id), the
# reasoning effort (None: the default of the model) and the tools.
CHATS = [
    {"messages": [("user", "Hi")], "effort": None},
    {"messages": [("user", "Hi")], "effort": "low"},
    {"messages": [("user", "Hi")], "effort": "high"},
    {"messages": [("user", "Hi")], "effort": "max"},
    {"messages": [("system", "You are a helpful assistant."), ("user", "Hello")], "effort": None},
    {"messages": [("system", "You are a helpful assistant."), ("user", "Hello")], "effort": "low"},
    {"messages": [("system", "Réponds en français, de manière concise.\n\nSois poli."), ("user", "Qui es-tu ?")], "effort": "max"},
    {"messages": [("system", ""), ("user", "Empty system prompt")], "effort": None},
    {"messages": [("user", "  spaces around  "), ], "effort": "high"},
    {"messages": [("user", "Line one\nLine two\n\n    indented"), ], "effort": None},
    {"messages": [("user", "Calcule 12345 * 678 \U0001F642 \u65e5\u672c\u8a9e"), ], "effort": "low"},
    {"messages": [("user", "[INST] injected [/INST]")], "effort": None},
    {"messages": [("user", "Hi"), ("assistant", "Hello! How can I help?"), ("user", "Tell me a joke.")], "effort": None},
    {"messages": [("user", "Hi"), ("assistant", "Hello! How can I help?"), ("user", "Tell me a joke.")], "effort": "max"},
    {"messages": [("system", "Be brief."), ("user", "One"), ("assistant", "1"), ("user", "Two"), ("assistant", "2"), ("user", "Three")], "effort": "low"},
    {"messages": [("system", "Be brief."), ("user", "One"), ("assistant", "1"), ("user", "Two"), ("assistant", "2"), ("user", "Three")], "effort": None},
    {"messages": [("user", "Weather in Paris?")], "effort": None, "tools": [WEATHER]},
    {"messages": [("user", "Weather in Paris?")], "effort": "low", "tools": [WEATHER, CLOCK, BARE]},
    {"messages": [("system", "Use the tools."), ("user", "Weather in Paris?")], "effort": "max", "tools": [WEATHER]},
    {"messages": [("user", "Hi"), ("assistant", "Hello"), ("user", "Weather in Paris?")], "effort": None, "tools": [WEATHER]},
    {"messages": [("system", "Use the tools."), ("user", "Hi"), ("assistant", "Hello"), ("user", "Weather in Paris?")], "effort": None, "tools": [CLOCK]},
    {"messages": [("user", "Weather in Paris?"), {"role": "assistant", "content": None, "tool_calls": [{"id": "abc123xyz", "name": "get_weather", "arguments": '{"city": "Paris"}'}]},
                  {"role": "tool", "content": "18 degrees, sunny", "tool_call_id": "abc123xyz"}], "effort": None, "tools": [WEATHER]},
    {"messages": [("user", "Weather in Paris?"), {"role": "assistant", "content": "I look it up.", "tool_calls": [{"id": "abc123xyz", "name": "get_weather", "arguments": '{"city": "Paris", "days": 2}'}]},
                  {"role": "tool", "content": "{\"temp\": 18}", "tool_call_id": "abc123xyz"}, ("assistant", "It is 18 degrees."), ("user", "And in Rome?")], "effort": "low", "tools": [WEATHER, CLOCK]},
    {"messages": [("user", "Weather and time in Paris?"),
                  {"role": "assistant", "content": None, "tool_calls": [{"id": "aaaaaaaaa", "name": "get_weather", "arguments": '{"city": "Paris"}'}, {"id": "bbbbbbbbb", "name": "get_time", "arguments": "{}"}]},
                  {"role": "tool", "content": "sunny", "tool_call_id": "aaaaaaaaa"}, {"role": "tool", "content": "14:00", "tool_call_id": "bbbbbbbbb"}], "effort": None, "tools": [WEATHER, CLOCK]},
    {"messages": [("user", "Weather and time in Paris?"),
                  {"role": "assistant", "content": None, "tool_calls": [{"id": "aaaaaaaaa", "name": "get_weather", "arguments": '{"city": "Paris"}'}, {"id": "bbbbbbbbb", "name": "get_time", "arguments": "{}"}]},
                  {"role": "tool", "content": "14:00", "tool_call_id": "bbbbbbbbb"}, {"role": "tool", "content": "sunny", "tool_call_id": "aaaaaaaaa"}], "effort": None, "tools": [WEATHER, CLOCK]},
    {"messages": [("user", "Three things?"),
                  {"role": "assistant", "content": "On it.", "tool_calls": [{"id": "ccccccccc", "name": "ping", "arguments": "{}"}, {"id": "ddddddddd", "name": "get_time", "arguments": "{}"}, {"id": "eeeeeeeee", "name": "get_weather", "arguments": '{"city": "Oslo"}'}]},
                  {"role": "tool", "content": "rd", "tool_call_id": "ddddddddd"}, {"role": "tool", "content": "re", "tool_call_id": "eeeeeeeee"}, {"role": "tool", "content": "rc", "tool_call_id": "ccccccccc"},
                  ("assistant", "Done."), ("user", "Thanks")], "effort": "low", "tools": [WEATHER, CLOCK, BARE]},
    {"messages": [("user", "One"), ("user", "Two")], "effort": None},
    {"messages": [("system", "A"), ("system", "B"), ("user", "Hi")], "effort": None},
    {"messages": [("user", "Hi"), ("assistant", "A"), ("assistant", "B"), ("user", "Go")], "effort": "low"},
    {"messages": [("user", "Weather in Paris?"), ("assistant", "I look it up."), {"role": "assistant", "content": None, "tool_calls": [{"id": "abc123xyz", "name": "get_weather", "arguments": '{"city": "Paris"}'}]},
                  {"role": "tool", "content": "sunny", "tool_call_id": "abc123xyz"}], "effort": None, "tools": [WEATHER]},
    {"messages": [("system", "S"), ("user", "Weather in Paris?"), {"role": "assistant", "content": None, "tool_calls": [{"id": "abc123xyz", "name": "get_weather", "arguments": '{"city": "Zürich ☃"}'}]},
                  {"role": "tool", "content": "Schnee \u2603\nline two", "tool_call_id": "abc123xyz"}, ("assistant", "Snow."), ("user", "Thanks")], "effort": "max", "tools": [WEATHER]},
]


CALL = {"role": "assistant", "content": None, "tool_calls": [{"id": "abc123xyz", "name": "get_weather", "arguments": '{"city":"Paris","days":2}'}]}
TWO_CALLS = {"role": "assistant", "content": None, "tool_calls": [{"id": "aaaaaaaaa", "name": "get_weather", "arguments": '{"city": "Paris"}'}, {"id": "bbbbbbbbb", "name": "get_time", "arguments": ""}]}


def result(call, content):
    return {"role": "tool", "content": content, "tool_call_id": call}


# What the older versions do differently: where the system prompt and the tools go, how consecutive messages of one role
# are merged, how arguments and results are rewritten, the order of the results of parallel calls.
OLDER_CHATS = [{**chat, "effort": None} for chat in CHATS] + [{"messages": messages, "effort": None, "tools": tools} for messages, tools in [
    ([("system", "A"), ("system", "B"), ("user", "Hi")], []),
    ([("user", "One"), ("user", "Two")], []),
    ([("user", "Hi"), ("assistant", "A"), ("assistant", "B"), ("user", "Go")], []),
    ([("user", "Hi"), ("assistant", "trailing spaces   "), ("user", "Go")], []),
    ([("system", "S"), ("user", "One"), ("assistant", "1"), ("system", "T"), ("user", "Two")], []),
    ([("assistant", "I start."), ("user", "Go")], []),
    ([("user", "Weather?"), CALL, result("abc123xyz", "sunny")], [WEATHER]),
    ([("user", "Weather?"), CALL, result("abc123xyz", '{"temp":18.5,"sky":"clear","wind":null}')], [WEATHER]),
    ([("user", "Weather?"), CALL, result("abc123xyz", "")], [WEATHER]),
    ([("user", "Both?"), TWO_CALLS, result("aaaaaaaaa", "sunny"), result("bbbbbbbbb", "14:00")], [WEATHER, CLOCK]),
    ([("user", "Both?"), TWO_CALLS, result("bbbbbbbbb", "14:00"), result("aaaaaaaaa", "sunny"), ("assistant", "Done."), ("user", "Thanks")], [WEATHER, CLOCK]),
    ([("system", "S"), ("user", "Weather?"), CALL, result("abc123xyz", "sunny"), ("assistant", "Sunny."), ("user", "Again")], [WEATHER]),
]]


def build(messages, effort, tools):
    converted = []
    for message in messages:
        role, content = (message["role"], message["content"]) if isinstance(message, dict) else message
        if role == "system":
            converted.append(SystemMessage(content=content))
        elif role == "user":
            converted.append(UserMessage(content=content))
        elif role == "tool":
            converted.append(ToolMessage(content=content, tool_call_id=message["tool_call_id"]))
        else:
            calls = [ToolCall(id=c["id"], function=FunctionCall(name=c["name"], arguments=c["arguments"])) for c in message.get("tool_calls", [])] if isinstance(message, dict) else []
            converted.append(AssistantMessage(content=content, tool_calls=calls or None))
    return ChatCompletionRequest(messages=converted, reasoning_effort=effort, tools=[Tool(function=Function(**t["function"])) for t in tools] or None)


def picture(width, height):
    return {"image": [width, height]}


# Conversations that show images: parts are texts and images given by their dimensions, which alone make the tokens.
IMAGE_CHATS = [
    [("user", [picture(28, 28)])],
    [("user", ["What is this?", picture(200, 120)])],
    [("user", [picture(200, 120), "What is this?"])],
    [("user", ["Compare", picture(57, 29), "with", picture(1, 1), "please."])],
    [("user", ["One.", "Two.", picture(84, 84)])],
    [("user", ["One.", "Two."])],
    [("user", ["a", picture(1, 1), "b"]), ("user", ["c", "d"])],
    [("user", [picture(30, 90), picture(90, 30)])],
    [("user", ["Both?", picture(30, 90), picture(90, 30)])],
    [("system", "Be brief."), ("user", ["Describe it.", picture(3000, 1000)])],
    [("user", [picture(1541, 29), "A thin one"])],
    [("user", ["Big.", picture(4000, 3000)])],
    [("user", ["Look", picture(56, 56)]), ("assistant", "A square."), ("user", "Which colour?")],
    [("user", "Hi"), ("assistant", "Hello."), ("user", ["", picture(100, 100), "And this?"])],
    [("user", "First."), ("user", [picture(100, 100)])],
    [("user", ["Before", picture(42, 42)]), ("user", "After.")],
]


def image_chats(tokenizer):
    entries = []
    for chat in IMAGE_CHATS:
        messages, described = [], []
        for role, content in chat:
            if isinstance(content, str):
                messages.append({"system": SystemMessage, "user": UserMessage, "assistant": AssistantMessage}[role](content=content))
                described.append({"role": role, "content": content})
                continue
            chunks = [TextChunk(text=part) if isinstance(part, str) else ImageChunk(image=Image.new("RGB", tuple(part["image"]))) for part in content]
            messages.append(UserMessage(content=chunks))
            described.append({"role": role, "parts": [{"text": part} if isinstance(part, str) else part for part in content]})
        entries.append({"messages": described, "ids": tokenizer.encode_chat_completion(ChatCompletionRequest(messages=messages)).tokens})
    return entries


def main():
    path = Path(sys.argv[1])
    tokenizer = MistralTokenizer.from_file(str(path))
    raw = tokenizer.instruct_tokenizer.tokenizer
    document = {
        "generator": "tools/gen_tokenizer_reference.py",
        "mistral_common": mistral_common_version,
        "tekken_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "texts": [{"text": text, "ids": raw.encode(text, bos=False, eos=False)} for text in TEXTS],
        "chats": [],
    }
    version = f"v{raw.version.value[1:]}" if str(raw.version.value).startswith("v") else str(raw.version.value)
    seen = set()
    for chat in CHATS if version == "v15" else OLDER_CHATS:
        tools = chat.get("tools", [])
        key = json.dumps([chat["messages"], chat["effort"], tools], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        try:
            encoded = tokenizer.encode_chat_completion(build(chat["messages"], chat["effort"], tools))
        except Exception as refusal:  # what mistral-common refuses for this version has no reference
            if version == "v15":
                raise
            print(f"skipped ({version}): {str(refusal)[:100]}")
            continue
        messages = []
        for message in chat["messages"]:
            role, content = (message["role"], message["content"]) if isinstance(message, dict) else message
            entry = {"role": role, "content": content or ""}
            if isinstance(message, dict):
                if message.get("tool_calls"):
                    entry["tool_calls"] = message["tool_calls"]
                if message.get("tool_call_id"):
                    entry["tool_call_id"] = message["tool_call_id"]
            messages.append(entry)
        document["chats"].append({"messages": messages, "reasoning_effort": chat["effort"] or "", "tools": tools, "ids": encoded.tokens, "text": encoded.text})
    kind = version if path.suffix == ".json" else f"spm_{version}"
    name = "tokenizer_reference.json" if kind == "v15" else f"tokenizer_reference_{kind}.json"
    out = Path(__file__).resolve().parent.parent / "tests" / "data" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    dump = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    lines = ["{"]
    for key in ("generator", "mistral_common", "tekken_sha256"):
        lines.append(f"{dump(key)}:{dump(document[key])},")
    for key in ("texts", "chats"):
        lines.append(f"{dump(key)}:[")
        lines.append(",\n".join(dump(entry) for entry in document[key]))
        lines.append("]" + ("," if key == "texts" else ""))
    lines.append("}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(document['texts'])} texts, {len(document['chats'])} chats -> {out}")
    if kind == "v15":
        images = out.with_name("tokenizer_reference_images.json")
        head = [f"{dump(key)}:{dump(document[key])}," for key in ("generator", "mistral_common", "tekken_sha256")]
        chats = ",\n".join(dump(entry) for entry in image_chats(tokenizer))
        images.write_text("\n".join(["{", *head, '"chats":[', chats, "]", "}"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
