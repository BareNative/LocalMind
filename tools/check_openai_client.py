#!/usr/bin/env python3
# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
# Created: 2026-12-18
#
# LocalMind — tools
# Role: Holds conversations with a running LocalMind through the official OpenAI Python client.
# Thread: single process, a few clients at once at the end | Alloc: heap
# LLM: Run by the CI against --mock-model servers; its expectations follow EngineMock.cpp
"""Holds conversations with a running LocalMind through the official OpenAI Python client.

    pip install openai
    localmind --headless --port 9111 --mock-model tekken.json &     # or with a real model loaded
    python3 tools/check_openai_client.py http://127.0.0.1:9111/v1

With the scripted model of --mock-model every answer is known ("You said: <question>", after a short reasoning), so the
script checks the content; with a real model, pass --real to check the shape only. The CI runs it on Linux.
"""
import argparse
import concurrent.futures
import sys

import openai


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--cancel", action="store_true", help="a server whose scripted model is slow (LOCALMIND_MOCK_DELAY_MS): check that a client that goes stops the generation")
    parser.add_argument("--real", action="store_true", help="a real model: check the shape of the answers, not their text")
    parser.add_argument("--api-key", default="not-needed", help="the access token of the server, when it requires one")
    parser.add_argument("--expect-token", action="store_true", help="the server requires a token: check that it keeps out a client without it or with another")
    args = parser.parse_args()
    client = openai.OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=0)
    failures = []

    def check(condition, what):
        print(("ok      " if condition else "FAILED  ") + what)
        if not condition:
            failures.append(what)

    if args.cancel:
        import socket
        import time
        import urllib.parse
        target = urllib.parse.urlparse(args.base_url)
        model = client.models.list().data[0].id
        long_question = "word " * 200   # the scripted answer repeats it: hundreds of slow tokens
        for stream in (False, True):
            payload = '{"model": "%s", "stream": %s, "messages": [{"role": "user", "content": "%s"}]}' % (model, "true" if stream else "false", long_question)
            head = f"POST {target.path}/chat/completions HTTP/1.1\r\nHost: {target.netloc}\r\nContent-Type: application/json\r\nAuthorization: Bearer {args.api_key}\r\nContent-Length: {len(payload)}\r\n\r\n"
            connection = socket.create_connection((target.hostname, target.port))
            connection.sendall((head + payload).encode())
            if stream:
                connection.recv(200)   # the answer has started
            time.sleep(1)
            connection.close()   # the client goes while the model is busy
            started = time.time()
            quick = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Hi"}], max_tokens=50)
            waited = time.time() - started
            check(quick.choices[0].message.content == "You said: Hi" and waited < 25, f"{'a stream' if stream else 'a whole answer'} abandoned by its client frees the model: the next request waited {waited:.1f} s")
        # A prompt longer than the context window is refused with its status, not after a 200, the model busy or not.
        busy = socket.create_connection((target.hostname, target.port))
        payload = '{"model": "%s", "messages": [{"role": "user", "content": "%s"}]}' % (model, long_question)
        busy.sendall((f"POST {target.path}/chat/completions HTTP/1.1\r\nHost: {target.netloc}\r\nContent-Type: application/json\r\nAuthorization: Bearer {args.api_key}\r\nContent-Length: {len(payload)}\r\n\r\n" + payload).encode())
        time.sleep(1)   # the model is busy with it
        try:
            client.chat.completions.create(model=model, messages=[{"role": "user", "content": "word " * 600}])
            check(False, "a prompt longer than the context window is refused")
        except openai.BadRequestError as error:
            check(error.status_code == 400, "a prompt longer than the context window is refused with 400")
        busy.close()
        print("all checks passed" if not failures else f"{len(failures)} checks failed")
        return 1 if failures else 0

    if args.expect_token:
        import urllib.error
        import urllib.request
        for what, key in {"a wrong token": "wrong-token", "a token of the right length but not the right one": args.api_key[:-1] + ("0" if args.api_key[-1] != "0" else "1")}.items():
            try:
                openai.OpenAI(base_url=args.base_url, api_key=key, max_retries=0).models.list()
                check(False, f"{what} is refused")
            except openai.AuthenticationError as error:
                check(error.status_code == 401, f"{what} is refused with 401")
        for path in ("/models", "/chat/completions"):
            try:   # no Authorization header at all
                urllib.request.urlopen(urllib.request.Request(args.base_url + path, data=b"{}" if "chat" in path else None))
                check(False, f"{path} without a token is refused")
            except urllib.error.HTTPError as error:
                check(error.code == 401, f"{path} without a token is refused with 401")

    models = client.models.list().data
    check(len(models) == 1, "/v1/models lists the loaded model")
    model = models[0].id

    # A whole answer, with the reasoning apart from the content.
    answer = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Bonjour, ça va ?"}], reasoning_effort="low", max_tokens=600)
    message = answer.choices[0].message
    check(answer.object == "chat.completion" and answer.choices[0].finish_reason in ("stop", "length"), "a whole answer")
    check(bool(message.content) and "<think>" not in message.content and "[THINK]" not in message.content, "the content has no reasoning in it")
    check(bool(getattr(message, "reasoning_content", None)), "the reasoning comes apart, as reasoning_content")
    check(answer.usage.prompt_tokens > 0 and answer.usage.completion_tokens > 0 and answer.usage.total_tokens == answer.usage.prompt_tokens + answer.usage.completion_tokens, "usage")
    if not args.real:
        check(message.content == "You said: Bonjour, ça va ?", "the content is the scripted answer, accents included")

    # A streamed conversation: two turns, the second one with the history of the first.
    history = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "First question"}]
    for turn in range(2):
        content, reasoning, roles, finish, usage = "", "", [], None, None
        stream = client.chat.completions.create(model=model, messages=history, stream=True, stream_options={"include_usage": True}, reasoning_effort="low", extra_body={"min_p": 0.01}, temperature=0.3, max_tokens=600)
        chunks = 0
        for chunk in stream:
            chunks += 1
            if chunk.usage:
                usage = chunk.usage
            for choice in chunk.choices:
                if choice.delta.role:
                    roles.append(choice.delta.role)
                content += choice.delta.content or ""
                reasoning += getattr(choice.delta, "reasoning_content", None) or ""
                finish = choice.finish_reason or finish
        check(chunks > 3 and roles == ["assistant"] and finish in ("stop", "length"), f"turn {turn + 1}: a stream of {chunks} chunks, one role, a finish reason")
        check(bool(content) and bool(reasoning), f"turn {turn + 1}: reasoning and content arrive separately")
        check(usage is not None and usage.completion_tokens > 0, f"turn {turn + 1}: usage at the end of the stream")
        if not args.real:
            check(content == "You said: " + history[-1]["content"], f"turn {turn + 1}: the streamed content is the scripted answer")
        history += [{"role": "assistant", "content": content}, {"role": "user", "content": "Second question"}]

    # A function the model calls, the result that goes back, and the answer drawn from it.
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "The weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    conversation = [{"role": "user", "content": "What is the weather like?"}]
    call_message = client.chat.completions.create(model=model, messages=conversation, tools=tools, reasoning_effort="low", max_tokens=600).choices[0]
    check(call_message.finish_reason == "tool_calls" and len(call_message.message.tool_calls or []) == 1, "the model calls a function: finish_reason tool_calls")
    call = (call_message.message.tool_calls or [None])[0]
    if call is not None:
        check(call.type == "function" and call.function.name == "get_weather" and len(call.id) == 9, "the call has a name and an id of nine characters")
        import json
        check(isinstance(json.loads(call.function.arguments), dict), "the arguments are a JSON object")
        pieces, name, ids, arguments, finish = 0, "", set(), "", None
        for chunk in client.chat.completions.create(model=model, messages=conversation, tools=tools, stream=True, reasoning_effort="low", max_tokens=600):
            for choice in chunk.choices:
                for fragment in choice.delta.tool_calls or []:
                    pieces += 1
                    ids.add(fragment.id) if fragment.id else None
                    name += fragment.function.name or ""
                    arguments += fragment.function.arguments or ""
                finish = choice.finish_reason or finish
        check(finish == "tool_calls" and name == "get_weather" and len(ids) == 1 and isinstance(json.loads(arguments), dict) and pieces > 1, "the call streams: one id, the name, the arguments in pieces")
        conversation += [call_message.message.model_dump(exclude_none=True, exclude={"reasoning_content"}), {"role": "tool", "tool_call_id": call.id, "content": "18 degrees, sunny"}]
        final = client.chat.completions.create(model=model, messages=conversation, tools=tools, reasoning_effort="low", max_tokens=600).choices[0]
        check(final.finish_reason in ("stop", "length") and bool(final.message.content) and not final.message.tool_calls, "the model answers once it has the result")
        if not args.real:
            check(final.message.content == "The function said: 18 degrees, sunny", "the answer is drawn from the result")
    try:
        client.chat.completions.create(model=model, messages=conversation[:1], tools=tools, tool_choice="required")
        check(False, "a forced tool choice is refused")
    except openai.BadRequestError:
        check(True, "a forced tool choice is refused with 400")

    # What is refused is refused as OpenAI does: a status and an error object the client raises.
    for what, call in {
        "an empty list of messages": lambda: client.chat.completions.create(model=model, messages=[]),
        "a temperature out of range": lambda: client.chat.completions.create(model=model, messages=[{"role": "user", "content": "x"}], temperature=3),
        "a model that is not loaded": lambda: client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "x"}]),
        "an unknown reasoning effort": lambda: client.chat.completions.create(model=model, messages=[{"role": "user", "content": "x"}], reasoning_effort="extreme"),
    }.items():
        try:
            call()
            check(False, f"{what} is refused")
        except openai.APIStatusError as error:
            check(error.status_code == (404 if "model" in what else 400) and error.body is not None, f"{what} is refused with {error.status_code}")

    # An image goes with its question, as a data: URL; an address is not fetched.
    pixel = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    shown = [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": pixel}}]}]
    answer = client.chat.completions.create(model=model, messages=shown, max_tokens=200)
    if not args.real:
        check(answer.choices[0].message.content == "You showed an image of 1x1 pixels, and said: What is this?", "the model is shown the image")
    check(bool(answer.choices[0].message.content), "a question about an image is answered")
    try:
        client.chat.completions.create(model=model, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.org/a.png"}}]}])
        check(False, "an image address is refused")
    except openai.BadRequestError as error:
        check(error.status_code == 400, "an image address is refused with 400")

    # Several clients at once: each gets its own answer, whether the engine computes them together or not.
    def one_of_many(number):
        stream = client.chat.completions.create(model=model, messages=[{"role": "user", "content": f"Question {number}"}], max_tokens=60, stream=True)
        return "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)

    with concurrent.futures.ThreadPoolExecutor(6) as clients:
        answers = list(clients.map(one_of_many, range(6)))
    if not args.real:
        check(all(f"Question {number}" in answer for number, answer in enumerate(answers)), "clients that ask at once each get their own answer")
    print("all checks passed" if not failures else f"{len(failures)} checks failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
