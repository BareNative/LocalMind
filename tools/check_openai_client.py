#!/usr/bin/env python3
"""Holds conversations with a running LocalMind through the official OpenAI Python client.

    pip install openai
    localmind --headless --port 9111 --mock-model tekken.json &     # or with a real model loaded
    python3 tools/check_openai_client.py http://127.0.0.1:9111/v1

With the scripted model of --mock-model every answer is known ("You said: <question>", after a short reasoning), so the
script checks the content; with a real model, pass --real to check the shape only. The CI runs it on Linux.
"""
import argparse
import sys

import openai


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--real", action="store_true", help="a real model: check the shape of the answers, not their text")
    parser.add_argument("--api-key", default="not-needed")
    args = parser.parse_args()
    client = openai.OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=0)
    failures = []

    def check(condition, what):
        print(("ok      " if condition else "FAILED  ") + what)
        if not condition:
            failures.append(what)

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

    # What is refused is refused as OpenAI does: a status and an error object the client raises.
    for what, call in {
        "an empty list of messages": lambda: client.chat.completions.create(model=model, messages=[]),
        "a temperature out of range": lambda: client.chat.completions.create(model=model, messages=[{"role": "user", "content": "x"}], temperature=3),
        "an unknown reasoning effort": lambda: client.chat.completions.create(model=model, messages=[{"role": "user", "content": "x"}], reasoning_effort="extreme"),
    }.items():
        try:
            call()
            check(False, f"{what} is refused")
        except openai.BadRequestError as error:
            check(error.status_code == 400 and error.body is not None, f"{what} is refused with 400")

    print("all checks passed" if not failures else f"{len(failures)} checks failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
