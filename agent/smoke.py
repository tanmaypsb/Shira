"""Explicit synthetic Groq capability probe. No input files or tool execution."""

import argparse
import asyncio
from dataclasses import asdict
import json
from time import monotonic

from .config import Settings
from .contracts import Error, LLMError, Message, Request, Schema, Tool
from .groq import GroqProvider
from .llm import LLM


class Color(Schema):
    color: str


def probes():
    return (
        ("text", Request((Message("user", "Reply with the single word blue."),))),
        ("schema", Request((Message("user", "Return a JSON object with color set to blue."),), schema=Color)),
        ("tool", Request((Message("user", "Call suggest_color with color blue."),),
                         tools=(Tool("suggest_color", "Suggest a color.", Color),))),
    )


async def run() -> int:
    settings = Settings(max_attempts=5, max_retries=0, max_completion_tokens=512)
    try:
        llm = LLM(GroqProvider(settings), settings)
    except LLMError as error:
        print(json.dumps({"attempts": 0, "error": error.category.value}))
        return 1
    for name, request in probes():
        start = monotonic()
        try:
            reply = await llm.complete(request)
            if name == "text" and reply.content.strip().casefold() != "blue":
                raise LLMError(Error.VALIDATION)
            if name == "tool" and (not reply.calls or reply.calls[0].arguments.color != "blue"):
                raise LLMError(Error.VALIDATION)
            if name == "schema" and reply.content.color != "blue":
                raise LLMError(Error.VALIDATION)
            print(json.dumps({"probe": name, "model": reply.model, "finish": reply.finish,
                              "usage": reply.usage.model_dump(), "attempts": llm.budget.totals.attempts,
                              "remaining_requests": reply.remaining_requests, "remaining_tokens": reply.remaining_tokens,
                              "latency_ms": round((monotonic() - start) * 1000, 1)}))
        except LLMError as error:
            print(json.dumps({"probe": name, "error": error.category.value, "totals": asdict(llm.budget.totals),
                              "latency_ms": round((monotonic() - start) * 1000, 1)}))
            return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="Authorize up to three synthetic requests")
    parser.parse_args()
    raise SystemExit(asyncio.run(run()))
