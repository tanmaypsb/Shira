"""Opt-in C2 manual investigation and the guarded C5 context path."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from secrets import token_hex
import signal
import subprocess
from time import monotonic
from typing import Literal

from pydantic import Field, model_validator

from agent import operational
from agent.baseline.contracts import BoundaryError
from agent.budget import estimate
from agent.causal import investigator as single
from agent.contracts import Error, LLMError, Reply, _unique
from agent.llm import LLM
from agent.groq import GroqProvider
from agent.offline import MockProvider, ReplayProvider, fingerprint
from agent.operational_context import Context, Hit, Lookup, MAX_OVERHEAD, Pin, Projection, RetrievalResult, isolated

# Include cold CPU model loading and complete generation verification.
RETRIEVAL_SECONDS = 60
_ROOT = Path(__file__).resolve().parents[1]
_FALLBACK = ("empty", "no_summary", "timeout", "unavailable", "model_unavailable")


class Retrieval(RetrievalResult):
    enabled: Literal[True] = True
    method: Literal["e5-bm25-rrf"] = "e5-bm25-rrf"
    generation: str = Field(pattern=r"^[0-9a-f]{32}$", max_length=32)
    accepted: int = Field(ge=0, le=1)
    context: tuple[Context, ...] = Field(max_length=1)
    context_bytes: int = Field(ge=0, le=128)
    estimated_overhead: int = Field(ge=0, le=MAX_OVERHEAD)
    elapsed_ms: float = Field(ge=0)
    evidence_only_fallback: bool

    @model_validator(mode="after")
    def check_counts(self):
        size = len(self.context[0].model_dump_json().encode()) if self.context else 0
        if (self.accepted != len(self.context) or self.accepted > self.retrieved
                or self.context_bytes != size or bool(self.estimated_overhead) != bool(self.context)
                or bool(self.context) != (self.status == "accepted")
                or self.evidence_only_fallback != (self.status in _FALLBACK)):
            raise ValueError("Invalid retrieval report")
        return self


class Report(operational.Report):
    version: Literal["c2-operational-v1"] = "c2-operational-v1"
    provider: Literal["mock", "replay"]
    retrieval: Retrieval

    def _request(self):
        if self.retrieval.context:
            return Projection(evidence=self.evidence, context=self.retrieval.context).request()
        return super()._request()

    @model_validator(mode="after")
    def check_retrieval(self):
        if ((self.retrieval.status == "not_run") != (self.collection != "ready")
                or self.collection_ms + self.retrieval.elapsed_ms > self.elapsed_ms
                or self.investigation and not (self.retrieval.context or self.retrieval.evidence_only_fallback)):
            raise ValueError("Inconsistent retrieval")
        if self.evidence:
            request = self._request()
            if estimate(request) - estimate(super()._request()) != self.retrieval.estimated_overhead:
                raise ValueError("Context estimate mismatch")
        if self.retrieval.status == "budget" and self.failure != "budget":
            raise ValueError("Inconsistent context budget failure")
        return self


async def _retrieve(lookup):
    """The separate RAG environment sees a fixed query selector and a pin, never incident data."""
    python = _ROOT / "rag/.venv/bin/python"
    if not python.is_file():
        return Hit(pin=lookup.pin, status="unavailable", retrieved=0)
    process = await asyncio.create_subprocess_exec(
        str(python), "-B", "-m", "rag.operational", cwd=_ROOT, start_new_session=True, env={
            "PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "LANGSMITH_TRACING": "false", "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        }, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=subprocess.DEVNULL, limit=4096)
    try:
        process.stdin.write(lookup.model_dump_json().encode())
        process.stdin.close()
        await process.stdout.readexactly(4097)
        raise BoundaryError("Oversized retrieval response")
    except asyncio.IncompleteReadError as end:
        if await process.wait():
            raise BoundaryError("Retrieval process failed")
        return Hit.parse(json.loads(end.partial, object_pairs_hook=_unique))
    finally:
        if process.returncode is None or not process.stdout.at_eof():
            # The isolated process group owns the pipe, including any children
            # that inherited stdout. A paused transport can delay wait().
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                async with asyncio.timeout(1):
                    while await process.stdout.read(4096):
                        pass
                    await process.wait()
            except TimeoutError:
                # An uncertain cleanup is an integrity failure, not a fallback.
                raise BoundaryError("Retrieval cleanup failed") from None


def _lookup(view, pin):
    if isinstance(view.evidence, single.Reference):
        focus = "read"
    else:
        cause, _ = single.support(view.evidence)
        focus = {"database_connection_failure": "checkout",
                 "application_exception": "serialization", None: "response"}[cause]
    return Lookup(pin=pin, focus=focus)


async def _execute(view, projection, request, provider):
    """Use the existing one-attempt session and host-side causal validator on the C2 request."""
    started = monotonic()
    deadline = started + single.SETTINGS.timeout_seconds
    session = LLM(provider, single.SETTINGS)
    verified = False
    answer = audit = rejection = failure = error = diagnostic = provider_ms = None
    synthetic_reply = (isinstance(provider, MockProvider) and bool(provider._outcomes)
                       and isinstance(provider._outcomes[0], Reply))
    if isinstance(provider, ReplayProvider):
        synthetic_reply = bool(provider._entries and provider._entries[0].request_sha256 == fingerprint(request))
    try:
        isolated(projection, request, deadline)
        verified = True
        sent = monotonic()
        if sent >= deadline:
            raise TimeoutError
        async with asyncio.timeout(deadline - sent):
            try:
                result = await session.complete(single.transport_request(request))
            finally:
                if session.budget.totals.attempts:
                    provider_ms = (monotonic() - sent) * 1000
        if monotonic() >= deadline:
            raise TimeoutError
        answer, rejection, audit = single.assess(view, result.content)
        if rejection:
            failure = "validation"
    except LLMError as exc:
        error, diagnostic = exc.category, exc.diagnostic
        failure = {Error.BUDGET: "budget", Error.TIMEOUT: "timeout", Error.VALIDATION: "validation",
                   Error.TOKEN_LIMIT: "model"}.get(error, "provider")
        if error == Error.MALFORMED and diagnostic:
            failure = "model"
        if error == Error.STRUCTURED_OUTPUT and not isinstance(provider, GroqProvider):
            error = Error.MALFORMED
        elif error == Error.STRUCTURED_OUTPUT:
            failure = "model"
    except (TimeoutError, subprocess.TimeoutExpired):
        failure = "timeout"
    except (ValueError, OSError, subprocess.SubprocessError):
        failure = "isolation"
    totals = session.budget.totals
    exchange = provider._exchange if isinstance(provider, GroqProvider) else None
    status = exchange.http_status if exchange else None
    response = "model" if totals.attempts and (synthetic_reply or exchange and exchange.reply is not None) else (
        "provider" if status is not None else "none")
    usage = session.last_usage if response != "none" else None
    anomaly = single._usage_anomaly(usage)
    if anomaly:
        answer = rejection = audit = usage = None
        if failure != "budget":
            failure, error = "provider", Error.MALFORMED
    elif failure in ("model", "validation") and response == "none":
        failure, error = "provider", Error.MALFORMED
    return single.Outcome(request_sha256=fingerprint(request), diagnosis=answer, failure=failure,
                          rejection=rejection, audit=audit, provider_error=error, diagnostic=diagnostic,
                          attempts=totals.attempts, wire_sends=provider.wire_sends if exchange else 0,
                          wire_bytes=provider.wire_bytes if exchange else 0, response=response,
                          http_status=status, estimated_input=estimate(request), charged=totals.charged,
                          usage=usage, usage_anomaly=anomaly, provider_ms=provider_ms,
                          elapsed_ms=(monotonic() - started) * 1000, worker_verified=verified)


class _Enrichment:
    def __init__(self, pin):
        self.pin = Pin.parse(pin)
        self.status = "not_run"
        self.count = self.overhead = self.elapsed = 0
        self.context = ()

    async def investigate(self, view, evidence, provider):
        lookup = _lookup(view, self.pin)
        started = monotonic()
        self.status = "invalid_metadata"
        request = None
        try:
            async with asyncio.timeout(RETRIEVAL_SECONDS):
                hit = Hit.parse(await _retrieve(lookup))
            if monotonic() - started >= RETRIEVAL_SECONDS:
                raise TimeoutError
            if hit.pin != self.pin:
                raise BoundaryError("Unbound retrieval")
            self.status, self.count = hit.status, hit.retrieved
            if self.status == "accepted":
                item = Context(id="ctx_" + token_hex(8), summary=hit.summary.summary)
                projection = Projection(evidence=evidence, context=(item,))
                try:
                    request = projection.request()
                except ValueError:
                    self.status = "budget"
                    raise LLMError(Error.BUDGET) from None
                self.overhead = estimate(request) - estimate(single.prepare(view))
                self.context = (item,)
        except TimeoutError:
            self.status = "timeout"
        finally:
            self.elapsed = (monotonic() - started) * 1000
        if self.status in _FALLBACK:
            if isinstance(provider, GroqProvider):
                raise BoundaryError("C5 requires verified context")
            return await single.investigate(view, provider)
        if self.status == "budget":
            raise LLMError(Error.BUDGET)
        if request is None:
            raise BoundaryError("Rejected context")
        return await _execute(view, projection, request, provider)

    def report(self, **fields):
        size = len(self.context[0].model_dump_json().encode()) if self.context else 0
        return Report(**fields, retrieval=Retrieval(
            generation=self.pin.generation, status=self.status, retrieved=self.count,
            accepted=len(self.context), context=self.context, context_bytes=size,
            estimated_overhead=self.overhead, elapsed_ms=self.elapsed,
            evidence_only_fallback=self.status in _FALLBACK))


async def investigate(trigger, provider, pin):
    if type(provider) not in (MockProvider, ReplayProvider) and not (type(provider) is str and provider == "mock"):
        raise BoundaryError("Offline providers only")
    return await operational._run(trigger, provider, enrichment=_Enrichment(pin))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--lookback-seconds", type=int, required=True, choices=range(1, 46), metavar="1..45")
    parser.add_argument("--generation", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true")
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    try:
        pin = Pin(generation=args.generation, manifest=args.manifest_sha256)
        provider = ReplayProvider(args.replay) if args.replay else "mock"
    except (ValueError, LLMError):
        parser.error("Invalid generation pin or replay fixture")
    report = asyncio.run(investigate(operational.Manual(lookback_seconds=args.lookback_seconds), provider, pin))
    print(report.model_dump_json())
    return int(report.failure is not None)


if __name__ == "__main__":
    raise SystemExit(main())
