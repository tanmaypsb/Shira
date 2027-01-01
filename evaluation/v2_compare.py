"""Offline engineering comparison. The scripted provider only sees the projected request."""

import argparse
import asyncio
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from uuid import uuid4

from agent.contracts import Reply
from shira.backend import Backend
from shira.causality import supported
from shira.contracts import Application
from shira.investigation import Investigator, Limits
from shira.monitor import Incidents
from shira.registry import Registry
from shira.retrieval import Approval, ApprovedFile
from shira.telemetry import reference


class Scripted:
    name = "offline"
    model = "scripted"

    async def attempt(self, request):
        data = json.loads(request.messages[-1].content)
        available = data["available"]
        next_read = next((s for s in ("context", "traces") if s in available), None)
        refs = [f["ref"] for f in data["facts"] if f["status"] == "observed" and f["source"] == "traces"]
        return Reply(finish="stop", text=json.dumps({
            "hypotheses": [{"explanation": "Downstream operation failure", "supporting": refs, "opposing": []},
                           {"explanation": "Local request processing failure", "supporting": [], "opposing": []}],
            "next": next_read, "limitations": ["Competing explanations require corroboration"]}))


def scenario(case, root):
    """Generate independent trace and log streams. Never pass the case label to the provider."""
    traces, details, logs = [], {}, []
    peer = "billing" if case == "billing" else "cache"
    start = int(datetime.now(UTC).timestamp() * 1e9) - 5_000_000_000
    for position in range(1 if case == "single" else 2):
        trace = uuid4().hex
        span = uuid4().hex[:16]
        parent = uuid4().hex[:16]
        stamp = start + position * 1_000_000_000
        traces.append({"rootServiceName": "api", "traceID": trace, "startTimeUnixNano": str(stamp),
                       "statusCode": "ERROR", "durationMs": 100})
        def attr(key, value):
            return {"key": key, "value": {"stringValue": value}}
        common = {"traceId": trace, "status": {"code": "STATUS_CODE_ERROR"}}
        root_span = {**common, "spanId": parent, "startTimeUnixNano": str(stamp),
                     "endTimeUnixNano": str(stamp + 100_000_000),
                     "attributes": [attr("error.cause_span_id", span)]}
        child = {**common, "spanId": span, "parentSpanId": parent, "kind": "SPAN_KIND_CLIENT",
                 "startTimeUnixNano": str(stamp + 10_000_000), "endTimeUnixNano": str(stamp + 80_000_000),
                 "attributes": [attr("peer.service", peer)]}
        if case == "unlinked":
            root_span["attributes"] = []
        details[trace] = {"batches": [{"resource": {"attributes": [attr("service.name", "api")]},
                                       "scopeSpans": [{"spans": [root_span, child]}]}]}
        if case != "missing":
            event = {"level": "ERROR", "event": "dependency_failure", "trace_id": trace, "span_id": span,
                     "dependency": "other" if case == "mismatch" else peer}
            stamp_text = datetime.fromtimestamp((stamp + 50_000_000) / 1e9, UTC).isoformat()
            logs.append(stamp_text + " " + json.dumps(event))
    (root / "events.log").write_text("\n".join(logs))

    async def get(config, path, params=None):
        if path == "/api/search":
            return {"traces": traces}
        return details[path.removeprefix("/api/traces/")]

    return get


class Context:
    def __init__(self, hybrid, record, pin):
        self.hybrid, self.record, self.pin = hybrid, record, pin
        self.binding = (record.id, record.revision, "api")

    async def lookup(self, incident, query):
        return self.hybrid.search(self.record.id, "api", self.pin, query)


async def run(port):
    from rag.budget import TokenBudget
    from rag.embeddings import E5Embeddings, MODEL_DIR
    from rag.index import local_client
    from shira.hybrid import Hybrid
    client = local_client(port)
    if client.get_collections().collections:
        raise ValueError("Requires an empty disposable Qdrant server")
    tok = MODEL_DIR / "tokenizer.json"
    encoder = E5Embeddings(TokenBudget.from_files(tok, tok), MODEL_DIR)
    outcomes = {}
    cases = {"billing": "billing", "cache": "cache", "single": None, "missing": None,
             "mismatch": None, "unlinked": None}
    with tempfile.TemporaryDirectory() as tmp:
        registry = Registry(Path(tmp) / "state", create=True)
        backend = Backend(registry)
        hybrid = Hybrid(registry, client, encoder)
        for i, (case, expected) in enumerate(cases.items()):
            root = Path(tmp) / f"app{i}"
            root.mkdir()
            (root / "requirements.txt").touch()
            src = root / "handler.py"
            src.write_text("def api_failed_traces():\n    return 'api failed traces'\n")
            config = {"name": f"app{i}", "root": str(root), "services": [{"name": "api", "language": "python",
                      "thresholds": {"consecutive": 1, "failed_traces": 1},
                      "integrations": [{"adapter": "local_logs", "file": "events.log"},
                                       {"adapter": "tempo", "url": "http://127.0.0.1:3200",
                                        "label": "api", "trace_details": True}]}]}
            get = scenario(case, root)
            record = backend.register(Application.model_validate_json(json.dumps(config)))
            approval = Approval(files=(ApprovedFile(path=src.name, sha256=sha256(src.read_bytes()).hexdigest()),))
            pin = hybrid.update(record.id, "api", approval)["pin"]
            context = Context(hybrid, record, pin)
            with patch("shira.adapters.get", get):
                detection = Incidents(registry).record(await backend.collect(record.id, "api", monitoring=True))
                truth = reference(detection.incident, expected) if expected else None
                for name, calls, retrieval in (("deterministic", 0, None), ("single", 1, None),
                                               ("single+rag", 1, context), ("adaptive", 5, None),
                                               ("adaptive+rag", 5, context)):
                    stats = outcomes.setdefault(name, dict(correct=0, unsupported=0, abstained=0, calls=0,
                                                            tools=0, reserved=0, context_hits=0))
                    if calls:
                        report = await Investigator(backend, Scripted(), limits=Limits(calls=calls),
                                                    context=retrieval).investigate(detection)
                        cause = report.cause
                        stats["calls"] += report.calls
                        stats["tools"] += report.tools
                        stats["reserved"] += report.reserved
                        stats["context_hits"] += bool(report.context)
                    else:
                        cause = supported(detection.evidence)
                    actual = cause.dependency if cause else None
                    stats["correct"] += actual == truth
                    stats["unsupported"] += bool(actual and actual != truth)
                    stats["abstained"] += actual is None
    client.close()
    print(json.dumps(outcomes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--disposable-port", type=int, required=True)
    args = parser.parse_args()
    if not 1024 <= args.disposable_port <= 65535 or args.disposable_port == 6333:
        parser.error("Use a disposable port outside the default Qdrant endpoint")
    asyncio.run(run(args.disposable_port))
