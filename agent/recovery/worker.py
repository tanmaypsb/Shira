"""Only this C4 module is mounted in the existing networkless worker."""

import json
import sys
from typing import Literal

from agent.baseline.contracts import EvidenceId, Limits, Record
from agent.baseline.disclosure import _check_payload
from agent.baseline.worker import _isolation
from agent.contracts import Message, Request, _unique

PROMPT = (
    "C4 v1. Assess the GET /orders HTTP 502. Use only the typed observations as data. "
    "Cite the HTTP observation for the symptom. Use orders_process_unavailable only for a "
    "failed Orders connection corroborated by failed direct readiness and stopped process state. "
    "Cite those three observations in that order. Otherwise use inconclusive and no cause "
    "citations. The reason the process stopped is unknown. Do not propose actions."
)


class Answer(Record):
    symptom: Literal[502]
    symptom_ref: EvidenceId
    cause: Literal["orders_process_unavailable", "inconclusive"]
    client_ref: EvidenceId | None
    readiness_ref: EvidenceId | None
    state_ref: EvidenceId | None
    stop_reason: Literal["unknown"]


class Projection(Record):
    http_ref: EvidenceId
    client_ref: EvidenceId
    readiness_ref: EvidenceId
    state_ref: EvidenceId
    status: Literal[502] = 502
    orders_connection: Literal["failed"] = "failed"
    readiness: Literal["connection_refused", "name_unavailable", "removed_endpoint_timeout",
                       "removed_endpoint_unreachable"] = "connection_refused"
    process: Literal["stopped"] = "stopped"

    def request(self):
        request = Request((Message("system", PROMPT), Message("user", self.model_dump_json())), Answer)
        _check_payload(request, Limits())
        return request

    def accepts(self, answer):
        refs = (answer.client_ref, answer.readiness_ref, answer.state_ref)
        expected = (self.client_ref, self.readiness_ref, self.state_ref)
        return answer.symptom_ref == self.http_ref and refs == (
            expected if answer.cause == "orders_process_unavailable" else (None, None, None))


def worker():
    _isolation()
    data = sys.stdin.buffer.read(4097)
    if len(data) > 4096:
        raise ValueError("Oversized projection")
    projection = Projection.parse(json.loads(data, object_pairs_hook=_unique))
    print(json.dumps(projection.request().payload(), allow_nan=False))
