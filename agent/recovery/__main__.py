"""Owner-facing C4 operations. Each command is explicit and local to a single session."""

import argparse
import asyncio
from datetime import timedelta
import os
import sys

from .controller import IMAGES, PROBE_SHA, TEMPO_SHA, Controller, Journal, Plan, now
from .evidence import ORDERS_DIGEST, digest, require
from .investigator import investigate, project
from .storage import _private, _record, _sync, _write, roots
from .worker import Answer
from .workflow import Workflow
from agent.contracts import Reply
from agent.offline import MockProvider


def plan(session, engine, production):
    issued = now()
    value = Plan(session=session, engine=engine, production_engine=production, issued=issued,
                 expires=issued + timedelta(hours=1), images=IMAGES, fixture=ORDERS_DIGEST,
                 probe_sha256=PROBE_SHA, tempo_sha256=TEMPO_SHA)
    root, pins = roots()
    for path in (root, pins):
        _private(path, directory=True)
    for directory in (root / session, root / ("lifecycle-" + session)):
        directory.mkdir(mode=0o700)
    _sync(root)
    _write(directory / "plan.json", value)
    print(value.model_dump_json())
    print(digest(value))


async def capture(flow):
    evidence = await flow.collect()
    refs = project(evidence)
    answer = Answer(symptom=502, symptom_ref=refs.http_ref, cause="orders_process_unavailable",
                    client_ref=refs.client_ref, readiness_ref=refs.readiness_ref,
                    state_ref=refs.state_ref, stop_reason="unknown")
    report = await investigate(evidence, MockProvider(Reply(finish="stop", text=answer.model_dump_json())))
    _write(flow.ledger.root / ("investigation-" + flow.ledger.lab.session + ".json"), report)
    print(report.model_dump_json())
    print(digest(report))


def main():
    from .evidence import Outage
    from .investigator import Investigation
    from .protocol import Report

    parser = argparse.ArgumentParser(description="One owner-controlled C4 isolated lab")
    parser.add_argument("session")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("plan")
    create.add_argument("--engine", required=True)
    create.add_argument("--production-engine", required=True)
    for name in ("prepare", "baseline", "stop", "capture", "propose", "approve", "inspect", "revoke",
                 "execute", "verify", "reconcile", "cleanup"):
        commands.add_parser(name)
    args = parser.parse_args()
    require("GROQ_API_KEY" not in os.environ)
    command, session = args.command, args.session
    if command == "plan":
        plan(session, args.engine, args.production_engine)
        return
    if command in ("prepare", "baseline", "stop", "cleanup"):
        control = Controller(Journal.local(session))
        if command == "prepare":
            lab = asyncio.run(control.prepare())
            print(lab.model_dump_json())
            print(digest(lab))
        elif command == "baseline":
            result = asyncio.run(control.baseline())
            print("Verified HTTP 200, checkout, read and fixture", result.body_sha256)
        elif command == "stop":
            stopped = asyncio.run(control.stop())
            print("Verified stopped Orders", stopped.finished.isoformat(), stopped.readiness)
        else:
            asyncio.run(control.cleanup())
            print("Verified empty lab inventory")
        return
    flow = Workflow.local(session)
    report_path = flow.ledger.root / ("recovery-" + session + ".json")
    if command == "capture":
        asyncio.run(capture(flow))
    elif command == "propose":
        evidence = flow.ledger.read("capture.json", Outage)
        report = _record(flow.ledger.root / ("investigation-" + session + ".json"), Investigation)
        print(flow.propose(evidence, report).summary())
    elif command == "approve":
        print(flow.approve())
    elif command == "revoke":
        flow.revoke()
    elif command == "execute":
        result = asyncio.run(flow.execute())
        flow.verify_report(result)
        _write(report_path, result)
        print(result.model_dump_json())
        require(result.state == "recovered")
    elif command == "verify":
        result = _record(report_path, Report)
        flow.verify_report(result)
        print(result.model_dump_json())
        print(digest(result))
        require(result.state == "recovered")
    elif command == "reconcile":
        print(asyncio.run(flow.reconcile()).model_dump_json())
    elif command == "inspect":
        summary, result = flow.inspect()
        print(summary)
        print(result.model_dump_json())


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit("C4 operation stopped. Preserve the records and inspect the private lifecycle before proceeding.")
