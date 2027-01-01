"""Explicit opt-in commands for monitoring, diagnosis and hybrid indexing."""

import json
from pathlib import Path

from agent.contracts import _unique
from .bridge import Retrieval, update
from .investigation import Investigator
from .monitor import Monitor, Incidents
from .providers import Model, ChatProvider
from .retrieval import Approval


def add_commands(commands):
    for name in ("monitor", "incidents", "diagnose", "report", "hybrid-index", "hybrid-search"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("application")
        if name in ("diagnose", "report"):
            command.add_argument("incident")
        if name in ("monitor", "diagnose"):
            command.add_argument("--model", required=name == "diagnose")
            command.add_argument("--service")
            command.add_argument("--pin")
        if name == "monitor":
            command.add_argument("--once", action="store_true")
            command.add_argument("--interval", type=int, default=30)
            command.add_argument("--seconds", type=int, default=60)
            command.add_argument("--concurrency", type=int, default=4)
        if name.startswith("hybrid-"):
            command.add_argument("service")
            command.add_argument("--pin", required=name == "hybrid-search")
        if name == "hybrid-search":
            command.add_argument("query")


def provider(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(8193)
    if len(raw) > 8192:
        raise ValueError("Oversized model settings")
    json.loads(raw, object_pairs_hook=_unique)
    return ChatProvider(Model.model_validate_json(raw))


async def operate(args, backend, configuration):
    registry = backend.registry
    app = args.application
    if args.command == "hybrid-index":
        return await update(registry, app, args.service, args.pin, configuration(Approval))
    if args.command == "hybrid-search":
        worker = Retrieval(registry, app, args.service, args.pin)
        try:
            return [item.model_dump() for item in await worker.search(args.query)]
        finally:
            await worker.close()
    if args.command == "incidents":
        return Incidents(registry).list(app)
    if args.command == "report":
        return Incidents(registry).report(app, args.incident).model_dump(mode="json")
    worker = investigator = None
    if args.model:
        model = provider(args.model)
        if bool(args.pin) != bool(args.service):
            raise ValueError("Both service and pin are required for hybrid retrieval")
        if args.pin:
            worker = Retrieval(registry, app, args.service, args.pin)
        investigator = Investigator(backend, model, context=worker)
    elif args.pin or args.service:
        raise ValueError("Explicit provider configuration required")
    try:
        if args.command == "diagnose":
            result = await investigator.run(Incidents(registry), app, args.incident)
            return result.model_dump(mode="json")
        monitor = Monitor(backend, concurrency=args.concurrency, seconds=args.seconds)
        await monitor.run(app, once=args.once, interval=args.interval, investigator=investigator,
                          emit=lambda event: print(json.dumps(event), flush=True))
    finally:
        if worker:
            await worker.close()
