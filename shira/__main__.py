"""Local operator CLI. Read configuration from stdin, never from a model or MCP call."""

import argparse
import asyncio
import json
import sqlite3
import sys

from agent.contracts import LLMError, _unique
from .backend import Backend
from .contracts import Application
from .projects import discover
from .registry import Registry
from .retrieval import Approval, index, search
from .commands import add_commands, operate


def configuration(model):
    data = sys.stdin.buffer.read(131073)
    if len(data) > 131072:
        raise ValueError("Oversized configuration")
    json.loads(data, object_pairs_hook=_unique)
    return model.model_validate_json(data)


def main():
    parser = argparse.ArgumentParser(prog="python -m shira", allow_abbrev=False)
    parser.add_argument("--state", help="Absolute private directory (default ~/.local/state/shira-v2)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("discover").add_argument("root")
    commands.add_parser("register").add_argument("--replace")
    commands.add_parser("list")
    add_commands(commands)
    for name in ("validate", "investigate", "index", "search"):
        command = commands.add_parser(name)
        command.add_argument("application")
        command.add_argument("service")
        if name == "investigate":
            command.add_argument("--seconds", type=int, default=60)
        if name == "search":
            command.add_argument("query")
    args = parser.parse_args()
    try:
        if args.command == "discover":
            output = discover(args.root)
        else:
            registry = Registry(args.state, create=args.command == "register")
            backend = Backend(registry)
            if args.command == "register":
                record = backend.register(configuration(Application), replace=args.replace)
                output = {"id": record.id, "revision": record.revision}
            elif args.command == "list":
                output = [{"id": key, "name": name} for key, name in registry.list()]
            elif args.command == "index":
                output = {"chunks": index(registry, args.application, args.service, configuration(Approval))}
            elif args.command == "search":
                output = search(registry, args.application, args.service, args.query)
            elif args.command == "validate":
                checks = asyncio.run(backend.validate(args.application, args.service))
                output = {name: check.model_dump(mode="json") for name, check in checks.items()}
            elif args.command == "investigate":
                report = asyncio.run(backend.investigate(args.application, args.service, args.seconds))
                output = report.model_dump(mode="json")
            else:
                output = asyncio.run(operate(args, backend, configuration))
                if output is None:
                    return
        print(json.dumps(output, allow_nan=False))
    except (ValueError, OSError, sqlite3.Error, TimeoutError, RecursionError, KeyboardInterrupt, LLMError):
        parser.exit(1, "Operation rejected. Check the local configuration, scope and resource availability.\n")


if __name__ == "__main__":
    main()
