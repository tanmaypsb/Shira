"""Bounded, credential-free pipe to the dedicated RAG interpreter."""

import asyncio
import json
from pathlib import Path
import re

from .investigation import Context
from .retrieval import Approval

ROOT = Path(__file__).resolve().parents[1]


def command(registry, app, service, pin):
    record = registry.get(app)
    record.application.service(service)
    if pin is not None and not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise ValueError("Expected manifest digest")
    return [str(ROOT / "rag/.venv/bin/python"), "-B", "-m", "shira.hybrid", str(registry.directory),
            record.id, service, *(["--pin", pin] if pin else [])]


async def start(args):
    return await asyncio.create_subprocess_exec(
        *args, cwd=ROOT, env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "HF_HUB_OFFLINE": "1",
                              "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                              "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        limit=16384)


async def stop(process):
    if process and process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        await asyncio.wait_for(process.wait(), 3)


async def update(registry, app, service, pin, approval: Approval):
    process = await start(command(registry, app, service, pin) + ["--index"])
    try:
        async with asyncio.timeout(120):
            process.stdin.write(approval.model_dump_json().encode())
            process.stdin.close()
            output = await process.stdout.readline()
            if await process.wait() or not output:
                raise ValueError("Hybrid update failed")
            return json.loads(output)
    finally:
        await stop(process)


class Retrieval:
    def __init__(self, registry, app, service, pin):
        if not pin:
            raise ValueError("Missing manifest pin")
        self.args = command(registry, app, service, pin)
        self.binding = (app, registry.get(app).revision, service)
        self.process = None
        self.lock = asyncio.Lock()

    async def lookup(self, incident, query):
        if (incident.application, incident.revision, incident.service) != self.binding:
            raise ValueError("Wrong retrieval scope")
        return await self.search(query)

    async def search(self, query):
        if not 1 <= len(query) <= 200:
            raise ValueError("Invalid query")
        async with self.lock:
            try:
                async with asyncio.timeout(60):
                    if not self.process:
                        self.process = await start(self.args)
                    self.process.stdin.write(json.dumps(query, ensure_ascii=False).encode() + b"\n")
                    await self.process.stdin.drain()
                    data = await self.process.stdout.readline()
                    if not data:
                        raise ValueError("Hybrid search rejected")
                    rows = json.loads(data)
                    if not isinstance(rows, list) or len(rows) > 2:
                        raise ValueError("Invalid retrieval")
                    return tuple(Context.model_validate(row) for row in rows)
            except BaseException:
                await self.close()
                raise

    async def close(self):
        await stop(self.process)
        self.process = None
