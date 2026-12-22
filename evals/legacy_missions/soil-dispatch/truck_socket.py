"""Expose the existing line-based simulator protocol to the native node runtime."""

import asyncio, json, sys
from pathlib import Path


async def serve():
    out = Path(sys.argv[1])
    kit = Path.home() / "isaacsim-6.1/verified/python.sh"
    log = (out / "physics.log").open("w")
    proc = await asyncio.create_subprocess_exec(
        str(kit),
        "-u",
        str(Path(__file__).with_name("isaac_dispatch_boot.py")),
        str(out),
        str(Path("scene").resolve()),
        stdin=-1,
        stdout=-1,
        stderr=log,
        limit=8000000,
    )
    lock = asyncio.Lock()
    done = asyncio.Event()

    async def request(reader, writer):
        try:
            req = json.loads(await reader.readline())
            if req["op"] == "finish":
                (out / "reply.txt").write_text(req.pop("reply", "") + "\n")
            async with lock:
                proc.stdin.write(json.dumps(req).encode() + b"\n")
                await proc.stdin.drain()
                response = await proc.stdout.readline()
            writer.write(response)
            await writer.drain()
            if req["op"] == "finish":
                done.set()
        finally:
            writer.close()
            await writer.wait_closed()

    try:
        ready = await proc.stdout.readline()
        if not ready or not json.loads(ready).get("ready"):
            raise RuntimeError("See physics.log for simulator startup")
        server = await asyncio.start_unix_server(request, str(out / "bench.sock"))
        async with server:
            await done.wait()
    finally:
        proc.stdin.close()
        await proc.wait()
        log.close()


asyncio.run(serve())
