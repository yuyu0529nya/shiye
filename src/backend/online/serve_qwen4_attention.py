"""Serve native attention-LoRA logit margins over a bounded loopback endpoint."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import select
import struct
import subprocess
from threading import Lock
import time

from backend.online.qwen4_attention import pack_request


LOG = logging.getLogger(__name__)


class Busy(Exception):
    pass


class NativeWorker:
    def __init__(self, executable, model, adapter):
        self.lock = Lock()
        self.failed = False
        self.process = subprocess.Popen(
            [str(executable), str(model), "-", "-", str(adapter)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        try:
            if self.read(4, time.monotonic() + 115) != b"QWR1":
                raise OSError("Invalid attention worker handshake")
        except OSError:
            self.close()
            raise

    def read(self, size, deadline):
        data = bytearray()
        fd = self.process.stdout.fileno()
        while len(data) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                raise TimeoutError("Attention worker exceeded its deadline")
            part = os.read(fd, size - len(data))
            if not part:
                raise OSError("Attention worker exited")
            data.extend(part)
        return data

    def score(self, segments):
        record = pack_request(0, segments)
        if not self.lock.acquire(blocking=False):
            raise Busy
        try:
            deadline = time.monotonic() + 1.0
            self.process.stdin.write(record)
            self.process.stdin.flush()
            qid, count = struct.unpack("<II", self.read(8, deadline))
            if qid == 0 and count == 0:
                raise ValueError("Attention prompt exceeds the native context")
            if qid != 0 or count != len(segments) - 1:
                raise OSError("Attention worker response did not match the request")
            scores = struct.unpack(f"<{count}f", self.read(4 * count, deadline))
            if not all(math.isfinite(score) for score in scores):
                raise OSError("Attention worker returned invalid logits")
            return scores
        except OSError:
            self.failed = True
            raise
        finally:
            self.lock.release()

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def serve(args):
    adapter_sha = hashlib.sha256(args.adapter.read_bytes()).hexdigest()
    if adapter_sha != args.adapter_sha256:
        raise ValueError("Attention adapter checksum differs from the evaluated artifact")
    worker = NativeWorker(args.executable, args.model, args.adapter)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            # Recommendation text and visitor activity do not belong in access logs.
            return

        def reply(self, status, payload):
            data = json.dumps(payload, allow_nan=False).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"ok": False})
            ready = not worker.failed and worker.process.poll() is None
            self.reply(200 if ready else 503, {"ok": ready, "adapter_sha256": adapter_sha})

        def do_POST(self):
            if self.path != "/score":
                return self.reply(404, {"ok": False})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32768:
                    raise ValueError
                self.connection.settimeout(2)
                body = json.loads(self.rfile.read(size))
                segments = body.get("segments") if isinstance(body, dict) else None
                if not isinstance(segments, list) or not all(isinstance(part, str) for part in segments):
                    raise ValueError
            except (ValueError, OSError):
                return self.reply(400, {"ok": False})
            try:
                self.reply(200, {"scores": worker.score(segments)})
            except Busy:
                self.reply(503, {"ok": False, "reason": "busy"})
            except ValueError:
                self.reply(422, {"ok": False})
            except OSError:
                LOG.exception("Restarting the attention scorer after a native worker failure")
                self.reply(503, {"ok": False})
                self.server.shutdown()

    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.serve_forever()
    finally:
        worker.close()
    if worker.failed:
        raise SystemExit(1)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("executable", "model", "adapter"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--port", type=int, default=19920)
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
