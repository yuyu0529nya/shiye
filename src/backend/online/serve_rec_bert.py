"""Serve the frozen Qilin recommendation checkpoint on loopback."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import torch
from transformers import AutoTokenizer

from backend.bert_cross_encoder import BertCrossEncoder, phrase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19884)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(1., 3 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True)
    model = BertCrossEncoder(args.encoder)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model = model.eval().cuda()
    busy = threading.Lock()

    @torch.inference_mode()
    def score(query, passages):
        batch = tokenizer([phrase(query, p) for p in passages], padding=True, truncation=True,
                          max_length=512, pad_to_multiple_of=8, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(batch).float().cpu().tolist()

    score("旅行", ["周末旅行笔记", "家常菜做法"])

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(3)

        def reply(self, code, data):
            payload = json.dumps(data, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"ok": True})
            else:
                self.reply(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path != "/score":
                self.reply(404, {"error": "Unknown route"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 262144:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(length))
                query, passages = data["query"], data["passages"]
                if (not isinstance(query, str) or len(query) > 200 or not isinstance(passages, list)
                        or not 1 <= len(passages) <= 10
                        or any(not isinstance(p, str) or len(p) > 5000 for p in passages)):
                    raise ValueError("Invalid ranking inputs")
            except (ValueError, TypeError, KeyError, OSError):
                self.reply(400, {"error": "Invalid ranking request"})
                return
            if not busy.acquire(blocking=False):
                self.reply(503, {"error": "Reranker busy"})
                return
            try:
                scores = score(query, passages)
                self.reply(200, {"scores": scores})
            except (RuntimeError, ValueError) as error:
                self.log_error("Reranker failed: %s", type(error).__name__)
                self.reply(503, {"error": "Reranker unavailable"})
            finally:
                busy.release()

    print(f"BERT reranker ready on 127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
