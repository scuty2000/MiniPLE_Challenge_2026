"""Local HTTP shim in front of Ollama that truncates over-long embedding inputs.

Why: icalfa's `embed` judge (unchanged) POSTs to the legacy endpoint
http://localhost:11434/api/embeddings with the first 1,000 characters of each
command output. mxbai-embed-large has a 512-token context, and current Ollama
releases reject longer inputs on that endpoint ("the input length exceeds the
context length") instead of truncating, which surfaces as a benchmark error.

What: listen on 127.0.0.1:11434 (the address icalfa hard-codes) and forward
everything to the real Ollama on another port. Only POST /api/embeddings is
translated:
  1. call the legacy endpoint unchanged; if it succeeds, return it verbatim;
  2. only if Ollama answers with the context-length error, call
     /api/embed {"model", "input": prompt, "truncate": true} and return
     {"embedding": embeddings[0]} (Ollama's documented truncation to the
     model context; cosine similarity is scale-invariant).
So outputs that fit the context are scored byte-identically to plain icalfa;
only previously failing inputs change. Every truncation is logged and counted.
GET /proxy/info reports the proxy version, upstream and counters, and is
recorded by env_info / the scorer preflight.

    python -m eval_nl2bash.ollama_truncate_proxy --upstream http://127.0.0.1:11435
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROXY_VERSION = "ollama-truncate-proxy/1"
CONTEXT_ERROR = "exceeds the context length"


class State:
    def __init__(self, upstream: str, log_path: str | None):
        self.upstream = upstream.rstrip("/")
        self.log_path = log_path
        self.lock = threading.Lock()
        self.counts = {"embeddings_requests": 0, "passthrough_ok": 0, "truncated": 0,
                       "upstream_errors": 0}

    def bump(self, key: str) -> None:
        with self.lock:
            self.counts[key] += 1

    def log(self, event: dict) -> None:
        if not self.log_path:
            return
        with self.lock, open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": time.time(), **event}) + "\n")


def _forward(url: str, method: str, body: bytes | None, timeout: float = 600):
    req = urllib.request.Request(url, data=body, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status: int, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):  # keep stderr quiet
            pass

        def do_GET(self):
            if self.path == "/proxy/info":
                with state.lock:
                    info = {"proxy": PROXY_VERSION, "upstream": state.upstream, **state.counts}
                return self._send(200, json.dumps(info).encode())
            status, body = _forward(state.upstream + self.path, "GET", None)
            self._send(status, body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            if self.path != "/api/embeddings":
                status, out = _forward(state.upstream + self.path, "POST", body)
                return self._send(status, out)
            state.bump("embeddings_requests")
            status, out = _forward(state.upstream + "/api/embeddings", "POST", body)
            if status == 200:
                state.bump("passthrough_ok")
                return self._send(status, out)
            if CONTEXT_ERROR not in out.decode("utf-8", "replace"):
                state.bump("upstream_errors")
                state.log({"event": "upstream_error", "status": status, "body": out[:300].decode("utf-8", "replace")})
                return self._send(status, out)
            req = json.loads(body)
            status2, out2 = _forward(state.upstream + "/api/embed", "POST", json.dumps(
                {"model": req["model"], "input": req.get("prompt", ""), "truncate": True}).encode())
            if status2 != 200:
                state.bump("upstream_errors")
                state.log({"event": "truncate_failed", "status": status2,
                           "body": out2[:300].decode("utf-8", "replace")})
                return self._send(status2, out2)
            emb = json.loads(out2)["embeddings"][0]
            state.bump("truncated")
            state.log({"event": "truncated", "chars": len(req.get("prompt", "")),
                       "prompt_eval_count": json.loads(out2).get("prompt_eval_count")})
            self._send(200, json.dumps({"embedding": emb}).encode())

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--listen", default="127.0.0.1:11434")
    parser.add_argument("--upstream", default="http://127.0.0.1:11435")
    parser.add_argument("--log", default=None, help="JSONL file for truncation events")
    args = parser.parse_args()
    host, port = args.listen.rsplit(":", 1)
    server = ThreadingHTTPServer((host, int(port)), make_handler(State(args.upstream, args.log)))
    print(f"{PROXY_VERSION} listening on {args.listen} -> {args.upstream}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
