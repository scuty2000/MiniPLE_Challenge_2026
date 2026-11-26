"""Truncating Ollama proxy against a fake upstream (no Ollama needed)."""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_nl2bash import icalfa_scorer as sc  # noqa: E402
from eval_nl2bash import ollama_truncate_proxy as px  # noqa: E402

LIMIT = 20  # fake context, in characters


class FakeOllama(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    calls: list = []

    def log_message(self, *a):
        pass

    def _send(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"version": "fake"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.calls.append((self.path, req))
        if self.path == "/api/embeddings":
            if len(req["prompt"]) > LIMIT:
                return self._send(500, {"error": "the input length exceeds the context length"})
            return self._send(200, {"embedding": [float(len(req["prompt"])), 1.0]})
        if self.path == "/api/embed":
            assert req["truncate"] is True
            return self._send(200, {"embeddings": [[float(min(len(req["input"]), LIMIT)), 1.0]],
                                    "prompt_eval_count": LIMIT})
        self._send(404, {"error": "nope"})


def serve(server):
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return t


def post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class ProxyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        serve(cls.up)
        state = px.State(f"http://127.0.0.1:{cls.up.server_address[1]}", None)
        cls.proxy = ThreadingHTTPServer(("127.0.0.1", 0), px.make_handler(state))
        serve(cls.proxy)
        cls.url = f"http://127.0.0.1:{cls.proxy.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.proxy.shutdown()
        cls.up.shutdown()

    def test_short_inputs_pass_through_unchanged(self):
        FakeOllama.calls.clear()
        status, body = post(self.url + "/api/embeddings", {"model": "m", "prompt": "short"})
        self.assertEqual((status, body), (200, {"embedding": [5.0, 1.0]}))
        self.assertEqual([c[0] for c in FakeOllama.calls], ["/api/embeddings"])

    def test_long_inputs_are_truncated_via_api_embed(self):
        FakeOllama.calls.clear()
        status, body = post(self.url + "/api/embeddings", {"model": "m", "prompt": "x" * 50})
        self.assertEqual((status, body), (200, {"embedding": [float(LIMIT), 1.0]}))
        self.assertEqual([c[0] for c in FakeOllama.calls], ["/api/embeddings", "/api/embed"])
        with urllib.request.urlopen(self.url + "/proxy/info") as r:
            info = json.loads(r.read())
        self.assertEqual(info["proxy"], px.PROXY_VERSION)
        self.assertGreaterEqual(info["truncated"], 1)

    def test_other_errors_are_not_masked(self):
        status, _ = post(self.url + "/api/unknown", {"x": 1})
        self.assertEqual(status, 404)


class CacheKeyTests(unittest.TestCase):
    def test_backend_separates_cache_entries(self):
        legacy = sc.ScoreConfig("embed", 0.75, judge_backend="ollama-legacy")
        none = sc.ScoreConfig("embed", 0.75)
        prox = sc.ScoreConfig("embed", 0.75, judge_backend=px.PROXY_VERSION)
        k = lambda c: sc.cache_key(1, "ls", c, "0.3.6", "sha256:a")  # noqa: E731
        self.assertEqual(k(legacy), k(none))  # earlier legacy caches stay valid
        self.assertNotEqual(k(prox), k(legacy))


if __name__ == "__main__":
    unittest.main()
