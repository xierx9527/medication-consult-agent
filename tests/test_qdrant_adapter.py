from __future__ import annotations

import json
import shutil
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from support import make_settings

from medagent.knowledge import KnowledgeBase
from medagent.vectorstore import QdrantVectorStore


class FakeQdrant:
    """Tiny in-process stand-in for the Qdrant REST endpoints we call.

    It verifies the adapter's request shapes and lets the KnowledgeBase run
    its real Qdrant path without requiring Docker in unit tests.
    """

    def __init__(self):
        self.points: dict[str, dict] = {}
        self.search_calls = 0
        self.created = False
        self.create_body = None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                return

            def _send(self, status: int, payload: dict):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                return json.loads(raw.decode("utf-8") or "{}")

            def do_GET(self):  # noqa: N802
                if urllib.parse.urlsplit(self.path).path == "/collections":
                    self._send(200, {"result": {"collections": []}})
                else:
                    self._send(404, {"status": {"error": "not found"}})

            def do_DELETE(self):  # noqa: N802
                self._send(200, {"result": True})

            def do_PUT(self):  # noqa: N802
                path = urllib.parse.urlsplit(self.path).path
                body = self._read_json()
                if path.endswith("/points"):
                    for point in body.get("points", []):
                        fake.points[point["id"]] = {
                            "vector": point["vector"],
                            "payload": point["payload"],
                        }
                    self._send(200, {"result": {"operation_id": 1, "status": "completed"}})
                elif path.startswith("/collections/"):
                    fake.created = True
                    fake.create_body = body
                    self._send(200, {"result": True})
                else:
                    self._send(404, {"status": {"error": "not found"}})

            def do_POST(self):  # noqa: N802
                path = urllib.parse.urlsplit(self.path).path
                if not path.endswith("/points/search"):
                    self._send(404, {"status": {"error": "not found"}})
                    return
                body = self._read_json()
                fake.search_calls += 1
                vector = body["vector"]
                allowed_drugs = None
                allowed_sections = None
                for condition in (body.get("filter") or {}).get("must", []):
                    values = condition.get("match", {}).get("any", [])
                    if condition.get("key") == "drug_id":
                        allowed_drugs = set(values)
                    elif condition.get("key") == "section":
                        allowed_sections = set(values)
                hits = []
                for payload in (item["payload"] for item in fake.points.values()):
                    if allowed_drugs is not None and payload["drug_id"] not in allowed_drugs:
                        continue
                    if allowed_sections is not None and payload["section"] not in allowed_sections:
                        continue
                    stored = next(
                        item["vector"]
                        for item in fake.points.values()
                        if item["payload"].get("chunk_id") == payload["chunk_id"]
                    )
                    score = sum(a * b for a, b in zip(vector, stored))
                    hits.append({"score": score, "payload": payload})
                hits.sort(key=lambda item: -item["score"])
                self._send(200, {"result": hits[: int(body.get("limit", 10))]})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self):
        self._thread.start()
        return self

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


class QdrantAdapterTests(unittest.TestCase):
    def test_qdrant_backend_is_created_upserted_and_searched(self):
        fake = FakeQdrant().start()
        settings, var_dir = make_settings()
        try:
            settings.qdrant_url = fake.url
            settings.qdrant_collection = "medagent_test_chunks"
            settings.qdrant_startup_wait = 3
            store = QdrantVectorStore(
                fake.url,
                settings.qdrant_collection,
                settings.embedding_dim,
                startup_wait=3,
            )
            kb = KnowledgeBase(settings, qdrant_store=store)
            self.assertEqual(kb.vector_backend, "qdrant")
            self.assertEqual(kb.qdrant_error, "")
            self.assertTrue(fake.created)
            self.assertEqual(fake.create_body["vectors"]["size"], 384)
            self.assertEqual(len(fake.points), len(kb.chunks))

            results = kb.search(
                "一天吃几次",
                top_k=3,
                drug_ids=["ibuprofen-sr-capsules"],
                sections=["dosage"],
            )
            self.assertGreaterEqual(fake.search_calls, 1)
            self.assertTrue(results)
            self.assertEqual(results[0].chunk.section, "dosage")
            self.assertIn("一日2次", results[0].chunk.text)
            citation = kb.citation(results[0].chunk.chunk_id, "E1")
            self.assertTrue(citation["approval_number"])
            self.assertEqual(citation["version_date"], "2025-10-01")
        finally:
            fake.close()
            shutil.rmtree(var_dir, ignore_errors=True)

    def test_qdrant_search_failure_falls_back_to_local_vectors(self):
        fake = FakeQdrant().start()
        settings, var_dir = make_settings()
        try:
            settings.qdrant_url = fake.url
            settings.qdrant_collection = "medagent_test_fallback"
            settings.qdrant_startup_wait = 3
            store = QdrantVectorStore(
                fake.url,
                settings.qdrant_collection,
                settings.embedding_dim,
                startup_wait=3,
            )
            kb = KnowledgeBase(settings, qdrant_store=store)
            self.assertEqual(kb.vector_backend, "qdrant")

            fake.close()
            results = kb.search(
                "一天吃几次",
                top_k=2,
                drug_ids=["ibuprofen-sr-capsules"],
                sections=["dosage"],
            )
            self.assertTrue(results)
            self.assertEqual(results[0].chunk.section, "dosage")
            self.assertEqual(kb.vector_backend, "local-hashing")
            self.assertTrue(kb.qdrant_error)
        finally:
            shutil.rmtree(var_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

