from __future__ import annotations

import importlib.util
import json
import threading
import unittest
import urllib.error
import urllib.request

from support import ROOT

from medagent.model_clients import OpenAICompatibleEmbeddingProvider


def _load_server_module():
    path = ROOT / "scripts" / "local_embedding_server.py"
    spec = importlib.util.spec_from_file_location("local_embedding_server", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load local embedding server module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeEmbeddingBackend:
    model_name = "fake-bge"
    dimension = 2

    def encode_documents(self, texts):
        return [
            [0.6, 0.8] if "布洛芬" in text else [0.0, 1.0]
            for text in texts
        ]


class LocalEmbeddingServerTests(unittest.TestCase):
    def setUp(self):
        self.module = _load_server_module()
        self.server = self.module.make_server(FakeEmbeddingBackend(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_openai_embedding_client_and_health_endpoints(self):
        provider = OpenAICompatibleEmbeddingProvider(
            self.base_url, "fake-bge", timeout=2
        )
        vectors = provider.embed_documents(["布洛芬", "阿莫西林"])
        self.assertEqual(provider.dimension, 2)
        self.assertEqual(len(vectors), 2)
        self.assertAlmostEqual(vectors[0][0], 0.6, places=5)
        self.assertAlmostEqual(vectors[0][1], 0.8, places=5)
        self.assertAlmostEqual(vectors[1][1], 1.0, places=5)

        with urllib.request.urlopen(
            self.base_url.replace("/v1", "") + "/health", timeout=2
        ) as response:
            health = json.loads(response.read())
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["model"], "fake-bge")
        self.assertEqual(health["dimension"], 2)

        with urllib.request.urlopen(self.base_url + "/models", timeout=2) as response:
            models = json.loads(response.read())
        self.assertEqual([item["id"] for item in models["data"]], ["fake-bge"])

    def test_invalid_input_is_rejected(self):
        request = urllib.request.Request(
            self.base_url + "/embeddings",
            data=json.dumps({"model": "fake-bge", "input": 123}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=2)
        self.assertEqual(caught.exception.code, 400)
        payload = json.loads(caught.exception.read())
        self.assertIn("input", payload["error"]["message"])


if __name__ == "__main__":
    unittest.main()
