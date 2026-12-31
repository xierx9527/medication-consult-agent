from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from support import ROOT, cleanup, make_settings

from medagent.config import load_dotenv_file
from medagent.embeddings import embed_text
from medagent.knowledge import KnowledgeBase
from medagent.model_clients import (
    ModelClientError,
    OpenAICompatibleChatModel,
    OpenAICompatibleEmbeddingProvider,
    build_chat_model,
    build_embedding_provider,
    parse_intent_content,
)
from medagent.server import Application


class FakeOpenAI:
    """In-process OpenAI-compatible stand-in for chat and embedding endpoints."""

    def __init__(self, embedding_dim: int = 8):
        self.embedding_dim = embedding_dim
        self.chat_content = '{"intent":"dosage"}'
        self.chat_status = 200
        self.embedding_status = 200
        self.chat_requests: list[dict] = []
        self.embedding_requests: list[dict] = []
        self.auth_headers: set[str] = set()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                return

            def _send(self, status: int, payload: dict):
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                return json.loads(raw.decode("utf-8") or "{}")

            def do_POST(self):  # noqa: N802
                path = urllib.parse.urlsplit(self.path).path
                body = self._read_json()
                auth = self.headers.get("Authorization", "")
                fake.auth_headers.add(auth)
                if path == "/v1/chat/completions":
                    fake.chat_requests.append(body)
                    if fake.chat_status != 200:
                        self._send(
                            fake.chat_status,
                            {
                                "error": {
                                    "message": f"Incorrect API key provided: {auth}",
                                    "type": "invalid_request_error",
                                    "code": "invalid_api_key",
                                }
                            },
                        )
                        return
                    self._send(
                        200,
                        {
                            "id": "chatcmpl-test",
                            "object": "chat.completion",
                            "model": body.get("model", ""),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": fake.chat_content,
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                        },
                    )
                    return
                if path == "/v1/embeddings":
                    fake.embedding_requests.append(body)
                    if fake.embedding_status != 200:
                        self._send(
                            fake.embedding_status,
                            {
                                "error": {
                                    "message": f"Rejected credential {auth}",
                                    "type": "server_error",
                                    "code": "embedding_failed",
                                }
                            },
                        )
                        return
                    inputs = body.get("input")
                    if not isinstance(inputs, list):
                        inputs = [inputs]
                    data = [
                        {
                            "object": "embedding",
                            "index": index,
                            "embedding": embed_text(str(text), fake.embedding_dim),
                        }
                        for index, text in enumerate(inputs)
                    ]
                    self._send(
                        200,
                        {
                            "object": "list",
                            "model": body.get("model", ""),
                            "data": data,
                        },
                    )
                    return
                self._send(404, {"error": {"message": "not found"}})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def base_url(self) -> str:
        return f"{self.url}/v1"

    def start(self):
        self._thread.start()
        return self

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _label(slug: str) -> dict:
    path = ROOT / "data" / "labels" / f"{slug}.json"
    return json.loads(path.read_text(encoding="utf-8"))


class ChatModelTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOpenAI().start()

    def tearDown(self):
        self.fake.close()

    def test_chat_request_parses_allowed_intent(self):
        model = OpenAICompatibleChatModel(
            self.fake.base_url, "test-chat", "test-key", timeout=2
        )
        intent = model.classify_intent("布洛芬缓释胶囊怎么用")
        self.assertEqual(intent, "dosage")
        request = self.fake.chat_requests[0]
        self.assertEqual(request["model"], "test-chat")
        self.assertEqual(request["temperature"], 0)
        self.assertEqual(
            request["messages"][1]["content"], "布洛芬缓释胶囊怎么用"
        )
        self.assertIn("不回答医学问题", request["messages"][0]["content"])
        self.assertIn("general", request["messages"][0]["content"])
        self.assertEqual(self.fake.auth_headers, {"Bearer test-key"})

    def test_chat_model_cannot_select_safety_labels(self):
        self.fake.chat_content = '{"intent":"emergency"}'
        model = OpenAICompatibleChatModel(self.fake.base_url, "test-chat", "test-key")
        with self.assertRaises(ModelClientError):
            model.classify_intent("这个药怎么吃")
        with self.assertRaises(ModelClientError):
            parse_intent_content('{"intent":"dose_change"}')

    def test_chat_http_error_does_not_expose_provider_body(self):
        self.fake.chat_status = 401
        model = OpenAICompatibleChatModel(self.fake.base_url, "test-chat", "test-key")
        with self.assertRaises(ModelClientError) as caught:
            model.classify_intent("这个药怎么吃")
        message = str(caught.exception)
        self.assertIn("401", message)
        self.assertIn("invalid_api_key", message)
        self.assertNotIn("test-key", message)

    def test_parse_fenced_intent_json(self):
        self.assertEqual(
            parse_intent_content('```json\n{"intent":"storage"}\n```'), "storage"
        )


class EmbeddingModelTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOpenAI(embedding_dim=8).start()

    def tearDown(self):
        self.fake.close()

    def test_batches_normalizes_and_infers_dimension(self):
        provider = OpenAICompatibleEmbeddingProvider(
            self.fake.base_url,
            "test-embed",
            "test-key",
            timeout=2,
            batch_size=2,
        )
        vectors = provider.embed_documents(["布洛芬", "对乙酰氨基酚", "阿莫西林"])
        self.assertEqual(len(vectors), 3)
        self.assertEqual(provider.dimension, 8)
        self.assertTrue(all(len(vector) == 8 for vector in vectors))
        self.assertAlmostEqual(sum(value * value for value in vectors[0]), 1.0, places=5)
        self.assertEqual([len(item["input"]) for item in self.fake.embedding_requests], [2, 1])
        self.assertEqual(self.fake.auth_headers, {"Bearer test-key"})

    def test_dimension_mismatch_is_rejected(self):
        provider = OpenAICompatibleEmbeddingProvider(
            self.fake.base_url, "test-embed", "test-key", dimension=5
        )
        with self.assertRaises(ModelClientError):
            provider.embed_query("布洛芬")

    def test_embedding_error_does_not_expose_provider_body(self):
        self.fake.embedding_status = 401
        provider = OpenAICompatibleEmbeddingProvider(
            self.fake.base_url, "test-embed", "test-key"
        )
        with self.assertRaises(ModelClientError) as caught:
            provider.embed_documents(["布洛芬"])
        self.assertNotIn("test-key", str(caught.exception))


class KnowledgeBaseModelTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOpenAI(embedding_dim=8).start()
        self.settings, self.var_dir = make_settings()
        self.labels = {
            "amoxicillin-capsules": _label("amoxicillin-capsules"),
            "ibuprofen-sr-capsules": _label("ibuprofen-sr-capsules"),
        }

    def tearDown(self):
        self.fake.close()
        shutil.rmtree(self.var_dir, ignore_errors=True)

    def _external_settings(self):
        self.settings.embed_base_url = self.fake.base_url
        self.settings.embed_model = "test-embed"
        self.settings.embed_api_key = "test-key"
        self.settings.embed_batch_size = 16
        return self.settings

    def test_knowledge_base_uses_external_embedding_provider(self):
        settings = self._external_settings()
        kb = KnowledgeBase(settings, labels=self.labels)
        self.assertEqual(kb.dim, 8)
        self.assertEqual(kb.embedding_provider.kind, "openai-compatible")
        self.assertEqual(kb.vector_backend, "local-external")
        self.assertEqual(kb.embedding_error, "")
        results = kb.search(
            "一天吃几次",
            top_k=3,
            drug_ids=["ibuprofen-sr-capsules"],
            sections=["dosage"],
        )
        self.assertTrue(results)
        self.assertIn("一日2次", results[0].chunk.text)
        self.assertGreaterEqual(len(self.fake.embedding_requests), 2)
        stats = kb.stats()
        self.assertEqual(stats["embedding_provider"], "openai-compatible")
        self.assertEqual(stats["embedding_model"], "test-embed")
        self.assertEqual(stats["embedding_dim"], 8)
        self.assertEqual(stats["embedding_error"], "")
        self.assertEqual(self.fake.auth_headers, {"Bearer test-key"})

    def test_embedding_failure_at_startup_falls_back_to_hashing(self):
        self.fake.embedding_status = 500
        kb = KnowledgeBase(self._external_settings(), labels=self.labels)
        self.assertEqual(kb.embedding_provider.kind, "hashing")
        self.assertEqual(kb.dim, 384)
        self.assertEqual(kb.vector_backend, "local-hashing")
        self.assertIn("local hashing fallback", kb.embedding_error)
        self.assertTrue(
            kb.search(
                "一天吃几次",
                drug_ids=["ibuprofen-sr-capsules"],
                sections=["dosage"],
            )
        )
        self.assertEqual(kb.stats()["embedding_provider"], "hashing")

    def test_query_embedding_failure_degrades_to_lexical(self):
        settings = self._external_settings()
        kb = KnowledgeBase(settings, labels=self.labels)
        self.fake.embedding_status = 500
        results = kb.search(
            "一天吃几次",
            drug_ids=["ibuprofen-sr-capsules"],
            sections=["dosage"],
        )
        self.assertTrue(results)
        self.assertEqual(results[0].vector_rank, 0)
        self.assertEqual(
            kb.search(
                "一天吃几次",
                drug_ids=["ibuprofen-sr-capsules"],
                sections=["dosage"],
                mode="vector",
            ),
            [],
        )


class ModelOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOpenAI().start()
        self.settings, self.var_dir = make_settings()
        self.settings.chat_base_url = self.fake.base_url
        self.settings.chat_model = "test-chat"
        self.settings.chat_api_key = "test-key"

    def tearDown(self):
        self.fake.close()

    def test_model_intent_is_used_but_safety_returns_skip_model(self):
        app = Application(self.settings)
        try:
            first = app.orchestrator.handle_chat(
                "布洛芬缓释胶囊怎么用", "model-intent-0001"
            )
            self.assertEqual(first["intent"], "dosage")
            self.assertEqual(len(self.fake.chat_requests), 1)
            self.assertTrue(
                any(
                    step["tool"] == "chat_model" and step["status"] == "ok"
                    for step in first["trace"]
                )
            )
            self.assertTrue(
                any(
                    block["kind"] == "label_fact" and "一日2次" in block["text"]
                    for block in first["answer"]["blocks"]
                )
            )
            refusal = app.orchestrator.handle_chat(
                "我想把剂量加倍好得快", "model-intent-0002"
            )
            self.assertEqual(refusal["intent"], "dose_change")
            emergency = app.orchestrator.handle_chat(
                "我吃了20片布洛芬", "model-intent-0003"
            )
            self.assertEqual(emergency["intent"], "emergency")
            self.assertEqual(len(self.fake.chat_requests), 1)
        finally:
            cleanup(app, self.var_dir)

    def test_model_failure_falls_back_to_deterministic_intent(self):
        self.fake.chat_status = 500
        app = Application(self.settings)
        try:
            response = app.orchestrator.handle_chat(
                "布洛芬缓释胶囊怎么用", "model-fallback-0001"
            )
            self.assertEqual(response["intent"], "general")
            self.assertTrue(
                any(
                    step["tool"] == "chat_model" and step["status"] == "warn"
                    for step in response["trace"]
                )
            )
            self.assertTrue(
                any(block["kind"] == "label_fact" for block in response["answer"]["blocks"])
            )
        finally:
            cleanup(app, self.var_dir)


class ModelConfigurationTests(unittest.TestCase):
    def test_defaults_keep_deterministic_mode(self):
        settings, var_dir = make_settings()
        try:
            self.assertIsNone(build_chat_model(settings))
            self.assertEqual(build_embedding_provider(settings).kind, "hashing")
        finally:
            shutil.rmtree(var_dir, ignore_errors=True)

    def test_api_keys_are_hidden_from_settings_repr(self):
        settings, var_dir = make_settings()
        try:
            settings.chat_api_key = "chat-secret-value"
            settings.embed_api_key = "embed-secret-value"
            rendered = repr(settings)
            self.assertNotIn("chat-secret-value", rendered)
            self.assertNotIn("embed-secret-value", rendered)
        finally:
            shutil.rmtree(var_dir, ignore_errors=True)

    def test_embedding_key_only_falls_back_for_same_base_url(self):
        settings, var_dir = make_settings()
        try:
            settings.chat_base_url = "https://chat.example.test/v1"
            settings.chat_api_key = "chat-secret"
            settings.embed_model = "embed-test"
            settings.embed_base_url = "https://chat.example.test/v1"
            self.assertEqual(settings.resolved_embed_api_key, "chat-secret")

            settings.embed_base_url = "https://embed.example.test/v1"
            self.assertEqual(settings.resolved_embed_api_key, "")

            settings.embed_api_key = "embed-secret"
            self.assertEqual(settings.resolved_embed_api_key, "embed-secret")
        finally:
            shutil.rmtree(var_dir, ignore_errors=True)

    def test_dotenv_loader_preserves_existing_environment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / ".env"
            path.write_text(
                "\n".join(
                    [
                        "# comment",
                        "export MEDAGENT_CHAT_MODEL='gpt-test'",
                        "MEDAGENT_EMBED_MODEL=embed-test # inline comment",
                        "OPENAI_API_KEY=from-file",
                    ]
                ),
                encoding="utf-8",
            )
            env = {"OPENAI_API_KEY": "already-set"}
            load_dotenv_file(path, env)
            self.assertEqual(env["OPENAI_API_KEY"], "already-set")
            self.assertEqual(env["MEDAGENT_CHAT_MODEL"], "gpt-test")
            self.assertEqual(env["MEDAGENT_EMBED_MODEL"], "embed-test")


if __name__ == "__main__":
    unittest.main()
