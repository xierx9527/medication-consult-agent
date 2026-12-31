#!/usr/bin/env python3
r"""Optional local OpenAI-compatible embeddings server for sentence-transformers.

The main application keeps zero third-party runtime dependencies. This separate
sidecar runs in a dedicated environment that has ``torch`` and
``sentence-transformers`` installed:

    <python-with-sentence-transformers> scripts/local_embedding_server.py \
        --model-path D:\models\bge-small-zh-v1.5 --port 8010

It exposes ``POST /v1/embeddings``, ``GET /v1/models`` and ``GET /health``.
It binds to localhost by default and is intended for local use only.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol, Sequence
from urllib.parse import urlsplit

logger = logging.getLogger("local_embedding_server")
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_INPUTS = 4096


class EmbeddingBackend(Protocol):
    model_name: str
    dimension: int

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class SentenceTransformerBackend:
    """Lazy adapter around a sentence-transformers model."""

    def __init__(self, model_path: str, device: str = "auto", model_name: str = "") -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on the sidecar env
            raise SystemExit(
                "sentence-transformers/torch are not installed in this Python. "
                "Run this optional sidecar with an environment that has them."
            ) from exc

        resolved_device = device
        if resolved_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(model_path, device=resolved_device)
        self.model_name = model_name or Path(model_path).name
        get_dimension = getattr(self._model, "get_embedding_dimension", None)
        if callable(get_dimension):
            dimension = get_dimension()
        else:  # sentence-transformers < 5.x
            dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None:
            probe = self._model.encode(
                ["probe"],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            dimension = int(probe.shape[1])
        self.dimension = int(dimension)

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in vector] for vector in vectors]


class LocalEmbeddingServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        backend: EmbeddingBackend,
        model_name: str | None = None,
    ) -> None:
        self.backend = backend
        self.model_name = model_name or backend.model_name
        self._encode_lock = threading.Lock()
        super().__init__(address, EmbeddingHandler)


class EmbeddingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MedAgentLocalEmbedding/1.0"

    def log_message(self, format, *args) -> None:  # noqa: A002
        # Keep request logging minimal; never log request bodies.
        logger.info("%s %s", self.command, urlsplit(self.path).path)

    @property
    def _app(self) -> LocalEmbeddingServer:
        return self.server  # type: ignore[return-value]

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str, error_type: str = "invalid_request_error") -> None:
        self._send(status, {"error": {"message": message, "type": error_type}})

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length <= 0:
            raise ValueError("request body is required")
        if length > MAX_BODY_BYTES:
            raise ValueError("request body is too large")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("request body must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def do_GET(self):  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/health":
            self._send(
                200,
                {
                    "status": "ok",
                    "model": self._app.model_name,
                    "dimension": self._app.backend.dimension,
                },
            )
        elif path in ("/v1/models", "/models"):
            self._send(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self._app.model_name,
                            "object": "model",
                            "owned_by": "local",
                        }
                    ],
                },
            )
        else:
            self._error(404, "not found", "not_found_error")

    def do_POST(self):  # noqa: N802
        path = urlsplit(self.path).path
        if path not in ("/v1/embeddings", "/embeddings"):
            self._error(404, "not found", "not_found_error")
            return
        try:
            payload = self._read_json()
            raw_input = payload.get("input")
            if isinstance(raw_input, str):
                inputs = [raw_input]
            elif isinstance(raw_input, list) and all(isinstance(item, str) for item in raw_input):
                inputs = list(raw_input)
            else:
                raise ValueError("input must be a string or an array of strings")
            if len(inputs) > MAX_INPUTS:
                raise ValueError("too many inputs")
        except ValueError as exc:
            self._error(400, str(exc))
            return

        try:
            with self._app._encode_lock:
                vectors = self._app.backend.encode_documents(inputs)
        except Exception:  # noqa: BLE001
            logger.exception("embedding backend failed")
            self._error(500, "embedding backend failed", "server_error")
            return

        if len(vectors) != len(inputs):
            logger.error("backend returned the wrong number of vectors")
            self._error(500, "embedding backend returned the wrong number of vectors", "server_error")
            return
        data = []
        for index, vector in enumerate(vectors):
            data.append(
                {
                    "object": "embedding",
                    "index": index,
                    "embedding": vector,
                }
            )
        self._send(
            200,
            {
                "object": "list",
                "model": self._app.model_name,
                "data": data,
            },
        )


def make_server(
    backend: EmbeddingBackend,
    host: str = "127.0.0.1",
    port: int = 8010,
    model_name: str | None = None,
) -> LocalEmbeddingServer:
    return LocalEmbeddingServer((host, port), backend, model_name=model_name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Local sentence-transformers model directory")
    parser.add_argument("--model-name", default="", help="Model ID exposed by /v1/models")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Inference device (auto uses CUDA when available)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(f"Loading local embedding model: {args.model_path}", flush=True)
    backend = SentenceTransformerBackend(args.model_path, args.device, args.model_name)
    print(
        f"Ready: model={backend.model_name} dimension={backend.dimension} "
        f"http://{args.host}:{args.port}/v1",
        flush=True,
    )
    server = make_server(backend, host=args.host, port=args.port, model_name=args.model_name or None)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping local embedding server.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
