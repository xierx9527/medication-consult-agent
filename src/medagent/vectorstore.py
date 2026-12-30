"""Minimal Qdrant REST client (stdlib-only) used when QDRANT_URL is set."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Iterable

logger = logging.getLogger(__name__)
_POINT_NAMESPACE = uuid.UUID("8f0ad3a5-6c02-4f9d-8a8e-4a43f6f3f0a1")


class QdrantError(RuntimeError):
    pass


class QdrantVectorStore:
    def __init__(
        self,
        url: str,
        collection: str,
        dim: int,
        timeout: float = 4.0,
        startup_wait: float = 20.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection = collection
        self.dim = dim
        self.timeout = timeout
        self.startup_wait = startup_wait
        self._opener = urllib.request.build_opener()

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        timeout: float | None = None,
        allow_404: bool = False,
    ) -> dict:
        data = None
        headers = {"Accept": "application/json", "User-Agent": "medication-consult-agent/0.1"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.url + path, data=data, headers=headers, method=method
        )
        try:
            with self._opener.open(request, timeout=timeout or self.timeout) as response:
                body = response.read().decode("utf-8", "replace")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            if allow_404 and exc.code == 404:
                return {"_status": 404}
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise QdrantError(f"Qdrant {method} {path} -> HTTP {exc.code}: {detail}") from exc
        except Exception as exc:  # noqa: BLE001
            raise QdrantError(f"Qdrant {method} {path} failed: {exc}") from exc

    def wait_until_ready(self) -> bool:
        deadline = time.monotonic() + max(0.0, self.startup_wait)
        while True:
            try:
                self._request("GET", "/collections", timeout=min(self.timeout, 3.0))
                return True
            except QdrantError:
                if time.monotonic() >= deadline:
                    return False
                time.sleep(1.0)

    def recreate(self, points: Iterable[dict]) -> None:
        self._request("DELETE", f"/collections/{self.collection}", allow_404=True)
        self._request(
            "PUT",
            f"/collections/{self.collection}",
            {
                "vectors": {
                    "size": self.dim,
                    "distance": "Cosine",
                }
            },
        )
        batch: list[dict] = []
        for point in points:
            batch.append(point)
            if len(batch) >= 64:
                self._upsert(batch)
                batch = []
        if batch:
            self._upsert(batch)

    def _upsert(self, batch: list[dict]) -> None:
        self._request(
            "PUT",
            f"/collections/{self.collection}/points?wait=true",
            {"points": batch},
            timeout=max(self.timeout, 10.0),
        )

    def point_id(self, chunk_id: str) -> str:
        return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))

    def search(
        self,
        vector: list[float],
        limit: int,
        drug_ids: list[str] | None = None,
        sections: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        conditions: list[dict] = []
        if drug_ids:
            conditions.append({"key": "drug_id", "match": {"any": list(drug_ids)}})
        if sections:
            conditions.append({"key": "section", "match": {"any": list(sections)}})
        body: dict = {
            "vector": vector,
            "limit": max(1, int(limit)),
            "with_payload": True,
            "with_vector": False,
        }
        if conditions:
            body["filter"] = {"must": conditions}
        result = self._request(
            "POST",
            f"/collections/{self.collection}/points/search",
            body,
            timeout=max(self.timeout, 6.0),
        )
        hits: list[tuple[str, float]] = []
        for item in result.get("result", []):
            payload = item.get("payload") or {}
            chunk_id = payload.get("chunk_id")
            if chunk_id:
                hits.append((chunk_id, float(item.get("score", 0.0))))
        return hits


def encode_names(names: list[str]) -> str:
    return ",".join(urllib.parse.quote(name) for name in names)

