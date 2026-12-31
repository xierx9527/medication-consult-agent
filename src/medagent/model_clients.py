"""Optional OpenAI-compatible model clients (stdlib-only).

The chat model is deliberately limited to query-intent classification. It never
produces label facts, final answers, doses, or safety decisions. The embedding
client only supplies vectors; retrieval and citation checks remain local.
"""

from __future__ import annotations

import json
import logging
import math
import re
import urllib.error
import urllib.request
from typing import Any, Protocol, Sequence

from .config import DEFAULT_OPENAI_BASE_URL, Settings
from .embeddings import EmbeddingProvider, HashingEmbeddingProvider

logger = logging.getLogger(__name__)


class ModelClientError(RuntimeError):
    pass


class ChatModel(Protocol):
    provider: str
    model: str

    def classify_intent(self, message: str) -> str:
        ...


# Reminder and all safety decisions are intentionally not model-selectable.
INTENT_LABELS: dict[str, str] = {
    "indication": "询问药品的适应证、能治什么、用途",
    "dosage": "询问用法用量、频次、每次用多少、服用时间或疗程",
    "contraindication": "询问禁忌、禁用、慎用或什么情况不能服用",
    "precautions": "询问注意事项、不良反应、副作用或风险",
    "interaction": "询问两种药能否合用、相互作用、配伍或服用间隔",
    "storage": "询问贮藏、保存、冷藏、有效期或过期",
    "population": "询问孕期/哺乳期、儿童、老年人、肝肾功能异常等人群用药",
    "general": "笼统要求查看/介绍说明书，或无法归入以上类别",
}


def _chat_system_prompt() -> str:
    labels = "\n".join(f"- {name}: {description}" for name, description in INTENT_LABELS.items())
    return (
        "你是用药说明书助手的查询意图分类器。你只做意图分类，"
        "不回答医学问题，不推荐药品，不提供剂量、诊断或治疗建议。\n"
        "从以下标签中选择且只选择一个：\n"
        f"{labels}\n"
        "如果用户只是笼统地要求看说明书、介绍或说明，返回 general。\n"
        '只输出一个 JSON 对象，例如 {"intent":"dosage"}，不要输出解释或 Markdown。'
    )


def _post_json(
    url: str, payload: dict[str, Any], api_key: str, timeout: float
) -> dict[str, Any]:
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "medication-consult-agent/0.1",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        code = ""
        try:
            error = json.loads(exc.read().decode("utf-8", "replace")).get("error") or {}
            code = str(error.get("code") or error.get("type") or "")
        except Exception:  # noqa: BLE001
            code = ""
        suffix = f" ({code})" if code else ""
        # Do not include the provider response body: some providers echo part
        # of the submitted credential in authentication errors.
        raise ModelClientError(f"OpenAI-compatible request failed: HTTP {exc.code}{suffix}") from exc
    except Exception as exc:  # noqa: BLE001
        raise ModelClientError(
            f"OpenAI-compatible request failed: {type(exc).__name__}"
        ) from exc
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise ModelClientError("OpenAI-compatible response was not valid JSON") from exc
    if not isinstance(data, dict):
        raise ModelClientError("OpenAI-compatible response was not a JSON object")
    return data


def _chat_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelClientError("Chat model response contained no choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if (
                isinstance(item, dict)
                and item.get("type") in ("text", "output_text")
                and isinstance(item.get("text"), str)
            ):
                parts.append(item["text"])
        if parts:
            return "".join(parts)
    raise ModelClientError("Chat model response contained no text content")


def parse_intent_content(content: str) -> str:
    text = (content or "").strip()
    if not text:
        raise ModelClientError("Chat model returned an empty intent")
    candidate = text
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fenced:
        candidate = fenced.group(1)
    labels: list[str] = []
    try:
        payload = json.loads(candidate)
    except ValueError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("intent"), str):
        labels.append(payload["intent"])
    if not labels:
        match = re.search(r'"intent"\s*:\s*"([A-Za-z_]+)"', text)
        if match:
            labels.append(match.group(1))
    if not labels:
        plain = text.strip().strip("\"'").lower()
        if plain in INTENT_LABELS:
            labels.append(plain)
    for label in labels:
        normalized = label.strip().lower()
        if normalized in INTENT_LABELS:
            return normalized
    raise ModelClientError("Chat model returned an unsupported intent")


def _normalize(vector: Sequence[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        return values
    return [value / norm for value in values]


class OpenAICompatibleChatModel:
    provider = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 10.0,
        max_tokens: int = 40,
    ) -> None:
        if not model:
            raise ValueError("chat model name is required")
        self.base_url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = max(0.5, float(timeout))
        self.max_tokens = max(8, min(int(max_tokens), 512))

    def classify_intent(self, message: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _chat_system_prompt()},
                {"role": "user", "content": message},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        response = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            self.api_key,
            self.timeout,
        )
        return parse_intent_content(_chat_content(response))


class OpenAICompatibleEmbeddingProvider:
    kind = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 30.0,
        batch_size: int = 32,
        dimension: int = 0,
    ) -> None:
        if not model:
            raise ValueError("embedding model name is required")
        self.base_url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = max(0.5, float(timeout))
        self.batch_size = max(1, min(int(batch_size), 2048))
        self.dimension = max(0, int(dimension))

    def _embed_batch(self, inputs: Sequence[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": list(inputs)}
        response = _post_json(
            f"{self.base_url}/embeddings",
            payload,
            self.api_key,
            self.timeout,
        )
        items = response.get("data")
        if not isinstance(items, list) or len(items) != len(inputs):
            raise ModelClientError("Embedding response count did not match input")
        try:
            items = sorted(items, key=lambda item: int(item.get("index", 0)))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ModelClientError("Embedding response had an invalid index") from exc
        vectors: list[list[float]] = []
        for item in items:
            if not isinstance(item, dict):
                raise ModelClientError("Embedding response item was invalid")
            embedding = item.get("embedding")
            if not isinstance(embedding, list) or not embedding:
                raise ModelClientError("Embedding response contained no vector")
            try:
                vector = [float(value) for value in embedding]
            except (TypeError, ValueError) as exc:
                raise ModelClientError("Embedding vector contained a non-number") from exc
            if self.dimension == 0:
                self.dimension = len(vector)
            elif len(vector) != self.dimension:
                raise ModelClientError(
                    f"Embedding dimension {len(vector)} did not match configured {self.dimension}"
                )
            vectors.append(_normalize(vector))
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = max(1, self.batch_size)
        for start in range(0, len(texts), batch_size):
            vectors.extend(self._embed_batch(texts[start:start + batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


def build_chat_model(settings: Settings) -> ChatModel | None:
    if not settings.chat_model_enabled:
        return None
    return OpenAICompatibleChatModel(
        base_url=settings.chat_base_url or DEFAULT_OPENAI_BASE_URL,
        model=settings.chat_model,
        api_key=settings.chat_api_key,
        timeout=settings.chat_timeout,
        max_tokens=settings.chat_max_tokens,
    )


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if not settings.external_embedding_enabled:
        return HashingEmbeddingProvider(settings.embedding_dim)
    return OpenAICompatibleEmbeddingProvider(
        base_url=settings.resolved_embed_base_url,
        model=settings.embed_model,
        api_key=settings.resolved_embed_api_key,
        timeout=settings.embed_timeout,
        batch_size=settings.embed_batch_size,
        dimension=settings.embed_dim,
    )
