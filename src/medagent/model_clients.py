"""Optional OpenAI-compatible model clients (stdlib-only).

The chat model has bounded roles: intent classification, proposing arguments
for locally validated tools, selecting IDs of already verified sentences for a
short summary, and drafting alias candidates for offline human review. It never
produces label facts, free-form final answers, doses, or safety decisions. The
embedding client only supplies vectors; retrieval and citation checks remain
local.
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
from .label_extract import SECTION_LABELS

logger = logging.getLogger(__name__)


class ModelClientError(RuntimeError):
    pass


class ChatModel(Protocol):
    provider: str
    model: str

    def classify_intent(self, message: str) -> str:
        ...

    def propose_tool(
        self,
        message: str,
        allowed_tools: Sequence[str],
        recognized_drugs: Sequence[dict],
    ) -> dict | None:
        ...

    def select_summary_sentences(
        self, message: str, candidates: Sequence[dict]
    ) -> list[int]:
        ...

    def suggest_aliases(self, drug_context: dict) -> list[dict]:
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


def _tool_planner_prompt(
    allowed_tools: Sequence[str], recognized_drugs: Sequence[dict]
) -> str:
    schemas = {
        "drug_search": '{"query":"..."}',
        "knowledge_base_search": (
            '{"query":"...","sections":["dosage"],"top_k":1-5}'
        ),
        "interaction_check": '{"drug_ids":["必须来自已识别药品列表"]}',
        "dose_unit_convert": (
            '{"value":"原消息中的数字","from_unit":"原消息中的单位","to_unit":"原消息中的目标单位"}'
        ),
        "medication_reminder": (
            '{"action":"create","drug_id":"已识别药品","times":["HH:MM"],"note":"可选"}'
        ),
    }
    allowed = [name for name in allowed_tools if name in schemas]
    allowed_lines = "\n".join(f"- {name}: arguments {schemas[name]}" for name in allowed)
    recognized = "\n".join(
        f"- {item.get('drug_id', '')}: {item.get('generic_name', '')}"
        for item in recognized_drugs
    ) or "（无）"
    sections = "、".join(f"{key}（{value}）" for key, value in SECTION_LABELS.items())
    return (
        "你是用药说明书助手的工具参数建议器。你不直接执行工具，不回答医学问题，"
        "不生成说明书事实、剂量或治疗建议。\n"
        "只能从下列允许工具中选择一个，并只给出结构化 arguments：\n"
        f"{allowed_lines}\n"
        "规则：1）不明确或不需要工具时返回 {\"tool\":null}；"
        "2）knowledge_base_search 的 sections 只能从以下章节键选择："
        f"{sections}；top_k 为 1 到 5；"
        "如果允许工具中有 knowledge_base_search 且用户在询问说明书内容，应优先提出该工具；"
        "3）dose_unit_convert 只能提取用户原话中已经明确写出的数值、来源单位和目标单位，"
        "不得自行计算剂量、换算或补数值；"
        "4）interaction_check 的 drug_ids 只能来自下面的已识别药品；"
        "5）medication_reminder 的 times 只能是用户原话中明确写出的 HH:MM；"
        "6）只输出一个 JSON 对象，不要输出解释或 Markdown。\n"
        f"已识别药品：\n{recognized}"
    )


def _summary_system_prompt(candidates: Sequence[dict]) -> str:
    lines = "\n".join(
        f"[{item.get('id')}] ({item.get('source_title', '')}) {item.get('text', '')}"
        for item in candidates
    )
    return (
        "你是用药说明书助手的受控摘要选择器。你只能从下面的候选句子 ID 中，"
        "选择最多 2 句最直接回答用户问题的原文；不得改写、拼接新句或补充任何医学事实。\n"
        "如果候选中没有直接相关的句子，返回 {\"sentence_ids\":[]}。\n"
        "只输出 JSON 对象，例如 {\"sentence_ids\":[1,3]}，不要输出解释或 Markdown。\n"
        f"候选句子：\n{lines}"
    )


def _alias_suggestion_prompt() -> str:
    return (
        "你是药品别名候选建议器。你的输出仅供离线人工审核，不会被自动写入知识库。"
        "只根据提供的说明书名称字段，提出可能的商品名、成分名、英文名或常见名称变体候选；"
        "不回答医学问题，不提供适应证、用法、剂量或安全性结论。\n"
        "每项给出 text、type（只能是 english、ingredient、brand、trade）和 basis"
        "（简短说明来源字段或命名依据）。不确定的不要输出。\n"
        "只输出 JSON 对象，例如 "
        "{\"aliases\":[{\"text\":\"...\",\"type\":\"brand\",\"basis\":\"...\"}]}，"
        "不要输出解释或 Markdown。"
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


def _extract_json_object(content: str) -> dict:
    text = (content or "").strip()
    if not text:
        raise ModelClientError("Chat model returned empty content")
    candidates: list[str] = []
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fenced:
        candidates.append(fenced.group(1))
    candidates.append(text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            return payload
    raise ModelClientError("Chat model returned a non-JSON object")


def parse_tool_plan_content(content: str) -> dict | None:
    payload = _extract_json_object(content)
    tool = payload.get("tool")
    if tool is None:
        return None
    arguments = payload.get("arguments")
    if not isinstance(tool, str) or not isinstance(arguments, dict):
        raise ModelClientError("Chat model returned an invalid tool proposal")
    return {"tool": tool, "arguments": arguments}


def parse_sentence_id_content(content: str) -> list[int]:
    payload = _extract_json_object(content)
    ids = payload.get("sentence_ids")
    if not isinstance(ids, list) or len(ids) > 2:
        raise ModelClientError("Chat model returned an invalid sentence selection")
    for value in ids:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ModelClientError("Chat model returned non-integer sentence IDs")
    if len(set(ids)) != len(ids):
        raise ModelClientError("Chat model returned duplicate sentence IDs")
    return ids


def parse_alias_suggestions_content(content: str) -> list[dict]:
    payload = _extract_json_object(content)
    items = payload.get("aliases")
    if not isinstance(items, list):
        raise ModelClientError("Chat model returned an invalid alias suggestion list")
    allowed_types = {"english", "ingredient", "brand", "trade"}
    result: list[dict] = []
    seen: set[str] = set()
    for item in items[:16]:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        alias_type = item.get("type")
        if not isinstance(text, str) or not isinstance(alias_type, str):
            continue
        text = text.strip()
        if not 2 <= len(text) <= 80 or alias_type not in allowed_types:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        basis = item.get("basis", "")
        if not isinstance(basis, str):
            basis = ""
        result.append({"text": text, "type": alias_type, "basis": basis.strip()[:200]})
        if len(result) >= 8:
            break
    return result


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
        max_tokens: int = 1024,
    ) -> None:
        if not model:
            raise ValueError("chat model name is required")
        self.base_url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = max(0.5, float(timeout))
        self.max_tokens = max(8, min(int(max_tokens), 4096))

    def classify_intent(self, message: str) -> str:
        content = self._complete(_chat_system_prompt(), message)
        return parse_intent_content(content)

    def propose_tool(
        self,
        message: str,
        allowed_tools: Sequence[str],
        recognized_drugs: Sequence[dict],
    ) -> dict | None:
        content = self._complete(
            _tool_planner_prompt(allowed_tools, recognized_drugs), message
        )
        return parse_tool_plan_content(content)

    def select_summary_sentences(
        self, message: str, candidates: Sequence[dict]
    ) -> list[int]:
        content = self._complete(
            _summary_system_prompt(candidates), message
        )
        return parse_sentence_id_content(content)

    def suggest_aliases(self, drug_context: dict) -> list[dict]:
        content = self._complete(
            _alias_suggestion_prompt(),
            json.dumps(drug_context, ensure_ascii=False),
        )
        return parse_alias_suggestions_content(content)

    def _complete(self, system_prompt: str, user_content: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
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
        return _chat_content(response)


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
