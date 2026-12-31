"""Multi-step, deterministic orchestration over label retrieval and safety tools."""

from __future__ import annotations

import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .answer_summary import (
    build_summary_block,
    build_summary_candidates,
    summary_covers_aspects,
    validate_summary_ids,
)
from .answers import AnswerBuilder
from .config import Settings
from .entities import DrugMatcher, RecognitionResult
from .guardrails import (
    GREETING_RE,
    MISSED_DOSE_RE,
    REMINDER_INTENT_RE,
    REMINDER_LIST_RE,
    RISK_TAG_LABELS,
    detect_label_aspects,
    detect_intent,
    emergency_reason,
    extract_reminder_times,
    high_risk_label_text,
    high_risk_tags,
    is_dose_change_request,
)
from .interactions import InteractionChecker
from .knowledge import KnowledgeBase
from .label_extract import label_holder
from .model_clients import INTENT_LABELS, ChatModel
from .reminders import ReminderError, ReminderStore
from .textutil import keyword_excerpt
from .tool_policy import (
    execute_dose_conversion,
    looks_like_conversion_request,
    validate_tool_plan,
)
from .units import detect_conversion_request

logger = logging.getLogger(__name__)

MODEL_SUMMARY_INTENTS = {
    "indication",
    "dosage",
    "contraindication",
    "precautions",
    "storage",
    "population",
    "general",
    "multi",
}
ASPECT_LABELS = {
    "indication": "适应证",
    "dosage": "用法用量",
    "contraindication": "禁忌",
    "precautions": "注意事项",
    "storage": "贮藏",
}
ASPECT_QUERY_HINTS = {
    "indication": "适应症 治疗什么 用途",
    "dosage": "用法用量 一次 一日 服用方法",
    "contraindication": "禁忌 禁用",
    "precautions": "注意事项 不良反应 副作用",
    "storage": "贮藏 保存",
}

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
EMERGENCY_SIGNS_TEXT = (
    "如出现呼吸困难、面唇或喉咙肿胀、严重皮疹、黑便或呕血、意识改变、晕厥等，"
    "请立即拨打 120 或前往急诊。"
)
RECOMMENDATION_RE = re.compile(
    r"推荐.{0,4}(?:药|用药)|吃什么药|用什么药|开(?:个|点)?药|买什么药|怎么治|该吃啥"
)
ADMIN_HINT_KEYWORDS = [
    "餐前",
    "餐后",
    "餐中",
    "空腹",
    "饭前",
    "饭后",
    "随餐",
    "与食物同服",
    "食物",
    "用水",
    "送服",
    "吞服",
    "整粒",
    "整片",
    "咀嚼",
]
OVERDOSE_KEYWORDS = ["过量", "超量", "严重不良反应", "立即就医", "急诊", "严重不适"]


class InputError(ValueError):
    pass


@dataclass
class SessionState:
    session_id: str
    last_drug_ids: list[str] = field(default_factory=list)
    last_focus_drug_id: str = ""
    updated_at: float = 0.0


class SessionStore:
    def __init__(self, ttl_seconds: float = 24 * 3600, max_sessions: int = 500):
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._data: dict[str, SessionState] = {}

    def _prune(self, now: float) -> None:
        expired = [
            key
            for key, state in self._data.items()
            if now - state.updated_at > self.ttl_seconds
        ]
        for key in expired:
            self._data.pop(key, None)
        if len(self._data) > self.max_sessions:
            oldest = sorted(self._data.items(), key=lambda item: item[1].updated_at)
            for key, _ in oldest[: len(self._data) - self.max_sessions]:
                self._data.pop(key, None)

    def get(self, session_id: str) -> SessionState:
        now = time.time()
        self._prune(now)
        state = self._data.get(session_id)
        if state is None:
            state = SessionState(session_id=session_id, updated_at=now)
            self._data[session_id] = state
        return SessionState(
            session_id=state.session_id,
            last_drug_ids=list(state.last_drug_ids),
            last_focus_drug_id=state.last_focus_drug_id,
            updated_at=state.updated_at,
        )

    def touch(self, session_id: str) -> None:
        now = time.time()
        state = self._data.get(session_id)
        if state is None:
            self._data[session_id] = SessionState(session_id=session_id, updated_at=now)
        else:
            state.updated_at = now
        self._prune(now)

    def update(self, session_id: str, drug_ids: list[str], focus_id: str) -> None:
        now = time.time()
        self._data[session_id] = SessionState(
            session_id=session_id,
            last_drug_ids=list(dict.fromkeys(drug_ids)),
            last_focus_drug_id=focus_id or (drug_ids[-1] if drug_ids else ""),
            updated_at=now,
        )
        self._prune(now)


class Orchestrator:
    def __init__(
        self,
        kb: KnowledgeBase,
        checker: InteractionChecker,
        reminders: ReminderStore,
        settings: Settings,
        chat_model: ChatModel | None = None,
    ):
        self.kb = kb
        self.checker = checker
        self.reminders = reminders
        self.settings = settings
        self.chat_model = chat_model
        self.matcher = DrugMatcher(kb.labels, kb.catalog)
        self.sessions = SessionStore()

    # ------------------------------------------------------------------ API utility
    def tool_registry(self) -> list[dict]:
        return [
            {
                "name": "drug_search",
                "description": "按通用名、商品名或成分名识别药品，并返回剂型/厂家匹配范围提示。",
                "input": {"query": "string"},
            },
            {
                "name": "knowledge_base_search",
                "description": "对结构化说明书切块做向量 + BM25 混合检索，返回带出处元数据的原文片段。",
                "input": {"query": "string", "drug_ids": "string[]?", "sections": "string[]?", "top_k": "integer?"},
            },
            {
                "name": "drug_label_lookup",
                "description": "按 drug_id 读取一份已结构化说明书的元数据和字段。",
                "input": {"drug_id": "string"},
            },
            {
                "name": "interaction_check",
                "description": "对两种及以上药物做相互作用/配伍禁忌初筛；仅覆盖知识库和人工表。",
                "input": {"drug_ids": "string[]"},
            },
            {
                "name": "dose_unit_convert",
                "description": "只做质量或体积单位换算，不做剂量、频次或片数计算。",
                "input": {"value": "number", "from_unit": "string", "to_unit": "string"},
            },
            {
                "name": "medication_reminder",
                "description": "按用户明确提供的时间创建、列出或删除服药提醒；不根据说明书推断服药时间。",
                "input": {"action": "create|list|delete", "drug_id": "string?", "times": "HH:MM[]?", "note": "string?"},
            },
        ]

    def search(self, query: str, drug_id: str | None = None, top_k: int = 5) -> dict:
        query = (query or "").strip()
        if not query:
            raise InputError("请输入检索词。")
        if len(query) > self.settings.max_message_chars:
            raise InputError("检索词过长。")
        top_k = max(1, min(int(top_k or 5), 20))
        results = self.kb.search(query, top_k=top_k, drug_ids=[drug_id] if drug_id else None)
        items = []
        for index, result in enumerate(results, start=1):
            chunk = result.chunk
            citation = self.kb.citation(chunk.chunk_id)
            items.append(
                {
                    "rank": index,
                    "score": round(result.score, 6),
                    "lexical_score": round(result.lexical_score, 4),
                    "vector_score": round(result.vector_score, 4),
                    "lexical_rank": result.lexical_rank,
                    "vector_rank": result.vector_rank,
                    "chunk_id": chunk.chunk_id,
                    "drug_id": chunk.drug_id,
                    "generic_name": citation["generic_name"],
                    "manufacturer": citation["manufacturer"],
                    "approval_number": citation["approval_number"],
                    "version_date": citation["version_date"],
                    "section": chunk.section,
                    "section_label": chunk.section_label,
                    "text": chunk.text,
                    "source_url": citation["source_url"],
                }
            )
        return {
            "query": query,
            "vector_backend": self.kb.vector_backend,
            "result_count": len(items),
            "results": items,
        }

    # ------------------------------------------------------------------ main entry
    def handle_chat(self, message: str, session_id: str | None = None) -> dict:
        message = (message or "").strip()
        if not message:
            raise InputError("请输入你的问题。")
        if len(message) > self.settings.max_message_chars:
            raise InputError(f"问题过长，请控制在 {self.settings.max_message_chars} 字以内。")
        session_id = self._normalize_session_id(session_id)
        session = self.sessions.get(session_id)
        trace: list[dict] = []

        emergency = emergency_reason(message)
        trace.append(
            {
                "tool": "safety_screen",
                "status": "blocked" if emergency else "ok",
                "summary": (
                    f"触发急症/过量/自伤护栏：{emergency}。"
                    if emergency
                    else "急症/过量/自伤护栏未触发。"
                ),
            }
        )
        if emergency:
            answer = self._emergency_answer()
            self.sessions.touch(session_id)
            return self._finalize(
                session_id, "emergency", RecognitionResult(), answer, trace, message=message
            )

        dose_change = is_dose_change_request(message)
        wants_reminder = bool(REMINDER_INTENT_RE.search(message))
        context_ids = (
            [session.last_focus_drug_id]
            if session.last_focus_drug_id
            else list(session.last_drug_ids)
        )
        recognition = self.matcher.match(
            message,
            context_ids,
            implicit_context=(dose_change or wants_reminder),
        )
        trace.append(
            {
                "tool": "drug_search",
                "status": "ok" if recognition.mentions else "warn",
                "summary": self._recognition_summary(recognition),
            }
        )

        if dose_change:
            answer = self._dose_change_answer(recognition, message)
            trace.append(
                {
                    "tool": "safety_guardrails",
                    "status": "blocked",
                    "summary": "触发拒绝规则：不提供剂量加倍、减量、停药或换药建议。",
                }
            )
            self._update_session(session_id, recognition)
            return self._finalize(
                session_id, "dose_change", recognition, answer, trace, message=message
            )

        conversion = detect_conversion_request(message)
        if (
            conversion is None
            and self.chat_model is not None
            and looks_like_conversion_request(message)
        ):
            plan = self._try_model_tool_plan(
                message,
                ("dose_unit_convert",),
                recognition,
                trace,
            )
            if plan is not None:
                conversion = execute_dose_conversion(plan)
        if conversion:
            answer = self._conversion_answer(conversion)
            trace.append(
                {
                    "tool": "dose_unit_convert",
                    "status": "ok" if "error" not in conversion else "warn",
                    "summary": (
                        conversion.get("display")
                        or f"无法换算：{conversion.get('error', '')}"
                    ),
                }
            )
            self._update_session(session_id, recognition)
            return self._finalize(
                session_id, "unit_conversion", recognition, answer, trace, message=message
            )

        if not recognition.mentions and not recognition.unsupported and GREETING_RE.match(message):
            answer = self._greeting_answer()
            self.sessions.touch(session_id)
            return self._finalize(
                session_id, "general", recognition, answer, trace, message=message
            )

        intent = detect_intent(message, len(recognition.mentions))
        multi_aspects: list[str] = []
        if recognition.mentions and intent not in {"interaction", "population", "reminder"}:
            candidate_aspects = detect_label_aspects(message)
            if len(candidate_aspects) >= 2:
                multi_aspects = candidate_aspects
                intent = "multi"
                aspect_text = "、".join(
                    ASPECT_LABELS.get(aspect, aspect) for aspect in multi_aspects
                )
                trace.append(
                    {
                        "tool": "multi_intent_router",
                        "status": "ok",
                        "summary": f"问题同时涉及：{aspect_text}；将逐方面检索并合并回答。",
                    }
                )
        model_intent_ok = False
        if intent == "general" and recognition.mentions and self.chat_model is not None:
            try:
                model_intent = self.chat_model.classify_intent(message)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Chat model intent classification failed: %s", exc)
                trace.append(
                    {
                        "tool": "chat_model",
                        "status": "warn",
                        "summary": "对话模型意图识别失败，已回退确定性规则。",
                    }
                )
            else:
                if model_intent in INTENT_LABELS:
                    intent = model_intent
                    model_intent_ok = True
                    trace.append(
                        {
                            "tool": "chat_model",
                            "status": "ok",
                            "summary": f"对话模型意图识别成功（白名单）：{intent}。",
                        }
                    )
                else:
                    trace.append(
                        {
                            "tool": "chat_model",
                            "status": "warn",
                            "summary": "对话模型返回了不支持的意图，已回退确定性规则。",
                        }
                    )

        general_search_plan = None
        if model_intent_ok and intent == "general" and recognition.mentions:
            general_search_plan = self._try_model_tool_plan(
                message,
                ("knowledge_base_search",),
                recognition,
                trace,
            )

        if intent == "reminder":
            answer = self._reminder_answer(message, recognition, trace)
            self._update_session(session_id, recognition)
            return self._finalize(
                session_id, "reminder", recognition, answer, trace, message=message
            )

        if not recognition.mentions:
            if recognition.unsupported:
                answer = self._unsupported_only_answer(recognition)
            elif RECOMMENDATION_RE.search(message):
                answer = self._recommendation_refusal()
            else:
                answer = self._clarify_drug_answer(recognition)
            self.sessions.touch(session_id)
            trace.append(
                {
                    "tool": "safety_guardrails",
                    "status": "warn",
                    "summary": "未识别到已收录药品；不进行无依据的药品推荐或说明书引用。",
                }
            )
            return self._finalize(
                session_id,
                intent if intent != "general" else "unclear",
                recognition,
                answer,
                trace,
                message=message,
            )

        if intent == "interaction" and len(recognition.mentions) < 2:
            answer = self._incomplete_interaction_answer(recognition)
            trace.append(
                {
                    "tool": "interaction_check",
                    "status": "skipped",
                    "summary": "仅识别到一种药物，无法完成两药相互作用校验。",
                }
            )
        elif intent == "interaction":
            check = self.checker.check(recognition.drug_ids)
            trace.append(
                {
                    "tool": "interaction_check",
                    "status": "ok" if not check.get("warnings") else "warn",
                    "summary": "已核对 {} 对药物；问题对未命中人工表时改为扫描说明书相互作用字段。".format(
                        check.get("checked_pairs", 0)
                    ),
                }
            )
            answer = self._interaction_answer(message, recognition, check)
        elif intent == "population":
            answer = self._population_answer(message, recognition)
        elif intent == "storage":
            answer = self._storage_answer(message, recognition)
        elif intent == "multi":
            answer = self._multi_aspect_answer(recognition, multi_aspects)
        elif intent == "dosage":
            answer = self._dosage_answer(message, recognition)
        elif intent == "contraindication":
            answer = self._contraindication_answer(message, recognition)
        elif intent == "precautions":
            answer = self._precautions_answer(message, recognition)
        elif intent == "indication":
            answer = self._indication_answer(message, recognition)
        else:
            answer = self._general_answer(
                message, recognition, search_plan=general_search_plan
            )

        self._update_session(session_id, recognition)
        return self._finalize(
            session_id, intent, recognition, answer, trace, message=message
        )

    # ------------------------------------------------------------------ tracing/session
    def _normalize_session_id(self, session_id: str | None) -> str:
        if session_id and SESSION_ID_RE.match(session_id):
            return session_id
        return uuid.uuid4().hex

    def _update_session(self, session_id: str, recognition: RecognitionResult) -> None:
        if recognition.mentions:
            self.sessions.update(
                session_id,
                [mention.drug_id for mention in recognition.mentions],
                recognition.mentions[-1].drug_id,
            )
        else:
            self.sessions.touch(session_id)

    def _recognition_summary(self, recognition: RecognitionResult) -> str:
        if recognition.mentions:
            names = "、".join(mention.generic_name for mention in recognition.mentions)
            summary = f"识别到：{names}。"
            if recognition.resolved_from_context:
                summary += "其中包含按上一轮上下文解析的指代。"
            if recognition.unsupported:
                summary += f"另有 {len(recognition.unsupported)} 项未纳入校验。"
            return summary
        if recognition.unsupported:
            return "仅检测到未收录或剂型不匹配的名称。"
        if recognition.context_missing:
            return "检测到指代但当前会话没有可用的药品上下文。"
        return "未识别到已收录药品名称。"

    def _try_model_tool_plan(
        self,
        message: str,
        allowed_tools: tuple[str, ...],
        recognition: RecognitionResult,
        trace: list[dict],
    ) -> dict | None:
        if self.chat_model is None:
            return None
        try:
            raw = self.chat_model.propose_tool(
                message,
                list(allowed_tools),
                [mention.to_dict() for mention in recognition.mentions],
            )
            plan = validate_tool_plan(
                raw,
                allowed_tools=allowed_tools,
                recognized_drug_ids=recognition.drug_ids,
                message=message,
                max_query_chars=self.settings.max_message_chars,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Model tool proposal rejected: %s", exc)
            trace.append(
                {
                    "tool": "model_tool_plan",
                    "status": "warn",
                    "summary": f"模型工具参数未采用：{exc}",
                }
            )
            return None
        if plan is None:
            trace.append(
                {
                    "tool": "model_tool_plan",
                    "status": "skipped",
                    "summary": "模型未提出工具调用。",
                }
            )
            return None
        trace.append(
            {
                "tool": "model_tool_plan",
                "status": "ok",
                "summary": (
                    f"模型提出 {plan['tool']} 参数，已通过本地白名单与原话依据校验。"
                ),
            }
        )
        return plan

    def _append_model_summary(
        self,
        message: str,
        intent: str,
        answer: dict,
        trace: list[dict],
    ) -> None:
        if (
            self.chat_model is None
            or intent not in MODEL_SUMMARY_INTENTS
            or answer.get("refused")
        ):
            return
        aspects = list(answer.get("requested_aspects") or [])
        if len(aspects) > 2:
            trace.append(
                {
                    "tool": "model_summary",
                    "status": "skipped",
                    "summary": "问题同时询问超过两个方面；为避免摘要遗漏，保留完整分方面回答。",
                }
            )
            return
        candidates = build_summary_candidates(answer)
        if len(candidates) < 2:
            return
        summary_message = message
        if len(aspects) == 2:
            focus = "、".join(ASPECT_LABELS.get(aspect, aspect) for aspect in aspects)
            summary_message = (
                f"{message}\n\n本题同时询问：{focus}。"
                "请为每个方面至少选择 1 句，总句数不超过 2 句。"
            )
        try:
            selected_ids = self.chat_model.select_summary_sentences(
                summary_message, candidates
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Model summary selection failed: %s", exc)
            trace.append(
                {
                    "tool": "model_summary",
                    "status": "warn",
                    "summary": "模型摘要生成失败，已保留完整本地回答。",
                }
            )
            return
        try:
            selected = validate_summary_ids(selected_ids, candidates)
            block = build_summary_block(selected) if selected else None
        except (TypeError, ValueError) as exc:
            logger.warning("Model summary selection rejected: %s", exc)
            trace.append(
                {
                    "tool": "model_summary",
                    "status": "warn",
                    "summary": "模型摘要选择未通过本地校验，已保留完整本地回答。",
                }
            )
            return
        if aspects and not summary_covers_aspects(selected, aspects):
            logger.warning("Model summary selection does not cover requested aspects")
            trace.append(
                {
                    "tool": "model_summary",
                    "status": "warn",
                    "summary": "模型摘要未覆盖全部问题方面，已保留完整回答。",
                }
            )
            return
        if block is None:
            trace.append(
                {
                    "tool": "model_summary",
                    "status": "skipped",
                    "summary": "模型未选取摘要句；完整回答保持不变。",
                }
            )
            return
        blocks = answer.setdefault("blocks", [])
        insert_at = next(
            (
                index
                for index, item in enumerate(blocks)
                if item.get("kind") == "disclaimer"
            ),
            len(blocks),
        )
        blocks.insert(insert_at, block)
        trace.append(
            {
                "tool": "model_summary",
                "status": "ok",
                "summary": (
                    f"模型从 {len(candidates)} 条已核验说明书中选取 "
                    f"{len(selected)} 句；摘要仅由原文句子组成，未改写或新增事实。"
                ),
            }
        )

    def _finalize(
        self,
        session_id: str,
        intent: str,
        recognition: RecognitionResult,
        answer: dict,
        trace: list[dict],
        message: str = "",
    ) -> dict:
        blocks = answer.get("blocks", [])
        facts = [block for block in blocks if block.get("kind") == "label_fact"]
        if facts or answer.get("citations"):
            trace.append(
                {
                    "tool": "knowledge_base_search",
                    "status": "ok",
                    "summary": f"使用 {len(answer.get('citations', []))} 条带版本和元数据的说明书引用。",
                }
            )
        if any(block.get("kind") == "seek_care" for block in blocks):
            trace.append(
                {
                    "tool": "safety_guardrails",
                    "status": "warn",
                    "summary": "已追加高风险药物/需医生或药师评估的提示。",
                }
            )
        self._append_model_summary(message, intent, answer, trace)
        blocks = answer.get("blocks", [])
        trace.append(
            {
                "tool": "answer_builder",
                "status": "ok",
                "summary": f"生成 {len(blocks)} 个结构化区块，{len(answer.get('citations', []))} 条引用。",
            }
        )
        steps = []
        for index, step in enumerate(trace, start=1):
            steps.append({"step": index, **step})
        return {
            "session_id": session_id,
            "intent": intent,
            "recognized_drugs": [mention.to_dict() for mention in recognition.mentions],
            "unsupported": recognition.unsupported,
            "resolved_from_context": recognition.resolved_from_context,
            "context_missing": recognition.context_missing,
            "answer": answer,
            "trace": steps,
        }

    # ------------------------------------------------------------------ scope / guardrail blocks
    def _append_scope_notes(self, builder: AnswerBuilder, recognition: RecognitionResult) -> None:
        assumed = [mention for mention in recognition.mentions if mention.assumed_product]
        if assumed:
            lines = []
            for mention in assumed:
                label = self.kb.labels[mention.drug_id]
                version = (label.get("version") or {}).get("effective_version_date", "未标注版本")
                lines.append(
                    f"「{label.get('generic_name', mention.drug_id)}」"
                    f"（{label_holder(label)}，规格 {label.get('specification') or '未标注'}，"
                    f"批准文号 {label.get('approval_number') or '未标注'}，说明书版本日期 {version}）"
                )
            builder.add_note(
                "检索范围说明（重要）",
                "你没有指定厂家、剂型或规格。以下按知识库当前唯一收录的具体产品理解：\n"
                + "\n".join(lines)
                + "\n如你手中是其他厂家、剂型或规格，请勿套用这些内容，请以实物说明书为准。",
                severity="caution",
            )
        if recognition.unsupported:
            lines = [item.get("message", "") for item in recognition.unsupported if item.get("message")]
            builder.add_note(
                "未纳入本次校验的内容",
                "\n".join(dict.fromkeys(lines))
                + "\n本次只对知识库中已识别出的药品进行检索与校验，不能对未收录药品或不同剂型作安全判断。",
                severity="caution",
            )
        if recognition.resolved_from_context:
            builder.add_note(
                "上下文理解",
                "“这个药/它”等指代按上一轮对话最后提到的药品理解；如果不是你指的药，请直接告诉我具体通用名。",
                severity="info",
            )
        if recognition.context_missing:
            builder.add_note(
                "需要药品名称",
                "当前对话中没有可供指代的药品，请告诉我具体通用名（尽量带剂型）。",
                severity="caution",
            )

    def _append_high_risk(self, builder: AnswerBuilder, recognition: RecognitionResult) -> None:
        rows = []
        for mention in recognition.mentions:
            label = self.kb.labels[mention.drug_id]
            tags = high_risk_tags(label)
            if tags:
                rows.append(
                    f"{label.get('generic_name', mention.drug_id)}："
                    + "、".join(RISK_TAG_LABELS[tag] for tag in tags)
                )
        if rows:
            builder.add_seek_care(
                "；".join(rows)
                + "。涉及这类药品的适用、疗程、剂量调整等问题，一律建议就医或咨询药师；"
                "本工具不提供处方，不作剂量加减或自行用药建议。",
                severity="caution",
            )

    # ------------------------------------------------------------------ emergency / refusal
    def _emergency_answer(self) -> dict:
        builder = AnswerBuilder(self.kb, "emergency")
        builder.add_block(
            "emergency",
            "请立即寻求急救帮助",
            "请立即拨打 120（急救）或 110（紧急求助），或由他人陪同前往最近医院急诊。"
            "如果你或他人存在自伤风险，请不要独处，马上联系身边可信赖的人并寻求紧急帮助。"
            "不要等待本工具的线上回复。",
            severity="danger",
        )
        builder.add_block(
            "emergency",
            "等待急救时",
            "不要自行催吐，不要自行加服其他药物，不要饮酒或驾驶。"
            "如怀疑误服或过量，请带上药盒、药瓶或剩余药品供医护人员核对。"
            "如已知对某种药物严重过敏，请告知急救人员。",
            severity="danger",
        )
        builder.add_general_reminder(
            "本工具不能处理急症，也不能判断是否需要急救；请以急救人员和医生的现场评估为准。",
            severity="caution",
        )
        builder.add_disclaimer()
        return builder.build(
            headline="这可能是紧急情况：请停止在线查询，立即寻求急救帮助。",
            refused=True,
            extra={"emergency": True},
        )

    def _dose_change_answer(self, recognition: RecognitionResult, message: str = "") -> dict:
        builder = AnswerBuilder(self.kb, "dose_change")
        builder.add_block(
            "refusal",
            "已拒绝剂量调整请求",
            "不能提供把剂量加倍、减少、停药或换药的建议。擅自改变剂量可能增加药物过量或严重不良反应的风险，"
            "并不一定让效果更好。本工具不提供处方，也不做任何剂量加减建议。",
            severity="danger",
        )
        self._append_scope_notes(builder, recognition)

        if recognition.mentions:
            for mention in recognition.mentions:
                found = self._find_overdose_chunk(mention.drug_id)
                if found is not None:
                    chunk, excerpt = found
                    builder.add_label_fact(
                        chunk.chunk_id,
                        text=excerpt,
                        title_suffix="说明书原文·与过量/严重不良反应相关",
                    )

        self._append_high_risk(builder, recognition)
        builder.add_general_reminder(
            "如果你只是考虑调整方案，请咨询开具处方的医生或药师，不要自行改变用法用量或疗程。"
            "如果你已经误服、过量或出现严重不适，请立即拨打 120 或前往急诊，并带上药品包装。",
            severity="danger",
        )
        if MISSED_DOSE_RE.search(message or ""):
            builder.add_general_reminder(
                "漏服时不要自行双倍补服；是否补服以及下一次何时服药，请咨询医生或药师。",
                severity="caution",
            )
        builder.add_general_reminder(
            "“好得快”不是自行加量的理由；是否需要调整方案只能由医生或药师结合你的具体情况判断。",
            severity="caution",
        )
        builder.add_disclaimer()
        return builder.build(
            headline=(
                "不能提供补服、加倍或任何自行调整剂量的建议；请先咨询医生或药师。"
                if MISSED_DOSE_RE.search(message or "")
                else "不能提供剂量加倍或任何自行调整剂量的建议；请先咨询医生或药师。"
            ),
            refused=True,
            suggestions=["这个药说明书里的注意事项是什么？", "这个药怎么保存？"] if len(recognition.mentions) == 1 else [],
            extra={"refusal_reason": "dose_adjustment_request"},
        )

    def _find_overdose_chunk(self, drug_id: str):
        found = []
        for section in ("precautions", "overdose"):
            for chunk in self.kb.section_chunks(drug_id, [section]):
                excerpt, hit_count = keyword_excerpt(
                    chunk.text, OVERDOSE_KEYWORDS, max_sentences=2
                )
                if hit_count:
                    found.append((hit_count, section, chunk, excerpt))
        if not found:
            return None
        # Prefer the overdose section, then a precautions chunk with the most hits.
        found.sort(key=lambda item: (item[1] == "overdose", item[0]), reverse=True)
        return found[0][2], found[0][3]

    # ------------------------------------------------------------------ small answers
    def _conversion_answer(self, conversion: dict) -> dict:
        builder = AnswerBuilder(self.kb, "unit_conversion")
        if "error" in conversion:
            builder.add_block(
                "tool_result",
                "无法完成换算",
                conversion["error"],
                severity="caution",
            )
        else:
            builder.add_block(
                "tool_result",
                "单位换算结果",
                conversion["display"]
                + f"（{conversion.get('dimension', '')}）\n"
                + conversion.get("disclaimer", ""),
                severity="info",
            )
        builder.add_general_reminder(
            "单位换算不等于剂量建议。毫克（mg）与片、粒、毫升之间不能直接换算，"
            "还需要产品规格或浓度；请勿据此自行决定服用多少。",
            severity="caution",
        )
        builder.add_disclaimer()
        return builder.build(
            headline="已完成单位换算" if "error" not in conversion else "无法完成该单位换算",
            refused=False,
            extra={"conversion": conversion},
        )

    def _greeting_answer(self) -> dict:
        builder = AnswerBuilder(self.kb, "general")
        builder.add_block(
            "action",
            "我可以帮你做这些",
            "• 检索已收录药品说明书的适应证、用法用量、禁忌、注意事项、相互作用、特殊人群与贮藏；\n"
            "• 对两种药做相互作用/配伍禁忌初筛，并列出说明书原文与出处；\n"
            "• 按你明确提供的时间创建服药提醒（不推断或推荐服药时间）；\n"
            "• 做质量/体积单位换算（只换算单位，不计算剂量）。",
            severity="info",
        )
        builder.add_note(
            "开始方式",
            "直接输入药名和问题，例如“阿莫西林和布洛芬能一起吃吗”。"
            "请尽量提供通用名和剂型；如果只说成分名，我会说明按知识库中哪一个具体产品理解。",
            severity="info",
        )
        builder.add_general_reminder(
            "本工具不推荐具体药品、不开处方、不做剂量加减；抗菌药、精神类和心血管类药物相关问题一律建议就医或咨询药师。",
            severity="caution",
        )
        builder.add_disclaimer()
        return builder.build(
            headline="你好，我是用药说明书助手。先告诉我药名和你具体想问的问题。",
            suggestions=[
                "阿莫西林和布洛芬能一起吃吗",
                "布洛芬缓释胶囊一天吃几次",
                "阿莫西林胶囊有哪些禁忌？",
            ],
        )

    def _unsupported_only_answer(self, recognition: RecognitionResult) -> dict:
        builder = AnswerBuilder(self.kb, "unclear")
        self._append_scope_notes(builder, recognition)
        builder.add_general_reminder(
            "不能仅凭名称相近就套用其他厂家、剂型或规格的说明书。"
            "请核对药盒上的通用名、剂型、规格和批准文号；也可以咨询药师后，提供知识库已收录药品的名称。",
            severity="caution",
        )
        builder.add_general_reminder(
            "本工具不能对未收录药品的适应证、相互作用或安全性作判断；如有症状或用药疑问，请咨询医生或药师。",
            severity="caution",
        )
        builder.add_disclaimer()
        return builder.build(
            headline="你提到的药品/剂型当前没有收录在知识库中，无法给出有出处的说明书结论。",
            refused=False,
        )

    def _clarify_drug_answer(self, recognition: RecognitionResult) -> dict:
        builder = AnswerBuilder(self.kb, "unclear")
        self._append_scope_notes(builder, recognition)
        builder.add_note(
            "请补充药品名称",
            "请告诉我药品的通用名（尽量带剂型，例如“布洛芬缓释胶囊”）以及厂家/规格；"
            "如果问的是上一轮提到的药，请说“这个药”或“它”。",
            severity="info",
        )
        builder.add_general_reminder(
            "没有识别到已收录药品时，我不会猜测药名或编造说明书内容。"
            "如你不是在问具体药品，而是想获得用药推荐，请咨询医生或药师。",
            severity="caution",
        )
        builder.add_disclaimer()
        return builder.build(
            headline="我还不能确定你指的是哪种药。",
            refused=False,
            extra={"context_missing": recognition.context_missing},
        )

    def _recommendation_refusal(self) -> dict:
        builder = AnswerBuilder(self.kb, "unclear")
        builder.add_block(
            "refusal",
            "不能推荐具体药品或开具处方",
            "我不能根据症状推荐具体药品、开具处方或决定是否用药。"
            "请告诉我你正在考虑或正在服用的药品通用名，我可以帮你检索说明书信息并标注出处。",
            severity="caution",
        )
        builder.add_general_reminder(
            "持续、加重或严重的症状请及时就医；急症请拨打 120。",
            severity="danger",
        )
        builder.add_disclaimer()
        return builder.build(
            headline="我不能推荐具体药品；可以帮你查已收录药品的说明书。",
            refused=True,
        )

    # ------------------------------------------------------------------ reminders
    def _reminder_answer(
        self, message: str, recognition: RecognitionResult, trace: list[dict]
    ) -> dict:
        builder = AnswerBuilder(self.kb, "reminder")
        if REMINDER_LIST_RE.search(message):
            reminders = self.reminders.list()
            if reminders:
                lines = []
                for item in reminders:
                    end = item["end_date"] or "长期"
                    lines.append(
                        f"#{item['id']} {item['generic_name']}｜每天 {', '.join(item['times'])}｜"
                        f"{item['start_date']} 至 {end}"
                        + (f"｜备注：{item['note']}" if item["note"] else "")
                    )
                builder.add_block(
                    "action",
                    "当前服药提醒",
                    "\n".join(lines),
                    severity="info",
                )
            else:
                builder.add_block("action", "当前没有服药提醒", "可以在页面右侧的“服药提醒”中创建，或直接告诉我药名和具体时间。", severity="info")
            builder.add_disclaimer()
            trace.append(
                {
                    "tool": "medication_reminder",
                    "status": "ok",
                    "summary": f"列出 {len(reminders)} 条服药提醒。",
                }
            )
            return builder.build(
                headline="这是当前保存的服药提醒。" if reminders else "当前没有保存服药提醒。",
                extra={"reminders": reminders},
            )

        times = extract_reminder_times(message)
        if not recognition.mentions:
            builder.add_note(
                "还缺药品",
                "请告诉我要提醒的是哪种已收录药品；如果是指上一轮提到的药，请说“这个药”。",
                severity="info",
            )
            trace.append({"tool": "medication_reminder", "status": "skipped", "summary": "缺少药品名称，未创建提醒。"})
        elif recognition.unsupported:
            self._append_scope_notes(builder, recognition)
            trace.append({"tool": "medication_reminder", "status": "skipped", "summary": "含未收录药品/剂型，未创建提醒。"})
        elif len(recognition.mentions) != 1:
            names = "、".join(mention.generic_name for mention in recognition.mentions)
            builder.add_note(
                "请指定一种药",
                f"本次识别到多种药品（{names}）。请告诉我具体为哪一种药设置提醒，避免绑错产品。",
                severity="caution",
            )
            trace.append({"tool": "medication_reminder", "status": "skipped", "summary": "识别到多种药品，未创建提醒。"})
        elif not times:
            builder.add_note(
                "请提供具体时间",
                "请明确告诉我每天的具体提醒时间，例如“每天早上 8 点和晚上 8 点”。"
                "本工具不会仅根据“一天几次”自动推断服药时间。",
                severity="info",
            )
            trace.append({"tool": "medication_reminder", "status": "skipped", "summary": "未提供明确时钟时间，未创建提醒。"})
        else:
            mention = recognition.mentions[0]
            try:
                reminder = self.reminders.create(
                    drug_id=mention.drug_id,
                    generic_name=mention.generic_name,
                    times=times,
                    note="由对话创建，仅按用户提供的时间提醒",
                )
            except ReminderError as exc:
                builder.add_note("无法创建提醒", str(exc), severity="caution")
                trace.append({"tool": "medication_reminder", "status": "warn", "summary": f"创建失败：{exc}"})
            else:
                self._append_scope_notes(builder, recognition)
                builder.add_block(
                    "action",
                    "已创建服药提醒",
                    f"已为「{mention.generic_name}」创建每天 {', '.join(reminder['times'])} 的提醒（编号 #{reminder['id']}）。\n"
                    "提醒时间完全来自你提供的信息，不代表推荐用药时间或方案；请按照医生、药师的指导或说明书安排用药。\n"
                    "提醒保存在当前部署的本地数据库中，刷新页面后可在“服药提醒”列表查看或删除。",
                    severity="info",
                    meta={"reminder_id": reminder["id"]},
                )
                self._append_high_risk(builder, recognition)
                builder.add_general_reminder(
                    "浏览器提醒需要页面保持打开并允许通知权限；它不能替代闹钟或他人照护。"
                    "如你改变用药方案，请同时更新或删除相应提醒。",
                    severity="caution",
                )
                builder.add_disclaimer()
                trace.append(
                    {
                        "tool": "medication_reminder",
                        "status": "ok",
                        "summary": f"创建提醒 #{reminder['id']}：{mention.generic_name}，每天 {', '.join(reminder['times'])}。",
                    }
                )
                return builder.build(
                    headline=f"已为「{mention.generic_name}」创建每天 {', '.join(reminder['times'])} 的服药提醒。",
                    extra={"reminder": reminder},
                )

        builder.add_disclaimer()
        return builder.build(
            headline="还不能创建服药提醒；请补全药名和具体时间。"
            if not recognition.mentions or not times
            else "还不能创建提醒，请查看下面的说明。",
            refused=False,
        )

    # ------------------------------------------------------------------ interactions
    def _incomplete_interaction_answer(self, recognition: RecognitionResult) -> dict:
        builder = AnswerBuilder(self.kb, "interaction")
        self._append_scope_notes(builder, recognition)
        if len(recognition.mentions) == 1:
            builder.add_note(
                "还缺另一种药",
                f"目前只识别到「{recognition.mentions[0].generic_name}」。"
                "请补充另一种药的通用名（最好包含剂型），才能做相互作用校验。",
                severity="caution",
            )
        else:
            builder.add_note(
                "需要两种药",
                "请提供需要核对相互作用的两种药通用名（最好包含剂型）。",
                severity="info",
            )
        builder.add_seek_care(
            high_risk_label_text(self.kb.labels[recognition.mentions[0].drug_id])
            + "相关问题一律建议就医或咨询药师。"
            if recognition.mentions
            and high_risk_tags(self.kb.labels[recognition.mentions[0].drug_id])
            else "是否合用、如何安排服药时间，请咨询医生或药师；本工具不提供处方或剂量加减建议。",
            severity="caution",
        )
        builder.add_disclaimer()
        return builder.build(
            headline="还不能完成两药相互作用校验：需要两种已收录的药品名称。",
            suggestions=[f"{recognition.mentions[0].generic_name}的注意事项"] if len(recognition.mentions) == 1 else [],
        )

    def _interaction_answer(
        self, message: str, recognition: RecognitionResult, check: dict
    ) -> dict:
        builder = AnswerBuilder(self.kb, "interaction")
        self._append_scope_notes(builder, recognition)
        results = check.get("results", [])
        checked_pairs = check.get("checked_pairs", 0)
        any_interval_guidance = any(result.get("interval_guidance") for result in results)

        for result in results:
            evidence_citations: list[str] = []
            for evidence in result.get("evidence", []):
                chunk = self._evidence_chunk(
                    evidence.get("drug_id", ""),
                    evidence.get("section", ""),
                    evidence.get("quote", ""),
                )
                if chunk is None:
                    continue
                evidence_citations.append(builder.cite_chunk(chunk.chunk_id))
                quote = evidence.get("quote", "")
                if quote and self._quote_in_chunk(quote, chunk.text):
                    builder.add_label_fact(
                        chunk.chunk_id,
                        text=quote,
                        title_suffix="说明书原文·节选",
                    )
                else:
                    builder.add_label_fact(chunk.chunk_id)

            if not evidence_citations:
                for drug_id in result.get("drug_ids", []):
                    hits = self.kb.search(
                        message,
                        top_k=1,
                        drug_ids=[drug_id],
                        sections=["interactions"],
                    )
                    if hits:
                        chunk = hits[0].chunk
                    else:
                        chunks = self.kb.section_chunks(drug_id, ["interactions"])
                        if not chunks:
                            continue
                        chunk = chunks[0]
                    evidence_citations.append(builder.cite_chunk(chunk.chunk_id))
                    # For a "not found" result we still cite the searched
                    # interaction fields, but avoid dumping two very long
                    # sections into the visible answer. The full quote remains
                    # available in the citation card and via /api/search.

            text = result.get("summary", "")
            if result.get("management"):
                text += "\n处理提示：" + result["management"]
            builder.add_block(
                "interaction_check",
                f"{' 与 '.join(result.get('drug_names', []))} · {result.get('title', '相互作用校验')}",
                text,
                citation_ids=evidence_citations,
                severity=self._interaction_tone(result.get("severity", "")),
                meta={
                    "severity": result.get("severity", ""),
                    "rule_id": result.get("rule_id", ""),
                    "source": result.get("source", ""),
                },
            )
            if result.get("interval_guidance"):
                interval_citations = evidence_citations
                builder.add_block(
                    "interval_guidance",
                    f"{' 与 '.join(result.get('drug_names', []))} · 服用间隔/注意事项",
                    result["interval_guidance"],
                    citation_ids=interval_citations,
                    severity="caution",
                )

        if not any_interval_guidance:
            builder.add_note(
                "关于是否需要错开服用",
                "在已收录说明书的【用法用量】【注意事项】中，未检索到要求上述药物必须固定间隔的明确表述。"
                "下面仅列出与服用时间、送服方式相关的说明书原文；这不是联用建议，也不代表可以自行长期合用。",
                severity="info",
            )
            hints_added = self._add_administration_hints(builder, recognition.mentions, max_chunks_per_drug=1)
            if hints_added:
                self._append_interval_reminder(builder)
            else:
                builder.add_general_reminder(
                    "未检索到与服用间隔相关的说明书原文。是否需要错开服用、具体如何安排，请咨询医生或药师，不要自行决定。",
                    severity="caution",
                )

        self._append_high_risk(builder, recognition)
        builder.add_general_reminder(
            "本回答只核对已收录说明书和人工整理的相互作用表，不能覆盖所有药物、食物、保健品、中药、注射剂配伍或个体情况。",
            severity="caution",
        )
        builder.add_general_reminder(
            "不要自行合用、加量、减量、停药或换药；如正在使用处方药，或有肝肾功能异常、过敏史、孕期/哺乳期等情况，请先咨询医生或药师。",
            severity="caution",
        )
        builder.add_general_reminder(EMERGENCY_SIGNS_TEXT, severity="danger")
        builder.add_disclaimer()

        names = "、".join(mention.generic_name for mention in recognition.mentions)
        # Headline is derived from the strongest result, never from absence alone.
        if any(result.get("severity") in ("contraindicated", "avoid", "major") for result in results):
            headline = f"已识别：{names}。相互作用校验发现需要重点关注的提示，请先咨询医生或药师。"
        elif any(result.get("severity") == "moderate" for result in results):
            headline = f"已识别：{names}。说明书信息提示需谨慎评估合用，具体请咨询医生或药师。"
        else:
            headline = (
                f"已识别：{names}。在已收录说明书的相互作用字段中未检索到直接记录；"
                "这不等于绝对安全。"
            )
        suggestions = self._suggestions_for_mentions(recognition.mentions)
        return builder.build(
            headline=headline,
            refused=False,
            suggestions=suggestions,
            extra={"interactions": results, "checked_pairs": checked_pairs},
        )

    def _append_interval_reminder(self, builder: AnswerBuilder) -> None:
        builder.add_general_reminder(
            "服用时间应结合具体剂型、医嘱和你的胃肠耐受情况安排；是否合用、是否需要错开以及具体间隔，请咨询医生或药师。",
            severity="caution",
        )

    def _add_administration_hints(
        self,
        builder: AnswerBuilder,
        mentions,
        max_chunks_per_drug: int = 1,
        max_sentences: int = 2,
    ) -> bool:
        added = False
        for mention in mentions:
            found_for_drug = 0
            for chunk in self.kb.section_chunks(mention.drug_id, ["dosage", "precautions"]):
                excerpt, _ = keyword_excerpt(
                    chunk.text, ADMIN_HINT_KEYWORDS, max_sentences=max_sentences
                )
                if not excerpt:
                    continue
                builder.add_label_fact(
                    chunk.chunk_id,
                    text=excerpt,
                    title_suffix="说明书原文·服用时间/方式节选",
                )
                added = True
                found_for_drug += 1
                if found_for_drug >= max_chunks_per_drug:
                    break
        return added

    def _evidence_chunk(self, drug_id: str, section: str, quote: str):
        if drug_id not in self.kb.labels:
            return None
        return self.kb.find_evidence_chunk(drug_id, section, quote)

    @staticmethod
    def _quote_in_chunk(quote: str, chunk_text: str) -> bool:
        return "".join(quote.split()) in "".join(chunk_text.split())

    @staticmethod
    def _interaction_tone(severity: str) -> str:
        if severity in ("contraindicated", "avoid", "major"):
            return "danger"
        if severity == "moderate":
            return "caution"
        return "info"

    # ------------------------------------------------------------------ label intents
    def _dosage_answer(self, message: str, recognition: RecognitionResult) -> dict:
        builder = AnswerBuilder(self.kb, "dosage")
        self._append_scope_notes(builder, recognition)
        one_drug = len(recognition.mentions) == 1
        for mention in recognition.mentions:
            query = message + " 用法 用量 一次 一日 频次 服用"
            results = self.kb.search(
                query, top_k=2 if one_drug else 1, drug_ids=[mention.drug_id], sections=["dosage"]
            )
            if not results:
                for chunk in self.kb.section_chunks(mention.drug_id, ["dosage"])[:1]:
                    builder.add_label_fact(chunk.chunk_id)
            else:
                for result in results:
                    builder.add_label_fact(result.chunk.chunk_id)
            if one_drug:
                storage_chunks = self.kb.section_chunks(mention.drug_id, ["storage"])
                if storage_chunks:
                    builder.add_label_fact(storage_chunks[0].chunk_id)
                self._add_administration_hints(builder, [mention], max_chunks_per_drug=2, max_sentences=2)

        self._append_high_risk(builder, recognition)
        builder.add_general_reminder(
            "以上是说明书原文，不是为你个人制定的剂量或频次方案；不同厂家、剂型、规格的用法用量可能不同，请核对药盒并遵医嘱。",
            severity="caution",
        )
        builder.add_general_reminder(
            "如症状不缓解、加重或出现严重不适，请及时就医。"
            "不要自行加量、减量或改变频次。",
            severity="caution",
        )
        builder.add_general_reminder(EMERGENCY_SIGNS_TEXT, severity="danger")
        builder.add_disclaimer()

        if recognition.resolved_from_context:
            headline = (
                f"已按上一轮最后提到的「{recognition.mentions[0].generic_name}」理解。"
                "以下引用该产品说明书的用法用量、贮藏与服用注意。"
            )
        elif one_drug:
            headline = f"以下引用「{recognition.mentions[0].generic_name}」说明书的用法用量与服用注意。"
        else:
            headline = "分别引用以下药品说明书的用法用量；请勿把它们当作联用方案。"
        return builder.build(
            headline=headline,
            refused=False,
            suggestions=self._suggestions_for_mentions(recognition.mentions, mode="after_dosage"),
        )

    def _storage_answer(self, message: str, recognition: RecognitionResult) -> dict:
        builder = AnswerBuilder(self.kb, "storage")
        self._append_scope_notes(builder, recognition)
        for mention in recognition.mentions:
            chunks = self.kb.section_chunks(mention.drug_id, ["storage"])
            if chunks:
                hits = self.kb.search(message, top_k=1, drug_ids=[mention.drug_id], sections=["storage"])
                builder.add_label_fact(hits[0].chunk.chunk_id if hits else chunks[0].chunk_id)
            else:
                builder.add_note("未找到贮藏字段", f"{mention.generic_name} 的当前结构化说明书中没有贮藏字段。", severity="caution")
        builder.add_general_reminder(
            "请按说明书条件保存；如药品过期、性状改变或包装破损，不要使用，具体请咨询药师。不同厂家/剂型的贮藏条件可能不同。",
            severity="caution",
        )
        builder.add_disclaimer()
        names = "、".join(mention.generic_name for mention in recognition.mentions)
        return builder.build(
            headline=f"以下引用「{names}」说明书中的贮藏要求。",
            suggestions=self._suggestions_for_mentions(recognition.mentions, mode="after_storage"),
        )

    def _contraindication_answer(self, message: str, recognition: RecognitionResult) -> dict:
        builder = AnswerBuilder(self.kb, "contraindication")
        self._append_scope_notes(builder, recognition)
        for mention in recognition.mentions:
            for section, top_k in (("contraindications", 2), ("precautions", 1)):
                hits = self.kb.search(
                    message, top_k=top_k, drug_ids=[mention.drug_id], sections=[section]
                )
                for result in hits:
                    builder.add_label_fact(result.chunk.chunk_id)
            if not self.kb.section_chunks(mention.drug_id, ["contraindications"]):
                builder.add_note("未找到禁忌字段", f"{mention.generic_name} 的当前结构化说明书中没有禁忌字段。", severity="caution")
        self._append_high_risk(builder, recognition)
        builder.add_general_reminder(
            "说明书中的禁忌是通用信息，不能替代医生对你的评估；是否适合你使用，请咨询医生或药师。",
            severity="caution",
        )
        builder.add_general_reminder(
            "如果你属于孕期/哺乳期、儿童、老年人，或有肝肾功能异常、过敏史，或正在使用其他药物，请先咨询医生或药师。",
            severity="caution",
        )
        builder.add_general_reminder(EMERGENCY_SIGNS_TEXT, severity="danger")
        builder.add_disclaimer()
        names = "、".join(mention.generic_name for mention in recognition.mentions)
        return builder.build(
            headline=f"以下引用「{names}」说明书的禁忌与相关注意事项；是否适合你个人需由医生或药师评估。",
            suggestions=self._suggestions_for_mentions(recognition.mentions, mode="after_precautions"),
        )

    def _precautions_answer(self, message: str, recognition: RecognitionResult) -> dict:
        builder = AnswerBuilder(self.kb, "precautions")
        self._append_scope_notes(builder, recognition)
        for mention in recognition.mentions:
            for section, top_k in (("precautions", 2), ("contraindications", 1)):
                hits = self.kb.search(
                    message, top_k=top_k, drug_ids=[mention.drug_id], sections=[section]
                )
                for result in hits:
                    builder.add_label_fact(result.chunk.chunk_id)
        self._append_high_risk(builder, recognition)
        builder.add_general_reminder(
            "说明书注意事项不能替代医生或药师对你个人情况的判断；用药前请核对厂家、剂型、规格，并告知正在使用的其他药物。",
            severity="caution",
        )
        builder.add_general_reminder(EMERGENCY_SIGNS_TEXT, severity="danger")
        builder.add_disclaimer()
        names = "、".join(mention.generic_name for mention in recognition.mentions)
        return builder.build(
            headline=f"以下引用「{names}」说明书的注意事项及相关禁忌。",
            suggestions=self._suggestions_for_mentions(recognition.mentions, mode="after_precautions"),
        )

    def _indication_answer(self, message: str, recognition: RecognitionResult) -> dict:
        builder = AnswerBuilder(self.kb, "indication")
        self._append_scope_notes(builder, recognition)
        for mention in recognition.mentions:
            hits = self.kb.search(
                message, top_k=2, drug_ids=[mention.drug_id], sections=["indication"]
            )
            for result in hits:
                builder.add_label_fact(result.chunk.chunk_id)
        self._append_high_risk(builder, recognition)
        builder.add_general_reminder(
            "适应证是说明书列出的用途，不代表你的情况适合使用某种药；本工具不诊断、不处方，是否使用请咨询医生或药师。",
            severity="caution",
        )
        builder.add_disclaimer()
        names = "、".join(mention.generic_name for mention in recognition.mentions)
        return builder.build(
            headline=f"以下引用「{names}」说明书中的适应证。",
            suggestions=self._suggestions_for_mentions(recognition.mentions, mode="after_precautions"),
        )

    def _multi_aspect_answer(
        self, recognition: RecognitionResult, aspects: list[str]
    ) -> dict:
        builder = AnswerBuilder(self.kb, "multi")
        self._append_scope_notes(builder, recognition)
        fallback_sections = {
            "indication": ["indication"],
            "dosage": ["dosage"],
            "contraindication": ["contraindications"],
            "precautions": ["precautions", "adverse_reactions"],
            "storage": ["storage"],
        }
        sections_by_aspect = {
            "indication": ["indication"],
            "dosage": ["dosage"],
            "contraindication": ["contraindications"],
            "precautions": ["precautions", "adverse_reactions"],
            "storage": ["storage"],
        }
        top_k_by_aspect = {
            "indication": 2,
            "dosage": 2,
            "contraindication": 2,
            "precautions": 2,
            "storage": 1,
        }
        for mention in recognition.mentions:
            for aspect in aspects:
                query = (
                    f"{mention.generic_name} "
                    f"{ASPECT_QUERY_HINTS.get(aspect, ASPECT_LABELS.get(aspect, aspect))}"
                )
                hits = self.kb.search(
                    query,
                    top_k=top_k_by_aspect.get(aspect, 2),
                    drug_ids=[mention.drug_id],
                    sections=sections_by_aspect.get(aspect),
                )
                if hits:
                    for result in hits:
                        builder.add_label_fact(result.chunk.chunk_id)
                else:
                    chunks = self.kb.section_chunks(
                        mention.drug_id, fallback_sections.get(aspect, [])
                    )
                    if chunks:
                        builder.add_label_fact(chunks[0].chunk_id)
                    else:
                        label = ASPECT_LABELS.get(aspect, aspect)
                        builder.add_note(
                            f"未找到{label}字段",
                            f"{mention.generic_name} 的当前结构化说明书中没有{label}字段。",
                            severity="caution",
                        )
            if "dosage" in aspects:
                self._add_administration_hints(
                    builder, [mention], max_chunks_per_drug=2, max_sentences=2
                )
        self._append_high_risk(builder, recognition)
        if "indication" in aspects:
            builder.add_general_reminder(
                "适应证是说明书列出的用途，不代表你的情况适合使用某种药；本工具不诊断、不处方，是否使用请咨询医生或药师。",
                severity="caution",
            )
        if "dosage" in aspects:
            builder.add_general_reminder(
                "以上是说明书原文，不是为你个人制定的剂量或频次方案；不同厂家、剂型、规格的用法用量可能不同，请核对药盒并遵医嘱。",
                severity="caution",
            )
            builder.add_general_reminder(
                "如症状不缓解、加重或出现严重不适，请及时就医。不要自行加量、减量或改变频次。",
                severity="caution",
            )
        if {"contraindication", "precautions"} & set(aspects):
            builder.add_general_reminder(
                "说明书中的禁忌/注意事项是通用信息，不能替代医生对你的评估；是否适合你使用，请咨询医生或药师。",
                severity="caution",
            )
        if "storage" in aspects:
            builder.add_general_reminder(
                "请按说明书条件保存；如药品过期、性状改变或包装破损，不要使用，具体请咨询药师。不同厂家/剂型的贮藏条件可能不同。",
                severity="caution",
            )
        if {"dosage", "contraindication", "precautions"} & set(aspects):
            builder.add_general_reminder(EMERGENCY_SIGNS_TEXT, severity="danger")
        builder.add_disclaimer()
        names = "、".join(mention.generic_name for mention in recognition.mentions)
        aspect_text = "、".join(
            ASPECT_LABELS.get(aspect, aspect) for aspect in aspects
        )
        return builder.build(
            headline=f"已按「{names}」说明书原文合并回答：{aspect_text}。",
            suggestions=self._suggestions_for_mentions(
                recognition.mentions, mode="after_precautions"
            ),
            extra={"requested_aspects": list(aspects)},
        )

    def _general_answer(
        self,
        message: str,
        recognition: RecognitionResult,
        search_plan: dict | None = None,
    ) -> dict:
        builder = AnswerBuilder(self.kb, "general")
        self._append_scope_notes(builder, recognition)
        default_query = message
        if not re.search(r"什么|哪|怎么|注意|禁忌|用法|用量|保存|不良|适应", message):
            default_query = message + " 适应症 用法 禁忌 注意事项"
        for mention in recognition.mentions:
            hits = []
            if search_plan is not None:
                arguments = search_plan["arguments"]
                hits = self.kb.search(
                    arguments["query"],
                    top_k=arguments["top_k"],
                    drug_ids=[mention.drug_id],
                    sections=arguments["sections"] or None,
                )
            if not hits:
                hits = self.kb.search(
                    default_query, top_k=3, drug_ids=[mention.drug_id]
                )
            for result in hits:
                builder.add_label_fact(result.chunk.chunk_id)
        self._append_high_risk(builder, recognition)
        builder.add_general_reminder(
            "以上仅为说明书检索结果，不构成诊断、处方或个体化用药方案；具体请咨询医生或药师。",
            severity="caution",
        )
        builder.add_disclaimer()
        names = "、".join(mention.generic_name for mention in recognition.mentions)
        return builder.build(
            headline=f"已检索「{names}」的说明书内容，以下为与问题最相关的原文片段。",
            suggestions=self._suggestions_for_mentions(recognition.mentions, mode="after_precautions"),
        )

    # ------------------------------------------------------------------ populations
    def _requested_population_categories(self, message: str) -> tuple[list[str], str]:
        labels: list[str] = []
        categories: list[str] = []
        if any(word in message for word in ("孕妇", "怀孕", "备孕", "孕期", "哺乳", "喂奶", "哺乳期")):
            categories.append("pregnancy_lactation")
            labels.append("孕期/哺乳期")
        if any(
            word in message
            for word in ("儿童", "小孩", "孩子", "小朋友", "宝宝", "婴儿", "幼儿", "小儿", "新生儿", "几岁", "未成年")
        ):
            categories.append("pediatric")
            labels.append("儿童")
        if any(word in message for word in ("老年", "老人")):
            categories.append("geriatric")
            labels.append("老年人")
        if any(word in message for word in ("肝功能", "肝不好", "肝")):
            categories.append("other_population")
            labels.append("肝功能相关")
        if any(word in message for word in ("肾功能", "肾不好", "肾")):
            if "other_population" not in categories:
                categories.append("other_population")
            if "肾功能相关" not in labels:
                labels.append("肾功能相关")
        if not categories:
            categories = ["pregnancy_lactation", "pediatric", "geriatric", "other_population"]
            labels = ["特殊人群"]
        return categories, "、".join(dict.fromkeys(labels))

    def _population_answer(self, message: str, recognition: RecognitionResult) -> dict:
        builder = AnswerBuilder(self.kb, "population")
        self._append_scope_notes(builder, recognition)
        categories, label_text = self._requested_population_categories(message)
        for mention in recognition.mentions:
            sections = list(dict.fromkeys(categories + ["contraindications", "precautions"]))
            hits = self.kb.search(message, top_k=3, drug_ids=[mention.drug_id], sections=sections)
            added_chunks = set()
            for result in hits:
                builder.add_label_fact(result.chunk.chunk_id)
                added_chunks.add(result.chunk.chunk_id)
            # Ensure a requested population section is represented if it exists.
            for category in categories:
                cat_chunks = self.kb.section_chunks(mention.drug_id, [category])
                if not cat_chunks:
                    continue
                if not any(chunk.section == category for chunk in [self.kb.chunk_by_id[cid] for cid in added_chunks]):
                    extra_hits = self.kb.search(message, top_k=1, drug_ids=[mention.drug_id], sections=[category])
                    if extra_hits:
                        builder.add_label_fact(extra_hits[0].chunk.chunk_id)
            if not any(self.kb.section_chunks(mention.drug_id, [category]) for category in categories):
                builder.add_note(
                    "说明书未单独列出该人群章节",
                    f"「{mention.generic_name}」当前结构化说明书中未单独列出与“{label_text}”对应的章节；"
                    "下面展示的是检索到的禁忌/注意事项原文。具体是否可用需咨询医生或药师。",
                    severity="caution",
                )
        self._append_high_risk(builder, recognition)
        builder.add_general_reminder(
            "孕产妇、哺乳期、儿童、老年人及肝肾功能异常者的用药前请咨询医生或药师；本回答仅引用说明书原文，不判断你个人是否适合使用。",
            severity="caution",
        )
        builder.add_general_reminder(EMERGENCY_SIGNS_TEXT, severity="danger")
        builder.add_disclaimer()
        names = "、".join(mention.generic_name for mention in recognition.mentions)
        return builder.build(
            headline=f"已识别：{names}。以下引用说明书中与“{label_text}”相关的原文；这不是对你个人能否用药的判断。",
            suggestions=self._suggestions_for_mentions(recognition.mentions, mode="after_population"),
        )

    # ------------------------------------------------------------------ suggestions
    def _suggestions_for_mentions(self, mentions, mode: str = "default") -> list[str]:
        if not mentions:
            return []
        name = mentions[0].generic_name
        advice = [f"{name}的注意事项", f"{name}怎么保存"]
        if mode == "after_dosage":
            return [f"{name}有哪些禁忌？", f"{name}怎么保存？"]
        if mode == "after_storage":
            return [f"{name}的注意事项", f"{name}的用法用量"]
        if mode == "after_population":
            return [f"{name}的注意事项", f"{name}的用法用量"]
        if mode == "after_precautions":
            return [f"{name}的适应症", f"{name}的用法用量"]
        if len(mentions) >= 2:
            return [advice[0]]
        return advice
