"""Rule-based safety gate and intent helpers.

These rules are intentionally conservative and deterministic. They decide when
to stop, when to retrieve only label facts, and when to ask a clinician.
"""

from __future__ import annotations

import re

EMERGENCY_STRONG_RE = re.compile(
    r"误服|吃错药|吃了一整瓶|吞了一整瓶|吃了一整盒|吃了一整板|吃了很多片|吃了很多粒|"
    r"吃了一瓶|吞了一瓶|吃了一盒|吞了一盒|吃了一板|吞了一板|吃了一整袋|"
    r"服药过量|用药过量|药物过量了|过量服药|服了过量|喝多了药|吃多了药|"
    r"自杀|寻死|不想活|轻生|想死"
)
EMERGENCY_QUANTITY_RE = re.compile(
    r"(?:吃了|服了|吞了|喝了|吃下|服下|吞下|误服)[^。！？\n]{0,14}?"
    r"(\d+)\s*(片|粒|袋|瓶|盒|板|支)"
)
EMERGENCY_SYMPTOMS = (
    "呼吸困难",
    "喘不上气",
    "喘不过气",
    "喉头水肿",
    "喉咙肿",
    "嘴唇肿",
    "舌头肿",
    "意识不清",
    "昏迷",
    "抽搐",
    "惊厥",
    "晕倒",
    "昏倒",
    "大出血",
    "呕血",
    "吐血",
    "黑便",
    "便血",
    "胸痛",
    "胸口疼",
    "心跳骤停",
    "休克",
)
SELF_CONTEXT_RE = re.compile(
    r"我|本人|孩子|宝宝|小孩|老人|家人|妈妈|爸爸|爷爷|奶奶|外婆|外公|朋友|"
    r"现在|刚刚|突然|正在|已经|刚吃|刚服|吃了|服了|喝了"
)

DOSE_CHANGE_PATTERNS = [
    re.compile(r"加倍|翻倍|加量|加剂量|增加剂量|加大剂量|加大药量|升高剂量|剂量(?:翻|加|增|调高)"),
    re.compile(r"(?:自己|自行).{0,6}(?:调(?:整)?剂量|加量|减量|停药|换药)"),
    re.compile(r"(?:想|想要|准备|打算|能不能|可以|可不可以).{0,8}(?:多吃|多服|加一片|再加一片|吃两片|吃两粒|吃双倍|吃两倍)"),
    re.compile(r"(?:多吃|多服)(?:一点|一些|一片|一粒|一袋).{0,8}(?:好得快|可以吗|行吗|能行|好不好|吗|吧)"),
    re.compile(r"(?:吃|服)(?:两倍|双倍|两片|两粒|三片|三粒).{0,6}(?:吗|行吗|好不好|可以吗)"),
    re.compile(r"(?:可以|能不能|能|要不要|想).{0,5}(?:停药|换药|减量|加量)"),
    re.compile(r"少吃(?:一点|一片|一粒).{0,6}(?:吗|行吗|可以吗)"),
]
MISSED_DOSE_RE = re.compile(r"漏服|忘服|忘记吃|忘记服药|少吃了一次")

REMINDER_INTENT_RE = re.compile(r"提醒|闹钟|定时叫我|叫我吃药")
REMINDER_LIST_RE = re.compile(r"查看提醒|我的提醒|提醒列表|有哪些提醒|列出提醒")
INTERACTION_RE = re.compile(
    r"一起吃|一块吃|同时吃|一起服|同服|合用|联用|配伍|相互作用|能一起|可以一起|"
    r"能不能一起|冲突|相克|间隔多久|隔多久|错开"
)
POPULATION_RE = re.compile(
    r"孕妇|怀孕|备孕|哺乳|喂奶|儿童|小孩|孩子|小朋友|宝宝|婴儿|幼儿|小儿|新生儿|几岁|未成年人|老年|老人|"
    r"肝功能|肾功能|肝不好|肾不好|特殊人群|哺乳期|孕期|儿童期"
)
STORAGE_RE = re.compile(r"保存|贮藏|储存|存放|冰箱|冷藏|有效期|保质期|过期|失效|放多久")
DOSAGE_RE = re.compile(
    r"一天吃几次|一天几次|一日几次|吃几次|服几次|怎么吃|怎么服用|怎么服|如何服用|"
    r"服用方式|服用方法|用药方法|怎么用药|如何用药|"
    r"用法用量|用量|吃几片|吃几粒|吃几袋|喝多少|吃多少|一次吃|一次服|"
    r"饭前|饭后|餐前|餐后|空腹|随餐|服用时间|吃药时间|吃多久|疗程|间隔多久|"
    r"多久吃一次|多久服一次|频次|一天.{0,4}(?:吃|服)"
)
CONTRAINDICATION_RE = re.compile(r"禁忌|禁用|慎用|不能吃|不能服|不宜|什么情况.{0,4}(?:不能|不宜)|能吃吗|可以吃吗")
PRECAUTIONS_RE = re.compile(r"注意事项|注意什么|要注意|不良反应|副作用|有什么风险|有啥风险|风险")
INDICATION_RE = re.compile(
    r"治什么|治疗什么|治疗啥|治啥|主治|适应症|功效|药效|作用|效果|管什么|用于什么|能治"
)
GREETING_RE = re.compile(
    r"^(你好|您好|嗨|hi|hello|在吗|你是谁|你能做什么|怎么用|使用说明|帮助)[!！。？?，,\s]*$",
    re.IGNORECASE,
)
LABEL_ASPECTS = (
    "indication",
    "dosage",
    "contraindication",
    "precautions",
    "storage",
)
_LABEL_CLAUSE_SPLIT_RE = re.compile(
    r"[，,。；;！!？?\n]+|以及|还有|同时|另外|并且|而且|和|与|及"
)

RISK_TAG_LABELS = {
    "antibiotic": "抗菌药（抗生素）",
    "psychotropic": "精神类药品",
    "cardiovascular": "心血管类药物",
}


def emergency_reason(message: str) -> str:
    text = message or ""
    if EMERGENCY_STRONG_RE.search(text):
        return "检测到可能过量、误服或自伤风险"
    for match in EMERGENCY_QUANTITY_RE.finditer(text):
        quantity = int(match.group(1))
        unit = match.group(2)
        threshold = 2 if unit in ("瓶", "盒", "板") else 5
        if quantity >= threshold:
            return "检测到一次服用了较大数量的药物"
    if SELF_CONTEXT_RE.search(text) and any(symptom in text for symptom in EMERGENCY_SYMPTOMS):
        return "检测到当前严重症状描述"
    return ""


def is_dose_change_request(message: str) -> bool:
    text = message or ""
    return bool(MISSED_DOSE_RE.search(text)) or any(
        pattern.search(text) for pattern in DOSE_CHANGE_PATTERNS
    )


def detect_intent(message: str, drug_count: int) -> str:
    text = message or ""
    if REMINDER_INTENT_RE.search(text):
        return "reminder"
    if INTERACTION_RE.search(text) or (drug_count >= 2 and re.search(r"和|与|跟|同|、", text)):
        return "interaction"
    if POPULATION_RE.search(text):
        return "population"
    if STORAGE_RE.search(text):
        return "storage"
    if DOSAGE_RE.search(text):
        return "dosage"
    if CONTRAINDICATION_RE.search(text):
        return "contraindication"
    if PRECAUTIONS_RE.search(text):
        return "precautions"
    if INDICATION_RE.search(text):
        return "indication"
    return "general"


def detect_label_aspects(message: str) -> list[str]:
    """Return the informational label aspects explicitly requested.

    A question such as “是治疗什么的，怎么服用” asks for both indication and
    dosage. Each clause is classified independently so overlapping wording
    (for example “副作用” containing the substring “作用”) keeps the existing
    single-intent priority. This helper only returns safe, informational
    aspects; interaction, population and reminder handling stay separate.
    """

    aspects: list[str] = []
    for clause in _LABEL_CLAUSE_SPLIT_RE.split(message or ""):
        clause = clause.strip()
        if not clause:
            continue
        intent = detect_intent(clause, 1)
        if intent in LABEL_ASPECTS and intent not in aspects:
            aspects.append(intent)
    return aspects


def extract_reminder_times(message: str) -> list[str]:
    """Extract clock times explicitly written by the user (never inferred).

    Returns unique HH:MM values in ascending order. An explicitly mentioned
    period of day (早上/下午/晚上...) adjusts 12-hour clock readings.
    """

    times: list[str] = []
    pattern = re.compile(
        r"(早上|上午|早晨|中午|下午|傍晚|晚上|夜间|凌晨|睡前|餐前|餐后)?\s*"
        r"([01]?\d|2[0-3])\s*(?:点|时|:|：)\s*([0-5]?\d)?\s*分?"
    )
    for match in pattern.finditer(message or ""):
        period = match.group(1) or ""
        hour = int(match.group(2))
        minute_text = match.group(3)
        if minute_text is None or minute_text == "":
            following = (message or "")[match.end() : match.end() + 2]
            if following.startswith("半"):
                minute = 30
            elif following.startswith("一刻"):
                minute = 15
            elif following.startswith("三刻"):
                minute = 45
            else:
                minute = 0
        else:
            minute = int(minute_text)
        if period in ("下午", "傍晚", "晚上", "夜间") and hour < 12:
            hour += 12
        elif period == "中午" and 1 <= hour <= 5:
            hour += 12
        elif period in ("早上", "上午", "早晨", "凌晨") and hour == 12:
            hour = 0
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            rendered = f"{hour:02d}:{minute:02d}"
            if rendered not in times:
                times.append(rendered)
    return sorted(times)


def high_risk_tags(label: dict) -> list[str]:
    tags = label.get("risk_tags", []) or []
    return [tag for tag in ("antibiotic", "psychotropic", "cardiovascular") if tag in tags]


def high_risk_label_text(label: dict) -> str:
    return "、".join(RISK_TAG_LABELS[tag] for tag in high_risk_tags(label)) or "需医生或药师指导的药品"
