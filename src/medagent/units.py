"""Mass/volume unit conversion only. Never converts tablets, doses, or frequency."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


class UnitError(ValueError):
    pass


MASS_FACTORS = {
    "kg": Decimal("1000"),
    "g": Decimal("1"),
    "mg": Decimal("0.001"),
    "ug": Decimal("0.000001"),
    "ng": Decimal("0.000000001"),
}
VOLUME_FACTORS = {
    "L": Decimal("1"),
    "mL": Decimal("0.001"),
}
CONVERSION_DISCLAIMER = (
    "本工具只做质量或体积单位换算，不提供剂量、频次、片数或疗程建议。"
)
UNIT_ALIASES = {
    "kg": "kg",
    "千克": "kg",
    "公斤": "kg",
    "g": "g",
    "克": "g",
    "mg": "mg",
    "毫克": "mg",
    "μg": "ug",
    "µg": "ug",
    "mcg": "ug",
    "ug": "ug",
    "微克": "ug",
    "ng": "ng",
    "纳克": "ng",
    "L": "L",
    "l": "L",
    "升": "L",
    "mL": "mL",
    "ml": "mL",
    "毫升": "mL",
}
_UNIT_PATTERN = "|".join(
    re.escape(alias) for alias in sorted(UNIT_ALIASES, key=len, reverse=True)
)
_CONVERSION_RE = re.compile(
    rf"(?P<value>\d+(?:\.\d+)?)\s*(?P<from>{_UNIT_PATTERN})\s*"
    r"(?:等于|等于多少|是|=|＝|换算成|换算为|换成|转换成|折合|合)\s*"
    rf"(?:多少|几)?\s*(?P<to>{_UNIT_PATTERN})(?![A-Za-z])"
)
_NUMERIC_UNIT_RE = re.compile(
    rf"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>{_UNIT_PATTERN})(?![A-Za-z])"
)
_TARGET_UNIT_RE = re.compile(
    rf"(?:等于|相当于|换算(?:成|为)?|转换成|折算(?:成|为)?|折合(?:成|为)?|换成|是|=|＝)"
    rf"\s*[?？]?\s*(?:多少|几)?\s*(?P<unit>{_UNIT_PATTERN})(?![A-Za-z])"
)


def _clean_number(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def canonical_unit(unit: str) -> str:
    key = (unit or "").strip()
    if key in UNIT_ALIASES:
        return UNIT_ALIASES[key]
    if key.lower() in UNIT_ALIASES:
        return UNIT_ALIASES[key.lower()]
    raise UnitError(f"不支持的单位：{unit}")


def convert_units(value, from_unit: str, to_unit: str) -> dict:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise UnitError("数值格式不正确。") from exc
    if not amount.is_finite() or amount < 0 or amount > Decimal("1000000000000"):
        raise UnitError("数值需为非负且不超过 1e12。")
    source = canonical_unit(from_unit)
    target = canonical_unit(to_unit)
    if source in MASS_FACTORS and target in MASS_FACTORS:
        dimension = "mass"
        factors = MASS_FACTORS
    elif source in VOLUME_FACTORS and target in VOLUME_FACTORS:
        dimension = "volume"
        factors = VOLUME_FACTORS
    else:
        raise UnitError("只支持质量单位之间，或体积单位之间的换算；不能把 mg 换算成 mL，也不能换算成片/粒/IU。")
    result = amount * factors[source] / factors[target]
    return {
        "value": float(amount),
        "from_unit": source,
        "to_unit": target,
        "result": float(result),
        "result_text": _clean_number(result),
        "dimension": dimension,
        "display": f"{_clean_number(amount)} {source} = {_clean_number(result)} {target}",
        "disclaimer": CONVERSION_DISCLAIMER,
    }


def numeric_unit_pairs(text: str) -> list[dict]:
    """Return explicit ``number + unit`` pairs from user text.

    Used to verify model-proposed tool arguments against the original message:
    the model may normalise a unit or number format, but may not invent a value
    or a measurement that the user did not write.
    """

    pairs: list[dict] = []
    for match in _NUMERIC_UNIT_RE.finditer(text or ""):
        try:
            amount = Decimal(match.group("value"))
            unit = canonical_unit(match.group("unit"))
        except (InvalidOperation, UnitError):
            continue
        pairs.append(
            {
                "value": amount,
                "value_text": match.group("value"),
                "unit": unit,
                "start": match.start(),
                "end": match.end(),
            }
        )
    return pairs


def conversion_target_units(text: str) -> list[str]:
    """Return target units explicitly written after a conversion cue."""

    units: list[str] = []
    for match in _TARGET_UNIT_RE.finditer(text or ""):
        try:
            unit = canonical_unit(match.group("unit"))
        except UnitError:
            continue
        if unit not in units:
            units.append(unit)
    return units


def detect_conversion_request(message: str) -> dict | None:
    match = _CONVERSION_RE.search(message or "")
    if not match:
        return None
    try:
        return convert_units(match.group("value"), match.group("from"), match.group("to"))
    except UnitError as exc:
        return {
            "error": str(exc),
            "from_unit": match.group("from"),
            "to_unit": match.group("to"),
            "value": float(match.group("value")),
            "disclaimer": CONVERSION_DISCLAIMER,
        }
