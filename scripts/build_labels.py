#!/usr/bin/env python3
"""Build canonical label JSON files from saved snapshots + curated official labels.

Run after fetch_swin_labels.py (and after any edit to data/sources/official_labels.json
or data/curated/drug_catalog.json).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medagent.label_extract import (  # noqa: E402
    extract_official_label,
    extract_swin_label,
    label_holder,
    validate_label,
)


def load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="build only these drug_id values")
    args = parser.parse_args()
    generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    source_config = load_json(ROOT / "data" / "sources" / "swin_labels.json", {})
    catalog = load_json(ROOT / "data" / "curated" / "drug_catalog.json", {"drugs": []})
    population_notes = load_json(ROOT / "data" / "curated" / "population_notes.json", {"drugs": {}})
    catalog_by_id = {item["drug_id"]: item for item in catalog.get("drugs", [])}
    labels: dict[str, dict] = {}

    for entry in source_config.get("labels", []):
        wid = entry["web_his_id"]
        raw_path = ROOT / "data" / "raw" / "swin" / f"{wid}.json"
        if not raw_path.exists():
            continue
        snapshot = load_json(raw_path, {})
        label = extract_swin_label(snapshot, entry, source_config, generated_at)
        labels[label["drug_id"]] = label

    official_dir = ROOT / "data" / "sources" / "official_labels"
    if official_dir.exists():
        for official_path in sorted(official_dir.glob("*.json")):
            official = load_json(official_path, {})
            raw_labels = (
                official.get("labels", []) if isinstance(official, dict) and "labels" in official else [official]
            )
            for raw_label in raw_labels:
                if not isinstance(raw_label, dict) or not raw_label.get("drug_id"):
                    continue
                label = extract_official_label(raw_label, generated_at)
                labels[label["drug_id"]] = label

    output_dir = ROOT / "data" / "labels"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_labels: list[dict] = []
    warnings_by_id: dict[str, list[str]] = {}

    for drug_id, label in sorted(labels.items()):
        if args.only and drug_id not in set(args.only):
            continue
        meta = catalog_by_id.get(drug_id)
        if meta:
            label["risk_tags"] = meta.get("risk_tags", [])
            label["aliases"] = meta.get("aliases", [])
            label["ingredient"] = meta.get("ingredient", "")
        else:
            label.setdefault("risk_tags", [])
            label.setdefault("aliases", [])
            print(f"WARN: no catalog entry for {drug_id}", file=sys.stderr)

        extra_populations = population_notes.get("drugs", {}).get(drug_id, [])
        if extra_populations:
            existing = label.setdefault("special_populations", [])
            seen_rows = {(row.get("category"), row.get("text")) for row in existing}
            for row in extra_populations:
                key = (row.get("category"), row.get("text"))
                if key not in seen_rows and row.get("text"):
                    existing.append(row)
                    seen_rows.add(key)

        composition_text = label.get("composition_text", "")
        if composition_text and "composition" not in label["sections"]:
            label["sections"]["composition"] = composition_text

        warnings = validate_label(label)
        if meta and warnings:
            # Data warnings do not block a build; the manifest makes them visible.
            pass
        warnings_by_id[drug_id] = warnings
        dump_json(output_dir / f"{drug_id}.json", label)
        manifest_labels.append(
            {
                "drug_id": drug_id,
                "generic_name": label.get("generic_name", ""),
                "trade_name": label.get("trade_name", ""),
                "manufacturer": label_holder(label),
                "approval_number": label.get("approval_number", ""),
                "version_date": (label.get("version") or {}).get("effective_version_date", ""),
                "source_type": label.get("source", {}).get("type", ""),
                "risk_tags": label.get("risk_tags", []),
                "required_sections_complete": not any(
                    warning.startswith("missing section") for warning in warnings
                ),
                "warnings": warnings,
            }
        )

    # Remove label files that are no longer produced by this build.
    if not args.only:
        for existing in output_dir.glob("*.json"):
            if existing.name != "_manifest.json" and existing.stem not in labels:
                existing.unlink()

    manifest = {
        "generated_at": generated_at,
        "schema_version": "1.0",
        "count": len(manifest_labels),
        "labels": manifest_labels,
    }
    if not args.only:
        dump_json(output_dir / "_manifest.json", manifest)

    print(f"Built {len(manifest_labels)} label files in {output_dir.relative_to(ROOT)}")
    with_warnings = [item for item in manifest_labels if item["warnings"]]
    if with_warnings:
        print(f"{len(with_warnings)} label(s) have data-quality warnings:")
        for item in with_warnings:
            print(f"  - {item['drug_id']}: {'; '.join(item['warnings'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
