#!/usr/bin/env python3
"""Fetch public Chinese drug-label snapshots from the SWIN instruction page.

The script is intentionally dependency-free and rate-limited. It stores the raw
API response plus a fetch log so every structured field can be traced back to
the exact page and retrieval time.

Usage:
    python scripts/fetch_swin_labels.py
    python scripts/fetch_swin_labels.py --ids 38666 100001212
    python scripts/fetch_swin_labels.py --force
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_INDEX = ROOT / "data" / "sources" / "swin_labels.json"
RAW_DIR = ROOT / "data" / "raw" / "swin"
LOG_PATH = RAW_DIR / "_fetch_log.json"

HEADERS = {
    "User-Agent": (
        "MedicationConsultAgent/0.1 (educational RAG demo; "
        "contact: local repository owner)"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "https://swin.zy91.com/pages/m-instruction/m.instruction.html",
    "X-Requested-With": "XMLHttpRequest",
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def fetch_once(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return json.loads(response.read().decode(charset, "replace"))


def fetch_label(entry: dict, source: dict, retries: int = 7, delay: float = 4.0) -> dict:
    wid = entry["web_his_id"]
    api_url = source["api_template"].format(web_his_id=wid)
    page_url = source["page_template"].format(web_his_id=wid)
    last_error = ""

    for attempt in range(1, retries + 1):
        try:
            payload = fetch_once(api_url)
            if str(payload.get("code")) != "200" or not payload.get("data"):
                raise RuntimeError(
                    f"unexpected payload code={payload.get('code')} "
                    f"message={payload.get('message')}"
                )
            raw_path = RAW_DIR / f"{wid}.json"
            save_json(
                raw_path,
                {
                    "web_his_id": wid,
                    "expected_generic": entry.get("expected_generic"),
                    "slug": entry.get("slug"),
                    "source_name": source.get("source_name"),
                    "source_type": source.get("source_type"),
                    "api_url": api_url,
                    "page_url": page_url,
                    "retrieved_at": utc_now(),
                    "payload": payload,
                },
            )
            return {
                "web_his_id": wid,
                "status": "ok",
                "attempts": attempt,
                "raw_path": raw_path.relative_to(ROOT).as_posix(),
                "api_url": api_url,
                "fetched_at": utc_now(),
            }
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
                try:
                    wait = max(20, int(float(retry_after)) + 3)
                except (TypeError, ValueError):
                    wait = 30 + attempt * 15
            elif 500 <= exc.code < 600:
                wait = 10 + attempt * 5
            else:
                wait = 6
        except Exception as exc:  # noqa: BLE001 - log and retry bounded
            last_error = f"{type(exc).__name__}: {exc}"
            wait = 6 + attempt * 3

        if attempt < retries:
            print(
                f"[retry {attempt}/{retries}] id={wid} {last_error}; "
                f"waiting {wait}s",
                flush=True,
            )
            time.sleep(wait)
        else:
            time.sleep(delay)

    return {
        "web_his_id": wid,
        "status": "error",
        "error": last_error,
        "api_url": api_url,
        "attempted_at": utc_now(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="*", type=int, help="fetch only these web_his_id values")
    parser.add_argument("--force", action="store_true", help="refetch labels already on disk")
    parser.add_argument("--delay", type=float, default=8.0, help="seconds between successful calls")
    parser.add_argument("--retries", type=int, default=8)
    args = parser.parse_args()

    source = load_json(SOURCE_INDEX, {})
    entries = source.get("labels", [])
    if args.ids:
        wanted = set(args.ids)
        entries = [item for item in entries if item["web_his_id"] in wanted]
        missing = wanted - {item["web_his_id"] for item in entries}
        if missing:
            print(f"IDs not present in {SOURCE_INDEX.name}: {sorted(missing)}", file=sys.stderr)
            return 2
    if not entries:
        print("No labels selected.", file=sys.stderr)
        return 2

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    log = load_json(LOG_PATH, {"runs": []})
    results = []
    for index, entry in enumerate(entries, start=1):
        wid = entry["web_his_id"]
        raw_path = RAW_DIR / f"{wid}.json"
        if raw_path.exists() and not args.force:
            print(f"[{index}/{len(entries)}] skip existing id={wid}")
            results.append(
                {
                    "web_his_id": wid,
                    "status": "skipped_existing",
                    "raw_path": raw_path.relative_to(ROOT).as_posix(),
                }
            )
            continue

        print(
            f"[{index}/{len(entries)}] fetch id={wid} "
            f"({entry.get('expected_generic', '?')})",
            flush=True,
        )
        result = fetch_label(entry, source, retries=args.retries, delay=args.delay)
        results.append(result)
        print(f"    -> {result['status']}", flush=True)
        if result["status"] == "ok":
            time.sleep(args.delay)

    log["runs"].append({"finished_at": utc_now(), "results": results})
    save_json(LOG_PATH, log)

    failed = [item for item in results if item["status"] == "error"]
    print(
        f"Done: {len(results) - len(failed)} ok/skipped, {len(failed)} failed. "
        f"Log: {LOG_PATH.relative_to(ROOT)}"
    )
    if failed:
        for item in failed:
            print(f"  FAILED {item['web_his_id']}: {item.get('error')}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
