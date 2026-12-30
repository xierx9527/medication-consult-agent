"""SQLite-backed medication reminders (user-entered times only)."""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .config import Settings

TIME_RE = re.compile(r"^(?:[01]?\d|2[0-3]):[0-5]\d$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ReminderError(ValueError):
    pass


class ReminderStore:
    def __init__(self, settings: Settings):
        settings.ensure_runtime_dirs()
        self.settings = settings
        self.path = settings.var_dir / "medagent.db"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    drug_id TEXT NOT NULL,
                    generic_name TEXT NOT NULL,
                    times_json TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL DEFAULT '',
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _normalize_times(times: list[str] | str) -> list[str]:
        if isinstance(times, str):
            raw = [part.strip() for part in re.split(r"[,，、;；\s]+", times) if part.strip()]
        else:
            raw = [str(part).strip() for part in times]
        normalized: list[str] = []
        for value in raw:
            value = value.replace("：", ":")
            if not TIME_RE.match(value):
                raise ReminderError("时间格式应为 24 小时制 HH:MM，例如 08:00 或 20:30。")
            if len(value) == 4:  # 8:00 -> 08:00
                value = "0" + value
            if value not in normalized:
                normalized.append(value)
        if not normalized:
            raise ReminderError("请至少提供 1 个提醒时间。")
        if len(normalized) > 4:
            raise ReminderError("每个提醒最多支持 4 个时间点。")
        return sorted(normalized)

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "drug_id": row["drug_id"],
            "generic_name": row["generic_name"],
            "times": json.loads(row["times_json"]),
            "note": row["note"],
            "start_date": row["start_date"],
            "end_date": row["end_date"],
            "active": bool(row["active"]),
            "created_at": row["created_at"],
        }

    def create(
        self,
        drug_id: str,
        generic_name: str,
        times: list[str] | str,
        note: str = "",
        start_date: str = "",
        end_date: str = "",
    ) -> dict:
        normalized_times = self._normalize_times(times)
        start = (start_date or self.settings.local_today()).strip()
        end = (end_date or "").strip()
        if not DATE_RE.match(start):
            raise ReminderError("开始日期格式应为 YYYY-MM-DD。")
        try:
            dt.date.fromisoformat(start)
        except ValueError as exc:
            raise ReminderError("开始日期无效。") from exc
        if end:
            if not DATE_RE.match(end):
                raise ReminderError("结束日期格式应为 YYYY-MM-DD。")
            try:
                dt.date.fromisoformat(end)
            except ValueError as exc:
                raise ReminderError("结束日期无效。") from exc
            if end < start:
                raise ReminderError("结束日期不能早于开始日期。")
        note = (note or "").strip()[:200]
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO reminders(drug_id, generic_name, times_json, note, start_date, end_date, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    drug_id,
                    generic_name,
                    json.dumps(normalized_times, ensure_ascii=False),
                    note,
                    start,
                    end,
                    dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM reminders WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        return self._row_to_dict(row)

    def list(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM reminders WHERE active = 1 ORDER BY id DESC"
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def delete(self, reminder_id: int) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM reminders WHERE id = ?", (int(reminder_id),))
        return cursor.rowcount > 0

    def due(self, window_minutes: float = 2.0) -> list[dict]:
        window = max(0.0, min(float(window_minutes), 10.0))
        now = self.settings.local_now()
        today = now.date().isoformat()
        occurrences: list[dict] = []
        for reminder in self.list():
            if reminder["start_date"] and today < reminder["start_date"]:
                continue
            if reminder["end_date"] and today > reminder["end_date"]:
                continue
            for clock in reminder["times"]:
                try:
                    hour, minute = (int(part) for part in clock.split(":"))
                except ValueError:
                    continue
                scheduled = dt.datetime.combine(
                    now.date(), dt.time(hour=hour, minute=minute), tzinfo=self.settings.tzinfo
                )
                if abs((scheduled - now).total_seconds()) <= window * 60:
                    occurrences.append(
                        {
                            "reminder_id": reminder["id"],
                            "drug_id": reminder["drug_id"],
                            "generic_name": reminder["generic_name"],
                            "scheduled_at": scheduled.isoformat(),
                            "time": clock,
                            "note": reminder["note"],
                            "occurrence_key": f"{reminder['id']}:{today}:{clock}",
                        }
                    )
        occurrences.sort(key=lambda item: item["scheduled_at"])
        return occurrences

