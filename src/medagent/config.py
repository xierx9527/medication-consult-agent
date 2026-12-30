"""Runtime settings loaded from environment variables (stdlib only)."""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    root_dir: Path
    labels_dir: Path
    curated_dir: Path
    sources_dir: Path
    var_dir: Path
    host: str = "0.0.0.0"
    port: int = 8000
    qdrant_url: str = ""
    qdrant_collection: str = "medagent_chunks_v1"
    qdrant_timeout: float = 4.0
    qdrant_startup_wait: float = 20.0
    embedding_dim: int = 384
    tz_offset_minutes: int = 480
    max_message_chars: int = 1000
    max_body_bytes: int = 64 * 1024
    chain_top_k: int = 8
    app_version: str = __version__
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        default_root = Path(__file__).resolve().parents[2]
        root = Path(os.environ.get("MEDAGENT_ROOT", str(default_root))).resolve()
        data_dir = Path(os.environ.get("MEDAGENT_DATA_DIR", str(root / "data"))).resolve()
        var_dir = Path(os.environ.get("MEDAGENT_VAR_DIR", str(root / "var"))).resolve()
        return cls(
            root_dir=root,
            labels_dir=Path(os.environ.get("MEDAGENT_LABELS_DIR", str(data_dir / "labels"))).resolve(),
            curated_dir=Path(os.environ.get("MEDAGENT_CURATED_DIR", str(data_dir / "curated"))).resolve(),
            sources_dir=Path(os.environ.get("MEDAGENT_SOURCES_DIR", str(data_dir / "sources"))).resolve(),
            var_dir=var_dir,
            host=os.environ.get("HOST", "0.0.0.0"),
            port=_env_int("PORT", 8000),
            qdrant_url=os.environ.get("QDRANT_URL", "").strip().rstrip("/"),
            qdrant_collection=os.environ.get("MEDAGENT_QDRANT_COLLECTION", "medagent_chunks_v1"),
            qdrant_timeout=_env_float("MEDAGENT_QDRANT_TIMEOUT", 4.0),
            qdrant_startup_wait=_env_float("MEDAGENT_QDRANT_STARTUP_WAIT", 20.0),
            embedding_dim=_env_int("MEDAGENT_EMBEDDING_DIM", 384),
            tz_offset_minutes=_env_int("MEDAGENT_TZ_OFFSET_MINUTES", 480),
            max_message_chars=_env_int("MEDAGENT_MAX_MESSAGE_CHARS", 1000),
            max_body_bytes=_env_int("MEDAGENT_MAX_BODY_BYTES", 64 * 1024),
            chain_top_k=_env_int("MEDAGENT_CHAIN_TOP_K", 8),
        )

    @property
    def tzinfo(self) -> dt.timezone:
        return dt.timezone(dt.timedelta(minutes=self.tz_offset_minutes))

    def local_now(self) -> dt.datetime:
        return dt.datetime.now(dt.timezone.utc).astimezone(self.tzinfo).replace(microsecond=0)

    def local_today(self) -> str:
        return self.local_now().date().isoformat()

    def now_iso(self) -> str:
        return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    def ensure_runtime_dirs(self) -> None:
        self.var_dir.mkdir(parents=True, exist_ok=True)


def read_text(path: Path, default: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return default

