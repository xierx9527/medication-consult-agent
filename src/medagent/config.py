"""Runtime settings loaded from environment variables (stdlib only)."""

from __future__ import annotations

import datetime as dt
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import MutableMapping

from . import __version__

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_DOTENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def load_dotenv_file(
    path: Path, environ: MutableMapping[str, str] | None = None
) -> None:
    """Load a small .env file without overriding already-set environment variables.

    This intentionally supports only the subset used by this project: comments,
    optional ``export`` prefix, KEY=value pairs, and single/double-quoted values.
    It never logs values and is not a replacement for a full dotenv library.
    """

    target = os.environ if environ is None else environ
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not _DOTENV_KEY_RE.match(key):
            continue
        value = value.strip()
        if value[:1] in ("'", '"'):
            quote = value[0]
            end = value.find(quote, 1)
            if end != -1:
                value = value[1:end]
        else:
            value = value.split(" #", 1)[0].strip()
        if key not in target:
            target[key] = value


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
    chat_base_url: str = DEFAULT_OPENAI_BASE_URL
    chat_model: str = ""
    chat_api_key: str = field(default="", repr=False)
    chat_timeout: float = 10.0
    chat_max_tokens: int = 1024
    embed_base_url: str = ""
    embed_model: str = ""
    embed_api_key: str = field(default="", repr=False)
    embed_timeout: float = 30.0
    embed_batch_size: int = 32
    embed_dim: int = 0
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
        load_dotenv_file(root / ".env")
        data_dir = Path(os.environ.get("MEDAGENT_DATA_DIR", str(root / "data"))).resolve()
        var_dir = Path(os.environ.get("MEDAGENT_VAR_DIR", str(root / "var"))).resolve()
        chat_api_key = (
            os.environ.get("MEDAGENT_CHAT_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        embed_api_key = (os.environ.get("MEDAGENT_EMBED_API_KEY") or "").strip()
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
            chat_base_url=(
                os.environ.get("MEDAGENT_CHAT_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or DEFAULT_OPENAI_BASE_URL
            ).strip().rstrip("/"),
            chat_model=(
                os.environ.get("MEDAGENT_CHAT_MODEL")
                or os.environ.get("OPENAI_MODEL")
                or ""
            ).strip(),
            chat_api_key=chat_api_key,
            chat_timeout=_env_float("MEDAGENT_CHAT_TIMEOUT", 10.0),
            chat_max_tokens=_env_int("MEDAGENT_CHAT_MAX_TOKENS", 1024),
            embed_base_url=(
                os.environ.get("MEDAGENT_EMBED_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or ""
            ).strip().rstrip("/"),
            embed_model=(
                os.environ.get("MEDAGENT_EMBED_MODEL")
                or os.environ.get("OPENAI_EMBEDDING_MODEL")
                or ""
            ).strip(),
            embed_api_key=embed_api_key,
            embed_timeout=_env_float("MEDAGENT_EMBED_TIMEOUT", 30.0),
            embed_batch_size=_env_int("MEDAGENT_EMBED_BATCH_SIZE", 32),
            embed_dim=_env_int("MEDAGENT_EMBED_DIM", 0),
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

    @property
    def resolved_embed_base_url(self) -> str:
        return (
            self.embed_base_url or self.chat_base_url or DEFAULT_OPENAI_BASE_URL
        ).rstrip("/")

    @property
    def resolved_embed_api_key(self) -> str:
        if self.embed_api_key:
            return self.embed_api_key
        chat_base = (self.chat_base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        return self.chat_api_key if self.resolved_embed_base_url == chat_base else ""

    @property
    def chat_model_enabled(self) -> bool:
        if not self.chat_model:
            return False
        base = (self.chat_base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        return bool(self.chat_api_key) or base != DEFAULT_OPENAI_BASE_URL

    @property
    def external_embedding_enabled(self) -> bool:
        if not self.embed_model:
            return False
        base = self.resolved_embed_base_url
        return bool(self.resolved_embed_api_key) or base != DEFAULT_OPENAI_BASE_URL


def read_text(path: Path, default: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return default
