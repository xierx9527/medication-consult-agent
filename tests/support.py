from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from medagent.config import Settings  # noqa: E402
from medagent.server import Application  # noqa: E402


def make_settings() -> tuple[Settings, Path]:
    var_dir = Path(tempfile.mkdtemp(prefix="medagent-test-"))
    settings = Settings(
        root_dir=ROOT,
        labels_dir=ROOT / "data" / "labels",
        curated_dir=ROOT / "data" / "curated",
        sources_dir=ROOT / "data" / "sources",
        var_dir=var_dir,
        qdrant_url="",
    )
    return settings, var_dir


def make_application() -> tuple[Application, Settings, Path]:
    settings, var_dir = make_settings()
    return Application(settings), settings, var_dir


def cleanup(app: Application, var_dir: Path) -> None:
    try:
        app.reminders.close()
    finally:
        shutil.rmtree(var_dir, ignore_errors=True)

