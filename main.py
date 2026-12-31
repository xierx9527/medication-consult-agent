#!/usr/bin/env python3
"""One-click local entry point: python main.py.

Only the Python standard library is required. If the local .env points at a
loopback embedding sidecar and provides LOCAL_BGE_PYTHON / LOCAL_BGE_MODEL_PATH,
this launcher starts that sidecar automatically, waits for it, then starts the
web application. Any sidecar failure leaves the application running with its
normal local-hashing fallback.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from medagent.config import Settings  # noqa: E402
from medagent.server import main as serve  # noqa: E402


def _embedding_health(base_url: str) -> bool:
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "localhost"}:
        return False
    health_url = f"http://{parts.netloc}/health"
    try:
        with urllib.request.urlopen(health_url, timeout=1.5) as response:
            return 200 <= response.status < 300
    except Exception:  # noqa: BLE001
        return False


def _resolve_python(value: str) -> str | None:
    candidate = Path(value).expanduser()
    if candidate.exists():
        return str(candidate)
    located = shutil.which(value)
    return located


class _Sidecar:
    def __init__(self, process: subprocess.Popen, log_file) -> None:
        self.process = process
        self.log_file = log_file

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
        finally:
            self.log_file.close()


def _maybe_start_bge(settings: Settings) -> _Sidecar | None:
    if not settings.external_embedding_enabled:
        return None
    base_url = settings.resolved_embed_base_url
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "localhost"}:
        return None
    if _embedding_health(base_url):
        return None

    python_value = os.environ.get("LOCAL_BGE_PYTHON", "").strip()
    model_value = os.environ.get("LOCAL_BGE_MODEL_PATH", "").strip()
    if not python_value or not model_value:
        print(
            "未配置 LOCAL_BGE_PYTHON / LOCAL_BGE_MODEL_PATH，跳过自动启动 BGE；"
            "应用会按正常降级逻辑运行。",
            flush=True,
        )
        return None
    python = _resolve_python(python_value)
    model_path = Path(model_value).expanduser()
    if not python or not model_path.exists():
        print("本地 BGE 启动路径不存在，跳过自动启动；应用会按正常降级逻辑运行。", flush=True)
        return None

    script = ROOT / "scripts" / "local_embedding_server.py"
    if not script.exists():
        print("未找到 scripts/local_embedding_server.py，跳过自动启动 BGE。", flush=True)
        return None

    settings.ensure_runtime_dirs()
    log_dir = settings.var_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "bge-sidecar.log"
    log_file = log_path.open("a", encoding="utf-8")
    port = parts.port or 80
    command = [
        python,
        str(script),
        "--model-path",
        str(model_path),
        "--port",
        str(port),
    ]
    print(f"正在启动本地 BGE sidecar（日志：{log_path}）...", flush=True)
    try:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    except OSError as exc:
        log_file.close()
        print(f"无法启动本地 BGE sidecar：{exc}", flush=True)
        return None

    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        if _embedding_health(base_url):
            print("本地 BGE sidecar 已就绪。", flush=True)
            return _Sidecar(process, log_file)
        time.sleep(0.5)

    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    log_file.close()
    print("本地 BGE sidecar 未能就绪，应用将继续启动并按降级逻辑运行。", flush=True)
    return None


def _open_browser_when_ready(port: int) -> None:
    if os.environ.get("MEDAGENT_NO_BROWSER", "").strip().lower() in {"1", "true", "yes"}:
        return
    health_url = f"http://127.0.0.1:{port}/api/health"
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as response:
                if 200 <= response.status < 300:
                    webbrowser.open(f"http://127.0.0.1:{port}/")
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)


def main() -> int:
    settings = Settings.from_env()
    sidecar = _maybe_start_bge(settings)
    browser = threading.Thread(
        target=_open_browser_when_ready,
        args=(settings.port,),
        daemon=True,
    )
    browser.start()
    try:
        return serve()
    finally:
        if sidecar is not None:
            sidecar.close()


if __name__ == "__main__":
    raise SystemExit(main())
