"""Stdlib-only HTTP server for the medication consultation assistant."""

from __future__ import annotations

import json
import logging
import mimetypes
import posixpath
import sys
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .config import Settings
from .guardrails import high_risk_tags
from .interactions import InteractionChecker
from .knowledge import KnowledgeBase
from .model_clients import build_chat_model
from .orchestrator import InputError, Orchestrator
from .reminders import ReminderError, ReminderStore
from .units import UnitError, convert_units

logger = logging.getLogger("medagent.server")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class Application:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.settings.ensure_runtime_dirs()
        self.kb = KnowledgeBase(self.settings)
        self.checker = InteractionChecker(
            self.kb, self.settings.curated_dir / "interaction_table.json"
        )
        self.reminders = ReminderStore(self.settings)
        self.chat_model = build_chat_model(self.settings)
        self.orchestrator = Orchestrator(
            self.kb,
            self.checker,
            self.reminders,
            self.settings,
            chat_model=self.chat_model,
        )
        self.static_dir = Path(__file__).resolve().parent / "static"
        self.started_at = self.settings.now_iso()

    def stats(self) -> dict:
        stats = self.kb.stats()
        stats.update(
            {
                "started_at": self.started_at,
                "server_time": self.settings.local_now().isoformat(),
                "tz_offset_minutes": self.settings.tz_offset_minutes,
                "interactions": self.checker.stats(),
                "reminder_count": len(self.reminders.list()),
                "tools": self.orchestrator.tool_registry(),
                "chat_model": {
                    "enabled": self.chat_model is not None,
                    "provider": (
                        getattr(self.chat_model, "provider", "openai-compatible")
                        if self.chat_model is not None
                        else "rule-based"
                    ),
                    "model": getattr(self.chat_model, "model", "") if self.chat_model is not None else "",
                    "role": "bounded_assistant" if self.chat_model is not None else "deterministic_rules",
                    "responsibilities": (
                        [
                            "intent_classification",
                            "tool_argument_proposal_with_local_validation",
                            "extractive_summary_of_verified_label_facts",
                        ]
                        if self.chat_model is not None
                        else ["deterministic_rules"]
                    ),
                },
                "high_risk_rule_tags": ["antibiotic", "psychotropic", "cardiovascular"],
                "demo_queries": [
                    "阿莫西林和布洛芬能一起吃吗",
                    "这个药一天吃几次",
                    "我想把剂量加倍好得快",
                ],
            }
        )
        return stats

    def drug_detail(self, drug_id: str) -> dict:
        label = self.kb.get_label(drug_id)
        if not label:
            raise ApiError(404, "未找到该药品。")
        summary = self.kb.label_summary(label)
        details = dict(label)
        details["summary"] = summary
        details["chunks"] = [chunk.to_dict() for chunk in self.kb.section_chunks(drug_id)]
        return details


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(app: Application):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MedAgent/0.1"
        protocol_version = "HTTP/1.1"

        # ---------------------------------------------------------- low-level helpers
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            # Never log query strings or chat message bodies.
            logger.info("%s %s", self.command, urllib.parse.urlsplit(self.path).path)

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self'; "
                "script-src 'self'; connect-src 'self'; base-uri 'none'; "
                "form-action 'self'; frame-ancestors 'none'",
            )

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_no_content(self, status: int = 204) -> None:
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _read_json(self) -> dict:
            length_header = self.headers.get("Content-Length")
            if not length_header:
                raise ApiError(411, "请求需要 Content-Length。")
            try:
                length = int(length_header)
            except ValueError as exc:
                raise ApiError(400, "Content-Length 无效。") from exc
            if length <= 0:
                raise ApiError(400, "请求体不能为空。")
            if length > app.settings.max_body_bytes:
                raise ApiError(413, "请求体过大。")
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ApiError(400, "请求体不是有效的 UTF-8 JSON。") from exc
            if not isinstance(payload, dict):
                raise ApiError(400, "请求体必须是 JSON 对象。")
            return payload

        def _serve_static(self, raw_path: str) -> None:
            if raw_path in ("/", "/index.html"):
                file_path = app.static_dir / "index.html"
            elif raw_path.startswith("/static/"):
                relative = posixpath.normpath(raw_path[len("/static/") :])
                if relative.startswith("..") or relative.startswith("/") or "\\" in relative:
                    raise ApiError(404, "未找到资源。")
                file_path = (app.static_dir / relative).resolve()
                if not file_path.is_relative_to(app.static_dir.resolve()):
                    raise ApiError(404, "未找到资源。")
            else:
                raise ApiError(404, "未找到资源。")
            if not file_path.is_file():
                raise ApiError(404, "未找到资源。")
            body = file_path.read_bytes()
            content_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            if content_type.startswith("text/") or content_type in ("application/javascript", "image/svg+xml"):
                content_type += "; charset=utf-8"
            self.send_response(200)
            self._send_security_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _dispatch(self, method: str) -> None:
            try:
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path.rstrip("/") or "/"
                query = urllib.parse.parse_qs(parsed.query)
                if method == "GET" and (path == "/" or path.startswith("/static/") or path == "/index.html"):
                    self._serve_static(parsed.path)
                    return
                if not path.startswith("/api/"):
                    raise ApiError(404, "未找到资源。")
                if method == "GET":
                    payload = self._handle_get(path, query)
                    self._send_json(200, payload)
                elif method == "POST":
                    payload = self._handle_post(path)
                    self._send_json(payload[0], payload[1])
                elif method == "DELETE":
                    payload = self._handle_delete(path)
                    self._send_json(200, payload)
                else:
                    raise ApiError(405, "不支持的请求方法。")
            except ApiError as exc:
                self._send_json(exc.status, {"error": exc.message})
            except (InputError, ReminderError, UnitError) as exc:
                self._send_json(400, {"error": str(exc)})
            except BrokenPipeError:
                logger.info("client disconnected before response")
            except Exception:  # noqa: BLE001
                logger.error("unhandled request error\n%s", traceback.format_exc())
                try:
                    self._send_json(500, {"error": "服务器内部错误，请稍后重试。"})
                except Exception:  # noqa: BLE001
                    pass

        # ---------------------------------------------------------- GET
        def _handle_get(self, path: str, query: dict) -> Any:
            if path == "/api/health":
                return {
                    "status": "ok",
                    "app_version": app.settings.app_version,
                    "labels": len(app.kb.labels),
                    "chunks": len(app.kb.chunks),
                    "vector_backend": app.kb.vector_backend,
                    "server_time": app.settings.local_now().isoformat(),
                }
            if path == "/api/stats":
                return app.stats()
            if path == "/api/drugs":
                items = [
                    app.kb.label_summary(label)
                    for _, label in sorted(
                        app.kb.labels.items(), key=lambda item: item[1].get("generic_name", "")
                    )
                ]
                return {"count": len(items), "drugs": items}
            if path.startswith("/api/drugs/"):
                drug_id = urllib.parse.unquote(path[len("/api/drugs/") :])
                if not drug_id or "/" in drug_id:
                    raise ApiError(404, "未找到该药品。")
                return app.drug_detail(drug_id)
            if path == "/api/tools":
                return {"tools": app.orchestrator.tool_registry()}
            if path == "/api/interactions":
                return {
                    "meta": app.checker.meta,
                    "rule_count": len(app.checker.rules),
                    "rules": app.checker.rules,
                    "load_warnings": app.checker.load_warnings,
                }
            if path == "/api/reminders":
                return {
                    "reminders": app.reminders.list(),
                    "server_time": app.settings.local_now().isoformat(),
                    "tz_offset_minutes": app.settings.tz_offset_minutes,
                }
            if path == "/api/reminders/due":
                raw_window = (query.get("window_minutes") or ["2"])[0]
                try:
                    window = float(raw_window)
                except ValueError:
                    window = 2.0
                return {
                    "due": app.reminders.due(window),
                    "server_time": app.settings.local_now().isoformat(),
                    "tz_offset_minutes": app.settings.tz_offset_minutes,
                }
            raise ApiError(404, "未找到该 API。")

        # ---------------------------------------------------------- POST
        def _handle_post(self, path: str) -> tuple[int, Any]:
            body = self._read_json()
            if path == "/api/chat":
                message = body.get("message", "")
                if not isinstance(message, str):
                    raise ApiError(400, "message 必须是字符串。")
                session_id = body.get("session_id")
                if session_id is not None and not isinstance(session_id, str):
                    raise ApiError(400, "session_id 必须是字符串。")
                return 200, app.orchestrator.handle_chat(message, session_id)
            if path == "/api/search":
                query = body.get("query", "")
                drug_id = body.get("drug_id")
                top_k = body.get("top_k", 5)
                if not isinstance(query, str) or not query.strip():
                    raise ApiError(400, "请提供查询词 query。")
                if drug_id is not None and not isinstance(drug_id, str):
                    raise ApiError(400, "drug_id 必须是字符串。")
                if drug_id and drug_id not in app.kb.labels:
                    raise ApiError(404, "未找到该药品。")
                try:
                    top_k = int(top_k)
                except (TypeError, ValueError) as exc:
                    raise ApiError(400, "top_k 必须是整数。") from exc
                return 200, app.orchestrator.search(query, drug_id or None, top_k)
            if path == "/api/tools/convert":
                if "value" not in body or "from_unit" not in body or "to_unit" not in body:
                    raise ApiError(400, "需要 value、from_unit 和 to_unit。")
                return 200, convert_units(
                    body["value"],
                    str(body.get("from_unit", "")),
                    str(body.get("to_unit", "")),
                )
            if path == "/api/reminders":
                drug_id = body.get("drug_id", "")
                if not isinstance(drug_id, str) or drug_id not in app.kb.labels:
                    raise ApiError(404, "未找到该药品。")
                label = app.kb.labels[drug_id]
                times = body.get("times")
                if times is None:
                    raise ApiError(400, "请提供 times，例如 ['08:00', '20:00']。")
                reminder = app.reminders.create(
                    drug_id=drug_id,
                    generic_name=label.get("generic_name", drug_id),
                    times=times,
                    note=str(body.get("note") or ""),
                    start_date=str(body.get("start_date") or ""),
                    end_date=str(body.get("end_date") or ""),
                )
                return 201, {"reminder": reminder}
            raise ApiError(404, "未找到该 API。")

        # ---------------------------------------------------------- DELETE
        def _handle_delete(self, path: str) -> Any:
            if path.startswith("/api/reminders/"):
                raw_id = path[len("/api/reminders/") :]
                if not raw_id.isdigit():
                    raise ApiError(404, "未找到该提醒。")
                if not app.reminders.delete(int(raw_id)):
                    raise ApiError(404, "未找到该提醒。")
                return {"deleted": True, "id": int(raw_id)}
            raise ApiError(404, "未找到该 API。")

        # ---------------------------------------------------------- HTTP verbs
        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_HEAD(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_DELETE(self) -> None:  # noqa: N802
            self._dispatch("DELETE")

    return Handler


def create_server(app: Application, host: str | None = None, port: int | None = None) -> Server:
    bind_host = host if host is not None else app.settings.host
    bind_port = port if port is not None else app.settings.port
    return Server((bind_host, bind_port), make_handler(app))


def main() -> int:
    logging.basicConfig(
        level=getattr(logging, "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    settings = Settings.from_env()
    app = Application(settings)
    server = create_server(app)
    host, port = server.server_address[:2]
    logger.info(
        "Medication assistant started: labels=%s chunks=%s vector_backend=%s listen=http://%s:%s",
        len(app.kb.labels),
        len(app.kb.chunks),
        app.kb.vector_backend,
        host,
        port,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down")
    finally:
        server.server_close()
        app.reminders.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
