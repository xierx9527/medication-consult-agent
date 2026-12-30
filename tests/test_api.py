from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request

from support import cleanup, make_application

from medagent.server import create_server


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app, cls.settings, cls.var_dir = make_application()
        cls.server = create_server(cls.app, host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cleanup(cls.app, cls.var_dir)

    def request(self, method: str, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                raw = response.read()
                payload = json.loads(raw.decode("utf-8")) if raw else None
                return response.status, payload, response.headers
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            payload = json.loads(raw.decode("utf-8")) if raw else None
            return exc.code, payload, exc.headers

    def test_health_and_stats(self):
        status, payload, _ = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertGreaterEqual(payload["labels"], 30)
        self.assertEqual(payload["vector_backend"], "local-hashing")

        status, payload, _ = self.request("GET", "/api/stats")
        self.assertEqual(status, 200)
        self.assertIn("interactions", payload)
        self.assertGreaterEqual(payload["interactions"]["rule_count"], 10)
        tool_names = {tool["name"] for tool in payload["tools"]}
        self.assertTrue(
            {
                "drug_search",
                "knowledge_base_search",
                "drug_label_lookup",
                "interaction_check",
                "dose_unit_convert",
                "medication_reminder",
            }.issubset(tool_names)
        )

    def test_static_index_and_security_headers(self):
        request = urllib.request.Request(self.base + "/", headers={"Accept": "text/html"})
        with urllib.request.urlopen(request, timeout=10) as response:
            html = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn("说明书事实", html)
            self.assertIn("Content-Security-Policy", response.headers)
            self.assertEqual(response.headers.get("X-Frame-Options"), "DENY")
        status, _, _ = self.request("GET", "/api/not-a-real-endpoint")
        self.assertEqual(status, 404)

    def test_chat_endpoint(self):
        status, payload, _ = self.request(
            "POST",
            "/api/chat",
            {"message": "阿莫西林和布洛芬能一起吃吗", "session_id": "api-test-session-1"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["intent"], "interaction")
        self.assertEqual(payload["session_id"], "api-test-session-1")
        self.assertIn("answer", payload)
        self.assertIn("interactions", payload["answer"])
        self.assertTrue(payload["answer"]["citations"])
        self.assertTrue(payload["trace"])

        status, payload, _ = self.request("POST", "/api/chat", {"message": ""})
        self.assertEqual(status, 400)
        self.assertIn("error", payload)

    def test_search_endpoint(self):
        status, payload, _ = self.request(
            "POST",
            "/api/search",
            {
                "query": "一天吃几次",
                "drug_id": "ibuprofen-sr-capsules",
                "top_k": 3,
            },
        )
        self.assertEqual(status, 200)
        self.assertGreaterEqual(payload["result_count"], 1)
        first = payload["results"][0]
        self.assertEqual(first["generic_name"], "布洛芬缓释胶囊")
        self.assertEqual(first["version_date"], "2025-10-01")
        self.assertTrue(first["approval_number"])
        self.assertTrue(first["source_url"])

    def test_unit_conversion_endpoint(self):
        status, payload, _ = self.request(
            "POST",
            "/api/tools/convert",
            {"value": "0.5", "from_unit": "g", "to_unit": "mg"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["display"], "0.5 g = 500 mg")
        status, payload, _ = self.request(
            "POST",
            "/api/tools/convert",
            {"value": "1", "from_unit": "mg", "to_unit": "mL"},
        )
        self.assertEqual(status, 400)
        self.assertIn("不能把 mg 换算成 mL", payload["error"])

    def test_reminder_crud_and_due(self):
        status, payload, _ = self.request(
            "POST",
            "/api/reminders",
            {
                "drug_id": "ibuprofen-sr-capsules",
                "times": ["08:00", "20:00"],
                "note": "API 测试",
            },
        )
        self.assertEqual(status, 201)
        reminder = payload["reminder"]
        self.assertEqual(reminder["times"], ["08:00", "20:00"])
        reminder_id = reminder["id"]

        status, payload, _ = self.request("GET", "/api/reminders")
        self.assertEqual(status, 200)
        self.assertTrue(any(item["id"] == reminder_id for item in payload["reminders"]))

        status, payload, _ = self.request("DELETE", f"/api/reminders/{reminder_id}")
        self.assertEqual(status, 200)
        self.assertTrue(payload["deleted"])
        status, payload, _ = self.request("GET", "/api/reminders")
        self.assertFalse(any(item["id"] == reminder_id for item in payload["reminders"]))
        status, _, _ = self.request("DELETE", f"/api/reminders/{reminder_id}")
        self.assertEqual(status, 404)

        # Invalid time must be rejected.
        status, payload, _ = self.request(
            "POST",
            "/api/reminders",
            {"drug_id": "ibuprofen-sr-capsules", "times": ["25:99"]},
        )
        self.assertEqual(status, 400)
        self.assertIn("HH:MM", payload["error"])

    def test_drug_detail_endpoint(self):
        status, payload, _ = self.request("GET", "/api/drugs/ibuprofen-sr-capsules")
        self.assertEqual(status, 200)
        self.assertEqual(payload["generic_name"], "布洛芬缓释胶囊")
        self.assertEqual(payload["approval_number"], "国药准字H10900089")
        self.assertTrue(payload["summary"]["version_date"])
        self.assertIn("dosage", payload["sections"])
        self.assertTrue(payload["chunks"])

    def test_interaction_table_endpoint(self):
        status, payload, _ = self.request("GET", "/api/interactions")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(payload["rule_count"], 10)
        self.assertEqual(payload["load_warnings"], [])
        self.assertTrue(all("evidence" in rule for rule in payload["rules"]))

    def test_invalid_session_id_is_replaced(self):
        status, payload, _ = self.request(
            "POST",
            "/api/chat",
            {"message": "你好", "session_id": "x"},
        )
        self.assertEqual(status, 200)
        self.assertNotEqual(payload["session_id"], "x")
        self.assertGreaterEqual(len(payload["session_id"]), 8)


if __name__ == "__main__":
    unittest.main()
