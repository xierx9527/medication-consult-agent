from __future__ import annotations

import unittest

from support import make_settings  # noqa: F401  (adds src/ to sys.path)

from medagent.tool_policy import (
    ToolPlanError,
    execute_dose_conversion,
    looks_like_conversion_request,
    validate_tool_plan,
)


class ToolPolicyTests(unittest.TestCase):
    def validate(self, raw, *, message="0.5克换算毫克", allowed=("dose_unit_convert",), recognized=()):
        return validate_tool_plan(
            raw,
            allowed_tools=allowed,
            recognized_drug_ids=recognized,
            message=message,
            max_query_chars=1000,
        )

    def test_conversion_gate_does_not_hijack_dosage_questions(self):
        self.assertTrue(looks_like_conversion_request("0.5克换算毫克"))
        self.assertTrue(looks_like_conversion_request("0.5克=?mg"))
        self.assertFalse(looks_like_conversion_request("0.3g规格一天吃多少mg"))
        self.assertFalse(looks_like_conversion_request("我吃了0.5g布洛芬"))
        self.assertFalse(looks_like_conversion_request("0.5克等于多少"))

    def test_dose_unit_plan_requires_original_values_and_units(self):
        raw = {
            "tool": "dose_unit_convert",
            "arguments": {"value": "0.5", "from_unit": "g", "to_unit": "mg"},
        }
        plan = self.validate(raw)
        self.assertEqual(plan["arguments"], {"value": "0.5", "from_unit": "g", "to_unit": "mg"})
        with self.assertRaises(ToolPlanError):
            self.validate(
                {
                    "tool": "dose_unit_convert",
                    "arguments": {"value": "1", "from_unit": "g", "to_unit": "mg"},
                }
            )
        with self.assertRaises(ToolPlanError):
            self.validate(
                {
                    "tool": "dose_unit_convert",
                    "arguments": {"value": "0.5", "from_unit": "kg", "to_unit": "mg"},
                }
            )
        with self.assertRaises(ToolPlanError):
            self.validate(raw, message="0.5克")

    def test_unknown_tool_and_schema_fields_are_rejected(self):
        self.assertIsNone(self.validate({"tool": None}))
        with self.assertRaises(ToolPlanError):
            self.validate({"tool": "medication_reminder", "arguments": {}})
        with self.assertRaises(ToolPlanError):
            self.validate(
                {
                    "tool": "dose_unit_convert",
                    "arguments": {
                        "value": "0.5",
                        "from_unit": "g",
                        "to_unit": "mg",
                        "invented": "x",
                    },
                }
            )
        with self.assertRaises(ToolPlanError):
            self.validate({"tool": "dose_unit_convert", "arguments": []})

    def test_knowledge_search_plan_is_normalized_and_validated(self):
        plan = self.validate(
            {
                "tool": "knowledge_base_search",
                "arguments": {
                    "query": "布洛芬缓释胶囊 用法用量",
                    "sections": ["dosage", "dosage"],
                    "top_k": 2,
                },
            },
            allowed=("knowledge_base_search",),
        )
        self.assertEqual(plan["arguments"]["sections"], ["dosage"])
        self.assertEqual(plan["arguments"]["top_k"], 2)
        with self.assertRaises(ToolPlanError):
            self.validate(
                {
                    "tool": "knowledge_base_search",
                    "arguments": {"sections": ["not_a_real_section"]},
                },
                allowed=("knowledge_base_search",),
            )
        with self.assertRaises(ToolPlanError):
            self.validate(
                {
                    "tool": "knowledge_base_search",
                    "arguments": {"query": "布洛芬", "top_k": 99},
                },
                allowed=("knowledge_base_search",),
            )

    def test_drug_search_and_interaction_ids_are_grounded(self):
        plan = self.validate(
            {"tool": "drug_search", "arguments": {"query": "布洛芬缓释胶囊"}},
            allowed=("drug_search",),
        )
        self.assertEqual(plan["arguments"]["query"], "布洛芬缓释胶囊")
        with self.assertRaises(ToolPlanError):
            self.validate(
                {"tool": "drug_search", "arguments": {"query": "x"}},
                allowed=("drug_search",),
            )
        recognized = ("amoxicillin-capsules", "ibuprofen-sr-capsules")
        plan = self.validate(
            {
                "tool": "interaction_check",
                "arguments": {"drug_ids": list(recognized)},
            },
            allowed=("interaction_check",),
            recognized=recognized,
        )
        self.assertEqual(plan["arguments"]["drug_ids"], list(recognized))
        with self.assertRaises(ToolPlanError):
            self.validate(
                {
                    "tool": "interaction_check",
                    "arguments": {"drug_ids": list(recognized) + ["not-a-drug"]},
                },
                allowed=("interaction_check",),
                recognized=recognized,
            )

    def test_reminder_times_must_appear_in_user_message(self):
        recognized = ("ibuprofen-sr-capsules",)
        plan = self.validate(
            {
                "tool": "medication_reminder",
                "arguments": {
                    "action": "create",
                    "drug_id": "ibuprofen-sr-capsules",
                    "times": ["08:00"],
                    "note": "仅按原话",
                },
            },
            message="每天早上8点提醒我吃布洛芬缓释胶囊",
            allowed=("medication_reminder",),
            recognized=recognized,
        )
        self.assertEqual(plan["arguments"]["times"], ["08:00"])
        with self.assertRaises(ToolPlanError):
            self.validate(
                {
                    "tool": "medication_reminder",
                    "arguments": {
                        "action": "create",
                        "drug_id": "ibuprofen-sr-capsules",
                        "times": ["08:00"],
                    },
                },
                message="提醒我吃布洛芬缓释胶囊",
                allowed=("medication_reminder",),
                recognized=recognized,
            )
        with self.assertRaises(ToolPlanError):
            self.validate(
                {"tool": "medication_reminder", "arguments": {"action": "delete"}},
                allowed=("medication_reminder",),
                recognized=recognized,
            )

    def test_execute_cross_dimension_conversion_returns_controlled_error(self):
        plan = self.validate(
            {
                "tool": "dose_unit_convert",
                "arguments": {"value": "0.5", "from_unit": "g", "to_unit": "mL"},
            },
            message="0.5克换算mL",
        )
        result = execute_dose_conversion(plan)
        self.assertIn("error", result)
        self.assertIn("只支持质量单位之间", result["error"])


if __name__ == "__main__":
    unittest.main()
