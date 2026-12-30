from __future__ import annotations

import unittest

from support import make_settings

from medagent.interactions import InteractionChecker
from medagent.knowledge import KnowledgeBase


class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings, cls.var_dir = make_settings()
        cls.kb = KnowledgeBase(cls.settings)
        cls.checker = InteractionChecker(
            cls.kb, cls.settings.curated_dir / "interaction_table.json"
        )

    def test_curated_rule_loads_without_warnings(self):
        self.assertEqual(self.checker.load_warnings, [])
        self.assertGreaterEqual(len(self.checker.rules), 10)

    def test_known_avoid_pair(self):
        result = self.checker.check(["omeprazole-ec-capsules", "clopidogrel-tablets"])
        self.assertEqual(result["checked_pairs"], 1)
        item = result["results"][0]
        self.assertEqual(item["severity"], "avoid")
        self.assertEqual(item["source"], "curated_table")
        self.assertIn("避免", item["summary"])
        self.assertIn("间隔12小时", item["interval_guidance"])

    def test_rule_is_symmetric(self):
        forward = self.checker.check(["omeprazole-ec-capsules", "clopidogrel-tablets"])
        backward = self.checker.check(["clopidogrel-tablets", "omeprazole-ec-capsules"])
        self.assertEqual(forward["results"][0]["rule_id"], backward["results"][0]["rule_id"])

    def test_interval_rule_uses_label_wording(self):
        result = self.checker.check(["levothyroxine-tablets", "calcium-carbonate-d3-tablets"])
        item = result["results"][0]
        self.assertEqual(item["severity"], "moderate")
        self.assertIn("至少2小时", item["interval_guidance"])
        self.assertEqual(item["source"], "curated_table")

    def test_no_direct_record_is_not_reported_as_safe(self):
        result = self.checker.check(["amoxicillin-capsules", "ibuprofen-sr-capsules"])
        item = result["results"][0]
        self.assertEqual(item["severity"], "not_found")
        self.assertEqual(item["source"], "label_sections_scanned")
        self.assertIn("未检索到不等于绝对安全", item["summary"])

    def test_duplicate_acetaminophen_pair(self):
        result = self.checker.check(
            ["acetaminophen-tablets", "compound-paracetamol-tablets"]
        )
        item = result["results"][0]
        self.assertEqual(item["severity"], "major")
        self.assertIn("每片含对乙酰氨基酚250毫克", item["summary"])

    def test_auto_scan_finds_direct_label_mention(self):
        # This pair is intentionally not in the curated table; warfarin's
        # interaction field names spironolactone as reducing its effect.
        result = self.checker.check(["warfarin-tablets", "spironolactone-tablets"])
        item = result["results"][0]
        self.assertEqual(item["source"], "label_text_scan")
        self.assertEqual(item["severity"], "moderate")
        self.assertTrue(any(ev["drug_id"] == "warfarin-tablets" for ev in item["evidence"]))

    def test_requires_two_distinct_drugs(self):
        self.assertEqual(self.checker.check(["ibuprofen-sr-capsules"])["checked_pairs"], 0)
        self.assertEqual(
            self.checker.check(["ibuprofen-sr-capsules", "ibuprofen-sr-capsules"])["checked_pairs"], 0
        )


if __name__ == "__main__":
    unittest.main()

