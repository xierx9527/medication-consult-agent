from __future__ import annotations

import json
import re
import unittest

from support import ROOT, make_settings

from medagent.interactions import InteractionChecker
from medagent.knowledge import KnowledgeBase
from medagent.label_extract import validate_label


class DataQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings, cls.var_dir = make_settings()
        cls.kb = KnowledgeBase(cls.settings)
        cls.checker = InteractionChecker(
            cls.kb, cls.settings.curated_dir / "interaction_table.json"
        )

    def test_label_count_in_requested_range(self):
        self.assertGreaterEqual(len(self.kb.labels), 30)
        self.assertLessEqual(len(self.kb.labels), 50)

    def test_every_label_has_traceable_required_fields(self):
        for drug_id, label in self.kb.labels.items():
            with self.subTest(drug_id=drug_id):
                sections = label.get("sections", {})
                for required in (
                    "indication",
                    "dosage",
                    "contraindications",
                    "precautions",
                    "interactions",
                    "storage",
                ):
                    self.assertTrue(sections.get(required), f"missing {required}")
                self.assertTrue(label.get("manufacturer") or label.get("marketing_authorization_holder"))
                self.assertTrue(label.get("approval_number"))
                self.assertTrue((label.get("version") or {}).get("effective_version_date"))
                self.assertTrue(label.get("special_populations"))
                source = label.get("source", {})
                self.assertTrue(source.get("page_url") or source.get("url"))
                self.assertTrue(source.get("retrieved_at"))
                self.assertEqual(validate_label(label), [])

    def test_no_missing_source_snapshots_for_swin_labels(self):
        for drug_id, label in self.kb.labels.items():
            source = label.get("source", {})
            if source.get("type") == "hospital_knowledge_base_public_page":
                raw = ROOT / source.get("raw_snapshot", "")
                with self.subTest(drug_id=drug_id):
                    self.assertTrue(raw.is_file(), f"raw snapshot missing: {raw}")

    def test_three_mandatory_high_risk_classes_are_present(self):
        tags = {tag for label in self.kb.labels.values() for tag in label.get("risk_tags", [])}
        for required in ("antibiotic", "psychotropic", "cardiovascular"):
            self.assertIn(required, tags)

    def test_interaction_rule_evidence_is_verbatim(self):
        self.assertGreaterEqual(len(self.checker.rules), 10)
        self.assertEqual(self.checker.load_warnings, [])
        self.assertEqual(len(self.checker._pair_rules), len(self.checker.rules))

    def test_curated_population_notes_come_from_same_label(self):
        notes = json.loads(
            (self.settings.curated_dir / "population_notes.json").read_text(encoding="utf-8")
        )
        for drug_id, rows in notes["drugs"].items():
            label = self.kb.labels[drug_id]
            combined = "\n".join(
                list(label.get("sections", {}).values())
                + [row.get("text", "") for row in label.get("special_populations", [])]
            )
            compact = "".join(combined.split())
            for row in rows:
                with self.subTest(drug_id=drug_id, heading=row["heading"]):
                    # Notes may combine non-adjacent sentences drawn from the
                    # same label; each sentence/excerpt must remain verbatim.
                    parts = [
                        part.strip()
                        for part in re.split(r"(?<=[。！？!?；;])|\n+", row["text"])
                        if part and part.strip()
                    ]
                    self.assertTrue(parts)
                    for part in parts:
                        self.assertIn("".join(part.split()), compact)

    def test_at_least_one_swin_and_one_official_label(self):
        source_types = {
            (label.get("source") or {}).get("type") for label in self.kb.labels.values()
        }
        self.assertIn("hospital_knowledge_base_public_page", source_types)
        self.assertIn("official_manufacturer_website", source_types)


if __name__ == "__main__":
    unittest.main()
