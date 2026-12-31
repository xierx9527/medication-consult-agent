from __future__ import annotations

import json
import re
import shutil
import unittest

from support import ROOT, make_settings

from medagent.entities import DrugMatcher
from medagent.knowledge import KnowledgeBase
from medagent.textutil import html_to_text, normalize_for_match


class AliasFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings, cls.var_dir = make_settings()
        cls.kb = KnowledgeBase(cls.settings)
        cls.matcher = DrugMatcher(cls.kb.labels, cls.kb.catalog)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.var_dir, ignore_errors=True)

    def test_official_english_aliases_are_loaded_and_product_specific(self):
        for query, drug_id, alias in (
            ("Loratadine Tablets一天吃几次", "loratadine-tablets", "Loratadine Tablets"),
            ("Acarbose Capsules一天吃几次", "acarbose-capsules", "Acarbose Capsules"),
            (
                "Ibuprofen Sustained-release Capsules一天吃几次",
                "ibuprofen-sr-capsules",
                "Ibuprofen Sustained-release Capsules",
            ),
        ):
            with self.subTest(query=query):
                result = self.matcher.match(query)
                self.assertEqual([item.drug_id for item in result.mentions], [drug_id])
                mention = result.mentions[0]
                self.assertEqual(mention.matched_alias, alias)
                self.assertEqual(mention.match_type, "english")
                self.assertFalse(mention.assumed_product)

    def test_trade_alias_still_protects_dosage_form(self):
        recognized = self.matcher.match("贝希一天吃几次")
        self.assertEqual([item.drug_id for item in recognized.mentions], ["acarbose-capsules"])
        self.assertEqual(recognized.mentions[0].matched_alias, "贝希")
        wrong_form = self.matcher.match("贝希片一天吃几次")
        self.assertEqual(wrong_form.mentions, [])
        self.assertIn("unsupported_variant", [item["kind"] for item in wrong_form.unsupported])

    def test_catalog_english_aliases_match_official_raw_label_name(self):
        count = 0
        for drug in self.kb.catalog.get("drugs", []):
            drug_id = drug.get("drug_id", "")
            label = self.kb.labels.get(drug_id, {})
            raw = ROOT / (label.get("source") or {}).get("raw_snapshot", "")
            if not raw.is_file():
                continue
            payload = json.loads(raw.read_text(encoding="utf-8")).get("payload", {})
            data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
            name_html = data.get("药品名称", "") if isinstance(data, dict) else ""
            match = re.search(r"英文名称[：:]\s*([^\n]+)", html_to_text(name_html))
            official = match.group(1).strip() if match else ""
            for alias in drug.get("aliases", []) or []:
                if isinstance(alias, dict) and alias.get("type") == "english":
                    count += 1
                    self.assertEqual(alias["text"], official, drug.get("generic_name", drug_id))
        self.assertGreaterEqual(count, 30)

    def test_curated_aliases_have_no_cross_product_or_unsupported_collision(self):
        by_key: dict[str, set[str]] = {}
        for drug_id, label in self.kb.labels.items():
            texts = [
                label.get("generic_name", ""),
                label.get("trade_name", ""),
                label.get("ingredient", ""),
            ]
            texts += [
                alias.get("text", "") if isinstance(alias, dict) else alias
                for alias in label.get("aliases", []) or []
            ]
            for item in self.kb.catalog.get("drugs", []):
                if item.get("drug_id") == drug_id:
                    texts += [
                        alias.get("text", "") if isinstance(alias, dict) else alias
                        for alias in item.get("aliases", []) or []
                    ]
            for text in texts:
                key = normalize_for_match(text)
                if key:
                    by_key.setdefault(key, set()).add(drug_id)
        collisions = {key: ids for key, ids in by_key.items() if len(ids) > 1}
        self.assertEqual(collisions, {})
        unsupported = {
            normalize_for_match(item if isinstance(item, str) else item.get("text", ""))
            for item in self.kb.catalog.get("unsupported_terms", []) or []
        }
        self.assertEqual(set(by_key) & unsupported, set())


if __name__ == "__main__":
    unittest.main()
