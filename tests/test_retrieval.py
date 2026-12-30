from __future__ import annotations

import unittest

from support import make_settings

from medagent.knowledge import KnowledgeBase


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings, cls.var_dir = make_settings()
        cls.kb = KnowledgeBase(cls.settings)

    def test_chunks_have_unique_ids_and_metadata(self):
        self.assertGreater(len(self.kb.chunks), 400)
        self.assertEqual(len(self.kb.chunks), len(self.kb.chunk_by_id))
        for chunk in self.kb.chunks[:20]:
            citation = self.kb.citation(chunk.chunk_id)
            self.assertEqual(citation["generic_name"], self.kb.labels[chunk.drug_id]["generic_name"])
            self.assertTrue(citation["approval_number"])
            self.assertTrue(citation["version_date"])
            self.assertEqual(citation["quote"], chunk.text)
            self.assertTrue(citation["source_url"])

    def test_dosage_query_hits_right_product_and_section(self):
        # The orchestrator routes a recognized product + intent to a section
        # filter before retrieval, so mirror that route here.
        results = self.kb.search(
            "一天吃几次",
            top_k=3,
            drug_ids=["ibuprofen-sr-capsules"],
            sections=["dosage"],
        )
        self.assertTrue(results)
        top = results[0]
        self.assertEqual(top.chunk.drug_id, "ibuprofen-sr-capsules")
        self.assertEqual(top.chunk.section, "dosage")
        self.assertIn("一日2次", top.chunk.text)

    def test_hybrid_search_finds_potential_interaction_sections_for_each_drug(self):
        results = self.kb.search(
            "奥美拉唑与氯吡格雷的相互作用",
            top_k=6,
            drug_ids=["omeprazole-ec-capsules", "clopidogrel-tablets"],
            sections=["interactions"],
        )
        found_drugs = {result.chunk.drug_id for result in results[:4]}
        self.assertEqual(
            found_drugs, {"omeprazole-ec-capsules", "clopidogrel-tablets"}
        )
        self.assertTrue(all(result.chunk.section == "interactions" for result in results))

    def test_storage_query_can_be_filtered_to_storage_section(self):
        results = self.kb.search(
            "密封 保存 贮藏",
            top_k=3,
            drug_ids=["ibuprofen-sr-capsules"],
            sections=["storage"],
        )
        self.assertTrue(results)
        self.assertIn("密封保存", results[0].chunk.text)

    def test_no_result_for_empty_or_absent_drug_filter(self):
        self.assertEqual(self.kb.search("   ", top_k=3), [])
        self.assertEqual(
            self.kb.search("布洛芬", top_k=3, drug_ids=["not-a-real-drug"]), []
        )

    def test_citation_contains_required_provenance_fields(self):
        result = self.kb.search(
            "用法用量", top_k=1, drug_ids=["ibuprofen-sr-capsules"], sections=["dosage"]
        )[0]
        citation = self.kb.citation(result.chunk.chunk_id, "E1")
        for field in (
            "chunk_id",
            "generic_name",
            "manufacturer",
            "approval_number",
            "version_date",
            "section_label",
            "quote",
            "source_url",
            "retrieved_at",
        ):
            self.assertTrue(citation[field], f"empty citation field {field}")
        self.assertEqual(citation["id"], "E1")


if __name__ == "__main__":
    unittest.main()
