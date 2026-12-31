from __future__ import annotations

import unittest

from support import make_application  # noqa: F401  (adds src/ to sys.path)

from medagent.answer_summary import (
    build_summary_block,
    build_summary_candidates,
    summary_covers_aspects,
    validate_summary_ids,
)


class AnswerSummaryTests(unittest.TestCase):
    def answer(self):
        return {
            "blocks": [
                {
                    "kind": "label_fact",
                    "title": "药A · 用法用量",
                    "text": "第一句原文。第二句原文。",
                    "citation_ids": ["E1"],
                },
                {
                    "kind": "label_fact",
                    "title": "药A · 注意事项",
                    "text": "第三句原文。",
                    "citation_ids": ["E2"],
                },
                {
                    "kind": "general_reminder",
                    "title": "通用安全提醒",
                    "text": "这不是说明书原文。",
                    "citation_ids": [],
                },
            ],
            "citations": [{"id": "E1"}, {"id": "E2"}],
        }

    def test_candidates_only_use_verified_label_facts(self):
        candidates = build_summary_candidates(self.answer())
        self.assertEqual(
            [item["text"] for item in candidates],
            ["第一句原文。", "第二句原文。", "第三句原文。"],
        )
        self.assertEqual([item["id"] for item in candidates], [1, 2, 3])
        self.assertEqual(candidates[0]["citation_ids"], ["E1"])
        self.assertNotIn("这不是说明书原文。", [item["text"] for item in candidates])

    def test_summary_ids_are_bounded_unique_and_typed(self):
        candidates = build_summary_candidates(self.answer())
        self.assertEqual([item["id"] for item in validate_summary_ids([2, 1], candidates)], [2, 1])
        for invalid in ([0], [4], [1, 1], [1, 2, 3], ["1"], [True]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    validate_summary_ids(invalid, candidates)

    def test_summary_block_is_clearly_not_a_label_fact(self):
        candidates = build_summary_candidates(self.answer())
        selected = validate_summary_ids([3, 1], candidates)
        before = self.answer()["blocks"][0]["text"]
        block = build_summary_block(selected)
        self.assertEqual(block["kind"], "ai_summary")
        self.assertEqual(block["text"], "第三句原文。\n第一句原文。")
        self.assertEqual(block["citation_ids"], ["E2", "E1"])
        self.assertEqual(block["meta"]["source_block_kind"], "label_fact")
        self.assertIn("已校验", block["title"])
        self.assertEqual(self.answer()["blocks"][0]["text"], before)

    def test_multi_aspect_coverage_requires_every_requested_section(self):
        self.assertFalse(
            summary_covers_aspects(
                [{"section": "dosage"}], ["indication", "dosage"]
            )
        )
        self.assertTrue(
            summary_covers_aspects(
                [{"section": "indication"}, {"section": "dosage"}],
                ["indication", "dosage"],
            )
        )
        self.assertTrue(summary_covers_aspects([{"section": "dosage"}], ["dosage"]))


if __name__ == "__main__":
    unittest.main()
