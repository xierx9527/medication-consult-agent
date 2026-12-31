from __future__ import annotations

import unittest

from support import make_settings  # noqa: F401  (ensures src is on sys.path)

from medagent.guardrails import (
    detect_label_aspects,
    detect_intent,
    emergency_reason,
    extract_reminder_times,
    is_dose_change_request,
)
from medagent.units import UnitError, convert_units, detect_conversion_request
from medagent.textutil import keyword_excerpt


class GuardrailTests(unittest.TestCase):
    def test_emergency_quantity_detection(self):
        self.assertTrue(emergency_reason("我吃了20片布洛芬"))
        self.assertTrue(emergency_reason("孩子误服了一整瓶药"))
        self.assertTrue(emergency_reason("我现在胸痛得厉害"))
        self.assertTrue(emergency_reason("我不想活了"))
        self.assertFalse(emergency_reason("阿司匹林能治胸痛吗"))
        self.assertFalse(emergency_reason("布洛芬片一天吃几次"))

    def test_dose_change_detection(self):
        for text in (
            "我想把剂量加倍好得快",
            "我能不能把剂量加倍",
            "漏服了能多吃一片吗",
            "我可以停药吗",
            "我想减量",
            "漏服了怎么办",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_dose_change_request(text))
        for text in ("这个药一天吃几次", "布洛芬缓释胶囊一天吃几次", "布洛芬片一天吃几次"):
            with self.subTest(text=text):
                self.assertFalse(is_dose_change_request(text))

    def test_intent_priorities(self):
        self.assertEqual(detect_intent("阿莫西林和布洛芬能一起吃吗", 2), "interaction")
        self.assertEqual(detect_intent("这个药一天吃几次", 1), "dosage")
        self.assertEqual(detect_intent("孕妇能吃布洛芬吗", 1), "population")
        self.assertEqual(detect_intent("布洛芬缓释胶囊怎么保存", 1), "storage")
        self.assertEqual(detect_intent("布洛芬缓释胶囊的注意事项", 1), "precautions")
        self.assertEqual(detect_intent("每天8点提醒我吃布洛芬", 1), "reminder")

    def test_multi_aspect_request_detection(self):
        self.assertEqual(
            detect_label_aspects("复方对乙酰氨基酚片是治疗什么的，怎么服用"),
            ["indication", "dosage"],
        )
        self.assertEqual(
            detect_label_aspects("布洛芬缓释胶囊的适应症和用法用量"),
            ["indication", "dosage"],
        )
        self.assertEqual(
            detect_label_aspects("这个药有什么药效和服用方式"),
            ["indication", "dosage"],
        )
        self.assertEqual(detect_label_aspects("布洛芬缓释胶囊的副作用"), ["precautions"])
        self.assertEqual(detect_label_aspects("这个药一天吃几次"), ["dosage"])
        self.assertEqual(
            detect_intent("复方对乙酰氨基酚片是治疗什么的", 1), "indication"
        )

    def test_reminder_time_extraction_never_infers_missing_clock_times(self):
        self.assertEqual(extract_reminder_times("每天8点提醒我吃布洛芬"), ["08:00"])
        self.assertEqual(
            extract_reminder_times("每天早上8点和晚上8点提醒我"),
            ["08:00", "20:00"],
        )
        self.assertEqual(extract_reminder_times("每天8点半和20:15"), ["08:30", "20:15"])
        self.assertEqual(extract_reminder_times("一天三次，每次一片"), [])
        self.assertEqual(extract_reminder_times("提醒我每天吃药"), [])

    def test_unit_conversion(self):
        result = convert_units("0.5", "g", "mg")
        self.assertEqual(result["result_text"], "500")
        self.assertEqual(result["display"], "0.5 g = 500 mg")
        self.assertIn("不提供剂量", result["disclaimer"])
        with self.assertRaises(UnitError):
            convert_units("1", "mg", "mL")
        with self.assertRaises(UnitError):
            convert_units("1", "mg", "片")
        detected = detect_conversion_request("请问0.5克等于多少毫克？")
        self.assertIsNotNone(detected)
        self.assertEqual(detected["result_text"], "500")
        self.assertIsNone(detect_conversion_request("这个药一天吃几次"))

    def test_keyword_excerpt_keeps_intervening_label_text(self):
        text = "第一句。第二句需要关注。第三句是间隔原文。第四句也需要关注。第五句。"
        excerpt, hits = keyword_excerpt(text, ["需要关注"], max_sentences=2)
        self.assertEqual(hits, 2)
        self.assertIn("第三句是间隔原文", excerpt)
        self.assertIn(excerpt, text)


if __name__ == "__main__":
    unittest.main()
