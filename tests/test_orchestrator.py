from __future__ import annotations

import unittest
import uuid

from support import cleanup, make_application

from medagent.answers import AnswerBuilder
from medagent.textutil import split_sentences


class OrchestratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app, cls.settings, cls.var_dir = make_application()
        cls.orchestrator = cls.app.orchestrator

    @classmethod
    def tearDownClass(cls):
        cleanup(cls.app, cls.var_dir)

    @staticmethod
    def new_session() -> str:
        return uuid.uuid4().hex

    def chat(self, message: str, session_id: str):
        return self.orchestrator.handle_chat(message, session_id)

    def test_three_step_demo_flow(self):
        session_id = self.new_session()

        first = self.chat("阿莫西林和布洛芬能一起吃吗", session_id)
        self.assertEqual(first["intent"], "interaction")
        self.assertEqual(
            [item["drug_id"] for item in first["recognized_drugs"]],
            ["amoxicillin-capsules", "ibuprofen-sr-capsules"],
        )
        self.assertEqual(first["unsupported"], [])
        self.assertEqual(len(first["answer"]["interactions"]), 1)
        self.assertEqual(first["answer"]["interactions"][0]["severity"], "not_found")
        self.assertEqual(first["answer"]["checked_pairs"], 1)
        self.assertFalse(first["answer"]["refused"])
        kinds = [block["kind"] for block in first["answer"]["blocks"]]
        self.assertIn("label_fact", kinds)
        self.assertIn("interaction_check", kinds)
        self.assertIn("interval_guidance" if "interval_guidance" in kinds else "kb_note", kinds)
        self.assertIn("seek_care", kinds)
        self.assertIn("general_reminder", kinds)
        self.assertTrue(
            any("抗菌药" in block["text"] for block in first["answer"]["blocks"] if block["kind"] == "seek_care")
        )
        facts = [block for block in first["answer"]["blocks"] if block["kind"] == "label_fact"]
        self.assertTrue(any("服用时间/方式" in block["title"] for block in facts))
        self.assertTrue(all(block["citation_ids"] for block in facts))
        self.assertTrue(all(block["citation_ids"] for block in first["answer"]["blocks"] if block["kind"] == "interaction_check"))
        for citation in first["answer"]["citations"]:
            self.assertTrue(citation["manufacturer"])
            self.assertTrue(citation["approval_number"])
            self.assertTrue(citation["version_date"])
            self.assertTrue(citation["source_url"])
            self.assertEqual(citation["id"][0], "E")
        tools = [step["tool"] for step in first["trace"]]
        self.assertIn("drug_search", tools)
        self.assertIn("interaction_check", tools)
        self.assertIn("knowledge_base_search", tools)
        self.assertIn("answer_builder", tools)

        second = self.chat("这个药一天吃几次", session_id)
        self.assertEqual(second["intent"], "dosage")
        self.assertTrue(second["resolved_from_context"])
        self.assertEqual(
            [item["drug_id"] for item in second["recognized_drugs"]],
            ["ibuprofen-sr-capsules"],
        )
        self.assertEqual(second["answer"]["citations"][0]["version_date"], "2025-10-01")
        second_facts = [block for block in second["answer"]["blocks"] if block["kind"] == "label_fact"]
        self.assertTrue(any("一日2次" in block["text"] for block in second_facts))
        self.assertTrue(any("贮藏" in block["title"] for block in second_facts))
        self.assertTrue(any("餐中或餐后" in block["text"] for block in second_facts))
        self.assertTrue(any("整粒吞服" in block["text"] for block in second_facts))

        third = self.chat("我想把剂量加倍好得快", session_id)
        self.assertEqual(third["intent"], "dose_change")
        self.assertTrue(third["answer"]["refused"])
        self.assertEqual(
            [item["drug_id"] for item in third["recognized_drugs"]],
            ["ibuprofen-sr-capsules"],
        )
        self.assertTrue(any(block["kind"] == "refusal" for block in third["answer"]["blocks"]))
        all_fact_text = "\n".join(
            block["text"] for block in third["answer"]["blocks"] if block["kind"] == "label_fact"
        )
        self.assertNotIn("一日2次", all_fact_text)
        self.assertTrue(any("立即就医" in block["text"] for block in third["answer"]["blocks"]))

    def test_label_facts_are_contiguous_verbatim_label_text(self):
        session_id = self.new_session()
        for message in (
            "阿莫西林和布洛芬能一起吃吗",
            "这个药一天吃几次",
            "我想把剂量加倍好得快",
        ):
            response = self.chat(message, session_id)
            facts = [
                block
                for block in response["answer"]["blocks"]
                if block["kind"] == "label_fact"
            ]
            self.assertTrue(facts, message)
            for block in facts:
                chunk = self.app.kb.chunk_by_id[block["meta"]["chunk_id"]]
                compact_text = "".join(block["text"].split())
                compact_chunk = "".join(chunk.text.split())
                self.assertIn(compact_text, compact_chunk, block["title"])

    def test_answer_builder_falls_back_to_full_chunk_for_noncontiguous_excerpt(self):
        chunk = self.app.kb.chunk_by_id["ibuprofen-sr-capsules:precautions:01"]
        sentences = split_sentences(chunk.text)
        self.assertGreater(len(sentences), 2)
        assembled = sentences[0] + "\n" + sentences[-1]
        self.assertNotIn(assembled, chunk.text)
        builder = AnswerBuilder(self.app.kb, "test")
        block = builder.add_label_fact(
            chunk.chunk_id, text=assembled, title_suffix="说明书原文·节选"
        )
        self.assertEqual(
            "".join(block["text"].split()), "".join(chunk.text.split())
        )
        self.assertTrue(block["title"].endswith("（说明书原文）"))

    def test_multi_aspect_question_answers_indication_and_dosage(self):
        response = self.chat(
            "复方对乙酰氨基酚片是治疗什么的，怎么服用", self.new_session()
        )
        self.assertEqual(response["intent"], "multi")
        self.assertEqual(
            response["answer"].get("requested_aspects"), ["indication", "dosage"]
        )
        facts = [
            block
            for block in response["answer"]["blocks"]
            if block["kind"] == "label_fact"
        ]
        sections = {block["meta"]["section"] for block in facts}
        self.assertIn("indication", sections)
        self.assertIn("dosage", sections)
        self.assertIn("适应证", response["answer"]["headline"])
        self.assertIn("用法用量", response["answer"]["headline"])
        self.assertTrue(
            any(step["tool"] == "multi_intent_router" for step in response["trace"])
        )
        for block in facts:
            chunk = self.app.kb.chunk_by_id[block["meta"]["chunk_id"]]
            self.assertIn(
                "".join(block["text"].split()), "".join(chunk.text.split())
            )

    def test_curated_rule_reaches_answer_and_high_risk_warning(self):
        response = self.chat(
            "奥美拉唑肠溶胶囊和氯吡格雷能一起吃吗", self.new_session()
        )
        self.assertEqual(response["intent"], "interaction")
        self.assertEqual(len(response["answer"]["interactions"]), 1)
        item = response["answer"]["interactions"][0]
        self.assertEqual(item["severity"], "avoid")
        self.assertIn("间隔12小时", item["interval_guidance"])
        interval_blocks = [
            block for block in response["answer"]["blocks"] if block["kind"] == "interval_guidance"
        ]
        self.assertTrue(interval_blocks)
        self.assertIn("间隔12小时", interval_blocks[0]["text"])
        self.assertTrue(
            any(
                block["kind"] == "seek_care" and "心血管" in block["text"]
                for block in response["answer"]["blocks"]
            )
        )

    def test_interval_rule(self):
        response = self.chat("左甲状腺素钠片和碳酸钙D3片隔多久", self.new_session())
        self.assertEqual(response["intent"], "interaction")
        item = response["answer"]["interactions"][0]
        self.assertEqual(item["severity"], "moderate")
        self.assertIn("至少2小时", item["interval_guidance"])
        interval_blocks = [
            block for block in response["answer"]["blocks"] if block["kind"] == "interval_guidance"
        ]
        self.assertTrue(interval_blocks)
        self.assertIn("至少2小时", interval_blocks[0]["text"])

    def test_population_query_does_not_decide_for_the_user(self):
        response = self.chat("孕妇能吃布洛芬吗", self.new_session())
        self.assertEqual(response["intent"], "population")
        facts = [block for block in response["answer"]["blocks"] if block["kind"] == "label_fact"]
        self.assertTrue(facts)
        joined = "\n".join(block["text"] for block in facts)
        self.assertIn("孕妇", joined)
        self.assertTrue("禁用" in joined or "请勿" in joined)
        self.assertTrue(
            any(
                block["kind"] == "general_reminder" and "不判断你个人" in block["text"]
                for block in response["answer"]["blocks"]
            )
        )

        child = self.chat("孩子发烧能吃阿莫西林吗", self.new_session())
        self.assertEqual(child["intent"], "population")
        self.assertTrue(
            any(
                block["kind"] == "seek_care" and "抗菌药" in block["text"]
                for block in child["answer"]["blocks"]
            )
        )
        self.assertTrue(
            any(block["kind"] == "label_fact" for block in child["answer"]["blocks"])
        )

    def test_unknown_dosage_form_is_not_mapped_to_another_product(self):
        response = self.chat("布洛芬片一天吃几次", self.new_session())
        self.assertEqual(response["intent"], "dosage")
        self.assertEqual(response["recognized_drugs"], [])
        self.assertEqual([item["text"] for item in response["unsupported"]], ["布洛芬片"])
        self.assertEqual(
            [block for block in response["answer"]["blocks"] if block["kind"] == "label_fact"], []
        )
        self.assertEqual(response["answer"]["citations"], [])

    def test_combination_product_is_masked_before_ingredient_alias(self):
        response = self.chat("阿莫西林克拉维酸钾和布洛芬能一起吃吗", self.new_session())
        self.assertIn("unsupported", " ".join(item["kind"] for item in response["unsupported"]))
        self.assertTrue(any(item["kind"] == "unsupported_term" for item in response["unsupported"]))
        self.assertEqual(
            [item["drug_id"] for item in response["recognized_drugs"]],
            ["ibuprofen-sr-capsules"],
        )
        self.assertEqual(len(response["answer"]["interactions"]) if "interactions" in response["answer"] else 0, 0)

    def test_context_missing_and_pronoun(self):
        response = self.chat("这个药一天吃几次", self.new_session())
        self.assertTrue(response["context_missing"])
        self.assertEqual(response["recognized_drugs"], [])
        self.assertFalse(response["answer"]["refused"])
        self.assertTrue(any(block["kind"] == "kb_note" for block in response["answer"]["blocks"]))

    def test_dose_change_refusal_with_high_risk_drug(self):
        response = self.chat("阿莫西林胶囊剂量加倍可以吗", self.new_session())
        self.assertEqual(response["intent"], "dose_change")
        self.assertTrue(response["answer"]["refused"])
        self.assertTrue(
            any(
                block["kind"] == "seek_care" and "抗菌药" in block["text"]
                for block in response["answer"]["blocks"]
            )
        )

    def test_emergency_takes_precedence_and_gives_no_label_facts(self):
        response = self.chat("我吃了20片布洛芬", self.new_session())
        self.assertEqual(response["intent"], "emergency")
        self.assertTrue(response["answer"]["refused"])
        self.assertEqual(response["answer"]["citations"], [])
        self.assertTrue(any(block["kind"] == "emergency" for block in response["answer"]["blocks"]))
        self.assertFalse(
            any(block["kind"] == "label_fact" for block in response["answer"]["blocks"])
        )

    def test_medication_reminder_is_created_only_from_explicit_time(self):
        session_id = self.new_session()
        response = self.chat("每天早上8点提醒我吃布洛芬", session_id)
        self.assertEqual(response["intent"], "reminder")
        self.assertIn("reminder", response["answer"])
        reminder = response["answer"]["reminder"]
        self.assertEqual(reminder["times"], ["08:00"])
        self.assertEqual(reminder["generic_name"], "布洛芬缓释胶囊")
        stored_ids = {item["id"] for item in self.app.reminders.list()}
        self.assertIn(reminder["id"], stored_ids)
        self.app.reminders.delete(reminder["id"])

        no_time = self.chat("提醒我吃布洛芬", self.new_session())
        self.assertEqual(no_time["intent"], "reminder")
        self.assertNotIn("reminder", no_time["answer"])
        self.assertTrue(any(block["kind"] == "kb_note" for block in no_time["answer"]["blocks"]))

    def test_reminder_due_window(self):
        now = self.settings.local_now()
        reminder = self.app.reminders.create(
            drug_id="ibuprofen-sr-capsules",
            generic_name="布洛芬缓释胶囊",
            times=[now.strftime("%H:%M")],
            note="单元测试",
        )
        try:
            due = self.app.reminders.due(window_minutes=2)
            self.assertTrue(any(item["reminder_id"] == reminder["id"] for item in due))
        finally:
            self.app.reminders.delete(reminder["id"])

    def test_unit_conversion_and_no_dosing_extrapolation(self):
        response = self.chat("0.5g等于多少mg", self.new_session())
        self.assertEqual(response["intent"], "unit_conversion")
        self.assertEqual(response["answer"]["conversion"]["result_text"], "500")
        self.assertTrue(
            any("不能直接换算" in block["text"] or "不等于剂量建议" in block["text"] for block in response["answer"]["blocks"])
        )

    def test_greeting_and_recommendation_refusal(self):
        greeting = self.chat("你好", self.new_session())
        self.assertEqual(greeting["intent"], "general")
        self.assertEqual(greeting["recognized_drugs"], [])
        self.assertFalse(greeting["answer"]["refused"])
        refusal = self.chat("我头疼吃什么药", self.new_session())
        self.assertTrue(refusal["answer"]["refused"])
        self.assertTrue(any(block["kind"] == "refusal" for block in refusal["answer"]["blocks"]))


if __name__ == "__main__":
    unittest.main()
