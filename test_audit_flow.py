"""Regression tests for one audit followed by the main model's final decision."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import unittest

from audit_agent import (
    ACCEPT_OBJECTION, AGGRAVATION_CONTRADICTION, AGREE, CERTAIN, DISAGREE, KEEP_MAIN,
    MISSED_HAZARD, NEEDS_HUMAN_REVIEW, NO_ERROR, UNCERTAIN, VISUAL_CONTRADICTION, AuditAgent,
)
from evaluate_dev import (
    DEFAULT_DATASET, predict_one, print_comparison, run_audit, score_result, summarize,
)
from hazard_recognizer import build_prediction, load_knowledge


AGREEMENT = {
    "decision": AGREE, "certainty": CERTAIN, "issue": NO_ERROR, "anchor": "", "evidence": "",
}


def objection(issue=VISUAL_CONTRADICTION, **fields):
    return {
        "decision": DISAGREE, "certainty": CERTAIN, "issue": issue,
        "anchor": "画面左侧穿黄色反光背心的人员",
        "evidence": "审核独有的说法：该人员头顶可见黄色安全帽，与未戴帽结论矛盾。",
        **fields,
    }


def final_response(decision=KEEP_MAIN, findings=None, reason="原图中该人员的裸露头部清晰可见，保留原结论。"):
    return {"decision": decision, "reason": reason, "findings": [] if findings is None else findings}


class ScriptedOllama:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def inspect(self, image, prompt, schema):
        self.calls.append((image, prompt, schema))
        if not self.responses:
            raise AssertionError("发生了不应触发的额外模型调用")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, dict) and "message" in response:
            return response
        content = response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)
        return {"message": {"content": content}, "done": True}


class AuditFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.sources, cls.catalog_text = load_knowledge(DEFAULT_DATASET)

    def finding(self, code="P01", **fields):
        locations = {"P02": "画面左侧穿深色外套的人员", "P03": "画面左侧3米平台上的人员", "C02": "画面右侧地面"}
        evidence = {
            "P02": "人员上身清晰可见，仅穿深色普通外套，没有反光条。",
            "P03": "3米平台上的人员肩胸和腰部清晰可见，未佩戴安全带。",
            "C02": "地面大面积泥泞并积水，散落物料堵塞通道。",
        }
        proof = {
            "P01": {"ppe_observation": "头部清晰且未佩戴安全帽"},
            "P02": {"ppe_observation": "上身清晰且仅穿无反光条普通衣物"},
            "P03": {
                "harness": "清楚可见未佩戴", "height_marker": "可见高度标识",
                "height_evidence": "画面左侧作业平台高度标识为3米。",
            },
        }.get(code, {})
        return {
            "code": code, "location": locations.get(code, "画面左侧穿黄色反光背心的人员"),
            "evidence": evidence.get(code, "主模型原始证据：裸露头部，没有安全帽。"),
            "status": "已发现", "conditions": [], "ppe_observation": "不适用",
            "harness": "看不清", "tie_off": "看不清", "height_marker": "无", "height_evidence": "",
            "aggravation_evidence": [], **proof, **fields,
        }

    def prediction(self, code="P01", **fields):
        findings = [] if code is None else [self.finding(code, **fields)]
        return build_prediction({"findings": findings}, self.catalog, self.sources, single_hazard=True)

    def run_case(self, initial, audit_response, main_response=None, initial_logs=None):
        main = ScriptedOllama([] if main_response is None else [main_response])
        reviewer = ScriptedOllama([audit_response])
        auditor = AuditAgent(reviewer, "测试知识库：集团补充规定优先。")
        row = {"image": "test.jpg", "model_calls": 0, "elapsed_seconds": 0.1, "error": None, **(initial_logs or {})}
        row["prediction"] = run_audit(
            b"photo", main, auditor, initial, self.catalog_text, self.catalog, self.sources, row,
        )
        self.assertFalse(main.responses)
        self.assertFalse(reviewer.responses)
        self.assertEqual(len(reviewer.calls), 1)
        self.assertLessEqual(len(main.calls), 1)
        self.assertEqual(row["model_calls"], 1 + len(main.calls))
        self.assertEqual(len(row["audit"]["rounds"]), 1)
        self.assertNotIn("main_recheck", row["audit"])
        for removed in ("objection_check", "alternative_search", "counterexample_check"):
            self.assertNotIn(removed, row["audit"]["rounds"][0])
        return row, main, reviewer

    def test_agreement_finishes_without_calling_main_again(self):
        for initial in (self.prediction(), self.prediction(None)):
            with self.subTest(status=initial["status"]):
                row, main, _ = self.run_case(initial, AGREEMENT)
                self.assertIs(row["prediction"], initial)
                self.assertEqual(row["audit"]["status"], AGREE)
                self.assertNotIn("main_final_decision", row["audit"])
                self.assertFalse(main.calls)

    def test_main_can_reject_objection_and_preserve_exact_original(self):
        initial = self.prediction()
        original_copy = deepcopy(initial)
        row, main, _ = self.run_case(initial, objection(), final_response())
        self.assertIs(row["prediction"], initial)
        self.assertEqual(initial, original_copy)
        self.assertEqual(row["audit"]["status"], KEEP_MAIN)
        self.assertEqual(len(main.calls), 1)
        self.assertEqual(row["audit"]["main_final_decision"]["decision"], KEEP_MAIN)

    def test_main_can_accept_and_remove_false_positive(self):
        row, _, _ = self.run_case(
            self.prediction(), objection(),
            final_response(ACCEPT_OBJECTION, reason="同一人员可见正确佩戴安全帽，未发现其他明确隐患。"),
        )
        self.assertEqual(row["audit"]["status"], ACCEPT_OBJECTION)
        self.assertEqual(row["prediction"]["status"], "未发现隐患")
        self.assertIsNone(row["prediction"]["work_order"])

    def test_main_can_replace_hazard_and_rules_recalculate_order(self):
        row, _, _ = self.run_case(
            self.prediction(), objection(),
            final_response(ACCEPT_OBJECTION, [self.finding("C02")], "该人员已戴帽，但右侧地面存在明显积水和泥泞。"),
        )
        self.assertEqual(row["prediction"]["hazards"][0]["code"], "C02")
        self.assertEqual(row["prediction"]["hazards"][0]["level"], "一般")
        self.assertEqual(row["prediction"]["work_order"]["deadline_hours"], 72)
        self.assertEqual(row["prediction"]["work_order"]["responsible"], "项目负责人")

    def test_main_can_confirm_missed_ppe_with_proof_in_same_reply(self):
        for code in ("P01", "P02", "P03"):
            with self.subTest(code=code):
                row, main, _ = self.run_case(
                    self.prediction(None), objection(MISSED_HAZARD, counterexample_code=code),
                    final_response(ACCEPT_OBJECTION, [self.finding(code)], "指定人员防护缺失的证据清楚，接受漏检异议。"),
                )
                self.assertEqual(row["prediction"]["hazards"][0]["code"], code)
                self.assertEqual(row["prediction"]["work_order"]["responsible"], "班组长")
                self.assertEqual(len(main.calls), 1)

    def test_main_can_send_dispute_to_human_without_order(self):
        initial = self.prediction()
        reason = "人员头部过小，无法区分帽壳与背景，双方说法需人工核验。"
        row, _, _ = self.run_case(initial, objection(), final_response(NEEDS_HUMAN_REVIEW, reason=reason))
        self.assertEqual(row["prediction"]["status"], NEEDS_HUMAN_REVIEW)
        self.assertEqual(row["audit"]["status"], NEEDS_HUMAN_REVIEW)
        self.assertIsNone(row["prediction"]["work_order"])
        self.assertEqual(row["audit"]["main_final_decision"]["reason"], reason)
        self.assertIs(row["audit"]["rounds"][0]["main_prediction"], initial)

    def test_keep_or_human_decision_ignores_incidental_findings(self):
        for decision in (KEEP_MAIN, NEEDS_HUMAN_REVIEW):
            with self.subTest(decision=decision):
                initial = self.prediction()
                row, _, _ = self.run_case(initial, objection(), final_response(decision, [self.finding("C02")]))
                self.assertEqual(row["audit"]["status"], decision)
                if decision == KEEP_MAIN:
                    self.assertIs(row["prediction"], initial)
                else:
                    self.assertEqual(row["prediction"]["status"], NEEDS_HUMAN_REVIEW)
                    self.assertIsNone(row["prediction"]["work_order"])
                self.assertNotIn("error", row["audit"]["main_final_decision"])

    def test_uncertain_or_incomplete_objection_is_still_decided_by_main(self):
        for complaint in (objection(certainty=UNCERTAIN), objection(anchor="", evidence="")):
            with self.subTest(complaint=complaint):
                initial = self.prediction()
                row, main, _ = self.run_case(initial, complaint, final_response())
                self.assertIs(row["prediction"], initial)
                self.assertEqual(len(main.calls), 1)
                self.assertEqual(row["audit"]["rounds"][0]["verdict"]["decision"], DISAGREE)
                self.assertFalse(row["audit"]["rounds"][0]["verdict"]["evidence_qualified"])

    def test_visual_objection_is_a_question_and_original_evidence_is_available(self):
        observation = '{"ppe_observation":"头部清晰且未佩戴安全帽"}'
        row, main, _ = self.run_case(
            self.prediction(), objection(), final_response(),
            {"person_fallback": {"evidence_reviews": {"P01": {"model_output": observation}}}},
        )
        prompt = main.calls[0][1]
        self.assertNotIn("审核独有的说法", prompt)
        self.assertIn("是否实际存在该隐患", prompt)
        self.assertIn("画面左侧穿黄色反光背心的人员", prompt)
        self.assertIn("头部清晰且未佩戴安全帽", prompt)
        self.assertIn("测试知识库：集团补充规定优先", prompt)
        self.assertIn("审核提出的待核验事项", prompt)
        self.assertEqual(row["audit"]["main_final_decision"]["model_calls"], 1)

    def test_rule_objection_keeps_specific_clause_for_main_to_decide(self):
        complaint = objection(issue="条款冲突", anchor="市规4.1及分级表1", evidence="表1的一般隐患期限为72小时，需核对工单期限。")
        _, main, _ = self.run_case(self.prediction("C02"), complaint, final_response())
        self.assertIn("表1的一般隐患期限为72小时", main.calls[0][1])

    def test_final_reply_has_schema_for_ppe_height_and_aggravation(self):
        _, main, _ = self.run_case(self.prediction(), objection(), final_response())
        schema = main.calls[0][2]
        self.assertEqual(set(schema["required"]), {"decision", "reason", "findings"})
        item = schema["properties"]["findings"]["items"]
        self.assertTrue({"ppe_observation", "harness", "tie_off", "height_marker", "height_evidence", "aggravation_evidence"}.issubset(item["required"]))

    def test_aggravation_can_be_added_or_removed_in_final_decision(self):
        proof = {
            "condition": "机械作业区", "marker": "机械正在作业且人员在其作业范围内或附近",
            "details": "左侧挖掘机正在作业，指定人员站在其铲斗附近。",
        }
        ordinary = self.finding("P02")
        aggravated = self.finding("P02", conditions=["机械作业区"], aggravation_evidence=[proof])
        for original_finding, correction, expected in ((ordinary, aggravated, 48), (aggravated, ordinary, 72)):
            with self.subTest(deadline=expected):
                initial = build_prediction({"findings": [original_finding]}, self.catalog, self.sources, single_hazard=True)
                row, _, _ = self.run_case(
                    initial, objection(AGGRAVATION_CONTRADICTION, aggravation_evidence=[proof]),
                    final_response(ACCEPT_OBJECTION, [correction], "依据该人员与挖掘机作业范围的实际关系修正从重条件。"),
                )
                self.assertEqual(row["prediction"]["work_order"]["deadline_hours"], expected)

    def test_unproven_final_findings_go_to_human_without_more_calls(self):
        candidates = (
            self.finding("P01", ppe_observation="正确佩戴"),
            self.finding("P02", location="画面左侧穿黄色反光背心的人员"),
            self.finding("P03", height_marker="无", height_evidence=""),
            self.finding("P03", harness="可见安全带", tie_off="看不清"),
            self.finding("P02", conditions=["机械作业区"], aggravation_evidence=[]),
        )
        for finding in candidates:
            with self.subTest(finding=finding):
                row, _, _ = self.run_case(self.prediction(), objection(), final_response(ACCEPT_OBJECTION, [finding]))
                self.assertEqual(row["prediction"]["status"], NEEDS_HUMAN_REVIEW)
                self.assertIsNone(row["prediction"]["work_order"])
                self.assertIn("error", row["audit"]["main_final_decision"])

    def test_invalid_or_failed_final_decision_goes_to_human(self):
        cases = (
            RuntimeError("主模型暂时不可用"), "{invalid json", {}, final_response("未知决定"),
            final_response(reason=""),
            final_response(ACCEPT_OBJECTION, [self.finding(), self.finding("C02")]),
            {"decision": ACCEPT_OBJECTION, "reason": "接受", "findings": None},
            {"message": {"content": json.dumps(final_response())}, "done_reason": "length", "done": True},
        )
        for failure in cases:
            with self.subTest(failure=str(failure)):
                row, _, _ = self.run_case(self.prediction(), objection(), failure)
                self.assertIsNone(row["error"])
                self.assertEqual(row["audit"]["status"], NEEDS_HUMAN_REVIEW)
                self.assertEqual(row["prediction"]["status"], NEEDS_HUMAN_REVIEW)
                self.assertIsNone(row["prediction"]["work_order"])
                self.assertIn("error", row["audit"]["main_final_decision"])

    def test_accepting_missed_hazard_requires_positive_finding(self):
        row, _, _ = self.run_case(
            self.prediction(None), objection(MISSED_HAZARD, counterexample_code="P01"), final_response(ACCEPT_OBJECTION),
        )
        self.assertEqual(row["prediction"]["status"], NEEDS_HUMAN_REVIEW)

    def test_failed_or_truncated_audit_preserves_original_without_final_call(self):
        failures = (
            RuntimeError("审核服务暂时不可用"), "{invalid json",
            {"message": {"content": json.dumps(AGREEMENT)}, "done_reason": "length", "done": True},
            {"message": {"content": json.dumps(AGREEMENT)}, "done": False},
        )
        for failure in failures:
            with self.subTest(failure=str(failure)):
                initial = self.prediction()
                row, main, _ = self.run_case(initial, failure)
                self.assertIs(row["prediction"], initial)
                self.assertEqual(row["audit"]["status"], KEEP_MAIN)
                self.assertIn("error", row["audit"]["rounds"][0])
                self.assertNotIn("main_final_decision", row["audit"])
                self.assertFalse(main.calls)

    def test_final_replacement_collects_person_evidence_and_rechecks_deleted_scene(self):
        from test_person_evidence import person

        main = ScriptedOllama([
            {"findings": [self.finding("C02")]},
            final_response(ACCEPT_OBJECTION, [self.finding()], "该处地面不构成 C02，但左侧人员清楚可见未戴帽。"),
            {"person_evidence": [person()]}, {"findings": []},
        ])
        reviewer = ScriptedOllama([
            objection(anchor="画面右侧地面", evidence="该处地面清洁干燥，原 C02 不成立。"), AGREEMENT, AGREEMENT,
        ])
        row = predict_one(
            DEFAULT_DATASET / "测试图片" / "开发集" / "IMG_5716ea44.jpg", main,
            self.catalog_text, self.catalog, self.sources, None, auditor=AuditAgent(reviewer, "测试知识库"),
        )
        self.assertIsNone(row["error"])
        self.assertEqual(row["prediction"]["hazards"][0]["code"], "P01")
        self.assertEqual(len(main.calls), 4)
        self.assertEqual(len(reviewer.calls), 3)
        self.assertTrue(row["audits"][-1]["omission_check"])
        self.assertEqual(row["model_calls"], 7)
        self.assertEqual(row["scene_rechecks"][0]["scene_group"], "C")
        self.assertEqual(row["prediction"]["hazards"][0]["person_ids"], ["person_1"])

    def test_metrics_separate_final_decisions_from_audit_calls(self):
        initial = self.prediction()
        rows = [
            self.run_case(initial, objection(), final_response())[0],
            self.run_case(initial, objection(), final_response(ACCEPT_OBJECTION, [self.finding("C02")]))[0],
            self.run_case(initial, objection(), final_response(NEEDS_HUMAN_REVIEW))[0],
            self.run_case(initial, RuntimeError("审核服务暂时不可用"))[0],
        ]
        for row, label in zip(rows, (initial, self.prediction("C02"), initial, initial)):
            score_result(row, deepcopy(label))
        metrics = summarize(rows, self.catalog, 0.4)
        audit = metrics["audit"]
        self.assertEqual(audit["main_final_decisions"], 3)
        self.assertEqual(audit["kept_main"], 1)
        self.assertEqual(audit["accepted_objections"], 1)
        self.assertEqual(audit["needs_human_review"], 1)
        self.assertEqual(audit["incomplete_reviews"], 1)
        self.assertEqual(audit["model_calls"], 4)
        self.assertEqual(audit["main_final_model_calls"], 3)
        self.assertEqual(audit["corrected"], 1)
        self.assertEqual(audit["regressed"], 0)
        self.assertEqual(metrics["performance"]["model_calls"], 7)

    def test_metrics_still_count_wrong_accepted_correction_as_regression(self):
        initial = self.prediction()
        row, _, _ = self.run_case(initial, objection(), final_response(ACCEPT_OBJECTION, [self.finding("C02")]))
        score_result(row, deepcopy(initial))
        self.assertEqual(summarize([row], self.catalog, 0.1)["audit"]["regressed"], 1)

    def test_terminal_shows_main_final_decision_and_no_extra_audit_stages(self):
        for decision in (KEEP_MAIN, ACCEPT_OBJECTION, NEEDS_HUMAN_REVIEW):
            with self.subTest(decision=decision):
                initial = self.prediction()
                row, _, _ = self.run_case(initial, objection(), final_response(decision))
                score_result(row, deepcopy(initial))
                output = io.StringIO()
                with redirect_stdout(output):
                    print_comparison(1, 1, row, self.sources)
                text = output.getvalue()
                self.assertIn(f"主 Agent 最终裁决  {decision}", text)
                self.assertNotIn("第2轮审核", text)
                self.assertNotIn("替代隐患搜索", text)
                self.assertNotIn("异议独立核验", text)


if __name__ == "__main__":
    unittest.main()
