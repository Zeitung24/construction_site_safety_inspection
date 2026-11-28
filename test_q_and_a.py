"""Tests for text-only, grounded question answering and its evaluation workflow."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from hazard_recognizer import Ollama
from q_and_a import (
    ACCEPT, CORRECT, DEFAULT_DATASET, INCORRECT, KEEP, NO_INFORMATION, Knowledge, answer_question,
    evaluate, load_qa_knowledge, load_questions, normalize_answer, parse_basis, render_answer,
    make_parser, related_process_context, run, score_answer,
)


class ScriptedClient:
    def __init__(self, responses, model="main", events=None):
        self.responses = list(responses)
        self.model = model
        self.calls = []
        self.events = events

    def request(self, path, payload=None):
        self.calls.append((path, payload))
        if self.events is not None:
            self.events.append(self.model)
        if not self.responses:
            raise AssertionError("发生了额外模型调用")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, dict) and "message" in response:
            return response
        content = response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)
        return {"message": {"content": content}, "done": True}


def basis(source="集团", clause="第三条", evidence="未佩戴安全帽或帽带未系紧，一律按较大隐患处理。"):
    return {"reference": f"{source} {clause}", "evidence": evidence}


def answer(text="未戴安全帽属于较大隐患，48小时内整改完成。", **fields):
    return {"answerable": True, "answer": text, "basis": [basis(), basis("分级", "表1", "较大隐患48小时内整改完成。")], **fields}


def objection(**fields):
    return {"decision": INCORRECT, "issues": [{
        "problem": "原回答照搬市级一般情形，未执行集团更严格的等级规定。",
        "suggestion": "按集团第三条改为较大隐患，并按分级表1在48小时内整改。",
        "basis": [basis()], **fields,
    }]}


class QAndATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.knowledge = load_qa_knowledge(DEFAULT_DATASET)
        cls.cases = load_questions(DEFAULT_DATASET / "评测" / "知识库问答开发集.jsonl")

    def run_case(self, initial, review=None, final=None, question="工人没戴安全帽，属于什么等级？多久整改？"):
        events = []
        main = ScriptedClient([initial] + ([] if final is None else [final]), events=events)
        auditor = ScriptedClient([review], "audit", events) if review is not None else None
        row = answer_question(question, main, auditor, self.knowledge)
        self.assertFalse(main.responses)
        if auditor is not None:
            self.assertFalse(auditor.responses)
            self.assertEqual(len(auditor.calls), 1)
        self.assertLessEqual(len(main.calls), 2)
        self.assertEqual(row["model_calls"], len(main.calls) + (len(auditor.calls) if auditor else 0))
        for client in (main, auditor):
            if client is None:
                continue
            for path, payload in client.calls:
                self.assertEqual(path, "/api/chat")
                self.assertFalse(payload["think"])
                self.assertNotIn("images", payload)
                for message in payload["messages"]:
                    self.assertNotIn("images", message)
        return row, main, auditor, events

    def test_loads_three_documents_and_real_clause_numbers(self):
        self.assertEqual(set(self.knowledge.sources), {"集团", "市规", "分级"})
        self.assertIn("第三条", self.knowledge.clauses["集团"])
        self.assertIn("第十条", self.knowledge.clauses["集团"])
        self.assertNotIn("第十二条", self.knowledge.clauses["集团"])
        self.assertIn("2.3", self.knowledge.clauses["市规"])
        self.assertTrue({"表1", "表2"}.issubset(self.knowledge.clauses["分级"]))
        self.assertEqual(len(self.cases), 11)

    def test_audit_correct_returns_identical_main_answer_and_stops(self):
        row, _, _, events = self.run_case(answer(), {"decision": CORRECT, "issues": []})
        self.assertIsNone(row["error"])
        self.assertIs(row["answer"], row["initial_answer"]["answer"])
        self.assertNotIn("final_decision", row)
        self.assertEqual(events, ["main", "audit"])
        self.assertIn("48小时", render_answer(row["answer"]))

    def test_audit_error_is_returned_to_main_with_problem_suggestion_and_basis(self):
        original = answer("未戴安全帽属于一般隐患，72小时内整改。", basis=[basis("分级", "表2", "市级一般情形为一般隐患。")])
        correction = {"decision": ACCEPT, "reason": "集团规定更严格，应优先适用。", **answer()}
        row, main, _, events = self.run_case(original, objection(), correction)
        self.assertIsNone(row["error"])
        self.assertEqual(row["final_decision"]["decision"], ACCEPT)
        self.assertEqual(row["answer"]["answer"], answer()["answer"])
        self.assertEqual(events, ["main", "audit", "main"])
        final_input = main.calls[1][1]["messages"][1]["content"]
        self.assertIn("未执行集团", final_input)
        self.assertIn("48小时", final_input)
        self.assertIn("第三条", final_input)
        self.assertIn(self.knowledge.sources["集团"], final_input)

    def test_main_can_reject_bad_suggestion_and_keep_exact_original(self):
        final = {"decision": KEEP, "reason": "原回答已优先执行集团第三条。", **answer("不应被使用的修改答案")}
        row, _, _, events = self.run_case(answer(), objection(), final)
        self.assertIs(row["answer"], row["initial_answer"]["answer"])
        self.assertEqual(row["final_decision"]["decision"], KEEP)
        self.assertEqual(events, ["main", "audit", "main"])

    def test_no_information_uses_exact_contact_message_and_skips_audit(self):
        client = ScriptedClient([{"answerable": False, "answer": "模型自行写的其他联系人", "basis": [basis()]}])
        auditor = ScriptedClient([], "audit")
        row = answer_question("请告诉我明天的天气。", client, auditor, self.knowledge)
        self.assertEqual(row["answer"]["answer"], NO_INFORMATION)
        self.assertEqual(render_answer(row["answer"]), "未查询到相关信息，如有疑问请联系负责人：张工 13833338888")
        self.assertFalse(auditor.calls)
        self.assertNotIn("audit", row)
        self.assertEqual(row["model_calls"], 1)

    def test_main_can_accept_out_of_scope_correction_without_human_review(self):
        review = objection(problem="知识库未规定罚款金额。", suggestion="改为固定无信息回复。",
                           basis=[basis("集团", "全文", "全文未规定罚款金额。")])
        final = {"decision": ACCEPT, "reason": "三份资料确实未提供罚款金额。", "answerable": False, "answer": "", "basis": []}
        row, _, _, _ = self.run_case(answer("罚款100元。"), review, final, "工人没戴安全帽罚多少钱？")
        self.assertEqual(row["answer"]["answer"], NO_INFORMATION)
        self.assertNotIn("人工核验", row.get("stop_reason", ""))

    def test_final_schema_has_only_keep_and_accept_choices(self):
        final = {"decision": KEEP, "reason": "原回答正确。", "answerable": True, "answer": "", "basis": []}
        _, main, _, _ = self.run_case(answer(), objection(), final)
        choices = main.calls[1][1]["format"]["properties"]["decision"]["enum"]
        self.assertEqual(set(choices), {KEEP, ACCEPT})

    def test_human_confirmation_in_knowledge_is_allowed_as_answer_content(self):
        text = "AI工单初始为待确认，须经专职安全员确认；把握不足的隐患标注待人工确认。"
        initial = answer(text, basis=[basis("集团", "第八条", text)])
        row, _, _, _ = self.run_case(initial, {"decision": CORRECT, "issues": []}, question="AI工单可否直接下发？")
        self.assertIsNone(row["error"])
        self.assertIn("待人工确认", row["answer"]["answer"])

    def test_process_context_uses_complete_current_clause_without_hardcoded_answer(self):
        question = "AI识别生成的工单能否直接下发？"
        context = related_process_context(question, self.knowledge)
        self.assertIn("第八条", context)
        self.assertIn("专职安全员确认", context)
        self.assertIn("识别把握不足", context)
        self.assertIn("待人工确认", context)
        changed = Knowledge(self.knowledge.text.replace("待人工确认", "待进一步确认"), self.knowledge.sources, self.knowledge.clauses)
        updated = related_process_context(question, changed)
        self.assertIn("待进一步确认", updated)
        self.assertNotIn("待人工确认", updated)
        self.assertEqual(related_process_context("明天天气如何？", self.knowledge), "")

    def test_nonexistent_clauses_and_wrong_source_pairs_are_rejected(self):
        for item in (basis(clause="第十二条"), basis(clause="表1"), basis(source="外部法规")):
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_basis([item], self.knowledge)

    def test_citation_schema_binds_clauses_to_the_actual_document(self):
        choices = self.knowledge.basis_schema()["items"]["properties"]["reference"]["enum"]
        self.assertIn("分级 表2", choices)
        self.assertNotIn("市规 表2", choices)
        self.assertNotIn("集团 表1", choices)
        self.assertNotIn("集团 第十二条", choices)

    def test_audit_failure_keeps_initial_answer_and_records_failure(self):
        for failure in (RuntimeError("审核暂时不可用"), "{bad json", objection(basis=[])):
            with self.subTest(failure=str(failure)):
                row, _, _, _ = self.run_case(answer(), failure)
                self.assertIsNone(row["error"])
                self.assertIs(row["answer"], row["initial_answer"]["answer"])
                self.assertIn("error", row["audit"])
                self.assertNotIn("final_decision", row)

    def test_initial_call_failure_is_not_misreported_as_no_information(self):
        row, _, _, _ = self.run_case(RuntimeError("服务无法连接"))
        self.assertIsNone(row["answer"])
        self.assertIn("服务无法连接", row["error"])

    def test_final_failure_does_not_invent_manual_review_or_no_information(self):
        failures = (
            RuntimeError("最终调用失败"), "{bad json",
            {"decision": "待人工核验", "reason": "不确定"},
            {"decision": ACCEPT, "reason": "修正", **answer(basis=[basis(clause="第十二条")])},
            {"message": {"content": json.dumps(answer())}, "done_reason": "length", "done": True},
        )
        for failure in failures:
            with self.subTest(failure=str(failure)):
                row, _, _, events = self.run_case(answer(), objection(), failure)
                self.assertIsNone(row["answer"])
                self.assertIsNotNone(row["error"])
                self.assertEqual(events, ["main", "audit", "main"])

    def test_no_audit_baseline_uses_one_text_call(self):
        row, _, _, events = self.run_case(answer())
        self.assertEqual(events, ["main"])
        self.assertIsNone(row["error"])

    def test_fixed_fallback_satisfies_no_answer_case(self):
        case = next(case for case in self.cases if case["id"] == "K08")
        self.assertTrue(score_answer({"answerable": False, "answer": NO_INFORMATION}, case)["passed"])
        self.assertFalse(score_answer({"answerable": True, "answer": "没有规定，罚款200元。"}, case)["passed"])

    def test_key_point_scoring_normalizes_units_and_negative_clause_correction(self):
        for first, second in (("48 小时", "2天"), ("600毫米", "0.6米"), ("600 毫米", "60cm")):
            with self.subTest(first=first):
                self.assertEqual(normalize_answer(first), normalize_answer(second))
        case = next(case for case in self.cases if case["id"] == "K03")
        result = {"answerable": True, "answer": "塔吊作业半径内应搭设双层防护棚，两层间距至少0.6米。"}
        self.assertTrue(score_answer(result, case)["passed"])
        clause_case = next(case for case in self.cases if case["id"] == "K10")
        self.assertTrue(score_answer({"answerable": True, "answer": "集团不存在第十二条。"}, clause_case)["passed"])

    def test_evaluation_uses_questions_without_leaking_reference_answers(self):
        case = deepcopy(self.cases[0])
        case["reference_answer"] = "SECRET_REFERENCE_ONLY_FOR_SCORER"
        main, auditor = ScriptedClient([answer()]), ScriptedClient([{"decision": CORRECT, "issues": []}], "audit")
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "qa.json"
            status = evaluate([case], main, auditor, self.knowledge, output, False)
            report = json.loads(output.read_text())
        self.assertEqual(status, 0)
        self.assertEqual(report["metrics"]["all_key_points_matched"]["correct"], 1)
        self.assertEqual(report["metrics"]["performance"]["model_calls"], 2)
        self.assertEqual(list(report)[:2], ["summary", "metrics"])
        self.assertIn("最终答案全部关键点命中率 100.0%（1/1）", report["summary"])
        self.assertTrue(any("关键点覆盖率" in line for line in report["summary"]))
        self.assertTrue(any("已审核 1 题" in line for line in report["summary"]))
        self.assertTrue(any("模型调用 2 次" in line for line in report["summary"]))
        for client in (main, auditor):
            self.assertNotIn("SECRET_REFERENCE_ONLY_FOR_SCORER", json.dumps(client.calls))

    def test_single_model_evaluation_report_disables_audit_and_final_decisions(self):
        main = ScriptedClient([answer()])
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "solo.json"
            self.assertEqual(evaluate([self.cases[0]], main, None, self.knowledge, output, False), 0)
            report = json.loads(output.read_text())
        self.assertIsNone(report["audit_model"])
        self.assertFalse(report["inference"]["audit_enabled"])
        self.assertEqual(report["inference"]["audit_round_limit"], 0)
        self.assertEqual(report["inference"]["final_decision_limit"], 0)
        self.assertEqual(report["metrics"]["audit"]["reviewed"], 0)
        self.assertEqual(report["metrics"]["performance"]["model_calls"], 1)
        self.assertEqual(list(report)[:2], ["summary", "metrics"])
        self.assertTrue(any("已审核 0 题" in line for line in report["summary"]))

    def test_interrupted_evaluation_keeps_header_statistics_with_zero_questions(self):
        main = ScriptedClient([])
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), patch(
            "q_and_a.answer_question", side_effect=KeyboardInterrupt,
        ):
            output = Path(directory) / "interrupted.json"
            self.assertEqual(evaluate([self.cases[0]], main, None, self.knowledge, output, False), 130)
            report = json.loads(output.read_text())
        self.assertEqual(list(report)[:2], ["summary", "metrics"])
        self.assertEqual(report["status"], "interrupted")
        self.assertEqual(report["metrics"]["questions"], 0)
        self.assertIn("最终答案全部关键点命中率 无可评分样本（0/0）", report["summary"])

    def test_no_audit_evaluation_cli_initializes_only_one_text_model(self):
        main = ScriptedClient([answer()])
        main.check_model = Mock()
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "solo_cli.json"
            args = make_parser().parse_args(["--evaluate", "--no-audit", "--limit", "1", "--output", str(output)])
            with patch("q_and_a.Ollama", return_value=main) as factory, patch(
                "q_and_a.load_qa_knowledge", return_value=self.knowledge,
            ):
                self.assertEqual(run(args), 0)
            report = json.loads(output.read_text())
        factory.assert_called_once()
        main.check_model.assert_called_once_with(require_vision=False)
        self.assertIsNone(report["audit_model"])
        self.assertEqual(report["metrics"]["performance"]["model_calls"], 1)

    def test_text_only_model_is_accepted_without_changing_vision_default(self):
        class TextOnlyModel(Ollama):
            def request(self, path, payload=None):
                return {"models": [{"name": "text-model:latest", "capabilities": ["completion"]}]} if path == "/api/tags" else {"version": "test"}

        client = TextOnlyModel("http://127.0.0.1:11434", "text-model", 10)
        self.assertEqual(client.check_model(require_vision=False)["model_info"]["name"], "text-model:latest")
        with self.assertRaisesRegex(ValueError, "不支持图片"):
            client.check_model()


if __name__ == "__main__":
    unittest.main()
