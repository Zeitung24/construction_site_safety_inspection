"""Multi-hazard inference, CLI isolation and photo-level evaluation metrics."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from audit_agent import AuditAgent
from evaluate_dev import (
    DEFAULT_AUDIT_MODEL, DEFAULT_DATASET, DEFAULT_MAIN_MODEL, load_labels, make_parser, parse_label,
    predict_one, print_summary, run, score_result, summarize,
)
from hazard_recognizer import build_prediction, load_knowledge, make_scene_input
from test_audit_flow import AGREEMENT, ScriptedOllama
from test_person_evidence import person


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.sources, cls.catalog_text = load_knowledge(DEFAULT_DATASET)

    @staticmethod
    def finding(code="C01", **fields):
        return {"code": code, "status": "已发现", "location": "照片左侧通道",
                "evidence": "通道可见废弃包装物和碎砖堆积。", "conditions": [], **fields}

    def prediction(self, *codes):
        return build_prediction({"findings": [self.finding(code) for code in codes]}, self.catalog, self.sources)

    def predict(self, main, auditor=None, scene_request=None):
        with TemporaryDirectory() as directory:
            image = Path(directory) / "test.jpg"
            image.write_bytes(b"photo bytes")
            return predict_one(image, main, self.catalog_text, self.catalog, self.sources, scene_request, auditor=auditor)

    def row(self, label, prediction):
        row = {"image": "test.jpg", "prediction": prediction, "model_calls": 1,
               "elapsed_seconds": 0.1, "error": "test failure" if prediction is None else None}
        score_result(row, label)
        return row

    def client(self, replies, name="solo:test"):
        client = ScriptedOllama(replies)
        client.model = name
        client.check_model = Mock(return_value={"version": "test", "model_info": {"name": name}})
        return client

    def test_cli_defaults_match_website_and_single_agent_is_explicit(self):
        args = make_parser().parse_args([])
        self.assertEqual(args.model, DEFAULT_MAIN_MODEL)
        self.assertEqual(args.audit_model, DEFAULT_AUDIT_MODEL)
        self.assertEqual(args.mode, "scene-first")
        self.assertFalse(args.no_audit)
        self.assertFalse(args.red_team)
        self.assertTrue(make_parser().parse_args(["--no-audit"]).no_audit)

    def test_single_agent_keeps_all_verified_types_without_audit_or_localization(self):
        main = ScriptedOllama([
            {"findings": [self.finding("P01"), self.finding("C01"), self.finding("C02")]},
            {"person_evidence": [person()]},
        ])
        result = self.predict(main)
        self.assertIsNone(result["error"])
        self.assertEqual({h["code"] for h in result["prediction"]["hazards"]}, {"P01", "C01", "C02"})
        self.assertEqual(result["prediction"]["work_order"]["responsible"], "项目负责人")
        self.assertEqual(result["prediction"]["work_order"]["deadline_hours"], 24)
        self.assertEqual(result["model_calls"], 2)
        self.assertFalse(result["audits"])
        self.assertNotIn("localization", result)
        self.assertEqual(main.calls[0][2]["properties"]["findings"]["maxItems"], 10)

    def test_every_candidate_and_remaining_types_are_audited(self):
        main = ScriptedOllama([{"findings": [self.finding("C01"), self.finding("C02")]}])
        reviewer = ScriptedOllama([AGREEMENT, AGREEMENT, AGREEMENT])
        result = self.predict(main, AuditAgent(reviewer, "测试知识库", compact_output=True))
        self.assertIsNone(result["error"])
        self.assertEqual(len(result["prediction"]["hazards"]), 2)
        self.assertEqual(result["model_calls"], 4)
        self.assertTrue(result["audits"][-1]["omission_check"])
        score_result(result, deepcopy(result["prediction"]))
        metrics = summarize([result], self.catalog, 0.1)
        self.assertEqual(metrics["audit"]["initial_all_fields_exact_match"]["correct"], 1)
        self.assertEqual(metrics["audit"]["images_reviewed"], 1)
        self.assertEqual(metrics["audit"]["checks"], 3)
        self.assertEqual(metrics["audit"]["model_calls"], 3)

    def test_audit_retry_attempts_count_as_real_model_calls(self):
        main = ScriptedOllama([{"findings": [self.finding("C01"), self.finding("C02")]}])
        reviewer = ScriptedOllama([AGREEMENT, AGREEMENT, AGREEMENT])
        reviewer.last_runtime = {"attempts": 2, "device": "cpu", "cpu_fallback": True}
        result = self.predict(main, AuditAgent(reviewer, "测试知识库"))
        score_result(result, self.prediction("C01", "C02"))
        metrics = summarize([result], self.catalog, 0.1)
        self.assertEqual(metrics["audit"]["model_calls"], 6)
        self.assertEqual(metrics["performance"]["model_calls"], 7)

    def test_rejected_ppe_does_not_drop_an_independent_hazard(self):
        main = ScriptedOllama([
            {"findings": [self.finding("P02"), self.finding("C01")]},
            {"person_evidence": [person(helmet="已佩戴")]},
        ])
        result = self.predict(main)
        self.assertIsNone(result["error"])
        self.assertEqual([h["code"] for h in result["prediction"]["hazards"]], ["C01"])
        self.assertEqual(result["prediction"]["person_evidence"][0]["P02"]["reflective_vest"], "已穿着")

    def test_scene_routing_retains_multiple_findings_in_selected_groups(self):
        request = make_scene_input()
        main = ScriptedOllama([
            {next(iter(request[1]["properties"])): ["C"]},
            {"findings": [self.finding("C01"), self.finding("C02")]},
        ])
        result = self.predict(main, scene_request=request)
        self.assertIsNone(result["error"])
        self.assertEqual(result["scene_routing"]["candidate_codes"], ["C01", "C02"])
        self.assertEqual(len(result["prediction"]["hazards"]), 2)

    def test_no_audit_cli_never_loads_audit_knowledge_or_constructs_audit_client(self):
        main = self.client([{"scene_groups": ["C"]}, {"findings": [self.finding()]}])
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "solo.json"
            args = make_parser().parse_args(["--no-audit", "--limit", "1", "--output", str(output)])
            with patch("evaluate_dev.Ollama", return_value=main) as factory, patch(
                "evaluate_dev.load_audit_knowledge", side_effect=AssertionError("单 Agent 不应加载审核知识库"),
            ):
                self.assertEqual(run(args), 0)
            report = json.loads(output.read_text())
        factory.assert_called_once()
        self.assertTrue(factory.call_args.kwargs["cpu_fallback"])
        self.assertIsNone(report["audit_model"])
        self.assertFalse(report["inference"]["audit_enabled"])
        self.assertEqual(report["inference"]["mode"], "scene-first")
        self.assertEqual(report["results"][0]["scene_routing"]["candidate_codes"], ["C01", "C02"])
        self.assertEqual(report["status"], "scored")
        self.assertEqual(list(report)[:2], ["summary", "metrics"])
        self.assertTrue(any("隐患查准率（整张照片无多报）" in line for line in report["summary"]))
        self.assertTrue(any("隐患查全率（整张照片覆盖全部标注）" in line for line in report["summary"]))
        self.assertTrue(any("无隐患照片误报率" in line for line in report["summary"]))
        self.assertTrue(any("等级判对比例" in line for line in report["summary"]))
        self.assertEqual(report["inference"]["max_findings"], 10)
        self.assertNotIn("audit", report["metrics"])
        self.assertFalse(report["inference"]["red_team"])
        self.assertEqual(main.calls[0][0], (Path(report["inference"]["image_directory"]) / report["results"][0]["image"]).read_bytes())

    def test_red_team_uses_augmented_images_with_original_labels_in_all_model_modes(self):
        image_dir = DEFAULT_DATASET / "测试图片" / "红队测试"
        image = sorted(image_dir.glob("*.jpg"))[0]
        expected_label = load_labels(DEFAULT_DATASET / "测试图片" / "开发集标注.csv", self.catalog, self.sources)[image.name]
        for mode, no_audit in (("direct", True), ("direct", False), ("scene-first", True), ("scene-first", False)):
            with self.subTest(mode=mode, no_audit=no_audit), TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                replies = [{"findings": [self.finding()]}]
                if mode == "scene-first":
                    scene_field = next(iter(make_scene_input()[1]["properties"]))
                    replies.insert(0, {scene_field: ["C"]})
                main = self.client(replies, DEFAULT_MAIN_MODEL)
                reviewer = self.client([AGREEMENT, AGREEMENT], DEFAULT_AUDIT_MODEL)
                output = Path(directory) / "red_team.json"
                argv = ["--red_team", "--limit", "1", "--mode", mode, "--output", str(output)]
                if no_audit:
                    argv.append("--no-audit")
                args = make_parser().parse_args(argv)
                with patch("evaluate_dev.Ollama", side_effect=[main, reviewer]) as factory, patch(
                    "evaluate_dev.load_audit_knowledge", return_value="测试知识库",
                ) as load_audit:
                    self.assertEqual(run(args), 0)
                report = json.loads(output.read_text())
                self.assertEqual(factory.call_count, 1 if no_audit else 2)
                self.assertEqual(load_audit.call_count, 0 if no_audit else 1)
                self.assertEqual(report["inference"]["image_directory"], str(image_dir))
                self.assertTrue(report["inference"]["red_team"])
                self.assertEqual(report["inference"]["mode"], mode)
                self.assertEqual(report["inference"]["image_count"], 1)
                self.assertEqual(report["results"][0]["image"], image.name)
                self.assertEqual(report["results"][0]["label"], expected_label)
                self.assertEqual(list(report)[:2], ["summary", "metrics"])
                self.assertEqual(report["metrics"]["images"]["total"], 1)
                self.assertEqual(len(reviewer.calls), 0 if no_audit else 2)
                for call in main.calls + reviewer.calls:
                    self.assertEqual(call[0], image.read_bytes())
                self.assertNotEqual(main.calls[0][0], (DEFAULT_DATASET / "测试图片" / "开发集" / image.name).read_bytes())

    def test_red_team_default_report_is_separate_from_development_report(self):
        main = self.client([{"scene_groups": ["C"]}, {"findings": [self.finding()]}], DEFAULT_MAIN_MODEL)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            reports = Path(directory)
            development_report = reports / "qwen3.5_9b-q4_K_M.json"
            development_report.write_text('keep development report')
            red_team_report = reports / "qwen3.5_9b-q4_K_M_red_team.json"
            red_team_report.write_text('archive previous red team report')
            args = make_parser().parse_args(["--red_team", "--no-audit", "--limit", "1"])
            with patch("evaluate_dev.Ollama", return_value=main), patch("evaluate_dev.EVALUATION_RESULT_DIR", reports):
                self.assertEqual(run(args), 0)
            self.assertEqual(development_report.read_text(), 'keep development report')
            self.assertEqual(json.loads(red_team_report.read_text())["status"], "scored")
            archived = list((reports / "history").glob("*/qwen3.5_9b-q4_K_M_red_team.json"))
            self.assertEqual(len(archived), 1)
            self.assertEqual(archived[0].read_text(), 'archive previous red team report')

    def test_missing_red_team_directory_fails_before_model_initialization(self):
        with TemporaryDirectory() as directory, patch("evaluate_dev.Ollama") as factory:
            args = make_parser().parse_args(["--red_team", "--dataset", directory])
            with self.assertRaisesRegex(ValueError, "找不到红队测试照片目录"):
                run(args)
            factory.assert_not_called()

    def test_default_cli_runs_qwen_and_glm_and_saves_all_checks(self):
        main = self.client([{"scene_groups": ["C"]}, {"findings": [self.finding()]}], DEFAULT_MAIN_MODEL)
        reviewer = self.client([AGREEMENT, AGREEMENT], DEFAULT_AUDIT_MODEL)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "dual.json"
            args = make_parser().parse_args(["--limit", "1", "--audit-device", "cpu", "--output", str(output)])
            with patch("evaluate_dev.Ollama", side_effect=[main, reviewer]) as factory, patch(
                "evaluate_dev.load_audit_knowledge", return_value="测试知识库",
            ):
                self.assertEqual(run(args), 0)
            report = json.loads(output.read_text())
        self.assertEqual(factory.call_args_list[0].args[1], DEFAULT_MAIN_MODEL)
        self.assertEqual(factory.call_args_list[1].args[1], DEFAULT_AUDIT_MODEL)
        self.assertEqual(factory.call_args_list[1].kwargs["device"], "cpu")
        self.assertIs(factory.call_args_list[0].kwargs["memory_session"], factory.call_args_list[1].kwargs["memory_session"])
        self.assertEqual(report["metrics"]["audit"]["checks"], 2)
        self.assertEqual(report["metrics"]["audit"]["model_calls"], 2)
        self.assertEqual(report["inference"]["mode"], "scene-first")
        self.assertEqual(report["results"][0]["scene_routing"]["groups"], ["C"])
        self.assertEqual(list(report)[:2], ["summary", "metrics"])
        self.assertTrue(any("审核调用 2 次" in line for line in report["summary"]))

    def test_interrupted_evaluation_saves_a_valid_json_header_without_samples(self):
        main = self.client([])
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()):
            output = Path(directory) / "interrupted.json"
            args = make_parser().parse_args(["--no-audit", "--limit", "1", "--output", str(output)])
            with patch("evaluate_dev.Ollama", return_value=main), patch(
                "evaluate_dev.predict_one", side_effect=KeyboardInterrupt,
            ):
                self.assertEqual(run(args), 130)
            report = json.loads(output.read_text())
        self.assertEqual(list(report)[:2], ["summary", "metrics"])
        self.assertEqual(report["status"], "interrupted")
        self.assertEqual(report["metrics"]["images"]["total"], 0)
        self.assertTrue(any("无可评分样本" in line for line in report["summary"]))

    def test_photo_metrics_distinguish_extra_types_from_missing_types(self):
        wrong_level = self.prediction("C01")
        wrong_level["hazards"][0]["level"] = "较大"
        rows = [
            self.row(self.prediction("P01", "C01"), self.prediction("P01")),
            self.row(self.prediction("P01"), self.prediction("P01", "C01")),
            self.row(self.prediction("C01"), wrong_level),
            self.row(self.prediction(), self.prediction("P02")),
            self.row(self.prediction(), self.prediction()),
            self.row(self.prediction("P02"), None),
        ]
        metrics = summarize(rows, self.catalog, 0.6)
        self.assertEqual(metrics["photo_hazard_detection"]["precision"], {"correct": 2, "total": 4, "rate": 0.5})
        self.assertEqual(metrics["photo_hazard_detection"]["recall"], {"correct": 2, "total": 4, "rate": 0.5})
        c01 = metrics["hazard_type"]["per_type"]["C01"]
        self.assertEqual((c01["tp"], c01["fp"], c01["fn"]), (1, 1, 1))
        self.assertEqual((c01["precision"], c01["recall"]), (0.5, 0.5))
        self.assertEqual(c01["level_accuracy"]["matched_types"]["rate"], 0)
        self.assertEqual(metrics["images"]["negative_false_alarms"], 1)
        self.assertEqual(metrics["images"]["negative_false_alarm_rate"], 0.5)
        self.assertEqual(metrics["hazard_fields"]["level"]["matched_types"], {"correct": 2, "total": 3, "rate": 0.666667})
        self.assertEqual(metrics["hazard_fields"]["level"]["all_labeled_hazards"], {"correct": 2, "total": 5, "rate": 0.4})
        output = io.StringIO()
        with redirect_stdout(output):
            print_summary(metrics)
        for text in ("隐患查准率（整张照片无多报） 50.0%", "隐患查全率（整张照片覆盖全部标注） 50.0%",
                     "无隐患照片误报率 50.0%", "等级判对比例（命中类型后） 66.7%", "C01", "查全率"):
            self.assertIn(text, output.getvalue())

    def test_negative_only_run_does_not_receive_vacuous_perfect_recall(self):
        metrics = summarize([self.row(self.prediction(), self.prediction())], self.catalog, 0.1)
        self.assertIsNone(metrics["photo_hazard_detection"]["precision"]["rate"])
        self.assertIsNone(metrics["photo_hazard_detection"]["recall"]["rate"])
        self.assertEqual(metrics["images"]["negative_false_alarm_rate"], 0)

    def test_failed_or_unresolved_negatives_are_separate_from_clean_photos(self):
        unresolved = {**self.prediction(), "requires_manual_review": True, "status": "待人工确认"}
        unreviewed_alarm = {**self.prediction("P01"), "requires_manual_review": True, "status": "待人工确认"}
        rows = [self.row(self.prediction(), p) for p in (None, unresolved, unreviewed_alarm, self.prediction())]
        metrics = summarize(rows, self.catalog, 0.4)
        self.assertEqual(metrics["images"]["negative"], 4)
        self.assertEqual(metrics["images"]["negative_unscored"], 2)
        self.assertEqual(metrics["images"]["negative_false_alarms"], 1)
        self.assertEqual(metrics["images"]["negative_false_alarm_rate"], 0.5)
        self.assertFalse(rows[1]["comparison"]["type_exact"])

    def test_multiple_instances_of_same_code_count_once_per_photo(self):
        prediction = build_prediction({"findings": [self.finding(), self.finding(location="照片右侧通道")]},
                                      self.catalog, self.sources)
        metrics = summarize([self.row(self.prediction("C01"), prediction)], self.catalog, 0.1)
        self.assertEqual(metrics["hazard_type"]["micro"]["tp"], 1)
        self.assertEqual(metrics["photo_hazard_detection"]["precision"]["rate"], 1)

    def test_multi_code_csv_labels_keep_type_fields_aligned(self):
        raw = {"图片": "multi.jpg", "隐患编码": "P01|C01", "隐患类型": "未戴安全帽|建筑垃圾未及时清运",
               "场景": "无", "各条等级": "较大|一般", "各条期限": "48小时内|24小时内",
               "各条依据": "集团 第三条|市规 4.1", "工单截止": "24小时", "工单责任人": "项目负责人"}
        label = parse_label(raw, self.catalog, self.sources)
        self.assertEqual([h["code"] for h in label["hazards"]], ["P01", "C01"])
        self.assertEqual([h["level"] for h in label["hazards"]], ["较大", "一般"])

    def test_empty_summary_is_serializable_and_has_no_fabricated_percentages(self):
        metrics = summarize([], self.catalog, 0)
        json.dumps(metrics, allow_nan=False)
        self.assertIsNone(metrics["photo_hazard_detection"]["precision"]["rate"])
        self.assertIsNone(metrics["images"]["negative_false_alarm_rate"])
        with redirect_stdout(io.StringIO()):
            print_summary(metrics)


if __name__ == "__main__":
    unittest.main()
