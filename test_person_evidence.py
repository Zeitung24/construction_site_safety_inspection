"""Person identity, complete observations, audit coverage and deletion follow-ups."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audit_agent import ACCEPT_OBJECTION, AuditAgent, MISSED_HAZARD
from evaluate_dev import DEFAULT_DATASET, predict_one
from hazard_recognizer import build_prediction, load_knowledge, make_scene_input
from person_evidence import make_person_input, parse_person_evidence, person_findings


def person(person_id="person_1", *, helmet="未佩戴", vest="已穿着", height="否", harness=None, tie_off=None):
    return {
        "person_id": person_id, "location": "画面左侧" if person_id == "person_1" else "画面右侧",
        "appearance": "黄色反光背心、蓝色长裤" if vest == "已穿着" else "蓝色普通工装、蓝色长裤" if vest == "未穿着" else "仅露出头部及红色袖口",
        "P01": {"helmet": helmet, "chin_strap": "已系紧" if helmet == "已佩戴" else "不适用",
                "evidence": "该人员头部清晰，裸露黑色短发。" if helmet == "未佩戴" else "该人员头顶清晰可见黄色帽壳。"},
        "P02": {"upper_body_visibility": "清晰可辨" if vest != "看不清" else "局部可见或模糊",
                "reflective_vest": vest, "evidence": "该人员上身可见反光背心及反光条。" if vest == "已穿着" else "该人员上身只穿蓝色普通衣物，无反光条。" if vest == "未穿着" else "躯干被墙体遮挡，无法确认是否穿反光衣。"},
        "P03": {"work_at_height": height, "height_marker": "可见高度标识" if height == "是" else "无",
                "height_evidence": "脚下平台有明确的3米高度标识。" if height == "是" else "人员双脚站在地面上，不属于高处作业。",
                "harness": harness or ("清楚可见未佩戴" if height == "是" else "不适用"),
                "harness_evidence": "肩胸腰腿部位清晰可见，无安全带织带。" if height == "是" else "地面作业，安全带不适用。",
                "tie_off": tie_off or ("看不清" if height == "是" else "不适用"),
                "tie_off_evidence": "挂点不在画面内，不能判断连接情况。" if height == "是" else "地面作业，系挂不适用。"},
        "conditions": [], "aggravation_evidence": [],
    }


def finding(code, **fields):
    return {"code": code, "location": "照片左侧堆放区", "evidence": "独立材料区上方无遮挡且紧邻在建楼体。",
            "status": "已发现", "conditions": [], **fields}


class PersonEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.sources, cls.catalog_text = load_knowledge(DEFAULT_DATASET)

    def predict(self, main_replies, audit_replies=None, groups=("P",)):
        from test_audit_flow import ScriptedOllama

        main = ScriptedOllama([{"scene_groups": list(groups)}, *main_replies])
        reviewer = ScriptedOllama(audit_replies or [])
        auditor = AuditAgent(reviewer, "测试知识库", compact_output=True) if audit_replies is not None else None
        with TemporaryDirectory() as directory:
            image = Path(directory) / "people.jpg"
            image.write_bytes(b"photo")
            result = predict_one(image, main, self.catalog_text, self.catalog, self.sources, make_scene_input(), auditor=auditor)
        return result, main, reviewer

    def test_each_person_requires_all_three_checks_and_unique_identity(self):
        for mutate in (lambda p: p.pop("P03"), lambda p: p["P02"].pop("evidence")):
            entry = person()
            mutate(entry)
            with self.assertRaises(ValueError):
                parse_person_evidence({"person_evidence": [entry]}, required=True)
        with self.assertRaises(ValueError):
            parse_person_evidence({"person_evidence": [person(), person()]})
        with self.assertRaises(ValueError):
            parse_person_evidence({"person_evidence": []}, required=True)

    def test_compliant_vest_does_not_erase_bare_head(self):
        records = parse_person_evidence({"person_evidence": [person()]}, required=True)
        self.assertEqual([f["code"] for f in person_findings(records)], ["P01"])
        self.assertEqual(records[0]["P02"]["reflective_vest"], "已穿着")
        self.assertEqual(records[0]["P03"]["work_at_height"], "否")

    def test_height_and_tie_off_are_independent(self):
        records = [person(height="是"), person("person_2", helmet="已佩戴", height="是", harness="可见安全带", tie_off="可见已连接")]
        findings = person_findings(records)
        p03 = [f for f in findings if f["code"] == "P03"]
        self.assertEqual([f["person_ids"] for f in p03], [["person_1"]])
        prediction = build_prediction({"findings": p03}, self.catalog, self.sources, single_hazard=True)
        self.assertEqual(prediction["hazards"][0]["code"], "P03")
        records[0]["P03"]["work_at_height"] = "看不清"
        self.assertFalse(any(f["code"] == "P03" for f in person_findings(records)))

    def test_schema_forces_head_vest_height_and_harness_for_every_person(self):
        _, schema = make_person_input()
        item = schema["properties"]["person_evidence"]["items"]
        self.assertTrue({"person_id", "location", "appearance", "P01", "P02", "P03"}.issubset(item["required"]))
        self.assertTrue({"work_at_height", "harness", "tie_off", "height_evidence"}.issubset(item["properties"]["P03"]["required"]))

    def test_wrong_initial_p02_is_replaced_by_persons_actual_p01(self):
        from test_audit_flow import AGREEMENT

        records = [person(), person("person_2", helmet="已佩戴", vest="看不清")]
        result, main, reviewer = self.predict([
            {"findings": [finding("P02")]}, {"person_evidence": records},
        ], [AGREEMENT, AGREEMENT])
        self.assertIsNone(result["error"])
        self.assertEqual([h["code"] for h in result["prediction"]["hazards"]], ["P01"])
        self.assertEqual(result["prediction"]["hazards"][0]["person_ids"], ["person_1"])
        self.assertEqual(result["prediction"]["person_evidence"], records)
        self.assertEqual(len(main.calls), 3)
        self.assertEqual(len(reviewer.calls), 2)
        for _, prompt, _ in reviewer.calls:
            self.assertIn(json.dumps(records, ensure_ascii=False), prompt)
        self.assertEqual(sum(check["omission_check"] for check in result["audits"]), 1)

    def test_empty_initial_finding_still_checks_every_person(self):
        from test_audit_flow import AGREEMENT

        records = [person()]
        result, _, _ = self.predict([{"findings": []}, {"person_evidence": records}], [AGREEMENT, AGREEMENT])
        self.assertIsNone(result["error"])
        self.assertEqual(result["prediction"]["hazards"][0]["code"], "P01")

    def test_multiple_people_keep_separate_checks_and_merged_ids(self):
        from test_audit_flow import AGREEMENT

        records = [person(), person("person_2")]
        result, _, reviewer = self.predict([{"findings": []}, {"person_evidence": records}], [AGREEMENT] * 3)
        self.assertIsNone(result["error"])
        self.assertEqual(result["prediction"]["hazards"][0]["person_ids"], ["person_1", "person_2"])
        self.assertEqual([check["initial"]["hazards"][0]["person_ids"] for check in result["audits"][:-1]], [["person_1"], ["person_2"]])
        self.assertEqual(len(reviewer.calls), 3)

    def test_all_compliant_people_are_still_submitted_for_one_omission_audit(self):
        from test_audit_flow import AGREEMENT

        records = [person(helmet="已佩戴")]
        result, _, reviewer = self.predict([{"findings": []}, {"person_evidence": records}], [AGREEMENT])
        self.assertIsNone(result["error"])
        self.assertFalse(result["prediction"]["hazards"])
        self.assertEqual(len(reviewer.calls), 1)
        self.assertTrue(result["audits"][0]["omission_check"])
        self.assertEqual(result["audits"][0]["initial"]["person_evidence"], records)

    def test_omission_audit_can_find_same_code_on_another_person(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        records = [person(), person("person_2", helmet="已佩戴")]
        corrected = person_findings([person("person_2")])[0]
        result, _, _ = self.predict([
            {"findings": []}, {"person_evidence": records},
            final_response(ACCEPT_OBJECTION, [corrected], "右侧人员也清楚可见裸露头部。"),
        ], [AGREEMENT, objection(MISSED_HAZARD, counterexample_code="P01", counterexample_person_id="person_2", anchor="person_2 右侧人员头部")])
        self.assertIsNone(result["error"])
        self.assertEqual(result["prediction"]["hazards"][0]["person_ids"], ["person_1", "person_2"])
        self.assertEqual(result["prediction"]["person_evidence"][1]["P01"]["helmet"], "未佩戴")

    def test_deleting_p02_rechecks_same_person_and_submits_new_p01(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        original = [person(helmet="已佩戴", vest="未穿着")]
        corrected = [person()]
        result, _, reviewer = self.predict([
            {"findings": [finding("P02")]}, {"person_evidence": original},
            final_response(ACCEPT_OBJECTION, [], "该人员可见反光背心，删除 P02。"),
            {"person_evidence": corrected},
        ], [objection(), AGREEMENT, AGREEMENT])
        self.assertIsNone(result["error"])
        self.assertEqual([h["code"] for h in result["prediction"]["hazards"]], ["P01"])
        self.assertEqual(result["scene_rechecks"][0]["scene_group"], "P")
        self.assertTrue(result["audits"][1]["scene_recheck"])
        self.assertEqual(result["audits"][1]["initial"]["person_evidence"], corrected)
        self.assertEqual(len(reviewer.calls), 3)
        self.assertEqual(sum(check["omission_check"] for check in result["audits"]), 1)

    def test_deleting_material_item_rechecks_other_material_code(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        result, _, _ = self.predict([
            {"findings": [finding("M01")]}, final_response(ACCEPT_OBJECTION, [], "材料整齐且有标识，删除 M01。"),
            {"findings": [finding("M02")]},
        ], [objection(), AGREEMENT, AGREEMENT], groups=("M",))
        self.assertIsNone(result["error"])
        self.assertEqual([h["code"] for h in result["prediction"]["hazards"]], ["M02"])
        self.assertEqual(result["scene_rechecks"][0]["candidate_codes"], ["M01", "M02"])
        self.assertTrue(result["audits"][1]["scene_recheck"])

    def test_missing_person_check_fails_instead_of_reporting_no_hazard(self):
        malformed = person()
        malformed.pop("P03")
        result, _, _ = self.predict([{"findings": []}, {"person_evidence": [malformed]}, {"person_evidence": [malformed]}])
        self.assertIsNotNone(result["error"])
        self.assertIsNone(result["prediction"])

    def test_second_deletion_in_same_scene_also_triggers_a_recheck(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        result, _, _ = self.predict([
            {"findings": []}, {"person_evidence": [person(helmet="已佩戴", vest="未穿着")]},
            final_response(ACCEPT_OBJECTION, [], "此人已穿反光衣，删除 P02。"),
            {"person_evidence": [person()]},
            final_response(ACCEPT_OBJECTION, [], "此人已戴安全帽，删除 P01。"),
            {"person_evidence": [person(helmet="已佩戴")]},
        ], [objection(), objection(), AGREEMENT])
        self.assertIsNone(result["error"])
        self.assertFalse(result["prediction"]["hazards"])
        self.assertEqual([log["scene_group"] for log in result["scene_rechecks"]], ["P", "P"])
        self.assertEqual(sum(check["omission_check"] for check in result["audits"]), 1)

    def test_omission_for_new_person_refreshes_complete_inventory_first(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        original = [person(helmet="已佩戴")]
        refreshed = original + [person("person_2")]
        result, _, _ = self.predict([
            {"findings": []}, {"person_evidence": original}, {"person_evidence": refreshed},
            final_response(ACCEPT_OBJECTION, [person_findings(refreshed)[0]], "新发现右侧人员裸露头部。"),
        ], [objection(MISSED_HAZARD, counterexample_code="P01", counterexample_person_id="", anchor="画面右侧新发现的人员")])
        self.assertIsNone(result["error"])
        self.assertEqual(result["prediction"]["hazards"][0]["person_ids"], ["person_2"])
        self.assertEqual(len(result["prediction"]["person_evidence"]), 2)
        self.assertEqual(result["audits"][0]["audit"]["person_evidence_refresh"]["model_calls"], 1)

    def test_omission_audit_runs_even_when_every_type_is_already_reported(self):
        from test_audit_flow import AGREEMENT

        others = [finding(code) for code in self.catalog if not code.startswith("P")]
        result, _, reviewer = self.predict([
            {"findings": others}, {"person_evidence": [person(vest="未穿着", height="是")]},
        ], [AGREEMENT] * 11, groups=("P", "M", "C", "S", "E", "F"))
        self.assertIsNone(result["error"])
        self.assertEqual({h["code"] for h in result["prediction"]["hazards"]}, set(self.catalog))
        self.assertEqual(len(reviewer.calls), 11)
        self.assertTrue(result["audits"][-1]["omission_check"])

    def test_conflicting_deleted_person_evidence_requires_manual_review(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        records = [person(helmet="已佩戴", vest="未穿着")]
        result, _, _ = self.predict([
            {"findings": []}, {"person_evidence": records},
            final_response(ACCEPT_OBJECTION, [], "该人员已穿反光衣，删除 P02。"),
            {"person_evidence": records},
        ], [objection(), AGREEMENT])
        self.assertIsNone(result["error"])
        self.assertFalse(result["prediction"]["hazards"])
        self.assertTrue(result["prediction"]["requires_manual_review"])
        self.assertTrue(result["scene_rechecks"][0]["conflicting_deleted_evidence"])

    def test_deleted_single_type_scene_still_checks_other_locations(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        result, _, _ = self.predict([
            {"findings": [finding("E01", location="画面左侧电箱旁")]},
            final_response(ACCEPT_OBJECTION, [], "左侧线路没有违规，删除此条。"),
            {"findings": [finding("E01", location="画面右侧的钢管架", evidence="私接插线板及拖地电线清楚可见。")]},
        ], [objection(), AGREEMENT, AGREEMENT], groups=("E",))
        self.assertIsNone(result["error"])
        self.assertEqual(result["prediction"]["hazards"][0]["location"], "画面右侧的钢管架")
        self.assertEqual(result["scene_rechecks"][0]["candidate_codes"], ["E01"])
        self.assertTrue(result["audits"][1]["scene_recheck"])

    def test_unknown_head_and_partial_upper_body_cannot_confirm_ppe(self):
        entry = person(vest="未穿着")
        entry["P01"].update(helmet="看不清", evidence="头部被遮挡，无法判断是否戴安全帽。")
        entry["P02"]["upper_body_visibility"] = "局部可见或模糊"
        records = parse_person_evidence({"person_evidence": [entry]})
        self.assertEqual(records[0]["P01"]["helmet"], "看不清")
        self.assertEqual(records[0]["P02"]["reflective_vest"], "看不清")
        self.assertFalse(person_findings(records))

    def test_another_persons_evidence_cannot_be_attached_to_current_person(self):
        entry = person()
        entry["P01"]["evidence"] = "person_1 未戴帽，person_2 也未戴帽。"
        with self.assertRaisesRegex(ValueError, "混用了其他人员"):
            parse_person_evidence({"person_evidence": [entry]})

    def test_final_decision_rejects_evidence_that_mixes_people(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        records = [person(), person("person_2", helmet="已佩戴")]
        mixed = person_findings([person("person_2")])[0]
        mixed["evidence"] = "person_2 未戴帽，person_1 也未戴帽。"
        result, _, _ = self.predict([
            {"findings": []}, {"person_evidence": records},
            final_response(ACCEPT_OBJECTION, [mixed]),
        ], [AGREEMENT, objection(MISSED_HAZARD, counterexample_code="P01", counterexample_person_id="person_2")])
        self.assertIsNone(result["error"])
        self.assertEqual(result["prediction"]["hazards"][0]["person_ids"], ["person_1"])
        self.assertTrue(result["prediction"]["requires_manual_review"])

    def test_scene_recheck_limit_requires_manual_review_and_keeps_omission_audit(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        with patch("evaluate_dev.MAX_SCENE_RECHECKS", 0):
            result, _, _ = self.predict([
                {"findings": []}, {"person_evidence": [person(helmet="已佩戴", vest="未穿着")]},
                final_response(ACCEPT_OBJECTION, [], "该人员已穿反光衣，删除 P02。"),
            ], [objection(), AGREEMENT])
        self.assertIsNone(result["error"])
        self.assertTrue(result["prediction"]["requires_manual_review"])
        self.assertTrue(result["scene_recheck_limit_reached"])
        self.assertEqual(sum(check["omission_check"] for check in result["audits"]), 1)

    def test_new_person_inventory_conflicting_with_final_decision_is_not_silently_cleared(self):
        from test_audit_flow import final_response, objection

        proposed = person_findings([person()])[0]
        proposed.pop("person_ids")
        result, _, _ = self.predict([
            {"findings": []}, final_response(ACCEPT_OBJECTION, [proposed]),
            {"person_evidence": [person(helmet="已佩戴")]},
        ], [objection(MISSED_HAZARD, counterexample_code="P01")], groups=("C",))
        self.assertIsNone(result["error"])
        self.assertFalse(result["prediction"]["hazards"])
        self.assertTrue(result["prediction"]["requires_manual_review"])
        self.assertEqual(result["person_review"]["unresolved_final_person_codes"], ["P01"])

    def test_missing_evidence_is_retried_once_before_auditing(self):
        from test_audit_flow import AGREEMENT

        incomplete = person()
        incomplete["P03"]["height_evidence"] = "evidence"
        result, main, _ = self.predict([
            {"findings": []}, {"person_evidence": [incomplete]}, {"person_evidence": [person()]},
        ], [AGREEMENT, AGREEMENT])
        self.assertIsNone(result["error"])
        self.assertEqual(result["person_review"]["model_calls"], 2)
        self.assertEqual(result["prediction"]["hazards"][0]["code"], "P01")
        self.assertEqual(len(main.calls), 4)

    def test_person_found_after_empty_inventory_still_gets_complete_evidence(self):
        from test_audit_flow import AGREEMENT, final_response, objection

        proposed = person_findings([person()])[0]
        proposed.pop("person_ids")
        result, _, _ = self.predict([
            {"findings": [finding("P02")]}, {"person_evidence": []},
            final_response(ACCEPT_OBJECTION, [proposed]), {"person_evidence": [person()]},
        ], [objection(MISSED_HAZARD, counterexample_code="P01"), AGREEMENT], groups=("UNKNOWN",))
        self.assertIsNone(result["error"])
        self.assertEqual(result["prediction"]["hazards"][0]["person_ids"], ["person_1"])
        self.assertEqual(result["prediction"]["person_evidence"][0]["P01"]["helmet"], "未佩戴")
        self.assertEqual(sum(check["omission_check"] for check in result["audits"]), 1)


if __name__ == "__main__":
    unittest.main()
