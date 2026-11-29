"""使用本机 Ollama 识别开发集或红队照片，逐张打印预测与标注并保存评测报告。"""

import argparse
from collections import Counter
import csv
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile, mkdtemp
from time import perf_counter
from unicodedata import normalize

from audit_agent import (
    ACCEPT_OBJECTION,
    AGREE,
    DISAGREE,
    KEEP_MAIN,
    MAX_AUDIT_ROUNDS,
    NEEDS_HUMAN_REVIEW,
    AuditAgent,
    human_review_prediction,
    load_audit_knowledge,
    make_final_decision_input,
    parse_final_decision,
    parse_verdict,
)
from hazard_recognizer import (
    DEFAULT_AUDIT_MODEL,
    DEFAULT_MODEL as DEFAULT_MAIN_MODEL,
    OPTIONS,
    PEOPLE_CODES,
    SCENE_GROUPS,
    Ollama,
    build_prediction,
    candidate_codes,
    load_knowledge,
    localize_hazards,
    make_evidence_input,
    make_scene_input,
    make_vision_input,
    parse_scene_groups,
)
from ollama_runtime import OllamaModelSession, add_runtime_arguments, runtime_options
from person_evidence import (
    attach_person_evidence, finding_keys, make_person_input, parse_person_evidence, person_findings,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "AI岗位动手题-随手拍隐患识别" / "AI岗位动手题"
EVALUATION_RESULT_DIR = ROOT / "evaluation_result"
MAX_SCENE_RECHECKS = 10
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
LABEL_FIELDS = {"图片", "隐患编码", "隐患类型", "场景", "各条等级", "各条期限", "各条依据", "工单截止", "工单责任人"}
HAZARD_FIELDS = ("name", "level", "deadline_hours", "basis", "aggravated")
PHOTO_FIELDS = ("work_order_deadline_hours", "responsible")
FIELD_NAMES = {
    "name": "隐患类型",
    "level": "各条等级",
    "deadline_hours": "各条期限",
    "basis": "各条依据",
    "aggravated": "是否从重",
    "work_order_deadline_hours": "工单截止",
    "responsible": "工单责任人",
}
EMPTY = {"", "无", "无隐患", "未发现隐患", "-"}


def report_filename(main_model: str, audit_model: str | None = None, *, red_team: bool = False) -> str:
    main = re.sub(r"[^A-Za-z0-9._-]+", "_", main_model)
    suffix = "_red_team" if red_team else ""
    if audit_model is None:
        return f"{main}{suffix}.json"
    audit = re.sub(r"[^A-Za-z0-9._-]+", "_", audit_model)
    return f"{main}_{audit}_audit{suffix}.json"


def prepare_report_path(main_model: str, audit_model: str | None = None, *, red_team: bool = False) -> Path:
    path = EVALUATION_RESULT_DIR / report_filename(main_model, audit_model, red_team=red_team)
    if path.is_file():
        history = EVALUATION_RESULT_DIR / "history"
        history.mkdir(parents=True, exist_ok=True)
        archived = Path(mkdtemp(prefix="run-", dir=history)) / path.name
        path.replace(archived)
    return path


def write_report(path: Path, report: dict, *, summary: list[str] | None = None) -> None:
    payload = dict(report)
    if summary is not None:
        payload["summary"] = summary
    ordered = {key: payload[key] for key in ("summary", "metrics") if key in payload}
    ordered.update(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(ordered, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def inspect_json(ollama: Ollama, image: bytes, request: tuple[str, dict], row: dict, output: dict) -> dict:
    row["model_calls"] += 1
    try:
        response = ollama.inspect(image, *request)
    finally:
        runtime = getattr(ollama, "last_runtime", {})
        if runtime:
            row["model_calls"] += max(0, runtime.get("attempts", 1) - 1)
            output["runtime"] = dict(runtime)
    content = response["message"]["content"]
    output["model_output"] = content
    output["model_stats"] = {
        key: response[key] for key in (
            "load_duration", "prompt_eval_duration", "eval_duration", "prompt_eval_count", "eval_count"
        ) if key in response
    }
    if response.get("done_reason") == "length" or not response.get("done", True):
        raise ValueError("模型回复未完成")
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("模型回复应为 JSON 对象")
    return parsed


def review_finding(finding: dict, ollama: Ollama, image: bytes, row: dict, log: dict) -> dict:
    request = make_evidence_input(finding)
    if request is None:
        return finding
    review = inspect_json(ollama, image, request, row, log)
    return {**finding, **{key: review.get(key) for key in request[1]["properties"]}}


def inspect_person_evidence(ollama, image, row, log, *, required=False, previous=None):
    prompt, schema = make_person_input(previous)
    calls_before = row["model_calls"]
    try:
        for attempt in range(2):
            attempt_log = {}
            log.setdefault("attempts", []).append(attempt_log)
            try:
                response = inspect_json(ollama, image, (prompt, schema), row, attempt_log)
                people = parse_person_evidence(response, required=required, previous=previous)
                log.update(attempt_log)
                return people
            except ValueError as error:
                attempt_log["validation_error"] = str(error)
                log.update(attempt_log)
                if attempt == 1:
                    raise
                prompt += (
                    "\n上次人物证据未通过完整性校验：" + str(error)
                    + "\n请重新看同一原图，逐人补齐全部三项的实际证据。上次输出仅作定位参考：\n"
                    + attempt_log.get("model_output", "")
                )
    finally:
        log["model_calls"] = row["model_calls"] - calls_before




def run_audit(
    image: bytes, ollama: Ollama, auditor: AuditAgent, prediction: dict, catalog_text: str,
    catalog: dict, sources: dict, row: dict,
) -> dict:
    log = {"round": 1, "main_prediction": prediction}
    audit = row["audit"] = {"rounds": [log]}
    calls_before = row["model_calls"]
    try:
        request = auditor.make_input(catalog_text, catalog, prediction)
        response = inspect_json(auditor.ollama, image, request, row, log)
        verdict = parse_verdict(response, prediction, catalog)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        log["error"] = str(error)
        audit["status"] = KEEP_MAIN
        audit["stop_reason"] = f"审核未完成，保留当前结论：{error}"
        return prediction
    finally:
        log["model_calls"] = row["model_calls"] - calls_before
    log["verdict"] = verdict
    if verdict["decision"] == AGREE:
        audit["status"] = AGREE
        audit["stop_reason"] = "审核同意，直接输出当前结论"
        return prediction

    if (prediction.get("person_evidence") and verdict.get("counterexample_code") in PEOPLE_CODES
            and not verdict.get("counterexample_person_id")):
        refresh = audit["person_evidence_refresh"] = {}
        calls_before = row["model_calls"]
        try:
            people = inspect_person_evidence(ollama, image, row, refresh, required=True, previous=prediction["person_evidence"])
            prediction = attach_person_evidence(deepcopy(prediction), people)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            refresh["error"] = str(error)
            audit.update(status=NEEDS_HUMAN_REVIEW, stop_reason="审核发现新的人员，但完整人物证据未能补齐，转人工核验")
            return human_review_prediction()
        finally:
            refresh["model_calls"] = row["model_calls"] - calls_before

    initial_evidence = {}
    if prediction["hazards"]:
        code = prediction["hazards"][0]["code"]
        review = row.get("person_fallback", {}).get("evidence_reviews", {}).get(code) or row.get("evidence_review", {})
        if review.get("model_output"):
            initial_evidence = {"code": code, "observation": review["model_output"]}
    final_log = audit["main_final_decision"] = {}
    calls_before = row["model_calls"]
    try:
        request = make_final_decision_input(catalog_text, auditor.knowledge, prediction, verdict, initial_evidence)
        response = inspect_json(ollama, image, request, row, final_log)
        final = parse_final_decision(response, prediction, catalog, sources)
        final_log.update(decision=final["decision"], reason=final["reason"])
        audit["status"] = final["decision"]
        audit["stop_reason"] = f"主模型最终裁决：{final['decision']}，不再送审"
        return final["prediction"]
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        final_log.update(error=str(error), decision=NEEDS_HUMAN_REVIEW, reason=f"主模型最终裁决未完成：{error}")
        audit["status"] = NEEDS_HUMAN_REVIEW
        audit["stop_reason"] = "主模型最终裁决未完成，转人工核验"
        return human_review_prediction()
    finally:
        final_log["model_calls"] = row["model_calls"] - calls_before


def predict_one(
    image: Path, ollama: Ollama, catalog_text: str, catalog: dict, sources: dict,
    scene_request: tuple[str, dict] | None, *, auditor: AuditAgent | None = None,
    localize: bool = False,
) -> dict:
    """Shared website/evaluation pipeline; verify every finding before merging it."""
    started = perf_counter()
    result = {"image": image.name, "model_calls": 0, "prediction": None, "error": None,
              "agent_trace": [], "audits": []}
    trace = result["agent_trace"]
    try:
        image_bytes = image.read_bytes()
        groups = None
        if scene_request is not None:
            routing = result["scene_routing"] = {}
            groups = parse_scene_groups(inspect_json(ollama, image_bytes, scene_request, result, routing))
            routing["groups"] = list(groups)
        permitted = {code: catalog[code] for code in candidate_codes(groups)}
        if scene_request is not None:
            routing["candidate_codes"] = list(permitted)
        request = make_vision_input(catalog_text, groups, max_findings=10)
        response = inspect_json(ollama, image_bytes, request, result, result)
        findings = response.get("findings")
        if not isinstance(findings, list) or len(findings) > 10:
            raise ValueError("图片识别必须返回不超过十条隐患的 findings 数组")
        if any(not isinstance(finding, dict) or finding.get("code") not in permitted for finding in findings):
            raise ValueError("图片识别返回了不在本轮检查范围内的编码")
        people = None
        if (groups and "P" in groups) or any(finding["code"] in PEOPLE_CODES for finding in findings):
            person_log = result["person_review"] = {}
            people = inspect_person_evidence(ollama, image_bytes, result, person_log, required=bool(groups and "P" in groups))
            result["person_evidence"] = deepcopy(people)
            findings = [finding for finding in findings if finding["code"] not in PEOPLE_CODES] + person_findings(people)
            trace.append({"role": "main", "title": "识别 Agent · 逐人人员防护检查",
                          "text": f"已分别记录 {len(people)} 人的安全帽、反光衣、高处作业、安全带及系挂证据。"})
        verified, rejected, verified_evidence = [], [], {}

        def verify_candidates(items):
            candidates = []
            for finding in items:
                if not isinstance(finding, dict) or finding.get("code") not in catalog:
                    raise ValueError("场景复查返回了无效的隐患编码")
                log = {}
                if finding.get("person_ids") and people is not None:
                    log = {"source": "person_review", "person_ids": finding["person_ids"]}
                    checked = finding
                else:
                    checked = review_finding(finding, ollama, image_bytes, result, log)
                candidate = build_prediction({"findings": [checked]}, catalog, sources, single_hazard=True)
                rejected.extend(candidate.get("evidence_rejections", []))
                result.setdefault("evidence_reviews", []).append({"code": finding["code"], **log})
                if candidate["hazards"]:
                    candidates.append(attach_person_evidence(candidate, people))
                    verified_evidence[tuple(sorted(finding_keys(finding)))] = log
            return candidates

        verified = verify_candidates(findings)
        result["initial_prediction"] = attach_person_evidence(build_prediction({
            "findings": [hazard for candidate in verified for hazard in candidate["hazards"]],
        }, catalog, sources), people)
        final_findings, manual = [], False
        seen_keys, deletions, pending_people = set(), [], []

        def run_check(initial, *, omission_check=False, scene_recheck=False):
            nonlocal manual, people
            initial = attach_person_evidence(initial, people)
            summary = "；".join(
                f"{h['code']} {h['name']}：{h['location']}；{h['evidence']}，判定为{h['level']}隐患。"
                for h in initial["hazards"]
            ) or "逐项检查后，未发现具有充分画面证据的隐患。"
            if not omission_check:
                trace.append({"role": "main", "title": "识别 Agent · 初步判断", "text": summary})
            if auditor is None:
                final_findings.extend(initial["hazards"])
                return
            keys = set().union(*(finding_keys(hazard) for hazard in initial["hazards"]))
            audit_row = {"model_calls": 0, "evidence_review": verified_evidence.get(tuple(sorted(keys)), {})}
            final = run_audit(image_bytes, ollama, auditor, initial, catalog_text, catalog, sources, audit_row)
            result["model_calls"] += audit_row["model_calls"]
            audit = audit_row["audit"]
            audit["scope"] = "omission" if omission_check else "candidate"
            result["audits"].append({"initial": initial, "audit": audit, "prediction": final,
                                     "omission_check": omission_check, "scene_recheck": scene_recheck})
            review = audit["rounds"][0]
            verdict = review.get("verdict", {})
            trace.append({"role": "audit", "title": "审核 Agent · 漏检核查" if omission_check else "审核 Agent · 独立复核",
                          "text": verdict.get("reason") or (
                              "对照完整清单及全部人物证据，未提出明确漏检。"
                              if omission_check and verdict.get("decision") == AGREE else audit["stop_reason"]),
                          "decision": verdict.get("decision", "审核未完成")})
            if review.get("error"):
                manual = True
                result["audit_incomplete"] = True
            if decision := audit.get("main_final_decision"):
                trace.append({"role": "main", "title": "识别 Agent · 最终裁决",
                              "text": decision.get("reason", ""), "decision": decision.get("decision", "")})
            if "person_evidence" in final:
                people = deepcopy(final["person_evidence"])
                result["person_evidence"] = deepcopy(people)
            if not people and any(hazard["code"] in PEOPLE_CODES for hazard in final["hazards"]):
                # A person can first be found by the auditor outside the routed scene.
                # Inventory all of that person's checks before submitting any new PPE item.
                person_log = result["person_review"] = {}
                try:
                    people = inspect_person_evidence(ollama, image_bytes, result, person_log, required=True)
                    result["person_evidence"] = deepcopy(people)
                    complete_candidates = verify_candidates(person_findings(people))
                    accepted_codes = {h["code"] for h in final["hazards"] if h["code"] in PEOPLE_CODES}
                    supported_codes = {h["code"] for candidate in complete_candidates for h in candidate["hazards"]}
                    if accepted_codes - supported_codes:
                        manual = True
                        person_log["unresolved_final_person_codes"] = sorted(accepted_codes - supported_codes)
                    pending_people.extend(complete_candidates)
                    final = build_prediction({"findings": [h for h in final["hazards"] if h["code"] not in PEOPLE_CODES]}, catalog, sources)
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                    manual = True
                    person_log["error"] = str(error)
                    final = human_review_prediction()
            if omission_check:
                fresh = [hazard for hazard in final["hazards"] if finding_keys(hazard) - seen_keys]
                if len(fresh) != len(final["hazards"]):
                    audit["duplicate_omissions_ignored"] = True
                    final = attach_person_evidence(build_prediction({"findings": fresh}, catalog, sources), people)
            final_findings.extend(final["hazards"])
            final_keys = set().union(*(finding_keys(hazard) for hazard in final["hazards"]))
            seen_keys.update(keys | final_keys)
            if audit.get("status") == ACCEPT_OBJECTION and keys - final_keys:
                deletions.extend(deepcopy(hazard) for hazard in initial["hazards"] if finding_keys(hazard) - final_keys)
            if final["status"] in (NEEDS_HUMAN_REVIEW, "待人工确认"):
                manual = True
                final_findings.extend({**h, "status": "待人工确认"} for h in initial["hazards"])

        for initial in verified:
            run_check(initial)
        if not verified:
            trace.append({"role": "main", "title": "识别 Agent · 初步判断", "text": "未发现具有充分画面证据的隐患。"})

        rechecked_deletions = set()

        def pending_scene_groups():
            return {hazard["code"][0] for hazard in deletions if finding_keys(hazard) - rechecked_deletions}

        def settle_followups():
            nonlocal people, manual
            while pending_people or pending_scene_groups():
                while pending_people:
                    candidate = pending_people.pop(0)
                    if any(finding_keys(hazard) - seen_keys for hazard in candidate["hazards"]):
                        run_check(candidate)
                pending_groups = pending_scene_groups()
                if not pending_groups:
                    break
                if len(result.get("scene_rechecks", [])) >= MAX_SCENE_RECHECKS:
                    manual = True
                    result["scene_recheck_limit_reached"] = True
                    rechecked_deletions.update(set().union(*(finding_keys(hazard) for hazard in deletions)))
                    trace.append({"role": "main", "title": "识别 Agent · 删除后场景复查",
                                  "text": "场景复查仍反复产生分歧，需人工核验。"})
                    break
                group = sorted(pending_groups)[0]
                deleted = [hazard for hazard in deletions if hazard["code"].startswith(group)]
                rechecked_deletions.update(set().union(*(finding_keys(hazard) for hazard in deleted)))
                log = {"scene_group": group, "deleted_hazards": deepcopy(deleted), "model_calls": 0}
                result.setdefault("scene_rechecks", []).append(log)
                calls_before = result["model_calls"]
                try:
                    if group == "P":
                        people = inspect_person_evidence(ollama, image_bytes, result, log, required=True, previous=people)
                        result["person_evidence"] = deepcopy(people)
                        candidates = person_findings(people)
                        deleted_keys = set().union(*(finding_keys(hazard) for hazard in deleted))
                        disputed = [finding for finding in candidates if finding_keys(finding) & deleted_keys]
                        if disputed:
                            log["conflicting_deleted_evidence"] = deepcopy(disputed)
                            manual = True
                    else:
                        remaining = {code: name for code, name in catalog.items() if code.startswith(group)}
                        log["candidate_codes"] = list(remaining)
                        request_prompt, schema = make_vision_input(catalog_text, (group,), max_findings=10)
                        schema["properties"]["findings"]["items"]["properties"]["code"]["enum"] = list(remaining)
                        request_prompt += (
                            "\n【接受审核异议后的同场景漏检复查】\n已删除条目：" + json.dumps(deleted, ensure_ascii=False)
                            + "\n检查同场景的候选编码：" + "、".join(remaining)
                            + "。检查其他编码和同编码的其他位置；不要重新输出已删除的同一对象。"
                            "同一对象沿用已有位置描述，不能换一种说法重复报告。\n已保留条目："
                            + json.dumps(final_findings, ensure_ascii=False)
                        )
                        response = inspect_json(ollama, image_bytes, (request_prompt, schema), result, log)
                        candidates = response.get("findings")
                        if not isinstance(candidates, list) or any(not isinstance(h, dict) or h.get("code") not in remaining for h in candidates):
                            raise ValueError("删除后复查必须只返回同场景的隐患")
                    candidates = [finding for finding in candidates if finding_keys(finding) - seen_keys]
                    for candidate in verify_candidates(candidates):
                        run_check(candidate, scene_recheck=True)
                    log["status"] = "completed"
                    trace.append({"role": "main", "title": "识别 Agent · 删除后场景复查",
                                  "text": f"已复查{SCENE_GROUPS[group][0]}，检查删除条目之外的其他人物或隐患项目。"})
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                    manual = True
                    log.update(error=str(error), status="failed")
                    trace.append({"role": "main", "title": "识别 Agent · 删除后场景复查", "text": f"复查未完成，需人工核实：{error}"})
                finally:
                    log["model_calls"] = result["model_calls"] - calls_before

        settle_followups()

        if auditor is not None:
            omission = attach_person_evidence(build_prediction({"findings": []}, catalog, sources), people)
            context_fields = ("code", "person_ids", "location", "evidence", "status")
            omission["reported_hazards"] = [{key: deepcopy(h[key]) for key in context_fields if key in h} for h in final_findings]
            omission["deleted_hazards"] = [{key: deepcopy(h[key]) for key in context_fields if key in h} for h in deletions]
            run_check(omission, omission_check=True)
            settle_followups()

        prediction = attach_person_evidence(build_prediction({"findings": final_findings}, catalog, sources), people)
        if manual:
            prediction.update(requires_manual_review=True, status="待人工确认")
        if rejected:
            prediction["evidence_rejections"] = rejected
        targets = prediction["hazards"] + prediction["pending_review"]
        if localize and targets:
            localized, localization = localize_hazards(image_bytes, ollama, targets)
            result["localization"] = localization
            result["model_calls"] += localization["model_calls"]
            count = len(prediction["hazards"])
            prediction["hazards"], prediction["pending_review"] = localized[:count], localized[count:]
            located = sum(bool(h.get("bounding_boxes")) for h in localized)
            trace.append({"role": "main", "title": "识别 Agent · 隐患区域标注",
                          "text": f"已定位 {located} / {len(localized)} 条隐患的可见区域。" +
                                  ("未定位的条目保留文字位置，可重新标注。" if located < len(localized) else "红框按最终保留的隐患绘制。")})
        result["prediction"] = prediction
        trace.append({"role": "decision", "title": "最终决定",
                      "text": ("存在待核实内容，请安全员核对原图后编辑工单并确认。" if manual else
                               f"确认 {len(prediction['hazards'])} 类隐患，已生成待确认工单。" if prediction["hazards"] else
                               "未发现隐患，不自动生成整改工单。"), "decision": prediction["status"]})
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        result["error"] = str(error)
    result["elapsed_seconds"] = round(perf_counter() - started, 3)
    return result


def split_values(value: str) -> list[str]:
    if value.strip() in EMPTY:
        return []
    return [item.strip() for item in re.split(r"[、,，;；|\n]+", value) if item.strip()]


def per_hazard(value: str, count: int, field: str) -> list[str]:
    # Multiple citation groups use "|" or a JSON array. A semicolon can occur within one group.
    if value.startswith("["):
        items = json.loads(value)
    elif count == 1:
        items = [value]
    elif field == "各条依据":
        items = value.split("|")
    else:
        items = split_values(value)
    if len(items) != count or any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError(f"{field} 应提供 {count} 个与隐患编码逐项对应的值，多条可用 | 或 JSON 数组分组")
    return [item.strip() for item in items]


def hours(value: str) -> int:
    match = re.search(r"(\d+)\s*(小时|日|天)", normalize("NFKC", value))
    if match is None:
        raise ValueError(f"无法读取期限 {value!r}")
    number, unit = match.groups()
    return int(number) * (1 if unit == "小时" else 24)


def parse_basis(value: str, sources: dict) -> list[dict]:
    citations = []
    for group in re.split(r"[；;]", value):
        fields = group.strip().split(maxsplit=1)
        if len(fields) != 2 or fields[0] not in sources:
            raise ValueError(f"无法读取条款来源 {group!r}")
        alias, clauses = fields
        citations.extend({"file": sources[alias], "clause": clause} for clause in split_values(clauses))
    return citations


def parse_label(row: dict, catalog: dict, sources: dict) -> dict:
    codes = split_values(row["隐患编码"])
    if len(codes) != len(set(codes)) or any(code not in catalog for code in codes):
        raise ValueError(f"隐患编码无效或重复：{row['隐患编码']}")
    hazards = []
    if codes:
        names, levels, deadlines, citations = (
            per_hazard(row[field], len(codes), field)
            for field in ("隐患类型", "各条等级", "各条期限", "各条依据")
        )
        for code, name, level, deadline, basis in zip(codes, names, levels, deadlines, citations):
            hazards.append({
                "code": code, "name": name, "level": level.removesuffix("隐患"),
                "deadline_hours": hours(deadline), "basis": parse_basis(basis, sources),
            })
    return {
        "hazards": hazards,
        "scenes": sorted(set(split_values(row["场景"]))),
        "work_order": {
            "deadline_hours": hours(row["工单截止"]), "responsible": row["工单责任人"],
        } if codes else None,
        "raw": row,
    }


def load_labels(path: Path, catalog: dict, sources: dict) -> dict:
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing_fields = LABEL_FIELDS - set(reader.fieldnames or ())
        if missing_fields:
            raise ValueError("标注 CSV 缺少字段：" + "、".join(sorted(missing_fields)))
        for raw in reader:
            if None in raw or any(raw[field] is None for field in LABEL_FIELDS):
                raise ValueError(f"标注 CSV 第 {reader.line_num} 行字段数与表头不一致")
            row = {field: value.strip() for field, value in raw.items() if value is not None}
            image = row["图片"]
            if not image or image in labels:
                raise ValueError(f"标注图片名无效或重复：{image!r}")
            try:
                labels[image] = parse_label(row, catalog, sources)
            except ValueError as error:
                raise ValueError(f"标注 CSV 中 {image} 的数据有误：{error}") from error
    return labels


def canonical_basis(citations: list[dict]) -> set[tuple[str, str]]:
    return {
        (item["file"], re.sub(r"\s+", "", normalize("NFKC", item["clause"])))
        for item in citations
    }


def is_aggravated(basis: set[tuple[str, str]]) -> bool:
    return any(clause == "表2从重情形" for _, clause in basis)


def requires_human_review(prediction: dict | None) -> bool:
    return bool(prediction and (
        prediction.get("pending_review") or prediction.get("requires_manual_review")
        or prediction.get("status") in (NEEDS_HUMAN_REVIEW, "待人工确认")
    ))


def audit_checks(row: dict) -> list[dict]:
    """Read per-candidate checks, including older reports with a single audit."""
    if row.get("audits"):
        return [check["audit"] for check in row["audits"] if check.get("audit", {}).get("rounds")]
    return [row["audit"]] if row.get("audit", {}).get("rounds") else []


def compare(prediction: dict | None, label: dict) -> dict:
    actual = {hazard["code"]: hazard for hazard in label["hazards"]}
    predicted = {hazard["code"]: hazard for hazard in prediction["hazards"]} if prediction else {}
    matches = {}
    for code in sorted(actual.keys() & predicted.keys()):
        matches[code] = {
            field: predicted[code][field] == actual[code][field]
            for field in HAZARD_FIELDS if field not in ("basis", "aggravated")
        }
        predicted_basis = canonical_basis(predicted[code]["basis"])
        label_basis = canonical_basis(actual[code]["basis"])
        matches[code]["basis"] = predicted_basis == label_basis
        matches[code]["aggravated"] = is_aggravated(predicted_basis) == is_aggravated(label_basis)
    predicted_order = (prediction or {}).get("work_order") or {}
    label_order = label["work_order"] or {}
    automatically_decided = prediction is not None and not requires_human_review(prediction)
    type_exact = automatically_decided and actual.keys() == predicted.keys()
    photo_fields = {
        "work_order_deadline_hours": automatically_decided
        and predicted_order.get("deadline_hours") == label_order.get("deadline_hours"),
        "responsible": automatically_decided and predicted_order.get("responsible") == label_order.get("responsible"),
    }
    return {
        "type_exact": type_exact,
        "all_fields_exact": type_exact and not prediction["pending_review"] and all(photo_fields.values()) and all(
            all(fields.values()) for fields in matches.values()
        ),
        "missing_codes": sorted(actual.keys() - predicted.keys()),
        "extra_codes": sorted(predicted.keys() - actual.keys()),
        "hazard_fields": matches,
        "photo_fields": photo_fields,
    }


def fraction(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def accuracy(correct: int, total: int) -> dict:
    return {"correct": correct, "total": total, "rate": fraction(correct, total)}


def detection_scores(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": fraction(tp, tp + fp),
        "recall": fraction(tp, tp + fn),
        "f1": fraction(2 * tp, 2 * tp + fp + fn),
    }


def summarize_aggravation(results: list[dict]) -> dict:
    labeled = Counter()
    matched = Counter()
    correct = Counter()
    for row in results:
        decisions = row["comparison"]["hazard_fields"]
        for hazard in row["label"]["hazards"]:
            expected = is_aggravated(canonical_basis(hazard["basis"]))
            labeled[expected] += 1
            if hazard["code"] in decisions:
                matched[expected] += 1
                correct[expected] += decisions[hazard["code"]]["aggravated"]
    return {
        name: {
            "matched_types": accuracy(correct[expected], matched[expected]),
            "all_labeled_hazards": accuracy(correct[expected], labeled[expected]),
        }
        for expected, name in ((True, "aggravated"), (False, "not_aggravated"))
    }


def summarize(results: list[dict], catalog: dict, wall_seconds: float) -> dict:
    total = len(results)
    scores = [row["comparison"] for row in results]
    tp = Counter(code for score in scores for code in score["hazard_fields"])
    fp = Counter(code for score in scores for code in score["extra_codes"])
    fn = Counter(code for score in scores for code in score["missing_codes"])
    matched_hazards = sum(tp.values())
    labeled_hazards = matched_hazards + sum(fn.values())
    matched_fields = [fields for score in scores for fields in score["hazard_fields"].values()]
    correct_fields = {field: sum(fields[field] for fields in matched_fields) for field in HAZARD_FIELDS}
    correct_levels = Counter(code for score in scores for code, fields in score["hazard_fields"].items() if fields["level"])
    negatives = [row for row in results if not row["label"]["hazards"]]
    evaluated_negatives = [
        row for row in negatives
        if row["prediction"] is not None
        and (row["prediction"]["hazards"] or not requires_human_review(row["prediction"]))
    ]
    false_alarms = sum(bool(row["prediction"]["hazards"]) for row in evaluated_negatives)
    reported_images = [row for row in results if (row["prediction"] or {}).get("hazards")]
    positive_images = [row for row in results if row["label"]["hazards"]]
    elapsed = [row["elapsed_seconds"] for row in results]
    metrics = {
        "images": {
            "total": total,
            "failed": sum(row["prediction"] is None for row in results),
            "pending_review": sum(requires_human_review(row["prediction"]) for row in results),
            "negative": len(negatives),
            "evaluated_negative": len(evaluated_negatives),
            "negative_unscored": len(negatives) - len(evaluated_negatives),
            "negative_false_alarms": false_alarms,
            "negative_false_alarm_rate": fraction(false_alarms, len(evaluated_negatives)),
        },
        "type_exact_match": accuracy(sum(score["type_exact"] for score in scores), total),
        "all_fields_exact_match": accuracy(sum(score["all_fields_exact"] for score in scores), total),
        "photo_hazard_detection": {
            "precision": accuracy(sum(not row["comparison"]["extra_codes"] for row in reported_images),
                                  len(reported_images)),
            "recall": accuracy(sum(not row["comparison"]["missing_codes"] for row in positive_images),
                               len(positive_images)),
        },
        "hazard_type": {
            "micro": detection_scores(matched_hazards, sum(fp.values()), sum(fn.values())),
            "per_type": {
                code: {"name": name, **detection_scores(tp[code], fp[code], fn[code]),
                       "level_accuracy": {
                           scope: accuracy(correct_levels[code], denominator)
                           for scope, denominator in (("matched_types", tp[code]),
                                                      ("all_labeled_hazards", tp[code] + fn[code]))
                       }}
                for code, name in catalog.items()
            },
        },
        "hazard_fields": {
            field: {
                "matched_types": accuracy(correct, matched_hazards),
                "all_labeled_hazards": accuracy(correct, labeled_hazards),
            }
            for field, correct in correct_fields.items()
        },
        "photo_fields": {
            field: accuracy(sum(score["photo_fields"][field] for score in scores), total)
            for field in PHOTO_FIELDS
        },
        "performance": {
            "model_calls": sum(row["model_calls"] for row in results),
            "wall_seconds": round(wall_seconds, 3),
            "mean_seconds_per_image": round(sum(elapsed) / total, 3) if total else None,
        },
    }
    metrics["hazard_fields"]["aggravated"]["by_expected"] = summarize_aggravation(results)
    metrics["field_accuracy"] = {
        "隐患编码": metrics["type_exact_match"],
        **{
            FIELD_NAMES[field]: score["matched_types" if field == "aggravated" else "all_labeled_hazards"]
            for field, score in metrics["hazard_fields"].items()
        },
        **{FIELD_NAMES[field]: score for field, score in metrics["photo_fields"].items()},
    }
    routed = [row for row in results if "groups" in row.get("scene_routing", {})]
    if routed:
        labeled_groups = sum(len(row["comparison"]["scene_routing"]["label_groups"]) for row in routed)
        omitted_groups = sum(len(row["comparison"]["scene_routing"]["omitted_label_groups"]) for row in routed)
        metrics["scene_routing"] = {
            "images_routed": len(routed),
            "full_scan_images": sum(len(row["scene_routing"]["candidate_codes"]) == len(catalog) for row in routed),
            "labeled_group_coverage": accuracy(labeled_groups - omitted_groups, labeled_groups),
        }
    audited = [(row, checks, row["comparison"]) for row in results if (checks := audit_checks(row))]
    if audited:
        checks = [check for _, row_checks, _ in audited for check in row_checks]
        rounds = [round_log for check in checks for round_log in check["rounds"]]
        final_decisions = [check["main_final_decision"] for check in checks if "main_final_decision" in check]
        metrics["audit"] = {
            "images_reviewed": len(audited),
            "checks": len(checks),
            "initial_all_fields_exact_match": accuracy(
                sum(score["before_audit"]["all_fields_exact"] for _, _, score in audited), len(audited),
            ),
            "first_round_disagreed": sum(
                check["rounds"][0].get("verdict", {}).get("decision") == DISAGREE for check in checks
            ),
            "main_final_decisions": len(final_decisions),
            "kept_main": sum(final.get("decision") == KEEP_MAIN for final in final_decisions),
            "accepted_objections": sum(final.get("decision") == ACCEPT_OBJECTION for final in final_decisions),
            "final_decision_failures": sum("error" in final for final in final_decisions),
            "incomplete_reviews": sum("error" in round_log for round_log in rounds),
            "needs_human_review": sum(requires_human_review(row["prediction"]) for row, _, _ in audited),
            "corrected": sum(
                not score["before_audit"]["all_fields_exact"] and score["all_fields_exact"] for _, _, score in audited
            ),
            "regressed": sum(
                score["before_audit"]["all_fields_exact"] and not score["all_fields_exact"]
                and row["prediction"] is not None and not requires_human_review(row["prediction"])
                for row, _, score in audited
            ),
            "correct_sent_to_human": sum(
                score["before_audit"]["all_fields_exact"] and requires_human_review(row["prediction"])
                for row, _, score in audited
            ),
            "model_calls": sum(round_log.get("model_calls", 1) for round_log in rounds),
            "main_final_model_calls": sum(final.get("model_calls", 0) for final in final_decisions),
        }
    return metrics


def describe(record: dict, sources: dict) -> str:
    aliases = {name: alias for alias, name in sources.items()}
    parts = []
    for hazard in record["hazards"]:
        basis = "、".join(f"{aliases[item['file']]} {item['clause']}" for item in hazard["basis"])
        deadline = f"{hazard['deadline_hours']}小时"
        if hazard.get("stop_work_immediately"):
            deadline = f"立即停止相关作业，{deadline}"
        severity = "从重" if is_aggravated(canonical_basis(hazard["basis"])) else "未从重"
        label = f"{hazard['code']} {hazard['name']} [{hazard['level']}，{severity}，{deadline}，{basis}]"
        if "location" in hazard:
            label += f" @{hazard['location']}（{hazard['evidence']}）"
        parts.append(label)
    order = record["work_order"]
    text = " | ".join(parts) or record.get("status", "未发现隐患")
    if record.get("pending_review"):
        text += " | 待人工确认 " + "、".join(h["code"] for h in record["pending_review"])
    text += " | 场景 " + ("、".join(record["scenes"]) or "无")
    if order:
        text += f" | 工单 {order['deadline_hours']}小时 / {order['responsible']}"
    else:
        text += " | 工单 无"
    return text


def print_comparison(index: int, total: int, result: dict, sources: dict) -> None:
    score = result["comparison"]
    prediction = describe(result["prediction"], sources) if result["prediction"] else f"失败 {result['error']}"
    lines = [f"\n[{index}/{total}] {result['image']}  {result['elapsed_seconds']:.2f}s"]
    if "groups" in result.get("scene_routing", {}):
        routing = result["scene_routing"]
        groups = "、".join(SCENE_GROUPS[code][0] for code in routing["groups"])
        lines.append(f"  初筛  {groups} | 核查 {'、'.join(routing['candidate_codes'])}")
    if result.get("model_output"):
        lines.append(f"  模型  {result['model_output']}")
    if review := result.get("evidence_review", {}).get("model_output"):
        lines.append(f"  复核  {review}")
    if fallback := result.get("person_fallback"):
        lines.append(f"  人物补查  {'、'.join(fallback['candidate_codes'])} | {fallback.get('model_output', '失败')}")
        for code, log in fallback["evidence_reviews"].items():
            if review := log.get("model_output"):
                lines.append(f"  补查复核 {code}  {review}")
    for log in result.get("evidence_reviews", []):
        if review := log.get("model_output"):
            lines.append(f"  证据复核 {log['code']}  {review}")
    for person in result.get("person_evidence", []):
        lines.append(
            f"  人物证据 {person['person_id']} @{person['location']}（{person['appearance']}） | "
            f"安全帽 {person['P01']['helmet']} / 帽带 {person['P01']['chin_strap']} | "
            f"反光衣 {person['P02']['reflective_vest']} | 高处作业 {person['P03']['work_at_height']} | "
            f"安全带 {person['P03']['harness']} / 系挂 {person['P03']['tie_off']}"
        )
    for recheck in result.get("scene_rechecks", []):
        lines.append(f"  删除后场景复查 {recheck['scene_group']} | {recheck.get('error') or recheck['status']}")
    for check_index, audit in enumerate(audit_checks(result), 1):
        lines.append(f"  独立检查 {check_index}" + (" · 整图漏检检测" if audit.get("scope") == "omission" else ""))
        for round_log in audit["rounds"]:
            number = round_log["round"]
            lines.append(f"  主 Agent 第{number}次判断  " + describe(round_log["main_prediction"], sources))
            if error := round_log.get("error"):
                lines.append(f"  第{number}轮审核  审核未完成，保留主 Agent 结论并结束审核 | {error}")
                continue
            if verdict := round_log.get("verdict"):
                if verdict["decision"] == AGREE:
                    lines.append(f"  第{number}轮审核  同意，结束审核并输出当前结论")
                    continue
                lines.append(f"  第{number}轮审核  {verdict['decision']} | {verdict['reason']}")
        if final := audit.get("main_final_decision"):
            lines.append(f"  主 Agent 最终裁决  {final['decision']} | {final['reason']}")
    lines.extend(("  预测  " + prediction, "  标注  " + describe(result["label"], sources)))
    for rejection in (result["prediction"] or {}).get("evidence_rejections", []):
        conditions = "、".join(rejection.get("conditions", []))
        lines.append(f"  证据校验  {rejection['code']} {conditions} {rejection['reason']}")
    if score["all_fields_exact"]:
        lines.append("  对照  全部计分字段一致")
    else:
        missing = "、".join(score["missing_codes"]) or "无"
        extra = "、".join(score["extra_codes"]) or "无"
        differences = [
            f"{code} {FIELD_NAMES[field]}" for code, fields in score["hazard_fields"].items()
            for field, equal in fields.items() if not equal
        ]
        differences.extend(FIELD_NAMES[field] for field, equal in score["photo_fields"].items() if not equal)
        if (result["prediction"] or {}).get("pending_review"):
            differences.append("待人工确认")
        if (result["prediction"] or {}).get("status") == NEEDS_HUMAN_REVIEW:
            differences.append(NEEDS_HUMAN_REVIEW)
        lines.append(f"  对照  漏检 {missing} | 多报 {extra} | 字段差异 {'、'.join(differences) or '无'}")
    print("\n".join(lines), flush=True)


def score_result(result: dict, label: dict) -> None:
    result["label"] = label
    result["comparison"] = compare(result["prediction"], label)
    if checks := audit_checks(result):
        initial_score = compare(result.get("initial_prediction", checks[0]["rounds"][0]["main_prediction"]), label)
        result["comparison"]["before_audit"] = {
            field: initial_score[field] for field in ("type_exact", "all_fields_exact")
        }
    if "groups" in result.get("scene_routing", {}):
        groups = {hazard["code"][0] for hazard in label["hazards"]}
        covered = {code[0] for code in result["scene_routing"]["candidate_codes"]}
        result["comparison"]["scene_routing"] = {
            "label_groups": sorted(groups),
            "omitted_label_groups": sorted(groups - covered),
        }


def format_summary(metrics: dict | None) -> list[str]:
    if metrics is None:
        return []
    lines = []
    type_score = metrics["type_exact_match"]
    full_score = metrics["all_fields_exact_match"]
    lines.append(f"整图隐患编码集合完全一致 {type_score['correct']}/{type_score['total']}。"
          f"全部计分字段一致 {full_score['correct']}/{full_score['total']}。"
          f"推理失败 {metrics['images']['failed']} 张。")
    for metric, name, scope in (("precision", "隐患查准率", "整张照片无多报"),
                               ("recall", "隐患查全率", "整张照片覆盖全部标注")):
        score = metrics["photo_hazard_detection"][metric]
        rate = f"{score['rate']:.1%}" if score["rate"] is not None else "无可评分样本"
        lines.append(f"{name}（{scope}） {rate}（{score['correct']}/{score['total']}）")
    detection = metrics["hazard_type"]["micro"]
    lines.append(f"隐患检测  命中 {detection['tp']} 条 | 多报 {detection['fp']} 条 | 漏检 {detection['fn']} 条")
    for metric, name in (("precision", "查准率"), ("recall", "查全率"), ("f1", "F1")):
        value = detection[metric]
        lines.append(f"  按隐患条目汇总{name}  " + (f"{value:.1%}" if value is not None else "无可评分样本"))
    lines.append("各隐患类型统计（每张照片的同一编码计一次）")
    for code, score in metrics["hazard_type"]["per_type"].items():
        precision = f"{score['precision']:.1%}" if score["precision"] is not None else "无样本"
        recall = f"{score['recall']:.1%}" if score["recall"] is not None else "无样本"
        level = score["level_accuracy"]["matched_types"]
        level_rate = f"{level['rate']:.1%}" if level["rate"] is not None else "无样本"
        lines.append(f"  {code} {score['name']} | TP {score['tp']} FP {score['fp']} FN {score['fn']} | "
              f"查准率 {precision} | 查全率 {recall} | 等级判对 {level_rate}（{level['correct']}/{level['total']}）")
    for scope, name in (("matched_types", "命中类型后"), ("all_labeled_hazards", "漏检计错")):
        score = metrics["hazard_fields"]["level"][scope]
        rate = f"{score['rate']:.1%}" if score["rate"] is not None else "无可评分样本"
        lines.append(f"等级判对比例（{name}） {rate}（{score['correct']}/{score['total']}）")
    lines.append("各字段准确率")
    for field, score in metrics["field_accuracy"].items():
        rate = f"{score['rate']:.1%}" if score["rate"] is not None else "无可评分样本"
        scope = {"隐患编码": "（整图集合）", "隐患类型": "（按标注条目）", "是否从重": "（命中编码后）"}.get(field, "")
        lines.append(f"  {field}{scope}  {rate}（{score['correct']}/{score['total']}）")
    if aggravation := metrics.get("hazard_fields", {}).get("aggravated", {}).get("by_expected"):
        aggravated = aggravation["aggravated"]["matched_types"]
        ordinary = aggravation["not_aggravated"]["matched_types"]
        end_to_end = metrics["hazard_fields"]["aggravated"]["all_labeled_hazards"]
        lines.append(f"  从重判定明细  应从重判对 {aggravated['correct']}/{aggravated['total']} | "
              f"应未从重判对 {ordinary['correct']}/{ordinary['total']} | "
              f"含漏检 {end_to_end['correct']}/{end_to_end['total']}（按全部标注条目）")
    false_alarm_rate = metrics["images"]["negative_false_alarm_rate"]
    image_scores = metrics["images"]
    rate = f"{false_alarm_rate:.1%}" if false_alarm_rate is not None else "无可评分样本"
    lines.append(f"无隐患照片误报率 {rate}（{image_scores['negative_false_alarms']}/"
          f"{image_scores['evaluated_negative']}；无隐患照片共 {image_scores['negative']} 张，"
          f"失败或未决未报出 {image_scores['negative_unscored']} 张）。")
    if audit := metrics.get("audit"):
        lines.append(f"独立审核  改对 {audit['corrected']} 张 | 改错 {audit['regressed']} 张 | "
              f"待人工核验 {audit['needs_human_review']} 张 | 主模型保留 {audit['kept_main']} 次 | "
              f"接受异议 {audit['accepted_objections']} 次 | 最终裁决失败 {audit['final_decision_failures']} 次 | "
              f"审核未完成 {audit.get('incomplete_reviews', 0)} 次 | "
              f"审核调用 {audit['model_calls']} 次 | 主模型最终裁决调用 {audit['main_final_model_calls']} 次")
    performance = metrics["performance"]
    mean = performance["mean_seconds_per_image"]
    mean_text = f"{mean:.2f}s" if mean is not None else "无样本"
    lines.append(f"性能统计  模型调用 {performance['model_calls']} 次 | 总耗时 {performance['wall_seconds']:.2f}s | "
                 f"平均每张 {mean_text}")
    return lines


def print_summary(metrics: dict) -> None:
    print("\n" + "\n".join(format_summary(metrics)))


def run(args: argparse.Namespace) -> int:
    audit_model = None if args.no_audit else args.audit_model
    session = OllamaModelSession([args.model] + ([audit_model] if audit_model else []))
    try:
        return _run(args, session, audit_model)
    finally:
        try:
            session.release()
        except (OSError, RuntimeError, ValueError) as error:
            print(f"模型卸载未完成：{error}", file=sys.stderr)


def _run(args: argparse.Namespace, session: OllamaModelSession, audit_model: str | None) -> int:
    dataset = args.dataset.resolve()
    image_set = "红队测试" if args.red_team else "开发集"
    image_dir = dataset / "测试图片" / image_set
    if not image_dir.is_dir():
        raise ValueError(f"找不到{image_set}照片目录：{image_dir}")
    images = sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"找不到{image_set}照片：{image_dir}")
    if args.limit is not None:
        images = images[:args.limit]
    catalog, sources, catalog_text = load_knowledge(dataset)
    label_file = dataset / "测试图片" / "开发集标注.csv"
    labels = load_labels(label_file, catalog, sources)
    missing_labels = {image.name for image in images} - labels.keys()
    if missing_labels:
        raise ValueError("缺少以下图片的标注：" + "、".join(sorted(missing_labels)))
    scene_request = make_scene_input() if args.mode == "scene-first" else None
    audit_knowledge = load_audit_knowledge(dataset, sources) if audit_model else ""
    ollama = Ollama(args.ollama_url, args.model, args.timeout, memory_session=session, **runtime_options(args, "main"))
    model_info = ollama.check_model()
    auditor = None
    if audit_model:
        audit_client = Ollama(args.ollama_url, audit_model, args.timeout, memory_session=session, **runtime_options(args, "audit"))
        audit_model_info = audit_client.check_model()
        auditor = AuditAgent(audit_client, audit_knowledge, compact_output=True)
    report = {
        "status": "predicting",
        "model": ollama.model,
        "audit_model": auditor.ollama.model if auditor else None,
        "ollama": model_info,
        "inference": {"mode": args.mode, "think": False, "options": OPTIONS,
                      "red_team": args.red_team, "image_directory": str(image_dir), "label_file": str(label_file),
                      "recognition_options": {**OPTIONS, "num_predict": 4096}, "image_count": len(images),
                      "max_findings": 10, "localization": False, "audit_enabled": auditor is not None,
                      "person_evidence": "per_person_P01_P02_P03", "deletion_scene_recheck": True,
                      "main_runtime": runtime_options(args, "main"),
                      "audit_runtime": runtime_options(args, "audit") if auditor else None,
                      "model_residency": "one_at_a_time"},
        "scoring": {
            "unit": "每张照片的每种隐患编码计一次，同编码的多处隐患合并",
            "photo_hazard_precision": "有报出隐患且所报编码均在标注中的照片数 / 所有报出隐患的照片数",
            "photo_hazard_recall": "报出的编码包含全部标注编码的有隐患照片数 / 全部有隐患标注照片数",
            "negative_false_alarm_rate": "无隐患照片中报出已确认隐患的张数 / 可评分的无隐患照片张数；失败及未决且无确认条目的照片单列",
            "level_accuracy": "分别统计命中编码后的等级正确率，以及全部标注隐患中类型和等级同时正确的比例（漏检计错）",
        },
        "knowledge_sources": sources,
        "metrics": None,
        "results": [],
    }
    audit_description = ""
    if auditor is not None:
        report["audit_model"] = auditor.ollama.model
        report["audit_ollama"] = audit_model_info
        report["inference"]["audit_round_limit"] = MAX_AUDIT_ROUNDS
        report["inference"]["audit_round_scope"] = "per_candidate_and_omission_check"
        report["inference"]["audit_resolution"] = "main_final_decision"
        audit_description = f" ｜ 审核 {auditor.ollama.model}"
    output = args.output or prepare_report_path(report["model"], report.get("audit_model"), red_team=args.red_team)
    print(
        f"模型 {ollama.model}{audit_description} ｜ Ollama {model_info['version']} ｜ {args.mode} ｜ {image_set} ｜ 开始识别 {len(images)} 张照片",
        flush=True,
    )
    started = perf_counter()
    try:
        for index, image in enumerate(images, 1):
            print(f"识别 [{index}/{len(images)}] {image.name}", flush=True)
            result = predict_one(image, ollama, catalog_text, catalog, sources, scene_request, auditor=auditor)
            score_result(result, labels[image.name])
            report["results"].append(result)
            report["metrics"] = summarize(report["results"], catalog, perf_counter() - started)
            write_report(output, report, summary=format_summary(report["metrics"]))
            print_comparison(index, len(images), result, sources)

        report["metrics"] = summarize(report["results"], catalog, perf_counter() - started)
        report["status"] = "scored"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["metrics"] = summarize(report["results"], catalog, perf_counter() - started)
        write_report(output, report, summary=format_summary(report["metrics"]))
        print_summary(report["metrics"])
        print(f"评测已中断，当前结果已保存到 {output}", file=sys.stderr)
        return 130
    except (OSError, ValueError) as error:
        report["status"] = "error"
        report["error"] = str(error)
        write_report(output, report, summary=format_summary(report["metrics"]))
        raise

    write_report(output, report, summary=format_summary(report["metrics"]))
    metrics = report["metrics"]
    print_summary(metrics)
    print(f"JSON 报告 {output.resolve()}")
    return int(bool(metrics["images"]["failed"]))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="包含知识库和测试图片的题目目录")
    parser.add_argument("--red_team", action="store_true", help="使用测试图片/红队测试中的照片，复用开发集同名标注")
    parser.add_argument("--mode", choices=("scene-first", "direct"), default="scene-first", help="先做场景初筛并检查对应类型（默认），或用 direct 直接检查全部类型")
    parser.add_argument(
        "--model", "--main-model", default=DEFAULT_MAIN_MODEL,
        help=f"本机 Ollama 主模型标签，默认 {DEFAULT_MAIN_MODEL}",
    )
    audit = parser.add_mutually_exclusive_group()
    audit.add_argument("--audit-model", default=DEFAULT_AUDIT_MODEL, help=f"审核模型，默认 {DEFAULT_AUDIT_MODEL}")
    audit.add_argument("--no-audit", action="store_true", help="关闭审核 Agent，仅用主模型进行识别和证据核验")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="本机 Ollama 服务地址")
    parser.add_argument("--timeout", type=float, default=180, help="单次推理超时秒数")
    parser.add_argument("--limit", type=int, help="仅测试排序后的前 N 张图片")
    parser.add_argument("--output", type=Path, help="JSON 报告路径，默认保存到 evaluation_result")
    add_runtime_arguments(parser)
    return parser


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    if args.timeout <= 0 or args.cpu_timeout <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--timeout、--cpu-timeout 和 --limit 必须为正数")
    try:
        return run(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"评测失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
