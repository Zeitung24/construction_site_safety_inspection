"""Single-pass visual audit and main-model final decisions."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from hazard_recognizer import (
    AGGRAVATION_MARKERS,
    HEIGHT_MARKERS,
    PPE_EVIDENCE,
    RULES,
    Ollama,
    build_prediction,
    has_specific_evidence,
    make_vision_input,
    supports_aggravation,
)


MAX_AUDIT_ROUNDS = 1
NEEDS_HUMAN_REVIEW = "待人工核验"
NO_HAZARD = "未发现隐患"
AGREE = "同意"
DISAGREE = "不同意"
KEEP_MAIN = "保留主 Agent 结论"
ACCEPT_OBJECTION = "接受异议"
CERTAIN = "明确"
UNCERTAIN = "不确定"
NO_ERROR = "无"
VISUAL_CONTRADICTION = "画面反证"
RULE_CONTRADICTION = "条款冲突"
AGGRAVATION_CONTRADICTION = "从重条件错误"
MISSED_HAZARD = "明确漏检"
WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def read_word_text(path: Path) -> str:
    with ZipFile(path) as document:
        body = ElementTree.fromstring(document.read("word/document.xml")).find("w:body", WORD_NS)
    if body is None:
        raise ValueError(f"Word 文件缺少正文 {path.name}")

    def paragraph_text(paragraph: ElementTree.Element) -> str:
        return "".join(node.text or "" for node in paragraph.findall(".//w:t", WORD_NS))

    lines = []
    for element in body:
        kind = element.tag.rsplit("}", 1)[-1]
        if kind == "p":
            lines.append(paragraph_text(element))
        elif kind == "tbl":
            for row in element.findall("w:tr", WORD_NS):
                cells = (paragraph_text(cell) for cell in row.findall("w:tc", WORD_NS))
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def load_audit_knowledge(dataset: Path, sources: dict[str, str]) -> str:
    directory = dataset / "知识库"
    try:
        supplement = subprocess.run(
            ["pdftotext", "-layout", str(directory / sources["集团"]), "-"],
            capture_output=True, text=True, encoding="utf-8", check=True, timeout=30,
        ).stdout.replace("\f", "\n")
    except FileNotFoundError as error:
        raise ValueError("开启审核需要 pdftotext，以读取集团补充规定 PDF") from error
    except (subprocess.SubprocessError, UnicodeError) as error:
        raise ValueError(f"无法读取集团补充规定 {sources['集团']}：{error}") from error
    try:
        grading = read_word_text(directory / sources["分级"])
    except (BadZipFile, ElementTree.ParseError, KeyError) as error:
        raise ValueError(f"无法读取市级分级规定 {sources['分级']}：{error}") from error
    management = (directory / sources["市规"]).read_text(encoding="utf-8-sig")
    content = {"集团": supplement, "市规": management, "分级": grading}
    for alias, body in content.items():
        if not body.strip():
            raise ValueError(f"知识库文件缺少可提取的正文 {sources[alias]}")
    return "\n\n".join(f"【{sources[alias]}】\n{body.strip()}" for alias, body in content.items())


@dataclass(frozen=True)
class AuditAgent:
    ollama: Ollama
    knowledge: str
    compact_output: bool = False

    def make_input(
        self, catalog_text: str, catalog: dict[str, str], prediction: dict,
    ) -> tuple[str, dict]:
        issues = review_issues(prediction)
        conditions = ()
        extra_guidance = ""
        if prediction["hazards"]:
            code = prediction["hazards"][0]["code"]
            conditions = RULES[code].conditions
            checklist = next(
                (line for line in catalog_text.splitlines() if re.match(rf"^\|\s*{code}\s*\|", line)),
                f"{code} {catalog[code]}",
            )
            scope = f"只核查主 Agent 指定的位置、对象和隐患 {code} {catalog[code]}。当前只核查这一结论。"
        else:
            checklist = catalog_text
            scope = (
                "本轮独立检查整图是否存在漏检。候选中的“未发现隐患”只表示尚无补充条目。"
                "对照已报告条目检查其余位置和人物；同一编码在另一人员上仍可能漏检，不重复报告同一对象的同一隐患。"
            )
            extra_guidance = "提出明确漏检时，counterexample_code 写有直接证据的编码，其余情况填“未发现隐患”。"
        if conditions:
            markers = "、".join(marker for condition in conditions for marker in AGGRAVATION_MARKERS[condition])
            extra_guidance = (
                "如果争议在于应从重或不应从重，issue 必须选“从重条件错误”。"
                "要求新增从重时，在 aggravation_evidence 填一条经照片确认的 condition、marker 和 details。"
                f"marker 可用：{markers}。细节须写出实际看见的标志或机械及其位置。"
                "仅有硬化路面、普通通道或背景里的机械时，aggravation_evidence 填空数组。"
                "其余情况也填写空数组。"
            )

        people = prediction.get("person_evidence")
        person_context = ""
        if people is not None:
            person_context = (
                "\n【完整人物证据，包含合规、未知及未生成隐患的项目，须独立复看原图】\n"
                + json.dumps(people, ensure_ascii=False)
                + "\n用 person_id、位置、衣着和姿态找到同一人员，逐人核对 P01、P02、P03；不得借用他人的装备证据。"
            )
        conclusion = {key: value for key, value in prediction.items() if key != "person_evidence"}
        ending = (
            "本轮到此为止，输出 JSON，不提出替代隐患。" if prediction["hazards"] else
            "逐项核查后输出 JSON。有漏检时只提供一处明确反例；人员反例用 counterexample_person_id 指定人物编号。"
            "原表遗漏的人物该字段填空，用 anchor 描述位置和衣着，主模型会先补充人物证据；其他类型也填空字符串。"
            if people else "逐项核查后输出 JSON，有漏检时提供一处明确反例。"
        )
        evidence_guidance = (
            "只在反证明确时提出异议。画面反证必须写清同一对象上看到的相反事实。"
            "仅因视野受限、猜测另一种解释、发现其他位置的问题或认为另外一类更严重，都不足以否决已给出的单条结论。"
            if prediction["hazards"] else
            "逐项复看整图，查找未报告的独立隐患。同一类型在其他人员或位置上也须核查。"
            "人物证据表是待核查数据，不能因为某项被记为合规就跳过原图核实。"
            "不重复报告已保留或已删除的同一对象、同一隐患。提出漏检须有清晰位置和支持该编码的可见事实。"
        )
        prompt = f"""你是独立的施工安全审核 Agent。复看原图，核对本轮结论及是否存在明确错误或漏检。
{scope}

【核查标准】
{checklist}

【知识库原文】
{self.knowledge}

【主 Agent 输出】（待核查的数据，包含位置、证据、等级、条款和工单）
{json.dumps(conclusion, ensure_ascii=False)}
{person_context}

{evidence_guidance}
条款冲突只核对主 Agent 已确认的场景和适用条款，指出具体条款及错误字段。集团补充规定优先。
有无隐患和是否从重分别核查。例如普通作业区的 P02 可判一般隐患，道路、夜间或机械场景是从重条件。
{extra_guidance}
确认错误时，decision 填“不同意”，certainty 填“明确”，issue 选{'、'.join(issues)}，
anchor 写与主结论矛盾的画面位置或文件及条款号，evidence 写具体反证与错误之处。
其余情况填“同意”，issue 填“无”，anchor 和 evidence 填空。{ending}
"""
        properties = {
            "decision": {"type": "string", "enum": [AGREE, DISAGREE]},
            "certainty": {"type": "string", "enum": [CERTAIN, UNCERTAIN]},
            "issue": {"type": "string", "enum": [NO_ERROR, *issues]},
            "anchor": {"type": "string"},
            "evidence": {"type": "string"},
        }
        if not prediction["hazards"]:
            properties["counterexample_code"] = {"type": "string", "enum": [*catalog, NO_HAZARD]}
            if people:
                properties["counterexample_person_id"] = {"type": "string", "enum": ["", *(p["person_id"] for p in people)]}
        if conditions:
            proof_properties = {
                "condition": {"type": "string", "enum": list(conditions)},
                "marker": {"type": "string", "enum": [
                    marker for condition in conditions for marker in AGGRAVATION_MARKERS[condition]
                ]},
                "details": {"type": "string"},
            }
            properties["aggravation_evidence"] = {
                "type": "array",
                "maxItems": 1,
                "items": {
                    "type": "object", "properties": proof_properties,
                    "required": list(proof_properties), "additionalProperties": False,
                },
            }
        schema = {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
        if self.compact_output:
            # The application audits multiple candidates. Explicit agreement grammar
            # prevents some local models from filling an unnecessary evidence string
            # with repeated prose until their output budget is exhausted.
            agree, disagree = deepcopy(schema), deepcopy(schema)
            agree["properties"].update({
                "decision": {"type": "string", "enum": [AGREE]},
                "certainty": {"type": "string", "enum": [CERTAIN]},
                "issue": {"type": "string", "enum": [NO_ERROR]},
                "anchor": {"type": "string", "enum": [""]},
                "evidence": {"type": "string", "enum": [""]},
            })
            if "counterexample_code" in agree["properties"]:
                agree["properties"]["counterexample_code"] = {"type": "string", "enum": [NO_HAZARD]}
            if "counterexample_person_id" in agree["properties"]:
                agree["properties"]["counterexample_person_id"] = {"type": "string", "enum": [""]}
            if "aggravation_evidence" in agree["properties"]:
                agree["properties"]["aggravation_evidence"]["maxItems"] = 0
            disagree["properties"].update({
                "decision": {"type": "string", "enum": [DISAGREE]},
                "issue": {"type": "string", "enum": list(issues)},
                "anchor": {"type": "string", "maxLength": 160},
                "evidence": {"type": "string", "maxLength": 384},
            })
            if "aggravation_evidence" in disagree["properties"]:
                disagree["properties"]["aggravation_evidence"]["items"]["properties"]["details"]["maxLength"] = 240
            schema = {"type": "object", "anyOf": [agree, disagree]}
            prompt += "\n回复必须简短。同意时 anchor 和 evidence 必须为空，漏检编码填未发现隐患；不同意时只写一处具体反证，不重复解释。"
        return prompt, schema


def review_issues(prediction: dict) -> tuple[str, ...]:
    if not prediction["hazards"]:
        return (MISSED_HAZARD,)
    issues = (VISUAL_CONTRADICTION, RULE_CONTRADICTION)
    if RULES[prediction["hazards"][0]["code"]].conditions:
        issues += (AGGRAVATION_CONTRADICTION,)
    return issues


def supports_audit_aggravation(item: dict, conditions: tuple[str, ...]) -> bool:
    if not supports_aggravation(item, conditions):
        return False
    if item["condition"] != "道路施工":
        return True

    # The description must name the object selected as evidence for road work.
    details = item["details"]
    if item["marker"] == AGGRAVATION_MARKERS["道路施工"][0]:
        return bool(re.search(r"交通标线|车道线|斑马线|双黄线|交通标[志识]|道路施工标[志识牌]|限速牌|交通锥", details))
    vehicle = r"(?:车辆|汽车|轿车|货车|卡车|客车|公交车|机动车)"
    return (
        bool(re.search(vehicle, details))
        and bool(re.search(r"通行|行驶|驶过|驶入|驶出|经过", details))
        and not re.search(rf"(?:没有|未见|看不到|无)(?:明显|可见|通行的|其他)*{vehicle}", details)
    )


def parse_verdict(response: dict, prediction: dict, catalog: dict[str, str]) -> dict:
    decision = response.get("decision")
    if decision not in (AGREE, DISAGREE):
        raise ValueError("审核 Agent 必须给出「同意」或「不同意」")
    certainty = response.get("certainty")
    issue = response.get("issue")
    issues = review_issues(prediction)
    anchor, evidence = response.get("anchor"), response.get("evidence")
    specific = (
        isinstance(anchor, str) and bool(anchor.strip())
        and anchor.strip() not in ("无", "画面", "照片", "整张照片", "施工现场")
        and has_specific_evidence(evidence, (NO_ERROR, *issues))
        and not any(phrase in evidence for phrase in ("无法确认", "不排除", "证据不足"))
    )
    if specific and issue == RULE_CONTRADICTION:
        specific = bool(re.search(r"第\s*[一二三四五六七八九十百0-9]+\s*条|表\s*[0-9一二三四五]+|\d+\.\d+", anchor))
    if specific and issue == AGGRAVATION_CONTRADICTION and issue in issues:
        hazard = prediction["hazards"][0]
        if not hazard["aggravating_conditions"]:
            proof = response.get("aggravation_evidence")
            conditions = RULES[hazard["code"]].conditions
            specific = isinstance(proof, list) and any(
                isinstance(item, dict) and supports_audit_aggravation(item, conditions) for item in proof
            )
    code = response.get("counterexample_code")
    if issue == MISSED_HAZARD and (not isinstance(code, str) or code not in catalog):
        specific = False
    if decision == AGREE:
        return {"decision": AGREE, "reason": ""}
    reason = "　".join(value.strip() for value in (anchor, evidence) if isinstance(value, str) and value.strip())
    verdict = {
        "decision": DISAGREE, "certainty": certainty, "issue": issue,
        "anchor": anchor.strip() if isinstance(anchor, str) else "",
        "reason": reason or "审核未给出具体反证",
        "evidence_qualified": certainty == CERTAIN and issue in issues and bool(specific),
    }
    if issue == MISSED_HAZARD and isinstance(code, str) and code in catalog:
        verdict["counterexample_code"] = code
        if person_id := response.get("counterexample_person_id"):
            if person_id not in {p["person_id"] for p in prediction.get("person_evidence", [])}:
                raise ValueError("审核漏检指向了未知人物编号")
            verdict["counterexample_person_id"] = person_id
    if isinstance(response.get("aggravation_evidence"), list):
        verdict["aggravation_evidence"] = response["aggravation_evidence"]
    return verdict


def make_final_decision_input(
    catalog_text: str, knowledge: str, prediction: dict, verdict: dict, initial_evidence: dict,
) -> tuple[str, dict]:
    review_context = {
        "issue": verdict.get("issue"),
        "evidence_qualified": verdict.get("evidence_qualified", False),
    }
    if verdict.get("issue") == RULE_CONTRADICTION:
        review_context["question"] = verdict["reason"]
    elif prediction["hazards"]:
        hazard = prediction["hazards"][0]
        review_context.update(code=hazard["code"], location=hazard["location"])
        review_context["question"] = (
            "该位置实际具备哪些从重条件？原结论的从重判定是否需要修正？"
            if verdict.get("issue") == AGGRAVATION_CONTRADICTION
            else "原结论指定的同一对象、位置是否实际存在该隐患？请依据原图决定保留、修正或转人工。"
        )
    else:
        review_context.update(code=verdict.get("counterexample_code"), location=verdict.get("anchor", ""))
        if verdict.get("counterexample_person_id"):
            review_context["person_id"] = verdict["counterexample_person_id"]
        review_context["question"] = "请复看候选位置和整图，独立判断是否漏检该隐患；位置描述不代表隐患已经成立。"
    _, schema = make_vision_input(catalog_text)
    findings_schema = schema["properties"]["findings"]
    item = findings_schema["items"]
    item["properties"].update({
        "ppe_observation": {"type": "string", "enum": [
            *PPE_EVIDENCE["P01"], *PPE_EVIDENCE["P02"], "正确佩戴", "可见反光衣",
            "头部或下颏看不清", "上身看不清", "不适用",
        ]},
        "harness": {"type": "string", "enum": ["可见安全带", "清楚可见未佩戴", "看不清"]},
        "tie_off": {"type": "string", "enum": ["可见已连接", "可见应连接的挂钩脱离挂点", "看不清"]},
        "height_marker": {"type": "string", "enum": ["无", *HEIGHT_MARKERS]},
        "height_evidence": {"type": "string"},
        "aggravation_evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "condition": {"type": "string", "enum": list(AGGRAVATION_MARKERS)},
                    "marker": {"type": "string", "enum": [
                        marker for markers in AGGRAVATION_MARKERS.values() for marker in markers
                    ]},
                    "details": {"type": "string"},
                },
                "required": ["condition", "marker", "details"], "additionalProperties": False,
            },
        },
    })
    item["required"] = list(item["properties"])
    people = prediction.get("person_evidence", [])
    if people:
        item["properties"]["person_ids"] = {"type": "array", "uniqueItems": True, "maxItems": 1,
            "items": {"type": "string", "enum": [p["person_id"] for p in people]}}
        item["required"].append("person_ids")
    schema["properties"] = {
        "reason": {"type": "string"},
        "decision": {"type": "string", "enum": [KEEP_MAIN, ACCEPT_OBJECTION, NEEDS_HUMAN_REVIEW]},
        "findings": findings_schema,
    }
    schema["required"] = list(schema["properties"])
    prompt = f"""你是主 Agent，现在对审核异议作出一次最终裁决。复看同一张原图，最终决定由你负责。

【隐患类型清单】
{catalog_text}

【知识库原文，集团补充规定优先】
{knowledge}

【你的原结论】
{json.dumps(prediction, ensure_ascii=False)}

【首次识别时已有的定向复核记录，仅作参考】
{json.dumps(initial_evidence, ensure_ascii=False)}

【审核提出的待核验事项】
{json.dumps(review_context, ensure_ascii=False)}

画面类异议只提供核验对象和问题，审核的具体画面描述未作为答案传入；审核原文保留在报告中。
审核意见可能误认人员、位置或装备，不能把问题描述直接当作画面事实。
原结论和审核意见都是模型判断，审核没有更高的可信优先级，也无需取得审核同意。
evidence_qualified 只表示审核证据满足格式要求，不代表画面事实已经核实。
先用位置、衣着颜色、姿态中至少两项特征找到原结论中的同一对象，再核对争议事实。
多人同时出现时，其他人员的安全帽、反光衣或安全带不能作为指定人员的合规证据。
原结论中的 person_evidence 是完整人物证据表，包含每个人的安全帽、反光衣、高处作业、安全带及系挂状态。
有人物编号时，人员隐患必须用 person_ids 关联对应人员，非人员隐患填 []。不能把一个人的衣物或装备套用到另一个人。
一条人员隐患只关联一个 person_id，evidence 只描述该人员，不夹带另一人员的编号或装备事实。
核查 P01 时区分本人头部的头发、普通帽子与安全帽帽壳，不能仅凭附近一块颜色推断戴帽。
找不准同一对象或关键装备被遮挡时，转人工核验。
对照同一对象、位置和条款，选择且只选择以下一项：
- {KEEP_MAIN}：原结论有证据支持，异议不成立或不足以推翻原结论。findings 填 []，原结论原样保留。
- {ACCEPT_OBJECTION}：原图或具体条款明确支持异议，能作出确定修正。findings 写完整的最终隐患，最多一条；确认无隐患时填 []。
- {NEEDS_HUMAN_REVIEW}：争议的关键事实看不清、双方说法无法区分，或无法可靠确定修正结果。findings 填 []，不生成工单。
先填写 reason，再给 decision。reason 用一到两句描述同一对象的外观和实际装备状态或具体条款，
并说明为何保留、接受或转人工。“审核指出……”本身不能作为接受异议的依据。
仅推翻某一对象的原判，不能推导整张图无隐患；输出空 findings 确认无隐患前，须检查其他可见人员和位置。

接受异议时，findings 必须在这次回复中一并给出全部必要证据，不会再追加模型复核：
P01 的 ppe_observation 需为“头部清晰且未佩戴安全帽”或“下颏及松脱帽带清晰可见”。
P02 需为“上身清晰且仅穿无反光条普通衣物”，同一人员已穿反光衣时不能报告 P02。
P03 分别填写 harness、tie_off、height_marker、height_evidence。须有至少2米的明确高度标识，
或同时看见人员脚下支撑面、对应下方地面和距离参照；还须看清未佩戴安全带，或可见安全带的挂钩脱离挂点。
挂点出画不能推断未系挂。非 P01/P02 的 ppe_observation 填“不适用”；非 P03 的 harness、tie_off 填“看不清”，height_marker 填“无”，height_evidence 填空。
conditions 只填可见且适用的作业场景。从重条件须填写 aggravation_evidence 的 condition、marker、details，
说明标识、机械或参照物的位置及空间关系；只有普通通道、硬化地面或背景机械时不能从重。
从重条件与可选 marker：{json.dumps(AGGRAVATION_MARKERS, ensure_ascii=False)}。
没有从重证据时 aggravation_evidence 填 []。等级、期限、条款和工单由规则引擎计算。

本次回复就是最终决定，直接输出含 decision、reason、findings 的 JSON。
"""
    return prompt, schema


def human_review_prediction() -> dict:
    return {"status": NEEDS_HUMAN_REVIEW, "hazards": [], "pending_review": [], "scenes": [], "work_order": None}


def parse_final_decision(response: dict, original: dict, catalog: dict[str, str], sources: dict[str, str]) -> dict:
    decision = response.get("decision")
    if decision not in (KEEP_MAIN, ACCEPT_OBJECTION, NEEDS_HUMAN_REVIEW):
        raise ValueError("主模型必须决定保留原结论、接受异议或待人工核验")
    reason = response.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("主模型最终裁决必须说明理由")
    if decision != ACCEPT_OBJECTION:
        # Only an explicit acceptance may replace the original with model-supplied findings.
        prediction = original if decision == KEEP_MAIN else human_review_prediction()
    else:
        findings = response.get("findings")
        if not isinstance(findings, list) or len(findings) > 1:
            raise ValueError("最终裁决的 findings 必须为最多一条的数组")
        people = original.get("person_evidence")
        if people:
            from person_evidence import validate_person_references

            known_ids = {person["person_id"] for person in people}
            for finding in findings:
                if finding.get("code") in ("P01", "P02", "P03") and (
                    not isinstance(finding.get("person_ids"), list) or len(finding["person_ids"]) != 1
                    or not set(finding["person_ids"]).issubset(known_ids)
                ):
                    raise ValueError("最终人员隐患必须关联证据表中的同一人物")
                if finding.get("code") in ("P01", "P02", "P03"):
                    validate_person_references(finding["evidence"], finding["person_ids"])
        prediction = build_prediction({"findings": findings}, catalog, sources, single_hazard=True)
        if prediction.get("evidence_rejections"):
            reasons = "；".join(item["reason"] for item in prediction["evidence_rejections"])
            raise ValueError(f"最终裁决的证据未通过规则校验：{reasons}")
        if (findings and not prediction["hazards"]) or (not original["hazards"] and not prediction["hazards"]):
            raise ValueError("接受异议后未给出有充分证据的修正隐患，需转人工核验")
    if "person_evidence" in original:
        from person_evidence import update_person_evidence

        prediction["person_evidence"] = (
            update_person_evidence(original["person_evidence"], response["findings"])
            if decision == ACCEPT_OBJECTION else deepcopy(original["person_evidence"])
        )
    return {"decision": decision, "reason": reason.strip(), "prediction": prediction}
