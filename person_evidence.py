"""Per-person observations shared by recognition, audits and final decisions."""

from copy import deepcopy
import json
import re

from hazard_recognizer import AGGRAVATION_MARKERS, HEIGHT_MARKERS, PEOPLE_CODES, WORK_SCENES


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _choice(*values):
    return {"type": "string", "enum": list(values)}


def person_schema():
    text = {"type": "string", "minLength": 1}
    return _object({
        "person_id": {"type": "string", "pattern": "^person_[1-9][0-9]*$"},
        "location": text,
        "appearance": text,
        "P01": _object({
            "helmet": _choice("已佩戴", "未佩戴", "看不清"),
            "chin_strap": _choice("已系紧", "松脱", "看不清", "不适用"),
            "evidence": text,
        }),
        "P02": _object({"upper_body_visibility": _choice("清晰可辨", "局部可见或模糊", "不可见"),
                         "reflective_vest": _choice("已穿着", "未穿着", "看不清"), "evidence": text}),
        "P03": _object({
            "work_at_height": _choice("是", "否", "看不清"),
            "height_marker": _choice("无", *HEIGHT_MARKERS),
            "height_evidence": text,
            "harness": _choice("可见安全带", "清楚可见未佩戴", "看不清", "不适用"),
            "harness_evidence": text,
            "tie_off": _choice("可见已连接", "可见应连接的挂钩脱离挂点", "看不清", "不适用"),
            "tie_off_evidence": text,
        }),
        "conditions": {"type": "array", "items": _choice(*WORK_SCENES)},
        "aggravation_evidence": {"type": "array", "items": _object({
            "condition": _choice(*WORK_SCENES),
            "marker": _choice(*(marker for scene in WORK_SCENES for marker in AGGRAVATION_MARKERS[scene])),
            "details": text,
        })},
    })


def make_person_input(previous=None):
    prompt = """复看完整施工照片，为每个可见人员分别记录 P01、P02、P03 的全部证据，再据此判断隐患。
按从左到右的顺序编号 person_1、person_2……；location 写具体位置，appearance 写衣着颜色及姿态等辨认特征。
appearance 只用于定位，不在其中混写装备是否合规的判断。每项证据只描述本人，不混写其他人物编号及其装备状态。
多人不能合并，不能用同伴的安全帽、反光衣或安全带作为此人的证据。只露出局部的人也单独记录。
每个人都必须填写以下三项，合规和看不清的项目也要记录，不能发现一项后停止检查：
P01：分别检查头顶和后脑勺是否有安全帽帽壳，以及帽带。看到裸露头发或头皮即可确认未戴帽；背对镜头仍能检查后脑勺，不要求看见面部。
只有检查帽带松脱时才需要看清下颏及松脱帽带。头部出画或遮挡时填看不清。
头部在阴影中难以辨认时，不能用“无帽型特征”代替裸露头部的证据。
P02：先记录 upper_body_visibility，再单独检查本人的胸前或背部。肩至腰的上身衣物清晰可辨且只有普通衣物、无反光条时填未穿着；
可见任意颜色反光衣时填已穿着；只露出袖口、局部衣服或躯干被遮挡时填看不清。
P03：独立检查是否在至少2米高处作业、是否佩戴安全带、是否已系挂，三者分别记录，不能相互推断。
高度须有明确可读标识，或同时看见脚下支撑面、下方地面及距离参照。仰拍或背景钢结构不是高度证据。
地面作业填否；高度依据不足填看不清。挂点出画时不能确认未系挂。高处作业不适用时安全带和系挂可填不适用。
每项 evidence 描述本人实际可见的事实；看不清时说明哪个部位被遮挡，不把未知写成缺失。
证据字符串不能只写字段名、evidence、看不清或不适用；地面作业也要写明脚下地面等依据，并说明为何安全带和系挂不适用。
conditions 只记录此人所在的道路施工、夜间施工、机械作业区等可见场景；aggravation_evidence 写相应标志及空间关系，无证据填 []。
只输出 person_evidence 数组的 JSON，不输出 findings。照片无人时数组为空。
"""
    if previous:
        prompt += "\n【先前人物编号，仅供定位，状态必须重新看原图核实】\n" + json.dumps(previous, ensure_ascii=False)
        prompt += "\n保留同一人员的 person_id，逐人重查全部三项；新发现人员使用尚未使用的编号。"
    return prompt, _object({"person_evidence": {"type": "array", "items": person_schema()}})


def _validate(value, schema, path):
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict) or set(value) != set(schema["required"]):
            raise ValueError(f"{path} 缺少完整的人物证据字段")
        for key, field in schema["properties"].items():
            _validate(value[key], field, f"{path}.{key}")
    elif kind == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path} 必须为数组")
        for item in value:
            _validate(item, schema["items"], path)
    elif kind == "string":
        if not isinstance(value, str) or (schema.get("minLength") and not value.strip()):
            raise ValueError(f"{path} 必须说明可见事实或无法判断的原因")
        if schema.get("minLength") and value.strip().lower() in {"evidence", "string", "text", "不适用", "看不清", "无", "n/a"}:
            raise ValueError(f"{path} 不能只填写占位符或状态，必须说明实际依据")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path} 返回了无效的观察状态")


def validate_person_references(evidence, person_ids):
    if set(re.findall(r"person_[1-9][0-9]*", evidence)) - set(person_ids):
        raise ValueError("一条人物证据混用了其他人员编号，需分别核实")


def parse_person_evidence(response, *, required=False, previous=None):
    people = response.get("person_evidence")
    _validate(people, {"type": "array", "items": person_schema()}, "person_evidence")
    if required and not people:
        raise ValueError("人员场景已入选，但主 Agent 未提供人物证据，不能视为未发现隐患")
    ids = [p["person_id"] for p in people]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"person_[1-9][0-9]*", key) for key in ids):
        raise ValueError("人物编号必须唯一且使用 person_1、person_2 等格式")
    if previous and not {p["person_id"] for p in previous}.issubset(ids):
        raise ValueError("场景复查遗漏了先前记录的人员，需人工核对")
    people = deepcopy(people)
    for person in people:
        for code in ("P01", "P02", "P03"):
            for key, value in person[code].items():
                if key.endswith("evidence"):
                    validate_person_references(value, [person["person_id"]])
        head, vest = person["P01"], person["P02"]
        if vest["reflective_vest"] == "未穿着" and vest["upper_body_visibility"] != "清晰可辨":
            vest["reflective_vest"] = "看不清"
            vest["evidence"] += "；上身可见范围不足，不能据此确认未穿反光衣。"
    return people


def person_findings(people):
    findings = []
    for person in people:
        common = {"location": f"{person['person_id']}：{person['location']}；{person['appearance']}",
                  "status": "已发现", "conditions": person["conditions"],
                  "aggravation_evidence": person["aggravation_evidence"], "person_ids": [person["person_id"]]}
        head, vest, height = (person[code] for code in ("P01", "P02", "P03"))
        if head["helmet"] == "未佩戴" or (head["helmet"] == "已佩戴" and head["chin_strap"] == "松脱"):
            findings.append({**common, "code": "P01", "evidence": head["evidence"],
                             "ppe_observation": "头部清晰且未佩戴安全帽" if head["helmet"] == "未佩戴" else "下颏及松脱帽带清晰可见"})
        if vest["reflective_vest"] == "未穿着":
            findings.append({**common, "code": "P02", "evidence": vest["evidence"],
                             "ppe_observation": "上身清晰且仅穿无反光条普通衣物"})
        if height["work_at_height"] == "是" and (
            height["harness"] == "清楚可见未佩戴"
            or (height["harness"] == "可见安全带" and height["tie_off"] == "可见应连接的挂钩脱离挂点")
        ):
            findings.append({**common, "code": "P03", "evidence": "；".join(height[key] for key in (
                "height_evidence", "harness_evidence", "tie_off_evidence")),
                **{key: height[key] for key in ("harness", "tie_off", "height_marker", "height_evidence")}})
    return findings


def attach_person_evidence(prediction, people):
    if people is not None:
        prediction["person_evidence"] = deepcopy(people)
    return prediction


def update_person_evidence(people, findings):
    updated = deepcopy(people)
    by_id = {person["person_id"]: person for person in updated}
    for finding in findings:
        if finding["code"] not in PEOPLE_CODES:
            continue
        for person_id in finding.get("person_ids", []):
            person = by_id[person_id]
            code = finding["code"]
            if code == "P01":
                bare_head = finding.get("ppe_observation") == "头部清晰且未佩戴安全帽"
                person["P01"].update(helmet="未佩戴" if bare_head else "已佩戴",
                                     chin_strap="不适用" if bare_head else "松脱", evidence=finding["evidence"])
            elif code == "P02":
                person["P02"].update(reflective_vest="未穿着", upper_body_visibility="清晰可辨", evidence=finding["evidence"])
            else:
                person["P03"].update(work_at_height="是", **{key: finding[key] for key in (
                    "height_marker", "height_evidence", "harness", "tie_off")},
                    harness_evidence=finding["evidence"], tie_off_evidence=finding["evidence"])
            person["conditions"] = list(finding["conditions"])
            person["aggravation_evidence"] = deepcopy(finding.get("aggravation_evidence", []))
    return updated


def finding_keys(finding):
    if finding["code"] in PEOPLE_CODES and finding.get("person_ids"):
        return {(finding["code"], person_id) for person_id in finding["person_ids"]}
    return {(finding["code"], finding["location"])}
