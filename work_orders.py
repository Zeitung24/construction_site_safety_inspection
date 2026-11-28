"""Application work orders: authoritative rules, actual deadlines and Word files."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

from hazard_annotations import ANNOTATION_FIELDS, hazard_identity
from hazard_recognizer import PEOPLE_CODES, RULES, SCENES, apply_rules


STATES = ("待确认", "待整改", "待复核", "已闭环")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("时间必须包含时区")
    return parsed


def display_time(value: str | None, zone: str = "Europe/Luxembourg") -> str:
    return parse_time(value).astimezone(ZoneInfo(zone)).strftime("%Y-%m-%d %H:%M") if value else "下发时确定"


def refresh_deadlines(order: dict, *, issued_at: str | None = None, at: str | None = None) -> dict:
    """Do not start notice-based clocks until the officer actually issues the order."""
    order = deepcopy(order)
    current = at or now_iso()
    if issued_at:
        order["issued_at"] = issued_at
    due, previews = [], []
    for hazard in order["hazards"]:
        start = order["discovered_at"] if hazard["deadline_start"] == "发现隐患" else order.get("issued_at")
        hazard["due_at"] = (parse_time(start) + timedelta(hours=hazard["deadline_hours"])).isoformat() if start else None
        preview_start = start or current
        previews.append((parse_time(preview_start) + timedelta(hours=hazard["deadline_hours"])).isoformat())
        if hazard["due_at"]:
            due.append(hazard["due_at"])
    preferred = order.get("preferred_due_at")
    if preferred:
        parse_time(preferred)
        due.append(preferred)
        previews.append(preferred)
    order["due_at"] = min(due, key=parse_time) if due else None
    order["preview_due_at"] = min(previews, key=parse_time) if previews else None
    order["deadline_hours"] = min((h["deadline_hours"] for h in order["hazards"]), default=None)
    order["stop_work_immediately"] = any(h["stop_work_immediately"] for h in order["hazards"])
    order["responsible"] = (
        "班组长" if order["hazards"] and all(h["code"] in PEOPLE_CODES for h in order["hazards"]) else "项目负责人"
    )
    return order


def make_work_order(prediction: dict, number: str, discovered_at: str) -> dict | None:
    hazards = deepcopy(prediction.get("hazards", []))
    pending = prediction.get("pending_review", [])
    for finding in pending:
        hazards.append({**apply_rules(finding, finding["name"], prediction["sources"]), "needs_manual_review": True})
    manual = bool(prediction.get("requires_manual_review") or pending)
    if not hazards and not manual:
        return None
    return refresh_deadlines({
        "number": number, "title": "施工现场隐患整改工单", "status": "待确认", "hazards": hazards,
        "discovered_at": discovered_at, "issued_at": None, "confirmed_by": None,
        "responsible_person": "", "notes": "", "preferred_due_at": None,
        "requires_manual_review": manual, "manually_verified": False,
        "basis": prediction.get("work_order", {}).get("basis", []) if prediction.get("work_order") else [],
        "annotated_image": prediction.get("annotated_image"), "annotation_status": prediction.get("annotation_status", "unavailable"),
    })


def edit_work_order(order: dict, changes: dict, catalog: dict, sources: dict) -> dict:
    if order["status"] != "待确认":
        raise ValueError("已下发的工单不能修改，请通过处理流程记录后续情况")
    items = changes.get("hazards")
    if not isinstance(items, list) or len(items) > 20:
        raise ValueError("隐患必须为数组，且不能超过 20 条")
    hazards = []
    for item in items:
        if not isinstance(item, dict) or item.get("code") not in catalog:
            raise ValueError("隐患类型必须来自知识库清单")
        fields = {}
        for field, label, limit in (("location", "位置", 600), ("evidence", "隐患现状", 2000), ("remediation", "整改要求", 3000)):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise ValueError(f"{label}不能为空，且不能超过 {limit} 字")
            fields[field] = value.strip()
        conditions = item.get("conditions", [])
        if not isinstance(conditions, list) or any(not isinstance(c, str) or c not in SCENES for c in conditions):
            raise ValueError("从重场景必须来自知识库")
        relevant = sorted(set(conditions).intersection(RULES[item["code"]].conditions))
        hazard = apply_rules({"code": item["code"], "status": "已发现", "location": fields["location"],
                              "evidence": fields["evidence"], "conditions": relevant}, catalog[item["code"]], sources)
        # Human edits can be more specific, but must retain the required immediate stop.
        remediation = fields["remediation"]
        if hazard["stop_work_immediately"] and "立即停止相关作业" not in remediation:
            remediation = "立即停止相关作业。" + remediation
        hazard["remediation"] = remediation
        original = next((h for h in order["hazards"] if hazard_identity(h) == hazard_identity(hazard)), None)
        if original:
            for field in ANNOTATION_FIELDS:
                if field in original:
                    hazard[field] = deepcopy(original[field])
        else:
            hazard.update(annotation_status="stale", annotation_reason="隐患类型、位置或证据已修改，请重新标注")
        hazards.append(hazard)
    updated = deepcopy(order)
    updated["hazards"] = hazards
    updated.pop("annotated_image", None)
    located = sum(h.get("annotation_status") == "located" and len(h.get("bounding_boxes", [])) == 1 for h in hazards)
    updated["annotation_status"] = "not_applicable" if not hazards else "completed" if located == len(hazards) else "partial" if located else "unavailable"
    for field, limit in (("title", 120), ("responsible_person", 120), ("notes", 4000)):
        value = changes.get(field, updated.get(field, ""))
        if not isinstance(value, str) or len(value) > limit or (field == "title" and not value.strip()):
            raise ValueError(f"{field} 格式无效或超出长度限制")
        updated[field] = value.strip()
    preferred = (changes.get("preferred_due_at") or None) if hazards else None
    if preferred is not None:
        if not isinstance(preferred, str):
            raise ValueError("截止时间格式无效")
        parse_time(preferred)
        if parse_time(preferred) < parse_time(updated["discovered_at"]):
            raise ValueError("指定截止时间不能早于隐患发现时间")
        prescribed = refresh_deadlines({**updated, "preferred_due_at": None})["preview_due_at"]
        if prescribed and parse_time(preferred) > parse_time(prescribed):
            raise ValueError("自定义截止时间不能晚于知识库要求的最早截止时间")
    updated["preferred_due_at"] = preferred
    return refresh_deadlines(updated)


def issue_work_order(order: dict, *, manually_verified: bool, at: str | None = None, confirmed_by: str = "officer") -> dict:
    if order["status"] != "待确认":
        raise ValueError("只有待确认工单可以确认下发")
    if not order["hazards"]:
        raise ValueError("请先补充并保存已核实的隐患内容")
    if order.get("requires_manual_review") and not manually_verified:
        raise ValueError("该识别结果待人工核实，请核对照片及条款并勾选确认")
    order = refresh_deadlines(order, issued_at=at or now_iso())
    if manually_verified:
        for hazard in order["hazards"]:
            hazard["status"] = "已发现"
            hazard.pop("needs_manual_review", None)
    order.update(status="待整改", confirmed_by=confirmed_by, manually_verified=manually_verified)
    return order


def export_word(order: dict, image_path: Path, zone: str, *, submission: dict | None = None) -> BytesIO:
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    document = Document()
    section = document.sections[0]
    section.top_margin = section.bottom_margin = Cm(1.8)
    normal = document.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    document.core_properties.title = order["title"]
    document.core_properties.subject = order["number"]
    document.add_heading("江川建工 · 安全管理", 2)
    document.add_heading(order["title"], 0)
    table = document.add_table(rows=0, cols=2)
    table.style = "Light Shading Accent 1"
    metadata = [
        ("工单编号", order["number"]), ("工单状态", order["status"]),
        ("隐患数量", f"{len(order['hazards'])} 条"),
        ("发现时间", display_time(order["discovered_at"], zone)),
        ("下发时间", display_time(order.get("issued_at"), zone) if order.get("issued_at") else "待安全员确认下发"),
        ("整改截止时间", display_time(order.get("due_at"), zone)),
        ("整改责任人", order["responsible"] + (f"（{order['responsible_person']}）" if order.get("responsible_person") else "")),
        ("确认人", order.get("confirmed_by") or "待安全员确认"),
    ]
    if order.get("preferred_due_at"):
        metadata.append(("指定的更早截止时间", display_time(order["preferred_due_at"], zone)))
    if order["status"] == "待确认" and not order.get("due_at") and order.get("preview_due_at"):
        metadata.append(("预计截止时间（按现在下发估算）", display_time(order["preview_due_at"], zone)))
    for label, value in metadata:
        row = table.add_row().cells
        row[0].text, row[1].text = label, value
    if order["status"] == "待确认":
        document.add_paragraph("待确认草稿：须经专职安全员确认后，方可转为待整改并下发。通知起算项目的截止时间在实际下发时确定。")
    if order.get("requires_manual_review") and not order.get("manually_verified"):
        document.add_paragraph("待人工确认：请核对照片、隐患及依据后确认。")
    if order["stop_work_immediately"]:
        run = document.add_paragraph().add_run("重大隐患：立即停止相关作业。")
        run.bold = True
        run.font.color.rgb = RGBColor.from_string("C23131")
    if submission and submission.get("description"):
        document.add_heading("用户补充说明", 1)
        document.add_paragraph(submission["description"])

    def add_photo(path: Path) -> None:
        if path.is_file():
            picture = document.add_picture(str(path), width=Cm(14))
            if picture.height > Cm(9):
                picture.width = int(picture.width * Cm(9) / picture.height)
                picture.height = Cm(9)

    def annotation_path(filename) -> Path | None:
        if isinstance(filename, str) and Path(filename).name == filename and filename.endswith(".png"):
            path = image_path.parent.parent / "annotations" / filename
            if path.is_file():
                return path
        return None

    document.add_heading(f"隐患信息（{len(order['hazards'])} 条）", 1)
    for index, hazard in enumerate(order["hazards"], 1):
        document.add_heading(f"{index}. {hazard['code']} · {hazard['name']}", 2)
        if (hazard.get("needs_manual_review") or hazard.get("status") == "待人工确认") and not order.get("manually_verified"):
            document.add_paragraph("核实状态：待人工确认")
        for label, value in (
            ("照片中的位置", hazard["location"]), ("隐患现状与证据", hazard["evidence"]),
            ("隐患等级", hazard["level"] + "隐患"),
            ("已核实的从重场景", "、".join(hazard.get("aggravating_conditions", [])) or "无"),
            ("依据条款", "；".join(f"{b['file']} {b['clause']}" for b in hazard["basis"])),
            ("具体整改要求", hazard["remediation"]),
            ("整改期限", f"自{hazard['deadline_start']}起 {hazard['deadline_hours']} 小时内"),
            ("本条截止时间", display_time(hazard.get("due_at"), zone)),
        ):
            document.add_paragraph(f"{label}：{value}")
        annotated = annotation_path(hazard.get("annotated_image"))
        if annotated:
            document.add_paragraph(f"隐患 {index} 红框位置图（{hazard['code']}）")
            add_photo(annotated)
        else:
            document.add_paragraph("红框位置图：" + (hazard.get("annotation_reason") or "尚未生成，可在工作台点击生成红框"))
    if not order["hazards"]:
        document.add_paragraph("待人工确认：尚无已核实的隐患条目，不能下发。")
    document.add_heading("隐患照片", 1)
    if submission and submission.get("original_name"):
        document.add_paragraph("原始照片文件名：" + submission["original_name"])

    overview = annotation_path(order.get("annotated_image"))
    if overview:
        document.add_paragraph("全部隐患红框总览（框号对应上述隐患条目）")
        add_photo(overview)
        document.add_paragraph("原始照片")
    add_photo(image_path)
    if order.get("notes"):
        document.add_heading("安全员备注", 1)
        document.add_paragraph(order["notes"])
    if order.get("completion_note"):
        document.add_heading("整改记录", 1)
        document.add_paragraph(order["completion_note"])
        document.add_paragraph("提交复核时间：" + display_time(order.get("completed_at"), zone))
        after_image = image_path.parent / order["after_photo"]
        add_photo(after_image)
    if order.get("review_note"):
        document.add_heading("安全员复核", 1)
        document.add_paragraph(order["review_note"])
        document.add_paragraph("复核时间：" + display_time(order.get("reviewed_at"), zone))
    document.add_paragraph("安全员签字：________________    整改责任人签字：________________")
    document.add_paragraph("复核结果：__________________    复核日期：______________________")
    footer = section.footer.paragraphs[0]
    footer.text = f"{order['number']}  ·  时区 {zone}  ·  "
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    output = BytesIO()
    document.save(output)
    output.seek(0)
    return output
