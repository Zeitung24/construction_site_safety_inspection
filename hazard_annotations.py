"""Validate model regions and draw reproducible red frames on unchanged photos."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


COORDINATE_SPACE = "normalized_1000"
ANNOTATION_FIELDS = ("bounding_boxes", "annotation_status", "annotation_reason", "annotated_image")


def hazard_identity(hazard: dict) -> tuple:
    return tuple(hazard.get(field, "") for field in ("code", "location", "evidence"))


def validate_boxes(boxes: object) -> list[list[int]]:
    if not isinstance(boxes, list) or len(boxes) > 1:
        raise ValueError("一条隐患只能对应一个红框，请重新定位")
    checked = []
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int or not 0 <= v <= 1000 for v in box):
            raise ValueError("红框坐标必须是 0 至 1000 的四个整数")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("红框右下坐标必须大于左上坐标")
        if box not in checked:
            checked.append(list(box))
    return checked


def make_localization_input(hazards: list[dict]) -> tuple[str, dict]:
    items = [{"hazard_id": f"H{i + 1}", "code": h["code"], "name": h.get("name", h["code"]),
              "location": h["location"], "evidence": h["evidence"], "status": h.get("status", "已发现")}
             for i, h in enumerate(hazards)]
    prompt = f"""你是本次识别的主 Agent。审核和最终裁决已经结束，现在只为下列最终保留的隐患定位红框。
不要新增、删除、重判隐患，也不要把已经否决的候选重新输出。待人工确认的条目只定位疑似区域，不表示已经确认。
复看传入的完整照片，逐条找到与 code、位置和证据描述一致的可见区域。
坐标格式是 [xmin, ymin, xmax, ymax]，左上角为原点，横轴向右、纵轴向下。
所有坐标归一化为 0～1000：左上角为 [0,0]，右下角为 [1000,1000]。
按完整照片的真实宽、高分别计算，不能把像素坐标直接填入，也不要先裁剪、旋转或假设照片为正方形。
必须一条隐患对应一个红框，每个 hazard_id 的 boxes 最多包含一个矩形。禁止为同一条隐患分别框衣袖、躯干、腿部或多个局部。
P01 框对应人员的头部/帽带。P02 必须用一个框完整覆盖同一人员的上身躯干：从左右肩到腰部，包含胸腹及两侧轮廓，
不能只框一边衣袖、半侧衣服，更不能框裤子或腿。安全帽不是 P02 的定位目标。
P03 用一个框覆盖对应人员及相关系挂位置。其他类型用一个框覆盖描述中的主要隐患区域。
条目包含多个位置时，选择与位置和证据最吻合、最清晰的一个对象，不新增其他框。不要用整张照片代替定位。
无法可靠定位时 boxes 填 []，reason 简要说明；有可靠框时 reason 留空。每个 hazard_id 恰好输出一次。
只输出 regions 数组的 JSON 对象，不输出过程解释。

【最终隐患条目】
{json.dumps(items, ensure_ascii=False)}
"""
    properties = {
        "hazard_id": {"type": "string", "enum": [item["hazard_id"] for item in items]},
        "boxes": {"type": "array", "maxItems": 1, "items": {
            "type": "array", "minItems": 4, "maxItems": 4,
            "items": {"type": "integer", "minimum": 0, "maximum": 1000},
        }},
        "reason": {"type": "string", "maxLength": 160},
    }
    schema = {"type": "object", "properties": {"regions": {
        "type": "array", "maxItems": len(items), "items": {
            "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False,
        },
    }}, "required": ["regions"], "additionalProperties": False}
    return prompt, schema


def apply_localization(hazards: list[dict], response: dict) -> list[dict]:
    if not isinstance(response.get("regions"), list):
        raise ValueError("定位结果缺少 regions 数组")
    entries = {}
    allowed = {f"H{i + 1}" for i in range(len(hazards))}
    for region in response["regions"]:
        if not isinstance(region, dict) or not isinstance(region.get("hazard_id"), str) or region["hazard_id"] not in allowed:
            raise ValueError("定位结果引用了不属于最终隐患的条目")
        identifier = region["hazard_id"]
        if identifier in entries:
            raise ValueError("定位结果重复引用同一隐患")
        entries[identifier] = region
    localized = deepcopy(hazards)
    for i, hazard in enumerate(localized):
        for field in ANNOTATION_FIELDS:
            hazard.pop(field, None)
        entry = entries.get(f"H{i + 1}", {})
        try:
            boxes = validate_boxes(entry.get("boxes", []))
            hazard.update(bounding_boxes=boxes, annotation_status="located" if boxes else "unavailable",
                          annotation_reason="" if boxes else str(entry.get("reason") or "主 Agent 未能可靠定位该隐患区域")[:300])
        except ValueError as error:
            hazard.update(bounding_boxes=[], annotation_status="unavailable", annotation_reason=str(error))
    return localized


def render_annotations(image_path: Path, hazards: list[dict], directory: Path) -> str | None:
    """Populate each hazard's image filename; return a combined overview filename."""
    from PIL import Image, ImageDraw, ImageFont

    regions = []
    for i, hazard in enumerate(hazards):
        hazard.pop("annotated_image", None)
        try:
            boxes = validate_boxes(hazard.get("bounding_boxes", []))
        except ValueError as error:
            boxes = []
            hazard.update(bounding_boxes=[], annotation_status="unavailable", annotation_reason=str(error))
        if boxes and hazard.get("annotation_status") == "located":
            regions.append((i, hazard, boxes))
    if not regions:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    source_digest = hashlib.sha256(image_path.read_bytes()).hexdigest()[:16]
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    width, height = original.size
    stroke = max(2, round(min(width, height) / 160))
    font = ImageFont.load_default(size=max(13, min(30, round(min(width, height) / 40))))

    def render(selected: list[tuple]) -> str:
        spec = ["single_box_v2", [(i, h["code"], boxes) for i, h, boxes in selected]]
        digest = hashlib.sha256(json.dumps(spec, separators=(",", ":")).encode()).hexdigest()[:20]
        filename = f"{source_digest}-{digest}.png"
        path = directory / filename
        if path.is_file():
            return filename
        canvas = original.copy()
        draw = ImageDraw.Draw(canvas)
        red = (230, 35, 35)
        for i, hazard, boxes in selected:
            for box in boxes:
                x1 = min(width - 1, round(box[0] * (width - 1) / 1000))
                y1 = min(height - 1, round(box[1] * (height - 1) / 1000))
                x2 = min(width - 1, round(box[2] * (width - 1) / 1000))
                y2 = min(height - 1, round(box[3] * (height - 1) / 1000))
                draw.rectangle((x1, y1, x2, y2), outline=red, width=stroke)
                label = f"{i + 1}.{hazard['code']}"
                _, top, right, bottom = draw.textbbox((0, 0), label, font=font)
                label_width, label_height = right + 8, bottom - top + 6
                left = max(0, min(x1, width - label_width))
                label_y = y1 - label_height if y1 >= label_height else min(height - label_height, y2 + stroke)
                label_y = max(0, label_y)
                draw.rectangle((left, label_y, left + label_width, label_y + label_height), fill=red)
                draw.text((left + 4, label_y + 3 - top), label, font=font, fill="white")
        # A content-addressed name lets retries reuse images without changing the original.
        with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as temporary_file:
            temporary = Path(temporary_file.name)
        try:
            canvas.save(temporary, format="PNG")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return filename

    for item in regions:
        item[1]["annotated_image"] = render([item])
    return render(regions)
