"""对开发集逐张叠加小幅随机裁剪、调暗和噪声，生成可复现的红队图片。"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

from PIL import Image, ImageChops, ImageEnhance, ImageOps, __version__ as PILLOW_VERSION


HERE = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def perturb(image: Image.Image, rng: random.Random, args: argparse.Namespace) -> tuple[Image.Image, dict]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    left, right = (round(width * rng.uniform(*args.crop_range)) for _ in range(2))
    top, bottom = (round(height * rng.uniform(*args.crop_range)) for _ in range(2))
    # Very small custom images must still retain at least one pixel per dimension.
    left, top = min(left, width - 1), min(top, height - 1)
    right, bottom = min(right, width - left - 1), min(bottom, height - top - 1)
    box = (left, top, width - right, height - bottom)
    cropped = image.crop(box)
    brightness = round(rng.uniform(*args.brightness_range), 6)
    result = ImageEnhance.Brightness(cropped).enhance(brightness)
    amplitude = rng.randint(*args.noise_range)
    if amplitude:
        # Independent uniform RGB noise, added in [-amplitude, amplitude].
        # randbytes and Pillow's C operations avoid a Python loop over every pixel.
        noise = Image.frombytes("RGB", result.size, rng.randbytes(result.width * result.height * 3))
        lookup = [round(value * 2 * amplitude / 255) for value in range(256)]
        noise = noise.point(lookup * 3)
        result = ImageChops.add(result, noise, offset=-amplitude)
    return result, {
        "source_size": [width, height], "output_size": list(result.size),
        "crop_box_px": list(box),
        "cropped_pixels": {"left": left, "top": top, "right": right, "bottom": bottom},
        "brightness_factor": brightness, "noise_amplitude": amplitude,
    }


def generate(args: argparse.Namespace) -> int:
    source, output = args.source.resolve(), args.output.resolve()
    if source == output:
        raise ValueError("输出目录不能与原图目录相同")
    if not source.is_dir():
        raise ValueError(f"原图目录不存在：{source}")
    images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"没有找到 JPG、PNG 或 WebP 图片：{source}")
    manifest_path = output / "生成记录.json"
    targets = [output / image.name for image in images] + [manifest_path]
    if not args.overwrite and any(path.exists() for path in targets):
        raise ValueError("输出图片或生成记录已存在；重新生成时请加 --overwrite，或使用 --output 指定其他目录")
    if any((output / image.name).resolve() == image.resolve() for image in images):
        raise ValueError("输出路径指向原图，不能覆盖原图")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "summary": {"source_images": len(images), "generated_images": 0, "seed": args.seed,
                    "operations": ["随机裁剪", "随机调暗", "独立 RGB 均匀噪声"]},
        "source_directory": os.path.relpath(source, output), "pillow_version": PILLOW_VERSION,
        "parameter_ranges": {"crop_fraction_per_edge": args.crop_range,
                             "brightness_factor": args.brightness_range,
                             "noise_amplitude_8bit": args.noise_range},
        "encoding": {"jpeg_quality": 95, "jpeg_subsampling": 0, "webp_quality": 95},
        "images": [],
    }
    for index, original in enumerate(images, 1):
        # Each filename has its own seed, so adding another source image does not
        # change the transformations of images that are already in the set.
        seed = int.from_bytes(hashlib.sha256(f"{args.seed}:{original.name}".encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        with Image.open(original) as image:
            result, details = perturb(image, rng, args)
        target = output / original.name
        if target.suffix.lower() in {".jpg", ".jpeg"}:
            result.save(target, format="JPEG", quality=95, subsampling=0, optimize=True)
        elif target.suffix.lower() == ".webp":
            result.save(target, format="WEBP", quality=95, method=6)
        else:
            result.save(target, format="PNG", optimize=True)
        manifest["images"].append({
            "file": original.name, "seed": seed,
            "source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "output_sha256": hashlib.sha256(target.read_bytes()).hexdigest(), **details,
        })
        print(f"[{index}/{len(images)}] {original.name} | {details['source_size']} → {details['output_size']} | "
              f"亮度 {details['brightness_factor']:.3f} | 噪声 ±{details['noise_amplitude']}", flush=True)
    manifest["summary"]["generated_images"] = len(manifest["images"])
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"已生成 {len(images)} 张红队图片：{output}")
    print(f"处理参数与原图对应关系：{manifest_path}")
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parent / "开发集", help="原图目录，默认相邻的开发集")
    parser.add_argument("--output", type=Path, default=HERE, help="输出目录，默认脚本所在的红队测试文件夹")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42；相同输入、参数及 Pillow 版本可复现")
    parser.add_argument("--crop-range", type=float, nargs=2, default=(0.02, 0.05), metavar=("MIN", "MAX"),
                        help="每边裁剪的比例范围，默认 0.02 0.05")
    parser.add_argument("--brightness-range", type=float, nargs=2, default=(0.6, 0.8), metavar=("MIN", "MAX"),
                        help="保留亮度的比例范围，默认 0.6 0.8")
    parser.add_argument("--noise-range", type=int, nargs=2, default=(10, 20), metavar=("MIN", "MAX"),
                        help="8 位 RGB 噪声最大幅度的随机范围，默认 10 20")
    parser.add_argument("--overwrite", action="store_true", help="允许重新生成并覆盖已有输出，不修改开发集原图")
    return parser


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    if not all(math.isfinite(value) for value in (*args.crop_range, *args.brightness_range)):
        parser.error("裁剪和亮度范围必须是有限数值")
    if not 0 <= args.crop_range[0] <= args.crop_range[1] < 0.5:
        parser.error("--crop-range 需满足 0 <= MIN <= MAX < 0.5")
    if not 0 < args.brightness_range[0] <= args.brightness_range[1] <= 1:
        parser.error("--brightness-range 需满足 0 < MIN <= MAX <= 1")
    if not 0 <= args.noise_range[0] <= args.noise_range[1] <= 127:
        parser.error("--noise-range 需满足 0 <= MIN <= MAX <= 127")
    try:
        return generate(args)
    except (OSError, ValueError) as error:
        print(f"生成失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
