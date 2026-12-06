import argparse
import base64
import os
import re
from pathlib import Path
from typing import Tuple

import requests

DEFAULT_MODEL = "google/gemini-3-pro-image-preview"
DEFAULT_OUTPUT_DIR = "./floor_plan"
DEFAULT_NUM_IMAGES = 20
DEFAULT_ASPECT_RATIO = "16:9"
DEFAULT_TIMEOUT = 180
FILE_PREFIX = "floor_plan_"  # 按你的要求保留拼写

# prompt
FLOOR_PLAN_PROMPT = """
Task:
Generate a clean architectural floor plan design.

1. Viewpoint & Projection

Absolute Orthographic Top-Down (0°): Camera positioned exactly at 90° above the floor.

No Perspective: Infinite focal length, no vanishing points, no depth scaling.

Strictly Plan View: No isometric or axonometric views.

Purely 2D Representation: The image must read like a technical architectural floor plan drawing.

2. Color Coding & Elements (Strict Semantic Colors)

Use exact semantic colors for structural elements:

Walls: Filled with Solid Pure Red (#FF0000).

Uniform thickness

No visible height, side faces, bevels, or edges

Windows: Solid Purple (#8000FF)

Flat symbols only

No transparency, reflections, or glare

Doors: Solid Gold (#FFD700)

Fully closed position

No swing arcs, hinge marks, or opening indicators

Floors:

Flat, uniform enclosed regions

Clearly separated from walls and doors

3. Image Quality

Vector-style appearance

Crisp edges and sharp boundaries

Uniform line weights

Clean geometric shapes

Suitable for semantic segmentation or architectural editing.

4. Strictly Forbidden (Negative Constraints)

No Objects: No furniture, fixtures, appliances, rugs, or decorations.

No 3D Cues:

No shadows

No gradients

No wall elevation or vertical thickness

No perspective distortion
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate strict semantic floor-plan images via OpenRouter /chat/completions."
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("OPENROUTER_API_KEY", "").strip(),
        help="OpenRouter API Key. 默认读取环境变量 OPENROUTER_API_KEY",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"模型名，默认: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=DEFAULT_NUM_IMAGES,
        help=f"生成图片数量，默认: {DEFAULT_NUM_IMAGES}",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"输出目录，默认: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--aspect-ratio",
        type=str,
        default=DEFAULT_ASPECT_RATIO,
        help=f"图像宽高比，默认: {DEFAULT_ASPECT_RATIO}",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"请求超时秒数，默认: {DEFAULT_TIMEOUT}",
    )
    parser.add_argument(
        "--prompt-file",
        type=str,
        default="",
        help="可选：从文件读取 prompt（非空则覆盖内置 prompt）",
    )
    return parser.parse_args()


def load_prompt(prompt_file: str) -> str:
    if prompt_file:
        p = Path(prompt_file)
        if not p.exists():
            raise FileNotFoundError(f"prompt 文件不存在: {prompt_file}")
        return p.read_text(encoding="utf-8").strip()
    return FLOOR_PLAN_PROMPT


def get_next_index(output_dir: Path, prefix: str = FILE_PREFIX) -> int:

    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.(png|jpg|jpeg|webp)$", re.IGNORECASE)
    max_idx = 0

    if output_dir.exists():
        for f in output_dir.iterdir():
            if not f.is_file():
                continue
            m = pattern.match(f.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))

    return max_idx + 1


def build_payload(model: str, prompt: str, aspect_ratio: str) -> dict:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "modalities": ["image", "text"],
        "image_config": {
            "aspect_ratio": aspect_ratio
        }
    }


def request_image_url(
    api_key: str,
    model: str,
    prompt: str,
    aspect_ratio: str,
    timeout: int = 180
) -> str:
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = build_payload(model=model, prompt=prompt, aspect_ratio=aspect_ratio)

    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if response.status_code != 200:
        raise RuntimeError(f"请求失败 [{response.status_code}] {response.text}")

    result = response.json()

    if not result.get("choices"):
        raise RuntimeError(f"返回缺少 choices: {result}")

    message = result["choices"][0].get("message", {})
    images = message.get("images", [])
    if not images:
        raise RuntimeError(f"返回缺少 images: {result}")

    image_url = images[0].get("image_url", {}).get("url", "")
    if not image_url:
        raise RuntimeError(f"返回 image_url 为空: {result}")

    return image_url


def decode_data_url(image_url: str) -> Tuple[bytes, str]:

    header, base64_data = image_url.split(",", 1)
    ext = "png"
    if "/" in header and ";" in header:
        ext = header.split("/")[1].split(";")[0].strip().lower()
    image_bytes = base64.b64decode(base64_data)
    return image_bytes, ext


def save_image(image_url: str, output_without_ext: Path, timeout: int = 180) -> Path:

    if image_url.startswith("data:image/"):
        image_bytes, ext = decode_data_url(image_url)
        out_path = output_without_ext.with_suffix(f".{ext}")
        with open(out_path, "wb") as f:
            f.write(image_bytes)
        return out_path

    if image_url.startswith("http://") or image_url.startswith("https://"):
        r = requests.get(image_url, timeout=timeout)
        r.raise_for_status()

        content_type = r.headers.get("Content-Type", "").lower()
        ext = "png"
        if "jpeg" in content_type or "jpg" in content_type:
            ext = "jpg"
        elif "webp" in content_type:
            ext = "webp"

        out_path = output_without_ext.with_suffix(f".{ext}")
        with open(out_path, "wb") as f:
            f.write(r.content)
        return out_path

    raise RuntimeError(f"未知图片 URL 格式: {image_url[:100]}")


def main():
    args = parse_args()

    if not args.api_key:
        raise RuntimeError("未提供 OpenRouter API Key。请设置 OPENROUTER_API_KEY 或使用 --api-key。")
    if args.num_images <= 0:
        raise ValueError("--num-images 必须大于 0")

    prompt = load_prompt(args.prompt_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start_idx = get_next_index(output_dir, prefix=FILE_PREFIX)

    print("========== 生成配置 ==========")
    print(f"模型:        {args.model}")
    print(f"数量:        {args.num_images}")
    print(f"输出目录:    {output_dir.resolve()}")
    print(f"起始编号:    {start_idx:04d}")
    print(f"宽高比:      {args.aspect_ratio}")
    print("=============================")

    success_count = 0
    for i in range(args.num_images):
        idx = start_idx + i
        base_name = f"{FILE_PREFIX}{idx:04d}"
        output_without_ext = output_dir / base_name

        try:
            image_url = request_image_url(
                api_key=args.api_key,
                model=args.model,
                prompt=prompt,
                aspect_ratio=args.aspect_ratio,
                timeout=args.timeout
            )
            saved_path = save_image(image_url, output_without_ext, timeout=args.timeout)
            success_count += 1
            print(f"✅ [{i+1}/{args.num_images}] 已保存: {saved_path}")
        except Exception as e:
            print(f"❌ [{i+1}/{args.num_images}] 生成失败: {e}")

    print(f"\n完成：成功 {success_count}/{args.num_images} 张")


if __name__ == "__main__":
    main()