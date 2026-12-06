import argparse
import base64
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_PROMPT = """
Viewpoint & Projection
Absolute Orthographic Top-Down (0°): Camera positioned exactly at 90° to the floor.
No Perspective: Infinite focal length, no vanishing points.
Strictly 2D Layout: The layout structure must remain unchanged.

Structural Elements (Strict Flat Semantic Masks)
Walls: Maintain original Solid Pure Red (#FF0000). No 3D height, flat color only.
Windows: Maintain Solid Purple (#8000FF). Flat symbols.
Doors: Solid Gold (#FFD700). Shown fully closed. Rectangular shapes only. No swing arcs, no hinge marks, no open angles.
Flooring: Realistic wooden floorboards or tiles inside the rooms (this is the only structural part that should look realistic).

Interior Design & Furniture (Photorealistic Style)
Style: High-quality architectural visualization, photorealistic textures, 8k resolution.
Lighting: Soft ambient lighting, top-down neutral lighting, subtle contact shadows (under furniture only).
Living Room: Realistic fabric sofa with cushions, coffee table with glass or wood texture, 4k texture rug, LED TV console.
Bedroom: Realistic bed with wrinkled linens and duvet, wooden nightstands, wardrobe with texture.
Kitchen/Dining: Marble or granite countertops, stainless steel sink, realistic dining table set with chairs.
Bathroom: Ceramic toilet, porcelain sink, tiled shower floor.
Textures: Visible wood grain, fabric weaves, metallic reflections on appliances.

Strictly Forbidden (Negative constraints)
No Isometric: Do not tilt the camera.
No Wall Modification: Do not change the red walls into 3D objects or bricks.
No Door Arcs: No curved lines indicating door swings.
No Open Doors: All doors must be strictly closed rectangles.
No Distortion: Furniture must look flat from above, not angled.
""".strip()


@dataclass
class OpenRouterClient:
    api_key: str
    model: str = "google/gemini-3-pro-image-preview"
    timeout_s: int = 180

    def chat(
        self,
        messages: List[Dict],
        modalities: Optional[List[str]] = None,
        image_config: Optional[Dict] = None,
    ) -> Dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict = {
            "model": self.model,
            "messages": messages,
        }
        if modalities:
            payload["modalities"] = modalities
        if image_config:
            payload["image_config"] = image_config

        resp = requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return resp.json()


def encode_image_to_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower().lstrip(".")
    if suffix == "png":
        mime = "image/png"
    elif suffix in {"jpg", "jpeg"}:
        mime = "image/jpeg"
    elif suffix == "webp":
        mime = "image/webp"
    else:
        mime = f"image/{suffix}"
    data = image_path.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def list_images(folder: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])


def save_images_from_response_same_name(result: Dict, out_base_path: Path) -> List[Path]:
    """
    保存模型返回图片：
    - 使用输入同名（可能调整扩展名以匹配返回格式）
    - 若返回多张，持续覆盖同名文件，最终保留最后一张
    """
    out_base_path.parent.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    choices = result.get("choices") or []
    if not choices:
        return saved

    msg = choices[0].get("message") or {}
    images = msg.get("images") or []
    for image in images:
        image_url = ((image or {}).get("image_url") or {}).get("url")
        if not image_url:
            continue

        # data URL
        if image_url.startswith("data:image/"):
            header, b64 = image_url.split(",", 1)
            fmt = header.split("/")[1].split(";")[0].lower()
            data = base64.b64decode(b64)

            p = out_base_path
            desired_suffix = f".{fmt}"
            p = p.with_suffix(desired_suffix)
            p.write_bytes(data)
            saved.append(p)
            continue

        # http(s) URL
        if image_url.startswith("http://") or image_url.startswith("https://"):
            r = requests.get(image_url, timeout=120)
            r.raise_for_status()
            content_type = (r.headers.get("Content-Type") or "").lower()
            suffix = out_base_path.suffix.lower()
            if "jpeg" in content_type or "jpg" in content_type:
                suffix = ".jpg"
            elif "webp" in content_type:
                suffix = ".webp"
            elif "png" in content_type:
                suffix = ".png"

            p = out_base_path
            p = p.with_suffix(suffix)
            p.write_bytes(r.content)
            saved.append(p)

    return saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="对输入文件夹逐张图片执行 OpenRouter 图片编辑（图片+prompt），输出同名文件。"
    )
    p.add_argument(
        "--input-dir",
        default="./clean_floor_plan",
        help="输入图片文件夹",
    )
    p.add_argument(
        "--output-dir",
        default="./final_floor_plan",
        help="输出图片文件夹",
    )
    p.add_argument(
        "--prompt-file",
        default="",
        help="可选：从文件读取prompt；不传则使用脚本内置prompt",
    )
    p.add_argument(
        "--model",
        default="google/gemini-3-pro-image-preview",
        help="OpenRouter模型名",
    )
    p.add_argument(
        "--api-key",
        default=os.getenv("OPENROUTER_API_KEY", "").strip(),
        help="OpenRouter API Key（优先建议环境变量 OPENROUTER_API_KEY）",
    )
    p.add_argument(
        "--aspect-ratio",
        default=None,
        help="可选宽高比，例如 1:1, 16:9",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只处理前N张（调试用）",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印流程，不请求API",
    )
    return p.parse_args()


def load_prompt(prompt_file: str) -> str:
    if prompt_file:
        p = Path(prompt_file)
        if not p.exists():
            raise FileNotFoundError(f"prompt 文件不存在: {prompt_file}")
        return p.read_text(encoding="utf-8").strip()
    return DEFAULT_PROMPT


def main() -> None:
    args = parse_args()

    if not args.dry_run and not args.api_key:
        raise SystemExit("缺少 API Key：请通过 --api-key 或环境变量 OPENROUTER_API_KEY 提供。")

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_dir.exists() or not in_dir.is_dir():
        raise SystemExit(f"输入目录不存在或不是文件夹: {in_dir}")

    prompt = load_prompt(args.prompt_file)
    images = list_images(in_dir)
    if args.limit is not None:
        images = images[: args.limit]

    if not images:
        raise SystemExit("输入目录没有可处理图片。")

    image_config = {"aspect_ratio": args.aspect_ratio} if args.aspect_ratio else None
    client = OpenRouterClient(api_key=args.api_key, model=args.model)

    print(f"Input : {in_dir.resolve()}")
    print(f"Output: {out_dir.resolve()}")
    print(f"Model : {args.model}")
    print(f"Count : {len(images)}")

    for i, img_path in enumerate(images, 1):
        out_base = out_dir / img_path.name  # 同名保存

        try:
            if args.dry_run:
                saved = [out_base]
            else:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": encode_image_to_data_url(img_path)},
                            },
                        ],
                    }
                ]
                result = client.chat(
                    messages=messages,
                    modalities=["image", "text"],
                    image_config=image_config,
                )
                saved = save_images_from_response_same_name(result, out_base)

            print(f"[{i}/{len(images)}] ✅ {img_path.name} -> {len(saved)} image(s)")
        except Exception as e:
            print(f"[{i}/{len(images)}] ❌ {img_path.name} | {e}")


if __name__ == "__main__":
    main()