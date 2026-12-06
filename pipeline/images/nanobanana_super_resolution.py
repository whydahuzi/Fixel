import argparse
import base64
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_PROMPT = (
    "Strictly top-down orthographic plan view of a {category}. "
    "The object is completely isolated on a pure black background. "
    "Exact original source preservation, lossless upscaling, RAW quality. "
    "Maintain 100% fidelity to the original design and existing texture; "
    "no alteration, no re-interpretation, no new details. "
    "High-definition, 8k resolution, sharp focus, fixed 90-degree aerial angle, "
    "no perspective distortion."
)


@dataclass
class OpenRouterClient:
    api_key: str
    model: str = "google/gemini-3-pro-image-preview"
    timeout_s: int = 180

    def chat(self, messages: List[Dict], modalities: Optional[List[str]] = None, image_config: Optional[Dict] = None) -> Dict:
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

        resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        return resp.json()


def encode_image_to_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower().lstrip(".")
    mime = "image/png" if suffix == "png" else ("image/jpeg" if suffix in {"jpg", "jpeg"} else f"image/{suffix}")
    b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def save_images_from_response(result: Dict, out_path: Path) -> List[Path]:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    choices = result.get("choices") or []
    if not choices:
        return saved

    msg = choices[0].get("message") or {}
    images = msg.get("images") or []
    for idx, image in enumerate(images):
        image_url = ((image or {}).get("image_url") or {}).get("url")
        if not image_url:
            continue
        if not image_url.startswith("data:image/"):
            # 若返回 https URL，可按需扩展下载；当前先跳过
            continue

        header, b64 = image_url.split(",", 1)
        fmt = header.split("/")[1].split(";")[0]
        data = base64.b64decode(b64)

        p = out_path
        if p.suffix.lower() != f".{fmt}":
            p = p.with_suffix(f".{fmt}")

        p.write_bytes(data)
        saved.append(p)
        break

    return saved


def list_numeric_images(folder: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in folder.glob(ext):
            out[p.stem] = p
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch OpenRouter: for each numeric image, generate top-view (no background) and save as <id>.png")
    p.add_argument("--in_dir", required=True, help="输入图片文件夹：包含 1.png,2.png,...")
    p.add_argument("--out_dir", required=True, help="输出文件夹")
    p.add_argument("--api_key", default=os.getenv("OPENROUTER_API_KEY"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.api_key:
        raise SystemExit("缺少 API Key：请通过 --api_key 或设置环境变量 OPENROUTER_API_KEY")

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = list_numeric_images(in_dir)
    print(f"找到 {len(items)} 张图片")
    client = OpenRouterClient(api_key=args.api_key)

    for k in items:
        src = items[k]
        out_path = out_dir / src.name  # 输出命名与输入一致

        if any(p.is_file() and p.stat().st_size for p in out_dir.glob(f"{src.stem}.*")):
            print(f"[{k}] {out_path.name} 已存在, 跳过")
            continue

        try:
            parts = src.stem.split("_", 1)
            category = parts[1] if len(parts) > 1 and parts[1] else "object"
            prompt = DEFAULT_PROMPT.format(category=category)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt.strip()},
                        {"type": "image_url", "image_url": {"url": encode_image_to_data_url(src)}},
                    ],
                }
            ]

            result = client.chat(messages, modalities=["image", "text"])
            saved = save_images_from_response(result, out_path)

            print(f"[{k}] saved {len(saved)} image(s)")
        except Exception as e:
            print(f"[{k}] ERROR: {e}")


if __name__ == "__main__":
    main()
