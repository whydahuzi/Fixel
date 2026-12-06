import argparse
import base64
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

DEFAULT_PROMPT = (
    "Given an input top-view image of a {category}, generate an isometric view of the same object. "
    "The output should preserve the furniture's overall shape, footprint, proportions, material, texture, and color as faithfully as possible from the input top view, while plausibly revealing the side surfaces, height, thickness, and other geometric details that are not directly visible from above. "
    "Maintain strong structural consistency with the input image: the generated object should clearly correspond to the same furniture instance, not a redesigned variant. "
    "Use the top-view image as the primary constraint for layout and geometry, and infer missing side information in a realistic and coherent way. "
    "The final image should be a clean isometric / axonometric-style view, with minimal perspective distortion, clear visible side faces, and no unnecessary hallucinated elements, background clutter, or style changes."
)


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

        response = requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        return response.json()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Batch OpenRouter: read qwen_vl_3.py output JSON, use each input image "
            "and furniture category to generate isometric views."
        )
    )
    parser.add_argument("--in_dir", required=True, type=Path, help="Input image folder")
    parser.add_argument("--out_dir", required=True, type=Path, help="Output image folder")
    parser.add_argument(
        "--qwen_json",
        required=True,
        type=Path,
        help="qwen_vl_3.py output JSON containing results[*].file_name and furniture_info.furniture_category",
    )
    parser.add_argument("--api_key", default=os.getenv("OPENROUTER_API_KEY", ""))
    parser.add_argument("--model", default="google/gemini-3-pro-image-preview")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker processes")
    parser.add_argument("--timeout", type=int, default=180, help="Request timeout in seconds")
    parser.add_argument(
        "--summary_name",
        default="generation_summary.json",
        help="Filename for the saved run summary JSON",
    )
    return parser.parse_args()


def encode_image_to_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower().lstrip(".")
    mime = "image/png" if suffix == "png" else ("image/jpeg" if suffix in {"jpg", "jpeg"} else f"image/{suffix}")
    b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def response_format_suffix(fmt: str) -> str:
    suffix = f".{fmt.lower()}"
    if suffix == ".jpeg":
        return ".jpg"
    return suffix


def save_images_from_response(result: Dict, out_path: Path) -> List[Path]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    choices = result.get("choices") or []
    if not choices:
        return saved_paths

    message = choices[0].get("message") or {}
    images = message.get("images") or []
    for image in images:
        image_url = ((image or {}).get("image_url") or {}).get("url")
        if not image_url or not image_url.startswith("data:image/"):
            continue

        header, b64 = image_url.split(",", 1)
        fmt = header.split("/")[1].split(";")[0]
        binary = base64.b64decode(b64)

        final_path = out_path.with_suffix(response_format_suffix(fmt))
        final_path.write_bytes(binary)
        saved_paths.append(final_path)
        break

    return saved_paths


def list_images(folder: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for ext in sorted(IMAGE_EXTENSIONS):
        for path in folder.glob(f"*{ext}"):
            out[path.stem] = path
    return out


def find_existing_output(image_stem: str, out_dir: Path) -> Optional[Path]:
    for extension in sorted(IMAGE_EXTENSIONS):
        candidate = out_dir / f"{image_stem}{extension}"
        if candidate.exists():
            return candidate
    return None


def load_qwen_category_map(json_path: Path) -> Dict[str, Optional[str]]:
    if not json_path.exists():
        raise FileNotFoundError(f"qwen json not found: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        raise ValueError("qwen json must be an object with a results list")

    out: Dict[str, Optional[str]] = {}
    for item in results:
        if not isinstance(item, dict):
            continue

        file_name = str(item.get("file_name") or "").strip()
        image_path = str(item.get("image_path") or "").strip()
        if file_name:
            key = Path(file_name).stem
        elif image_path:
            key = Path(image_path).stem
        else:
            continue

        category = None
        furniture_info = item.get("furniture_info") or {}
        if isinstance(furniture_info, dict):
            value = str(furniture_info.get("furniture_category") or "").strip()
            category = value if value else None

        out[key] = category

    return out


def resolve_category(image_stem: str, category_map: Dict[str, Optional[str]]) -> Optional[str]:
    if image_stem in category_map:
        return category_map[image_stem]

    prefix = image_stem.split("_", 1)[0]
    if prefix in category_map:
        return category_map[prefix]

    for key in sorted(category_map.keys(), key=len, reverse=True):
        if image_stem.startswith(key):
            return category_map[key]

    return None


def build_messages(prompt: str, image_path: Path) -> List[Dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt.strip()},
                {"type": "image_url", "image_url": {"url": encode_image_to_data_url(image_path)}},
            ],
        }
    ]


def process_image_job(job: Tuple[int, int, str, str, Optional[str], str, str, str, int]) -> Dict:
    index, total, image_stem, image_path_str, category, out_dir_str, api_key, model, timeout = job
    image_path = Path(image_path_str)
    out_dir = Path(out_dir_str)

    try:
        existing = find_existing_output(image_stem, out_dir)
        if existing is not None:
            return {
                "index": index,
                "status": "skipped",
                "image_stem": image_stem,
                "image_path": str(image_path),
                "output_path": str(existing),
                "reason": "Output already exists",
            }

        if not image_path.is_file():
            return {
                "index": index,
                "status": "error",
                "image_stem": image_stem,
                "image_path": str(image_path),
                "error": f"Input image not found: {image_path}",
            }

        category_text = f"{category} furniture item" if category else "furniture"
        prompt = DEFAULT_PROMPT.format(category=category_text)
        output_base_path = out_dir / image_path.name

        print(f"[{index}/{total}] Requesting {image_path.name} category={category or 'unknown'}")
        client = OpenRouterClient(api_key=api_key, model=model, timeout_s=timeout)
        result = client.chat(build_messages(prompt, image_path), modalities=["image", "text"])
        saved_paths = save_images_from_response(result, output_base_path)

        if not saved_paths:
            return {
                "index": index,
                "status": "error",
                "image_stem": image_stem,
                "image_path": str(image_path),
                "category": category,
                "error": "No image returned by API response.",
            }

        return {
            "index": index,
            "status": "success",
            "image_stem": image_stem,
            "image_path": str(image_path),
            "category": category,
            "output_path": str(saved_paths[0]),
        }
    except Exception as exc:
        return {
            "index": index,
            "status": "error",
            "image_stem": image_stem,
            "image_path": str(image_path),
            "category": category,
            "error": str(exc),
        }


def summarize_results(results: List[Dict]) -> Dict:
    return {
        "total": len(results),
        "success": sum(item["status"] == "success" for item in results),
        "skipped": sum(item["status"] == "skipped" for item in results),
        "error": sum(item["status"] == "error" for item in results),
        "results": sorted(results, key=lambda item: item["index"]),
    }


def main() -> None:
    args = parse_args()

    if not args.api_key:
        raise SystemExit("Missing API key. Set OPENROUTER_API_KEY or pass --api_key")
    if not args.qwen_json.is_file():
        raise FileNotFoundError(f"qwen json not found: {args.qwen_json}")
    if not args.in_dir.is_dir():
        raise NotADirectoryError(f"in_dir not found: {args.in_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    category_map = load_qwen_category_map(args.qwen_json)
    items = list_images(args.in_dir)
    print(f"Found {len(items)} image(s)")

    results: List[Dict] = []
    jobs: List[Tuple[int, int, str, str, Optional[str], str, str, str, int]] = []

    for image_stem, image_path in sorted(items.items()):
        existing = find_existing_output(image_stem, args.out_dir)
        if existing is not None:
            print(f"[{image_stem}] {existing.name} already exists in output folder, skip")
            results.append({
                "index": len(results) + 1,
                "status": "skipped",
                "image_stem": image_stem,
                "image_path": str(image_path),
                "output_path": str(existing),
                "reason": "Output already exists",
            })
            continue

        category = resolve_category(image_stem, category_map)
        jobs.append((
            0,
            0,
            image_stem,
            str(image_path),
            category,
            str(args.out_dir),
            args.api_key,
            args.model,
            args.timeout,
        ))

    total_jobs = len(jobs)
    indexed_jobs = [
        (index, total_jobs, *job[2:])
        for index, job in enumerate(jobs, start=1)
    ]

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(process_image_job, job) for job in indexed_jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            status = result["status"].upper()
            target = result.get("image_stem", "unknown")
            if status == "SUCCESS":
                print(f"[OK] {target} -> {Path(result['output_path']).name}")
            elif status == "SKIPPED":
                print(f"[SKIP] {target}")
            else:
                print(f"[ERROR] {target}: {result.get('error')}")




if __name__ == "__main__":
    main()
