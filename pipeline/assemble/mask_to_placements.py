from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import imageio.v2 as imageio
import numpy as np


def _load_mask(path: Path) -> np.ndarray:
    img = imageio.imread(path)
    if img.ndim == 2:
        mask = img > 0
    else:
        if img.shape[2] >= 4:
            alpha = img[..., 3]
            mask = alpha > 0
        else:
            mask = np.any(img[..., :3] > 0, axis=-1)
    return mask


def _bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return None
    x0 = int(xs.min())
    x1 = int(xs.max())
    y0 = int(ys.min())
    y1 = int(ys.max())
    return x0, y0, x1, y1


def _bbox_to_uv(
    bbox: Tuple[int, int, int, int], width: int, height: int
) -> Tuple[List[float], List[float]]:
    x0, y0, x1, y1 = bbox
    u0 = x0 / float(width)
    v0 = y0 / float(height)
    u1 = (x1 + 1) / float(width)
    v1 = (y1 + 1) / float(height)
    return [u0, v0], [u1, v1]


def build_metadata(mask_dir: Path) -> Dict:
    mask_paths = sorted([p for p in mask_dir.iterdir() if p.is_file()])
    items: List[Dict] = []

    for path in mask_paths:
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            continue

        mask = _load_mask(path)
        bbox = _bbox_from_mask(mask)
        if bbox is None:
            continue

        x0, y0, x1, y1 = bbox
        area = int((x1 - x0 + 1) * (y1 - y0 + 1))

        height, width = mask.shape[:2]
        uv_min, uv_max = _bbox_to_uv(bbox, width, height)
        cx = (uv_min[0] + uv_max[0]) * 0.5
        cy = (uv_min[1] + uv_max[1]) * 0.5
        sx = uv_max[0] - uv_min[0]
        sy = uv_max[1] - uv_min[1]

        items.append(
            {
                "name": path.stem,
                "file": path.name,
                "image_size": [int(width), int(height)],
                "bbox_px": [int(x0), int(y0), int(x1), int(y1)],
                "bbox_uv": {
                    "min": [float(uv_min[0]), float(uv_min[1])],
                    "max": [float(uv_max[0]), float(uv_max[1])],
                    "center": [float(cx), float(cy)],
                    "size": [float(sx), float(sy)],
                },
                "area_px": area,
            }
        )

    return {"mask_dir": str(mask_dir), "count": len(items), "items": items}


def save_metadata(mask_dir: Path, out_json: Path) -> Dict:
    data = build_metadata(mask_dir)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data
