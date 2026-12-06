import argparse
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional

import imageio.v2 as imageio
import numpy as np
import torch

from camera_utils import make_top_view_cameras
from mesh_io import load_glb_mesh
from mask_to_placements import save_metadata
from model_planar import PlanarSilhouetteModel
from render_utils import initialize_renderer


def resolve_glb_path(glb_dir: str, model_name: str) -> Optional[str]:
    """Resolve a model's GLB path from either nested or flat layouts."""
    nested = os.path.join(glb_dir, model_name, f"{model_name}.glb")
    if os.path.exists(nested):
        return nested

    flat = os.path.join(glb_dir, f"{model_name}.glb")
    if os.path.exists(flat):
        return flat

    return None


def _load_mask_binary(mask_path: str) -> np.ndarray:
    mask = imageio.imread(mask_path)
    if mask.ndim == 3:
        if mask.shape[2] >= 4:
            mask = mask[..., 3]
        else:
            mask = mask[..., 0]
    if mask.max() > 1:
        mask = (mask.astype(np.float32) / 255.0)
    return (mask > 0.5).astype(np.float32)


def _bbox_from_binary(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.where(mask > 0.5)
    if ys.size == 0 or xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _item_bbox_uv(item: Dict) -> Optional[Dict[str, List[float]]]:
    bbox_uv = item.get("bbox_uv")
    if not isinstance(bbox_uv, dict):
        return None

    uv_min = bbox_uv.get("min")
    uv_max = bbox_uv.get("max")
    if uv_min is None or uv_max is None:
        return None
    if len(uv_min) < 2 or len(uv_max) < 2:
        return None

    u0, v0 = float(uv_min[0]), float(uv_min[1])
    u1, v1 = float(uv_max[0]), float(uv_max[1])
    return {"min": [u0, v0], "max": [u1, v1]}


def _bbox_uv_to_pixels(bbox_uv: Dict[str, List[float]], width: int, height: int) -> List[float]:
    u0, v0 = bbox_uv["min"]
    u1, v1 = bbox_uv["max"]

    x0 = float(u0) * float(width)
    y0 = float(v0) * float(height)
    x1 = float(u1) * float(width)
    y1 = float(v1) * float(height)

    return [
        min(x0, x1),
        min(y0, y1),
        max(x0, x1),
        max(y0, y1),
    ]


def _save_debug_overlay(mask_np: np.ndarray, pred_np: np.ndarray, name: str, debug_dir: str):
    """Save a red/green overlay: green=mask, red=prediction, yellow=overlap."""
    h, w = mask_np.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    mask_bool = mask_np > 0.5
    pred_bool = pred_np > 0.5
    # Green = target mask only
    overlay[mask_bool & ~pred_bool] = [0, 200, 0]
    # Red = prediction only
    overlay[pred_bool & ~mask_bool] = [200, 0, 0]
    # Yellow = overlap (good alignment)
    overlay[mask_bool & pred_bool] = [200, 200, 0]
    os.makedirs(debug_dir, exist_ok=True)
    imageio.imwrite(os.path.join(debug_dir, f"{name}_overlay.png"), overlay)


def _estimate_yaw_z_rad(
    item: Dict,
    mask_path: str,
    glb_path: str,
    flip_x: bool,
    flip_y: bool,
    device: torch.device = None,
    debug_dir: str = None,
    render_quality: str = "high",
) -> float:
    """Estimate z-yaw via joint silhouette+bbox optimization on specified GPU."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    name = item.get("name", "?")

    mask_np = _load_mask_binary(mask_path)
    height, width = int(mask_np.shape[0]), int(mask_np.shape[1])

    cameras, _, _ = make_top_view_cameras(device=device, dist=10.0, elev=0.0, azim=0.0)
    sil_renderer, _ = initialize_renderer(
        cameras=cameras,
        sigma=1e-3,
        gamma=1e-3,
        width=width,
        height=height,
        device=device,
        quality=render_quality,
    )

    mesh = load_glb_mesh(glb_path, device=device)
    v = mesh.verts_list()[0]
    # GLB uses Y-up; convert to Z-up (Blender convention) so that
    # the model's Z-rotation matches Blender's yaw_z_rad directly.
    v = torch.stack([v[:, 0], -v[:, 2], v[:, 1]], dim=1)
    min_z = v[:, 2].min()
    v = v - torch.tensor([0.0, 0.0, float(min_z.item())], device=device, dtype=v.dtype)
    center_xy = torch.stack([v[:, 0].mean(), v[:, 1].mean()])
    v[:, 0] -= center_xy[0]
    v[:, 1] -= center_xy[1]
    mesh = type(mesh)(verts=[v], faces=mesh.faces_list(), textures=mesh.textures)

    target_bbox_uv = _item_bbox_uv(item)
    if target_bbox_uv is None:
        return 0.0
    target_bbox_px = _bbox_uv_to_pixels(target_bbox_uv, width=width, height=height)

    # --- Analytical initial estimates for translation and scale ---
    model_probe = PlanarSilhouetteModel(
        meshes=mesh,
        renderer=sil_renderer,
        cameras=cameras,
        mask=torch.from_numpy(mask_np),
        device=device,
        rotation_speed_mult=8.0,
        silhouette_weight=1.0,
        initial_translation_xy=[0.0, 0.0],
        initial_scale=1.0,
        initial_rotation_yaw=0.0,
        train_translation=False,
        train_scale=False,
        train_yaw=False,
        target_bbox_xyxy=torch.tensor(target_bbox_px, device=device, dtype=torch.float32),
        bbox_weight=1.0,
    ).to(device)

    target_cx = 0.5 * (target_bbox_px[0] + target_bbox_px[2])
    target_cy = 0.5 * (target_bbox_px[1] + target_bbox_px[3])
    target_w = max(1e-6, target_bbox_px[2] - target_bbox_px[0])
    target_h = max(1e-6, target_bbox_px[3] - target_bbox_px[1])

    with torch.no_grad():
        _, _, pred0 = model_probe()
        pred0_np = pred0.detach().cpu().numpy()

        # Save initial (pre-optimization) silhouette render if debug_dir is set
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
            sil_init_img = (pred0_np * 255).clip(0, 255).astype(np.uint8)
            imageio.imwrite(os.path.join(debug_dir, f"{name}_sil_init.png"), sil_init_img)

        pred0_bbox = _bbox_from_binary(pred0_np)
        if pred0_bbox is None:
            return 0.0

        pred0_cx = 0.5 * float(pred0_bbox[0] + pred0_bbox[2])
        pred0_cy = 0.5 * float(pred0_bbox[1] + pred0_bbox[3])
        pred0_w = max(1.0, float(pred0_bbox[2] - pred0_bbox[0] + 1))
        pred0_h = max(1.0, float(pred0_bbox[3] - pred0_bbox[1] + 1))

        scale_uniform = min(target_w / pred0_w, target_h / pred0_h)
        scale_uniform = max(1e-4, float(scale_uniform))

        # Camera looks down -Z; visible floor is X-Y.
        basis_pts = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
            device=device,
            dtype=torch.float32,
        )
        basis_screen = cameras.transform_points_screen(
            basis_pts,
            image_size=((height, width),),
        )[0, :, :2]

        sx0 = float(basis_screen[0, 0].item())
        sy0 = float(basis_screen[0, 1].item())
        sx1 = float(basis_screen[1, 0].item())
        sy2 = float(basis_screen[2, 1].item())

        dx_px = target_cx - pred0_cx
        dy_px = target_cy - pred0_cy

        denom_x = sx1 - sx0
        denom_y = sy2 - sy0
        if abs(denom_x) < 1e-8 or abs(denom_y) < 1e-8:
            return 0.0

        tx = dx_px / denom_x
        ty = dy_px / denom_y

    del model_probe

    # --- Yaw-only optimization (translation/scale fixed from analytical estimates) ---
    model = PlanarSilhouetteModel(
        meshes=mesh,
        renderer=sil_renderer,
        cameras=cameras,
        mask=torch.from_numpy(mask_np),
        device=device,
        rotation_speed_mult=8.0,
        silhouette_weight=1.0,
        initial_translation_xy=[float(tx), float(ty)],
        initial_scale=float(scale_uniform),
        initial_rotation_yaw=0.0,
        train_translation=False,
        train_scale=False,
        train_yaw=True,
        target_bbox_xyxy=torch.tensor(target_bbox_px, device=device, dtype=torch.float32),
        bbox_weight=1.0,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if len(trainable) != 1:
        return 0.0
    opt = torch.optim.Adam(trainable, lr=0.01)
    max_it = 200
    best_loss = float("inf")
    best_state = None
    patience = 30
    no_improve = 0

    for _ in range(max_it):
        opt.zero_grad(set_to_none=True)
        loss, _, _ = model()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        opt.step()

        lv = float(loss.detach().item())
        if lv < best_loss - 1e-6:
            best_loss = lv
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    # Save debug overlay if requested
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        with torch.no_grad():
            _, _, pred_final = model()
            pred_final_np = pred_final.detach().cpu().numpy()

            # Save rendered silhouette (optimized, grayscale uint8)
            sil_img = (pred_final_np * 255).clip(0, 255).astype(np.uint8)
            imageio.imwrite(os.path.join(debug_dir, f"{name}_sil_final.png"), sil_img)

            # Save original mask (grayscale uint8)
            mask_img = (mask_np * 255).clip(0, 255).astype(np.uint8)
            imageio.imwrite(os.path.join(debug_dir, f"{name}_mask.png"), mask_img)

            # Save red/green overlay
            _save_debug_overlay(mask_np, pred_final_np, name, debug_dir)

    with torch.no_grad():
        yaw_param = float(model.rotation_yaw.detach().view(-1)[0].item())
        yaw_z_rad = yaw_param * float(model.rotation_speed_mult)

    if bool(flip_x) ^ bool(flip_y):
        yaw_z_rad = -yaw_z_rad

    return float(yaw_z_rad)


# --- Multi-GPU progress tracking ---
_progress_lock = Lock()
_progress_state = {"done": 0, "total": 0, "start_time": 0.0}


def _worker(args):
    """Thread worker: estimate yaw on assigned GPU."""
    idx, item, mask_path, glb_path, flip_x, flip_y, device, debug_dir, render_quality = args
    name = item.get("name", f"item_{idx}")
    t0 = time.time()
    try:
        yaw = _estimate_yaw_z_rad(
            item, mask_path, glb_path, flip_x, flip_y,
            device=device, debug_dir=debug_dir, render_quality=render_quality,
        )
    except Exception as e:
        logging.error(f"  [{name}] Error on GPU{device.index}: {e}")
        yaw = 0.0
    dt = time.time() - t0

    with _progress_lock:
        _progress_state["done"] += 1
        done = _progress_state["done"]
        total = _progress_state["total"]
        elapsed = time.time() - _progress_state["start_time"]
        eta = (elapsed / max(1, done)) * (total - done)
        pct = done / max(1, total) * 100
        bar_len = 30
        filled = int(bar_len * done / max(1, total))
        bar = "#" * filled + "-" * (bar_len - filled)
        print(
            f"  [{bar}] {done}/{total} ({pct:.0f}%) "
            f"GPU{device.index} {name}: yaw={yaw:+.4f} rad ({dt:.1f}s) "
            f"[elapsed {elapsed:.0f}s, ETA {eta:.0f}s]"
        )
        sys.stdout.flush()

    return idx, yaw


def _build_build_metadata(
    placements: Dict,
    glb_dir: str,
    mask_dir: str,
    skip_missing_glb: bool,
    flip_x: bool,
    flip_y: bool,
    debug_dir: str = None,
    render_quality: str = "high",
) -> Dict:
    items_out: List[Dict] = []
    missing_glb: List[str] = []

    # Prepare work items
    work_items = []    # (idx, item, mask_path, glb_path)
    no_mask_items = []  # items without mask -> yaw=0

    for item in placements.get("items", []):
        name = item["name"]
        glb_path = resolve_glb_path(glb_dir, name)
        if glb_path is None:
            missing_glb.append(name)
            if skip_missing_glb:
                continue
            raise FileNotFoundError(f"Missing GLB for '{name}' in: {glb_dir}")

        mask_path = os.path.join(mask_dir, item.get("file", f"{name}.png"))
        if not os.path.isfile(mask_path):
            mask_path = os.path.join(mask_dir, f"{name}.png")

        if os.path.isfile(mask_path):
            work_items.append((len(work_items), item, mask_path, glb_path))
        else:
            logging.warning(f"Mask not found for '{name}', yaw=0")
            no_mask_items.append((item, glb_path))

    # Multi-GPU dispatch
    num_gpus = max(1, torch.cuda.device_count() if torch.cuda.is_available() else 1)

    print(f"\n{'='*60}")
    print(f"  Yaw optimization: {len(work_items)} items on {num_gpus} GPU(s)")
    for gi in range(num_gpus):
        try:
            gname = torch.cuda.get_device_name(gi)
        except Exception:
            gname = f"cuda:{gi}"
        print(f"    GPU {gi}: {gname}")
    print(f"{'='*60}\n")

    _progress_state["done"] = 0
    _progress_state["total"] = len(work_items)
    _progress_state["start_time"] = time.time()

    yaw_results = {}

    # Round-robin GPU assignment
    dispatch = []
    for i, (idx, item, mask_path, glb_path) in enumerate(work_items):
        gpu_id = i % num_gpus
        device = torch.device(f"cuda:{gpu_id}")
        dispatch.append((idx, item, mask_path, glb_path, flip_x, flip_y, device, debug_dir, render_quality))

    with ThreadPoolExecutor(max_workers=num_gpus) as executor:
        futures = {executor.submit(_worker, d): d[0] for d in dispatch}
        for future in as_completed(futures):
            idx, yaw = future.result()
            yaw_results[idx] = yaw

    total_time = time.time() - _progress_state["start_time"]
    print(f"\n  All {len(work_items)} items completed in {total_time:.1f}s\n")

    # Build yaw lookup
    yaw_map = {}
    for idx, item, mask_path, glb_path in work_items:
        yaw_map[item["name"]] = yaw_results.get(idx, 0.0)
    for item, glb_path in no_mask_items:
        yaw_map[item["name"]] = 0.0

    # Build output in original order
    for item in placements.get("items", []):
        name = item["name"]
        glb_path = resolve_glb_path(glb_dir, name)
        if glb_path is None:
            if skip_missing_glb:
                continue
            raise FileNotFoundError(f"Missing GLB for '{name}'")

        bbox_uv = item["bbox_uv"]
        uv_min = bbox_uv["min"]
        uv_max = bbox_uv["max"]

        center_u = (float(uv_min[0]) + float(uv_max[0])) * 0.5
        center_v = (float(uv_min[1]) + float(uv_max[1])) * 0.5
        size_u = max(1e-8, float(uv_max[0]) - float(uv_min[0]))
        size_v = max(1e-8, float(uv_max[1]) - float(uv_min[1]))

        yaw_z_rad = yaw_map.get(name, 0.0)

        items_out.append(
            {
                "name": name,
                "glb": glb_path,
                "bbox_uv": {
                    "min": [float(uv_min[0]), float(uv_min[1])],
                    "max": [float(uv_max[0]), float(uv_max[1])],
                    "center": [center_u, center_v],
                    "size": [size_u, size_v],
                },
                "transform": {
                    "translation_uv": [center_u, center_v],
                    "scale_uv": [size_u, size_v],
                    "scale_uniform": None,
                    "yaw_z_rad": float(yaw_z_rad),
                },
            }
        )

    return {
        "count": len(items_out),
        "items": items_out,
        "missing_glb": missing_glb,
        "notes": {
            "translation_scale_from": "mask_to_placements bbox_uv",
            "yaw_from": "joint optimization (translation+scale+yaw) with silhouette+bbox losses",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate build_metadata and assemble final GLB in Blender."
    )
    parser.add_argument("--glb_dir", type=str, required=True, help="GLB folder")
    parser.add_argument("--mask_dir", type=str, required=True, help="Mask folder")
    parser.add_argument("--base_glb", type=str, required=True, help="Base scene GLB (e.g., walls/floor) without furniture")
    parser.add_argument("--out_glb", type=str, default='./output_final.glb', help="Output merged GLB path (final scene)")
    parser.add_argument("--blender_path", type=str, default=os.environ.get("BLENDER_BIN", "blender"), help="Blender executable path")

    parser.add_argument("--build_metadata_json", type=str, default=None)
    parser.add_argument("--placements_json", type=str, default=None)

    parser.add_argument("--flip_x", action="store_true", help="Flip UV X direction")
    parser.add_argument("--flip_y", type=str, default="true", help="Flip UV Y direction (true/false)")
    parser.add_argument("--skip_missing_glb", type=str, default="true", help="Skip masks without matching GLB (true/false)")
    parser.add_argument("--save_debug", action="store_true", help="Save debug overlay images for alignment check")
    parser.add_argument(
        "--render_quality",
        type=str,
        default="high",
        choices=["fast", "balanced", "high", "ultra"],
        help="Differentiable renderer quality preset: higher = finer silhouette but slower.",
    )

    args = parser.parse_args()

    glb_dir = os.path.abspath(args.glb_dir)
    mask_dir = os.path.abspath(args.mask_dir)
    base_glb = os.path.abspath(args.base_glb)
    out_glb = os.path.abspath(args.out_glb)
    floor_z = 0.0
    skip_missing_glb = str(args.skip_missing_glb).lower() in {"1", "true", "yes", "y"}
    flip_y = str(args.flip_y).lower() in {"1", "true", "yes", "y"}

    if not os.path.isdir(glb_dir):
        raise ValueError(f"glb_dir is not a directory: {glb_dir}")
    if not os.path.isdir(mask_dir):
        raise ValueError(f"mask_dir is not a directory: {mask_dir}")
    if not os.path.isfile(base_glb):
        raise FileNotFoundError(f"base_glb not found: {base_glb}")

    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

    output_root = Path(Path(out_glb).parent)
    output_root.mkdir(parents=True, exist_ok=True)

    debug_dir = str(output_root / "debug_overlays") if args.save_debug else None

    placements_json = Path(args.placements_json) if args.placements_json else (output_root / "placements.json")
    build_metadata_json = Path(args.build_metadata_json) if args.build_metadata_json else (output_root / "build_metadata.json")

    placements = save_metadata(Path(mask_dir), placements_json)
    logging.info(f"Saved placements ({placements['count']} items): {placements_json}")

    build_metadata = _build_build_metadata(
        placements=placements,
        glb_dir=glb_dir,
        mask_dir=mask_dir,
        skip_missing_glb=skip_missing_glb,
        flip_x=bool(args.flip_x),
        flip_y=flip_y,
        debug_dir=debug_dir,
        render_quality=str(args.render_quality).lower(),
    )
    build_metadata_json.parent.mkdir(parents=True, exist_ok=True)
    with build_metadata_json.open("w", encoding="utf-8") as f:
        json.dump(build_metadata, f, ensure_ascii=False, indent=2)
    logging.info(f"Saved build_metadata ({build_metadata['count']} items): {build_metadata_json}")

    blender_script = Path(__file__).parent / "blender_scripts" / "place_furniture_from_masks.py"
    if not blender_script.exists():
        raise FileNotFoundError(f"Blender script not found: {blender_script}")

    temporary_glb = Path(out_glb).with_suffix(".tmp.glb")
    temporary_glb.unlink(missing_ok=True)
    cmd = [
        str(args.blender_path),
        "-b",
        "--python-exit-code",
        "1",
        "-P",
        str(blender_script),
        "--",
        "--base_glb",
        base_glb,
        "--build_metadata_json",
        str(build_metadata_json),
        "--furniture_glb_dir",
        glb_dir,
        "--out_glb",
        str(temporary_glb),
        "--floor_z",
        str(float(floor_z)),
        "--flip_x",
        "true" if bool(args.flip_x) else "false",
        "--flip_y",
        "true" if flip_y else "false",
        "--missing_ok",
        "true" if skip_missing_glb else "false",
    ]

    logging.info("Running Blender merge: " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    with temporary_glb.open("rb") as glb:
        if glb.read(4) != b"glTF":
            raise RuntimeError(f"Invalid GLB export: {temporary_glb}")
    temporary_glb.replace(out_glb)
    logging.info(f"Merged GLB saved: {out_glb}")


if __name__ == "__main__":
    main()
