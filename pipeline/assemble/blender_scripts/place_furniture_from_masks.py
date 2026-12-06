"""Place furniture GLBs onto a base scene using mask-derived placement metadata.

This script is intended to be executed by Blender in background mode.

Run with Blender:
    blender -b -P place_furniture_from_masks.py -- \
        --base_glb path/to/base.glb \
        --placements_json path/to/placements.json \
        --furniture_glb_dir path/to/furniture_glbs \
        --out_glb path/to/output.glb

Notes:
- Placement metadata is in UV space (0..1) w.r.t. the base scene's XY AABB.
- By default we flip V (Y) direction to match common image coordinate conventions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy
from mathutils import Matrix, Vector


class AABB:
    def __init__(self, mn: Vector, mx: Vector) -> None:
        self.mn = mn
        self.mx = mx

    @property
    def size(self) -> Vector:
        return self.mx - self.mn

    @property
    def center(self) -> Vector:
        return (self.mn + self.mx) * 0.5


def _parse_bool(x: str) -> bool:
    return str(x).lower() in {"1", "true", "yes", "y"}


def _reset_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.textures,
        bpy.data.images,
        bpy.data.lights,
        bpy.data.cameras,
    ):
        for b in list(block):
            try:
                block.remove(b)
            except Exception:
                pass


def _import_glb(path: str) -> List[bpy.types.Object]:
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=path, merge_vertices=True)
    after = set(bpy.context.scene.objects)
    return [o for o in (after - before) if o.type == "MESH"]


def _world_aabb_from_bound_box(obj: bpy.types.Object) -> Tuple[Vector, Vector]:
    mn = Vector((math.inf, math.inf, math.inf))
    mx = Vector((-math.inf, -math.inf, -math.inf))
    for c in obj.bound_box:
        v = obj.matrix_world @ Vector(c)
        mn.x = min(mn.x, v.x)
        mn.y = min(mn.y, v.y)
        mn.z = min(mn.z, v.z)
        mx.x = max(mx.x, v.x)
        mx.y = max(mx.y, v.y)
        mx.z = max(mx.z, v.z)
    return mn, mx


def _group_world_aabb(objs: List[bpy.types.Object]) -> AABB:
    if not objs:
        raise RuntimeError("No mesh objects in group")
    mn = Vector((math.inf, math.inf, math.inf))
    mx = Vector((-math.inf, -math.inf, -math.inf))
    for o in objs:
        a, b = _world_aabb_from_bound_box(o)
        mn.x = min(mn.x, a.x)
        mn.y = min(mn.y, a.y)
        mn.z = min(mn.z, a.z)
        mx.x = max(mx.x, b.x)
        mx.y = max(mx.y, b.y)
        mx.z = max(mx.z, b.z)
    return AABB(mn=mn, mx=mx)


def _apply_transform(objs: List[bpy.types.Object]) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    if objs:
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.select_all(action="DESELECT")


def _export_glb(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_apply=True)


def _uv_to_world(
    u: float, v: float, base_aabb: AABB, flip_x: bool, flip_y: bool
) -> Tuple[float, float]:
    if flip_x:
        u = 1.0 - u
    if flip_y:
        v = 1.0 - v
    x = base_aabb.mn.x + u * (base_aabb.mx.x - base_aabb.mn.x)
    y = base_aabb.mn.y + v * (base_aabb.mx.y - base_aabb.mn.y)
    return float(x), float(y)


def _add_box_visual(name: str, aabb: AABB) -> None:
    size = aabb.size
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=aabb.center)
    cube = bpy.context.active_object
    cube.name = name
    cube.scale = (size.x * 0.5, size.y * 0.5, size.z * 0.5)
    cube.display_type = "WIRE"


def _load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_furniture_glb(furniture_dir: Path, name: str) -> Optional[Path]:
    direct = furniture_dir / f"{name}.glb"
    if direct.exists():
        return direct
    for p in furniture_dir.iterdir():
        if p.is_file() and p.suffix.lower() == ".glb" and p.stem.lower() == name.lower():
            return p
    return None


def _normalize_item_for_legacy(item: Dict) -> Dict:
    return {
        "name": item["name"],
        "bbox_uv": item["bbox_uv"],
        "transform": {
            "yaw_z_rad": 0.0,
        },
    }


def main(args) -> None:
    _reset_scene()

    base_objs = _import_glb(args.base_glb)
    if not base_objs:
        raise RuntimeError("No mesh objects found in base_glb")

    base_aabb = _group_world_aabb(base_objs)
    if args.build_metadata_json:
        placement_data = _load_json(args.build_metadata_json)
    elif args.placements_json:
        placement_data = _load_json(args.placements_json)
    else:
        raise ValueError("Either --build_metadata_json or --placements_json must be provided")

    items = placement_data.get("items", [])
    if args.placements_json and not args.build_metadata_json:
        items = [_normalize_item_for_legacy(x) for x in items]

    furniture_dir = Path(args.furniture_glb_dir)

    outputs: List[Dict] = []
    all_objs: List[bpy.types.Object] = []
    missing: List[str] = []

    for item in items:
        name = item["name"]
        glb_path = _find_furniture_glb(furniture_dir, name)
        if glb_path is None:
            missing.append(name)
            if not args.missing_ok:
                raise FileNotFoundError(f"Missing glb for {name}")
            continue

        objs = _import_glb(str(glb_path))
        if not objs:
            missing.append(name)
            if not args.missing_ok:
                raise RuntimeError(f"No mesh objects in furniture glb: {glb_path}")
            continue

        all_objs.extend(objs)
        bpy.context.view_layer.update()

        target_uv_min = item["bbox_uv"]["min"]
        target_uv_max = item["bbox_uv"]["max"]
        x0, y0 = _uv_to_world(target_uv_min[0], target_uv_min[1], base_aabb, args.flip_x, args.flip_y)
        x1, y1 = _uv_to_world(target_uv_max[0], target_uv_max[1], base_aabb, args.flip_x, args.flip_y)

        target_min_x = min(x0, x1)
        target_max_x = max(x0, x1)
        target_min_y = min(y0, y1)
        target_max_y = max(y0, y1)
        target_center = Vector(
            (
                (target_min_x + target_max_x) * 0.5,
                (target_min_y + target_max_y) * 0.5,
                0.0,
            )
        )

        yaw_z_rad = float(item.get("transform", {}).get("yaw_z_rad", 0.0))
        # Keep yaw convention aligned with upstream metadata under axis flips.
        if bool(args.flip_x) ^ bool(args.flip_y):
            yaw_z_rad = -yaw_z_rad

        if abs(yaw_z_rad) > 1e-8:
            bpy.context.view_layer.update()
            pivot = _group_world_aabb(objs).center
            rot_world = (
                Matrix.Translation(pivot)
                @ Matrix.Rotation(yaw_z_rad, 4, "Z")
                @ Matrix.Translation(-pivot)
            )
            for o in objs:
                o.matrix_world = rot_world @ o.matrix_world

            bpy.context.view_layer.update()
            aabb_after_rot = _group_world_aabb(objs)
            print(
                f"[yaw] {name}: yaw_z_rad={yaw_z_rad:+.6f}, "
                f"center=({aabb_after_rot.center.x:.4f}, {aabb_after_rot.center.y:.4f}, {aabb_after_rot.center.z:.4f})"
            )
        else:
            print(f"[yaw] {name}: yaw_z_rad={yaw_z_rad:+.6f} (skip: near zero)")

        # Scale AFTER yaw so XY extents are measured in the final orientation.
        post_rot_aabb = _group_world_aabb(objs)
        size_xy = post_rot_aabb.size
        if size_xy.x <= 0 or size_xy.y <= 0:
            if not args.missing_ok:
                raise RuntimeError(f"Invalid furniture size for {name}")
            continue

        target_size_x = max(args.min_target_size, target_max_x - target_min_x)
        target_size_y = max(args.min_target_size, target_max_y - target_min_y)
        scale = min(target_size_x / size_xy.x, target_size_y / size_xy.y)
        scale = max(args.min_scale, min(args.max_scale, scale))

        for o in objs:
            o.scale = o.scale * scale

        bpy.context.view_layer.update()

        post_aabb = _group_world_aabb(objs)
        delta = target_center - post_aabb.center
        delta.z = 0.0
        for o in objs:
            o.location += delta

        bpy.context.view_layer.update()

        post_aabb = _group_world_aabb(objs)
        z_delta = float(args.floor_z) - float(post_aabb.mn.z)
        for o in objs:
            o.location.z += z_delta

        bpy.context.view_layer.update()

        final_aabb = _group_world_aabb(objs)
        if args.add_boxes:
            _add_box_visual(f"BOX_{name}", final_aabb)

        outputs.append(
            {
                "name": name,
                "glb": str(glb_path),
                "yaw_z_rad": float(yaw_z_rad),
                "target_uv_min": target_uv_min,
                "target_uv_max": target_uv_max,
                "target_world_min": [target_min_x, target_min_y, float(args.floor_z)],
                "target_world_max": [target_max_x, target_max_y, float(args.floor_z)],
                "scale": float(scale),
                "aabb_min": [float(final_aabb.mn.x), float(final_aabb.mn.y), float(final_aabb.mn.z)],
                "aabb_max": [float(final_aabb.mx.x), float(final_aabb.mx.y), float(final_aabb.mx.z)],
            }
        )

    if args.apply_transform:
        _apply_transform(base_objs + all_objs)

    _export_glb(args.out_glb)

    if args.out_boxes_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_boxes_json)), exist_ok=True)
        with open(args.out_boxes_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base_aabb": {
                        "min": [float(base_aabb.mn.x), float(base_aabb.mn.y), float(base_aabb.mn.z)],
                        "max": [float(base_aabb.mx.x), float(base_aabb.mx.y), float(base_aabb.mx.z)],
                    },
                    "floor_z": float(args.floor_z),
                    "missing": missing,
                    "objects": outputs,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Place furniture GLBs using mask-derived placements.")
    parser.add_argument("--base_glb", required=True, help="Wall/floor GLB without furniture.")
    parser.add_argument("--placements_json", default=None, help="JSON from mask_to_placements")
    parser.add_argument("--build_metadata_json", default=None, help="JSON with transform.yaw_z_rad")
    parser.add_argument("--furniture_glb_dir", required=True, help="Folder with furniture GLBs")
    parser.add_argument("--out_glb", required=True, help="Output merged GLB")

    parser.add_argument("--out_boxes_json", default=None, help="Optional output JSON with world AABBs")
    parser.add_argument("--floor_z", type=float, default=0.0, help="Floor height in world units")

    parser.add_argument("--flip_x", type=_parse_bool, default=False, help="Flip UV X direction")
    parser.add_argument("--flip_y", type=_parse_bool, default=True, help="Flip UV Y direction")

    parser.add_argument("--min_scale", type=float, default=0.01)
    parser.add_argument("--max_scale", type=float, default=100.0)
    parser.add_argument("--min_target_size", type=float, default=1e-4)

    parser.add_argument("--apply_transform", type=_parse_bool, default=True)
    parser.add_argument("--missing_ok", type=_parse_bool, default=True)
    parser.add_argument("--add_boxes", type=_parse_bool, default=False, help="Add wireframe boxes for debug")

    argv = sys.argv[sys.argv.index("--") + 1 :]
    args = parser.parse_args(argv)
    main(args)
