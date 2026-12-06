import argparse
import os
import random
import sys

import bpy
import cv2
import numpy as np


# 用法示例：
# blender --background --python floor_plan_2_3d_tex.py -- \
#   --input_image "输入图片路径" \
#   --output_image "输出图像路径" \
#   --output_glb "输出glb模型路径" \
#   --floor_texture "地板贴图路径" \
#   --door_texture_dir "门材质文件夹"

# ================= Configuration =================
argv = sys.argv
if "--" in argv:
    argv = argv[argv.index("--") + 1:]
else:
    argv = []

parser = argparse.ArgumentParser()
parser.add_argument("--input_image", required=True, help="Path to input image")
parser.add_argument("--output_image", required=True, help="Path to output rendered image")
parser.add_argument("--output_glb", required=True, help="Path to output GLB")
parser.add_argument("--floor_texture", required=True, help="Path to floor texture image")
parser.add_argument(
    "--door_texture_dir",
    help="Directory containing door texture images",
)
# 保留该参数以兼容旧命令，但当前白墙逻辑不再使用墙体贴图目录。
parser.add_argument(
    "--wall_texture_dir",
    help="Unused. Kept for backward compatibility.",
)
args = parser.parse_args(argv)

INPUT_IMAGE_PATH = args.input_image
OUTPUT_IMAGE_PATH = args.output_image
OUTPUT_GLB_PATH = args.output_glb
FLOOR_TEXTURE_IMAGE_PATH = args.floor_texture
DOOR_TEXTURE_DIR = args.door_texture_dir

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def pick_random_texture(directory):
    """从指定文件夹中随机选取一张图片路径，找不到则返回 None"""
    if directory is None:
        return None
    if not os.path.isdir(directory):
        print(f"[Warning] Texture directory not found: {directory}")
        return None
    files = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        print(f"[Warning] No image files found in: {directory}")
        return None
    chosen = random.choice(files)
    print(f"[Info] Picked texture: {chosen}")
    return chosen


HOLE_BLACK_THRESHOLD = 8
INPAINT_RADIUS = 5
FLOOR_REGION_MIN_AREA = 500
RED_DOMINANCE_MIN = 35
RED_RATIO_MIN = 1.18

# 几何参数 (米)
WALL_HEIGHT = 2.5
WINDOW_HEIGHT = 2.2
DOOR_HEIGHT = 2.2
FLOOR_THICKNESS = 0.001

# 图像处理参数
SCALE_FACTOR = 0.01
MIN_AREA = 100

# 窗户玻璃颜色
COLOR_WINDOW = (0.6, 0.85, 1.0, 1.0)
WINDOW_ALPHA = 0.25
WINDOW_IOR = 1.45


# ================= Blender Helper Functions =================

def init_blender_scene():
    """初始化场景，设置色彩空间为 Standard 以保证颜色准确"""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    scene = bpy.context.scene
    if scene.view_settings:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"


def setup_camera(image_width, image_height):
    """设置正交顶视图相机"""
    cam_data = bpy.data.cameras.new(name="Camera")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(image_width * SCALE_FACTOR, image_height * SCALE_FACTOR)

    cam_obj = bpy.data.objects.new(name="Camera", object_data=cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    cam_obj.location = (0, 0, 20)
    cam_obj.rotation_euler = (0, 0, 0)


def create_pure_color_material(name, color_rgba):
    """创建纯色发光材质，仅保留用于调试或备用"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    node_emit = nodes.new(type="ShaderNodeEmission")
    node_emit.inputs["Color"].default_value = color_rgba
    node_emit.inputs["Strength"].default_value = 1.0
    node_out = nodes.new(type="ShaderNodeOutputMaterial")
    links.new(node_emit.outputs["Emission"], node_out.inputs["Surface"])
    return mat


def create_white_wall_material(name="Mat_Wall_White"):
    """创建纯白色 Principled BSDF 墙体材质"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new(type="ShaderNodeOutputMaterial")
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")

    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.9
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.05

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def load_blender_image(image_path, name=None):
    """将磁盘图片加载为 Blender Image 数据块"""
    img_name = name or os.path.basename(image_path)
    if img_name in bpy.data.images:
        return bpy.data.images[img_name]
    bl_img = bpy.data.images.load(os.path.abspath(image_path))
    bl_img.name = img_name
    return bl_img


def create_door_texture_material(name, texture_path):
    """
    创建门贴图材质，正反两面均正确显示同一张贴图。
    通过 Geometry.Backfacing 判断当前面是正面还是背面。
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.use_backface_culling = False
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new(type="ShaderNodeOutputMaterial")
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.7

    tex = nodes.new(type="ShaderNodeTexImage")
    tex.image = load_blender_image(texture_path, name=f"DoorTex_{name}")
    tex.projection = "BOX"
    tex.projection_blend = 0.0

    coord = nodes.new(type="ShaderNodeTexCoord")
    geom = nodes.new(type="ShaderNodeNewGeometry")

    map_front = nodes.new(type="ShaderNodeMapping")
    map_front.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
    links.new(coord.outputs["Object"], map_front.inputs["Vector"])

    map_back = nodes.new(type="ShaderNodeMapping")
    map_back.inputs["Scale"].default_value = (-1.0, 1.0, 1.0)
    map_back.inputs["Location"].default_value = (1.0, 0.0, 0.0)
    links.new(coord.outputs["Object"], map_back.inputs["Vector"])

    mix_vec = nodes.new(type="ShaderNodeMixRGB")
    mix_vec.blend_type = "MIX"
    links.new(geom.outputs["Backfacing"], mix_vec.inputs["Fac"])
    links.new(map_front.outputs["Vector"], mix_vec.inputs["Color1"])
    links.new(map_back.outputs["Vector"], mix_vec.inputs["Color2"])

    links.new(mix_vec.outputs["Color"], tex.inputs["Vector"])
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_window_glass_material(name):
    """创建半透明玻璃窗材质"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.blend_method = "BLEND"
    if hasattr(mat, "shadow_method"):
        mat.shadow_method = "NONE"
    mat.use_backface_culling = False
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new(type="ShaderNodeOutputMaterial")
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")

    bsdf.inputs["Base Color"].default_value = (*COLOR_WINDOW[:3], 1.0)
    bsdf.inputs["Roughness"].default_value = 0.05
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.9
    elif "Transmission" in bsdf.inputs:
        bsdf.inputs["Transmission"].default_value = 0.9
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = WINDOW_IOR
    bsdf.inputs["Alpha"].default_value = WINDOW_ALPHA

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_floor_texture_with_hole_filling(image_path):
    """仅在地板区域内部检测并修复黑洞"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"[Error] Floor texture not found: {image_path}")

    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"[Error] Failed to read floor texture: {image_path}")

    h, w, _ = img_bgr.shape
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    floor_candidate = (gray > HOLE_BLACK_THRESHOLD).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    floor_candidate = cv2.morphologyEx(floor_candidate, cv2.MORPH_OPEN, kernel, iterations=1)
    floor_candidate = cv2.morphologyEx(floor_candidate, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(floor_candidate, connectivity=8)
    floor_region = np.zeros_like(floor_candidate)

    max_area = 0
    max_label = -1
    for lb in range(1, num_labels):
        area = stats[lb, cv2.CC_STAT_AREA]
        if area >= FLOOR_REGION_MIN_AREA and area > max_area:
            max_area = area
            max_label = lb

    if max_label != -1:
        floor_region[labels == max_label] = 255
    else:
        floor_region = floor_candidate

    black_mask = (gray <= HOLE_BLACK_THRESHOLD).astype(np.uint8) * 255
    hole_mask = cv2.bitwise_and(black_mask, floor_region)

    flood = hole_mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 128)
    hole_mask = np.where(flood == 255, 255, 0).astype(np.uint8)
    hole_mask = cv2.dilate(hole_mask, kernel, iterations=1)

    repaired_bgr = cv2.inpaint(img_bgr, hole_mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)

    repaired_rgb = cv2.cvtColor(repaired_bgr, cv2.COLOR_BGR2RGB)
    rgba = np.dstack([repaired_rgb, np.full((h, w), 255, dtype=np.uint8)]).astype(np.float32) / 255.0
    rgba = np.flipud(rgba)

    img_name = "FloorTextureFilled"
    if img_name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[img_name], do_unlink=True)

    bl_img = bpy.data.images.new(img_name, width=w, height=h, alpha=True, float_buffer=False)
    bl_img.pixels = rgba.reshape(-1).tolist()
    bl_img.pack()
    return bl_img


def create_floor_texture_material(name, image_path):
    """创建地板贴图材质（先做地板区域内黑洞修复）"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    output = nodes.new(type="ShaderNodeOutputMaterial")
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    tex = nodes.new(type="ShaderNodeTexImage")

    tex.image = build_floor_texture_with_hole_filling(image_path)
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    bsdf.inputs["Roughness"].default_value = 1.0
    return mat


def apply_planar_uv(obj, width_px, height_px):
    """将对象转成网格并按XY做平面UV，用于整图地板贴图"""
    if obj.type != "CURVE":
        return obj

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.view_layer.objects.active

    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data

    w_m = width_px * SCALE_FACTOR
    h_m = height_px * SCALE_FACTOR

    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            v_idx = mesh.loops[loop_idx].vertex_index
            vx, vy, _ = mesh.vertices[v_idx].co
            u = (vx + w_m / 2.0) / w_m
            v = (vy + h_m / 2.0) / h_m
            uv_layer[loop_idx].uv = (u, v)

    obj.select_set(False)
    return obj


def create_mesh_block(contours, name, height, material, z_base=0.0, offset_xy=(0.0, 0.0)):
    """基于轮廓生成有厚度的3D块（每个轮廓单独对象）"""
    if not contours:
        return []

    created = []
    off_x, off_y = offset_xy
    for idx, contour in enumerate(contours):
        curve_data = bpy.data.curves.new(name=f"{name}_Data_{idx}", type="CURVE")
        curve_data.dimensions = "2D"
        curve_data.fill_mode = "BOTH"
        curve_data.extrude = height / 2.0

        epsilon = 0.001 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        polyline = curve_data.splines.new("POLY")
        polyline.points.add(len(approx) - 1)
        for i, pt in enumerate(approx):
            x, y = pt[0]
            bx = x * SCALE_FACTOR - off_x
            by = -y * SCALE_FACTOR - off_y
            polyline.points[i].co = (bx, by, 0, 1)
        polyline.use_cyclic_u = True

        obj = bpy.data.objects.new(f"{name}_{idx}", curve_data)
        obj.location.z = z_base + (height / 2.0)

        bpy.context.collection.objects.link(obj)
        if material:
            obj.data.materials.append(material)
        created.append(obj)

    return created


def create_wall_mesh_from_hierarchy(contours, hierarchy, name, height, material, z_base=0.0, offset_xy=(0.0, 0.0)):
    """Create wall mesh from contour hierarchy so inner regions remain holes."""
    if contours is None or hierarchy is None:
        return []

    created = []
    off_x, off_y = offset_xy
    hinfo = hierarchy[0]

    for idx, h in enumerate(hinfo):
        parent_idx = h[3]
        if parent_idx != -1:
            continue

        if cv2.contourArea(contours[idx]) <= MIN_AREA:
            continue

        curve_data = bpy.data.curves.new(name=f"{name}_Data_{idx}", type="CURVE")
        curve_data.dimensions = "2D"
        curve_data.fill_mode = "BOTH"
        curve_data.extrude = height / 2.0

        def add_spline_from_contour(contour, expect_ccw):
            epsilon = 0.001 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) < 3:
                return

            signed_area = cv2.contourArea(approx, oriented=True)
            need_reverse = (signed_area < 0) if expect_ccw else (signed_area > 0)
            if need_reverse:
                approx = approx[::-1]

            polyline = curve_data.splines.new("POLY")
            polyline.points.add(len(approx) - 1)
            for i, pt in enumerate(approx):
                x, y = pt[0]
                bx = x * SCALE_FACTOR - off_x
                by = -y * SCALE_FACTOR - off_y
                polyline.points[i].co = (bx, by, 0, 1)
            polyline.use_cyclic_u = True

        # Outer boundary
        add_spline_from_contour(contours[idx], expect_ccw=True)

        # Hole boundaries (children of this outer boundary)
        child_idx = h[2]
        while child_idx != -1:
            if cv2.contourArea(contours[child_idx]) > MIN_AREA:
                add_spline_from_contour(contours[child_idx], expect_ccw=False)
            child_idx = hinfo[child_idx][0]

        obj = bpy.data.objects.new(f"{name}_{idx}", curve_data)
        obj.location.z = z_base + (height / 2.0)
        bpy.context.collection.objects.link(obj)
        if material:
            obj.data.materials.append(material)
        created.append(obj)

    return created


# ================= OpenCV Processing (HSV) =================

def get_hsv_mask(hsv_img, h_range, s_range, v_range):
    """HSV 掩膜辅助函数"""
    lower = np.array([h_range[0], s_range[0], v_range[0]])
    upper = np.array([h_range[1], s_range[1], v_range[1]])
    mask = cv2.inRange(hsv_img, lower, upper)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def refine_wall_mask(mask):
    """Light denoise for wall mask; avoid over-connecting nearby regions."""
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def process():
    init_blender_scene()

    img_bgr = cv2.imread(INPUT_IMAGE_PATH)
    if img_bgr is None:
        raise ValueError(f"Could not read floor plan: {INPUT_IMAGE_PATH}")
    h, w, _ = img_bgr.shape
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    print(f"Image Size: {w}x{h}")

    # Tighten red wall threshold to reduce gray-region false positives.
    mask_r1 = get_hsv_mask(img_hsv, (0, 8), (165, 255), (120, 255))
    mask_r2 = get_hsv_mask(img_hsv, (172, 180), (165, 255), (120, 255))
    mask_wall_hsv = cv2.bitwise_or(mask_r1, mask_r2)

    # Extra guard: keep only pixels where red channel clearly dominates.
    b = img_bgr[:, :, 0].astype(np.int16)
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)
    red_dominance = np.where((r - g >= RED_DOMINANCE_MIN) & (r - b >= RED_DOMINANCE_MIN), 255, 0).astype(np.uint8)
    red_ratio = np.where(r >= RED_RATIO_MIN * np.maximum(g, b), 255, 0).astype(np.uint8)
    red_guard = cv2.bitwise_and(red_dominance, red_ratio)
    mask_wall = cv2.bitwise_and(mask_wall_hsv, red_guard)
    mask_wall = refine_wall_mask(mask_wall)

    mask_win = get_hsv_mask(img_hsv, (125, 160), (50, 255), (50, 255))
    mask_door = get_hsv_mask(img_hsv, (15, 45), (100, 255), (100, 255))

    def extract_contours(mask, retrieval=cv2.RETR_TREE):
        cnts, _ = cv2.findContours(mask, retrieval, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in cnts if cv2.contourArea(c) > MIN_AREA]

    cnts_wall_raw, wall_hierarchy = cv2.findContours(mask_wall, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cnts_wall = [c for c in cnts_wall_raw if cv2.contourArea(c) > MIN_AREA]
    cnts_win = extract_contours(mask_win)
    cnts_door = extract_contours(mask_door)
    floor_contour = np.array(
        [
            [[0, 0]],
            [[w - 1, 0]],
            [[w - 1, h - 1]],
            [[0, h - 1]],
        ],
        dtype=np.int32,
    )
    cnts_floor = [floor_contour]

    print(f"Detected: Walls={len(cnts_wall)}, Windows={len(cnts_win)}, Doors={len(cnts_door)}")

    center_offset = (w * SCALE_FACTOR / 2.0, -h * SCALE_FACTOR / 2.0)
    # 墙体统一刷白，不再随机抽取墙体贴图。
    mat_wall = create_white_wall_material("Mat_Wall_White")

    # 门依旧从门材质目录随机抽取贴图。
    door_tex_path = pick_random_texture(DOOR_TEXTURE_DIR)
    if door_tex_path:
        mat_door = create_door_texture_material("Mat_Door_Texture", door_tex_path)
    else:
        print("[Warning] Falling back to solid gold for door.")
        mat_door = create_pure_color_material("Mat_Door_Gold", (1.0, 0.843, 0.0, 1.0))

    mat_win = create_window_glass_material("Mat_Window_Glass")
    mat_floor = create_floor_texture_material("Mat_Floor_Texture", FLOOR_TEXTURE_IMAGE_PATH)

    setup_camera(w, h)

    create_wall_mesh_from_hierarchy(
        cnts_wall_raw,
        wall_hierarchy,
        "Whole_Walls",
        WALL_HEIGHT,
        mat_wall,
        offset_xy=center_offset,
    )
    create_mesh_block(cnts_win, "Whole_Windows", WINDOW_HEIGHT, mat_win, offset_xy=center_offset)
    create_mesh_block(cnts_door, "Whole_Doors", DOOR_HEIGHT, mat_door, offset_xy=center_offset)

    floor_objs = create_mesh_block(
        cnts_floor,
        "Whole_Floors",
        FLOOR_THICKNESS,
        mat_floor,
        z_base=-FLOOR_THICKNESS,
        offset_xy=center_offset,
    )
    for fobj in floor_objs:
        apply_planar_uv(fobj, w, h)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 128
    scene.cycles.device = "GPU"
    scene.cycles.transparent_max_bounces = 8
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.filepath = os.path.abspath(OUTPUT_IMAGE_PATH)
    scene.render.film_transparent = True

    bpy.ops.export_scene.gltf(
        filepath=os.path.abspath(OUTPUT_GLB_PATH),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )
    print(f"Saved .glb to {OUTPUT_GLB_PATH}")

    print("Rendering...")
    bpy.ops.render.render(write_still=True)
    print("Done.")


if __name__ == "__main__":
    process()
