from __future__ import annotations

import os
import logging
import trimesh
import torch
from pytorch3d.io import IO
from pytorch3d.io.experimental_gltf_io import MeshGlbFormat
from pytorch3d.structures import Meshes


# def load_glb_mesh(glb_path: str, device: torch.device) -> Meshes:
#     if not os.path.exists(glb_path):
#         raise FileNotFoundError(f"GLB not found: {glb_path}")

#     io = IO()
#     io.register_meshes_format(MeshGlbFormat())
#     mesh = io.load_mesh(glb_path, load_textures=True, device=device)
#     if not isinstance(mesh, Meshes):
#         raise RuntimeError(f"Unexpected mesh type from IO.load_mesh: {type(mesh)}")
#     return mesh
def load_glb_mesh(glb_path, device):
    # 使用 trimesh 加载（trimesh 更加鲁棒，能处理各种变态格式）
    scene_or_mesh = trimesh.load(glb_path, force='mesh')

    # 获取唯一的 mesh (如果是 scene 则合并)
    if isinstance(scene_or_mesh, trimesh.Scene):
        mesh_tm = scene_or_mesh.dump(concatenate=True)
    else:
        mesh_tm = scene_or_mesh
    # 提取 顶点和面 转换为 PyTorch3D 格式
    verts = torch.tensor(mesh_tm.vertices, dtype=torch.float32, device=device)
    faces = torch.tensor(mesh_tm.faces, dtype=torch.int64, device=device)

    # 创建 PyTorch3D Meshes 对象
    mesh = Meshes(verts=[verts], faces=[faces])
    return mesh

def save_glb_mesh(glb_dir: str, model_name: str, mesh: Meshes) -> str:
    os.makedirs(glb_dir, exist_ok=True)
    out_path = os.path.join(glb_dir, f"{model_name}.glb")

    io = IO()
    io.register_meshes_format(MeshGlbFormat())
    io.save_mesh(data=mesh.detach(), path=out_path, include_textures=True)

    logging.info(f"Saved GLB: {out_path}")
    return out_path
