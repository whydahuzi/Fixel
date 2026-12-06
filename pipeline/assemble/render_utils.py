from __future__ import annotations

import numpy as np
import torch
from typing import Dict

from pytorch3d.renderer import (
    BlendParams,
    HardPhongShader,
    MeshRasterizer,
    MeshRenderer,
    PointLights,
    RasterizationSettings,
    SoftSilhouetteShader,
)


QUALITY_PRESETS: Dict[str, Dict[str, float]] = {
    "fast": {
        "silhouette_faces_per_pixel": 20,
        "phong_faces_per_pixel": 8,
        "silhouette_bin_scale": 1.0,
        "phong_bin_scale": 0.75,
        "max_faces_per_bin": 100000,
    },
    "balanced": {
        "silhouette_faces_per_pixel": 36,
        "phong_faces_per_pixel": 12,
        "silhouette_bin_scale": 1.0,
        "phong_bin_scale": 1.0,
        "max_faces_per_bin": 120000,
    },
    "high": {
        "silhouette_faces_per_pixel": 64,
        "phong_faces_per_pixel": 16,
        "silhouette_bin_scale": 1.25,
        "phong_bin_scale": 1.1,
        "max_faces_per_bin": 160000,
    },
    "ultra": {
        "silhouette_faces_per_pixel": 96,
        "phong_faces_per_pixel": 24,
        "silhouette_bin_scale": 1.5,
        "phong_bin_scale": 1.25,
        "max_faces_per_bin": 220000,
    },
}


def initialize_renderer(
    cameras,
    sigma: float,
    gamma: float,
    width: int,
    height: int,
    device: torch.device,
    quality: str = "high",
):
    if cameras is None:
        raise ValueError("cameras not provided")

    quality_key = str(quality).lower()
    if quality_key not in QUALITY_PRESETS:
        quality_key = "high"
    q = QUALITY_PRESETS[quality_key]

    blend_params = BlendParams(sigma=sigma, gamma=gamma)

    silhouette_raster_settings = RasterizationSettings(
        image_size=(height, width),
        blur_radius=np.log(1.0 / 1e-4 - 1.0) * blend_params.sigma * float(q["silhouette_bin_scale"]),
        faces_per_pixel=int(q["silhouette_faces_per_pixel"]),
        max_faces_per_bin=int(q["max_faces_per_bin"]),
    )

    phong_raster_settings = RasterizationSettings(
        image_size=(height, width),
        blur_radius=0.0,
        faces_per_pixel=int(q["phong_faces_per_pixel"]),
        max_faces_per_bin=int(float(q["max_faces_per_bin"]) * float(q["phong_bin_scale"])),
    )

    silhouette_renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=silhouette_raster_settings),
        shader=SoftSilhouetteShader(blend_params=blend_params),
    )

    lights = PointLights(device=device, location=((2.0, 2.0, -2.0),))
    phong_renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=phong_raster_settings),
        shader=HardPhongShader(device=device, cameras=cameras, lights=lights),
    )

    return silhouette_renderer, phong_renderer
