from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from pytorch3d.renderer import PerspectiveCameras, FoVPerspectiveCameras, look_at_view_transform

from coord_utils import B2P


def calibrate_cameras_from_npz(
    camera_npz_path: str,
    width: int,
    height: int,
    device: torch.device,
) -> Tuple[PerspectiveCameras, torch.Tensor, torch.Tensor, float]:
    """Create PyTorch3D pixel-space PerspectiveCameras from a saved .npz.

    Expects fields: extrinsic (4x4), focal (float pixels), image_size (w,h or [w,h]).

    Returns: cameras, R (1,3,3), T (1,3), focal_px_new
    """
    data = np.load(camera_npz_path)

    ext = data["extrinsic"].astype(np.float64)
    R_np, T_np = B2P(ext)
    R = torch.from_numpy(R_np).float().to(device).unsqueeze(0)
    T = torch.from_numpy(T_np).float().to(device).unsqueeze(0)

    orig_w, orig_h = data["image_size"]
    focal_px_orig = float(data["focal"])

    # Scale focal to current render resolution (keep vertical FOV consistent)
    scale = float(height) / float(orig_h)
    focal_px_new = focal_px_orig * scale

    focal_length_screen = torch.tensor([[focal_px_new, focal_px_new]], device=device).float()
    principal_point_screen = torch.tensor(
        [[width / 2.0, height / 2.0]], device=device
    ).float()

    cameras = PerspectiveCameras(
        device=device,
        focal_length=focal_length_screen,
        principal_point=principal_point_screen,
        R=R,
        T=T,
        in_ndc=False,
        image_size=((height, width),),
    )

    return cameras, R, T, focal_px_new


def make_top_view_cameras(
    device: torch.device,
    dist: float = 2.7,
    elev: float = 90.0,
    azim: float = 0.0,
):
    """Fallback camera when no camera.npz is available.

    This creates a fixed top-down view looking at the origin.
    Use dist/elev/azim to match your mask convention.
    """
    R, T = look_at_view_transform(dist=dist, elev=elev, azim=azim)
    cameras = FoVPerspectiveCameras(device=device, R=R, T=T)
    return cameras, R, T
