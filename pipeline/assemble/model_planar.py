from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch3d.structures import Meshes
from pytorch3d.transforms import so3_exponential_map


class PlanarSilhouetteModel(nn.Module):
    """Optimize an object's pose on the floor plane using silhouette loss only.

    Coordinate convention (Z-up, matching Blender):
        - Camera is above, looking down along -Z.
        - The floor plane is z=0.
        - We optimize translation in the XY plane and rotation around Z.
    """

    def __init__(
        self,
        meshes: Meshes,
        renderer,
        cameras,
        mask: torch.Tensor,
        device: torch.device,
        rotation_speed_mult: float = 8.0,
        silhouette_weight: float = 1.0,
        initial_translation_xy: torch.Tensor | None = None,
        initial_scale: torch.Tensor | float | None = None,
        initial_rotation_yaw: torch.Tensor | float | None = None,
        train_translation: bool = True,
        train_scale: bool = True,
        train_yaw: bool = True,
        target_bbox_xyxy: torch.Tensor | None = None,
        bbox_weight: float = 0.0,
        bbox_softness: float = 20.0,
    ):
        super().__init__()
        self.meshes = meshes
        self.device = device
        self.renderer = renderer
        self.cameras = cameras
        self.rotation_speed_mult = float(rotation_speed_mult)
        self.silhouette_weight = float(silhouette_weight)
        self.bbox_weight = float(bbox_weight)
        self.bbox_softness = float(bbox_softness)

        # Prepare reference mask
        if isinstance(mask, torch.Tensor):
            ref = mask
        else:
            ref = torch.as_tensor(mask)
        ref = ref.to(device=device, dtype=torch.float32)
        if ref.max() > 1:
            ref = ref / 255.0
        self.register_buffer("mask_ref", ref)
        h, w = int(ref.shape[0]), int(ref.shape[1])
        self.image_h = h
        self.image_w = w
        x_coords = torch.arange(w, device=device, dtype=torch.float32)
        y_coords = torch.arange(h, device=device, dtype=torch.float32)
        self.register_buffer("x_coords", x_coords)
        self.register_buffer("y_coords", y_coords)

        if target_bbox_xyxy is None:
            self.register_buffer("target_bbox_xyxy", None)
        else:
            tb = torch.as_tensor(target_bbox_xyxy, device=device, dtype=torch.float32)
            if tb.numel() != 4:
                raise ValueError("target_bbox_xyxy must have 4 elements: [x0,y0,x1,y1]")
            self.register_buffer("target_bbox_xyxy", tb.reshape(4))

        verts = meshes.verts_list()[0]
        faces = meshes.faces_list()[0]
        self.register_buffer("base_verts", verts)
        self.register_buffer("faces", faces)
        self.textures = meshes.textures

        # Pivot at center of XY footprint, bottom in Z
        mins = verts.min(dim=0).values
        maxs = verts.max(dim=0).values
        pivot = torch.tensor(
            [(mins[0] + maxs[0]) / 2.0, (mins[1] + maxs[1]) / 2.0, mins[2]],
            device=device,
            dtype=verts.dtype,
        )
        self.register_buffer("pivot", pivot)
        self.register_buffer("base_verts_centered", verts - pivot)

        # Parameters: XY translation on floor, yaw around Z, uniform scale
        self.translation_xy = nn.Parameter(torch.zeros(1, 2, device=device))
        self.rotation_yaw = nn.Parameter(torch.zeros(1, device=device))
        self.scale = nn.Parameter(torch.ones(1, 1, device=device))

        with torch.no_grad():
            if initial_translation_xy is not None:
                t = torch.as_tensor(initial_translation_xy, device=device, dtype=self.translation_xy.dtype)
                if t.numel() != 2:
                    raise ValueError("initial_translation_xy must have 2 elements")
                self.translation_xy.copy_(t.reshape(1, 2))

            if initial_scale is not None:
                s = torch.as_tensor(initial_scale, device=device, dtype=self.scale.dtype)
                if s.numel() != 1:
                    raise ValueError("initial_scale must have exactly 1 element")
                self.scale.copy_(s.reshape(1, 1))

            if initial_rotation_yaw is not None:
                r = torch.as_tensor(initial_rotation_yaw, device=device, dtype=self.rotation_yaw.dtype)
                if r.numel() != 1:
                    raise ValueError("initial_rotation_yaw must have exactly 1 element")
                self.rotation_yaw.copy_(r.reshape(1))

        self.translation_xy.requires_grad_(bool(train_translation))
        self.scale.requires_grad_(bool(train_scale))
        self.rotation_yaw.requires_grad_(bool(train_yaw))

    def forward(self):
        # Scale
        verts = self.base_verts_centered * self.scale

        # Yaw rotation around Z
        yaw_scaled = (self.rotation_yaw * self.rotation_speed_mult).reshape(1, 1)
        axis_angle = torch.cat([
            torch.zeros(1, 2, device=self.device),
            yaw_scaled,
        ], dim=1)
        R = so3_exponential_map(axis_angle)[0]
        verts = (R @ verts.T).T

        # Translate on floor (z fixed to 0)
        t = torch.cat(
            [
                self.translation_xy[:, 0:1],
                self.translation_xy[:, 1:2],
                torch.zeros(1, 1, device=self.device),
            ],
            dim=1,
        )
        verts = verts + t + torch.tensor(
            [self.pivot[0], self.pivot[1], 0.0], device=self.device, dtype=verts.dtype
        )

        current_mesh = Meshes(
            verts=[verts],
            faces=[self.faces],
            textures=self.textures,
        )

        image = self.renderer(meshes_world=current_mesh)
        P = image[..., 3].squeeze(0).squeeze(0).clamp(0.0, 1.0)

        T = self.mask_ref
        T = (T > 0.5).float() if T.max() > 1 else T

        dice = 1 - (2 * (P * T).sum() + 1e-6) / (P.sum() + T.sum() + 1e-6)
        bce = F.binary_cross_entropy(P, T)
        loss_sil = 0.75 * dice + 0.25 * bce

        loss_bbox = torch.tensor(0.0, device=self.device)
        if self.target_bbox_xyxy is not None and self.bbox_weight > 0.0:
            eps = 1e-6
            px = P.sum(dim=0) + eps
            py = P.sum(dim=1) + eps

            px = px / px.sum()
            py = py / py.sum()
            log_px = torch.log(px)
            log_py = torch.log(py)
            k = self.bbox_softness

            x_left = -torch.logsumexp(log_px - k * self.x_coords, dim=0) / k
            x_right = torch.logsumexp(log_px + k * self.x_coords, dim=0) / k
            y_top = -torch.logsumexp(log_py - k * self.y_coords, dim=0) / k
            y_bottom = torch.logsumexp(log_py + k * self.y_coords, dim=0) / k

            pred_bbox = torch.stack([x_left, y_top, x_right, y_bottom], dim=0)
            loss_bbox = F.smooth_l1_loss(pred_bbox, self.target_bbox_xyxy, reduction="mean")

        total = self.silhouette_weight * loss_sil + self.bbox_weight * loss_bbox
        return total, current_mesh, P
