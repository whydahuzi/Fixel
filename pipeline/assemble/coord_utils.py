from typing import Tuple

import numpy as np


def B2P(B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a Blender 4x4 matrix to a PyTorch3D rotation and translation.

    Copied (minimally) from src/utils/global_utils.py to keep this tool self-contained.
    """
    B2P_R1 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
    B2P_R2 = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64)
    B2P_T = np.array([[-1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    R = B2P_R1 @ B[:3, :3] @ B2P_R2
    T = B2P_T @ B[:3, 3] @ R
    return R, T
