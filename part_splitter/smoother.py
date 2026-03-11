"""
smoother.py
-----------
Applies boundary-smoothing to a binary segmentation mask so that
exported PNGs do not have jagged / aliased edges.

Technique:
  1. Gaussian blur on the raw mask (float)  →  soft alpha channel
  2. Optional morphological opening/closing to remove noise
  3. Return as uint8 alpha (0-255)
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def smooth_mask(
    mask: np.ndarray,
    blur_radius: float = 2.0,
    morph_iter: int = 1,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Parameters
    ----------
    mask        : H×W bool or uint8 binary mask (0 / 255 or True/False)
    blur_radius : sigma for Gaussian smoothing (pixels)
    morph_iter  : morphological open/close iterations to clean small holes
    threshold   : cut-off for the soft alpha (0.0–1.0)

    Returns
    -------
    alpha : H×W uint8 array in [0, 255]
    """
    # Normalise to float [0, 1]
    if mask.dtype == bool:
        m = mask.astype(np.float32)
    else:
        m = mask.astype(np.float32) / 255.0

    # Morphological clean-up on the hard mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m_hard = (m > 0.5).astype(np.uint8)
    m_hard = cv2.morphologyEx(m_hard, cv2.MORPH_OPEN,  kernel, iterations=morph_iter)
    m_hard = cv2.morphologyEx(m_hard, cv2.MORPH_CLOSE, kernel, iterations=morph_iter)

    # Gaussian blur → soft alpha
    soft = gaussian_filter(m_hard.astype(np.float32), sigma=blur_radius)

    # Re-threshold and remap to [0, 1]
    soft = np.clip((soft - threshold) / (1.0 - threshold), 0.0, 1.0)

    return (soft * 255).astype(np.uint8)


def apply_alpha_to_image(
    image_bgra: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """
    Replace the alpha channel of an BGRA image with the smoothed alpha.

    Parameters
    ----------
    image_bgra : H×W×4 BGRA image
    alpha      : H×W uint8 alpha channel

    Returns
    -------
    H×W×4 BGRA image with the new alpha applied.
    """
    out = image_bgra.copy()
    # Combine with existing alpha (AND logic — never reveal pixels SAM excluded)
    out[:, :, 3] = np.minimum(out[:, :, 3], alpha)
    return out
