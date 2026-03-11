"""
utils.py
--------
Shared helpers: label inference, bounding-box computation, JSON serialisation.
"""

import json
import pathlib
from typing import Any

import cv2
import numpy as np


# ── Part classification heuristics ──────────────────────────────────────────
# We guess part names from the mask's position/size relative to the full image.

PART_ORDER = [
    "background",
    "body",
    "face",
    "hair_back",
    "hair_front",
    "eyebrow_l",
    "eyebrow_r",
    "eye_l",
    "eye_r",
    "nose",
    "mouth",
    "ear_l",
    "ear_r",
    "neck",
    "accessory",
    "other",
]


def infer_part_label(
    mask: np.ndarray,
    img_h: int,
    img_w: int,
    existing_labels: list[str],
) -> str:
    """
    Heuristically assign a part label from mask geometry.

    Rules (rough):
    - Very large mask (>60% area) → background
    - Upper third of image, wide → hair_back / hair_front
    - Upper third, medium centred → face
    - Small, in upper-face zone → eye / eyebrow
    - Small, lower-face zone → mouth / nose
    - Lower 2/3, large → body
    """
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return _unique("other", existing_labels)

    area_ratio = len(ys) / (img_h * img_w)
    cy = ys.mean() / img_h  # normalised centroid y (0=top)
    cx = xs.mean() / img_w  # normalised centroid x (0=left)
    width_ratio = (xs.max() - xs.min()) / img_w
    height_ratio = (ys.max() - ys.min()) / img_h

    if area_ratio > 0.55:
        return _unique("background", existing_labels)

    if cy < 0.35:
        if width_ratio > 0.5:
            cand = "hair_back" if "hair_back" not in existing_labels else "hair_front"
            return _unique(cand, existing_labels)
        if area_ratio > 0.05:
            return _unique("face", existing_labels)
        if cx < 0.45:
            cand = "eye_l" if "eye_l" not in existing_labels else "eyebrow_l"
        else:
            cand = "eye_r" if "eye_r" not in existing_labels else "eyebrow_r"
        return _unique(cand, existing_labels)

    if 0.35 <= cy < 0.55:
        if area_ratio < 0.02:
            return _unique("nose", existing_labels)
        if area_ratio < 0.04:
            return _unique("mouth", existing_labels)
        return _unique("face", existing_labels)

    # lower part
    if area_ratio > 0.10:
        return _unique("body", existing_labels)

    return _unique("other", existing_labels)


def _unique(label: str, existing: list[str]) -> str:
    """Append a numeric suffix if the label already exists."""
    if label not in existing:
        return label
    i = 2
    while f"{label}_{i}" in existing:
        i += 1
    return f"{label}_{i}"


# ── Bounding box ─────────────────────────────────────────────────────────────

def mask_bbox(mask: np.ndarray) -> dict[str, int]:
    """Return {x, y, w, h} bounding box of the non-zero region."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return {"x": 0, "y": 0, "w": 0, "h": 0}
    x, y = int(xs.min()), int(ys.min())
    w = int(xs.max()) - x + 1
    h = int(ys.max()) - y + 1
    return {"x": x, "y": y, "w": w, "h": h}


# ── JSON output ───────────────────────────────────────────────────────────────

def save_parts_json(parts_meta: list[dict[str, Any]], out_path: pathlib.Path) -> None:
    """
    Write a JSON file describing all exported parts.

    Schema per entry:
    {
        "label":    "eye_l",
        "file":     "eye_l.png",
        "bbox":     {"x": 120, "y": 80, "w": 60, "h": 40},
        "centroid": {"x": 150, "y": 100},
        "order":    3          // suggested layer order (lower = further back)
    }
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Assign layer order
    for meta in parts_meta:
        label_base = meta["label"].split("_")[0]
        try:
            order = PART_ORDER.index(label_base)
        except ValueError:
            order = len(PART_ORDER)
        meta["order"] = order

    parts_meta.sort(key=lambda m: m["order"])

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"parts": parts_meta}, f, ensure_ascii=False, indent=2)

    print(f"[utils] Saved parts JSON → {out_path}")
