"""
splitter.py
-----------
Main entry point for the character-parts segmentation pipeline.

Usage
-----
    python -m part_splitter.splitter --image character.png --output ./output

Steps
-----
1. Load image.
2. Run SAM automatic-mask generation on the full image.
3. Filter out the background mask (largest / touching border).
4. Heuristically label each remaining mask.
5. Smooth each mask's alpha channel.
6. Export each part as a transparent PNG.
7. Write parts.json with coordinate metadata.

SAM checkpoint download
-----------------------
    # SAM ViT-H (best quality, ~2.5 GB):
    wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

    # SAM ViT-B (lighter, ~375 MB):
    wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
"""

import argparse
import pathlib
import sys

import cv2
import numpy as np
from PIL import Image

from .smoother import smooth_mask, apply_alpha_to_image
from .utils import infer_part_label, mask_bbox, save_parts_json


# ── SAM loader ───────────────────────────────────────────────────────────────

def _load_sam(checkpoint: str, model_type: str, device: str):
    """Load SAM and return an AutomaticMaskGenerator."""
    try:
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    except ImportError:
        print(
            "[ERROR] segment_anything is not installed.\n"
            "  pip install git+https://github.com/facebookresearch/segment-anything.git\n"
            "  (or: pip install segment-anything)",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"[splitter] Loading SAM ({model_type}) from {checkpoint} on {device}…")
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to(device=device)

    generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,          # denser grid → more small parts found
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=500,    # ignore tiny noise regions
    )
    return generator


# ── Background detection ─────────────────────────────────────────────────────

def _is_background(mask: np.ndarray, img_h: int, img_w: int) -> bool:
    """
    A mask is considered background if it:
    - Covers more than 55 % of the image, OR
    - Touches all four borders of the image.
    """
    area_ratio = mask.sum() / (img_h * img_w)
    if area_ratio > 0.55:
        return True

    touches_top    = mask[0, :].any()
    touches_bottom = mask[-1, :].any()
    touches_left   = mask[:, 0].any()
    touches_right  = mask[:, -1].any()
    if touches_top and touches_bottom and touches_left and touches_right:
        return True

    return False


# ── Core pipeline ─────────────────────────────────────────────────────────────

def segment_character(
    image_path: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    checkpoint: str = "sam_vit_h_4b8939.pth",
    model_type: str = "vit_h",
    device: str = "cpu",
    blur_radius: float = 2.0,
    morph_iter: int = 1,
) -> list[dict]:
    """
    Full segmentation pipeline.

    Parameters
    ----------
    image_path  : Path to the input character image (PNG / JPG).
    output_dir  : Directory where parts PNGs and parts.json are saved.
    checkpoint  : Path to SAM weight file.
    model_type  : "vit_h" | "vit_l" | "vit_b"
    device      : "cuda" | "cpu"
    blur_radius : Gaussian sigma for edge smoothing.
    morph_iter  : Morphological iterations for noise removal.

    Returns
    -------
    List of part metadata dicts (same as saved in parts.json).
    """
    image_path = pathlib.Path(image_path)
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load image ─────────────────────────────────────────────────────
    print(f"[splitter] Loading image: {image_path}")
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_h, img_w = img_bgr.shape[:2]

    # If the source image already has alpha, keep it for later compositing
    src_pil = Image.open(image_path).convert("RGBA")

    # ── 2. Run SAM ────────────────────────────────────────────────────────
    generator = _load_sam(checkpoint, model_type, device)
    print("[splitter] Running automatic mask generation (this may take a while)…")
    masks_data = generator.generate(img_rgb)
    print(f"[splitter] SAM produced {len(masks_data)} raw masks.")

    # Sort by area descending so large masks are processed first
    masks_data.sort(key=lambda m: m["area"], reverse=True)

    # ── 3. Filter & label ─────────────────────────────────────────────────
    parts_meta: list[dict] = []
    used_labels: list[str] = []

    for idx, m in enumerate(masks_data):
        raw_mask: np.ndarray = m["segmentation"]  # bool H×W

        if _is_background(raw_mask, img_h, img_w):
            print(f"  mask {idx:03d}: skipped (background)")
            continue

        label = infer_part_label(raw_mask, img_h, img_w, used_labels)
        used_labels.append(label)

        # ── 4. Smooth ──────────────────────────────────────────────────
        alpha = smooth_mask(
            raw_mask,
            blur_radius=blur_radius,
            morph_iter=morph_iter,
        )

        # ── 5. Crop to bounding box ────────────────────────────────────
        bbox = mask_bbox(alpha)
        if bbox["w"] == 0 or bbox["h"] == 0:
            print(f"  mask {idx:03d} ({label}): skipped (empty after smoothing)")
            continue

        x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]

        # Build RGBA crop
        src_np = np.array(src_pil)  # H×W×4 RGBA
        cropped_rgba = src_np[y : y + h, x : x + w].copy()
        alpha_crop   = alpha[y : y + h, x : x + w]

        # Apply smoothed alpha
        cropped_rgba[:, :, 3] = np.minimum(cropped_rgba[:, :, 3], alpha_crop)

        # ── 6. Save PNG ────────────────────────────────────────────────
        out_file = output_dir / f"{label}.png"
        # If label already used (shouldn't happen due to _unique but just in case)
        if out_file.exists():
            stem_count = sum(1 for p in output_dir.glob(f"{label}*.png"))
            out_file = output_dir / f"{label}_{stem_count + 1}.png"

        Image.fromarray(cropped_rgba, "RGBA").save(str(out_file))
        print(f"  mask {idx:03d} ({label}): saved → {out_file.name}")

        # ── 7. Collect metadata ────────────────────────────────────────
        ys, xs = np.where(raw_mask)
        centroid_x = int(xs.mean())
        centroid_y = int(ys.mean())

        parts_meta.append(
            {
                "label":    label,
                "file":     out_file.name,
                "bbox":     {"x": x, "y": y, "w": w, "h": h},
                "centroid": {"x": centroid_x, "y": centroid_y},
                # full-image size for the viewer to know the canvas dimensions
                "canvas":   {"w": img_w, "h": img_h},
            }
        )

    # ── 8. Write JSON ──────────────────────────────────────────────────────
    json_path = output_dir / "parts.json"
    save_parts_json(parts_meta, json_path)

    print(f"\n[splitter] Done!  {len(parts_meta)} parts → {output_dir}")
    return parts_meta


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Split a character image into Live2D-ready transparent parts using SAM."
    )
    p.add_argument("--image",      required=True,                  help="Input character image path")
    p.add_argument("--output",     default="output",               help="Output directory  (default: ./output)")
    p.add_argument("--checkpoint", default="sam_vit_h_4b8939.pth", help="SAM checkpoint file")
    p.add_argument("--model-type", default="vit_h",
                   choices=["vit_h", "vit_l", "vit_b"],            help="SAM model type")
    p.add_argument("--device",     default="cpu",
                   choices=["cpu", "cuda"],                        help="Inference device")
    p.add_argument("--blur",       type=float, default=2.0,        help="Edge-smoothing Gaussian sigma")
    p.add_argument("--morph-iter", type=int,   default=1,          help="Morphological clean-up iterations")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    segment_character(
        image_path=args.image,
        output_dir=args.output,
        checkpoint=args.checkpoint,
        model_type=args.model_type,
        device=args.device,
        blur_radius=args.blur,
        morph_iter=args.morph_iter,
    )
