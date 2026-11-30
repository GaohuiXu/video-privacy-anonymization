"""Low-level region anonymization primitives (coarse mask dilation, blur, pixelation, baseline transforms)."""
import cv2
import numpy as np
from pycocotools import mask as mask_utils

from pipeline.skeleton import draw_openpose

FACE_SIGMA_DIV = {"face_blur_l": 40, "face_blur_h": 12}
BODY_SIGMA_DIV = {"body_blur_l": 60, "body_blur_h": 20}
PIXEL_BLOCK_DIV = {"pixelate_l": 16, "pixelate_h": 8}
GRAY = (128, 128, 128)


def ann_mask(ann, h: int, w: int) -> np.ndarray:
    """Decode COCO polygon or RLE segmentation into a boolean mask."""
    seg = ann["segmentation"]
    if isinstance(seg, list):
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    elif isinstance(seg["counts"], list):
        rle = mask_utils.frPyObjects(seg, h, w)
    else:
        rle = seg
    return mask_utils.decode(rle).astype(bool)


def coarse_mask(mask: np.ndarray, box_h: float) -> np.ndarray:
    """Dilate a fine person mask outward by max(5 px, 4% of person box height) to cover hair and clothing edges."""
    r = max(5, int(box_h * 0.04))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def face_box(ann, h: int, w: int):
    """Infer square face box (x0, y0, x1, y1) from COCO-17 facial keypoints (nose, eyes, ears)."""
    k = np.asarray(ann["keypoints"], np.float32).reshape(17, 3)
    labeled = k[:5, 2] > 0
    if labeled.sum() < 2:
        return None
    pts = k[:5][labeled, :2]
    if k[3, 2] > 0 and k[4, 2] > 0:
        side = 1.3 * np.linalg.norm(k[3, :2] - k[4, :2])
    elif k[1, 2] > 0 and k[2, 2] > 0:
        side = 2.6 * np.linalg.norm(k[1, :2] - k[2, :2])
    else:
        side = 3.0 * max(np.linalg.norm(p - q) for p in pts for q in pts)
    side = float(np.clip(side, 12, max(ann["bbox"][2], ann["bbox"][3])))
    cx, cy = pts.mean(axis=0)
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def region_box(region: np.ndarray, margin: int):
    """Bounding box of boolean mask expanded by margin pixels, clipped to image bounds."""
    h, w = region.shape
    ys, xs = np.where(region)
    return (
        max(0, int(xs.min()) - margin),
        max(0, int(ys.min()) - margin),
        min(w, int(xs.max()) + 1 + margin),
        min(h, int(ys.max()) + 1 + margin),
    )


def blur_in(img: np.ndarray, region: np.ndarray, sigma: float):
    """Apply Gaussian blur in-place strictly inside region (computed on a 3*sigma padded crop)."""
    if not region.any():
        return
    x0, y0, x1, y1 = region_box(region, int(3 * sigma) + 1)
    crop = img[y0:y1, x0:x1]
    blurred = cv2.GaussianBlur(crop, (0, 0), sigmaX=max(sigma, 0.5))
    m = region[y0:y1, x0:x1]
    crop[m] = blurred[m]


def pixelate_in(img: np.ndarray, region: np.ndarray, block: float):
    """Apply block pixelation in-place strictly inside region."""
    if not region.any():
        return
    x0, y0, x1, y1 = region_box(region, 0)
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    block = max(block, 1.0)
    small = cv2.resize(crop, (max(1, round(cw / block)), max(1, round(ch / block))), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (cw, ch), interpolation=cv2.INTER_NEAREST)
    m = region[y0:y1, x0:x1]
    crop[m] = big[m]


def apply_method(method: str, img: np.ndarray, people):
    """Apply a named baseline anonymization method to a copy of img."""
    out = img.copy()
    h, w = img.shape[:2]
    if method in FACE_SIGMA_DIV:
        for ann, _ in people:
            box = None if ann["iscrowd"] else face_box(ann, h, w)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            region = np.zeros((h, w), bool)
            region[y0:y1, x0:x1] = True
            blur_in(out, region, sigma=(x1 - x0) / FACE_SIGMA_DIV[method])
    elif method in BODY_SIGMA_DIV:
        for ann, cm in people:
            blur_in(out, cm, sigma=ann["bbox"][3] / BODY_SIGMA_DIV[method])
    elif method in PIXEL_BLOCK_DIV:
        for ann, cm in people:
            pixelate_in(out, cm, block=ann["bbox"][3] / PIXEL_BLOCK_DIV[method])
    elif method == "black":
        for _, cm in people:
            out[cm] = 0
    elif method == "gray_skeleton":
        for _, cm in people:
            out[cm] = GRAY
        draw_openpose(out, [a["keypoints"] for a, _ in people if not a["iscrowd"] and a["num_keypoints"] > 0])
    else:
        raise ValueError(f"Unknown anonymization method: {method}")
    return out
