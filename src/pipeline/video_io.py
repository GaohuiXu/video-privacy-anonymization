"""Video frame I/O, resolution capping, coarse mask union, and RGB/BGR helpers."""
import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils

from pipeline.anonymize import coarse_mask
from pipeline.skeleton import draw_dwpose_body

GRAY = 128


def gen_size_480p(h: int, w: int, max_side: int = 832, max_area: int = 480 * 832):
    """Compute 16-divisible (H, W) capped by both max_side and 480p area budget (prevents OOM on 1:1 / 4:3 / portrait)."""
    sc = min(max_side / max(h, w), (max_area / float(max(1, h * w))) ** 0.5)
    H = max(256, int(round(h * sc / 16.0)) * 16)
    W = max(256, int(round(w * sc / 16.0)) * 16)
    while H * W > max_area:
        if H >= W:
            H -= 16
        else:
            W -= 16
    return H, W


def to_orig_bgr(rgb01: np.ndarray, w: int, h: int) -> np.ndarray:
    """Convert float [0, 1] RGB model frame back to uint8 BGR resized to original (w, h)."""
    u8 = (np.clip(rgb01, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return cv2.resize(cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_AREA)


def read_window(video_path: str, src_frames):
    """Read specific frame indices from a video in BGR (honors OpenCV rotation metadata)."""
    cap = cv2.VideoCapture(video_path)
    wanted, got, i = set(src_frames), {}, 0
    last = max(src_frames)
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            got[i] = frame
        i += 1
    cap.release()
    return [got[idx] for idx in src_frames]


def coarse_union(masks, boxes, h: int, w: int) -> np.ndarray:
    """Compute union of coarse dilated masks across all persons in a frame."""
    m = np.zeros((h, w), dtype=bool)
    for rle, box in zip(masks, boxes):
        m |= coarse_mask(mask_utils.decode(rle).astype(bool), box[3])
    return m


def pose_map_body17(anns, h: int, w: int, H: int, W: int, colors: str = "vace") -> np.ndarray:
    """Render COCO-17 OpenPose/DWPose body skeleton on a 1024-short-side canvas and resize to (H, W)."""
    k = 1024.0 / min(h, w)
    Hc = int(round(h * k / 64.0)) * 64
    Wc = int(round(w * k / 64.0)) * 64
    sx, sy = Wc / float(w), Hc / float(h)
    people = []
    for a in anns:
        if a.get("num_keypoints", 0) <= 0:
            continue
        kp = np.asarray(a["keypoints"], dtype=np.float32).reshape(17, 3).copy()
        kp[:, 0] *= sx
        kp[:, 1] *= sy
        people.append(kp.reshape(-1))
    canvas = np.zeros((Hc, Wc, 3), dtype=np.uint8)
    if people:
        draw_dwpose_body(canvas, people, flip_rb=(colors == "vace"), stickwidth=4)
    return cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)


def structhuman(frame_bgr, masks, people_kpts, H: int, W: int, union=None):
    """Build baseline gray-mask + body skeleton condition frame (used for V-JEPA 2 baseline versions)."""
    h, w = frame_bgr.shape[:2]
    up = cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_CUBIC)
    if union is not None:
        m = np.asarray(union, dtype=bool)
    else:
        m = np.zeros((h, w), dtype=bool)
        for rle in masks:
            m |= mask_utils.decode(rle).astype(bool)
    m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    cond = up.copy()
    cond[m] = GRAY
    anns = [
        {"keypoints": list(k), "num_keypoints": int((np.asarray(k).reshape(17, 3)[:, 2] > 0).sum())}
        for k in people_kpts
    ]
    pose = pose_map_body17(anns, h, w, H, W, "vace")
    on = pose.max(axis=2) > 0
    cond[on] = pose[on]
    return cond, up


def to_model_video(frames_bgr) -> torch.Tensor:
    """Convert list of equal-sized BGR frames to (1, 3, T, H, W) float32 tensor in [-1, 1]."""
    x = np.stack([f[:, :, ::-1] for f in frames_bgr]).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(x).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
