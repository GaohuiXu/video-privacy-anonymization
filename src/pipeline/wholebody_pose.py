"""WholeBody-no-face (body 17 + feet 6 + hands 42, ZERO 68-pt face contour) pose extraction and rendering.

Privacy hard guardrail (NEVER remove):
  COCO-WholeBody 133 keypoint layout:
    0..16   : COCO 17 body keypoints (head orientation only, no facial contour)
    17..22  : 6 foot keypoints
    23..90  : 68 facial contour/landmark keypoints -> HARD-ZEROED at extraction and asserted == 0.0
    91..111 : 21 left-hand keypoints
    112..132: 21 right-hand keypoints
"""
import os

import cv2
import numpy as np
from PIL import Image

from pipeline.paths import DWPOSE_ONNX
from pipeline.skeleton import draw_dwpose_body, draw_feet, draw_hands

# Hard privacy constant: 68-pt facial contour slice must never be kept or rendered
FACE_CONTOUR_SLICE = slice(23, 91)


class WholeBodyPoseExtractor:
    """Apache-2.0 DWPose (dw-ll_ucoco_384.onnx) extractor with hard 68-pt face contour zeroing."""

    def __init__(self, onnx_path: str = DWPOSE_ONNX, device: str = "cuda"):
        from rtmlib import RTMPose
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"DWPose ONNX not found: {onnx_path}")
        self.model = RTMPose(
            onnx_model=onnx_path,
            model_input_size=(288, 384),
            backend="onnxruntime",
            device=device,
        )

    def extract_frame(self, bgr: np.ndarray, bboxes_xywh=None):
        """Extract 133 keypoints on a BGR frame with indices 23..90 hard-zeroed and asserted."""
        if bboxes_xywh is not None and len(bboxes_xywh) > 0:
            bboxes_xyxy = [[float(x), float(y), float(x + w), float(y + h)] for (x, y, w, h) in bboxes_xywh]
            kpts, scores = self.model(bgr, bboxes=bboxes_xyxy)
        else:
            kpts, scores = self.model(bgr)
        kpts = np.asarray(kpts, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32)
        if kpts.ndim == 2:
            kpts = kpts[None, ...]
            scores = scores[None, ...]
        if kpts.shape[0] > 0:
            # Hard privacy invariant: zero out all 68 facial contour landmarks at extraction time
            kpts[:, FACE_CONTOUR_SLICE, :] = 0.0
            scores[:, FACE_CONTOUR_SLICE] = 0.0
            assert float(scores[:, FACE_CONTOUR_SLICE].max()) == 0.0, "68-pt facial landmarks must remain strictly zero"
        return kpts, scores


def pose_map_wholebody_no_face(
    kpts_133: np.ndarray,
    scores_133: np.ndarray,
    h: int,
    w: int,
    H: int,
    W: int,
    colors: str = "standard",
    stick: int = 2,
    body_thr: float = 0.3,
    foot_thr: float = 0.3,
    hand_thr: float = 0.3,
    draw_feet_flag: bool = True,
    draw_hands_flag: bool = True,
) -> np.ndarray:
    """Render 65-pt WholeBody-no-face skeleton on a 1024-short-side black canvas and resize to (H, W)."""
    k = 1024.0 / min(h, w)
    Hc = int(round(h * k / 64.0)) * 64
    Wc = int(round(w * k / 64.0)) * 64
    sx, sy = Wc / float(w), Hc / float(h)

    people_body = []
    people_feet = []
    all_hands = []

    n_people = 0 if kpts_133 is None else len(kpts_133)
    for pi in range(n_people):
        kp = np.asarray(kpts_133[pi], dtype=np.float32)
        sc = np.asarray(scores_133[pi], dtype=np.float32)
        if kp.shape[0] < 133:
            continue

        body = np.zeros((17, 3), dtype=np.float32)
        body[:, 0] = kp[:17, 0] * sx
        body[:, 1] = kp[:17, 1] * sy
        body[:, 2] = (sc[:17] >= body_thr).astype(np.float32)
        people_body.append(body.reshape(-1))

        feet = np.zeros((6, 3), dtype=np.float32)
        feet[:, 0] = kp[17:23, 0] * sx
        feet[:, 1] = kp[17:23, 1] * sy
        feet[:, 2] = (sc[17:23] >= foot_thr).astype(np.float32)
        people_feet.append(feet)

        # Hands 21+21 (91..132); strictly skip 23..90 facial contour
        for sl in (slice(91, 112), slice(112, 133)):
            hand = np.zeros((21, 3), dtype=np.float32)
            hand[:, 0] = kp[sl, 0] * sx
            hand[:, 1] = kp[sl, 1] * sy
            hand[:, 2] = (sc[sl] >= hand_thr).astype(np.float32)
            if hand[:, 2].sum() >= 3:
                all_hands.append(hand)

    canvas = np.zeros((Hc, Wc, 3), dtype=np.uint8)
    if draw_feet_flag and people_body:
        draw_feet(canvas, people_body, people_feet, stickwidth=max(2, int(3 * stick)))
    if people_body:
        draw_dwpose_body(canvas, people_body, flip_rb=(colors == "vace"), stickwidth=4 * stick)
    if draw_hands_flag and all_hands:
        draw_hands(canvas, all_hands, thickness=max(2, int(1.5 * stick)), radius=max(3, int(2 * stick)))

    return cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)


def condition_wholebody_no_face(
    frame_bgr: np.ndarray,
    region: np.ndarray,
    kpts_133: np.ndarray,
    scores_133: np.ndarray,
    H: int,
    W: int,
    colors: str = "standard",
    fill: str = "black",
    stick: int = 2,
    draw_feet_flag: bool = True,
    draw_hands_flag: bool = True,
):
    """Build VACE per-frame RGB condition image and L-mode coarse mask PIL images."""
    h, w = frame_bgr.shape[:2]
    pose = pose_map_wholebody_no_face(
        kpts_133, scores_133, h, w, H, W,
        colors=colors, stick=stick,
        draw_feet_flag=draw_feet_flag, draw_hands_flag=draw_hands_flag,
    )
    up = cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_CUBIC)
    reg = cv2.resize(region.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    fill_val = 0 if fill == "black" else 128
    cond = up.copy()
    cond[reg] = fill_val
    on = reg & (pose.max(axis=2) > 0)
    cond[on] = pose[on]
    return Image.fromarray(cond[:, :, ::-1].copy()), Image.fromarray(reg.astype(np.uint8) * 255, mode="L")


def estimate_shoulder_torso_ratio(kpts_133_list, scores_133_list, thr: float = 0.3):
    """Pose-invariant body-build ratio: 75th-percentile shoulder_w / eff_torso (with anti-bending upper-arm floor)."""
    upright_sh, upright_et = [], []
    all_sh, all_et = [], []
    for kp, sc in zip(kpts_133_list, scores_133_list):
        if kp is None or len(kp) == 0:
            continue
        kp_arr = np.asarray(kp, dtype=np.float32)
        sc_arr = np.asarray(sc, dtype=np.float32)
        if kp_arr.ndim == 3:
            p, s = kp_arr[0], sc_arr[0]
        elif kp_arr.ndim == 2:
            p, s = kp_arr, sc_arr
        else:
            continue
        if min(s[5], s[6], s[11], s[12]) < thr:
            continue
        sh_w = float(np.linalg.norm(p[5] - p[6]))
        sh_mid = 0.5 * (p[5] + p[6])
        hip_mid = 0.5 * (p[11] + p[12])
        vec_t = hip_mid - sh_mid
        torso_h = float(np.linalg.norm(vec_t))
        arm_lens = []
        if s[5] >= thr and s[7] >= thr:
            arm_lens.append(float(np.linalg.norm(p[5] - p[7])))
        if s[6] >= thr and s[8] >= thr:
            arm_lens.append(float(np.linalg.norm(p[6] - p[8])))
        arm_len = max(arm_lens) if arm_lens else 0.0
        eff_torso = max(torso_h, 1.55 * arm_len) if arm_len > 8.0 else torso_h
        if eff_torso > 10.0 and sh_w > 5.0:
            all_sh.append(sh_w)
            all_et.append(eff_torso)
            if vec_t[1] > 10.0 and abs(vec_t[0]) / vec_t[1] < 0.45 and (arm_len <= 8.0 or torso_h >= 1.10 * arm_len):
                upright_sh.append(sh_w)
                upright_et.append(eff_torso)
    if len(upright_sh) >= 3:
        sh_ws, eff_torsos = upright_sh, upright_et
    elif all_sh:
        sh_ws, eff_torsos = all_sh, all_et
    else:
        return None
    return float(np.percentile(sh_ws, 75) / max(10.0, np.percentile(eff_torsos, 75)))
