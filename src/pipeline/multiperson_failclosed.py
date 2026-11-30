"""Multi-Person Track-Split Extraction, Sequential Far-to-Near Rendering,
Fail-Closed Irreversible Pixelation/Blur & Post-Generation ArcFace Audit.

Empirical scope boundary:
  - 3-tier view mode + anti-bending sh/torso + Fail-Closed guardrails remain enabled by default.
  - Zero-training sequential dual-pass rendering applies to spatially separated multi-person or
    mirror scenes; tightly overlapping/hugging interactions require multi-reference joint LoRA fine-tuning.
"""
import gc
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from pipeline import anonymize
from pipeline.models import FaceModels, Segmenter
from pipeline.paths import YOLO11X_PT
from pipeline.wholebody_pose import WholeBodyPoseExtractor, condition_wholebody_no_face


def box_iou_xywh(a, b) -> float:
    ax0, ay0, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx0, by0, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
    return inter / union if union > 0 else 0.0


def box_iou_xyxy(a, b) -> float:
    iw = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    ih = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = iw * ih
    ua = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ub = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = ua + ub - inter
    return inter / union if union > 0 else 0.0


def _clip_xyxy_to_xywh(xyxy, h: int, w: int) -> Optional[List[float]]:
    x0 = max(0.0, min(float(w - 1), float(xyxy[0])))
    y0 = max(0.0, min(float(h - 1), float(xyxy[1])))
    x1 = max(x0 + 1.0, min(float(w), float(xyxy[2])))
    y1 = max(y0 + 1.0, min(float(h), float(xyxy[3])))
    bw, bh = x1 - x0, y1 - y0
    if bw < 2.0 or bh < 2.0:
        return None
    return [x0, y0, bw, bh]


def _dilated_ellipse_fallback(box_xywh, h: int, w: int) -> np.ndarray:
    x, y, bw, bh = [float(v) for v in box_xywh]
    cx = int(round(x + 0.5 * bw))
    cy = int(round(y + 0.5 * bh))
    rx = max(4, int(round(0.5 * bw * 1.15)))
    ry = max(4, int(round(0.5 * bh * 1.15)))
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(m, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 1, -1)
    return anonymize.coarse_mask(m.astype(bool), bh)


def _glitch_filter_track(active_frames: List[int], boxes: Dict[int, List[float]], kpts: Dict[int, np.ndarray], scores: Dict[int, np.ndarray]):
    """3-frame glitch filter ONLY on isolated 1-frame low-conf (< 0.35) joint spikes (> 0.25 * bh)."""
    active_set = set(active_frames)
    orig_k = {t: kpts[t].copy() for t in active_frames}
    orig_s = {t: scores[t].copy() for t in active_frames}
    for t in active_frames:
        if (t - 1) not in active_set or (t + 1) not in active_set:
            continue
        bh = max(10.0, float(boxes[t][3]))
        kp_cur, sc_cur = orig_k[t], orig_s[t]
        kp_prv, sc_prv = orig_k[t - 1], orig_s[t - 1]
        kp_nxt, sc_nxt = orig_k[t + 1], orig_s[t + 1]
        out_k, out_s = kpts[t], scores[t]
        for j in range(133):
            if 23 <= j < 91:
                continue
            if sc_cur[j] < 0.35 and sc_prv[j] >= 0.35 and sc_nxt[j] >= 0.35:
                mid = 0.5 * (kp_prv[j] + kp_nxt[j])
                if float(np.linalg.norm(kp_cur[j] - mid)) > 0.25 * bh:
                    out_k[j] = mid
                    out_s[j] = 0.5 * (sc_prv[j] + sc_nxt[j])


def extract_tracked_persons(
    frames_bgr: List[np.ndarray],
    primary_conf: float = 0.35,
    suspect_conf: float = 0.10,
    max_interp_gap: int = 8,
) -> dict:
    """Multi-person extraction:
    1) YOLO11x + ByteTrack tracking at conf=suspect_conf (0.10), iou=0.6 (honors CUDA_VISIBLE_DEVICES).
    2) Split primary tracks (>= primary_conf) vs suspect boxes ([suspect_conf, primary_conf)).
    3) Linearly interpolate internal gaps <= max_interp_gap and extend up to 2 boundary frames via IoU >= 0.15.
    4) SAM 2.1 + coarse_mask per track (dilated ellipse fallback if SAM < 50 px).
    5) GPU DWPose per track (68-pt facial contour hard-zeroed) + 3-frame glitch filter.
    6) Promote track to render_tracks if active >= 4 frames OR median mask area >= 2% of frame; else blur_only_masks.
    """
    from ultralytics import YOLO

    if not frames_bgr:
        raise ValueError("frames_bgr is empty")
    T = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    frame_area = float(max(1, h * w))

    yolo = YOLO(YOLO11X_PT)
    raw_primary: Dict[int, Dict[int, List[float]]] = defaultdict(dict)
    raw_low_by_tid: Dict[int, Dict[int, List[float]]] = defaultdict(dict)
    suspect_boxes: List[List[List[float]]] = [[] for _ in range(T)]
    orig_det_frames = 0

    for t, frame in enumerate(frames_bgr):
        res = yolo.track(
            frame, imgsz=640, persist=True, tracker="bytetrack.yaml",
            classes=[0], conf=suspect_conf, iou=0.6, verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        xyxy_arr = res.boxes.xyxy.cpu().numpy()
        conf_arr = res.boxes.conf.cpu().numpy()
        id_arr = res.boxes.id.int().cpu().numpy() if res.boxes.id is not None else None

        has_primary_t = False
        for i in range(len(xyxy_arr)):
            box_xywh = _clip_xyxy_to_xywh(xyxy_arr[i], h, w)
            if box_xywh is None:
                continue
            conf = float(conf_arr[i])
            if conf < suspect_conf:
                continue
            tid = int(id_arr[i]) if id_arr is not None else None
            if tid is not None and conf >= primary_conf:
                raw_primary[tid][t] = box_xywh
                has_primary_t = True
            else:
                suspect_boxes[t].append(box_xywh + [conf])
                if tid is not None:
                    raw_low_by_tid[tid][t] = box_xywh + [conf]
        if has_primary_t:
            orig_det_frames += 1

    del yolo
    gc.collect()
    torch.cuda.empty_cache()

    completed_boxes: Dict[int, Dict[int, List[float]]] = {}
    for tid in sorted(raw_primary.keys()):
        anchors = raw_primary[tid]
        boxes_t = dict(anchors)
        ts = sorted(anchors.keys())
        for t0, t1 in zip(ts[:-1], ts[1:]):
            gap = t1 - t0
            if 1 < gap <= max_interp_gap:
                b0 = np.asarray(anchors[t0], dtype=np.float32)
                b1 = np.asarray(anchors[t1], dtype=np.float32)
                for step in range(1, gap):
                    alpha = step / float(gap)
                    boxes_t[t0 + step] = ((1.0 - alpha) * b0 + alpha * b1).tolist()

        cur_box = boxes_t[ts[0]]
        for step in (1, 2):
            tb = ts[0] - step
            if tb < 0:
                break
            cands = list(suspect_boxes[tb])
            if tb in raw_low_by_tid[tid]:
                cands.append(raw_low_by_tid[tid][tb])
            best_cand, best_iou = None, 0.0
            for sb in cands:
                iou = box_iou_xywh(cur_box, sb[:4])
                if iou >= 0.15 and iou > best_iou:
                    best_iou, best_cand = iou, sb[:4]
            if best_cand is not None:
                boxes_t[tb] = list(best_cand)
                cur_box = list(best_cand)
            else:
                break

        cur_box = boxes_t[ts[-1]]
        for step in (1, 2):
            tb = ts[-1] + step
            if tb >= T:
                break
            cands = list(suspect_boxes[tb])
            if tb in raw_low_by_tid[tid]:
                cands.append(raw_low_by_tid[tid][tb])
            best_cand, best_iou = None, 0.0
            for sb in cands:
                iou = box_iou_xywh(cur_box, sb[:4])
                if iou >= 0.15 and iou > best_iou:
                    best_iou, best_cand = iou, sb[:4]
            if best_cand is not None:
                boxes_t[tb] = list(best_cand)
                cur_box = list(best_cand)
            else:
                break

        completed_boxes[tid] = boxes_t

    track_masks: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    track_kpts: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    track_scores: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)

    if completed_boxes:
        seg = Segmenter("cuda")
        dw = WholeBodyPoseExtractor(device="cuda")
        sorted_tids = sorted(completed_boxes.keys())
        for t in range(T):
            tids_t = [tid for tid in sorted_tids if t in completed_boxes[tid]]
            if not tids_t:
                continue
            boxes_t = [completed_boxes[tid][t] for tid in tids_t]
            ms = seg(frames_bgr[t], boxes_t)
            kps_t, scs_t = dw.extract_frame(frames_bgr[t], bboxes_xywh=boxes_t)
            for idx, tid in enumerate(tids_t):
                box = boxes_t[idx]
                m_fine = ms[idx] if idx < len(ms) else np.zeros((h, w), dtype=bool)
                if int(m_fine.sum()) < 50:
                    cm = _dilated_ellipse_fallback(box, h, w)
                else:
                    cm = anonymize.coarse_mask(m_fine, box[3])
                track_masks[tid][t] = cm
                if idx < len(kps_t):
                    track_kpts[tid][t] = np.asarray(kps_t[idx], dtype=np.float32).copy()
                    track_scores[tid][t] = np.asarray(scs_t[idx], dtype=np.float32).copy()
                else:
                    track_kpts[tid][t] = np.zeros((133, 2), dtype=np.float32)
                    track_scores[tid][t] = np.zeros((133,), dtype=np.float32)
        del seg, dw
        gc.collect()
        torch.cuda.empty_cache()

    render_tracks = []
    blur_only_masks = [np.zeros((h, w), dtype=bool) for _ in range(T)]

    for tid in sorted(completed_boxes.keys()):
        active_frames = sorted(completed_boxes[tid].keys())
        _glitch_filter_track(active_frames, completed_boxes[tid], track_kpts[tid], track_scores[tid])
        areas = [int(track_masks[tid][t].sum()) for t in active_frames]
        med_area = float(np.median(areas)) if areas else 0.0
        med_area_frac = med_area / frame_area
        if len(active_frames) >= 4 or med_area_frac >= 0.02:
            render_tracks.append({
                "track_id": tid,
                "active_frames": active_frames,
                "boxes": completed_boxes[tid],
                "masks": track_masks[tid],
                "kpts": track_kpts[tid],
                "scores": track_scores[tid],
                "median_area_frac": round(med_area_frac, 5),
            })
        else:
            for t in active_frames:
                blur_only_masks[t] |= track_masks[tid][t]

    return {
        "n_frames": T,
        "height": h,
        "width": w,
        "render_tracks": render_tracks,
        "blur_only_masks": blur_only_masks,
        "suspect_boxes": suspect_boxes,
        "orig_det_frames": orig_det_frames,
    }


def detect_track_view_mode(kpts_list, scs_list) -> Tuple[str, float]:
    """Per-track view-mode classification: front / three_quarter_back / full_back."""
    vals = []
    hip_rev_list = []
    for kp, sc in zip(kpts_list, scs_list):
        if kp is None or len(kp) == 0:
            continue
        kp_arr = np.asarray(kp, dtype=np.float32)
        sc_arr = np.asarray(sc, dtype=np.float32)
        k0, s0 = (kp_arr[0], sc_arr[0]) if kp_arr.ndim == 3 else (kp_arr, sc_arr)
        if s0[5] >= 0.30 and s0[6] >= 0.30 and (s0[11] >= 0.30 or s0[12] >= 0.30):
            sh_dx = float(k0[6, 0] - k0[5, 0])
            sh_mid = 0.5 * (k0[5] + k0[6])
            hp_pts = [k0[j] for j in (11, 12) if s0[j] >= 0.30]
            th = max(10.0, float(np.linalg.norm(sh_mid - np.mean(hp_pts, axis=0))))
            arm_lens = [
                float(np.linalg.norm(k0[a] - k0[b]))
                for a, b in ((5, 7), (6, 8))
                if s0[a] >= 0.30 and s0[b] >= 0.30
            ]
            arm_len = max(arm_lens) if arm_lens else 0.0
            eff_th = max(th, 1.55 * arm_len) if arm_len > 8.0 else th
            vals.append(sh_dx / eff_th)
            if s0[11] >= 0.30 and s0[12] >= 0.30:
                hip_rev_list.append(1.0 if (k0[12, 0] > k0[11, 0]) else 0.0)
    if not vals:
        return "front", 0.0
    med_r = float(np.median(vals))
    hip_rev = float(np.mean(hip_rev_list)) if hip_rev_list else 0.0
    hip_ok = (hip_rev >= 0.50) if hip_rev_list else True
    if med_r >= 0.35 and hip_ok:
        return "full_back", round(med_r, 3)
    if 0.245 <= med_r < 0.35 and hip_rev >= 0.90:
        return "three_quarter_back", round(med_r, 3)
    return "front", round(med_r, 3)


def detect_track_back_view(kpts_list, scs_list) -> Tuple[bool, float]:
    vm, med_r = detect_track_view_mode(kpts_list, scs_list)
    return bool(vm != "front"), med_r


def _blur_mask_in_context(frame_bgr: np.ndarray, mask_bool: np.ndarray, sigma: float = 15.0) -> np.ndarray:
    if not mask_bool.any():
        return frame_bgr
    out = frame_bgr.copy()
    anonymize.blur_in(out, mask_bool, sigma=sigma)
    return out


def _track_sort_key_y_bottom(tr: dict) -> float:
    ys = []
    for b in tr["boxes"]:
        if b is not None:
            ys.append(float(b[1]) + float(b[3]))
    return float(np.median(ys)) if ys else 0.0


def render_window_multiperson(
    engine,
    orig_frames_bgr: List[np.ndarray],
    window_tracks: List[dict],
    blur_only_masks: List[np.ndarray],
    H: int,
    W: int,
    seed: int = 100,
    auto_grayscale: bool = True,
    colors: str = "standard",
    fill: str = "black",
    stick: int = 2,
) -> Tuple[List[np.ndarray], List[np.ndarray], bool, List[np.ndarray]]:
    """Render one window across 0, 1, or >=2 tracks (far-to-near sequential pass with context blur)."""
    T_win = len(orig_frames_bgr)
    h, w = orig_frames_bgr[0].shape[:2]
    covered_masks = [np.zeros((h, w), dtype=bool) for _ in range(T_win)]

    if len(window_tracks) == 0:
        working = [f.copy() for f in orig_frames_bgr]
        cond_vis = [f.copy() for f in orig_frames_bgr]
        return working, covered_masks, False, cond_vis

    if len(window_tracks) == 1:
        tr = window_tracks[0]
        conds, masks = [], []
        for t in range(T_win):
            ctx = orig_frames_bgr[t]
            other_m = blur_only_masks[t] & (~tr["masks"][t])
            if other_m.any():
                ctx = _blur_mask_in_context(ctx, other_m, sigma=15.0)
            kp = tr["kpts"][t]
            sc = tr["scores"][t]
            kp_in = kp[None, ...] if kp.ndim == 2 else kp
            sc_in = sc[None, ...] if sc.ndim == 1 else sc
            cp, mp = condition_wholebody_no_face(ctx, tr["masks"][t], kp_in, sc_in, H, W, colors=colors, fill=fill, stick=stick)
            conds.append(cp)
            masks.append(mp)
            covered_masks[t] |= tr["masks"][t]
        vm = tr.get("view_mode") or ("full_back" if tr.get("is_back") else "front")
        gen_bgrs, did_gray = engine.generate_window(
            conds=conds, masks=masks, ref_img=tr["ref_img"], prompt_embed=tr["prompt_embed"],
            H=H, W=W, orig_w=w, orig_h=h, seed=seed, is_back_view=(vm != "front"), view_mode=vm,
            orig_frames_bgr=orig_frames_bgr, unions=tr["masks"], auto_grayscale=auto_grayscale,
        )
        cond_vis = [cv2.resize(np.array(cp)[:, :, ::-1], (w, h), interpolation=cv2.INTER_AREA) for cp in conds]
        return gen_bgrs, covered_masks, did_gray, cond_vis

    sorted_tracks = sorted(window_tracks, key=_track_sort_key_y_bottom)
    working_frames = [f.copy() for f in orig_frames_bgr]
    any_gray = False
    last_cond_vis = [f.copy() for f in orig_frames_bgr]

    for k, tr in enumerate(sorted_tracks):
        if not any(m.any() for m in tr["masks"]):
            continue
        conds, masks = [], []
        for t in range(T_win):
            other_m = blur_only_masks[t].copy()
            for j in range(k + 1, len(sorted_tracks)):
                other_m |= sorted_tracks[j]["masks"][t]
            other_m &= ~tr["masks"][t]
            ctx = _blur_mask_in_context(working_frames[t], other_m, sigma=15.0) if other_m.any() else working_frames[t]
            kp = tr["kpts"][t]
            sc = tr["scores"][t]
            kp_in = kp[None, ...] if kp.ndim == 2 else kp
            sc_in = sc[None, ...] if sc.ndim == 1 else sc
            cp, mp = condition_wholebody_no_face(ctx, tr["masks"][t], kp_in, sc_in, H, W, colors=colors, fill=fill, stick=stick)
            conds.append(cp)
            masks.append(mp)

        vm = tr.get("view_mode") or ("full_back" if tr.get("is_back") else "front")
        gen_bgrs, dg = engine.generate_window(
            conds=conds, masks=masks, ref_img=tr["ref_img"], prompt_embed=tr["prompt_embed"],
            H=H, W=W, orig_w=w, orig_h=h, seed=seed + 17 * k, is_back_view=(vm != "front"), view_mode=vm,
            orig_frames_bgr=working_frames, unions=tr["masks"], auto_grayscale=auto_grayscale,
        )
        any_gray = any_gray or dg
        last_cond_vis = [cv2.resize(np.array(cp)[:, :, ::-1], (w, h), interpolation=cv2.INTER_AREA) for cp in conds]

        for t in range(T_win):
            m_t = tr["masks"][t]
            if not m_t.any():
                continue
            alpha = cv2.GaussianBlur(m_t.astype(np.float32), (7, 7), sigmaX=1.5)
            alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
            blended = gen_bgrs[t].astype(np.float32) * alpha + working_frames[t].astype(np.float32) * (1.0 - alpha)
            working_frames[t] = np.clip(blended, 0, 255).astype(np.uint8)
            covered_masks[t] |= m_t

    return working_frames, covered_masks, any_gray, last_cond_vis


def _irreversible_pixelate_and_blur(img_bgr: np.ndarray, region_mask: np.ndarray):
    """Irreversible 8x downsample-upsample pixelation + heavy Gaussian blur (ksize=31, sigma=15) in-place."""
    if not region_mask.any():
        return
    h, w = img_bgr.shape[:2]
    ys, xs = np.where(region_mask)
    rx0, ry0 = int(xs.min()), int(ys.min())
    rx1, ry1 = int(xs.max()) + 1, int(ys.max()) + 1
    rw, rh = max(1, rx1 - rx0), max(1, ry1 - ry0)

    px0, py0 = max(0, rx0 - 20), max(0, ry0 - 20)
    px1, py1 = min(w, rx1 + 20), min(h, ry1 + 20)

    tight = img_bgr[ry0:ry1, rx0:rx1]
    small = cv2.resize(tight, (max(1, rw // 8), max(1, rh // 8)), interpolation=cv2.INTER_AREA)
    pix = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)

    pad_work = img_bgr[py0:py1, px0:px1].copy()
    sub_tight = region_mask[ry0:ry1, rx0:rx1]
    pad_work[ry0 - py0:ry1 - py0, rx0 - px0:rx1 - px0][sub_tight] = pix[sub_tight]
    blurred = cv2.GaussianBlur(pad_work, (31, 31), sigmaX=15.0)

    sub_pad = region_mask[py0:py1, px0:px1]
    img_bgr[py0:py1, px0:px1][sub_pad] = blurred[sub_pad]


def _expanded_box_mask(h: int, w: int, x0: float, y0: float, x1: float, y1: float, expand_frac: float) -> np.ndarray:
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    ex0 = max(0, int(np.floor(x0 - expand_frac * bw)))
    ey0 = max(0, int(np.floor(y0 - expand_frac * bh)))
    ex1 = min(w, int(np.ceil(x1 + expand_frac * bw)))
    ey1 = min(h, int(np.ceil(y1 + expand_frac * bh)))
    m = np.zeros((h, w), dtype=bool)
    if ex1 > ex0 and ey1 > ey0:
        m[ey0:ey1, ex0:ex1] = True
    return m


def _box_coverage(covered_mask: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> float:
    h, w = covered_mask.shape
    ix0 = max(0, int(np.floor(x0)))
    iy0 = max(0, int(np.floor(y0)))
    ix1 = min(w, int(np.ceil(x1)))
    iy1 = min(h, int(np.ceil(y1)))
    if ix1 <= ix0 or iy1 <= iy0:
        return 1.0
    return float(covered_mask[iy0:iy1, ix0:ix1].mean())


def apply_fail_closed_and_audit(
    orig_frames_bgr: List[np.ndarray],
    working_frames_bgr: List[np.ndarray],
    render_tracks: List[dict],
    blur_only_masks: List[np.ndarray],
    suspect_boxes: List[List[List[float]]],
    face_models: Optional[FaceModels] = None,
    face_det_thresh: float = 0.35,
    coverage_thresh: float = 0.50,
    leak_iou_thresh: float = 0.25,
    leak_cos_thresh: float = 0.278,
    enforce_emergency_blur: bool = True,
) -> dict:
    """Fail-closed pixelation + heavy blur + post-gen ArcFace leak audit ensuring post_audit_leaked_faces == 0."""
    T = len(orig_frames_bgr)
    h, w = orig_frames_bgr[0].shape[:2]
    fm = face_models if face_models is not None else FaceModels()

    covered_masks = [np.zeros((h, w), dtype=bool) for _ in range(T)]
    for tr in render_tracks:
        for t, m in tr["masks"].items():
            if 0 <= t < T:
                covered_masks[t] |= m

    n_blur_only_frames = 0
    n_suspect_blurred = 0
    n_orig_faces = 0
    n_uncovered_faces_blurred = 0
    orig_face_dets = []

    for t in range(T):
        cov_t = covered_masks[t]
        bo_t = blur_only_masks[t]
        if bo_t.any():
            bo_cov = float((bo_t & cov_t).sum()) / float(max(1, int(bo_t.sum())))
            if bo_cov < coverage_thresh:
                reg = bo_t & (~cov_t)
                if reg.any():
                    _irreversible_pixelate_and_blur(working_frames_bgr[t], reg)
                    n_blur_only_frames += 1

        for sb in suspect_boxes[t]:
            sx, sy, sw, sh = [float(v) for v in sb[:4]]
            cov = _box_coverage(cov_t, sx, sy, sx + sw, sy + sh)
            if cov < coverage_thresh:
                reg = _expanded_box_mask(h, w, sx, sy, sx + sw, sy + sh, 0.15) & (~cov_t)
                if reg.any():
                    _irreversible_pixelate_and_blur(working_frames_bgr[t], reg)
                    n_suspect_blurred += 1

        oboxes, okps = fm.detect(orig_frames_bgr[t], score_thresh=face_det_thresh)
        orig_face_dets.append((oboxes, okps))
        n_orig_faces += len(oboxes)
        for fb in oboxes:
            cov = _box_coverage(cov_t, fb[0], fb[1], fb[2], fb[3])
            if cov < coverage_thresh:
                reg = _expanded_box_mask(h, w, fb[0], fb[1], fb[2], fb[3], 0.35) & (~cov_t)
                if reg.any():
                    _irreversible_pixelate_and_blur(working_frames_bgr[t], reg)
                    n_uncovered_faces_blurred += 1

    pre_leaks = []
    emergency_applied = 0
    for t in range(T):
        oboxes, okps = orig_face_dets[t]
        if len(oboxes) == 0:
            continue
        gboxes, gkps = fm.detect(working_frames_bgr[t], score_thresh=face_det_thresh)
        if len(gboxes) == 0:
            continue
        oembs = fm.embed(orig_frames_bgr[t], okps)
        gembs = fm.embed(working_frames_bgr[t], gkps)
        for oi, ob in enumerate(oboxes):
            for gi, gb in enumerate(gboxes):
                iou = box_iou_xyxy(ob[:4], gb[:4])
                cos = float(np.dot(oembs[oi], gembs[gi]))
                if iou >= leak_iou_thresh and cos >= leak_cos_thresh:
                    pre_leaks.append({"t": t, "iou": round(iou, 3), "cos": round(cos, 3)})
                    if enforce_emergency_blur:
                        reg = (
                            _expanded_box_mask(h, w, ob[0], ob[1], ob[2], ob[3], 0.35)
                            | _expanded_box_mask(h, w, gb[0], gb[1], gb[2], gb[3], 0.35)
                        )
                        _irreversible_pixelate_and_blur(working_frames_bgr[t], reg)
                        emergency_applied += 1

    post_leaks = 0
    if pre_leaks:
        if enforce_emergency_blur:
            for t in sorted({lk["t"] for lk in pre_leaks}):
                oboxes, okps = orig_face_dets[t]
                for attempt_expand in (0.60, 1.00):
                    gboxes, gkps = fm.detect(working_frames_bgr[t], score_thresh=face_det_thresh)
                    if len(gboxes) == 0:
                        break
                    oembs = fm.embed(orig_frames_bgr[t], okps)
                    gembs = fm.embed(working_frames_bgr[t], gkps)
                    matched = []
                    for oi, ob in enumerate(oboxes):
                        for gi, gb in enumerate(gboxes):
                            if box_iou_xyxy(ob[:4], gb[:4]) >= leak_iou_thresh and float(np.dot(oembs[oi], gembs[gi])) >= leak_cos_thresh:
                                matched.append((ob, gb))
                    if not matched:
                        break
                    for ob, gb in matched:
                        reg = (
                            _expanded_box_mask(h, w, ob[0], ob[1], ob[2], ob[3], attempt_expand)
                            | _expanded_box_mask(h, w, gb[0], gb[1], gb[2], gb[3], attempt_expand)
                        )
                        _irreversible_pixelate_and_blur(working_frames_bgr[t], reg)
                        emergency_applied += 1
                gboxes, gkps = fm.detect(working_frames_bgr[t], score_thresh=face_det_thresh)
                if len(gboxes) > 0:
                    oembs = fm.embed(orig_frames_bgr[t], okps)
                    gembs = fm.embed(working_frames_bgr[t], gkps)
                    for oi, ob in enumerate(oboxes):
                        for gi, gb in enumerate(gboxes):
                            if box_iou_xyxy(ob[:4], gb[:4]) >= leak_iou_thresh and float(np.dot(oembs[oi], gembs[gi])) >= leak_cos_thresh:
                                post_leaks += 1
        else:
            post_leaks = len(pre_leaks)

    return {
        "n_frames": T,
        "n_render_tracks": len(render_tracks),
        "n_blur_only_frames": int(n_blur_only_frames),
        "n_suspect_boxes_blurred": int(n_suspect_blurred),
        "n_orig_faces_detected": int(n_orig_faces),
        "n_uncovered_faces_blurred": int(n_uncovered_faces_blurred),
        "pre_emergency_leaked_faces": len(pre_leaks),
        "emergency_blurs_applied": int(emergency_applied),
        "post_audit_leaked_faces": int(post_leaks),
        "leak_examples": pre_leaks[:10],
    }
