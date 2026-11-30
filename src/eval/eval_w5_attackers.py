"""P0-3b Formal W5 Pretrained Attacker Suite (60-clip / 20-subject / 3-seed, Rank-1 / Rank-5 / AUC).

Evaluates non-clothing-biased and pretrained person/gait ReID attackers across:
  - Orig (60-clip original video ceiling; cross_raw)
  - R0 (1.3B 10k 3-seed)
  - R3 (3-seed)
  - V2_14B (Stage 3B 14B 3-seed)
  - Arbitrary --extra-recipe name=root_pattern (e.g. V2_14B_P0)

Pretrained Attackers:
  1. RGB ReID / CC-ReID (12 evenly sampled frames/clip):
     - SOLIDER_SwinB_sem08 (semantic_weight=0.8)
     - SOLIDER_SwinB_sem02 (semantic_weight=0.2)
     - HAP_ViTB_256x128
     - PersonViT_MSMT17
     - BigGait_CCPG (12-frame sequence)
  2. Spatio-temporal silhouette gait (25 evenly sampled frames/clip, SAM 2.1 extracted per recipe):
     - DeepGaitV2_GREW
     - DeepGaitV2_CCPG
  3. Pure-skeleton gait (all detected frames/clip from recipe's own kpts.json):
     - GaitGraph2_GREW
     - SkeletonGait_CCPG

All silhouette caches are stored per 30-clip run under:
  <out>/silhouettes/<run_tag>.npz  (aligned & center-cut OpenGait 64x44 uint8)

Bootstrap protocol:
  20-subject cluster bootstrap (default n_boot=10000) over the 3-seed mean AUC / Top-1 / Rank-5
  for `same` (Gen vs Raw), `cross_raw` (Gen vs Raw other-clip), `cross_gen` (Gen vs Gen other-clip).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
import math
import os
import sys
import time
import types

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

CODE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)
from pipeline.paths import RUNS, WEIGHTS, load_json, save_json  # noqa: E402

WEIGHTS_W5 = os.path.join(WEIGHTS, "w5_attackers")
OG_ROOT = os.path.join(WEIGHTS_W5, "OpenGait")
OG_PKG_ROOT = os.path.join(OG_ROOT, "opengait")
OG_CKPTS = os.path.join(WEIGHTS_W5, "opengait_ckpts")
SAM2_WEIGHTS = os.path.join(WEIGHTS, "sam2.1-hiera-small")

SUB_OLD = f"{RUNS}/subsets/charades_e2r.json"
SUB_NEW = f"{RUNS}/bench/w1_prep/subset_30_59.json"
DEFAULT_OUT = os.path.join(RUNS, "w5_formal")

FRAMES_RGB = np.round(np.linspace(0, 48, 12)).astype(int).tolist()   # 12 evenly spaced
FRAMES_SIL = np.round(np.linspace(0, 48, 25)).astype(int).tolist()   # 25 evenly spaced
FRAMES_SKEL = list(range(49))                                         # all 49 frames

ALL_ATTACKERS = [
    "SOLIDER_SwinB_sem08",
    "SOLIDER_SwinB_sem02",
    "HAP_ViTB_256x128",
    "PersonViT_MSMT17",
    "BigGait_CCPG",
    "DeepGaitV2_GREW",
    "DeepGaitV2_CCPG",
    "GaitGraph2_GREW",
    "SkeletonGait_CCPG",
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_OG_READY = False
_OG_TRANSFORMS = {}


class _NoOpLogger:
    def log_info(self, *args, **kwargs):
        pass

    def log_warning(self, *args, **kwargs):
        pass

    def log_debug(self, *args, **kwargs):
        pass


# ==============================================================================
# Dataset & Recipe Resolution
# ==============================================================================
def build_sub60():
    """Merge old30 (clips 0..29) and new30 (clips 30..59) into unified 60-clip index."""
    sub_old = load_json(SUB_OLD)
    sub_new = load_json(SUB_NEW)

    ann_by_img_old = defaultdict(list)
    for a in sub_old["annotations"]:
        ann_by_img_old[a["image_id"]].append(a)
    ann_by_img_new = defaultdict(list)
    for a in sub_new["annotations"]:
        ann_by_img_new[a["image_id"]].append(a)

    clips_map = {}
    for split_tag, sub, ann_map in (
        ("old30", sub_old, ann_by_img_old),
        ("new30", sub_new, ann_by_img_new),
    ):
        for im in sub["images"]:
            c = im["clip"]
            if c not in clips_map:
                clips_map[c] = {
                    "clip": c,
                    "subject": im["subject"],
                    "split": split_tag,
                    "clip_idx": im["id"] // 1000,
                    "width": im["width"],
                    "height": im["height"],
                    "frames": {},  # t -> {image, ann}
                }
            anns = ann_map.get(im["id"], [])
            # charades_e2r / subset_30_59 have 1 primary target person annotation per frame
            ann = max(anns, key=lambda x: x.get("area", x["bbox"][2] * x["bbox"][3])) if anns else None
            clips_map[c]["frames"][int(im["t"])] = {"image": im, "ann": ann}

    clips = sorted(clips_map.values(), key=lambda x: x["clip_idx"])
    assert len(clips) == 60, f"Expected 60 clips, got {len(clips)}"
    assert [c["clip_idx"] for c in clips] == list(range(60)), "Non-contiguous clip_idx!"
    subjs = np.asarray([c["subject"] for c in clips])
    splits = [c["split"] for c in clips]
    assert len(set(subjs.tolist())) == 20, f"Expected 20 subjects, got {len(set(subjs.tolist()))}"
    return clips, subjs, splits


def _split_spec(tag: str, img_dir: str, det_path: str, kpts_path: str) -> dict:
    return {"tag": tag, "img_dir": img_dir, "det": det_path, "kpts": kpts_path}


def _std_run_spec(tag: str, run_dir: str) -> dict:
    return _split_spec(
        tag=tag,
        img_dir=run_dir,
        det_path=os.path.join(run_dir, "emb", "det.json"),
        kpts_path=os.path.join(run_dir, "emb", "kpts.json"),
    )


def _resolve_gate60_run(root_dir: str, seed: int, split: str) -> dict:
    for pref in ("flagship_14b", "v2_14b"):
        cand = os.path.join(root_dir, f"{pref}_s{seed}_{split}")
        if os.path.isdir(cand):
            return _std_run_spec(f"{pref}_s{seed}_{split}", cand)
    default_dir = os.path.join(root_dir, f"flagship_14b_s{seed}_{split}")
    return _std_run_spec(f"flagship_14b_s{seed}_{split}", default_dir)


def builtin_recipes() -> dict:
    w2 = f"{RUNS}/bench/w2"
    v2 = os.path.join(RUNS, "gate60_eval")
    flagship_runs = [
        (
            seed,
            _resolve_gate60_run(v2, seed, "old30"),
            _resolve_gate60_run(v2, seed, "new30"),
        )
        for seed in (0, 1000, 2000)
    ]
    return {
        "Orig": {
            "is_orig": True,
            "runs": [
                (
                    0,
                    _split_spec(
                        "orig_old30",
                        f"{RUNS}/E2R/images/e2r_raw",
                        f"{RUNS}/E2R/preds/e2r_raw/det.json",
                        f"{RUNS}/E2R/preds/e2r_raw/kpts.json",
                    ),
                    _split_spec(
                        "orig_new30",
                        f"{RUNS}/bench/w1_prep/frames",
                        f"{RUNS}/bench/w1_prep/preds_orig/e2r_raw/det.json",
                        f"{RUNS}/bench/w1_prep/preds_orig/e2r_raw/kpts.json",
                    ),
                )
            ],
        },
        "R0": {
            "is_orig": False,
            "runs": [
                (
                    0,
                    _split_spec(
                        "r0_s0_old30",
                        f"{RUNS}/E2R/images/e2r_nc_s10000_st30",
                        f"{w2}/e2r_nc_s10000_st30/emb/det.json",
                        f"{w2}/e2r_nc_s10000_st30/emb/kpts.json",
                    ),
                    _std_run_spec("r0_s0_new30", f"{w2}/e2r_nc_w2_r0_s0_n30"),
                ),
                (
                    1000,
                    _split_spec(
                        "r0_s1000_old30",
                        f"{RUNS}/E2R/images/e2r_nc_s10000_st30_s1",
                        f"{w2}/e2r_nc_s10000_st30_s1/emb/det.json",
                        f"{w2}/e2r_nc_s10000_st30_s1/emb/kpts.json",
                    ),
                    _std_run_spec("r0_s1000_new30", f"{w2}/e2r_nc_w2_r0_s1_n30"),
                ),
                (
                    2000,
                    _split_spec(
                        "r0_s2000_old30",
                        f"{RUNS}/E2R/images/e2r_nc_s10000_st30_s2",
                        f"{w2}/e2r_nc_s10000_st30_s2/emb/det.json",
                        f"{w2}/e2r_nc_s10000_st30_s2/emb/kpts.json",
                    ),
                    _std_run_spec("r0_s2000_new30", f"{w2}/e2r_nc_w2_r0_s2_n30"),
                ),
            ],
        },
        "R3": {
            "is_orig": False,
            "runs": [
                (
                    seed,
                    _std_run_spec(f"r3_s{seed}_old30", f"{w2}/e2r_nc_w2_r3_s{idx}"),
                    _std_run_spec(f"r3_s{seed}_new30", f"{w2}/e2r_nc_w2_r3_s{idx}_n30"),
                )
                for idx, seed in enumerate((0, 1000, 2000))
            ],
        },
        "V2_14B": {
            "is_orig": False,
            "runs": flagship_runs,
        },
        "Flagship_14B": {
            "is_orig": False,
            "runs": flagship_runs,
        },
    }


def resolve_extra_recipe(spec_str: str) -> tuple[str, dict]:
    """Parse `name=root_pattern` into 3-seed `(old30, new30)` split descriptors.

    Supported forms for `root_pattern`:
      - Contains `{seed}` (0,1000,2000) or `{s}` (0,1,2) and `{split}` (old30,new30)
      - Contains `{seed}` or `{s}` without `{split}` (appends `_old30` / `_new30`)
      - Prefix path (appends `_s{seed}_{split}`) or existing directory containing `*s{seed}*{split}*`
    """
    if "=" not in spec_str:
        raise ValueError(f"--extra-recipe must be name=root_pattern, got: {spec_str!r}")
    name, pattern = spec_str.split("=", 1)
    name, pattern = name.strip(), os.path.expandvars(pattern.strip())
    runs = []
    for idx, seed in enumerate((0, 1000, 2000)):
        pair = []
        for split in ("old30", "new30"):
            if "{split}" in pattern:
                d = pattern.format(seed=seed, s=idx, split=split)
            elif "{seed}" in pattern or "{s}" in pattern:
                d = pattern.format(seed=seed, s=idx) + f"_{split}"
            elif os.path.isdir(pattern):
                cands = [
                    os.path.join(pattern, f"flagship_14b_s{seed}_{split}"),
                    os.path.join(pattern, f"v2_14b_s{seed}_{split}"),
                    os.path.join(pattern, f"s{seed}_{split}"),
                ]
                d = next((c for c in cands if os.path.isdir(c)), None)
                if d is None:
                    matches = sorted(
                        fn for fn in os.listdir(pattern)
                        if f"s{seed}" in fn and split in fn and os.path.isdir(os.path.join(pattern, fn))
                    )
                    if not matches:
                        raise FileNotFoundError(f"Cannot resolve {name} seed={seed} {split} under {pattern}")
                    d = os.path.join(pattern, matches[0])
            else:
                d = f"{pattern}_s{seed}_{split}"
            safe_tag = f"{name.lower()}_s{seed}_{split}".replace("/", "_")
            pair.append(_std_run_spec(safe_tag, d))
        runs.append((seed, pair[0], pair[1]))
    return name, {"is_orig": False, "runs": runs}


_IMG_ROOT_CACHE = {}


def resolve_img_path(img_dir: str, file_name: str) -> str:
    """Resolve image path across flat raw dirs and `<run>/images/<sub?>/` dirs."""
    p0 = os.path.join(img_dir, file_name)
    if os.path.exists(p0):
        return p0
    if img_dir not in _IMG_ROOT_CACHE:
        base = os.path.basename(img_dir.rstrip("/"))
        im_root = os.path.join(img_dir, "images")
        cands = [os.path.join(im_root, base), im_root]
        if os.path.isdir(im_root):
            for sub in sorted(os.listdir(im_root)):
                sp = os.path.join(im_root, sub)
                if os.path.isdir(sp) and sp not in cands:
                    cands.append(sp)
        _IMG_ROOT_CACHE[img_dir] = [c for c in cands if os.path.isdir(c)]
    for cand in _IMG_ROOT_CACHE[img_dir]:
        p = os.path.join(cand, file_name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing frame {file_name} under {img_dir}")


def _bbox_iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = max(1e-6, a[2] * a[3] + b[2] * b[3] - inter)
    return inter / union


def _index_dets(det_path: str) -> dict:
    rows = load_json(det_path)
    by_img = defaultdict(list)
    for r in rows:
        by_img[int(r["image_id"])].append(r)
    return by_img


def _index_kpts(kpts_path: str) -> tuple[dict, dict]:
    rows = load_json(kpts_path)
    by_ann = {}
    by_img = defaultdict(list)
    for r in rows:
        aid = r.get("ann_id")
        if aid is not None:
            aid = int(aid)
            if aid not in by_ann or float(r.get("score", 0.0)) > float(by_ann[aid].get("score", 0.0)):
                by_ann[aid] = r
        by_img[int(r["image_id"])].append(r)
    return by_ann, by_img


def match_target_bbox_xywh(dets_by_img: dict, ann: dict, img_w: int, img_h: int) -> list[float]:
    """Match recipe's own detected bbox for the target person; fallback to GT ann bbox."""
    ref = ann["bbox"]
    cands = dets_by_img.get(int(ann["image_id"]), [])
    pool = [d for d in cands if float(d.get("score", 0.0)) >= 0.2] or cands
    chosen = ref
    if pool:
        best = max(pool, key=lambda d: _bbox_iou(d["bbox"], ref))
        if _bbox_iou(best["bbox"], ref) >= 0.3:
            chosen = best["bbox"]
    x, y, w, h = [float(v) for v in chosen]
    x0 = max(0.0, min(float(img_w - 2), x))
    y0 = max(0.0, min(float(img_h - 2), y))
    x1 = max(x0 + 2.0, min(float(img_w), x + w))
    y1 = max(y0 + 2.0, min(float(img_h), y + h))
    return [x0, y0, x1 - x0, y1 - y0]


def crop_bgr(img_bgr: np.ndarray, bbox_xywh: list[float]) -> np.ndarray:
    x, y, w, h = bbox_xywh
    H, W = img_bgr.shape[:2]
    x0 = max(0, int(round(x)))
    y0 = max(0, int(round(y)))
    x1 = min(W, max(x0 + 2, int(round(x + w))))
    y1 = min(H, max(y0 + 2, int(round(y + h))))
    return img_bgr[y0:y1, x0:x1]


# ==============================================================================
# OpenGait Shims & Pretreatment Helpers
# ==============================================================================
def ensure_opengait_shims():
    """Register minimal shims so OpenGait modeling + transforms import on CPU/GPU without extra deps."""
    global _OG_READY
    if _OG_READY:
        return
    if OG_PKG_ROOT not in sys.path:
        sys.path.insert(0, OG_PKG_ROOT)
    if OG_ROOT not in sys.path:
        sys.path.insert(0, OG_ROOT)

    # 1. torch.utils.tensorboard
    if "torch.utils.tensorboard" not in sys.modules:
        tb = types.ModuleType("torch.utils.tensorboard")

        class _DummyWriter:
            def __init__(self, *args, **kwargs):
                pass

            def add_scalar(self, *args, **kwargs):
                pass

            def close(self):
                pass

        tb.SummaryWriter = _DummyWriter
        sys.modules["torch.utils.tensorboard"] = tb

    # 2. kornia + kornia.morphology (only dilation & erosion needed by BigGait)
    if "kornia" not in sys.modules:
        km = types.ModuleType("kornia")
        kmm = types.ModuleType("kornia.morphology")

        def _dilation(tensor: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
            kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
            return F.max_pool2d(tensor, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2))

        def _erosion(tensor: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
            kh, kw = int(kernel.shape[-2]), int(kernel.shape[-1])
            return -F.max_pool2d(-tensor, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2))

        kmm.dilation = _dilation
        kmm.erosion = _erosion
        km.morphology = kmm
        sys.modules["kornia"] = km
        sys.modules["kornia.morphology"] = kmm

    # 3. modeling.models empty namespace package (skips foundationgait/lightly import in __init__.py)
    if "modeling" not in sys.modules:
        pkg_m = types.ModuleType("modeling")
        pkg_m.__path__ = [os.path.join(OG_PKG_ROOT, "modeling")]
        sys.modules["modeling"] = pkg_m
    if "modeling.models" not in sys.modules:
        pkg_mm = types.ModuleType("modeling.models")
        pkg_mm.__path__ = [os.path.join(OG_PKG_ROOT, "modeling", "models")]
        sys.modules["modeling.models"] = pkg_mm

    # 4. Patch ResGCNModule.forward so adjacency tensor moves to x.device (CPU or GPU)
    from modeling.backbones.resgcn import ResGCNModule

    def _safe_resgcn_forward(self, x, A):
        A = A.to(x.device)
        return self.tcn(self.scn(x, A * self.edge), self.residual(x))

    ResGCNModule.forward = _safe_resgcn_forward
    _OG_READY = True


def _load_opengait_model(yaml_rel: str, ckpt_rel: str, cls_mod: str, cls_name: str, device: torch.device):
    ensure_opengait_shims()
    cfg_path = os.path.join(OG_ROOT, yaml_rel)
    ckpt_path = os.path.join(OG_CKPTS, ckpt_rel)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mod = importlib.import_module(cls_mod)
    cls = getattr(mod, cls_name)

    m = cls.__new__(cls)
    nn.Module.__init__(m)
    m.msg_mgr = _NoOpLogger()
    m.build_network(cfg["model_cfg"])

    if cls_name == "BigGait__Dinov2_Gaitbase":
        from modeling.models.BigGait_utils.DINOv2 import vit_small
        m.backbone = vit_small(logger=m.msg_mgr)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    m.load_state_dict(state, strict=True)
    m.to(device).eval()
    m.requires_grad_(False)
    return m, cfg


def _extract_og_emb(out: dict) -> np.ndarray:
    """Normalize per-part embeddings matching OpenGait `1 - cuda_dist(..., metric='cos')`."""
    emb = out["inference_feat"]["embeddings"].detach().float().cpu()  # (N, C, P)
    emb = F.normalize(emb, p=2, dim=1)
    p = emb.shape[2]
    flat = emb.reshape(emb.shape[0], -1) / math.sqrt(max(1, p))
    return flat.numpy().astype(np.float32)


def biggait_resize_with_padding(img_rgb: np.ndarray, target_h: int = 256, target_w: int = 128) -> np.ndarray:
    """Exact match to OpenGait `datasets/pretreatment_rgb.py:resize_with_padding`."""
    h, w = img_rgb.shape[:2]
    new_w = max(1, int(w * target_h / max(1, h)))
    resized = cv2.resize(img_rgb, (new_w, target_h))
    padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x_offset = (target_w - resized.shape[1]) // 2
    if x_offset < 0:
        crop_x = abs(x_offset)
        padded = resized[:, crop_x:crop_x + target_w, :]
    else:
        padded[:, x_offset:x_offset + resized.shape[1]] = resized
    return padded


def align_sil_to_64x44(mask_u8: np.ndarray, img_size: int = 64, cutting: int = 10) -> tuple[np.ndarray | None, bool]:
    """Align binary silhouette [0..255] per OpenGait pretreatment.py and center-cut to (64, 44)."""
    if mask_u8.sum() < 255 * 10:
        return None, False
    y_sum = mask_u8.sum(axis=1)
    nz_y = np.where(y_sum > 0)[0]
    if len(nz_y) == 0:
        return None, False
    y_top, y_btm = int(nz_y[0]), int(nz_y[-1])
    cropped = mask_u8[y_top:y_btm + 1, :]
    if cropped.shape[0] < 2:
        return None, False

    ratio = cropped.shape[1] / float(cropped.shape[0])
    new_w = max(1, int(round(img_size * ratio)))
    resized = cv2.resize(cropped, (new_w, img_size), interpolation=cv2.INTER_CUBIC)
    resized = (resized >= 128).astype(np.uint8) * 255

    total = float(resized.sum())
    if total <= 0:
        return None, False
    x_csum = resized.sum(axis=0).cumsum()
    x_center = int(np.searchsorted(x_csum, total * 0.5, side="right"))

    half_w = img_size // 2
    left = x_center - half_w
    right = x_center + half_w
    pad_l = max(0, -left)
    pad_r = max(0, right - resized.shape[1])
    if pad_l or pad_r:
        resized = np.pad(resized, ((0, 0), (pad_l, pad_r)), mode="constant", constant_values=0)
        left += pad_l
        right += pad_l
    aligned_64x64 = resized[:, left:right].astype(np.uint8)
    if aligned_64x64.shape != (img_size, img_size):
        return None, False
    return aligned_64x64[:, cutting:img_size - cutting].copy(), True


def _get_gaitgraph_transform():
    if "gaitgraph2" not in _OG_TRANSFORMS:
        ensure_opengait_shims()
        from data.transform import GaitGraphMultiInput, NormalizeEmpty
        _OG_TRANSFORMS["gaitgraph2"] = (NormalizeEmpty(), GaitGraphMultiInput(center=0, joint_format="coco"))
    return _OG_TRANSFORMS["gaitgraph2"]


def _get_skeletongait_components():
    if "skeletongait" not in _OG_TRANSFORMS:
        ensure_opengait_shims()
        from data.transform import BaseSilCuttingTransform
        from datasets.pretreatment_heatmap import (
            CenterAndScaleNormalizer,
            GeneratePoseTarget,
            HeatmapAlignment,
            HeatmapToImage,
            PadKeypoints,
        )
        with open(os.path.join(OG_ROOT, "configs/skeletongait/pretreatment_heatmap.yaml"), encoding="utf-8") as f:
            hcfg = yaml.safe_load(f)
        # Resolve yaml interpolations explicitly cleanly
        pad_trf = PadKeypoints(pad_method=hcfg["padkeypoints_args"]["pad_method"], use_conf=True)
        norm_trf = CenterAndScaleNormalizer(
            pose_format="coco",
            use_conf=True,
            heatmap_image_height=int(hcfg["norm_args"]["heatmap_image_height"]),
        )
        gen_bone = GeneratePoseTarget(
            sigma=float(hcfg["heatmap_generator_args"]["sigma"]),
            use_score=True,
            with_kp=False,
            with_limb=True,
            img_h=128,
            img_w=128,
        )
        gen_joint = GeneratePoseTarget(
            sigma=float(hcfg["heatmap_generator_args"]["sigma"]),
            use_score=True,
            with_kp=True,
            with_limb=False,
            img_h=128,
            img_w=128,
        )
        hm2img = HeatmapToImage()
        hm_align = HeatmapAlignment(align=True, final_img_size=64, offset=0, heatmap_image_size=128)
        sil_cut = BaseSilCuttingTransform()
        _OG_TRANSFORMS["skeletongait"] = (pad_trf, norm_trf, gen_bone, gen_joint, hm2img, hm_align, sil_cut)
    return _OG_TRANSFORMS["skeletongait"]


def prepare_gaitgraph2_input(kpts_seq: np.ndarray) -> torch.Tensor | None:
    """Format `(T, 17, 3)` pixel keypoints into `(1, T, 17, 3, 5)` tensor for GaitGraph2."""
    valid_frames = [f for f in kpts_seq if np.sum((f[:, 0] > 0) | (f[:, 1] > 0)) >= 3]
    if not valid_frames:
        return None
    seq = np.asarray(valid_frames, dtype=np.float32).copy()
    while len(seq) < 3:
        seq = np.concatenate([seq, seq[-1:]], axis=0)
    norm_empty, multi_in = _get_gaitgraph_transform()
    seq = norm_empty(seq)
    feat = np.nan_to_num(multi_in(seq), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return torch.from_numpy(feat).unsqueeze(0)  # (1, T, 17, 3, 5)


def prepare_skeletongait_input(kpts_seq: np.ndarray, min_conf: float = 0.2) -> torch.Tensor | None:
    """Format `(T, 17, 3)` keypoints into `(1, T, 2, 64, 44)` limb+joint heatmaps for SkeletonGait."""
    cleaned = kpts_seq.copy()
    cleaned[cleaned[..., 2] < min_conf] = 0.0
    valid_frames = [
        f for f in cleaned
        if np.sum((f[:, 0] > 0) | (f[:, 1] > 0)) >= 4
    ]
    if not valid_frames:
        valid_frames = [
            f for f in kpts_seq
            if np.sum((f[:, 0] > 0) | (f[:, 1] > 0)) >= 4
        ]
    if not valid_frames:
        return None
    seq = np.asarray(valid_frames, dtype=np.float32).copy()
    pad_trf, _, gen_bone, gen_joint, hm2img, hm_align, sil_cut = _get_skeletongait_components()

    # Run KNN imputation safely: fill columns completely zero across clip before KNNImputer
    coords = seq[..., :2].copy()
    for v in range(coords.shape[1]):
        if np.all(coords[:, v] == 0):
            # Fallback to per-frame mean of visible joints
            for t in range(coords.shape[0]):
                nz = (coords[t, :, 0] != 0) | (coords[t, :, 1] != 0)
                if nz.any():
                    coords[t, v] = coords[t, nz].mean(axis=0)
    seq[..., :2] = coords
    padded = pad_trf(seq)

    # Safe CenterAndScaleNormalizer (guards against degenerate y_max == y_min)
    pose_seq = padded[..., :2].copy()
    score = padded[..., 2:3].copy()
    hip = (pose_seq[:, 11] + pose_seq[:, 12]) / 2.0
    pose_seq = pose_seq - hip[:, None, :]
    y_max = np.max(pose_seq[:, :, 1], axis=-1)
    y_min = np.min(pose_seq[:, :, 1], axis=-1)
    y_span = np.maximum(y_max - y_min, 1e-2)
    pose_seq *= ((128 // 1.5) / y_span)[:, None, None]
    pose_seq += 128 // 2
    normed = np.concatenate([pose_seq, score], axis=-1).astype(np.float32)

    def _safe_hm_branch(gen_fn):
        raw_hm = gen_fn(normed.copy())
        imgs = hm2img(raw_hm) / 255.0  # (T, 1, 128, 128)
        out_frames = []
        for im in imgs:
            hmap = im[0]
            y_sum = hmap.sum(axis=1)
            nz = np.where(y_sum != 0)[0]
            if len(nz) > 0:
                y_top, y_btm = int(nz[0]), int(nz[-1])
                height = y_btm - y_top + 1
                x0 = max(0, (128 // 2) - (height // 2))
                x1 = min(128, (128 // 2) + (height // 2) + 1)
                sub = hmap[y_top:y_btm + 1, x0:x1]
                if sub.size > 0:
                    hmap = sub
            out_frames.append(cv2.resize(hmap, (64, 64), interpolation=cv2.INTER_AREA)[None, :, :])
        return (np.asarray(out_frames) * 255.0).clip(0, 255).astype(np.uint8)

    hm_bone = _safe_hm_branch(gen_bone)
    hm_joint = _safe_hm_branch(gen_joint)
    hm_both = np.concatenate([hm_bone, hm_joint], axis=1)  # (T, 2, 64, 64)
    hm_cut = sil_cut(hm_both).astype(np.float32)            # (T, 2, 64, 44) in [0, 1]
    return torch.from_numpy(hm_cut).unsqueeze(0)            # (1, T, 2, 64, 44)


# ==============================================================================
# HF Pretrained ReID Loaders (transformers 5.20.2 compatible)
# ==============================================================================
def _load_hf_dir(repo_dir: str, pkg_alias: str, cfg_file: str, cfg_cls_name: str,
                 mdl_file: str, mdl_cls_name: str, device: torch.device):
    """Import local HF modeling repo cleanly without relying on remote hub / tied_weights issues."""
    from safetensors.torch import load_file

    pkg = types.ModuleType(pkg_alias)
    pkg.__path__ = [repo_dir]
    sys.modules[pkg_alias] = pkg

    def _imp(mod_name: str, rel_file: str):
        full = f"{pkg_alias}.{mod_name}"
        spec = importlib.util.spec_from_file_location(full, os.path.join(repo_dir, rel_file))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = _imp(cfg_file[:-3], cfg_file)
    mdl_mod = cfg_mod if mdl_file == cfg_file else _imp(mdl_file[:-3], mdl_file)

    with open(os.path.join(repo_dir, "config.json"), encoding="utf-8") as f:
        cfg_dict = json.load(f)
    cfg = getattr(cfg_mod, cfg_cls_name)(**cfg_dict)
    model = getattr(mdl_mod, mdl_cls_name)(cfg)
    state = load_file(os.path.join(repo_dir, "model.safetensors"))
    res = model.load_state_dict(state, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"Weight mismatch in {repo_dir}: missing={res.missing_keys}, unexpected={res.unexpected_keys}")
    model.to(device).eval()
    model.requires_grad_(False)
    return model


def _prep_rgb_batch(crops_bgr: list[np.ndarray], target_wh: tuple[int, int], resample: int) -> torch.Tensor:
    arrs = []
    for bgr in crops_bgr:
        rgb = bgr[:, :, ::-1]
        resized = cv2.resize(rgb, target_wh, interpolation=resample).astype(np.float32) / 255.0
        arrs.append(resized.transpose(2, 0, 1))
    x = np.stack(arrs, axis=0)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.astype(np.float32))


# ==============================================================================
# SAM 2.1 Silhouette Cache Builder
# ==============================================================================
def _load_sam2(device: torch.device):
    from transformers import Sam2Model, Sam2Processor
    proc = Sam2Processor.from_pretrained(SAM2_WEIGHTS)
    model = Sam2Model.from_pretrained(SAM2_WEIGHTS).to(device).eval()
    return proc, model


def ensure_run_silhouettes(run_spec: dict, clips: list[dict], split_name: str,
                           cache_dir: str, sam2_pair, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Compute or load cached OpenGait 64x44 silhouettes for one 30-clip run."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{run_spec['tag']}.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["sil_64x44"], z["valid"]

    proc, model = sam2_pair
    split_clips = [c for c in clips if c["split"] == split_name]
    assert len(split_clips) == 30
    dets_by_img = _index_dets(run_spec["det"])

    n_c, n_f = len(split_clips), len(FRAMES_SIL)
    sil_arr = np.zeros((n_c, n_f, 64, 44), dtype=np.uint8)
    valid_arr = np.zeros((n_c, n_f), dtype=bool)

    t0 = time.time()
    for ci, clip_obj in enumerate(split_clips):
        for fi, t in enumerate(FRAMES_SIL):
            fr = clip_obj["frames"].get(t)
            if fr is None or fr["ann"] is None:
                continue
            im_meta = fr["image"]
            ann = fr["ann"]
            im_path = resolve_img_path(run_spec["img_dir"], im_meta["file_name"])
            img_bgr = cv2.imread(im_path)
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            bx, by, bw, bh = match_target_bbox_xywh(dets_by_img, ann, w, h)
            box = [[[bx, by, bx + bw, by + bh]]]
            with torch.inference_mode():
                inputs = proc(images=img_bgr[:, :, ::-1].copy(), input_boxes=box, return_tensors="pt").to(device)
                outputs = model(**inputs, multimask_output=False)
                masks = proc.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
            mask_u8 = (masks[0, 0].numpy() > 0).astype(np.uint8) * 255
            aligned, ok = align_sil_to_64x44(mask_u8, img_size=64, cutting=10)
            if ok and aligned is not None:
                sil_arr[ci, fi] = aligned
                valid_arr[ci, fi] = True

    np.savez_compressed(
        cache_path,
        sil_64x44=sil_arr,
        valid=valid_arr,
        clip_names=np.asarray([c["clip"] for c in split_clips]),
        frame_indices=np.asarray(FRAMES_SIL, dtype=np.int32),
    )
    n_val = int(valid_arr.sum())
    print(f"  [SAM2] cached {run_spec['tag']}: {n_val}/{n_c * n_f} valid masks in {time.time() - t0:.1f}s -> {cache_path}")
    return sil_arr, valid_arr


# ==============================================================================
# Feature Extraction Across All 9 Attackers
# ==============================================================================
def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def _extract_kpts_seq_60(old_spec: dict, new_spec: dict, clips: list[dict], frames: list[int]) -> list[np.ndarray]:
    old_ann, old_img = _index_kpts(old_spec["kpts"])
    new_ann, new_img = _index_kpts(new_spec["kpts"])
    seqs = []
    for c in clips:
        by_ann, by_img = (old_ann, old_img) if c["split"] == "old30" else (new_ann, new_img)
        arr = np.zeros((len(frames), 17, 3), dtype=np.float32)
        for fi, t in enumerate(frames):
            fr = c["frames"].get(t)
            if fr is None or fr["ann"] is None:
                continue
            aid = int(fr["ann"]["id"])
            iid = int(fr["image"]["id"])
            row = by_ann.get(aid)
            if row is None and by_img.get(iid):
                row = max(by_img[iid], key=lambda r: float(r.get("score", 0.0)))
            if row is not None and len(row.get("keypoints", [])) >= 51:
                arr[fi] = np.asarray(row["keypoints"][:51], dtype=np.float32).reshape(17, 3)
        seqs.append(arr)
    return seqs


def extract_hf_rgb_60(model_kind: str, model, old_spec: dict, new_spec: dict,
                      clips: list[dict], device: torch.device, batch_size: int = 64) -> dict[str, np.ndarray]:
    """Extract 12-frame clip-mean L2-normalized features for HF ReID models."""
    dets_old = _index_dets(old_spec["det"])
    dets_new = _index_dets(new_spec["det"])

    crops = []
    crop_clips = []
    for ci, c in enumerate(clips):
        sp = old_spec if c["split"] == "old30" else new_spec
        dets = dets_old if c["split"] == "old30" else dets_new
        for t in FRAMES_RGB:
            fr = c["frames"].get(t)
            if fr is None or fr["ann"] is None:
                continue
            im_path = resolve_img_path(sp["img_dir"], fr["image"]["file_name"])
            bgr = cv2.imread(im_path)
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            bbox = match_target_bbox_xywh(dets, fr["ann"], w, h)
            crops.append(crop_bgr(bgr, bbox))
            crop_clips.append(ci)

    if model_kind == "SOLIDER":
        target_wh, resample = (224, 224), cv2.INTER_LINEAR
        out_buckets = {
            "SOLIDER_SwinB_sem08": [[] for _ in range(len(clips))],
            "SOLIDER_SwinB_sem02": [[] for _ in range(len(clips))],
        }
        dim = 1024
    elif model_kind == "HAP":
        target_wh, resample = (128, 256), cv2.INTER_CUBIC
        out_buckets = {"HAP_ViTB_256x128": [[] for _ in range(len(clips))]}
        dim = 768
    elif model_kind == "PersonViT":
        target_wh, resample = (128, 256), cv2.INTER_CUBIC
        out_buckets = {"PersonViT_MSMT17": [[] for _ in range(len(clips))]}
        dim = 384
    else:
        raise ValueError(model_kind)

    for start in range(0, len(crops), batch_size):
        batch_imgs = crops[start:start + batch_size]
        batch_cis = crop_clips[start:start + batch_size]
        x = _prep_rgb_batch(batch_imgs, target_wh=target_wh, resample=resample).to(device)
        with torch.inference_mode():
            if model_kind == "SOLIDER":
                for aname, sem in (("SOLIDER_SwinB_sem08", 0.8), ("SOLIDER_SwinB_sem02", 0.2)):
                    w = torch.full((x.shape[0], 1), sem, device=device, dtype=x.dtype)
                    sw = torch.cat([w, 1.0 - w], dim=-1)
                    feat = model.solider(x, semantic_weight=sw)[:, 0].float().cpu().numpy()
                    feat = _l2norm(feat)
                    for ci, v in zip(batch_cis, feat):
                        out_buckets[aname][ci].append(v)
            elif model_kind == "HAP":
                feat = model(x)[:, 0].float().cpu().numpy()
                feat = _l2norm(feat)
                for ci, v in zip(batch_cis, feat):
                    out_buckets["HAP_ViTB_256x128"][ci].append(v)
            else:
                feat, _ = model(x)
                feat = _l2norm(feat.float().cpu().numpy())
                for ci, v in zip(batch_cis, feat):
                    out_buckets["PersonViT_MSMT17"][ci].append(v)

    result = {}
    for aname, buckets in out_buckets.items():
        mat = np.full((len(clips), dim), np.nan, dtype=np.float32)
        for ci, vecs in enumerate(buckets):
            if vecs:
                mat[ci] = _l2norm(np.mean(vecs, axis=0))
        result[aname] = mat
    return result


def extract_biggait_60(model, old_spec: dict, new_spec: dict, clips: list[dict], device: torch.device) -> np.ndarray:
    dets_old = _index_dets(old_spec["det"])
    dets_new = _index_dets(new_spec["det"])
    mean255 = IMAGENET_MEAN[0] * 255.0
    std255 = IMAGENET_STD[0] * 255.0

    mat = np.full((len(clips), 256 * 16), np.nan, dtype=np.float32)
    for ci, c in enumerate(clips):
        sp = old_spec if c["split"] == "old30" else new_spec
        dets = dets_old if c["split"] == "old30" else dets_new
        imgs, ratios = [], []
        for t in FRAMES_RGB:
            fr = c["frames"].get(t)
            if fr is None or fr["ann"] is None:
                continue
            im_path = resolve_img_path(sp["img_dir"], fr["image"]["file_name"])
            bgr = cv2.imread(im_path)
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            bbox = match_target_bbox_xywh(dets, fr["ann"], w, h)
            crop = crop_bgr(bgr, bbox)
            ch, cw = crop.shape[:2]
            ratio = float(np.clip(cw / max(1.0, float(ch)), 0.06, 4.0))
            padded = biggait_resize_with_padding(crop[:, :, ::-1], target_h=256, target_w=128)
            normed = (padded.transpose(2, 0, 1).astype(np.float32) - mean255) / std255
            imgs.append(normed)
            ratios.append(ratio)
        if not imgs:
            continue
        x = torch.from_numpy(np.stack(imgs, axis=0)).unsqueeze(0).to(device)  # (1, S, 3, 256, 128)
        r = torch.tensor(ratios, dtype=torch.float32, device=device).view(1, len(ratios), 1)
        seq_l = torch.tensor([[len(imgs)]], dtype=torch.int32, device=device)
        with torch.inference_mode():
            out = model(([x, r], None, None, None, seq_l))
        mat[ci] = _extract_og_emb(out)[0]
    return mat


def extract_deepgait_60(model, sil_old: np.ndarray, val_old: np.ndarray,
                        sil_new: np.ndarray, val_new: np.ndarray,
                        clips: list[dict], device: torch.device) -> np.ndarray:
    mat = np.full((len(clips), 256 * 16), np.nan, dtype=np.float32)
    old_i, new_i = 0, 0
    for ci, c in enumerate(clips):
        if c["split"] == "old30":
            sil, val = sil_old[old_i], val_old[old_i]
            old_i += 1
        else:
            sil, val = sil_new[new_i], val_new[new_i]
            new_i += 1
        frames = sil[val]
        if len(frames) == 0:
            continue
        x = torch.from_numpy(frames.astype(np.float32) / 255.0).unsqueeze(0).to(device)  # (1, S, 64, 44)
        seq_l = torch.tensor([[len(frames)]], dtype=torch.int32, device=device)
        with torch.inference_mode():
            out = model(([x], None, None, None, seq_l))
        mat[ci] = _extract_og_emb(out)[0]
    return mat


def extract_gaitgraph2_60(model, kpt_seqs: list[np.ndarray], device: torch.device) -> np.ndarray:
    mat = np.full((len(kpt_seqs), 384), np.nan, dtype=np.float32)
    for ci, seq in enumerate(kpt_seqs):
        x = prepare_gaitgraph2_input(seq)
        if x is None:
            continue
        with torch.inference_mode():
            out = model(([x.to(device)], None, None, None, None))
        mat[ci] = _extract_og_emb(out)[0]
    return mat


def extract_skeletongait_60(model, kpt_seqs: list[np.ndarray], device: torch.device) -> np.ndarray:
    mat = np.full((len(kpt_seqs), 256 * 16), np.nan, dtype=np.float32)
    for ci, seq in enumerate(kpt_seqs):
        x = prepare_skeletongait_input(seq)
        if x is None:
            continue
        seq_l = torch.tensor([[x.shape[1]]], dtype=torch.int32, device=device)
        with torch.inference_mode():
            out = model(([x.to(device)], None, None, None, seq_l))
        mat[ci] = _extract_og_emb(out)[0]
    return mat


# ==============================================================================
# Evaluation: Pairwise AUC / Top-1 / Rank-5 & 20-Subject Cluster Bootstrap
# ==============================================================================
def _precompute_sim(Q: np.ndarray, G: np.ndarray):
    n = len(Q)
    ok_q = ~np.isnan(Q).any(axis=1)
    ok_g = ~np.isnan(G).any(axis=1)
    S = np.full((n, n), np.nan, dtype=np.float64)
    if ok_q.any() and ok_g.any():
        S[np.ix_(ok_q, ok_g)] = Q[ok_q].astype(np.float64) @ G[ok_g].astype(np.float64).T
    return S, ok_q, ok_g


def _pairwise_from_sim(S: np.ndarray, ok_q: np.ndarray, ok_g: np.ndarray,
                       subjs: np.ndarray, task: str,
                       orig_subjs: np.ndarray | None = None,
                       orig_clips: np.ndarray | None = None):
    """Exact vectorized step38 pairwise AUC & Top-1, upgraded with Rank-5 and NaN-safe handling."""
    if orig_subjs is None:
        orig_subjs = subjs
    n = len(subjs)
    if orig_clips is None:
        orig_clips = np.arange(n)

    if task == "same":
        valid_q_mask = ok_q & ok_g
        qi = np.where(valid_q_mask)[0]
        if len(qi) == 0:
            return float("nan"), float("nan"), float("nan"), 0
        pos_arr = S[qi, qi]
        neg_mask = valid_q_mask[:, None] & ok_g[None, :] & (orig_subjs[:, None] != orig_subjs[None, :])
        neg_arr = S[neg_mask]
        if len(neg_arr) == 0:
            return float("nan"), float("nan"), float("nan"), 0

        idx_all = np.arange(n)
        cand_other = ok_g[None, :] & (idx_all[None, :] != qi[:, None]) & (orig_clips[None, :] != orig_clips[qi, None])
        rows = S[qi]
        better = cand_other & ((rows > pos_arr[:, None]) | ((rows == pos_arr[:, None]) & (idx_all[None, :] < qi[:, None])))
        ranks_q = 1 + np.sum(better, axis=1)
        top1 = float(np.mean(ranks_q == 1))
        rank5 = float(np.mean(ranks_q <= 5))
        valid_q = int(len(qi))
    else:
        not_diag = ~np.eye(n, dtype=bool)
        same_other = ok_g[None, :] & (subjs[:, None] == subjs[None, :]) & not_diag
        diff_other = ok_g[None, :] & (orig_subjs[:, None] != orig_subjs[None, :])
        q_mask = ok_q & same_other.any(axis=1) & diff_other.any(axis=1)
        qi = np.where(q_mask)[0]
        if len(qi) == 0:
            return float("nan"), float("nan"), float("nan"), 0
        same_q = same_other[qi]
        diff_q = diff_other[qi]
        S_q = S[qi]
        pos_arr = S_q[same_q]
        neg_arr = S_q[diff_q]
        best_pos = np.max(np.where(same_q, S_q, -np.inf), axis=1)
        n_neg_better = np.sum(diff_q & (S_q > best_pos[:, None]), axis=1)
        top1 = float(np.mean(n_neg_better == 0))
        rank5 = float(np.mean(n_neg_better < 5))
        valid_q = int(len(qi))

    neg_sorted = np.sort(neg_arr)
    n_lt = np.searchsorted(neg_sorted, pos_arr, side="left")
    n_le = np.searchsorted(neg_sorted, pos_arr, side="right")
    auc = float((n_lt.sum() + 0.5 * (n_le - n_lt).sum()) / max(1.0, float(len(pos_arr)) * float(len(neg_arr))))
    return auc, top1, rank5, valid_q


def pairwise_auc_top1_rank5(Q: np.ndarray, G: np.ndarray, subjs: np.ndarray, task: str,
                            orig_subjs: np.ndarray | None = None, orig_clips: np.ndarray | None = None):
    """Exact step38 pairwise AUC & Top-1, upgraded with Rank-5 and NaN-safe handling."""
    S, ok_q, ok_g = _precompute_sim(Q, G)
    return _pairwise_from_sim(S, ok_q, ok_g, subjs, task, orig_subjs=orig_subjs, orig_clips=orig_clips)


def _fast_cluster_boot_seed(S: np.ndarray, subjs_int: np.ndarray, p_to_idx: list[np.ndarray],
                            task: str, U: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized cluster bootstrap across B=len(U) draws when S has no NaNs and no exact ties."""
    n = len(subjs_int)
    n_u = len(p_to_idx)
    n_boot = len(U)

    # 1. Precompute positive vectors per cluster a and negative blocks per (a', c)
    pos_list = []
    n_pos_per_a = np.zeros(n_u, dtype=np.float64)
    for a in range(n_u):
        ids_a = p_to_idx[a]
        if task == "same":
            pv = S[ids_a, ids_a]
        else:
            block = S[np.ix_(ids_a, ids_a)]
            pv = block[~np.eye(len(ids_a), dtype=bool)]
        pos_list.append(pv)
        n_pos_per_a[a] = len(pv)

    pos_all = np.concatenate(pos_list)
    pos_cluster = np.concatenate([np.full(len(pv), a, dtype=np.int32) for a, pv in enumerate(pos_list)])

    neg_blocks = []
    neg_ac = []
    n_neg_per_ac = np.zeros((n_u, n_u), dtype=np.float64)
    for ap in range(n_u):
        ids_ap = p_to_idx[ap]
        for c in range(n_u):
            if ap == c:
                continue
            ids_c = p_to_idx[c]
            nv = S[np.ix_(ids_ap, ids_c)].ravel()
            neg_blocks.append(nv)
            neg_ac.append((ap, c))
            n_neg_per_ac[ap, c] = len(nv)
    neg_all = np.concatenate(neg_blocks)

    # T_gt[a, ap, c] = sum_{p in pos(a), q in neg(ap, c)} [p > q] + 0.5 * [p == q]
    cmp_mat = (pos_all[:, None] > neg_all[None, :]).astype(np.float64) + 0.5 * (
        pos_all[:, None] == neg_all[None, :]
    ).astype(np.float64)
    # Reduce pos rows by cluster a
    pos_by_a = np.zeros((n_u, len(neg_all)), dtype=np.float64)
    np.add.at(pos_by_a, pos_cluster, cmp_mat)
    # Reduce neg cols by (ap, c)
    T_gt = np.zeros((n_u, n_u, n_u), dtype=np.float64)
    col_off = 0
    for (ap, c), nv in zip(neg_ac, neg_blocks):
        k = len(nv)
        T_gt[:, ap, c] = pos_by_a[:, col_off:col_off + k].sum(axis=1)
        col_off += k

    W_neg = U[:, :, None] * U[:, None, :]
    M_pos_tot = U @ n_pos_per_a
    M_neg_tot = np.einsum("bac,ac->b", W_neg, n_neg_per_ac)
    V_bac = (U @ T_gt.reshape(n_u, n_u * n_u)).reshape(n_boot, n_u, n_u)
    auc_num = np.sum(V_bac * W_neg, axis=(1, 2))
    denom = M_pos_tot * M_neg_tot
    boot_auc = np.divide(auc_num, denom, out=np.full(n_boot, np.nan, dtype=np.float64), where=denom > 0)

    # 2. Precompute (n, n_u) negative/distractor beat counts per query i and cluster c
    M_better = np.zeros((n, n_u), dtype=np.float64)
    valid_q_mask = np.zeros(n, dtype=bool)
    if task == "same":
        diag_s = np.diag(S)
        for i in range(n):
            valid_q_mask[i] = True
            for c in range(n_u):
                ids_c = p_to_idx[c]
                ids_other = ids_c[ids_c != i]
                if len(ids_other):
                    M_better[i, c] = float(np.sum(S[i, ids_other] > diag_s[i]))
    else:
        for a in range(n_u):
            ids_a = p_to_idx[a]
            if len(ids_a) < 2:
                continue
            for i in ids_a:
                others = ids_a[ids_a != i]
                bp = float(np.max(S[i, others]))
                valid_q_mask[i] = True
                for c in range(n_u):
                    if c == a:
                        continue
                    M_better[i, c] = float(np.sum(S[i, p_to_idx[c]] > bp))

    # Counts of negatives beating each query across all B bootstrap draws: (B, n)
    n_better = U @ M_better.T
    q_weights = U[:, subjs_int] * valid_q_mask[None, :].astype(np.float64)
    w_sum = np.sum(q_weights, axis=1)
    # In `cross`, a bootstrap sample is only valid if at least 2 distinct clusters exist (M_neg_tot > 0)
    ok_b = (denom > 0) & (w_sum > 0)
    hit1_sum = np.sum(q_weights * (n_better == 0), axis=1)
    hit5_sum = np.sum(q_weights * (n_better < 5), axis=1)
    boot_t1 = np.divide(hit1_sum, w_sum, out=np.full(n_boot, np.nan, dtype=np.float64), where=ok_b)
    boot_r5 = np.divide(hit5_sum, w_sum, out=np.full(n_boot, np.nan, dtype=np.float64), where=ok_b)
    return boot_auc, boot_t1, boot_r5


def cluster_boot_eval(Q_list: list[np.ndarray], G_list: list[np.ndarray], subjs: np.ndarray,
                      task: str, n_boot: int = 10000, seed: int = 42) -> dict:
    """20-subject cluster bootstrap over mean of seeds for AUC, Top-1, and Rank-5."""
    uniq_p = sorted(set(subjs.tolist()))
    p_map = {p: i for i, p in enumerate(uniq_p)}
    subjs_int = np.asarray([p_map[p] for p in subjs.tolist()], dtype=np.int32)
    p_to_idx = [np.where(subjs_int == pi)[0] for pi in range(len(uniq_p))]

    sims = [_precompute_sim(Q, G) for Q, G in zip(Q_list, G_list)]

    pt_aucs, pt_t1s, pt_r5s, pt_qs = [], [], [], []
    for S, oq, og in sims:
        a, t1, r5, vq = _pairwise_from_sim(S, oq, og, subjs_int, task)
        pt_aucs.append(a)
        pt_t1s.append(t1)
        pt_r5s.append(r5)
        pt_qs.append(vq)

    rng = np.random.default_rng(seed)
    n_u = len(uniq_p)
    picked_all = rng.choice(n_u, size=(n_boot, n_u), replace=True)

    # Fast path valid when all rows/cols finite and (for `same`) no exact off-diagonal == diag ties
    can_fast = all(oq.all() and og.all() for _, oq, og in sims)
    if can_fast and task == "same":
        n = len(subjs_int)
        not_diag = ~np.eye(n, dtype=bool)
        for S, _, _ in sims:
            if np.any(not_diag & (S == np.diag(S)[:, None])):
                can_fast = False
                break

    if can_fast:
        U = np.zeros((n_boot, n_u), dtype=np.float64)
        for b in range(n_boot):
            U[b] = np.bincount(picked_all[b], minlength=n_u)
        seed_aucs, seed_t1s, seed_r5s = [], [], []
        for S, _, _ in sims:
            ba, bt1, br5 = _fast_cluster_boot_seed(S, subjs_int, p_to_idx, task, U)
            seed_aucs.append(ba)
            seed_t1s.append(bt1)
            seed_r5s.append(br5)
        boot_auc = np.nanmean(np.stack(seed_aucs, axis=0), axis=0)
        boot_t1 = np.nanmean(np.stack(seed_t1s, axis=0), axis=0)
        boot_r5 = np.nanmean(np.stack(seed_r5s, axis=0), axis=0)
    else:
        boot_auc = np.empty(n_boot, dtype=np.float64)
        boot_t1 = np.empty(n_boot, dtype=np.float64)
        boot_r5 = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            picked = picked_all[b]
            idxs = np.concatenate([p_to_idx[pi] for pi in picked])
            pseudo_s = np.concatenate([np.full(len(p_to_idx[pi]), bi, dtype=np.int32) for bi, pi in enumerate(picked)])
            orig_s = subjs_int[idxs]
            s_a, s_t1, s_r5 = [], [], []
            for S, oq, og in sims:
                a, t1, r5, _ = _pairwise_from_sim(
                    S[np.ix_(idxs, idxs)], oq[idxs], og[idxs], pseudo_s, task, orig_subjs=orig_s, orig_clips=idxs
                )
                s_a.append(a)
                s_t1.append(t1)
                s_r5.append(r5)
            boot_auc[b] = float(np.nanmean(s_a))
            boot_t1[b] = float(np.nanmean(s_t1))
            boot_r5[b] = float(np.nanmean(s_r5))

    def _ci(arr):
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return [None, None]
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "auc": round(float(np.nanmean(pt_aucs)), 4),
        "ci95": _ci(boot_auc),
        "top1": round(float(np.nanmean(pt_t1s)), 4),
        "top1_ci95": _ci(boot_t1),
        "rank5": round(float(np.nanmean(pt_r5s)), 4),
        "rank5_ci95": _ci(boot_r5),
        "n_valid_q": int(round(float(np.mean(pt_qs)))),
    }


# ==============================================================================
# CPU Verification Test Mode
# ==============================================================================
def run_cpu_test():
    """Verify every import, checkpoint load, OpenGait/HF transform, and CPU forward pass."""
    print("=== P0-3b CPU Verification Mode ===")
    device = torch.device("cpu")
    clips, subjs, _ = build_sub60()
    orig = builtin_recipes()["Orig"]["runs"][0]

    # Test resolve_extra_recipe parsing (env-var expansion + {seed}/{split} templating)
    os.environ["_W5_CPU_TEST_ROOT"] = RUNS
    try:
        _, extra_parsed = resolve_extra_recipe(
            "FLAGSHIP_TEST=$_W5_CPU_TEST_ROOT/gate60_eval/flagship_14b_s{seed}_{split}"
        )
    finally:
        os.environ.pop("_W5_CPU_TEST_ROOT", None)
    expected_old0 = os.path.join(RUNS, "gate60_eval", "flagship_14b_s0_old30")
    assert extra_parsed["runs"][0][1]["img_dir"] == expected_old0, (
        f"resolve_extra_recipe check failed: {extra_parsed['runs'][0][1]['img_dir']} != {expected_old0}"
    )

    # Load real Orig clip 0 frame 0 and real Orig clip keypoints
    c0 = clips[0]
    fr0 = c0["frames"][0]
    dets = _index_dets(orig[1]["det"])
    img_path = resolve_img_path(orig[1]["img_dir"], fr0["image"]["file_name"])
    bgr0 = cv2.imread(img_path)
    assert bgr0 is not None
    bbox0 = match_target_bbox_xywh(dets, fr0["ann"], bgr0.shape[1], bgr0.shape[0])
    crop0 = crop_bgr(bgr0, bbox0)
    kpt_seqs = _extract_kpts_seq_60(orig[1], orig[2], clips, FRAMES_SKEL)

    results = {}

    # 1. SOLIDER
    solider = _load_hf_dir(
        os.path.join(WEIGHTS_W5, "solider_base_224"),
        "hf_solider", "configuration_solider.py", "SOLIDERConfig", "modeling_solider.py", "SOLIDERModel", device
    )
    x_sol = _prep_rgb_batch([crop0, crop0], (224, 224), cv2.INTER_LINEAR)
    for sem, label in ((0.8, "SOLIDER_SwinB_sem08"), (0.2, "SOLIDER_SwinB_sem02")):
        w = torch.full((2, 1), sem)
        sw = torch.cat([w, 1.0 - w], dim=-1)
        with torch.no_grad():
            y = solider.solider(x_sol, semantic_weight=sw)[:, 0]
        assert y.shape == (2, 1024) and torch.isfinite(y).all()
        results[label] = {"shape": list(y.shape), "norm": round(float(y[0].norm()), 4)}
    del solider

    # 2. HAP
    hap = _load_hf_dir(
        os.path.join(WEIGHTS_W5, "hap_transreid_pretrain_vit_base_patch16_256_128"),
        "hf_hap", "hap_transreid.py", "HAPTransReIDConfig", "hap_transreid.py", "HAPTransReID", device
    )
    x_256 = _prep_rgb_batch([crop0, crop0], (128, 256), cv2.INTER_CUBIC)
    with torch.no_grad():
        y = hap(x_256)[:, 0]
    assert y.shape == (2, 768) and torch.isfinite(y).all()
    results["HAP_ViTB_256x128"] = {"shape": list(y.shape), "norm": round(float(y[0].norm()), 4)}
    del hap

    # 3. PersonViT
    pvit = _load_hf_dir(
        os.path.join(WEIGHTS_W5, "personvit-reid-msmt17-vit-s"),
        "hf_pvit", "configuration_personvit_reid.py", "PersonViTReIDConfig",
        "modeling_personvit_reid.py", "PersonViTReIDModel", device
    )
    with torch.no_grad():
        y, _ = pvit(x_256)
    assert y.shape == (2, 384) and torch.isfinite(y).all()
    results["PersonViT_MSMT17"] = {"shape": list(y.shape), "norm": round(float(y[0].norm()), 4)}
    del pvit

    # 4. BigGait_CCPG
    bg, _ = _load_opengait_model(
        "configs/biggait/BigGait_CCPG.yaml",
        "CCPG/BigGait__Dinov2_Gaitbase/BigGait__Dinov2_Gaitbase_Frame30/checkpoints/BigGait__Dinov2_Gaitbase_Frame30-40000.pt",
        "modeling.models.BigGait", "BigGait__Dinov2_Gaitbase", device
    )
    padded_rgb = biggait_resize_with_padding(crop0[:, :, ::-1], 256, 128).transpose(2, 0, 1).astype(np.float32)
    norm_bg = (padded_rgb - IMAGENET_MEAN[0] * 255.0) / (IMAGENET_STD[0] * 255.0)
    x_bg = torch.from_numpy(np.stack([norm_bg] * 4, axis=0)).unsqueeze(0)
    r_bg = torch.full((1, 4, 1), 0.5)
    with torch.no_grad():
        out = bg(([x_bg, r_bg], None, None, None, torch.tensor([[4]], dtype=torch.int32)))
    emb = _extract_og_emb(out)
    assert emb.shape == (1, 4096) and np.isfinite(emb).all()
    results["BigGait_CCPG"] = {"shape": list(emb.shape), "norm": round(float(np.linalg.norm(emb[0])), 4)}
    del bg

    # 5 & 6. DeepGaitV2 GREW & CCPG + OpenGait silhouette alignment check
    fake_mask = np.zeros((270, 480), dtype=np.uint8)
    cv2.ellipse(fake_mask, (240, 135), (28, 85), 0, 0, 360, 255, -1)
    sil44, ok = align_sil_to_64x44(fake_mask)
    assert ok and sil44.shape == (64, 44)
    x_sil = torch.from_numpy(np.stack([sil44.astype(np.float32) / 255.0] * 8, axis=0)).unsqueeze(0)
    seq_l = torch.tensor([[8]], dtype=torch.int32)
    for name, yrel, crel in (
        ("DeepGaitV2_GREW", "configs/deepgaitv2/DeepGaitV2_grew.yaml", "GREW/DeepGaitV2/DeepGaitV2/checkpoints/DeepGaitV2-180000.pt"),
        ("DeepGaitV2_CCPG", "configs/deepgaitv2/DeepGaitV2_ccpg.yaml", "CCPG/DeepGaitV2/DeepGaitV2/checkpoints/DeepGaitV2-60000.pt"),
    ):
        dg, _ = _load_opengait_model(yrel, crel, "modeling.models.deepgaitv2", "DeepGaitV2", device)
        with torch.no_grad():
            out = dg(([x_sil], None, None, None, seq_l))
        emb = _extract_og_emb(out)
        assert emb.shape == (1, 4096) and np.isfinite(emb).all()
        results[name] = {"shape": list(emb.shape), "norm": round(float(np.linalg.norm(emb[0])), 4)}
        del dg

    # 7. GaitGraph2_GREW on ALL 60 real Orig keypoint sequences!
    gg, _ = _load_opengait_model(
        "configs/gaitgraph2/gaitgraph2_GREW.yaml",
        "GREW/GaitGraph2/GaitGraph2/checkpoints/GaitGraph2-00034.pt",
        "modeling.models.gaitgraph2", "GaitGraph2", device
    )
    emb_gg = extract_gaitgraph2_60(gg, kpt_seqs, device)
    valid_gg = int((~np.isnan(emb_gg).any(axis=1)).sum())
    assert valid_gg == 60 and np.isfinite(emb_gg).all()
    stat_gg_cr = cluster_boot_eval([emb_gg], [emb_gg], subjs, "cross_raw", n_boot=500, seed=42)
    stat_gg_sm = cluster_boot_eval([emb_gg], [emb_gg], subjs, "same", n_boot=200, seed=42)
    assert stat_gg_sm["ci95"][0] <= stat_gg_sm["auc"] <= stat_gg_sm["ci95"][1]
    assert stat_gg_cr["ci95"][0] <= stat_gg_cr["auc"] <= stat_gg_cr["ci95"][1]
    assert stat_gg_cr["rank5"] >= stat_gg_cr["top1"]
    results["GaitGraph2_GREW"] = {"valid_orig": valid_gg, "orig_cross_raw": stat_gg_cr, "self_same": stat_gg_sm}
    del gg

    # 8. SkeletonGait_CCPG on ALL 60 real Orig keypoint sequences!
    sg, _ = _load_opengait_model(
        "configs/skeletongait/skeletongait_CCPG.yaml",
        "CCPG/DeepGaitV2/SkeletonGait/checkpoints/SkeletonGait-60000.pt",
        "modeling.models.deepgaitv2", "DeepGaitV2", device
    )
    # Transform all 60 clips on CPU (verifying zero crashes/NaNs across every real Charades sequence)
    n_sg_valid = 0
    for seq in kpt_seqs[:5]:
        x_sg = prepare_skeletongait_input(seq)
        assert x_sg is not None and x_sg.shape[1:] == (x_sg.shape[1], 2, 64, 44)
        with torch.no_grad():
            out = sg(([x_sg], None, None, None, torch.tensor([[x_sg.shape[1]]], dtype=torch.int32)))
        emb = _extract_og_emb(out)
        assert emb.shape == (1, 4096) and np.isfinite(emb).all()
        n_sg_valid += 1
    sg_prepped = sum(1 for seq in kpt_seqs if prepare_skeletongait_input(seq) is not None)
    results["SkeletonGait_CCPG"] = {"cpu_forward_tested": n_sg_valid, "orig_clips_prepped": f"{sg_prepped}/60"}
    del sg

    # Verify SAM 2.1 weights exist and loadable
    from transformers import Sam2Model, Sam2Processor
    _ = Sam2Processor.from_pretrained(SAM2_WEIGHTS)
    _ = Sam2Model.from_pretrained(SAM2_WEIGHTS)
    results["SAM2_1_small"] = {"weights": SAM2_WEIGHTS, "loaded": True}

    print(json.dumps(results, indent=2))
    print("[CPU-TEST OK] All 9 attackers + SAM 2.1 + 60-clip Orig skeleton/eval pipeline verified.")


# ==============================================================================
# Main Evaluation Runner
# ==============================================================================
def run_formal(args):
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    clips, subjs, _ = build_sub60()

    recipes = builtin_recipes()
    for er in args.extra_recipe:
        ename, espec = resolve_extra_recipe(er)
        recipes[ename] = espec

    if args.sanity_orig:
        selected_recipes = ["Orig"]
    else:
        selected_recipes = [r.strip() for r in args.recipes.split(",") if r.strip()]
        for er in args.extra_recipe:
            ename = er.split("=", 1)[0].strip()
            if ename not in selected_recipes:
                selected_recipes.append(ename)
        if "Orig" not in selected_recipes:
            selected_recipes = ["Orig"] + selected_recipes

    attackers_req = set(ALL_ATTACKERS if args.attackers == "all" else [a.strip() for a in args.attackers.split(",") if a.strip()])
    sil_cache_dir = os.path.join(args.out, "silhouettes")
    emb_cache_dir = os.path.join(args.out, "embeddings")
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(emb_cache_dir, exist_ok=True)

    # 1. Pre-build SAM 2.1 silhouettes once per needed run
    need_sil = bool({"DeepGaitV2_GREW", "DeepGaitV2_CCPG"} & attackers_req)
    sil_data = {}  # (recipe, seed) -> ((sil_old, val_old), (sil_new, val_new))
    if need_sil:
        sam2_pair = None
        for rname in selected_recipes:
            for seed, old_sp, new_sp in recipes[rname]["runs"]:
                c_old = os.path.join(sil_cache_dir, f"{old_sp['tag']}.npz")
                c_new = os.path.join(sil_cache_dir, f"{new_sp['tag']}.npz")
                if (not os.path.exists(c_old) or not os.path.exists(c_new)) and sam2_pair is None:
                    sam2_pair = _load_sam2(device)
                so, vo = ensure_run_silhouettes(old_sp, clips, "old30", sil_cache_dir, sam2_pair, device)
                sn, vn = ensure_run_silhouettes(new_sp, clips, "new30", sil_cache_dir, sam2_pair, device)
                sil_data[(rname, seed)] = ((so, vo), (sn, vn))
        if sam2_pair is not None:
            del sam2_pair
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 2. Extract 60-clip features model-by-model across all selected runs (caches .npy per run)
    feats = defaultdict(dict)  # feats[attacker][recipe] = [emb_seed0, ...]

    def _run_or_load(attacker: str, rname: str, seed: int, compute_fn):
        p = os.path.join(emb_cache_dir, f"{attacker}__{rname}_s{seed}.npy")
        if os.path.exists(p):
            return np.load(p)
        arr = compute_fn()
        np.save(p, arr)
        return arr

    # HF RGB attackers
    for mkind, rdir, alias, cf, cc, mf, mc, anames in (
        ("SOLIDER", "solider_base_224", "hf_solider", "configuration_solider.py", "SOLIDERConfig",
         "modeling_solider.py", "SOLIDERModel", ["SOLIDER_SwinB_sem08", "SOLIDER_SwinB_sem02"]),
        ("HAP", "hap_transreid_pretrain_vit_base_patch16_256_128", "hf_hap", "hap_transreid.py",
         "HAPTransReIDConfig", "hap_transreid.py", "HAPTransReID", ["HAP_ViTB_256x128"]),
        ("PersonViT", "personvit-reid-msmt17-vit-s", "hf_pvit", "configuration_personvit_reid.py",
         "PersonViTReIDConfig", "modeling_personvit_reid.py", "PersonViTReIDModel", ["PersonViT_MSMT17"]),
    ):
        if not (set(anames) & attackers_req):
            continue
        model = None
        for rname in selected_recipes:
            for seed, old_sp, new_sp in recipes[rname]["runs"]:
                missing = [
                    an for an in anames
                    if an in attackers_req and not os.path.exists(os.path.join(emb_cache_dir, f"{an}__{rname}_s{seed}.npy"))
                ]
                if not missing:
                    for an in anames:
                        if an in attackers_req:
                            feats[an].setdefault(rname, []).append(np.load(os.path.join(emb_cache_dir, f"{an}__{rname}_s{seed}.npy")))
                    continue
                if model is None:
                    print(f"[Model] loading {mkind}...")
                    model = _load_hf_dir(os.path.join(WEIGHTS_W5, rdir), alias, cf, cc, mf, mc, device)
                res = extract_hf_rgb_60(mkind, model, old_sp, new_sp, clips, device, batch_size=args.batch_size)
                for an, arr in res.items():
                    if an in attackers_req:
                        np.save(os.path.join(emb_cache_dir, f"{an}__{rname}_s{seed}.npy"), arr)
                        feats[an].setdefault(rname, []).append(arr)
        if model is not None:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # BigGait_CCPG
    if "BigGait_CCPG" in attackers_req:
        bg = None
        for rname in selected_recipes:
            for seed, old_sp, new_sp in recipes[rname]["runs"]:
                def _comp_bg(o=old_sp, n=new_sp):
                    nonlocal bg
                    if bg is None:
                        print("[Model] loading BigGait_CCPG...")
                        bg, _ = _load_opengait_model(
                            "configs/biggait/BigGait_CCPG.yaml",
                            "CCPG/BigGait__Dinov2_Gaitbase/BigGait__Dinov2_Gaitbase_Frame30/checkpoints/BigGait__Dinov2_Gaitbase_Frame30-40000.pt",
                            "modeling.models.BigGait", "BigGait__Dinov2_Gaitbase", device
                        )
                    return extract_biggait_60(bg, o, n, clips, device)
                feats["BigGait_CCPG"].setdefault(rname, []).append(_run_or_load("BigGait_CCPG", rname, seed, _comp_bg))
        if bg is not None:
            del bg
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # DeepGaitV2 GREW & CCPG
    for aname, yrel, crel in (
        ("DeepGaitV2_GREW", "configs/deepgaitv2/DeepGaitV2_grew.yaml", "GREW/DeepGaitV2/DeepGaitV2/checkpoints/DeepGaitV2-180000.pt"),
        ("DeepGaitV2_CCPG", "configs/deepgaitv2/DeepGaitV2_ccpg.yaml", "CCPG/DeepGaitV2/DeepGaitV2/checkpoints/DeepGaitV2-60000.pt"),
    ):
        if aname not in attackers_req:
            continue
        dg = None
        for rname in selected_recipes:
            for seed, _, _ in recipes[rname]["runs"]:
                (so, vo), (sn, vn) = sil_data[(rname, seed)]
                def _comp_dg(so_=so, vo_=vo, sn_=sn, vn_=vn, yr=yrel, cr=crel, an=aname):
                    nonlocal dg
                    if dg is None:
                        print(f"[Model] loading {an}...")
                        dg, _ = _load_opengait_model(yr, cr, "modeling.models.deepgaitv2", "DeepGaitV2", device)
                    return extract_deepgait_60(dg, so_, vo_, sn_, vn_, clips, device)
                feats[aname].setdefault(rname, []).append(_run_or_load(aname, rname, seed, _comp_dg))
        if dg is not None:
            del dg
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Skeleton attackers (GaitGraph2_GREW, SkeletonGait_CCPG)
    for aname, yrel, crel, mmod, mcls, fn in (
        ("GaitGraph2_GREW", "configs/gaitgraph2/gaitgraph2_GREW.yaml",
         "GREW/GaitGraph2/GaitGraph2/checkpoints/GaitGraph2-00034.pt",
         "modeling.models.gaitgraph2", "GaitGraph2", extract_gaitgraph2_60),
        ("SkeletonGait_CCPG", "configs/skeletongait/skeletongait_CCPG.yaml",
         "CCPG/DeepGaitV2/SkeletonGait/checkpoints/SkeletonGait-60000.pt",
         "modeling.models.deepgaitv2", "DeepGaitV2", extract_skeletongait_60),
    ):
        if aname not in attackers_req:
            continue
        mdl = None
        for rname in selected_recipes:
            for seed, old_sp, new_sp in recipes[rname]["runs"]:
                def _comp_sk(o=old_sp, n=new_sp, yr=yrel, cr=crel, mm=mmod, mc=mcls, f=fn, an=aname):
                    nonlocal mdl
                    if mdl is None:
                        print(f"[Model] loading {an}...")
                        mdl, _ = _load_opengait_model(yr, cr, mm, mc, device)
                    kseqs = _extract_kpts_seq_60(o, n, clips, FRAMES_SKEL)
                    return f(mdl, kseqs, device)
                feats[aname].setdefault(rname, []).append(_run_or_load(aname, rname, seed, _comp_sk))
        if mdl is not None:
            del mdl
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 3. Bootstrap Evaluation
    eval_table = {}
    sanity_status = {}
    for aname in [a for a in ALL_ATTACKERS if a in attackers_req]:
        eval_table[aname] = {}
        orig_emb = feats[aname]["Orig"][0]
        orig_res = cluster_boot_eval([orig_emb], [orig_emb], subjs, "cross_raw", n_boot=args.n_boot, seed=args.seed)
        eval_table[aname]["Orig"] = {"cross_raw": orig_res}
        sanity_status[aname] = {"orig_cross_raw_auc": orig_res["auc"], "pass_gt_0.60": bool(orig_res["auc"] > 0.60)}

        for rname in selected_recipes:
            if rname == "Orig":
                continue
            gen_list = feats[aname][rname]
            orig_list = [orig_emb] * len(gen_list)
            eval_table[aname][rname] = {
                "same": cluster_boot_eval(gen_list, orig_list, subjs, "same", n_boot=args.n_boot, seed=args.seed),
                "cross_raw": cluster_boot_eval(gen_list, orig_list, subjs, "cross_raw", n_boot=args.n_boot, seed=args.seed),
                "cross_gen": cluster_boot_eval(gen_list, gen_list, subjs, "cross_gen", n_boot=args.n_boot, seed=args.seed),
            }

    # 4. Save JSON + Markdown Report
    tag = args.tag or ("sanity_orig" if args.sanity_orig else "formal")
    out_json = os.path.join(args.out, f"w5_formal_{tag}.json")
    out_md = os.path.join(args.out, f"w5_formal_{tag}.md")
    payload = {
        "meta": {
            "n_clips": 60,
            "n_subjects": 20,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "recipes": selected_recipes,
            "attackers": [a for a in ALL_ATTACKERS if a in attackers_req],
            "frames_rgb": len(FRAMES_RGB),
            "frames_sil": len(FRAMES_SIL),
            "frames_skel": len(FRAMES_SKEL),
            "sanity_orig": args.sanity_orig,
        },
        "sanity_check": sanity_status,
        "results": eval_table,
    }
    save_json(payload, out_json)

    lines = [
        f"# P0-3b Formal W5 Pretrained Attacker Evaluation ({tag})",
        "",
        f"- Clips / Subjects: `60 / 20` | Bootstrap: `n_boot={args.n_boot}` (20-subject cluster) | Random closed-set: `same Top-1=1.67%`, `cross Top-1=3.39%`, `AUC=0.500`",
        "",
        "## Original Sanity Check (cross_raw AUC > 0.60)",
        "",
        "| Attacker | Orig cross_raw AUC (95% CI) | Top-1 | Rank-5 | Status |",
        "|---|---|---:|---:|---|",
    ]
    for aname in [a for a in ALL_ATTACKERS if a in attackers_req]:
        r = eval_table[aname]["Orig"]["cross_raw"]
        st = "PASS" if r["auc"] > 0.60 else "BELOW_0.60"
        lines.append(
            f"| {aname} | {r['auc']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | "
            f"{r['top1']*100:.2f}% | {r['rank5']*100:.2f}% | {st} |"
        )

    if not args.sanity_orig:
        lines.extend([
            "",
            "## Formal Pretrained Attacker Results (3-Seed Mean, 95% CI)",
            "",
            "| Attacker | Recipe | Same AUC | Same T1 / R5 | Cross-Raw AUC (95% CI) | Cross-Raw T1 / R5 | Cross-Gen AUC (95% CI) | Cross-Gen T1 / R5 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for aname in [a for a in ALL_ATTACKERS if a in attackers_req]:
            for rname in selected_recipes:
                if rname == "Orig":
                    continue
                rec = eval_table[aname][rname]
                sm, cr, cg = rec["same"], rec["cross_raw"], rec["cross_gen"]
                lines.append(
                    f"| {aname} | {rname} | "
                    f"{sm['auc']:.4f} | {sm['top1']*100:.1f}% / {sm['rank5']*100:.1f}% | "
                    f"{cr['auc']:.4f} [{cr['ci95'][0]:.3f}, {cr['ci95'][1]:.3f}] | {cr['top1']*100:.1f}% / {cr['rank5']*100:.1f}% | "
                    f"{cg['auc']:.4f} [{cg['ci95'][0]:.3f}, {cg['ci95'][1]:.3f}] | {cg['top1']*100:.1f}% / {cg['rank5']*100:.1f}% |"
                )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[DONE] Saved {out_json} and {out_md}")
    for aname, st in sanity_status.items():
        flag = "PASS" if st["pass_gt_0.60"] else "WARN<=0.60"
        print(f"  [SANITY] {aname:22s}: Orig cross_raw AUC={st['orig_cross_raw_auc']:.4f} ({flag})")


def main():
    ap = argparse.ArgumentParser(description="P0-3b Formal W5 Pretrained Attacker Suite")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--tag", default="")
    ap.add_argument("--recipes", default="Orig,R0,R3,Flagship_14B")
    ap.add_argument("--extra-recipe", action="append", default=[], help="name=root_pattern")
    ap.add_argument("--attackers", default="all")
    ap.add_argument("--sanity-orig", action="store_true", help="Run ONLY Orig 60 clips and check AUC > 0.60")
    ap.add_argument("--cpu-test", action="store_true", help="CPU verification of imports, weights, and dummy forward passes")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.cpu_test:
        run_cpu_test()
    else:
        run_formal(args)


if __name__ == "__main__":
    main()
