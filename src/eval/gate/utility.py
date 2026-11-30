"""效用与真实感：检测 AP、姿态 AP、KD-DINOv2。

点估计优先读各 run 的 metrics.json（与 W2 的 w2_metrics.py 同口径）；区间用逐人 AP/KD 的
按人聚类配对 bootstrap。逐人 AP 用 metrics.ap_on_images 在同一 COCOeval 上重算，逐人 KD 用
metrics.kernel_distance（同段配对不计，每 4 帧取 1 帧，与 evaluate_e2.py 一致）。
"""
import json
import os

import numpy as np

from pipeline import metrics as M

KD_EVERY = 4


def _res_json(run_dir, iou_type):
    for name in (f"emb/{'det' if iou_type == 'bbox' else 'kpts'}.json",
                 f"preds/{os.path.basename(os.path.normpath(run_dir))}/"
                 f"{'det' if iou_type == 'bbox' else 'kpts'}.json"):
        p = f"{run_dir}/{name}"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{run_dir} 缺 {'det' if iou_type == 'bbox' else 'kpts'}.json")


def _eval_cache(ds, dirs, iou_type, cache):
    for d in dirs:
        key = (d, iou_type)
        if key not in cache:
            cache[key] = M.coco_eval(ds.subset_path, _res_json(d, iou_type), iou_type)
    return cache


def _read_metrics(run_dir):
    p = f"{run_dir}/metrics.json"
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _combine_metrics(ds, spec):
    dirs = ds.run_dirs(spec)
    full = [d for d in dirs if ds.dir_covers_all(d)]
    if full:
        dirs = [full[0]]
    vals, weights = {}, {}
    for d in dirs:
        m = _read_metrics(d)
        if m is None:
            continue
        w = int(m.get("n_clips", 30))
        for k in ("det_AP", "pose_AP", "kd_dino"):
            if k in m and m[k] is not None:
                vals[k] = vals.get(k, 0.0) + float(m[k]) * w
                weights[k] = weights.get(k, 0) + w
    return {k: vals[k] / weights[k] for k in vals if weights[k]}


def _per_person_ap(ds, spec, iou_type, cache):
    dirs = ds.run_dirs(spec)
    _eval_cache(ds, dirs, iou_type, cache)
    out = {}
    for p in ds.persons:
        clips = ds.clips_of_person[p]
        d = ds.dir_for_clips(spec, clips)
        E = cache[(d, iou_type)]
        out[p] = M.ap_on_images(E, ds.img_of_person[p])
    return out


def _per_person_kd(ds, spec):
    """逐人 KD：该人的 3 段生成 DINOv2 vs 原视频 DINOv2，同段配对不计；每 4 帧取 1 帧。"""
    raw_emb, raw_ann = ds.load_raw("dino")
    raw_row = {int(a): i for i, a in enumerate(raw_ann)}
    out = {}
    for p in ds.persons:
        clips = set(int(c) for c in ds.clips_of_person[p])
        d = ds.dir_for_clips(spec, clips)
        z = np.load(f"{d}/emb/dino.npy")
        a = np.load(f"{d}/emb/ann_ids.npy")
        def in_clip(ann):
            ci, t, _ = ds.ann_info[int(ann)]
            return ci in clips and t % KD_EVERY == 0
        keep = [j for j, ann in enumerate(a) if in_clip(ann)]
        if not keep:
            out[p] = float("nan")
            continue
        gen_e, gen_a = z[keep], a[keep]
        rows = [raw_row[int(a)] for a in gen_a]
        groups = np.array([ds.ann_info[int(a)][0] for a in gen_a])
        out[p] = M.kernel_distance(gen_e, raw_emb[rows], groups=groups)
    return out


def utility(ds, run_specs):
    """→ per_person[recipe][{det_AP,pose_AP,kd_dino}] 与 metrics_json[recipe]。"""
    cache = {}
    per_person = {r: {"det_AP": [], "pose_AP": [], "kd_dino": []} for r in run_specs}
    metrics_json = {}
    per_seed = {}
    for recipe, seeds in run_specs.items():
        person_vals = {k: [] for k in ("det_AP", "pose_AP", "kd_dino")}
        seed_rows = []
        for spec in seeds:
            ap_det = _per_person_ap(ds, spec, "bbox", cache)
            ap_pose = _per_person_ap(ds, spec, "keypoints", cache)
            kd = _per_person_kd(ds, spec)
            seed_rows.append({"seed": spec["seed"], "metrics_json": _combine_metrics(ds, spec),
                              "per_person": {"det_AP": ap_det, "pose_AP": ap_pose, "kd_dino": kd}})
        for p in ds.persons:
            for k in person_vals:
                vals = [r["per_person"][k].get(p, float("nan")) for r in seed_rows]
                person_vals[k].append(float(np.nanmean(vals)))
        per_person[recipe] = {k: np.array(v, float) for k, v in person_vals.items()}
        mj = [_combine_metrics(ds, spec) for spec in seeds]
        metrics_json[recipe] = {k: float(np.mean([m[k] for m in mj if k in m]))
                                for k in ("det_AP", "pose_AP", "kd_dino")}
        per_seed[recipe] = seed_rows
    return {"per_person": per_person, "metrics_json": metrics_json, "per_seed": per_seed}
