"""P0-5a: Prompt Ablation on old30 (seed_off=0) comparing:
  - arm0_noapp        (reference at $RUNS_DIR/gate60_eval/flagship_14b_s0_old30, per-clip captions_noapp + asset_desc)
  - arm1_generic_desc (fixed generic indoor prompt + asset_desc)
  - arm2_template_only (ONLY 2 prompts total: front vs back template, NO asset_desc)

Outputs frames to:
  $RUNS_DIR/prompt_ablation/<arm>/images/<arm>/<file_name>
Evaluates via pipeline env predict.py + score_run_metrics.py, plus target-crop reference-asset OSNet fidelity,
foreground Laplacian sharpness, and old30 privacy/face metrics, writing ablation_summary.json.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import ASSET_BANK_DIR as DEFAULT_BANK_DIR, E2R_MASKS, RUNS, SUBSET_E2R, image_path, load_json, save_json
from pipeline.asset_bank import AssetBank
from pipeline.engine_14b import (
    BACKVIEW_PREFIX, DEFAULT_14B_LORA, Flagship14BEngine, gen_size_480p,
)
from pipeline.wholebody_pose import condition_wholebody_no_face

DEFAULT_ARM0_RUN = "flagship_14b_s0_old30"
LEGACY_ARM0_RUN = "v2_14b_s0_old30"
GATE60_ROOT = os.path.join(RUNS, "gate60_eval")
OUT_ROOT = os.path.join(RUNS, "prompt_ablation")
DW_OLD = os.path.join(RUNS, "dwpose_cache")
E2R_RAW_IMAGES = f"{RUNS}/E2R/images/e2r_raw"
E2R_RAW_PREDS = f"{RUNS}/E2R/preds/e2r_raw"

PIPELINE_PY = os.environ.get("EVAL_PYTHON", sys.executable)
W2_CODE = os.path.dirname(os.path.abspath(__file__))
GATE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_arm0(arm0_run: Optional[str] = None):
    if arm0_run:
        return arm0_run, os.path.join(GATE60_ROOT, arm0_run)
    for cand in (DEFAULT_ARM0_RUN, LEGACY_ARM0_RUN):
        cdir = os.path.join(GATE60_ROOT, cand)
        if os.path.isdir(cdir):
            return cand, cdir
    return DEFAULT_ARM0_RUN, os.path.join(GATE60_ROOT, DEFAULT_ARM0_RUN)

ARM1_PREFIX = "A person performing daily indoor activities in a room. "
ARM2_TEMPLATE = "A candid home video of a person performing daily indoor activities in natural lighting."


def load_dwpose_old30(cid: str):
    z = np.load(os.path.join(DW_OLD, f"{cid}_dwpose133.npz"), allow_pickle=True)
    kps = [np.asarray(k, np.float32) for k in z["kpts"]]
    scs = [np.asarray(sc, np.float32) for sc in z["scores"]]
    return kps, scs


def build_jobs(bank: AssetBank, arm0_dir: str):
    sub = load_json(SUBSET_E2R)
    im_by_clip = defaultdict(list)
    for im in sub["images"]:
        im_by_clip[im["id"] // 1000].append(im)

    jobs = []
    for c in sub["clips"]:
        cid, ci = c["clip"], int(c["index"])
        ims = sorted(im_by_clip[ci], key=lambda x: x["t"])
        meta_path = os.path.join(arm0_dir, "clip_meta", f"{cid}.json")
        meta = load_json(meta_path)
        assert int(meta["ci"]) == ci, f"ci mismatch for {cid}: {meta['ci']} vs {ci}"
        assert int(meta["seed_off"]) == 0, f"seed_off mismatch for {cid}: {meta['seed_off']}"

        asset_id = meta["asset_id"]
        is_back = bool(meta["is_back"])
        asset = bank.get(asset_id)
        asset_desc = asset.get("vlm_appearance_desc") or asset["appearance_desc"]

        p_arm1 = (BACKVIEW_PREFIX if is_back else "") + ARM1_PREFIX + asset_desc
        p_arm2 = (BACKVIEW_PREFIX if is_back else "") + ARM2_TEMPLATE
        jobs.append(dict(
            clip=cid,
            ci=ci,
            subject=c["subject"],
            seed=100 + 0 + ci,
            ims=ims,
            asset=asset,
            asset_id=asset_id,
            is_back=is_back,
            arm1_prompt=p_arm1,
            arm2_prompt=p_arm2,
        ))
    return sub, jobs


def prep_job_conds(job):
    cid = job["clip"]
    ims = job["ims"]
    kps, scs = load_dwpose_old30(cid)
    frames, unions = [], []
    for im in ims:
        fp = image_path("e2r_raw", im["file_name"])
        mp = f"{E2R_MASKS}/{im['id']}.png"
        frames.append(cv2.imread(fp))
        unions.append(cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 0)

    h, w = frames[0].shape[:2]
    H, W = gen_size_480p(h, w)
    conds, masks = [], []
    for f, u, kp, sc in zip(frames, unions, kps, scs):
        cp, mp_pil = condition_wholebody_no_face(f, u, kp, sc, H, W, colors="standard", fill="black", stick=2)
        conds.append(cp)
        masks.append(mp_pil)
    ref_img = Image.open(job["asset"]["image_path"]).convert("RGB")
    return dict(frames=frames, unions=unions, conds=conds, masks=masks, ref_img=ref_img, h=h, w=w, H=H, W=W)


def run_arm_generation(arm_name: str, jobs: list, dry_run: bool = False):
    arm_dir = os.path.join(OUT_ROOT, arm_name)
    img_dir = os.path.join(arm_dir, "images", arm_name)
    meta_dir = os.path.join(arm_dir, "clip_meta")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    pending = []
    for j in jobs:
        last_png = os.path.join(img_dir, j["ims"][-1]["file_name"])
        meta_p = os.path.join(meta_dir, f"{j['clip']}.json")
        if os.path.exists(last_png) and os.path.exists(meta_p):
            continue
        pending.append(j)

    if arm_name == "arm1_generic_desc":
        prompts_dict = {j["clip"]: j["arm1_prompt"] for j in pending}
        key_fn = lambda j: j["clip"]
    elif arm_name == "arm2_template_only":
        prompts_dict = {
            "front": ARM2_TEMPLATE,
            "back": BACKVIEW_PREFIX + ARM2_TEMPLATE,
        }
        key_fn = lambda j: "back" if j["is_back"] else "front"
    else:
        raise ValueError(arm_name)

    print(
        f"[P0-5a {arm_name}] pending={len(pending)}/{len(jobs)} | unique_prompts={len(prompts_dict)}",
        flush=True,
    )
    if dry_run or not pending:
        return

    engine = Flagship14BEngine(lora_ckpt=DEFAULT_14B_LORA, use_compile=True)
    pe_map = engine.encode_prompts_and_load_gpu(prompts_dict)

    t_all = time.time()
    secs = []
    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_next = ex.submit(prep_job_conds, pending[0])
            for idx, j in enumerate(pending):
                data = fut_next.result()
                if idx + 1 < len(pending):
                    fut_next = ex.submit(prep_job_conds, pending[idx + 1])

                pkey = key_fn(j)
                t0 = time.time()
                gen_bgrs, did_gray = engine.generate_window(
                    conds=data["conds"],
                    masks=data["masks"],
                    ref_img=data["ref_img"],
                    prompt_embed=pe_map[pkey],
                    H=data["H"],
                    W=data["W"],
                    orig_w=data["w"],
                    orig_h=data["h"],
                    seed=j["seed"],
                    is_back_view=j["is_back"],
                    orig_frames_bgr=data["frames"],
                    unions=data["unions"],
                    auto_grayscale=True,
                )
                dt = time.time() - t0
                secs.append(dt)

                for im, gb in zip(j["ims"], gen_bgrs):
                    cv2.imwrite(os.path.join(img_dir, im["file_name"]), gb)

                prompt_txt = j["arm1_prompt"] if arm_name == "arm1_generic_desc" else j["arm2_prompt"]
                save_json(dict(
                    clip=j["clip"],
                    ci=j["ci"],
                    seed_off=0,
                    seed=j["seed"],
                    asset_id=j["asset_id"],
                    is_back=j["is_back"],
                    prompt_key=pkey,
                    prompt=prompt_txt,
                    sec=round(dt, 2),
                    did_gray=did_gray,
                ), os.path.join(meta_dir, f"{j['clip']}.json"))

                if (idx + 1) <= 3 or (idx + 1) % 10 == 0 or (idx + 1) == len(pending):
                    avg_s = float(np.mean(secs[-15:]))
                    eta_m = (len(pending) - (idx + 1)) * avg_s / 60.0
                    print(
                        f"  [{arm_name}] {idx+1:2d}/{len(pending)} {j['clip']} | {dt:.1f}s "
                        f"(avg={avg_s:.1f}s) | back={j['is_back']} | ETA={eta_m:.1f}m",
                        flush=True,
                    )
    finally:
        engine.close()
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[P0-5a {arm_name}] Gen DONE in {(time.time() - t_all)/60.0:.2f}m", flush=True)


def run_arm_eval(arm_name: str):
    arm_dir = os.path.join(OUT_ROOT, arm_name)
    if os.path.exists(os.path.join(arm_dir, "emb", "dino.npy")) and os.path.exists(os.path.join(arm_dir, "metrics.json")):
        print(f"[P0-5a {arm_name}] Eval already complete -> skip", flush=True)
        return

    images_root = os.path.join(arm_dir, "images")
    preds_root = os.path.join(arm_dir, "preds")
    raw_link = os.path.join(images_root, "e2r_raw")
    os.makedirs(preds_root, exist_ok=True)

    # predict.py --tasks ...,face,... resolves data["raw"] ("e2r_raw") via IMAGE_ROOT/e2r_raw
    created_link = False
    if not os.path.exists(raw_link):
        os.symlink(E2R_RAW_IMAGES, raw_link)
        created_link = True

    try:
        cmd_pred = [
            PIPELINE_PY, "-u", os.path.join(W2_CODE, "predict.py"),
            "--data", "charades_e2r",
            "--tasks", "det,pose,face,body,body_in,dino",
            "--methods", arm_name,
            "--subset", SUBSET_E2R,
            "--images-root", images_root,
            "--preds-root", preds_root,
        ]
        print(f"[P0-5a {arm_name}] Running predict.py...", flush=True)
        with open(os.path.join(arm_dir, "predict.log"), "w", encoding="utf-8") as lf:
            subprocess.run(cmd_pred, cwd=W2_CODE, stdout=lf, stderr=subprocess.STDOUT, check=True)
    finally:
        if created_link and os.path.islink(raw_link):
            os.unlink(raw_link)

    cmd_met = [
        PIPELINE_PY, "-u", os.path.join(W2_CODE, "score_run_metrics.py"),
        "--run", arm_name,
        "--preds-root", preds_root,
        "--out", arm_dir,
        "--subset", SUBSET_E2R,
    ]
    print(f"[P0-5a {arm_name}] Running score_run_metrics.py...", flush=True)
    with open(os.path.join(arm_dir, "metrics.log"), "w", encoding="utf-8") as lf:
        subprocess.run(cmd_met, cwd=W2_CODE, stdout=lf, stderr=subprocess.STDOUT, check=True)


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def compute_arm_extra_metrics(arm_label: str, run_name: str, arm_dir: str, sub: dict, bank_feats_by_id: dict, clip_asset_map: dict):
    m_json = load_json(os.path.join(arm_dir, "metrics.json"))
    img_dir = os.path.join(arm_dir, "images", run_name)

    img_to_ci = {im["id"]: im["id"] // 1000 for im in sub["images"]}
    ann_to_ci = {a["id"]: img_to_ci[a["image_id"]] for a in sub["annotations"] if a.get("e0_target")}
    t_of = {im["id"]: im["t"] for im in sub["images"]}
    ann_info = {a["id"]: (a["image_id"] // 1000, t_of[a["image_id"]], a["bbox"][3])
                for a in sub["annotations"] if a.get("e0_target")}

    ann_ids = np.load(os.path.join(arm_dir, "emb", "ann_ids.npy"))
    ref_mat = np.stack([bank_feats_by_id[clip_asset_map[ann_to_ci[int(a)]]] for a in ann_ids]).astype(np.float32)
    ref_mat = _l2norm(ref_mat)

    fg_emb = _l2norm(np.load(os.path.join(arm_dir, "emb", "body_fg.npy")).astype(np.float32))
    in_emb = _l2norm(np.load(os.path.join(arm_dir, "emb", "body_in.npy")).astype(np.float32))
    ref_osnet_fg_cos = float(np.mean(np.sum(fg_emb * ref_mat, axis=1)))
    ref_osnet_in_cos = float(np.mean(np.sum(in_emb * ref_mat, axis=1)))

    body_npz_path = os.path.join(arm_dir, "preds", run_name, "body.npz")
    ref_osnet_box_cos = None
    if os.path.exists(body_npz_path):
        bz = np.load(body_npz_path)
        b_map = {int(aid): idx for idx, aid in enumerate(bz["ann_ids"])}
        b_emb = _l2norm(np.stack([bz["emb"][b_map[int(a)]] for a in ann_ids]).astype(np.float32))
        ref_osnet_box_cos = float(np.mean(np.sum(b_emb * ref_mat, axis=1)))

    sharp_vals = []
    for im in sub["images"]:
        fp = os.path.join(img_dir, im["file_name"])
        bgr = cv2.imread(fp)
        if bgr is None:
            raise FileNotFoundError(f"Missing generated frame: {fp}")
        m_coarse = cv2.imread(f"{E2R_MASKS}/{im['id']}.png", cv2.IMREAD_GRAYSCALE) > 0
        if int(m_coarse.sum()) > 100:
            lap = cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F)
            sharp_vals.append(float(lap[m_coarse].var()))
    fg_sharp_mean = float(np.mean(sharp_vals))
    fg_sharp_med = float(np.median(sharp_vals))

    for p in (W2_CODE, GATE_PARENT):
        if p not in sys.path:
            sys.path.insert(0, p)
    from pipeline import metrics_video as V
    from eval.gate.identity import retrieval

    n_clips = len(sub["clips"])
    n_frames = max(t_of.values()) + 1
    subjects = np.array([c["subject"] for c in sorted(sub["clips"], key=lambda x: x["index"])])
    eye = np.eye(n_clips, dtype=bool)
    same_person = (subjects[:, None] == subjects[None, :]) & ~eye

    priv = {}
    for ch in ("body_fg", "body_in", "dino"):
        raw_z = np.load(os.path.join(E2R_RAW_PREDS, f"{ch}.npz"))
        raw_all = V.track_features(raw_z["emb"], raw_z["ann_ids"], ann_info, n_clips, "all", n_frames=n_frames)
        gen_e = np.load(os.path.join(arm_dir, "emb", f"{ch}.npy"))
        gen_all = V.track_features(gen_e, ann_ids, ann_info, n_clips, "all", n_frames=n_frames)
        gen_1 = V.track_features(gen_e, ann_ids, ann_info, n_clips, "first", n_frames=n_frames)
        gen_2 = V.track_features(gen_e, ann_ids, ann_info, n_clips, "second", n_frames=n_frames)

        ch_res = {}
        for tname, q, g, pos, exc in [
            ("same", gen_all, raw_all, eye, None),
            ("cross_raw", gen_all, raw_all, same_person, eye),
            ("cross_gen", gen_all, gen_all, same_person, eye),
            ("within", gen_1, gen_2, eye, None),
        ]:
            r = retrieval(q, g, pos, exc)
            top1 = np.where(np.isnan(r["rank"]), np.nan, (r["rank"] == 1).astype(float))
            ch_res[tname] = {
                "auc": round(float(np.nanmean(r["auc"])), 4),
                "top1": round(float(np.nanmean(top1)), 4),
            }
        priv[ch] = ch_res

    face_stats = None
    f_npz = os.path.join(arm_dir, "preds", run_name, "face.npz")
    f_det = os.path.join(arm_dir, "preds", run_name, "face_det.json")
    if os.path.exists(f_npz) and os.path.exists(f_det):
        fz = np.load(f_npz)
        rz = np.load(os.path.join(E2R_RAW_PREDS, "face.npz"))
        rmap = {int(a): i for i, a in enumerate(rz["ann_ids"])}
        pairs = [(i, rmap[int(a)]) for i, a in enumerate(fz["ann_ids"]) if int(a) in rmap]
        if pairs:
            gi = [p[0] for p in pairs]
            ri = [p[1] for p in pairs]
            ge = _l2norm(fz["emb"][gi])
            re = _l2norm(rz["emb"][ri])
            sims = np.sum(ge * re, axis=1)
            fdet = load_json(f_det)
            face_stats = {
                "n_faces": len(pairs),
                "face_cos_mean": round(float(np.mean(sims)), 4),
                "face_verify_0278": round(float(np.mean(sims >= 0.278)), 4),
                "face_redet_rate": round(float(np.mean([1.0 if v else 0.0 for v in fdet.values()])), 4) if fdet else 0.0,
            }

    secs = []
    for c in sub["clips"]:
        mp = os.path.join(arm_dir, "clip_meta", f"{c['clip']}.json")
        if os.path.exists(mp):
            secs.append(float(load_json(mp)["sec"]))

    return {
        "arm": arm_label,
        "run_name": run_name,
        "dir": arm_dir,
        "n_clips": m_json["n_clips"],
        "n_images": m_json["n_images"],
        "det_AP": round(float(m_json["det_AP"]), 4),
        "det_AP50": round(float(m_json["det_AP_AP50"]), 4),
        "det_AP75": round(float(m_json["det_AP_AP75"]), 4),
        "pose_AP": round(float(m_json["pose_AP"]), 4),
        "pose_AP50": round(float(m_json["pose_AP_AP50"]), 4),
        "pose_AP75": round(float(m_json["pose_AP_AP75"]), 4),
        "kd_dino": round(float(m_json["kd_dino"]), 4),
        "ref_osnet_box_cos": round(ref_osnet_box_cos, 4) if ref_osnet_box_cos is not None else None,
        "ref_osnet_fg_cos": round(ref_osnet_fg_cos, 4),
        "ref_osnet_in_cos": round(ref_osnet_in_cos, 4),
        "fg_sharpness_lap": round(fg_sharp_mean, 2),
        "fg_sharpness_lap_median": round(fg_sharp_med, 2),
        "privacy": priv,
        "face": face_stats,
        "gen_sec_mean": round(float(np.mean(secs)), 2) if secs else None,
        "gen_sec_total": round(float(np.sum(secs)), 1) if secs else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Only verify manifests, prompts, and paths on CPU")
    ap.add_argument("--summary-only", action="store_true", help="Recompute ablation_summary.json from completed runs")
    ap.add_argument("--arms", default="arm1_generic_desc,arm2_template_only")
    ap.add_argument("--arm0-run", default=None, help="Override reference arm0 run name under $RUNS_DIR/gate60_eval/")
    args = ap.parse_args()

    os.makedirs(OUT_ROOT, exist_ok=True)
    arm0_run, arm0_dir = resolve_arm0(args.arm0_run)
    bank = AssetBank(DEFAULT_BANK_DIR)
    sub, jobs = build_jobs(bank, arm0_dir=arm0_dir)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    if args.dry_run:
        print(f"[DRY RUN] Loaded {len(jobs)} jobs from {SUBSET_E2R}, ref={arm0_dir}")
        print(f"  Sample clip 0: {jobs[0]['clip']} ci={jobs[0]['ci']} seed={jobs[0]['seed']} "
              f"asset={jobs[0]['asset_id']} is_back={jobs[0]['is_back']}")
        print(f"  arm1 prompt[0]: {jobs[0]['arm1_prompt']}")
        print(f"  arm2 prompt[0]: {jobs[0]['arm2_prompt']}")
        back_jobs = [j for j in jobs if j["is_back"]]
        print(f"  is_back count: {len(back_jobs)}/{len(jobs)}; unique arm2 prompts: {len({j['arm2_prompt'] for j in jobs})}")
        return

    if not args.summary_only:
        for arm in arms:
            run_arm_generation(arm, jobs, dry_run=False)
            run_arm_eval(arm)

    manifest = load_json(os.path.join(DEFAULT_BANK_DIR, "manifest.json"))
    osnet_feats = np.load(os.path.join(DEFAULT_BANK_DIR, "osnet_feats.npy"))
    bank_feats_by_id = {m["asset_id"]: osnet_feats[i] for i, m in enumerate(manifest)}
    clip_asset_map = {j["ci"]: j["asset_id"] for j in jobs}

    arm_specs = [
        ("arm0_noapp", arm0_run, arm0_dir),
        ("arm1_generic_desc", "arm1_generic_desc", os.path.join(OUT_ROOT, "arm1_generic_desc")),
        ("arm2_template_only", "arm2_template_only", os.path.join(OUT_ROOT, "arm2_template_only")),
    ]
    results = {}
    for label, rname, adir in arm_specs:
        if os.path.exists(os.path.join(adir, "metrics.json")) and os.path.exists(os.path.join(adir, "emb", "dino.npy")):
            results[label] = compute_arm_extra_metrics(label, rname, adir, sub, bank_feats_by_id, clip_asset_map)

    deltas = {}
    base = results.get("arm0_noapp")
    if base:
        for label in ("arm1_generic_desc", "arm2_template_only"):
            cur = results.get(label)
            if not cur:
                continue
            d = {
                "det_AP": round(cur["det_AP"] - base["det_AP"], 4),
                "pose_AP": round(cur["pose_AP"] - base["pose_AP"], 4),
                "kd_dino": round(cur["kd_dino"] - base["kd_dino"], 4),
                "ref_osnet_fg_cos": round(cur["ref_osnet_fg_cos"] - base["ref_osnet_fg_cos"], 4),
                "ref_osnet_in_cos": round(cur["ref_osnet_in_cos"] - base["ref_osnet_in_cos"], 4),
                "fg_sharpness_lap": round(cur["fg_sharpness_lap"] - base["fg_sharpness_lap"], 2),
                "priv_body_fg_same_auc": round(
                    cur["privacy"]["body_fg"]["same"]["auc"] - base["privacy"]["body_fg"]["same"]["auc"], 4
                ),
                "priv_body_fg_cross_gen_auc": round(
                    cur["privacy"]["body_fg"]["cross_gen"]["auc"] - base["privacy"]["body_fg"]["cross_gen"]["auc"], 4
                ),
            }
            if cur["ref_osnet_box_cos"] is not None and base["ref_osnet_box_cos"] is not None:
                d["ref_osnet_box_cos"] = round(cur["ref_osnet_box_cos"] - base["ref_osnet_box_cos"], 4)
            deltas[f"{label}_vs_arm0"] = d

    decision = {}
    if base and "arm2_template_only" in results:
        d2 = deltas["arm2_template_only_vs_arm0"]
        arm2_ok = (
            d2["det_AP"] >= -0.01
            and d2["pose_AP"] >= -0.01
            and d2["kd_dino"] <= 0.02
            and d2["ref_osnet_fg_cos"] >= -0.02
        )
        decision = {
            "arm2_template_only_acceptable": bool(arm2_ok),
            "recommended_cached_prompt_mode": "arm2_template_only_2prompts" if arm2_ok else "arm1_generic_desc_or_per_asset_cached",
            "rationale": (
                f"arm2_template_only vs arm0_noapp: d_det={d2['det_AP']:+.4f}, "
                f"d_pose={d2['pose_AP']:+.4f}, d_kd={d2['kd_dino']:+.4f}, "
                f"d_ref_osnet_fg={d2['ref_osnet_fg_cos']:+.4f}, d_lap={d2['fg_sharpness_lap']:+.2f}"
            ),
        }

    summary = {
        "experiment": "P0-5a_prompt_ablation_old30_s0",
        "subset": SUBSET_E2R,
        "seed_off": 0,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arms": results,
        "deltas_vs_arm0": deltas,
        "decision": decision,
    }
    out_path = os.path.join(OUT_ROOT, "ablation_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== P0-5a ABLATION SUMMARY ===", flush=True)
    for k, v in results.items():
        print(
            f"  {k:20s} | det={v['det_AP']:.4f} pose={v['pose_AP']:.4f} kd={v['kd_dino']:.4f} "
            f"| refOSNet(box/fg/in)={v['ref_osnet_box_cos']}/{v['ref_osnet_fg_cos']:.4f}/{v['ref_osnet_in_cos']:.4f} "
            f"| lap={v['fg_sharpness_lap']:.1f} | priv_fg(same/cross_gen AUC)="
            f"{v['privacy']['body_fg']['same']['auc']:.4f}/{v['privacy']['body_fg']['cross_gen']['auc']:.4f}",
            flush=True,
        )
    if decision:
        print("DECISION:", decision, flush=True)
    print("WROTE ->", out_path, flush=True)


if __name__ == "__main__":
    main()
