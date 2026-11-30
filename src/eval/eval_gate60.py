"""Track B (P0-1a + P0-2 + Step R1): Official 60-Clip (20-Subject) x 3-Seed Benchmark Generation.

Upgrades Stage 3B gate60 to the full Track B pipeline:
  - Per-clip YOLO11x + ByteTrack (conf=0.10, iou=0.6) + SAM 2.1 + GPU DWPose 133-pt
  - Distinct per-track AssetBank sampling (exclude_ids) + calibrated sh/torso build matching
  - Per-track geometry 3-tier view mode (front / three_quarter_back / full_back)
  - Sequential far-to-near multi-person rendering (render_window_multiperson)
  - Fail-closed 8x pixelation + >=31 Gaussian blur & ArcFace leak audit (apply_fail_closed_and_audit)
  - Flagship14BEngine with VAE tiling/slicing + expandable_segments (<= 21.5 GiB) + optional UMT5 prompt cache

Outputs:
  $RUNS_DIR/gate60_eval/
    flagship_14b_s{0,1000,2000}_{old30,new30}/
      images/<run_name>/<file_name>
      clip_meta/<clip>.json   (includes per-clip privacy_audit & view_mode)
"""
import argparse
import gc
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import ASSET_BANK_DIR as DEFAULT_BANK_DIR, RUNS, SUBSET_E2R, image_path, load_json, save_json
from pipeline.models import FaceModels
from pipeline.asset_bank import AssetBank
from pipeline.multiperson_failclosed import (
    apply_fail_closed_and_audit,
    detect_track_view_mode,
    extract_tracked_persons,
    render_window_multiperson,
)
from pipeline.engine_14b import (
    DEFAULT_14B_LORA,
    Flagship14BEngine,
    estimate_video_build,
    gen_size_480p,
    prompt_prefix_for_view_mode,
)

SUB_OLD = SUBSET_E2R
SUB_NEW = f"{RUNS}/bench/w1_prep/subset_30_59.json"
OUT_ROOT = os.path.join(RUNS, "gate60_eval")
SEEDS = [0, 1000, 2000]


def load_clip_frames_from_subset(split_kind: str, ims: list):
    frames = []
    for im in ims:
        if split_kind == "old30":
            fp = image_path("e2r_raw", im["file_name"])
        else:
            fp = f"{RUNS}/bench/w1_prep/frames/{im['file_name']}"
        bgr = cv2.imread(fp)
        if bgr is None:
            raise FileNotFoundError(f"Missing frame: {fp}")
        frames.append(bgr)
    return frames


def build_jobs(seeds, clip_filter=None):
    jobs = []
    for split_kind, sub_path in [("old30", SUB_OLD), ("new30", SUB_NEW)]:
        sub = load_json(sub_path)
        im_by_clip = defaultdict(list)
        for im in sub["images"]:
            im_by_clip[im["id"] // 1000].append(im)
        cap_dir = f"{RUNS}/E2R/captions_noapp" if split_kind == "old30" else f"{RUNS}/bench/w1_prep/captions_noapp"

        for seed_off in seeds:
            run_name = f"flagship_14b_s{seed_off}_{split_kind}"
            for c in sub["clips"]:
                cid, ci = c["clip"], int(c["index"])
                if clip_filter and cid not in clip_filter:
                    continue
                ims = sorted(im_by_clip[ci], key=lambda x: x["t"])
                cap = open(os.path.join(cap_dir, f"{cid}.txt"), encoding="utf-8").read().strip()
                jobs.append(dict(
                    job_key=f"{run_name}__{cid}",
                    clip_key=(split_kind, cid),
                    run_name=run_name,
                    split_kind=split_kind,
                    seed_off=seed_off,
                    clip=cid,
                    ci=ci,
                    ims=ims,
                    cap=cap,
                ))
    return jobs


def main():
    ap = argparse.ArgumentParser(description="Track B P0-1a+P0-2 Gate60 3-Seed Runner")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--lora", default=DEFAULT_14B_LORA)
    ap.add_argument("--prompt-cache", default=None)
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--seeds", default="0,1000,2000")
    ap.add_argument("--clips", default=None, help="Optional comma-separated clip IDs for targeted/smoke runs")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    clip_filter = {c.strip() for c in args.clips.split(",") if c.strip()} if args.clips else None
    os.makedirs(args.out_root, exist_ok=True)

    jobs = build_jobs(seeds=seeds, clip_filter=clip_filter)
    my_jobs = [j for i, j in enumerate(jobs) if (i % args.num_shards) == args.shard_idx]

    pending = []
    for j in my_jobs:
        run_dir = os.path.join(args.out_root, j["run_name"])
        last_png = os.path.join(run_dir, "images", j["run_name"], j["ims"][-1]["file_name"])
        meta_p = os.path.join(run_dir, "clip_meta", f"{j['clip']}.json")
        if os.path.exists(last_png) and os.path.exists(meta_p):
            continue
        pending.append(j)

    print(f"[Gate60-P0 s{args.shard_idx}/{args.num_shards}] pending={len(pending)}/{len(my_jobs)}", flush=True)
    if not pending:
        return

    # Step 1: Extract tracked persons once per unique pending clip (YOLO+ByteTrack+SAM2+GPU DWPose), then free GPU
    unique_clips = {}
    for j in pending:
        if j["clip_key"] not in unique_clips:
            unique_clips[j["clip_key"]] = j["ims"]

    print(f"[Gate60-P0] Extracting tracked persons for {len(unique_clips)} unique clips...", flush=True)
    t_ext = time.time()
    tracked_by_clip = {}
    for idx, (ckey, ims) in enumerate(unique_clips.items()):
        split_kind, cid = ckey
        frames = load_clip_frames_from_subset(split_kind, ims)
        tracked_by_clip[ckey] = extract_tracked_persons(
            frames, primary_conf=0.35, suspect_conf=0.10, max_interp_gap=8,
        )
        if (idx + 1) <= 3 or (idx + 1) % 10 == 0 or (idx + 1) == len(unique_clips):
            nt = len(tracked_by_clip[ckey]["render_tracks"])
            print(f"  [extract] {idx+1:2d}/{len(unique_clips)} {split_kind}/{cid} -> render_tracks={nt}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Gate60-P0] Extraction done in {(time.time() - t_ext)/60.0:.2f}m", flush=True)

    # Step 2: Sample distinct per-track AssetBank assets & build prompts
    bank = AssetBank(DEFAULT_BANK_DIR)
    prompts_dict = {}
    job_plan = []
    for j in pending:
        tracked = tracked_by_clip[j["clip_key"]]
        used_ids = set()
        track_configs = []
        for tr in tracked["render_tracks"]:
            tid = tr["track_id"]
            tr_kps = [tr["kpts"][t] for t in tr["active_frames"]]
            tr_scs = [tr["scores"][t] for t in tr["active_frames"]]
            est_b, sh_t = estimate_video_build(tr_kps, tr_scs)
            view_mode, back_r = detect_track_view_mode(
                [tr["kpts"].get(t, np.zeros((133, 2), np.float32)) for t in range(tracked["n_frames"])],
                [tr["scores"].get(t, np.zeros((133,), np.float32)) for t in range(tracked["n_frames"])],
            )
            is_back = view_mode != "front"
            asset = bank.sample_for_session(
                session_id=f"gate60_s{j['seed_off']}_{j['clip']}",
                track_id=tid,
                match_mode="body_build",
                target_build=est_b,
                exclude_ids=used_ids,
            )
            used_ids.add(asset["asset_id"])
            desc = asset.get("vlm_appearance_desc") or asset["appearance_desc"]
            pkey = f"{j['job_key']}__t{tid}"
            prompts_dict[pkey] = prompt_prefix_for_view_mode(view_mode) + f"{j['cap']} {desc}"
            track_configs.append({
                "tr": tr,
                "track_id": tid,
                "asset": asset,
                "est_build": est_b,
                "sh_torso": sh_t,
                "view_mode": view_mode,
                "is_back": is_back,
                "back_r": back_r,
                "prompt_key": pkey,
            })
        job_plan.append((j, tracked, track_configs))

    # Step 3: Encode prompts (cached) + load 14B GPU engine with VAE tiling/slicing
    engine = Flagship14BEngine(lora_ckpt=args.lora, use_compile=(not args.no_compile))
    pe_map = engine.encode_prompts_cached(prompts_dict, cache_path=args.prompt_cache)
    engine.load_gpu_only()

    fm = FaceModels()
    t_loop = time.time()
    secs = []
    try:
        for idx, (j, tracked, track_configs) in enumerate(job_plan):
            frames = load_clip_frames_from_subset(j["split_kind"], j["ims"])
            h, w = tracked["height"], tracked["width"]
            H, W = gen_size_480p(h, w)
            T = len(frames)

            win_tracks = []
            for tc in track_configs:
                tr = tc["tr"]
                win_tracks.append({
                    "track_id": tc["track_id"],
                    "boxes": [tr["boxes"].get(t) for t in range(T)],
                    "masks": [tr["masks"].get(t, np.zeros((h, w), dtype=bool)) for t in range(T)],
                    "kpts": [tr["kpts"].get(t, np.zeros((133, 2), dtype=np.float32)) for t in range(T)],
                    "scores": [tr["scores"].get(t, np.zeros((133,), dtype=np.float32)) for t in range(T)],
                    "ref_img": Image.open(tc["asset"]["image_path"]).convert("RGB"),
                    "prompt_embed": pe_map[tc["prompt_key"]],
                    "view_mode": tc["view_mode"],
                    "is_back": tc["is_back"],
                })

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            working_frames, _cov, did_gray, _cond_vis = render_window_multiperson(
                engine=engine,
                orig_frames_bgr=frames,
                window_tracks=win_tracks,
                blur_only_masks=tracked["blur_only_masks"],
                H=H,
                W=W,
                seed=100 + int(j["seed_off"]) + int(j["ci"]),
                auto_grayscale=True,
            )
            dt = time.time() - t0
            secs.append(dt)
            peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

            privacy_audit = apply_fail_closed_and_audit(
                orig_frames_bgr=frames,
                working_frames_bgr=working_frames,
                render_tracks=tracked["render_tracks"],
                blur_only_masks=tracked["blur_only_masks"],
                suspect_boxes=tracked["suspect_boxes"],
                face_models=fm,
                enforce_emergency_blur=True,
            )

            run_dir = os.path.join(args.out_root, j["run_name"])
            img_dir = os.path.join(run_dir, "images", j["run_name"])
            meta_dir = os.path.join(run_dir, "clip_meta")
            os.makedirs(img_dir, exist_ok=True)
            os.makedirs(meta_dir, exist_ok=True)
            for im, gb in zip(j["ims"], working_frames):
                cv2.imwrite(os.path.join(img_dir, im["file_name"]), gb)

            track_assets_meta = [
                {
                    "track_id": tc["track_id"],
                    "asset_id": tc["asset"]["asset_id"],
                    "ethnicity": tc["asset"].get("ethnicity"),
                    "gender": tc["asset"]["gender_presentation"],
                    "build": tc["asset"]["body_build"],
                    "est_build": tc["est_build"],
                    "sh_torso": tc["sh_torso"],
                    "view_mode": tc["view_mode"],
                    "is_back": tc["is_back"],
                    "back_r": tc["back_r"],
                    "n_active_frames": len(tc["tr"]["active_frames"]),
                }
                for tc in track_configs
            ]
            primary = track_assets_meta[0] if track_assets_meta else {}
            save_json(dict(
                clip=j["clip"],
                ci=j["ci"],
                seed_off=j["seed_off"],
                n_tracks=len(track_assets_meta),
                track_assets=track_assets_meta,
                asset_id=primary.get("asset_id"),
                ethnicity=primary.get("ethnicity"),
                gender=primary.get("gender"),
                build=primary.get("build"),
                est_build=primary.get("est_build"),
                sh_torso=primary.get("sh_torso"),
                view_mode=primary.get("view_mode", "front"),
                is_back=primary.get("is_back", False),
                sec=round(dt, 2),
                did_gray=did_gray,
                peak_vram_gib=peak_vram_gib,
                privacy_audit=privacy_audit,
            ), os.path.join(meta_dir, f"{j['clip']}.json"))

            for tc in track_configs:
                pe_map.pop(tc["prompt_key"], None)

            if (idx + 1) <= 3 or (idx + 1) % 10 == 0 or (idx + 1) == len(job_plan):
                avg_s = float(np.mean(secs[-15:]))
                eta_m = (len(job_plan) - (idx + 1)) * avg_s / 60.0
                print(
                    f"[Gate60-P0 s{args.shard_idx}] {idx+1:3d}/{len(job_plan)} {j['run_name']}/{j['clip']} "
                    f"| tracks={len(track_assets_meta)} vm={primary.get('view_mode','front')} leaks={privacy_audit['post_audit_leaked_faces']} "
                    f"| {dt:.1f}s (avg={avg_s:.1f}s) | vram={peak_vram_gib:.2f}G | ETA={eta_m:.1f}m",
                    flush=True,
                )
    finally:
        engine.close()

    print(f"[Gate60-P0 s{args.shard_idx}] DONE {len(job_plan)} clips in {(time.time() - t_loop)/60.0:.1f}m", flush=True)


if __name__ == "__main__":
    main()
