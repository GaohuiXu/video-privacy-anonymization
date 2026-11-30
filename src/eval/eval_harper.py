"""Track B (P0-1a + P0-2 + Step R1) HARPER 6-Sequence Stress Benchmark.

Upgrades step36_harper_v2.py to multi-person tracking (YOLO11x+ByteTrack+SAM2+GPU DWPose),
distinct AssetBank sampling, sh/torso fix, 3-tier view_mode, sequential multi-person rendering,
fail-closed 8x pixelation + >=31 blur & ArcFace leak audit, and VAE tiling/slicing <= 21.5 GiB.
"""
import argparse
import gc
import glob
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import ASSET_BANK_DIR as DEFAULT_BANK_DIR, HARPER_TEST_IMAGES as HARPER_IMG_DIR, RUNS, save_json
from pipeline.models import Detector, FaceModels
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

OUT_ROOT = os.path.join(RUNS, "harper_eval")
SEQS = [
    "t_act1_0_hand_color_image",
    "t_act2_hand_color_image",
    "t_act3_hand_color_image",
    "t_act4_hand_color_image",
    "t_act2_frontright_fisheye_image",
    "t_act5_left_fisheye_image",
]


def main():
    ap = argparse.ArgumentParser(description="Track B HARPER P0-1a+P0-2 Stress Test")
    ap.add_argument("--seqs", default=",".join(SEQS))
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--lora", default=DEFAULT_14B_LORA)
    ap.add_argument("--prompt-cache", default=None)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    bank = AssetBank(DEFAULT_BANK_DIR)

    seq_items = []
    prompts_dict = {}
    for si, seq in enumerate(seqs):
        paths = sorted(glob.glob(os.path.join(HARPER_IMG_DIR, f"{seq}_*.png")))[:49]
        if not paths:
            raise FileNotFoundError(f"No HARPER images found for {seq} in {HARPER_IMG_DIR}")
        frames = [cv2.imread(p) for p in paths]
        h, w = frames[0].shape[:2]
        H, W = gen_size_480p(h, w)

        tracked = extract_tracked_persons(frames, primary_conf=0.35, suspect_conf=0.10, max_interp_gap=8)
        used_ids = set()
        track_configs = []
        vis_counts = []
        for tr in tracked["render_tracks"]:
            tid = tr["track_id"]
            tr_kps = [tr["kpts"][t] for t in tr["active_frames"]]
            tr_scs = [tr["scores"][t] for t in tr["active_frames"]]
            for sc in tr_scs:
                vis_counts.append(int((sc[:17] >= 0.30).sum()))
            est_b, sh_t = estimate_video_build(tr_kps, tr_scs)
            view_mode, back_r = detect_track_view_mode(
                [tr["kpts"].get(t, np.zeros((133, 2), np.float32)) for t in range(len(frames))],
                [tr["scores"].get(t, np.zeros((133,), np.float32)) for t in range(len(frames))],
            )
            is_back = view_mode != "front"
            asset = bank.sample_for_session(
                f"harper_p0_{seq}", track_id=tid, match_mode="body_build", target_build=est_b, exclude_ids=used_ids,
            )
            used_ids.add(asset["asset_id"])
            desc = asset.get("vlm_appearance_desc") or asset["appearance_desc"]
            pkey = f"{seq}__t{tid}"
            prompts_dict[pkey] = prompt_prefix_for_view_mode(view_mode) + (
                f"A person interacts indoors in a room viewed from a low-angle robot camera. {desc}"
            )
            track_configs.append({
                "tr": tr, "track_id": tid, "asset": asset, "est_build": est_b,
                "sh_torso": sh_t, "view_mode": view_mode, "is_back": is_back,
                "back_r": back_r, "prompt_key": pkey,
            })

        vis_mean = round(float(np.mean(vis_counts)), 1) if vis_counts else 0.0
        seq_items.append(dict(
            si=si, seq=seq, frames=frames, tracked=tracked, track_configs=track_configs,
            h=h, w=w, H=H, W=W,
            orig_det_ratio=round(tracked["orig_det_frames"] / len(frames), 3),
            orig_mean_vis_kpts=vis_mean,
        ))
        print(
            f"[HARPER-P0 EXT] {seq:34s} {w}x{h}->{W}x{H} | tracks={len(track_configs)} "
            f"| det={tracked['orig_det_frames']}/{len(frames)} | vis={vis_mean}",
            flush=True,
        )

    gc.collect()
    torch.cuda.empty_cache()

    engine = Flagship14BEngine(lora_ckpt=args.lora, use_compile=(not args.no_compile))
    pe_map = engine.encode_prompts_cached(prompts_dict, cache_path=args.prompt_cache)
    engine.load_gpu_only()

    fm = FaceModels()
    summary = []
    grid_rows = []
    out_paths_by_seq = {}
    try:
        for it in seq_items:
            seq = it["seq"]
            T = len(it["frames"])
            h, w = it["h"], it["w"]
            tracked = it["tracked"]
            win_tracks = []
            for tc in it["track_configs"]:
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
            matched_bgrs, cov_masks, did_gray, cond_vis = render_window_multiperson(
                engine=engine,
                orig_frames_bgr=it["frames"],
                window_tracks=win_tracks,
                blur_only_masks=tracked["blur_only_masks"],
                H=it["H"],
                W=it["W"],
                seed=300 + it["si"],
                auto_grayscale=True,
            )
            dt = time.time() - t0
            peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

            privacy_audit = apply_fail_closed_and_audit(
                orig_frames_bgr=it["frames"],
                working_frames_bgr=matched_bgrs,
                render_tracks=tracked["render_tracks"],
                blur_only_masks=tracked["blur_only_masks"],
                suspect_boxes=tracked["suspect_boxes"],
                face_models=fm,
                enforce_emergency_blur=True,
            )

            sdir = os.path.join(args.out_root, "images", seq)
            os.makedirs(sdir, exist_ok=True)
            out_paths = []
            for fi, mb in enumerate(matched_bgrs):
                p = os.path.join(sdir, f"f_{fi:03d}.jpg")
                cv2.imwrite(p, mb, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
                out_paths.append(p)
            out_paths_by_seq[seq] = out_paths

            track_meta = [
                {
                    "track_id": tc["track_id"],
                    "asset_id": tc["asset"]["asset_id"],
                    "est_build": tc["est_build"],
                    "sh_torso": tc["sh_torso"],
                    "view_mode": tc["view_mode"],
                    "is_back": tc["is_back"],
                }
                for tc in it["track_configs"]
            ]
            rec = dict(
                seq=seq,
                orig_det_ratio=it["orig_det_ratio"],
                gen_det_ratio=None,
                orig_mean_vis_kpts=it["orig_mean_vis_kpts"],
                sec=round(dt, 1),
                peak_vram_gib=peak_vram_gib,
                grayscale_triggered=did_gray,
                n_tracks=len(track_meta),
                track_assets=track_meta,
                asset_id=track_meta[0]["asset_id"] if track_meta else None,
                view_mode=track_meta[0]["view_mode"] if track_meta else "front",
                gen_size=[it["W"], it["H"]],
                privacy_audit=privacy_audit,
            )
            summary.append(rec)
            print(
                f"[HARPER-P0 14B] {seq:34s} | {dt:.1f}s | tracks={len(track_meta)} "
                f"| leaks={privacy_audit['post_audit_leaked_faces']} | gray={did_gray} | vram={peak_vram_gib:.2f}G",
                flush=True,
            )

            best_fi = int(np.argmax([cm.sum() for cm in cov_masks])) if cov_masks else 0
            fo = it["frames"][best_fi]
            fc = cond_vis[best_fi]
            fr_mat = matched_bgrs[best_fi]
            TW, TH = 260, 195
            tiles = []
            for lbl, im in [(f"{seq[:16]}|Orig", fo), ("WholeBody-noface", fc), (f"P0 TrackB (g={int(did_gray)})", fr_mat)]:
                hh, ww = im.shape[:2]
                sc = min(TW / ww, TH / hh)
                nw, nh = int(ww * sc), int(hh * sc)
                can = np.full((TH + 20, TW, 3), 24, np.uint8)
                can[20 + (TH - nh) // 2:20 + (TH - nh) // 2 + nh, (TW - nw) // 2:(TW - nw) // 2 + nw] = cv2.resize(
                    im, (nw, nh), interpolation=cv2.INTER_AREA
                )
                cv2.putText(can, lbl, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1, cv2.LINE_AA)
                tiles.append(can)
            grid_rows.append(np.hstack(tiles))
    finally:
        engine.close()

    det2 = Detector()
    for rec in summary:
        paths = out_paths_by_seq[rec["seq"]]
        gdets = det2(paths, batch=16)
        rec["gen_det_ratio"] = round(sum(1 for bs in gdets if any(b[4] >= 0.35 for b in bs)) / len(paths), 3)
        print(f"[HARPER-P0 DET] {rec['seq']:34s} | det {rec['orig_det_ratio']:.3f} -> {rec['gen_det_ratio']:.3f}", flush=True)

    cv2.imwrite(os.path.join(args.out_root, "harper_p0_stress.jpg"), np.vstack(grid_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    save_json(summary, os.path.join(args.out_root, "harper_p0_summary.json"))
    print("HARPER P0 DONE ->", args.out_root, flush=True)


if __name__ == "__main__":
    main()
