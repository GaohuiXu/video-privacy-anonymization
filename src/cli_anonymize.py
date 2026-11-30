"""End-to-End Video Human Privacy Anonymization CLI (Wan2.1-VACE-14B-LightX2V + Fail-Closed).

Single command pipeline:
  Input Video -> Multi-Person ByteTrack + SAM 2.1 + GPU DWPose (68-pt face hard-zeroed)
              -> Per-track mutually exclusive AssetBank sampling (body_build + ethnicity preset)
              -> Optional Qwen3-VL-8B appearance-free scene+action auto-captioning
              -> 4-step Wan2.1-VACE-14B-LightX2V FP8 + lossless bypass bf16 LoRA (timestep gated)
              -> Fail-Closed pixelation/blur + post-gen ArcFace re-audit (0% leaked original faces)
              -> Standard H.264 yuv420p silent MP4 + compare_demo.mp4 + pose_labels.json + qc_report.json
"""
import argparse
import gc
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import shutil
import subprocess
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.asset_bank import AssetBank
from pipeline.engine_14b import (
    DEFAULT_14B_LORA,
    Flagship14BEngine,
    estimate_video_build,
    gen_size_480p,
    prompt_prefix_for_view_mode,
)
from pipeline.models import Detector
from pipeline.multiperson_failclosed import (
    apply_fail_closed_and_audit,
    detect_track_view_mode,
    extract_tracked_persons,
    render_window_multiperson,
)
from pipeline.paths import ASSET_BANK_DIR, QWEN_VL_DIR, save_json

ETHNICITY_PRESETS = {
    "balanced": None,
    "chinese": {"chinese": 0.75, "caucasian": 0.10, "black": 0.08, "south_latin": 0.07},
    "china_home": {"chinese": 0.85, "caucasian": 0.05, "black": 0.05, "south_latin": 0.05},
}

DEFAULT_SCENE_CAPTION = "A person performing daily indoor activities in a room."


def load_video_frames(input_path: str, target_fps: float = 8.0, start_sec: float = 0.0, max_frames: int = 0):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1.0, src_fps / target_fps)
    start_idx = int(round(start_sec * src_fps))
    frames = []
    fi = 0
    next_pick = float(start_idx)
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        if fi + 1e-6 >= next_pick:
            frames.append(bgr)
            next_pick += step
            if max_frames > 0 and len(frames) >= max_frames:
                break
        fi += 1
    cap.release()
    return frames, min(target_fps, src_fps)


def probe_audio_stream(input_path: str) -> Tuple[bool, str]:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", input_path],
            capture_output=True, text=True, timeout=10,
        )
        has_audio = bool(r.stdout.strip())
    except Exception:
        has_audio = False
    if has_audio:
        return True, "Input video contained audio stream(s); all audio was stripped (anonymized.mp4 is silent)."
    return False, "No audio stream detected in input video; output anonymized.mp4 is silent."


def auto_caption_windows_qwen3vl(win_frames_list: List[List[np.ndarray]]) -> List[str]:
    """Load Qwen3-VL-8B-Instruct on CUDA, sample [0, mid, end] per window -> 1-sentence appearance-free caption, then free VRAM."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(QWEN_VL_DIR)
    model = Qwen3VLForConditionalGeneration.from_pretrained(QWEN_VL_DIR, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    vlm_prompt = (
        "Describe ONLY the room/setting, lighting, visible objects, and the human action/pose in ONE concise English sentence. "
        "Refer to any human strictly as 'a person' or 'people'. "
        "Explicitly DO NOT mention clothing, clothing colors, hair, face, skin tone, age, gender, or any physical appearance."
    )
    caps = []
    try:
        for frs in win_frames_list:
            n = len(frs)
            idxs = list(dict.fromkeys([0, n // 2, n - 1]))
            imgs = [Image.fromarray(frs[i][:, :, ::-1].copy()).resize((384, 288), Image.BICUBIC) for i in idxs]
            content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": vlm_prompt}]
            txt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            inp = proc(text=[txt], images=imgs, return_tensors="pt").to("cuda")
            with torch.no_grad():
                oid = model.generate(**inp, max_new_tokens=70, do_sample=False)
            cap = proc.batch_decode(oid[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
            cap = " ".join(cap.split())
            if not cap:
                cap = DEFAULT_SCENE_CAPTION
            elif not cap.endswith("."):
                cap += "."
            caps.append(cap)
    finally:
        del model, proc
        gc.collect()
        torch.cuda.empty_cache()
    return caps


def write_mp4_ffmpeg(frames_bgr: List[np.ndarray], out_path: str, fps: float):
    if not frames_bgr:
        raise ValueError("Cannot write empty video")
    h, w = frames_bgr[0].shape[:2]
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-movflags", "+faststart", "-an", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for fr in frames_bgr:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) for {out_path}:\n{stderr_txt[-1000:]}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Video Human Privacy Anonymization CLI (14B Multi-Person Fail-Closed)")
    ap.add_argument("--input", "--video", dest="input", required=True, help="Input video path (mp4/avi/mov)")
    ap.add_argument("--output", "--out-dir", dest="output", required=True, help="Output directory")
    ap.add_argument("--session-id", default="sess_001", help="Session ID used for deterministic per-track identity assignment")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--max-windows", type=int, default=2, help="Max 49-frame windows (stride 45, 0 = full video)")
    ap.add_argument("--ethnicity-preset", choices=list(ETHNICITY_PRESETS.keys()), default="balanced")
    ap.add_argument("--match-mode", choices=["body_build", "random", "same_gender"], default="body_build")
    ap.add_argument("--asset-bank", default=ASSET_BANK_DIR, help="Reference asset bank directory (default: $ASSET_BANK_DIR)")
    ap.add_argument("--scene-caption", default=None, help="Manual appearance-free scene+action caption")
    ap.add_argument("--auto-caption", action="store_true", help="Generate appearance-free scene+action captions via Qwen3-VL-8B")
    ap.add_argument("--lora", default=DEFAULT_14B_LORA, help="14B LoRA checkpoint path (default: $LORA_14B_PATH)")
    ap.add_argument("--prompt-cache", default=None, help="Optional UMT5 prompt embedding disk cache (.pt)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile(mode=default, dynamic=True)")
    ap.add_argument("--no-auto-grayscale", action="store_true")
    ap.add_argument("--primary-conf", type=float, default=0.35)
    ap.add_argument("--suspect-conf", type=float, default=0.10)
    ap.add_argument("--no-emergency-blur", action="store_true")
    return ap


def main():
    args = build_arg_parser().parse_args()

    t_start = time.time()
    os.makedirs(args.output, exist_ok=True)
    has_audio, audio_warning = probe_audio_stream(args.input)

    # 1. Load frames
    stride = 45
    max_f = (49 + (args.max_windows - 1) * stride) if args.max_windows > 0 else 0
    print(f"[1/5] Loading {args.input} @ {args.fps} fps (max_frames={max_f})...", flush=True)
    frames, out_fps = load_video_frames(args.input, target_fps=args.fps, start_sec=args.start_sec, max_frames=max_f)
    if len(frames) < 9:
        raise RuntimeError(f"Too few frames ({len(frames)})")
    h, w = frames[0].shape[:2]
    H, W = gen_size_480p(h, w)
    print(f"      Loaded {len(frames)} frames ({w}x{h} -> gen {W}x{H}, {len(frames)/out_fps:.2f}s)", flush=True)

    # 2. Multi-person tracking + SAM 2.1 coarse masks + GPU DWPose
    print("[2/5] Extracting YOLO11x+ByteTrack + SAM 2.1 + GPU DWPose WholeBody-no-face...", flush=True)
    t_ext = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tracked = extract_tracked_persons(
        frames, primary_conf=args.primary_conf, suspect_conf=args.suspect_conf, max_interp_gap=8,
    )
    peak_vram_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    render_tracks = tracked["render_tracks"]
    orig_det_frames = tracked["orig_det_frames"]
    ext_sec = time.time() - t_ext
    print(
        f"      Extracted {len(frames)} frames in {ext_sec:.1f}s | render_tracks={len(render_tracks)} "
        f"| orig_det={orig_det_frames}/{len(frames)}",
        flush=True,
    )

    labels_out = []
    for i in range(len(frames)):
        persons = []
        for tr in render_tracks:
            if i in tr["boxes"]:
                kp, sc = tr["kpts"][i], tr["scores"][i]
                k17 = [[round(float(kp[j, 0]), 1), round(float(kp[j, 1]), 1), round(float(sc[j]), 3)] for j in range(17)]
                persons.append({
                    "track_id": tr["track_id"],
                    "bbox_xywh": [round(float(v), 1) for v in tr["boxes"][i]],
                    "kpts17": k17,
                })
        labels_out.append({"frame_idx": i, "persons": persons})

    # 3. Sample mutually exclusive per-track virtual identities
    bank = AssetBank(args.asset_bank)
    eth_w = ETHNICITY_PRESETS[args.ethnicity_preset]
    used_asset_ids = set()
    track_assets = {}
    track_asset_meta = []
    for tr in render_tracks:
        tid = tr["track_id"]
        tr_kps = [tr["kpts"][t] for t in tr["active_frames"]]
        tr_scs = [tr["scores"][t] for t in tr["active_frames"]]
        est_build, sh_torso = estimate_video_build(tr_kps, tr_scs)
        asset = bank.sample_for_session(
            session_id=args.session_id,
            track_id=tid,
            ethnicity_weights=eth_w,
            match_mode=args.match_mode,
            target_build=est_build,
            exclude_ids=used_asset_ids,
        )
        used_asset_ids.add(asset["asset_id"])
        desc = asset.get("vlm_appearance_desc") or asset["appearance_desc"]
        track_assets[tid] = {
            "asset": asset,
            "ref_img": Image.open(asset["image_path"]).convert("RGB"),
            "desc": desc,
            "est_build": est_build,
            "sh_torso": sh_torso,
        }
        track_asset_meta.append({
            "track_id": tid,
            "asset_id": asset["asset_id"],
            "ethnicity": asset.get("ethnicity"),
            "gender": asset["gender_presentation"],
            "build": asset["body_build"],
            "video_build": est_build,
            "video_sh_torso": sh_torso,
            "n_active_frames": len(tr["active_frames"]),
            "median_area_frac": tr["median_area_frac"],
        })
        print(
            f"[3/5] Track {tid}: {asset['asset_id']} ({asset.get('ethnicity')}, {asset['gender_presentation']}, "
            f"build={asset['body_build']} vs video={est_build} sh/torso={sh_torso}, frames={len(tr['active_frames'])})",
            flush=True,
        )

    # 4. Windowed generation (skip 14B load if 0 render tracks)
    out_frames = [None] * len(frames)
    cond_vis_frames = [None] * len(frames)
    win_times = []
    any_back, any_gray = False, False
    view_modes_seen = set()
    win_ranges = []

    if args.auto_caption:
        caption_mode = "auto_qwen3vl"
        caption_advisory = None
    elif args.scene_caption is not None:
        caption_mode = "user_provided"
        caption_advisory = None
    else:
        caption_mode = "placeholder_generic"
        caption_advisory = (
            "Using generic placeholder scene caption (measured -5.0 pts Pose AP drop vs appearance-free scene captions). "
            "Pass --auto-caption or --scene-caption for full pose fidelity."
        )
    window_captions = None

    if render_tracks:
        s = 0
        while s < len(frames):
            e = min(len(frames), s + 49)
            win_ranges.append((s, e))
            if e >= len(frames):
                break
            s += stride

        if args.auto_caption:
            print(f"[3.5/5] Auto-captioning {len(win_ranges)} window(s) via Qwen3-VL-8B-Instruct (before 14B)...", flush=True)
            win_raw_slices = [frames[ws:we] for (ws, we) in win_ranges]
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            window_captions = auto_caption_windows_qwen3vl(win_raw_slices)
            if torch.cuda.is_available():
                peak_vram_gib = max(peak_vram_gib, torch.cuda.max_memory_allocated() / (1024 ** 3))
            for wi, cap_txt in enumerate(window_captions):
                print(f"      Auto-caption w{wi}: {cap_txt}", flush=True)
            win_cap_list = window_captions
        else:
            cap_str = args.scene_caption if args.scene_caption is not None else DEFAULT_SCENE_CAPTION
            win_cap_list = [cap_str] * len(win_ranges)

        win_items = []
        prompts_dict = {}
        for wi, (ws, we) in enumerate(win_ranges):
            real_len = we - ws
            pad_n = (4 - ((real_len - 1) % 4)) % 4
            g_indices = list(range(ws, we)) + [we - 1] * pad_n
            w_orig = [frames[g] for g in g_indices]
            w_blur_only = [tracked["blur_only_masks"][g] for g in g_indices]
            w_cap = win_cap_list[wi]

            w_tracks = []
            for tr in render_tracks:
                tid = tr["track_id"]
                w_masks = [tr["masks"].get(g, np.zeros((h, w), dtype=bool)) for g in g_indices]
                if not any(m.any() for m in w_masks):
                    continue
                w_boxes = [tr["boxes"].get(g) for g in g_indices]
                w_kpts = [tr["kpts"].get(g, np.zeros((133, 2), dtype=np.float32)) for g in g_indices]
                w_scs = [tr["scores"].get(g, np.zeros((133,), dtype=np.float32)) for g in g_indices]
                view_mode, back_r = detect_track_view_mode(w_kpts, w_scs)
                is_back = view_mode != "front"
                any_back = any_back or is_back
                view_modes_seen.add(view_mode)
                pkey = f"w{wi}_t{tid}"
                prefix = prompt_prefix_for_view_mode(view_mode)
                prompts_dict[pkey] = prefix + f"{w_cap} {track_assets[tid]['desc']}"
                w_tracks.append({
                    "track_id": tid,
                    "boxes": w_boxes,
                    "masks": w_masks,
                    "kpts": w_kpts,
                    "scores": w_scs,
                    "ref_img": track_assets[tid]["ref_img"],
                    "prompt_key": pkey,
                    "view_mode": view_mode,
                    "is_back": is_back,
                    "back_r": back_r,
                })
            win_items.append({
                "wi": wi, "ws": ws, "we": we, "real_len": real_len,
                "orig_frames": w_orig, "blur_only_masks": w_blur_only, "tracks": w_tracks,
            })

        print("[4/5] Running Flagship Wan2.1-VACE-14B-LightX2V + Commercial Self-Reference LoRA...", flush=True)
        engine = Flagship14BEngine(lora_ckpt=args.lora, use_compile=args.compile)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        pe_map = engine.encode_prompts_cached(prompts_dict, cache_path=args.prompt_cache)
        engine.load_gpu_only()

        try:
            for it in win_items:
                wi = it["wi"]
                for wtr in it["tracks"]:
                    wtr["prompt_embed"] = pe_map[wtr["prompt_key"]]
                t0 = time.time()
                gen_bgrs, _cov, did_gray, cond_vis = render_window_multiperson(
                    engine=engine,
                    orig_frames_bgr=it["orig_frames"],
                    window_tracks=it["tracks"],
                    blur_only_masks=it["blur_only_masks"],
                    H=H,
                    W=W,
                    seed=args.seed + wi,
                    auto_grayscale=(not args.no_auto_grayscale),
                )
                dt = time.time() - t0
                win_times.append(round(dt, 2))
                any_gray = any_gray or did_gray
                print(
                    f"      Window {wi} ({len(it['tracks'])} tracks) generated in {dt:.2f}s (gray_match={did_gray})",
                    flush=True,
                )

                gen_bgrs = gen_bgrs[:it["real_len"]]
                cond_vis = cond_vis[:it["real_len"]]
                for local_i, g_idx in enumerate(range(it["ws"], it["we"])):
                    cond_vis_frames[g_idx] = cond_vis[local_i]
                    if out_frames[g_idx] is None:
                        out_frames[g_idx] = gen_bgrs[local_i]
                    else:
                        alpha = (local_i + 1) / float(max(1, 49 - stride) + 1)
                        out_frames[g_idx] = cv2.addWeighted(out_frames[g_idx], 1.0 - alpha, gen_bgrs[local_i], alpha, 0.0)
        finally:
            if torch.cuda.is_available():
                peak_vram_gib = max(peak_vram_gib, torch.cuda.max_memory_allocated() / (1024 ** 3))
            engine.close()
    else:
        print("[4/5] 0 render tracks -> skipping 14B generation; copying raw frames for fail-closed pass.", flush=True)
        out_frames = [f.copy() for f in frames]
        cond_vis_frames = [f.copy() for f in frames]

    # 5. Fail-closed pixelation/blur + post-gen ArcFace leak audit + QC + ffmpeg export
    print("[5/5] Running fail-closed blur & ArcFace audit + exporting H.264 MP4 / JSONs...", flush=True)
    privacy_audit = apply_fail_closed_and_audit(
        orig_frames_bgr=frames,
        working_frames_bgr=out_frames,
        render_tracks=render_tracks,
        blur_only_masks=tracked["blur_only_masks"],
        suspect_boxes=tracked["suspect_boxes"],
        enforce_emergency_blur=(not args.no_emergency_blur),
    )

    unions = []
    for i in range(len(frames)):
        u = tracked["blur_only_masks"][i].copy()
        for tr in render_tracks:
            if i in tr["masks"]:
                u |= tr["masks"][i]
        unions.append(u)

    tmp_out = os.path.join(args.output, "_tmp_out")
    os.makedirs(tmp_out, exist_ok=True)
    out_paths = []
    sharp_vals = []
    try:
        for i, (f, u) in enumerate(zip(out_frames, unions)):
            p = os.path.join(tmp_out, f"o_{i:04d}.jpg")
            cv2.imwrite(p, f, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            out_paths.append(p)
            if int(u.sum()) > 100:
                sharp_vals.append(float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F)[u].var()))

        det = Detector()
        gen_dets = det(out_paths, batch=16)
        del det
    finally:
        shutil.rmtree(tmp_out, ignore_errors=True)

    gen_det_frames = sum(1 for boxes in gen_dets if any(b[4] >= args.primary_conf for b in boxes))
    det_retention = round(gen_det_frames / max(1, orig_det_frames), 4) if orig_det_frames > 0 else 1.0
    mean_sharp = round(float(np.mean(sharp_vals)), 1) if sharp_vals else 0.0

    anon_mp4 = os.path.join(args.output, "anonymized.mp4")
    demo_mp4 = os.path.join(args.output, "compare_demo.mp4")
    write_mp4_ffmpeg(out_frames, anon_mp4, out_fps)
    demo_frames = [np.hstack([fo, fc, fg]) for fo, fc, fg in zip(frames, cond_vis_frames, out_frames)]
    write_mp4_ffmpeg(demo_frames, demo_mp4, out_fps)

    mid_i = len(frames) // 2
    cv2.imwrite(
        os.path.join(args.output, "preview_mid.jpg"),
        np.hstack([frames[mid_i], cond_vis_frames[mid_i], out_frames[mid_i]]),
        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
    )
    save_json(
        {"video": args.input, "fps": out_fps, "width": w, "height": h, "frames": labels_out},
        os.path.join(args.output, "pose_labels.json"),
    )

    if privacy_audit["post_audit_leaked_faces"] > 0:
        qc_status = "FAIL_PRIVACY"
    elif det_retention >= 0.80:
        qc_status = "PASS"
    else:
        qc_status = "WARN"

    primary_meta = track_asset_meta[0] if track_asset_meta else {}
    qc = dict(
        status=qc_status,
        backbone="Wan2.1-VACE-14B-LightX2V + Pexels_SelfRef_LoRA(1000s, rank32, gated)",
        input_video=args.input,
        n_frames=len(frames),
        duration_sec=round(len(frames) / out_fps, 2),
        fps=round(out_fps, 2),
        n_windows=len(win_ranges),
        window_gen_sec=win_times,
        extract_sec=round(ext_sec, 1),
        total_sec=round(time.time() - t_start, 1),
        peak_vram_gib=round(float(peak_vram_gib), 2),
        n_tracks=len(render_tracks),
        track_assets=track_asset_meta,
        asset_id=primary_meta.get("asset_id"),
        asset_ethnicity=primary_meta.get("ethnicity"),
        asset_gender=primary_meta.get("gender"),
        asset_build=primary_meta.get("build"),
        video_build=primary_meta.get("video_build"),
        video_sh_torso=primary_meta.get("video_sh_torso"),
        caption_mode=caption_mode,
        window_captions=window_captions,
        caption_advisory=caption_advisory,
        back_view_triggered=any_back,
        view_modes_triggered=sorted(view_modes_seen),
        grayscale_matched=any_gray,
        orig_det_frames=orig_det_frames,
        gen_det_frames=gen_det_frames,
        det_retention=det_retention,
        person_sharpness_lap=mean_sharp,
        privacy_audit=privacy_audit,
        audio_policy="stripped_silent",
        audio_warning=audio_warning,
        input_had_audio=has_audio,
    )
    save_json(qc, os.path.join(args.output, "qc_report.json"))
    print(
        f"[DONE CLI] QC={qc_status} | cap={caption_mode} | tracks={len(render_tracks)} "
        f"| leaks={privacy_audit['post_audit_leaked_faces']} | det_ret={det_retention:.3f} "
        f"| vram={peak_vram_gib:.2f}GiB | sharp={mean_sharp:.1f} -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
