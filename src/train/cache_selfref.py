"""Shared Self-Reference Latent Cache Builder (compatible with both Wan2.1-VACE 14B and 1.3B).

Extracts SAM pure-white self-reference cutouts with solidity QC, builds 49-frame WholeBody-no-face
condition sequences (including 20% full-body-ref -> close-up-target augmentation), and encodes
VAE + UMT5 latents for DDP LoRA training.
"""
import argparse
import gc
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.asset_bank import cutout_pure_white
from pipeline.paths import PEXELS_DIR, RUNS, VACE_13B_DIR
from pipeline.video_io import gen_size_480p
from pipeline.wholebody_pose import WholeBodyPoseExtractor, condition_wholebody_no_face

NUM_FRAMES = 49
MAX_TEXT = 512


def coarse_dilate_mask(mask_bool: np.ndarray) -> np.ndarray:
    h, w = mask_bool.shape[:2]
    r = max(9, int(round(min(h, w) * 0.035)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.dilate(mask_bool.astype(np.uint8), k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m > 0


def check_ref_mask_solidity(mask_bool: np.ndarray, box_xywh):
    area = int(mask_bool.sum())
    if area < 3500:
        return False, mask_bool
    bw, bh = max(1.0, float(box_xywh[2])), max(1.0, float(box_xywh[3]))
    fill_ratio = area / (bw * bh)
    if fill_ratio < 0.25 or fill_ratio > 0.96:
        return False, mask_bool
    num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    if num_lbl <= 1:
        return False, mask_bool
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(areas)) + 1
    largest = int(areas[best_idx - 1])
    if largest / max(1, area) < 0.84:
        return False, mask_bool
    clean = (lbl == best_idx)
    cnts, _ = cv2.findContours(clean.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False, clean
    hull_area = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
    if hull_area <= 0 or (largest / hull_area) < 0.45:
        return False, clean
    return True, clean


def augment_ref_cutout(white_bgr: np.ndarray, rng: random.Random, H: int, W: int) -> np.ndarray:
    img = white_bgr.copy()
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    fg = (img < 248).any(axis=2)
    if fg.sum() > 200:
        alpha = rng.uniform(0.92, 1.08)
        beta = rng.uniform(-10.0, 10.0)
        adj = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        img[fg] = adj[fg]

    scale_jit = rng.uniform(0.86, 1.0)
    ih, iw = img.shape[:2]
    sc = min(W / iw, H / ih) * scale_jit
    nw, nh = max(16, int(round(iw * sc))), max(16, int(round(ih * sc)))
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    oy = (H - nh) // 2
    ox = (W - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rs
    return canvas


def maybe_degrade_household(frames_bgr, rng: random.Random):
    if rng.random() >= 0.25:
        return frames_bgr
    q = rng.randint(80, 92)
    out = []
    for f in frames_bgr:
        ok, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        out.append(cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else f)
    return out


def maybe_closeup_crop(frames_bgr, med_body_vis: float, rng: random.Random):
    if med_body_vis < 14.0 or rng.random() >= 0.20:
        return frames_bgr, False
    hh, ww = frames_bgr[0].shape[:2]
    frac = rng.uniform(0.62, 0.76)
    nh = int(round(hh * frac))
    nw = int(round(ww * frac))
    y0 = rng.randint(0, max(0, int(hh * 0.08)))
    x0 = rng.randint(0, max(0, ww - nw))
    y1 = min(hh, y0 + nh)
    x1 = min(ww, x0 + nw)
    return [f[y0:y1, x0:x1] for f in frames_bgr], True


def prepare_mask64(masks_pil, H: int, W: int) -> torch.Tensor:
    arr = np.stack([np.asarray(m, dtype=np.float32) / 255.0 for m in masks_pil], axis=0)
    t_m = torch.from_numpy((arr > 0.5).astype(np.float32))
    T = t_m.shape[0]
    T_lat = (T + 4 - 1) // 4
    nh, nw = H // 8, W // 8
    t_m = t_m.view(T, nh, 8, nw, 8).permute(2, 4, 0, 1, 3).flatten(0, 1)
    t_m = F.interpolate(t_m.unsqueeze(0), size=(T_lat, nh, nw), mode="nearest-exact").squeeze(0)
    return t_m.to(torch.bfloat16)


def stage_extract(args):
    from pipeline.models import Detector, Segmenter

    all_clips = json.load(open(args.manifest, encoding="utf-8"))
    if args.limit > 0:
        all_clips = all_clips[:args.limit]
    clips = [c for i, c in enumerate(all_clips) if i % args.num_shards == args.shard_idx]

    os.makedirs(args.out, exist_ok=True)
    raw_dir = os.path.join(args.out, "raw_clips")
    pt_dir = os.path.join(args.out, "latents")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(pt_dir, exist_ok=True)

    det = Detector()
    seg = Segmenter("cuda")
    rng = random.Random(20261125 + args.shard_idx * 997)

    t0 = time.time()
    ok_ids = []
    n_skip_exist, n_ref_fail, n_mask_fail, n_closeup = 0, 0, 0, 0

    for c in clips:
        cid = os.path.splitext(os.path.basename(c["local_path"]))[0]
        cdir = os.path.join(raw_dir, cid)
        meta_p = os.path.join(cdir, "meta.json")
        if os.path.exists(os.path.join(pt_dir, f"{cid}.pt")) or os.path.exists(meta_p):
            ok_ids.append(cid)
            n_skip_exist += 1
            continue

        cap = cv2.VideoCapture(c["local_path"])
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if nf < 110:
            cap.release()
            continue

        cands = c.get("ref_candidates") or [{"frame": int(c["best_ref_frame"]), "box": c["best_ref_box"]}]
        ref_white, ref_fi = None, None
        for cand in cands:
            rfi = int(cand["frame"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, rfi)
            ret_r, ref_bgr = cap.read()
            if not ret_r or ref_bgr is None:
                continue
            tmp_ref = os.path.join(args.out, f"_tmp_ref_s{args.shard_idx}.jpg")
            cv2.imwrite(tmp_ref, ref_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            d_ref = det([tmp_ref], batch=1)[0]
            bxs_r = [row[:4].tolist() for row in d_ref if row[4] >= 0.40] or [cand["box"]]
            bxs_r.sort(key=lambda b: b[2] * b[3], reverse=True)
            rb = bxs_r[0]
            rmasks = seg(ref_bgr, [rb])
            if len(rmasks) == 0:
                continue
            ok_sol, clean_m = check_ref_mask_solidity(rmasks[0], rb)
            if ok_sol:
                ref_white = cutout_pure_white(ref_bgr, clean_m, out_w=480, out_h=640)
                ref_fi = rfi
                break

        if ref_white is None:
            cap.release()
            n_ref_fail += 1
            continue

        if ref_fi < nf // 2:
            win_start = min(max(ref_fi + 35, nf - 105), nf - 98)
        else:
            win_start = max(0, min(ref_fi - 135, 10))
        if win_start < 0 or win_start + 97 >= nf:
            win_start = max(0, (nf - 98) // 2)

        win_indices = [win_start + 2 * k for k in range(NUM_FRAMES)]
        frames = []
        for fi in win_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, bgr = cap.read()
            if ret and bgr is not None:
                frames.append(bgr)
        cap.release()
        if len(frames) != NUM_FRAMES:
            continue

        frames, did_closeup = maybe_closeup_crop(frames, float(c.get("med_body_vis", 12.0)), rng)
        if did_closeup:
            n_closeup += 1

        hh, ww = frames[0].shape[:2]
        H, W = gen_size_480p(hh, ww)
        os.makedirs(cdir, exist_ok=True)
        frames_rs = maybe_degrade_household([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in frames], rng)
        tmp_paths = []
        for fi_k, fr in enumerate(frames_rs):
            p = os.path.join(cdir, f"f_{fi_k:02d}.jpg")
            cv2.imwrite(p, fr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            tmp_paths.append(p)

        det_out = det(tmp_paths, batch=16)
        boxes_per_frame = []
        valid_mask_frames = 0
        for fi_k, (fr, darr) in enumerate(zip(frames_rs, det_out)):
            bxs = [row[:4].tolist() for row in darr if row[4] >= 0.35][:2]
            boxes_per_frame.append(bxs)
            if bxs:
                ms = seg(fr, bxs)
                u = np.zeros((H, W), dtype=bool)
                for m in ms:
                    u |= m
                if u.sum() > 400:
                    u = coarse_dilate_mask(u)
                    valid_mask_frames += 1
            else:
                u = np.zeros((H, W), dtype=bool)
            cv2.imwrite(os.path.join(cdir, f"m_{fi_k:02d}.png"), u.astype(np.uint8) * 255)

        if valid_mask_frames < 42:
            n_mask_fail += 1
            continue

        ref_aug = augment_ref_cutout(ref_white, rng, H, W)
        cv2.imwrite(os.path.join(cdir, "ref_white.png"), ref_aug)
        meta = dict(
            clip_id=cid, H=H, W=W, ref_frame=ref_fi, win_start=win_start,
            did_closeup=did_closeup, med_body_vis=c.get("med_body_vis"),
            text=c["text"], boxes=boxes_per_frame,
        )
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        ok_ids.append(cid)
        if len(ok_ids) % 25 == 0:
            print(
                f"  [extract s{args.shard_idx}] {len(ok_ids)}/{len(clips)} ready "
                f"(skip={n_skip_exist}, ref_fail={n_ref_fail}, mask_fail={n_mask_fail}, closeup={n_closeup}) "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    ids_p = os.path.join(args.out, f"extracted_ids_s{args.shard_idx}of{args.num_shards}.json")
    with open(ids_p, "w", encoding="utf-8") as f:
        json.dump(ok_ids, f, indent=2)
    print(
        f"[extract s{args.shard_idx} DONE] ok={len(ok_ids)} (skip={n_skip_exist}, ref_fail={n_ref_fail}, "
        f"mask_fail={n_mask_fail}, closeup={n_closeup}) in {time.time()-t0:.1f}s -> {ids_p}",
        flush=True,
    )


def stage_encode(args):
    from diffusers import AutoencoderKLWan
    from transformers import AutoTokenizer, UMT5EncoderModel

    raw_dir = os.path.join(args.out, "raw_clips")
    pt_dir = os.path.join(args.out, "latents")
    os.makedirs(pt_dir, exist_ok=True)

    all_ids = sorted(d for d in os.listdir(raw_dir) if os.path.exists(os.path.join(raw_dir, d, "meta.json")))
    my_ids = [cid for i, cid in enumerate(all_ids) if i % args.num_shards == args.shard_idx]
    todo = [cid for cid in my_ids if not os.path.exists(os.path.join(pt_dir, f"{cid}.pt"))]
    print(f"[encode s{args.shard_idx}/{args.num_shards}] {len(todo)}/{len(my_ids)} -> {pt_dir}", flush=True)
    if not todo:
        return

    t0 = time.time()
    print("  [1/3] Encoding UMT5 text embeddings...", flush=True)
    tok = AutoTokenizer.from_pretrained(VACE_13B_DIR, subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(VACE_13B_DIR, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda").eval()
    text_embs = {}
    with torch.no_grad():
        for cid in todo:
            meta = json.load(open(os.path.join(raw_dir, cid, "meta.json"), encoding="utf-8"))
            t = tok(
                [meta["text"]], padding="max_length", max_length=MAX_TEXT, truncation=True,
                add_special_tokens=True, return_attention_mask=True, return_tensors="pt",
            )
            n = int(t.attention_mask.sum())
            emb = te(t.input_ids.to("cuda"), t.attention_mask.to("cuda")).last_hidden_state[0, :n]
            text_embs[cid] = emb.to(torch.bfloat16).cpu()
    del te, tok
    gc.collect()
    torch.cuda.empty_cache()

    print("  [2/3] Loading DWPose 133-kpt + Wan2.1 VAE (fp32)...", flush=True)
    dw = WholeBodyPoseExtractor(device="cuda")
    vae = AutoencoderKLWan.from_pretrained(VACE_13B_DIR, subfolder="vae", torch_dtype=torch.float32).to("cuda").eval()
    z_dim = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, z_dim, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std, device="cuda").view(1, z_dim, 1, 1, 1)

    @torch.no_grad()
    def vae_enc(x_5d):
        z = vae.encode(x_5d.to("cuda", torch.float32)).latent_dist.mode()
        return ((z.float() - mean) * inv_std)[0].to(torch.bfloat16).cpu()

    def pil_list_to_5d(pils):
        arr = np.stack([np.asarray(im, dtype=np.float32) for im in pils], axis=0)
        arr = arr / 127.5 - 1.0
        return torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)

    print("  [3/3] Rendering WholeBody-no-face & encoding latents...", flush=True)
    for idx, cid in enumerate(todo):
        cdir = os.path.join(raw_dir, cid)
        meta = json.load(open(os.path.join(cdir, "meta.json"), encoding="utf-8"))
        H, W = meta["H"], meta["W"]

        orig_pils, cond_pils, mask_pils = [], [], []
        for k in range(NUM_FRAMES):
            fr = cv2.imread(os.path.join(cdir, f"f_{k:02d}.jpg"))
            u = cv2.imread(os.path.join(cdir, f"m_{k:02d}.png"), cv2.IMREAD_GRAYSCALE) > 0
            bxs = meta["boxes"][k]
            kp, sc = dw.extract_frame(fr, bboxes_xywh=bxs if bxs else None)
            c_pil, m_pil = condition_wholebody_no_face(fr, u, kp, sc, H, W, colors="standard", fill="black", stick=2)
            orig_pils.append(Image.fromarray(fr[:, :, ::-1].copy()))
            cond_pils.append(c_pil)
            mask_pils.append(m_pil)

        ref_pil = Image.open(os.path.join(cdir, "ref_white.png")).convert("RGB")
        x_target = pil_list_to_5d(orig_pils)
        x_cond = pil_list_to_5d(cond_pils)
        m_arr = np.stack([(np.asarray(m, dtype=np.float32) > 127.5).astype(np.float32) for m in mask_pils], axis=0)
        m_5d = torch.from_numpy(m_arr)[None, None]

        x_inact = x_cond * (1.0 - m_5d)
        x_react = x_cond * m_5d
        x_ref = pil_list_to_5d([ref_pil])

        sample = {
            "clip_id": cid,
            "size": (W, H),
            "target": vae_enc(x_target),
            "inactive": vae_enc(x_inact),
            "reactive": vae_enc(x_react),
            "mask64": prepare_mask64(mask_pils, H, W),
            "ref": vae_enc(x_ref),
            "text": text_embs[cid],
        }
        tmp_pt = os.path.join(pt_dir, f"{cid}.pt.tmp")
        torch.save(sample, tmp_pt)
        os.replace(tmp_pt, os.path.join(pt_dir, f"{cid}.pt"))
        if (idx + 1) % 25 == 0 or idx == 0:
            print(f"  [encode s{args.shard_idx}] {idx+1:4d}/{len(todo)} ({cid}, {W}x{H}) elapsed={time.time()-t0:.1f}s", flush=True)

    print(f"[encode s{args.shard_idx} DONE] encoded {len(todo)} clips in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Build shared self-reference latent cache for 14B and 1.3B training")
    ap.add_argument("--stage", choices=["extract", "encode"], required=True)
    ap.add_argument("--manifest", default=os.path.join(PEXELS_DIR, "single_person_clean.json"))
    ap.add_argument("--out", default=os.path.join(RUNS, "selfref_cache"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.stage == "extract":
        stage_extract(args)
    else:
        stage_encode(args)


if __name__ == "__main__":
    main()
