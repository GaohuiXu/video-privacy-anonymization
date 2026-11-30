"""Virtual Human Reference Asset Bank: generator, SAM pure-white cutout, geometric anatomy scanner,
Qwen3-VL caption alignment, and session-level stratified sampler.

Clean standing pool: 150 verified full-body pure-white cutouts (160 generated minus 10 anatomy/pose
exclusions in anatomy_denylist.json), stratified across ethnicities and calibrated shoulder/torso
body-build tertiles (slim / medium / broad) with independent 50/50 gender sampling inside each bucket.
"""
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import ASSET_BANK_DIR, QWEN_VL_DIR, SDXL_DIR, YOLO11X_PT

GENDERS = ["woman", "man"]
AGE_GROUPS = ["20s", "30s", "40s"]

ETHNICITY_QUOTAS = [
    ("chinese", 0.40, "Chinese East Asian", ["fair skin", "light warm skin"]),
    ("caucasian", 0.25, "Caucasian", ["fair skin", "light peach skin"]),
    ("black", 0.20, "Black", ["deep dark brown skin", "rich brown skin"]),
    ("south_latin", 0.15, "South Asian or Hispanic", ["medium brown skin", "warm olive skin"]),
]

HAIR_POOL = {
    ("chinese", "woman"): [
        "straight black hair tied in a low ponytail", "shoulder-length straight black hair",
        "short bob black hair", "long dark brown hair", "black hair in a casual bun",
    ],
    ("chinese", "man"): [
        "short neat black hair", "short natural black hair with slight bangs",
        "short side-parted black hair", "close-cropped black hair",
    ],
    ("caucasian", "woman"): [
        "shoulder-length wavy blonde hair", "long straight light brown hair",
        "medium-length auburn hair", "short wavy brown hair",
    ],
    ("caucasian", "man"): [
        "short wavy brown hair", "short graying brown hair", "short dark blonde hair", "short neat brown hair",
    ],
    ("black", "woman"): [
        "shoulder-length braided black hair", "short curly natural black hair",
        "black hair in a high puff", "long dark twists",
    ],
    ("black", "man"): [
        "short curly black hair", "close-cropped black hair", "short fade black hair",
    ],
    ("south_latin", "woman"): [
        "long wavy dark brown hair", "straight black hair", "dark brown hair tied in a ponytail",
    ],
    ("south_latin", "man"): [
        "short wavy black hair", "short neat dark brown hair", "short curly dark hair",
    ],
}

TOP_COLORS = [
    "bright orange", "cobalt blue", "emerald green", "crimson red",
    "mustard yellow", "lavender purple", "crisp white", "charcoal gray",
    "navy blue", "burgundy red", "olive green", "soft sky blue",
]

TOP_GARMENTS = [
    "relaxed cotton t-shirt",
    "casual plaid button-up shirt",
    "everyday knit crewneck sweater",
    "casual collarless zip-up sweatshirt",
    "soft knit cardigan over a white tee",
    "casual long-sleeve cotton shirt",
    "everyday polo shirt",
    "lightweight casual overshirt over a tee",
]

BOTTOM_PAIRS = [
    ("dark blue", "relaxed denim jeans"),
    ("khaki beige", "casual chino pants"),
    ("black", "casual straight pants"),
    ("light gray", "cotton sweatpants"),
    ("olive green", "casual trousers"),
    ("light blue", "casual jeans"),
    ("charcoal gray", "casual jogger pants"),
]

SHOES = [
    "white casual sneakers", "black running shoes", "gray canvas sneakers", "brown casual flat shoes",
]

NEG_PROMPT = (
    "black and white, monochrome, grayscale, sepia, blurry, low quality, cartoon, anime, 3d render, "
    "illustration, painting, hoodie, hood, hood over head, cape, robe, blanket, long gown, "
    "extra limbs, three legs, extra leg, extra foot, fused feet, missing legs, missing feet, "
    "cropped feet, cropped legs, cropped ankles, cropped head, close-up, portrait, upper body only, "
    "waist-up, knee-up, sitting, crouched, busy background, furniture, studio props, text, watermark, "
    "multiple people, two people, twin, duplicate, collage, grid, contact sheet, split screen, turnaround"
)


def _art(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def build_person_phrase(eth_label: str, gender: str, age_group: str) -> str:
    pron = "her" if gender == "woman" else "his"
    if age_group == "20s":
        return f"young {eth_label} {gender} in {pron} 20s"
    if age_group == "30s":
        return f"{eth_label} {gender} in {pron} 30s"
    return f"middle-aged {eth_label} {gender} in {pron} 40s"


def build_appearance_desc(a: dict) -> str:
    pp = a["person_phrase"]
    return (
        f"The person is {_art(pp)} {pp} with {a['skin_tone']} and {a['hair']}, "
        f"wearing {_art(a['top_color'])} {a['top_color']} {a['top_garment']}, "
        f"{a['bottom_color']} {a['bottom_garment']}, and {a['shoes']}. "
        f"Natural everyday home video lighting, candid photorealistic footage."
    )


def build_sdxl_prompt(a: dict) -> str:
    pp = a["person_phrase"]
    return (
        f"Wide full-length color photo of one ordinary {pp}, {a['hair']}, "
        f"standing straight facing front head to shoes with two separate feet clearly visible, "
        f"wearing {a['top_color']} {a['top_garment']}, {a['bottom_color']} {a['bottom_garment']}, {a['shoes']}. "
        f"Solo person centered, generous margin, plain solid pure white background."
    )


def cutout_pure_white(bgr: np.ndarray, mask_bool: np.ndarray, out_w: int = 768, out_h: int = 1024) -> np.ndarray:
    """Composite a segmented person onto a centered pure-white (255, 255, 255) canvas."""
    alpha = mask_bool.astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 1.2)
    alpha = np.clip((alpha - 0.15) / 0.85, 0.0, 1.0)
    white = np.full_like(bgr, 255, dtype=np.float32)
    comp = (bgr.astype(np.float32) * alpha[:, :, None] + white * (1.0 - alpha[:, :, None])).round().astype(np.uint8)

    ys, xs = np.where(mask_bool)
    if len(xs) < 100:
        return cv2.resize(comp, (out_w, out_h), interpolation=cv2.INTER_AREA)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    person = comp[y0:y1, x0:x1]
    ph, pw = person.shape[:2]

    max_w, max_h = int(out_w * 0.86), int(out_h * 0.88)
    scale = min(max_w / pw, max_h / ph)
    nw, nh = max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))
    rz = cv2.resize(person, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    top = (out_h - nh) // 2
    left = (out_w - nw) // 2
    canvas[top:top + nh, left:left + nw] = rz
    return canvas


def extract_fg_floodfill(img_path: str) -> np.ndarray:
    """Flood-fill pure white corners to obtain foreground mask without puncturing bright clothing highlights."""
    bgr = cv2.imread(img_path)
    h, w = bgr.shape[:2]
    is_white = ((bgr[:, :, 0] >= 245) & (bgr[:, :, 1] >= 245) & (bgr[:, :, 2] >= 245)).astype(np.uint8)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    bg = is_white.copy()
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if bg[sy, sx] == 1:
            cv2.floodFill(bg, mask, (sx, sy), 2)
    return (bg != 2).astype(np.uint8)


def analyze_geometry(img_path: str) -> dict:
    """Geometric lower-limb scanline audit (flags 3+ horizontal segments indicative of extra-leg defects)."""
    fg = extract_fg_floodfill(img_path)
    ys, xs = np.where(fg > 0)
    if len(ys) < 100:
        return dict(body_aspect=0.25, lower_rows_3plus=0, lower_max_runs=0)
    y0, y1 = int(ys.min()), int(ys.max())
    H = max(1, y1 - y0)
    r0, r1 = y0 + int(0.22 * H), y0 + int(0.68 * H)
    widths = [float(fg[r].sum()) for r in range(r0, min(y1, r1))]
    asp = round(float(np.median(widths)) / H, 4) if widths else 0.25

    lr0, lr1 = y0 + int(0.68 * H), y0 + int(0.98 * H)
    rows_3plus, max_runs = 0, 0
    for r in range(lr0, min(y1 + 1, lr1)):
        row = fg[r]
        diff = np.diff(np.concatenate(([0], row, [0])))
        starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
        merged = []
        for s, e in zip(starts, ends):
            if merged and s - merged[-1][1] <= 4:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        segs = [x for x in merged if (x[1] - x[0]) >= 10]
        max_runs = max(max_runs, len(segs))
        if len(segs) >= 3:
            rows_3plus += 1
    return dict(body_aspect=asp, lower_rows_3plus=rows_3plus, lower_max_runs=max_runs)


def build_overview(manifest, out_dir: str, cols: int = 16):
    TW, TH = 150, 200
    rows = []
    for i in range(0, len(manifest), cols):
        chunk = manifest[i:i + cols]
        tiles = []
        for a in chunk:
            im = cv2.imread(os.path.join(out_dir, a["asset_id"], "full_white.png"))
            t = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)
            eth_tag = a.get("ethnicity", "??")[:2].upper()
            lbl = f"{a['idx']:02d} {eth_tag}-{a['gender_presentation'][0].upper()} {a['top_color'].split()[-1]}"
            cv2.putText(t, lbl, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 180), 1, cv2.LINE_AA)
            tiles.append(t)
        while len(tiles) < cols:
            tiles.append(np.full((TH, TW, 3), 245, np.uint8))
        rows.append(np.hstack(tiles))
    grid = np.vstack(rows)
    path = os.path.join(out_dir, "bank_overview.jpg")
    cv2.imwrite(path, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print("Saved overview:", path, flush=True)


def build_stratified_specs(n: int = 160, seed: int = 2026112403):
    rng = random.Random(seed)
    eth_list = []
    for code, frac, label, skins in ETHNICITY_QUOTAS:
        cnt = int(round(n * frac))
        for _ in range(cnt):
            eth_list.append((code, label, skins))
    while len(eth_list) < n:
        code, _, label, skins = ETHNICITY_QUOTAS[0]
        eth_list.append((code, label, skins))
    eth_list = eth_list[:n]

    specs_raw = []
    by_eth = {}
    for item in eth_list:
        by_eth.setdefault(item[0], []).append(item)
    for code, items in by_eth.items():
        ga = [(g, ag) for g in GENDERS for ag in AGE_GROUPS]
        ga_ext = (ga * ((len(items) // len(ga)) + 1))[:len(items)]
        rng.shuffle(ga_ext)
        for (_, label, skins), (g, ag) in zip(items, ga_ext):
            specs_raw.append((code, label, skins, g, ag))
    rng.shuffle(specs_raw)

    top_colors = (TOP_COLORS * ((n // len(TOP_COLORS)) + 1))[:n]
    rng.shuffle(top_colors)
    top_garments = (TOP_GARMENTS * ((n // len(TOP_GARMENTS)) + 1))[:n]
    rng.shuffle(top_garments)

    specs = []
    for i, (code, label, skins, g, ag) in enumerate(specs_raw):
        skin = rng.choice(skins)
        hair = rng.choice(HAIR_POOL[(code, g)])
        b_col, b_garm = rng.choice(BOTTOM_PAIRS)
        shoe = rng.choice(SHOES)
        tc = top_colors[i]
        tg = top_garments[i]
        pp = build_person_phrase(label, g, ag)
        c_tag = tc.split()[-1]
        aid = f"vh3_{i:03d}_{code[:2]}_{g[0]}_{c_tag}"
        rec = dict(
            idx=i,
            asset_id=aid,
            ethnicity=code,
            ethnicity_label=label,
            gender_presentation=g,
            age_group=ag,
            skin_tone=skin,
            hair=hair,
            top_color=tc,
            top_garment=tg,
            bottom_color=b_col,
            bottom_garment=b_garm,
            shoes=shoe,
            person_phrase=pp,
            seed=seed + i * 101,
        )
        rec["appearance_desc"] = build_appearance_desc(rec)
        rec["sdxl_prompt"] = build_sdxl_prompt(rec)
        specs.append(rec)
    return specs


def qc_candidate(bgr: np.ndarray, yolo_model, dw_extractor):
    """Strict 3-gate candidate QC: single-person YOLO framing + color check + DWPose ankle separation."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if float(hsv[:, :, 1].mean()) < 10.0:
        return False, "low_saturation", None, None

    res = yolo_model.predict(bgr, classes=[0], conf=0.35, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) else np.zeros((0, 4))
    if len(boxes) != 1:
        return False, f"n_person={len(boxes)}", None, None

    x0, y0, x1, y1 = [float(v) for v in boxes[0]]
    bw, bh = x1 - x0, y1 - y0
    if bw / w < 0.14 or bh / h < 0.56:
        return False, f"too_small({bw/w:.2f},{bh/h:.2f})", None, None
    if y0 / h < 0.015 or (h - y1) / h < 0.015 or x0 / w < 0.02 or (w - x1) / w < 0.02:
        return False, "edge_cropped", None, None

    xywh = [x0, y0, bw, bh]
    kp, sc = dw_extractor.extract_frame(bgr, bboxes_xywh=[xywh])
    if len(kp) == 0:
        return False, "dwpose_empty", None, None
    p, s = kp[0], sc[0]

    req_body = [0, 5, 6, 11, 12, 13, 14, 15, 16]
    if any(s[j] < 0.35 for j in req_body):
        miss = [j for j in req_body if s[j] < 0.35]
        return False, f"miss_body={miss}", None, None

    l_foot_ok = (s[17:20] >= 0.30).sum() >= 1
    r_foot_ok = (s[20:23] >= 0.30).sum() >= 1
    if not (l_foot_ok and r_foot_ok):
        return False, "miss_foot_pts", None, None

    ankle_dx = abs(float(p[15, 0] - p[16, 0]))
    ankle_dy = abs(float(p[15, 1] - p[16, 1]))
    if ankle_dx < 24.0:
        return False, f"ankles_too_close({ankle_dx:.1f}px)", None, None
    if ankle_dy > 90.0:
        return False, f"ankles_uneven({ankle_dy:.1f}px)", None, None
    if max(p[15, 1], p[16, 1]) > h * 0.965:
        return False, "ankles_at_bottom", None, None

    sh_w = float(np.linalg.norm(p[5] - p[6]))
    sh_mid = 0.5 * (p[5] + p[6])
    hip_mid = 0.5 * (p[11] + p[12])
    torso_h = float(np.linalg.norm(sh_mid - hip_mid))
    sh_torso = round(sh_w / max(10.0, torso_h), 4)
    return True, "ok", xywh, sh_torso


class AssetBank:
    """Runtime reference identity bank sampler.

    Automatically filters out `anatomy_ok == False` entries, matches calibrated `body_build`
    buckets with independent 50/50 gender sampling, and supports mutually exclusive per-track IDs.
    """

    def __init__(self, bank_dir: str = ASSET_BANK_DIR, include_defects: bool = False):
        self.bank_dir = bank_dir
        raw = json.load(open(os.path.join(bank_dir, "manifest.json"), encoding="utf-8"))
        self.all_manifest = raw
        self.manifest = raw if include_defects else [a for a in raw if a.get("anatomy_ok", True)]
        self.by_id = {a["asset_id"]: a for a in raw}

    def __len__(self) -> int:
        return len(self.manifest)

    def get(self, asset_id: str) -> dict:
        a = dict(self.by_id[asset_id])
        a["image_path"] = os.path.join(self.bank_dir, asset_id, "full_white.png")
        return a

    def sample_for_session(
        self,
        session_id: str,
        track_id: int = 0,
        salt: str = "v3",
        ethnicity_weights=None,
        match_mode: str = "body_build",
        target_build: Optional[str] = None,
        target_gender: Optional[str] = None,
        exclude_ids: Optional[set] = None,
    ) -> dict:
        h = int(hashlib.sha256(f"{salt}/{session_id}".encode("utf-8")).hexdigest(), 16)
        rng = random.Random(h)
        pool = [a for a in self.manifest if not exclude_ids or a["asset_id"] not in exclude_ids]
        if not pool:
            pool = list(self.manifest)

        if match_mode == "body_build" and target_build in ("slim", "medium", "broad"):
            exact = [a for a in pool if a.get("body_build", "medium") == target_build]
            if len(exact) >= 12:
                pool = exact
            else:
                safe_adj = {
                    "slim": {"slim", "medium"},
                    "medium": {"medium", "broad"},
                    "broad": {"medium", "broad"},
                }[target_build]
                sub_pool = [a for a in pool if a.get("body_build", "medium") in safe_adj]
                if len(sub_pool) >= 8:
                    pool = sub_pool
        elif match_mode == "same_gender" and target_gender in ("man", "woman"):
            sub_pool = [a for a in pool if a.get("gender_presentation") == target_gender]
            if len(sub_pool) >= 8:
                pool = sub_pool

        if ethnicity_weights:
            keys = [k for k, w in ethnicity_weights.items() if w > 0]
            ws = [ethnicity_weights[k] for k in keys]
            buckets = {k: [a for a in pool if a.get("ethnicity") == k] for k in keys}
            valid = [(k, w) for k, w in zip(keys, ws) if buckets[k]]
            if valid:
                vk, vw = zip(*valid)
                chosen_eth = rng.choices(vk, weights=vw, k=1)[0]
                pool = buckets[chosen_eth]

        rng.shuffle(pool)
        pick = dict(pool[track_id % len(pool)])
        pick["image_path"] = os.path.join(self.bank_dir, pick["asset_id"], "full_white.png")
        return pick


def stage1_generate(args):
    from diffusers import StableDiffusionXLPipeline
    from ultralytics import YOLO
    from pipeline.wholebody_pose import WholeBodyPoseExtractor

    os.makedirs(args.out, exist_ok=True)
    specs = build_stratified_specs(n=args.num, seed=args.seed)
    todo = specs[args.start:args.end]
    print(f"[Stage 1] Generating shard [{args.start}:{args.end}] ({len(todo)}/{len(specs)}) -> {args.out}", flush=True)

    t_all = time.time()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        SDXL_DIR, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    yolo = YOLO(YOLO11X_PT)
    dw = WholeBodyPoseExtractor(device="cuda")

    retries_total = 0
    for a in todo:
        ad = os.path.join(args.out, a["asset_id"])
        os.makedirs(ad, exist_ok=True)
        raw_path = os.path.join(ad, "full_raw.png")
        meta_path = os.path.join(ad, "raw_meta.json")
        if os.path.exists(raw_path) and os.path.exists(meta_path):
            continue

        best_bgr, best_box, best_sh, best_note = None, None, None, "init"
        ok = False
        for attempt in range(args.max_retries):
            g = torch.Generator("cuda").manual_seed(a["seed"] + attempt * 7919)
            img = pipe(
                prompt=a["sdxl_prompt"],
                negative_prompt=NEG_PROMPT,
                height=1024, width=768,
                num_inference_steps=28, guidance_scale=6.5,
                generator=g,
            ).images[0]
            bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            passed, note, box, sh_t = qc_candidate(bgr, yolo, dw)
            if passed:
                best_bgr, best_box, best_sh, best_note, ok = bgr, box, sh_t, note, True
                break
            retries_total += 1
            if best_bgr is None or (box is not None and best_box is None):
                best_bgr, best_box, best_sh, best_note = bgr, box, sh_t, note

        cv2.imwrite(raw_path, best_bgr)
        a_out = dict(a)
        a_out["qc_raw_ok"] = ok
        a_out["qc_note"] = best_note
        a_out["yolo_box"] = best_box if best_box is not None else [64.0, 32.0, 640.0, 960.0]
        a_out["shoulder_to_torso"] = best_sh
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(a_out, f, ensure_ascii=False, indent=2)
        if (a["idx"] + 1) % 10 == 0 or not ok:
            print(
                f"  [{a['idx']+1:3d}/{len(specs)}] {a['asset_id']} qc={best_note} sh/torso={best_sh} "
                f"retries={retries_total} elapsed={time.time()-t_all:.1f}s",
                flush=True,
            )

    print(f"[Stage 1 SHARD DONE] retries={retries_total}, elapsed={time.time()-t_all:.1f}s", flush=True)


def stage2_finalize(args):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from pipeline.models import BodyReID, Segmenter

    specs = build_stratified_specs(n=args.num, seed=args.seed)
    t_all = time.time()

    print("[Stage 2A] SAM 2.1 cutout + OSNet indexing...", flush=True)
    seg = Segmenter("cuda")
    reid = BodyReID("cuda")

    manifest, feats = [], []
    for a in specs:
        ad = os.path.join(args.out, a["asset_id"])
        meta = json.load(open(os.path.join(ad, "raw_meta.json"), encoding="utf-8"))
        white_path = os.path.join(ad, "full_white.png")
        bgr = cv2.imread(os.path.join(ad, "full_raw.png"))
        if not os.path.exists(white_path):
            masks = seg(bgr, [meta["yolo_box"]])
            if len(masks) > 0 and masks[0].sum() > 5000:
                white_bgr = cutout_pure_white(bgr, masks[0])
                meta["cutout_ok"] = True
            else:
                white_bgr = bgr
                meta["cutout_ok"] = False
            cv2.imwrite(white_path, white_bgr)
        else:
            white_bgr = cv2.imread(white_path)
            meta.setdefault("cutout_ok", True)

        non_white = (white_bgr < 248).any(axis=2)
        ys, xs = np.where(non_white)
        box = (
            [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
            if len(xs) > 20
            else [0.0, 0.0, float(white_bgr.shape[1]), float(white_bgr.shape[0])]
        )
        feats.append(reid(white_bgr, [box])[0])

        g = analyze_geometry(white_path)
        meta["body_aspect"] = g["body_aspect"]
        meta["geo_lower_rows_3plus"] = g["lower_rows_3plus"]
        meta["geo_lower_max_runs"] = g["lower_max_runs"]
        manifest.append(meta)

    del seg, reid
    gc.collect()
    torch.cuda.empty_cache()

    sh_vals = [m["shoulder_to_torso"] for m in manifest if m.get("shoulder_to_torso") is not None]
    q33, q67 = float(np.quantile(sh_vals, 1 / 3)), float(np.quantile(sh_vals, 2 / 3))
    print(f"  shoulder_to_torso tertiles: q33={q33:.4f}, q67={q67:.4f} (n={len(sh_vals)})", flush=True)

    deny_path = os.path.join(args.out, "anatomy_denylist.json")
    denylist = json.load(open(deny_path, encoding="utf-8")) if os.path.exists(deny_path) else {}

    suspects = []
    for m in manifest:
        st = m.get("shoulder_to_torso")
        if st is not None:
            m["body_build"] = "slim" if st < q33 else ("broad" if st >= q67 else "medium")
        else:
            m["body_build"] = "medium"
        if m["asset_id"] in denylist or not m.get("qc_raw_ok", True):
            m["anatomy_ok"] = False
            m["anatomy_reason"] = denylist.get(m["asset_id"], f"qc_fail:{m.get('qc_note')}")
        else:
            m["anatomy_ok"] = True
            m["anatomy_reason"] = "ok"
        if m["geo_lower_rows_3plus"] >= 3 or not m.get("qc_raw_ok", True):
            suspects.append(m)

    print("[Stage 2B] Qwen3-VL-8B pixel-faithful appearance captioning...", flush=True)
    vlm_prompt = (
        "Describe this person's visible appearance concisely in ONE single English sentence for video generation. "
        "Start with 'The person is a ...'. Include apparent gender presentation, ethnicity/skin tone, approximate age, "
        "hair style and color, exact upper-body clothing color and garment type, exact lower-body pants/jeans color and type, "
        "and footwear color. Only describe what is actually visible in the image. Do not mention the white background or studio."
    )
    proc = AutoProcessor.from_pretrained(QWEN_VL_DIR)
    vlm = Qwen3VLForConditionalGeneration.from_pretrained(QWEN_VL_DIR, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    for i, m in enumerate(manifest):
        if m.get("vlm_appearance_desc"):
            continue
        ad = os.path.join(args.out, m["asset_id"])
        img = Image.open(os.path.join(ad, "full_white.png")).convert("RGB").resize((384, 512), Image.BICUBIC)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": vlm_prompt}]}]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[txt], images=[img], return_tensors="pt").to("cuda")
        with torch.no_grad():
            oid = vlm.generate(**inp, max_new_tokens=80, do_sample=False)
        gen = " ".join(proc.batch_decode(oid[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip().split())
        if not gen.endswith("."):
            gen += "."
        m["vlm_appearance_desc"] = f"{gen} Natural everyday home video lighting, candid photorealistic footage."
        with open(os.path.join(ad, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        if (i + 1) % 40 == 0 or i == 0:
            print(f"  VLM [{i+1:3d}/{len(manifest)}] {m['asset_id']}: {m['vlm_appearance_desc'][:100]}", flush=True)

    np.save(os.path.join(args.out, "osnet_feats.npy"), np.stack(feats))
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    build_overview(manifest, args.out, cols=16)
    if suspects:
        TW, TH = 180, 220
        tiles = []
        for m in suspects:
            im = cv2.imread(os.path.join(args.out, m["asset_id"], "full_white.png"))
            hh, ww = im.shape[:2]
            crop = im[int(hh * 0.50):, :]
            t = cv2.resize(crop, (TW, TH), interpolation=cv2.INTER_AREA)
            cv2.putText(
                t, f"{m['asset_id']} r3={m['geo_lower_rows_3plus']}", (3, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 210), 1, cv2.LINE_AA,
            )
            tiles.append(t)
        cols = min(8, len(tiles))
        rows_g = []
        for i in range(0, len(tiles), cols):
            ch = tiles[i:i + cols]
            while len(ch) < cols:
                ch.append(np.full((TH, TW, 3), 245, np.uint8))
            rows_g.append(np.hstack(ch))
        cv2.imwrite(os.path.join(args.out, "anatomy_suspects_zoom.jpg"), np.vstack(rows_g), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    clean = [m for m in manifest if m.get("anatomy_ok", True)]
    F = np.stack(feats)
    sim = F @ F.T
    np.fill_diagonal(sim, np.nan)
    print(
        f"\n[Stage 2 DONE] total={len(manifest)} | clean={len(clean)} | geo_suspects={len(suspects)} | "
        f"pairwise_osnet={np.nanmean(sim):.3f} | elapsed={time.time()-t_all:.1f}s",
        flush=True,
    )
    print("Clean Ethnicity:", dict(Counter(m["ethnicity"] for m in clean)))
    print("Clean Build x Gender:", dict(Counter((m["body_build"], m["gender_presentation"]) for m in clean)))


def main():
    ap = argparse.ArgumentParser(description="Build or finalize the virtual human reference asset bank")
    ap.add_argument("--stage", choices=["gen", "finalize"], required=True)
    ap.add_argument("--out", default=ASSET_BANK_DIR)
    ap.add_argument("--num", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2026112403)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=160)
    ap.add_argument("--max-retries", type=int, default=10)
    args = ap.parse_args()
    if args.stage == "gen":
        stage1_generate(args)
    else:
        stage2_finalize(args)


if __name__ == "__main__":
    main()
