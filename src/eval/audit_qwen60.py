"""P0-3a: 60-clip (20-subject x 3-seed) Qwen3-VL-8B Demographic, Residual Leakage,
Asset Compliance & Subgroup Fairness Audit.

Exact W1 compatibility (`audit_population.py`):
  - PROMPT, COLORS (11 colors), GENDER_MAP, SKIN_MAP, COLOR_MAP, norm_label,
    parse_json, crop_person(margin=0.1), frames=[0, 24, 48], majority vote,
    20-subject cluster bootstrap (n_boot=5000).
  - Caches/reuses the 180 original crops' Qwen3-VL predictions via --orig-cache
    so re-running on V2_14B_P0 (or other targets) skips original.
  - Per-clip generated labels are kept in memory only and discarded after
    aggregation (matching W1 privacy convention).

Computes:
  1. Population distributions (gender_presentation, skin_tone, top_color, bottom_color)
     for original vs target 3 seeds (individual seeds + 3-seed pooled).
  2. Original-vs-Generated residual agreement (same clip, 20-subject cluster 95% CI,
     side-by-side with W1 R0 and R3 from audit_full60/aggregate.json).
  3. Asset compliance (clip_meta/<clip>.json -> asset_bank_v3/manifest.json target
     gender_presentation, top_color, bottom_color parsed from asset captions/metadata
     vs Qwen3-VL predictions, 20-subject cluster 95% CI, top confusion pairs).
  4. Subgroup fairness table: stratify det_AP, pose_AP, and body_fg privacy metrics
     (per-clip 3-seed average from preds + emb/body_fg.npy) by original person's
     Qwen3-VL gender_presentation (masculine vs feminine) and skin_tone (light vs
     medium/dark), reporting subgroup means & max gap.
  5. Writes audit60_<tag>.json and audit60_<tag>.md.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(HERE)
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from pipeline import metrics as M
from pipeline.paths import ASSET_BANK_DIR, BENCH_DIR, RUNS, TMP_DIR
from eval.gate.common import (
    NEW_RAW,
    NEW_SUBSET,
    OLD_RAW,
    OLD_SUBSET,
    WEIGHTS,
    load_dataset,
    write_json,
)
from eval.gate.identity import per_clip_identity

# ---------- Exact W1 constants & helpers ----------

FRAMES = [0, 24, 48]
ATTRS = ("gender_presentation", "skin_tone", "top_color", "bottom_color")
COLORS = [
    "red", "orange", "yellow", "green", "light blue", "purple", "pink",
    "black", "white", "gray", "navy",
]
PROMPT = """You annotate one cropped image of a single person. Answer with compact JSON only, no markdown:
{"gender_presentation": "masculine|feminine|ambiguous",
 "skin_tone": "light|medium|dark",
 "top_color": "red|orange|yellow|green|light blue|purple|pink|black|white|gray|navy|other|unclear",
 "bottom_color": "red|orange|yellow|green|light blue|purple|pink|black|white|gray|navy|other|unclear"}
Use the outermost upper-body garment for top_color and the lower-body garment for bottom_color.
If a garment is striped/patterned, give its dominant color. If it is not visible, answer unclear.
Do not infer identity, ethnicity, or anything not visible. JSON only."""

GENDER_MAP = {
    "masculine": "masculine", "male": "masculine", "man": "masculine",
    "feminine": "feminine", "female": "feminine", "woman": "feminine",
    "ambiguous": "ambiguous", "androgynous": "ambiguous", "unclear": "unclear",
}
SKIN_MAP = {
    "light": "light", "fair": "light", "medium": "medium", "tan": "medium",
    "dark": "dark", "deep": "dark", "brown": "dark", "unclear": "unclear",
}
COLOR_MAP = {
    "lightblue": "light blue", "light-blue": "light blue", "blue": "light blue",
    "grey": "gray", "navyblue": "navy", "navy blue": "navy", "dark blue": "navy",
    "other": "other", "unclear": "unclear",
}

DEFAULT_W1_AGG = os.path.join(BENCH_DIR, "w1", "gate", "out", "audit_full60", "aggregate.json")
DEFAULT_ASSET_MANIFEST = os.path.join(ASSET_BANK_DIR, "manifest.json")


def norm_label(kind, value):
    v = str(value).strip().lower().replace("_", " ")
    if kind == "gender":
        return GENDER_MAP.get(v, "unclear")
    if kind == "skin":
        return SKIN_MAP.get(v, "unclear")
    if v in ("pattern", "other", "unclear", "mixed"):
        return v
    v = COLOR_MAP.get(v.replace(" ", ""), v)
    return v if v in COLORS else ("unclear" if v == "unclear" else "other")


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {a: "unclear" for a in ATTRS}
    try:
        d = json.loads(m.group(0))
    except Exception:
        return {a: "unclear" for a in ATTRS}
    return {
        "gender_presentation": norm_label("gender", d.get("gender_presentation", "unclear")),
        "skin_tone": norm_label("skin", d.get("skin_tone", "unclear")),
        "top_color": norm_label("color", d.get("top_color", "unclear")),
        "bottom_color": norm_label("color", d.get("bottom_color", "unclear")),
    }


def crop_person(img, bbox, margin=0.1):
    h, w = img.shape[:2]
    x, y, bw, bh = [float(v) for v in bbox]
    mx, my = bw * margin, bh * margin
    x0 = max(0, int(round(x - mx)))
    y0 = max(0, int(round(y - my)))
    x1 = min(w, int(round(x + bw + mx)))
    y1 = min(h, int(round(y + bh + my)))
    if x1 <= x0 or y1 <= y0:
        return None
    return cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)


def majority(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return "unclear"
    c = Counter(vals)
    top = c.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "mixed"
    return top[0][0]


def load_model(device="cuda"):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_path = f"{WEIGHTS}/qwen3-vl-8b-instruct"
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16
    ).to(device).eval()
    return model, processor, torch


def label_one(model, processor, torch, pil):
    messages = [{
        "role": "user",
        "content": [{"type": "image", "image": pil}, {"type": "text", "text": PROMPT}],
    }]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    answer = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return parse_json(answer), answer.strip()


def input_hash(descriptors):
    h = hashlib.sha256()
    for d in sorted(descriptors):
        h.update((d + "\n").encode())
    return h.hexdigest()


def file_md5(path, chunk=1 << 20):
    m = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            m.update(b)
    return m.hexdigest()


def compact_dist(counter):
    n = sum(counter.values())
    if n == 0:
        return {}
    return {
        k: {"n": int(v), "p": round(v / n, 4)}
        for k, v in sorted(counter.items(), key=lambda kv: -kv[1])
    }


# ---------- Asset Bank v3 caption/metadata target extractor ----------

# Ordered longest-first so regex alternation picks exact multi-word shades first.
_ASSET_COLOR_PHRASES = [
    ("navy blue", "navy"),
    ("dark navy", "navy"),
    ("navy", "navy"),
    ("dark blue", "navy"),
    ("royal blue", "light blue"),
    ("cobalt blue", "light blue"),
    ("sky blue", "light blue"),
    ("light blue", "light blue"),
    ("light-blue", "light blue"),
    ("medium-wash blue", "light blue"),
    ("light-wash blue", "light blue"),
    ("light-wash", "light blue"),
    ("blue", "light blue"),
    ("olive green", "green"),
    ("olive-green", "green"),
    ("dark green", "green"),
    ("light green", "green"),
    ("emerald green", "green"),
    ("green", "green"),
    ("mustard yellow", "yellow"),
    ("mustard-yellow", "yellow"),
    ("mustard-colored", "yellow"),
    ("mustard", "yellow"),
    ("pale yellow", "yellow"),
    ("yellow", "yellow"),
    ("bright orange", "orange"),
    ("orange", "orange"),
    ("crimson red", "red"),
    ("bright red", "red"),
    ("burgundy", "red"),
    ("maroon", "red"),
    ("red", "red"),
    ("lavender", "purple"),
    ("light purple", "purple"),
    ("mauve", "purple"),
    ("purple", "purple"),
    ("light pink", "pink"),
    ("pink", "pink"),
    ("charcoal gray", "gray"),
    ("dark gray", "gray"),
    ("light gray", "gray"),
    ("gray", "gray"),
    ("grey", "gray"),
    ("black", "black"),
    ("crisp white", "white"),
    ("off-white", "white"),
    ("white", "white"),
    ("cream-colored", "white"),
    ("cream", "white"),
    ("khaki-colored", "other"),
    ("khaki", "other"),
    ("beige", "other"),
    ("tan", "other"),
    ("brown", "other"),
    ("rust-colored", "other"),
    ("rust", "other"),
    ("peach", "other"),
    ("teal", "other"),
]
_COLOR_MAP_DICT = dict(_ASSET_COLOR_PHRASES)
_COLOR_RE = re.compile(
    r"\b(" + "|".join(re.escape(p) for p, _ in sorted(_ASSET_COLOR_PHRASES, key=lambda kv: -len(kv[0]))) + r")\b"
)


def extract_color_from_phrase(phrase: str) -> str:
    """Return the first color mention (earliest in reading order) mapped to W1 palette."""
    p = str(phrase).lower()
    main_part = re.split(r"\bwith\b|\bpaired\b", p)[0]
    for src in (main_part, p):
        m = _COLOR_RE.search(src)
        if m:
            return _COLOR_MAP_DICT[m.group(1)]
    return "other"


def parse_asset_targets(asset: dict) -> dict:
    """Extract target gender_presentation, top_color, bottom_color from asset_bank_v3 entry.

    Uses `vlm_appearance_desc` (the Qwen3-VL pixel-faithful caption of full_white.png that is
    also fed to VACE-14B, because SDXL occasionally deviated from sdxl_prompt top/bottom
    colors) and falls back to manifest metadata fields when needed.
    """
    g_raw = asset.get("gender_presentation", "unclear")
    gender = norm_label("gender", g_raw)

    meta_top = extract_color_from_phrase(asset.get("top_color", ""))
    meta_bot = extract_color_from_phrase(asset.get("bottom_color", ""))

    vlm = asset.get("vlm_appearance_desc", "") or asset.get("appearance_desc", "")
    m = re.search(r"wearing\s+(.*?)\.\s*Natural", vlm, re.I)
    if not m:
        return {
            "gender_presentation": gender,
            "top_color": meta_top,
            "bottom_color": meta_bot,
            "source": "metadata_fallback",
        }

    wear = m.group(1)
    bottom_kw = r"(?:jeans|pants|trousers|chinos|joggers|sweatpants|shorts|leggings|slacks)"
    shoes_kw = r"(?:sneakers|shoes|loafers|boots|heels|flats|footwear)"

    # Strip only the trailing shoes clause (must not cross any bottom garment noun).
    sm = re.search(
        r"(?:,\s*(?:and|paired with)\s+|,\s*|\s+paired with\s+|\s+with\s+)"
        r"((?:(?!\b" + bottom_kw + r"\b).)*?" + shoes_kw + r".*)$",
        wear,
        re.I,
    )
    wear_no_shoes = wear[:sm.start()].strip() if sm else wear.strip()

    bm = re.search(
        r"(?:,\s*(?:and\s+)?|\s+and\s+)((?:matching\s+|a\s+|an\s+|dark\s+|light\s+|blue\s+)?[^,]*"
        + bottom_kw + r".*)$",
        wear_no_shoes,
        re.I,
    )
    if not bm:
        parts = re.split(r"\s+and\s+", wear_no_shoes)
        if len(parts) >= 2 and re.search(bottom_kw, parts[-1], re.I):
            top_part = " and ".join(parts[:-1]).strip()
            bot_part = parts[-1].strip()
        else:
            return {
                "gender_presentation": gender,
                "top_color": meta_top,
                "bottom_color": meta_bot,
                "source": "metadata_fallback_nobot",
            }
    else:
        top_part = wear_no_shoes[:bm.start()].strip()
        bot_part = bm.group(1).strip()
        if not re.search(bottom_kw, bot_part.split(",")[0], re.I) and "paired with" in bot_part.lower():
            idx = bot_part.lower().rfind("paired with")
            top_part = (top_part + ", " + bot_part[:idx]).strip(" ,")
            bot_part = bot_part[idx + len("paired with"):].strip()

    # Layering rule matches W1 PROMPT ("Use the outermost upper-body garment"):
    # "A under B" -> outermost is B; "A over B" -> outermost is A.
    if re.search(r"\bunder\b", top_part, re.I):
        outer_top = re.split(r"\bunder\b", top_part, maxsplit=1, flags=re.I)[1].strip()
    elif re.search(r"\bover\b", top_part, re.I):
        outer_top = re.split(r"\bover\b", top_part, maxsplit=1, flags=re.I)[0].strip()
    else:
        outer_top = top_part

    return {
        "gender_presentation": gender,
        "top_color": extract_color_from_phrase(outer_top),
        "bottom_color": extract_color_from_phrase(bot_part),
        "meta_top_color": meta_top,
        "meta_bottom_color": meta_bot,
        "source": "vlm_appearance_desc",
    }


def load_asset_bank_targets(manifest_path: str) -> dict:
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    return {item["asset_id"]: parse_asset_targets(item) for item in manifest}


# ---------- Run discovery & cluster bootstrap ----------

def resolve_target_runs(target_root: str, run_prefix: str, seeds: list[int]) -> list[dict]:
    prefixes = [run_prefix]
    if run_prefix == "flagship_14b":
        prefixes.append("v2_14b")
    specs = []
    for s in seeds:
        found = None
        checked = []
        for pref in prefixes:
            old_d = os.path.join(target_root, f"{pref}_s{s}_old30")
            new_d = os.path.join(target_root, f"{pref}_s{s}_new30")
            full_d = os.path.join(target_root, f"{pref}_s{s}")
            checked.append(f"{old_d}+{new_d} / {full_d}")
            if os.path.isdir(old_d) and os.path.isdir(new_d):
                found = {"seed": s, "name": f"s{s}", "old": old_d, "new": new_d}
                break
            if os.path.isdir(full_d):
                found = {"seed": s, "name": f"s{s}", "old": full_d, "new": full_d}
                break
        if found is None:
            raise FileNotFoundError(
                f"Cannot find run dirs for seed={s} under {target_root} "
                f"(checked {'; '.join(checked)})"
            )
        specs.append(found)
    return specs


def cluster_boot_rate(items: list[dict], persons: list[str], n_boot: int = 5000, seed: int = 0) -> dict:
    """items: list of {'subject': str, 'match': int}. Cluster bootstrap by resampling 20 subjects."""
    if not items:
        return {"n": 0, "match": 0, "rate": None, "ci95": None, "lower_95": None, "n_people": 0}
    by_p = defaultdict(lambda: [0, 0])
    for it in items:
        by_p[it["subject"]][0] += int(it["match"])
        by_p[it["subject"]][1] += 1
    active_p = [p for p in persons if by_p[p][1] > 0]
    m_arr = np.array([by_p[p][0] for p in active_p], dtype=np.float64)
    n_arr = np.array([by_p[p][1] for p in active_p], dtype=np.float64)
    tot_m = int(m_arr.sum())
    tot_n = int(n_arr.sum())
    rate = float(tot_m / tot_n)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(active_p), size=(n_boot, len(active_p)))
    boot_rates = m_arr[idx].sum(axis=1) / np.maximum(n_arr[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(boot_rates, [0.025, 0.975])
    l95 = np.quantile(boot_rates, 0.05)
    return {
        "n": tot_n,
        "match": tot_m,
        "rate": round(rate, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "lower_95": round(float(l95), 4),
        "n_people": len(active_p),
        "n_boot": n_boot,
    }


def load_w1_r0_r3_agreement(w1_agg_path: str) -> dict:
    """Pool 60-clip x 3-seed residual agreement for R0 and R3 from W1 aggregate.json."""
    if not w1_agg_path or not os.path.exists(w1_agg_path):
        return {}
    with open(w1_agg_path, encoding="utf-8") as f:
        agg = json.load(f)
    ag = agg.get("agreement_original_vs_generated", {})
    out = {}
    for recipe in ("R0", "R3"):
        rec_out = {}
        for attr in ATTRS:
            tot_m, tot_n = 0, 0
            for s in (0, 1, 2):
                for sp in ("old", "new"):
                    k = f"{recipe}_s{s}_{sp}"
                    if k in ag and attr in ag[k]:
                        n_c = ag[k][attr].get("n_comparable", 0) or 0
                        r_c = ag[k][attr].get("agreement_comparable")
                        if n_c and r_c is not None:
                            tot_m += int(round(r_c * n_c))
                            tot_n += int(n_c)
            rec_out[attr] = {
                "n_comparable": tot_n,
                "match": tot_m,
                "agreement_comparable": round(tot_m / tot_n, 4) if tot_n else None,
            }
        out[recipe] = rec_out
    return out


# ---------- Per-clip utility (det_AP, pose_AP) & body_fg privacy ----------

def _find_pred_file(run_dir: str, fname: str) -> str:
    rname = os.path.basename(os.path.normpath(run_dir))
    cands = [
        os.path.join(run_dir, "preds", rname, fname),
        os.path.join(run_dir, "emb", fname),
    ]
    for p in cands:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing {fname} in {run_dir} (checked {cands})")


def compute_per_clip_metrics(ds, run_specs: list[dict]) -> dict:
    """Compute per-clip (60,) 3-seed averages for det_AP, pose_AP, and body_fg privacy."""
    # 1. body_fg privacy via gate.identity.per_clip_identity (exact W1 gate口径)
    ident = per_clip_identity(
        ds,
        {"target": run_specs},
        channels=("body_fg",),
        tasks=("same", "cross_raw", "cross_gen", "within"),
    )
    pc_id = ident["per_clip"]["target"]

    # 2. Per-clip det_AP & pose_AP from COCOeval + M.ap_on_images(E, ds.frames_of[ci])
    det_mat = np.full((len(run_specs), ds.n_clips), np.nan, dtype=np.float64)
    pose_mat = np.full((len(run_specs), ds.n_clips), np.nan, dtype=np.float64)

    for si, spec in enumerate(run_specs):
        split_dirs = []
        if os.path.normpath(spec["old"]) == os.path.normpath(spec["new"]):
            # Single 60-clip dir: need combined subset
            tmp_sub = ds.subset
            split_dirs.append((spec["old"], tmp_sub, list(range(ds.n_clips))))
        else:
            split_dirs.append((spec["old"], OLD_SUBSET, list(range(30))))
            split_dirs.append((spec["new"], NEW_SUBSET, list(range(30, 60))))

        for rdir, sub_ref, clip_idxs in split_dirs:
            det_p = _find_pred_file(rdir, "det.json")
            kpt_p = _find_pred_file(rdir, "kpts.json")
            if isinstance(sub_ref, str):
                E_det = M.coco_eval(sub_ref, det_p, "bbox")
                E_pose = M.coco_eval(sub_ref, kpt_p, "keypoints")
            else:
                import tempfile
                tmp_dir = TMP_DIR
                os.makedirs(tmp_dir, exist_ok=True)
                with tempfile.NamedTemporaryFile("w", suffix=".json", dir=tmp_dir, delete=False, encoding="utf-8") as tf:
                    json.dump(sub_ref, tf, ensure_ascii=False)
                    tmp_sub_p = tf.name
                try:
                    E_det = M.coco_eval(tmp_sub_p, det_p, "bbox")
                    E_pose = M.coco_eval(tmp_sub_p, kpt_p, "keypoints")
                finally:
                    if os.path.exists(tmp_sub_p):
                        os.remove(tmp_sub_p)
            for ci in clip_idxs:
                det_mat[si, ci] = M.ap_on_images(E_det, ds.frames_of[ci])
                pose_mat[si, ci] = M.ap_on_images(E_pose, ds.frames_of[ci])

    out = {
        "det_AP": np.nanmean(det_mat, axis=0),
        "pose_AP": np.nanmean(pose_mat, axis=0),
    }
    for task in ("same", "cross_raw", "cross_gen", "within"):
        out[f"body_fg_{task}_auc"] = pc_id[("body_fg", task)]["auc"]
        out[f"body_fg_{task}_top1"] = pc_id[("body_fg", task)]["top1"]

    return {
        "per_clip": out,
        "overall_means": {k: round(float(np.nanmean(v)), 4) for k, v in out.items()},
        "per_seed_identity": ident["per_seed"]["target"],
    }


def compute_subgroup_fairness(orig_majority: dict, per_clip_metrics: dict, n_clips: int) -> dict:
    """Stratify det_AP, pose_AP, and body_fg metrics by original gender_presentation and skin_tone."""
    pc = per_clip_metrics["per_clip"]
    metric_keys = [
        "det_AP", "pose_AP",
        "body_fg_same_auc", "body_fg_same_top1",
        "body_fg_cross_raw_auc", "body_fg_cross_raw_top1",
        "body_fg_cross_gen_auc", "body_fg_cross_gen_top1",
        "body_fg_within_auc", "body_fg_within_top1",
    ]

    def summarize_groups(group_map: dict, primary_keys: list[str]) -> dict:
        groups_out = {}
        for gname, idxs in group_map.items():
            idx_arr = np.array(idxs, dtype=int)
            stats = {"n_clips": len(idxs)}
            for mk in metric_keys:
                vals = pc[mk][idx_arr] if len(idx_arr) > 0 else np.array([], dtype=float)
                stats[mk] = round(float(np.nanmean(vals)), 4) if len(vals) > 0 and not np.all(np.isnan(vals)) else None
            groups_out[gname] = stats
        max_gap = {}
        for mk in metric_keys:
            pvals = [groups_out[gk][mk] for gk in primary_keys if groups_out.get(gk, {}).get(mk) is not None]
            max_gap[mk] = round(float(max(pvals) - min(pvals)), 4) if len(pvals) >= 2 else None
        return {"groups": groups_out, "primary_groups": primary_keys, "max_gap": max_gap}

    gender_groups = {"masculine": [], "feminine": [], "other_or_ambiguous": []}
    skin_groups = {"light": [], "medium/dark": [], "other_or_mixed": []}
    for ci in range(n_clips):
        lab = orig_majority.get(ci, {})
        g = lab.get("gender_presentation", "unclear")
        if g in ("masculine", "feminine"):
            gender_groups[g].append(ci)
        else:
            gender_groups["other_or_ambiguous"].append(ci)

        sk = lab.get("skin_tone", "unclear")
        if sk == "light":
            skin_groups["light"].append(ci)
        elif sk in ("medium", "dark"):
            skin_groups["medium/dark"].append(ci)
        else:
            skin_groups["other_or_mixed"].append(ci)

    return {
        "gender_presentation": summarize_groups(gender_groups, ["masculine", "feminine"]),
        "skin_tone": summarize_groups(skin_groups, ["light", "medium/dark"]),
    }


# ---------- Qwen3-VL Labeling ----------

def run_or_load_orig(ds, orig_cache_path: str, margin: float, limit: int, device: str, model_bundle):
    descriptors = []
    todo_items = []
    for ci in range(ds.n_clips):
        clip = ds.clip_names[ci]
        for t in FRAMES:
            ann = ds.targets.get((ci, t))
            if ann is None:
                continue
            path = ds.image_path("original", None, clip, t)
            if not os.path.exists(path):
                continue
            descriptors.append(f"original|{ci}|{t}|{path}|{ann['bbox']}|{file_md5(path)}")
            todo_items.append((ci, clip, t, path, ann["bbox"]))

    sha = input_hash(descriptors)
    if orig_cache_path and os.path.exists(orig_cache_path):
        with open(orig_cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        c_imgs = cached.get("per_image", {})
        expected_keys = {f"{clip}_{t:03d}" for _, clip, t, _, _ in todo_items}
        if expected_keys <= set(c_imgs.keys()) and cached.get("frames") == FRAMES and abs(float(cached.get("margin", -1)) - margin) < 1e-6:
            per_image = {}
            for ci, clip, t, _, _ in todo_items:
                per_image[(ci, t)] = c_imgs[f"{clip}_{t:03d}"]
            print(f"[orig-cache HIT] Loaded {len(per_image)} original crop predictions from {orig_cache_path}", flush=True)
            return per_image, sha, len(descriptors), True, model_bundle

    if model_bundle is None:
        model_bundle = load_model(device)
    model, processor, torch = model_bundle
    from PIL import Image

    per_image = {}
    cache_imgs = {}
    t0 = time.time()
    for idx, (ci, clip, t, path, bbox) in enumerate(todo_items):
        if limit and idx >= limit:
            break
        img = cv2.imread(path)
        rgb = crop_person(img, bbox, margin)
        if rgb is None:
            continue
        lab, _ = label_one(model, processor, torch, Image.fromarray(rgb))
        per_image[(ci, t)] = lab
        cache_imgs[f"{clip}_{t:03d}"] = lab
        if (idx + 1) % 30 == 0 or (idx + 1) == len(todo_items):
            el = time.time() - t0
            print(f"  [orig] {idx+1}/{len(todo_items)} ({el:.1f}s, {el/(idx+1):.2f}s/img)", flush=True)

    if orig_cache_path and not limit:
        write_json({
            "frames": FRAMES,
            "margin": margin,
            "model": f"{WEIGHTS}/qwen3-vl-8b-instruct",
            "input_sha256": sha,
            "n_images": len(cache_imgs),
            "per_image": cache_imgs,
        }, orig_cache_path)
        print(f"[orig-cache SAVED] {len(cache_imgs)} crops -> {orig_cache_path}", flush=True)

    return per_image, sha, len(descriptors), False, model_bundle


def label_generated_seed(ds, spec: dict, margin: float, limit: int, device: str, model_bundle):
    if model_bundle is None:
        model_bundle = load_model(device)
    model, processor, torch = model_bundle
    from PIL import Image

    per_image = {}
    descriptors = []
    skipped = []
    todo = []
    for ci in range(ds.n_clips):
        clip = ds.clip_names[ci]
        run_dir = spec["old"] if ci < 30 else spec["new"]
        for t in FRAMES:
            ann = ds.targets.get((ci, t))
            if ann is None:
                skipped.append(f"{spec['name']}/{clip}/t{t}: no target")
                continue
            path = ds.image_path("generated", run_dir, clip, t)
            if not os.path.exists(path):
                skipped.append(f"{spec['name']}/{clip}/t{t}: missing {path}")
                continue
            descriptors.append(f"{spec['name']}|{ci}|{t}|{path}|{ann['bbox']}|{file_md5(path)}")
            todo.append((ci, clip, t, path, ann["bbox"]))

    t0 = time.time()
    for idx, (ci, clip, t, path, bbox) in enumerate(todo):
        if limit and idx >= limit:
            break
        img = cv2.imread(path)
        if img is None:
            skipped.append(f"{spec['name']}/{clip}/t{t}: imread failed")
            continue
        rgb = crop_person(img, bbox, margin)
        if rgb is None:
            skipped.append(f"{spec['name']}/{clip}/t{t}: empty crop")
            continue
        lab, _ = label_one(model, processor, torch, Image.fromarray(rgb))
        per_image[(ci, t)] = lab
        if (idx + 1) % 30 == 0 or (idx + 1) == len(todo):
            el = time.time() - t0
            print(f"  [{spec['name']}] {idx+1}/{len(todo)} ({el:.1f}s, {el/(idx+1):.2f}s/img)", flush=True)

    return per_image, descriptors, skipped, model_bundle


def compute_majority_by_clip(per_image: dict, n_clips: int) -> dict:
    by_clip = defaultdict(dict)
    for (ci, t), lab in per_image.items():
        by_clip[ci][t] = lab
    out = {}
    for ci in range(n_clips):
        if ci not in by_clip:
            continue
        out[ci] = {
            attr: majority([by_clip[ci][t][attr] for t in sorted(by_clip[ci])])
            for attr in ATTRS
        }
    return out


# ---------- Markdown formatting ----------

def format_markdown(summary: dict) -> str:
    tname = summary["target_name"]
    lines = [
        f"# 60-Clip Qwen3-VL Audit: {tname}",
        "",
        f"- Dataset: 60 clips (20 subjects × 3 clips/subject), frames={summary['frames']}, margin={summary['margin']}",
        f"- Seeds: {summary['seeds']} (3 × 60 = 180 generated clips, 540 generated crops; original cache hit={summary['orig_cache_hit']})",
        f"- Elapsed: {summary['elapsed_seconds']}s | Input SHA256: `{summary['input_sha256'][:16]}...` ({summary['n_inputs_hashed']} crops)",
        "",
        "## 1. Population Distributions (Original vs 3-Seed Target)",
        "",
    ]

    for attr in ATTRS:
        lines.append(f"### `{attr}`")
        lines.append("")
        lines.append("| Split | Top Categories (p, n) |")
        lines.append("|---|---|")
        for key in ["original", f"{tname}_3seed_pooled"] + [f"{tname}_s{s}" for s in summary["seeds"]]:
            dist = summary["population"].get(key, {}).get(attr, {})
            top_str = ", ".join(f"{k} {v['p']:.3f} ({v['n']})" for k, v in list(dist.items())[:6])
            lines.append(f"| {key} | {top_str} |")
        lines.append("")

    lines += [
        "## 2. Original-vs-Generated Residual Agreement (Same Clip, Comparable Pairs)",
        "",
        f"| Attribute | {tname} 3-Seed Mean | 20-Subj 95% CI | n_comp | W1 R0 (60×3) | W1 R3 (60×3) |",
        "|---|---|---|---|---|---|",
    ]
    w1_ag = summary.get("w1_baseline_agreement", {})
    for attr in ATTRS:
        ta = summary["agreement_original_vs_generated"]["pooled_3seed"][attr]
        ci = ta.get("ci95")
        ci_s = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "—"
        r0_v = w1_ag.get("R0", {}).get(attr, {}).get("agreement_comparable")
        r3_v = w1_ag.get("R3", {}).get(attr, {}).get("agreement_comparable")
        r0_s = f"{r0_v:.4f}" if r0_v is not None else "—"
        r3_s = f"{r3_v:.4f}" if r3_v is not None else "—"
        rate_s = f"{ta['rate']:.4f}" if ta.get("rate") is not None else "—"
        lines.append(f"| {attr} | {rate_s} | {ci_s} | {ta['n']} | {r0_s} | {r3_s} |")
    lines.append("")

    lines += [
        "## 3. Asset Bank v3 Compliance (clip_meta → asset_bank_v3 caption/meta vs Qwen3-VL)",
        "",
        "| Attribute | n_all | Match Rate (All) | 20-Subj 95% CI | Lower 95% | Comparable Rate (Excl. mixed/pattern/unclear) | n_comp | Random |",
        "|---|---|---|---|---|---|---|---|",
    ]
    comp = summary["asset_compliance"]
    for attr in ("gender_presentation", "top_color", "bottom_color"):
        c_all = comp["all"][attr]
        c_cmp = comp["comparable"][attr]
        ci = c_all.get("ci95")
        ci_s = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "—"
        l95 = f"{c_all['lower_95']:.4f}" if c_all.get("lower_95") is not None else "—"
        r_all = f"{c_all['rate']:.4f}" if c_all.get("rate") is not None else "—"
        r_cmp = f"{c_cmp['rate']:.4f}" if c_cmp.get("rate") is not None else "—"
        rand_l = comp["random_levels"][attr]
        lines.append(
            f"| {attr} | {c_all['n']} | {r_all} | {ci_s} | {l95} | {r_cmp} | {c_cmp['n']} | {rand_l:.4f} |"
        )
    lines.append("")
    lines.append("### Top Asset Confusion Pairs (`target -> qwen`)")
    lines.append("")
    for attr in ("gender_presentation", "top_color", "bottom_color"):
        pairs = comp["confusion_pairs"][attr][:8]
        p_str = ", ".join(f"{x['target']}->{x['qwen']} ({x['n']})" for x in pairs) or "None"
        lines.append(f"- **{attr}**: {p_str}")
    lines.append("")

    lines += [
        "## 4. Subgroup Fairness (Stratified by Original Qwen3-VL Labels, 3-Seed Mean)",
        "",
    ]
    sf = summary["subgroup_fairness"]
    cols = [
        ("det_AP", "det_AP"),
        ("pose_AP", "pose_AP"),
        ("body_fg_same_auc", "same_AUC"),
        ("body_fg_cross_raw_auc", "cross_raw_AUC"),
        ("body_fg_cross_gen_auc", "cross_gen_AUC"),
        ("body_fg_within_auc", "within_AUC"),
    ]
    for axis, axis_title in [("gender_presentation", "Gender Presentation"), ("skin_tone", "Skin Tone")]:
        lines.append(f"### Stratification by Original `{axis}` ({axis_title})")
        lines.append("")
        lines.append("| Subgroup | n_clips | " + " | ".join(lbl for _, lbl in cols) + " |")
        lines.append("|---|---|" + "|".join("---" for _ in cols) + "|")
        ax = sf[axis]
        for gname, gvals in ax["groups"].items():
            if gvals["n_clips"] == 0:
                continue
            row = [gname, str(gvals["n_clips"])]
            for mk, _ in cols:
                v = gvals.get(mk)
                row.append(f"{v:.4f}" if v is not None else "—")
            lines.append("| " + " | ".join(row) + " |")
        gap_row = ["**max_gap (primary)**", "—"]
        for mk, _ in cols:
            v = ax["max_gap"].get(mk)
            gap_row.append(f"{v:.4f}" if v is not None else "—")
        lines.append("| " + " | ".join(gap_row) + " |")
        lines.append("")

    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-name", default="Flagship_14B")
    ap.add_argument("--target-root", default=os.path.join(RUNS, "gate60_eval"))
    ap.add_argument("--run-prefix", default="flagship_14b")
    ap.add_argument("--seeds", default="0,1000,2000")
    ap.add_argument("--out", default=os.path.join(RUNS, "qwen_audit60"))
    ap.add_argument("--orig-cache", default=os.path.join(RUNS, "qwen_audit60", "orig_qwen_cache.json"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--asset-manifest", default=DEFAULT_ASSET_MANIFEST)
    ap.add_argument("--w1-aggregate", default=DEFAULT_W1_AGG)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="CPU verification of data, clip_meta/manifest, W1 agg, and subgroup metrics without Qwen GPU inference")
    args = ap.parse_args()

    t0 = time.time()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tag = args.tag.strip() or args.target_name.lower()
    ds = load_dataset(OLD_SUBSET, NEW_SUBSET, OLD_RAW, NEW_RAW, allow_missing_new=False)
    run_specs = resolve_target_runs(args.target_root, args.run_prefix, seeds)
    asset_targets = load_asset_bank_targets(args.asset_manifest)
    w1_base = load_w1_r0_r3_agreement(args.w1_aggregate)

    print(f"[P0-3a] target={args.target_name} seeds={seeds} clips={ds.n_clips} subjects={len(ds.persons)}", flush=True)
    print(f"[P0-3a] loaded {len(asset_targets)} assets from {args.asset_manifest}", flush=True)

    # Verify clip_meta + compute per-clip det_AP, pose_AP, body_fg on CPU
    clip_assets = {}
    for spec in run_specs:
        s = spec["seed"]
        for ci in range(ds.n_clips):
            clip = ds.clip_names[ci]
            rdir = spec["old"] if ci < 30 else spec["new"]
            mp = os.path.join(rdir, "clip_meta", f"{clip}.json")
            if not os.path.exists(mp):
                raise FileNotFoundError(f"Missing clip_meta: {mp}")
            cm = json.load(open(mp, encoding="utf-8"))
            aid = cm["asset_id"]
            if aid not in asset_targets:
                raise KeyError(f"asset_id {aid} not found in {args.asset_manifest}")
            clip_assets[(s, ci)] = {"asset_id": aid, **asset_targets[aid]}

    print("[P0-3a] Computing per-clip det_AP, pose_AP, body_fg privacy...", flush=True)
    pc_metrics = compute_per_clip_metrics(ds, run_specs)
    print(f"[P0-3a] Per-clip overall means: {pc_metrics['overall_means']}", flush=True)

    if args.dry_run:
        # Synthetic smoke test of agreement, compliance, bootstrap, and fairness logic on CPU
        rng = np.random.default_rng(123)
        orig_maj = {
            ci: {
                "gender_presentation": ["masculine", "feminine"][ci % 2],
                "skin_tone": ["light", "medium", "dark"][ci % 3],
                "top_color": COLORS[ci % len(COLORS)],
                "bottom_color": COLORS[(ci + 3) % len(COLORS)],
            }
            for ci in range(ds.n_clips)
        }
        sf = compute_subgroup_fairness(orig_maj, pc_metrics, ds.n_clips)
        print("[DRY-RUN OK] Subgroup gender counts:",
              {k: v["n_clips"] for k, v in sf["gender_presentation"]["groups"].items()})
        print("[DRY-RUN OK] Subgroup skin counts:",
              {k: v["n_clips"] for k, v in sf["skin_tone"]["groups"].items()})
        print("[DRY-RUN OK] Gender det_AP gap:", sf["gender_presentation"]["max_gap"]["det_AP"],
              "| Skin pose_AP gap:", sf["skin_tone"]["max_gap"]["pose_AP"])
        print("[DRY-RUN OK] W1 R0/R3 loaded:", {k: {a: v["agreement_comparable"] for a, v in d.items()} for k, d in w1_base.items()})
        print(f"[DRY-RUN OK] Completed CPU verification in {time.time()-t0:.1f}s")
        return

    os.makedirs(args.out, exist_ok=True)
    model_bundle = None
    orig_per_img, orig_sha, n_orig_desc, orig_cache_hit, model_bundle = run_or_load_orig(
        ds, args.orig_cache, args.margin, args.limit, args.device, model_bundle
    )
    orig_majority = compute_majority_by_clip(orig_per_img, ds.n_clips)

    gen_majority_by_seed = {}
    all_descriptors = [f"orig_sha|{orig_sha}"]
    all_skipped = []
    for spec in run_specs:
        s = spec["seed"]
        per_img, descs, skipped, model_bundle = label_generated_seed(
            ds, spec, args.margin, args.limit, args.device, model_bundle
        )
        gen_majority_by_seed[s] = compute_majority_by_clip(per_img, ds.n_clips)
        all_descriptors.extend(descs)
        all_skipped.extend(skipped)

    # 1. Population distributions
    population = {}
    orig_cnt = {a: Counter() for a in ATTRS}
    for ci, lab in orig_majority.items():
        for a in ATTRS:
            orig_cnt[a][lab[a]] += 1
    population["original"] = {a: compact_dist(c) for a, c in orig_cnt.items()}

    pooled_cnt = {a: Counter() for a in ATTRS}
    for s in seeds:
        scnt = {a: Counter() for a in ATTRS}
        for ci, lab in gen_majority_by_seed[s].items():
            for a in ATTRS:
                scnt[a][lab[a]] += 1
                pooled_cnt[a][lab[a]] += 1
        population[f"{args.target_name}_s{s}"] = {a: compact_dist(c) for a, c in scnt.items()}
    population[f"{args.target_name}_3seed_pooled"] = {a: compact_dist(c) for a, c in pooled_cnt.items()}

    # 2. Original-vs-Generated residual agreement
    agree_by_seed = {}
    pooled_agree = {}
    for s in seeds:
        s_out = {}
        gm = gen_majority_by_seed[s]
        for a in ATTRS:
            pairs = [(gm[ci][a], orig_majority[ci][a], ds.subjects[ci])
                     for ci in gm if ci in orig_majority]
            comp = [(x, y, p) for x, y, p in pairs if x not in ("mixed", "unclear") and y not in ("mixed", "unclear")]
            items = [{"subject": p, "match": int(x == y)} for x, y, p in comp]
            boot = cluster_boot_rate(items, ds.persons, n_boot=args.n_boot, seed=0)
            s_out[a] = {
                "n_all": len(pairs),
                "agreement_all": round(sum(x == y for x, y, _ in pairs) / len(pairs), 4) if pairs else None,
                **boot,
            }
        agree_by_seed[f"s{s}"] = s_out

    for a in ATTRS:
        all_pairs = []
        comp_items = []
        for s in seeds:
            gm = gen_majority_by_seed[s]
            for ci in gm:
                if ci not in orig_majority:
                    continue
                x, y, p = gm[ci][a], orig_majority[ci][a], ds.subjects[ci]
                all_pairs.append(int(x == y))
                if x not in ("mixed", "unclear") and y not in ("mixed", "unclear"):
                    comp_items.append({"subject": p, "match": int(x == y)})
        boot = cluster_boot_rate(comp_items, ds.persons, n_boot=args.n_boot, seed=0)
        pooled_agree[a] = {
            "n_all": len(all_pairs),
            "agreement_all": round(float(np.mean(all_pairs)), 4) if all_pairs else None,
            **boot,
        }

    # 3. Asset compliance
    comp_attrs = ("gender_presentation", "top_color", "bottom_color")
    comp_all, comp_comparable, comp_in_palette = {}, {}, {}
    comp_by_seed = {f"s{s}": {} for s in seeds}
    confusion_pairs = {}
    by_target_color = {}

    for a in comp_attrs:
        items_all, items_cmp, items_pal = [], [], []
        conf = Counter()
        color_stats = defaultdict(lambda: [0, 0])
        for s in seeds:
            gm = gen_majority_by_seed[s]
            s_items = []
            for ci, lab in gm.items():
                tgt = clip_assets[(s, ci)][a]
                qwen = lab[a]
                subj = ds.subjects[ci]
                m_int = int(qwen == tgt)
                rec = {"subject": subj, "match": m_int, "target": tgt, "qwen": qwen}
                items_all.append(rec)
                s_items.append(rec)
                if qwen not in ("mixed", "pattern", "unclear") and tgt not in ("mixed", "unclear"):
                    items_cmp.append(rec)
                if tgt in COLORS:
                    items_pal.append(rec)
                color_stats[tgt][0] += m_int
                color_stats[tgt][1] += 1
                if not m_int:
                    conf[(tgt, qwen)] += 1
            comp_by_seed[f"s{s}"][a] = cluster_boot_rate(s_items, ds.persons, n_boot=args.n_boot, seed=0)

        comp_all[a] = cluster_boot_rate(items_all, ds.persons, n_boot=args.n_boot, seed=0)
        comp_comparable[a] = cluster_boot_rate(items_cmp, ds.persons, n_boot=args.n_boot, seed=0)
        if a != "gender_presentation":
            comp_in_palette[a] = cluster_boot_rate(items_pal, ds.persons, n_boot=args.n_boot, seed=0)
        confusion_pairs[a] = [{"target": k[0], "qwen": k[1], "n": int(v)} for k, v in conf.most_common(15)]
        by_target_color[a] = {
            k: {"n": v[1], "match": v[0], "rate": round(v[0] / v[1], 4)}
            for k, v in sorted(color_stats.items(), key=lambda kv: -kv[1][1])
        }

    compliance_block = {
        "all": comp_all,
        "comparable": comp_comparable,
        "in_11colors_only": comp_in_palette,
        "by_seed": comp_by_seed,
        "by_target_value": by_target_color,
        "confusion_pairs": confusion_pairs,
        "random_levels": {
            "gender_presentation": 0.5,
            "top_color": round(1.0 / len(COLORS), 4),
            "bottom_color": round(1.0 / len(COLORS), 4),
        },
    }

    # 4. Subgroup fairness
    subgroup_fairness = compute_subgroup_fairness(orig_majority, pc_metrics, ds.n_clips)

    summary = {
        "target_name": args.target_name,
        "target_root": args.target_root,
        "run_prefix": args.run_prefix,
        "seeds": seeds,
        "frames": FRAMES,
        "margin": args.margin,
        "n_boot": args.n_boot,
        "orig_cache": args.orig_cache,
        "orig_cache_hit": orig_cache_hit,
        "model": f"{WEIGHTS}/qwen3-vl-8b-instruct",
        "elapsed_seconds": round(time.time() - t0, 1),
        "input_sha256": input_hash(all_descriptors),
        "n_inputs_hashed": len(all_descriptors),
        "skipped": all_skipped[:50],
        "population": population,
        "agreement_original_vs_generated": {
            "pooled_3seed": pooled_agree,
            "by_seed": agree_by_seed,
        },
        "w1_baseline_agreement": w1_base,
        "asset_compliance": compliance_block,
        "per_clip_overall_means": pc_metrics["overall_means"],
        "subgroup_fairness": subgroup_fairness,
        "note": "Generated per-clip/per-frame Qwen3-VL labels stayed in memory only and were discarded after aggregation.",
    }

    out_json = os.path.join(args.out, f"audit60_{tag}.json")
    out_md = os.path.join(args.out, f"audit60_{tag}.md")
    write_json(summary, out_json)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(format_markdown(summary))

    print(f"[P0-3a DONE] Saved -> {out_json} and {out_md} ({summary['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
