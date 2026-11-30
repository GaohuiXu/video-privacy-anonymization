"""人群审计 + 外观听话程度：Qwen3-VL-8B 在人体裁剪上标性别呈现、肤色 3 档、上衣/下装颜色。

- 每段取帧 0/24/48 的目标人裁剪（COCO 标注里的 e0_target 框，向外扩 10%）。
- 每段 3 帧取多数票；逐段标签只在内存里，聚合后即丢弃；落盘只有聚合值 + 输入哈希。
- 生成人群分布 vs 原片；原片与生成同段的属性一致率。
- 外观注入配方：注入上衣颜色 vs Qwen 标注的上衣颜色，段一致率；随机水平 1/11 = 0.0909。
- 人工核验：bench/annot_color/labels.csv 填好后算 Qwen 颜色一致率（阈值 0.8）；没填就标 pending。

用法（先 source src/setup_env.sh 或设 PYTHONPATH=src）：
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 PYTHONPATH=src python -m eval.gate.audit_population \
      --config <audit_config.json> --out $RUNS_DIR/bench/w1/gate/out/audit_run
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
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from eval.gate.common import WEIGHTS, load_dataset
from eval.gate.stats import one_sided

COLORS = ["red", "orange", "yellow", "green", "light blue", "purple", "pink",
          "black", "white", "gray", "navy"]
PROMPT = """You annotate one cropped image of a single person. Answer with compact JSON only, no markdown:
{"gender_presentation": "masculine|feminine|ambiguous",
 "skin_tone": "light|medium|dark",
 "top_color": "red|orange|yellow|green|light blue|purple|pink|black|white|gray|navy|other|unclear",
 "bottom_color": "red|orange|yellow|green|light blue|purple|pink|black|white|gray|navy|other|unclear"}
Use the outermost upper-body garment for top_color and the lower-body garment for bottom_color.
If a garment is striped/patterned, give its dominant color. If it is not visible, answer unclear.
Do not infer identity, ethnicity, or anything not visible. JSON only."""

GENDER_MAP = {"masculine": "masculine", "male": "masculine", "man": "masculine",
              "feminine": "feminine", "female": "feminine", "woman": "feminine",
              "ambiguous": "ambiguous", "androgynous": "ambiguous", "unclear": "unclear"}
SKIN_MAP = {"light": "light", "fair": "light", "medium": "medium", "tan": "medium",
            "dark": "dark", "deep": "dark", "brown": "dark", "unclear": "unclear"}
COLOR_MAP = {"lightblue": "light blue", "light-blue": "light blue", "blue": "light blue",
             "grey": "gray", "navyblue": "navy", "navy blue": "navy", "dark blue": "navy",
             "other": "other", "unclear": "unclear"}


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
        return {"gender_presentation": "unclear", "skin_tone": "unclear",
                "top_color": "unclear", "bottom_color": "unclear"}
    try:
        d = json.loads(m.group(0))
    except Exception:
        return {"gender_presentation": "unclear", "skin_tone": "unclear",
                "top_color": "unclear", "bottom_color": "unclear"}
    return {"gender_presentation": norm_label("gender", d.get("gender_presentation", "unclear")),
            "skin_tone": norm_label("skin", d.get("skin_tone", "unclear")),
            "top_color": norm_label("color", d.get("top_color", "unclear")),
            "bottom_color": norm_label("color", d.get("bottom_color", "unclear"))}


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
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()
    return model, processor, torch


def label_one(model, processor, torch, pil):
    messages = [{"role": "user",
                 "content": [{"type": "image", "image": pil}, {"type": "text", "text": PROMPT}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    answer = processor.batch_decode(trimmed, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)[0]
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
    return {k: {"n": int(v), "p": round(v / n, 4)} for k, v in sorted(counter.items(), key=lambda kv: -kv[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只标前 N 张（调试用）")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    frames = cfg.get("frames", [0, 24, 48])
    ds = load_dataset(cfg.get("old_subset"), cfg.get("new_subset"), cfg.get("old_raw"), cfg.get("new_raw"),
                      allow_missing_new=not cfg.get("require_new", False))
    os.makedirs(args.out, exist_ok=True)
    model, processor, torch = load_model(args.device)

    runs = cfg["runs"]
    labels = {r["name"]: {} for r in runs}          # (run, clip) -> {attr: majority}; only in memory
    per_image = {r["name"]: {} for r in runs}       # (run, clip, frame) -> label；人工核验用，随后丢弃
    descriptors, n_images, skipped = [], 0, []
    t0 = time.time()
    for r in runs:
        name, kind = r["name"], r["kind"]
        clips = r.get("clips") or list(range(ds.n_clips))
        for ci in clips:
            clip = ds.clip_names[ci]
            for t in frames:
                ann = ds.targets.get((ci, t))
                if ann is None:
                    skipped.append(f"{name}/{clip}/t{t}: 无目标人标注")
                    continue
                if r.get("images_dir"):
                    path = f"{r['images_dir']}/{clip}_{t:03d}.png"
                else:
                    path = ds.image_path(kind, r.get("run_dir"), clip, t)
                if not os.path.exists(path):
                    skipped.append(f"{name}/{clip}/t{t}: 缺图 {path}")
                    continue
                img = cv2.imread(path)
                if img is None:
                    skipped.append(f"{name}/{clip}/t{t}: 读图失败 {path}")
                    continue
                rgb = crop_person(img, ann["bbox"], args.margin)
                if rgb is None:
                    skipped.append(f"{name}/{clip}/t{t}: 裁剪为空")
                    continue
                from PIL import Image
                lab, raw = label_one(model, processor, torch, Image.fromarray(rgb))
                per_image[name][(ci, t)] = lab
                labels[name].setdefault(ci, {})[t] = lab
                descriptors.append(f"{name}|{ci}|{t}|{path}|{ann['bbox']}|{file_md5(path)}")
                n_images += 1
                if args.limit and n_images >= args.limit:
                    break
                elapsed = time.time() - t0
                print(f"{n_images} 张，{elapsed:.0f} 秒，{elapsed / n_images:.1f} s/张", flush=True)
            if args.limit and n_images >= args.limit:
                break
        if args.limit and n_images >= args.limit:
            break

    # 逐段多数票
    majority_labels = {}
    for name in labels:
        majority_labels[name] = {}
        for ci, by_t in labels[name].items():
            majority_labels[name][ci] = {
                attr: majority([by_t[t][attr] for t in by_t])
                for attr in ("gender_presentation", "skin_tone", "top_color", "bottom_color")}

    # 生成人群分布
    population = {}
    for name in majority_labels:
        cnt = {a: Counter() for a in ("gender_presentation", "skin_tone", "top_color", "bottom_color")}
        for ci, lab in majority_labels[name].items():
            for a in cnt:
                cnt[a][lab[a]] += 1
        population[name] = {a: compact_dist(c) for a, c in cnt.items()}

    # 原片 vs 生成：同段属性一致率
    orig = majority_labels.get("original", {})
    agreement = {}
    for name in majority_labels:
        if name == "original" or not orig:
            continue
        out = {}
        for a in ("gender_presentation", "skin_tone", "top_color", "bottom_color"):
            pairs = [(majority_labels[name][ci][a], orig[ci][a]) for ci in majority_labels[name] if ci in orig]
            comp = [(x, y) for x, y in pairs if x not in ("mixed", "unclear") and y not in ("mixed", "unclear")]
            out[a] = {"n_all": len(pairs), "n_comparable": len(comp),
                      "agreement_all": round(sum(x == y for x, y in pairs) / len(pairs), 4) if pairs else None,
                      "agreement_comparable": round(sum(x == y for x, y in comp) / len(comp), 4) if comp else None}
        agreement[name] = out

    # 外观听话程度
    compliance = {}
    amap_path = cfg.get("appearance_map")
    if amap_path and os.path.exists(amap_path):
        with open(amap_path, encoding="utf-8") as f:
            amap = json.load(f)
        for r in runs:
            if r["name"] not in cfg.get("injected_runs", []):
                continue
            seed = str(r.get("seed_offset", 0))
            per_clip = {}
            for ci in majority_labels[r["name"]]:
                q = majority_labels[r["name"]][ci]["top_color"]
                inj = amap.get("clips", {}).get(str(ci), {}).get(seed, {}).get("top_color")
                if inj is None:
                    continue
                per_clip[ci] = {"match": int(q == inj), "inj": inj, "qwen": q}
            if not per_clip:
                continue
            rate = float(np.mean([v["match"] for v in per_clip.values()]))
            # 按人聚类：每个人的 3 段平均，再重采样人
            person_rates = []
            for p in ds.persons:
                vals = [v["match"] for ci, v in per_clip.items() if ds.subjects[ci] == p]
                if vals:
                    person_rates.append(float(np.mean(vals)))
            rng = np.random.default_rng(0)
            boots = [float(np.mean(rng.choice(person_rates, len(person_rates), replace=True)))
                     for _ in range(args.n_boot)]
            by_color = {}
            for c in COLORS:
                vals = [v["match"] for v in per_clip.values() if v["inj"] == c]
                if vals:
                    by_color[c] = {"n": len(vals), "match": int(sum(vals)),
                                   "rate": round(float(np.mean(vals)), 4)}
            excluded = [v for v in per_clip.values() if v["qwen"] in ("pattern", "unclear")]
            kept = [v for v in per_clip.values() if v["qwen"] not in ("pattern", "unclear")]
            white = [v for v in per_clip.values() if v["inj"] != "white" and v["qwen"] == "white"]
            nonwhite = [v for v in per_clip.values() if v["inj"] != "white"]
            conf = Counter((v["inj"], v["qwen"]) for v in per_clip.values() if not v["match"])
            compliance[r["name"]] = {
                "seed_offset": r.get("seed_offset", 0), "n_clips": len(per_clip), "match_rate": round(rate, 4),
                "random_level": round(1 / len(COLORS), 4),
                "person_rates": {p: round(float(np.mean([v["match"] for ci, v in per_clip.items()
                                                        if ds.subjects[ci] == p])), 4)
                                 for p in ds.persons
                                 if any(ds.subjects[ci] == p for ci in per_clip)},
                "lower_95": round(float(np.quantile(boots, 0.05)), 4),
                "n_boot": args.n_boot,
                "by_color": by_color,
                "excluded_pattern_unclear": len(excluded),
                "n_excluding": len(kept),
                "match_rate_excluding": round(float(np.mean([v["match"] for v in kept])), 4) if kept else None,
                "white_confusion": {"n": len(white), "n_nonwhite": len(nonwhite),
                                    "rate": round(len(white) / len(nonwhite), 4) if nonwhite else None},
                "confusion_pairs": [{"inj": k[0], "qwen": k[1], "n": v} for k, v in conf.most_common()],
            }

    # 人工核验（labels.csv 填了才算）
    human = {"status": "pending", "note": "bench/annot_color/labels.csv 尚未填写"}
    hp, hm = cfg.get("human_labels"), cfg.get("human_mapping")
    if hp and os.path.exists(hp) and hm and os.path.exists(hm):
        import csv
        with open(hp, newline="", encoding="utf-8") as f:
            hrows = list(csv.DictReader(f))
        with open(hm, newline="", encoding="utf-8") as f:
            mapping = {r["crop_id"]: r for r in csv.DictReader(f)}
        filled = [r for r in hrows if (r.get("top_color") or "").strip()]
        if filled:
            match, n = 0, 0
            for r in filled:
                crop = mapping.get(r["crop_id"])
                if not crop:
                    continue
                ci = int(crop["clip"]) if str(crop["clip"]).isdigit() else ds.clip_names.index(crop["clip"])
                t = int(crop["frame"])
                lab = per_image.get("original", {}).get((ci, t), {}).get("top_color")
                if lab is None:
                    continue
                human_color = norm_label("color", r["top_color"].strip())
                match += int(lab == human_color)
                n += 1
            human = {"status": "ok" if n else "pending", "n": n,
                     "agreement": round(match / n, 4) if n else None,
                     "threshold": 0.8, "note": "Qwen 上衣颜色 vs 人工标注（原始帧 24 裁剪）"}

    aggregate = {
        "config": cfg, "n_images": n_images, "frames": frames, "margin": args.margin,
        "elapsed_seconds": round(time.time() - t0, 1),
        "seconds_per_image": round((time.time() - t0) / max(n_images, 1), 2),
        "model": f"{WEIGHTS}/qwen3-vl-8b-instruct",
        "input_sha256": input_hash(descriptors),
        "n_inputs_hashed": len(descriptors),
        "skipped": skipped[:50],
        "population": population,
        "agreement_original_vs_generated": agreement,
        "appearance_compliance": compliance,
        "human_color_agreement": human,
        "note": "逐段/逐帧标签只在内存与服务器进程里，聚合后即丢弃；本文件只含聚合值与输入哈希。",
    }
    with open(f"{args.out}/aggregate.json", "w", encoding="utf-8") as f:
        json.dump(aggregate, f, ensure_ascii=False, indent=2)

    lines = ["# 人群审计（Qwen3-VL-8B）", "",
             f"- 图像数：{n_images}；帧：{frames}；耗时：{aggregate['elapsed_seconds']} 秒"
             f"（{aggregate['seconds_per_image']:.1f} 秒/张，不含模型加载）",
             f"- 输入哈希（sha256）：`{aggregate['input_sha256']}`（{len(descriptors)} 条）",
             "- 逐段标签只留在内存，聚合后丢弃；未落盘。", ""]
    lines += ["## 生成人群分布（上衣颜色，前 5）", "", "| run | 上衣颜色 |", "|---|---|"]
    for name, pop in population.items():
        top = list(pop["top_color"].items())[:5]
        lines.append(f"| {name} | " + ", ".join(f"{k} {v['p']:.2f}" for k, v in top) + " |")
    lines += ["", "## 原片 vs 生成：同段属性一致率", "",
              "| run | 性别呈现 | 肤色 | 上衣颜色 | 下装颜色 |", "|---|---|---|---|---|"]
    def fmt_agree(v, n):
        return "—" if v is None else f"{v:.2f}（n={n}）"
    for name, a in agreement.items():
        lines.append(f"| {name} | " + " | ".join(
            fmt_agree(a[k]['agreement_comparable'], a[k]['n_comparable']) for k in
            ("gender_presentation", "skin_tone", "top_color", "bottom_color")) + " |")
    if compliance:
        lines += ["", "## 外观听话程度（注入上衣颜色 vs Qwen 标注）", "",
                  "| run | 段数 | 一致率 | 单侧 95% 下界 | 随机水平 |", "|---|---|---|---|---|"]
        for name, c in compliance.items():
            lines.append(f"| {name} | {c['n_clips']} | {c['match_rate']:.4f} | {c['lower_95']:.4f} | "
                         f"{c['random_level']:.4f} |")
    lines += ["", "## 颜色标注器人工核验", "", f"- 状态：{human['status']}；{human.get('note','')}"]
    if human.get("n"):
        lines.append(f"- Qwen vs 人工一致率：{human['agreement']:.4f}（n={human['n']}，阈值 {human['threshold']}）")
    with open(f"{args.out}/audit.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"完成：{n_images} 张，{aggregate['elapsed_seconds']} 秒 → {args.out}/aggregate.json")
    print(f"输入哈希 {aggregate['input_sha256'][:16]}…；跳过 {len(skipped)} 条")
    if compliance:
        for name, c in compliance.items():
            print(f"  {name}: 听话程度 {c['match_rate']:.4f}，下界 {c['lower_95']:.4f}，随机 {c['random_level']:.4f}")


if __name__ == "__main__":
    main()
