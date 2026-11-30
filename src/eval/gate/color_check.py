"""颜色标注器核验：Qwen3-VL-8B vs 本人人工标注的上衣颜色（bench/annot_color）。

用途：R3/R4 进门要求“标注器核验通过”（Qwen 上衣颜色 vs 人工一致率 ≥ 0.8）。本脚本只标 30 张
原片裁剪（c01..c30），不跑人群审计；落盘聚合值、30 行对照表与输入哈希。

两个口径：
  strict   top_color 完全相同（都先归一化；pattern 与具体颜色算不同）
  relaxed  strict 之外，pattern 与具体颜色互不算错；navy 与 black 互不算错
阈值：max(strict, relaxed) ≥ 0.8 才采用颜色标注；两个都不到 0.8 就写“不采用”。

labels.csv 还没填时：不加载模型，直接写 status=pending 并退出 0。
用法（先 source src/setup_env.sh 或设 PYTHONPATH=src）：
  PYTHONPATH=src python -m eval.gate.color_check --out $RUNS_DIR/bench/w1/gate/out/color_check [--device cpu]
"""
import argparse
import csv
import hashlib
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from eval.gate.audit_population import label_one, load_model, norm_label
from eval.gate.common import write_json

from pipeline.paths import BENCH_DIR as BENCH
COLORS = {"red", "orange", "yellow", "green", "light blue", "purple", "pink",
          "black", "white", "gray", "navy"}


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def strict_match(h, q):
    return h == q


def relaxed_match(h, q):
    if strict_match(h, q):
        return True
    if {h, q} == {"navy", "black"}:
        return True
    if h == "pattern" and q in COLORS:
        return True
    if q == "pattern" and h in COLORS:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=f"{BENCH}/annot_color/labels.csv")
    ap.add_argument("--crops", default=f"{BENCH}/annot_color/crops")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=0.8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if not os.path.exists(args.labels):
        write_json({"status": "pending", "reason": f"缺 {args.labels}"}, f"{args.out}/color_check.json")
        print(f"pending：缺 {args.labels}")
        return
    with open(args.labels, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    filled = [r for r in rows if (r.get("top_color") or "").strip()]
    if not filled:
        write_json({"status": "pending", "reason": "labels.csv 的 top_color 全为空",
                    "n_rows": len(rows), "threshold": args.threshold},
                   f"{args.out}/color_check.json")
        print(f"pending：labels.csv 还没有填（{len(rows)} 行）")
        return

    from PIL import Image
    model, processor, torch = load_model(args.device)
    details, strict_n, relaxed_n = [], 0, 0
    for r in filled:
        cid = r["crop_id"]
        path = os.path.join(args.crops, cid + ".jpg")
        if not os.path.exists(path):
            continue
        with Image.open(path) as im:
            lab, _ = label_one(model, processor, torch, im.convert("RGB"))
        human = norm_label("color", r["top_color"].strip())
        qwen = lab["top_color"]
        sm = strict_match(human, qwen)
        rm = relaxed_match(human, qwen)
        strict_n += int(sm)
        relaxed_n += int(rm)
        details.append({"crop_id": cid, "human": human, "qwen": qwen,
                        "strict_match": int(sm), "relaxed_match": int(rm)})

    n = len(details)
    strict = round(strict_n / n, 4) if n else None
    relaxed = round(relaxed_n / n, 4) if n else None
    adopt = bool(n and max(strict, relaxed) >= args.threshold)
    conf = Counter((d["human"], d["qwen"]) for d in details if not d["relaxed_match"])
    result = {
        "status": "ok" if n else "pending",
        "n": n, "strict_match": strict_n, "strict_agreement": strict,
        "relaxed_match": relaxed_n, "relaxed_agreement": relaxed,
        "threshold": args.threshold, "adopt_color_labels": adopt,
        "decision": ("采用颜色标注" if adopt else "不采用颜色标注（两个口径都 < 阈值）"),
        "confusion_pairs": [{"human": k[0], "qwen": k[1], "n": v} for k, v in conf.most_common()],
        "rows": details,
        "model": "Qwen3-VL-8B-Instruct",
        "labels_file": args.labels,
        "input_sha256": hashlib.sha256(
            "\n".join(f"{d['crop_id']}|{d['human']}|{file_sha256(os.path.join(args.crops, d['crop_id'] + '.jpg'))}"
                      for d in details).encode()).hexdigest(),
        "note": "Qwen 标的是旧 30 段原片裁剪（帧 24），不是生成图；不要混进 450 张人群审计的生成分布。",
    }
    write_json(result, f"{args.out}/color_check.json")
    with open(f"{args.out}/color_check.md", "w", encoding="utf-8") as f:
        f.write("# 颜色标注器核验（Qwen3-VL vs 人工）\n\n")
        f.write(f"- n={n}；严格一致 {strict}（{strict_n}/{n}）；放宽一致 {relaxed}（{relaxed_n}/{n}）；"
                f"阈值 {args.threshold}\n")
        f.write(f"- 结论：{result['decision']}\n")
        f.write(f"- 输入哈希：`{result['input_sha256']}`\n")
        f.write("- 口径：严格 = top_color 完全相同；放宽 = 严格 + pattern 与具体颜色互不算错 + navy/black 互不算错。\n")
        f.write("- 这 30 张是旧 30 段原片裁剪（帧 24），不是生成图，不进 450 张生成人群统计。\n\n")
        f.write("| crop_id | 人工 | Qwen | 严格 | 放宽 |\n|---|---|---|---|---|\n")
        for d in details:
            f.write(f"| {d['crop_id']} | {d['human']} | {d['qwen']} | "
                    f"{'OK' if d['strict_match'] else 'X'} | {'OK' if d['relaxed_match'] else 'X'} |\n")
        if conf:
            f.write("\n## 放宽口径下的混淆对\n\n| 人工 | Qwen | 次数 |\n|---|---|---|\n")
            for (h, q), v in conf.most_common():
                f.write(f"| {h} | {q} | {v} |\n")

    print(f"完成：n={n}；严格 {strict}（{strict_n}/{n}）；放宽 {relaxed}（{relaxed_n}/{n}）；"
          f"阈值 {args.threshold} → {result['decision']}")
    for d in details:
        print(f"  {d['crop_id']} human={d['human']} qwen={d['qwen']} "
              f"strict={'OK' if d['strict_match'] else 'X'} relaxed={'OK' if d['relaxed_match'] else 'X'}")


if __name__ == "__main__":
    main()
