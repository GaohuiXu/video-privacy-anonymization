"""W2：单个 run 的固定指标（只出点估计：检测 AP、姿态 AP、KD-DINOv2；**不算 bootstrap、不做通过/不通过判定**）。

用法：
  python -u src/eval/score_run_metrics.py --run <run 名> --preds-root <run>/preds --out <run> [--subset <清单>]
                                          [--raw-run e2r_raw] [--no-npy]
输入（predict.py --data charades_e2r 的输出）：
  <preds-root>/<run>/{det.json, kpts.json, dino.npz, body_fg.npz, body_in.npz}
  <E2R>/preds/<raw-run>/dino.npz           原视频的 DINOv2 特征（KD 的参照，生产目录读，不复制）
输出（--out 下）：
  metrics.json / metrics.md                三个点估计 + 口径与段数
  emb/body_fg.npy、emb/body_in.npy、emb/dino.npy（OSNet / DINOv2 嵌入的 .npy 副本，W1 的门禁代码直接用）
  emb/ann_ids.npy                          这些行对应的标注 id（与原视频逐行对齐）

口径（与 evaluate_e2.py 相同，只是不出置信区间）：
  检测/姿态 AP：COCOeval，真值是子集标注（原视频上的提取结果），只算 person、面积档全部；
  KD：DINOv2 目标人框特征，与原视频同一批人比分布，每段每 4 帧取 1 帧，同一段的配对不计（metrics.kernel_distance）。
"""
import argparse
import json
import os
import shutil
import time

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import metrics as M
from pipeline.paths import E2R_DIR, SUBSET_E2R, load_json, preds_dir_prod

KD_EVERY = 4          # 与 evaluate_e2.py 相同：相邻帧几乎相同，每 4 帧取 1 帧


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run 名（= 预测目录名 = 图片目录名）")
    ap.add_argument("--preds-root", required=True, help="<preds-root>/<run>/ 下有 det.json 等")
    ap.add_argument("--out", required=True, help="指标与 .npy 写到这里（通常是 bench/w2/<run>/）")
    ap.add_argument("--subset", default=SUBSET_E2R, help="子集清单（真值来源，默认 E2R 的 30 段）")
    ap.add_argument("--raw-run", default="e2r_raw", help="原视频预测的方法名（生产目录里）")
    ap.add_argument("--raw-preds-root", default=None,
                    help="原视频预测所在的根目录（默认生产目录 E2R/preds）；扩展集的原视频预测在 bench/w1_prep/preds_orig")
    ap.add_argument("--no-npy", action="store_true", help="不导出 .npy 副本（只出指标）")
    args = ap.parse_args()

    m = args.run
    pdir = f"{args.preds_root}/{m}"
    out = args.out
    os.makedirs(out, exist_ok=True)
    subset = load_json(args.subset)
    t_of = {im["id"]: im["t"] for im in subset["images"]}
    # ann_id → (段序号, 帧号)；dino.npz 的 ann_ids 是标注 id（与 evaluate_e2.load_context 同口径）
    ann_info = {a["id"]: (a["image_id"] // 1000, t_of[a["image_id"]])
                for a in subset["annotations"] if a["e0_target"]}
    n_clips = len(subset["clips"])
    res = {"run": m, "subset": args.subset, "n_clips": n_clips, "n_images": len(subset["images"]),
           "method": "w2_metrics.py（点估计，无 bootstrap、无判定）", "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    t0 = time.time()
    # 1. 检测 AP、姿态 AP（真值 = 原视频上的提取结果，与 evaluate_e2 一致）
    for key, fname, iou_type in [("det_AP", "det.json", "bbox"), ("pose_AP", "kpts.json", "keypoints")]:
        E = M.coco_eval(args.subset, f"{pdir}/{fname}", iou_type)
        res[key] = float(E.stats[0])
        res[key + "_AP50"] = float(E.stats[1])
        res[key + "_AP75"] = float(E.stats[2])
        print(f"{key} = {res[key]:.4f}", flush=True)

    # 2. KD-DINOv2：与原视频同一批目标人比分布；行必须与原视频逐行对齐（evaluate_e2 里是 assert）
    dino = np.load(f"{pdir}/dino.npz")
    raw_dir = (f"{args.raw_preds_root}/{args.raw_run}" if args.raw_preds_root
               else preds_dir_prod(args.raw_run))
    raw = np.load(f"{raw_dir}/dino.npz")
    # 原视频预测可能覆盖更多段（如 30 段 vs 本 run 的 26 段）：按 ann_id 逐条对齐到本 run 的行序，
    # 不再要求两个文件逐行相同。完全相同时走快路径。
    if (dino["ann_ids"] == raw["ann_ids"]).all():
        raw_emb = raw["emb"]
    else:
        pos = {int(a): j for j, a in enumerate(raw["ann_ids"])}
        miss = [int(a) for a in dino["ann_ids"] if int(a) not in pos]
        assert not miss, f"原视频预测缺 {len(miss)} 条 DINOv2（例：{miss[:3]}）"
        raw_emb = raw["emb"][[pos[int(a)] for a in dino["ann_ids"]]]
    # 段序号不一定是 0..n-1（扩展集是 30–59），按清单里的实际段序号分组，不能 range(n_clips)
    clip_indices = [c["index"] for c in subset["clips"]]
    rows_of = {c: [] for c in clip_indices}
    for j, a in enumerate(dino["ann_ids"]):
        c, t = ann_info[int(a)]
        if t % KD_EVERY == 0:
            rows_of[c].append(j)
    idx = np.concatenate([rows_of[c] for c in clip_indices]).astype(int)
    groups = np.concatenate([[c] * len(rows_of[c]) for c in clip_indices])
    res["kd_dino"] = M.kernel_distance(dino["emb"][idx], raw_emb[idx], groups=groups)
    res["kd_n_pairs"] = int(len(idx))
    print(f"kd_dino = {res['kd_dino']:.4f}（{len(idx)} 行）", flush=True)

    # 3. 嵌入的 .npy 副本（OSNet 的 body_fg / body_in、DINOv2），行序与原视频一致
    if not args.no_npy:
        edir = f"{out}/emb"
        os.makedirs(edir, exist_ok=True)
        src = {"body_fg": "body_fg.npz", "body_in": "body_in.npz", "dino": "dino.npz"}
        for name, fname in src.items():
            path = f"{pdir}/{fname}"
            if not os.path.exists(path):
                res[f"missing_{name}"] = True
                continue
            d = np.load(path)
            np.save(f"{edir}/{name}.npy", d["emb"])
            np.save(f"{edir}/ann_ids.npy", d["ann_ids"])
            res[f"n_{name}"] = int(len(d["ann_ids"]))
        for fname in ("det.json", "kpts.json"):
            shutil.copyfile(f"{pdir}/{fname}", f"{out}/emb/{fname}")

    res["seconds"] = round(time.time() - t0, 1)
    with open(f"{out}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    md = ["| 项 | 值 |", "|---|---|"]
    for k in ("n_clips", "n_images", "det_AP", "pose_AP", "kd_dino", "kd_n_pairs", "seconds"):
        if k in res:
            v = res[k]
            md.append(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |")
    md += ["", "点估计，无 bootstrap、无通过/不通过判定；口径与 evaluate_e2.py 相同"
               "（检测/姿态 AP 对照原视频提取结果；KD 每段每 4 帧取 1 帧、同段配对不计）。", ""]
    with open(f"{out}/metrics.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("已写入", out, flush=True)


if __name__ == "__main__":
    main()
