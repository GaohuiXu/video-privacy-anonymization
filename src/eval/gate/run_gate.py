"""W1 门禁 v2 主程序：只出数字与区间，不做通过/不通过判定。

用法（先 source src/setup_env.sh 或设 PYTHONPATH=src）：
  PYTHONPATH=src python -m eval.gate.run_gate --config <gate_config.json> \
      --out $RUNS_DIR/bench/w1/gate/out/run_name \
      --n-boot 10000
  PYTHONPATH=src python -m eval.gate.run_gate --config <gate_config.json> --check-inputs
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from eval.gate.common import CHANNELS, TASKS, load_dataset, load_json, write_json
from eval.gate.identity import per_clip_identity, random_levels
from eval.gate.stats import holm, one_sided, paired_cluster_bootstrap
from eval.gate.utility import utility

DEFAULT_THRESHOLDS = {"privacy_delta": 0.02, "pose_margin": -0.02, "det_margin": -0.01, "kd_margin": 0.03}


def _fmt(x):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.4f}"


def check_inputs(cfg):
    """只检查输入是否齐，不读特征、不占卡。"""
    import numpy as np
    report = []
    old = cfg.get("old_subset")
    new = cfg.get("new_subset")
    report.append(("旧 30 段子集", old, bool(old and os.path.exists(old))))
    report.append(("新 30 段子集", new, bool(new and os.path.exists(new))) if new else
                  ("新 30 段子集", "（本配置不需要）", True))
    for k in ("old_raw", "new_raw"):
        p = cfg.get(k)
        if p:
            report.append((k, p, all(os.path.exists(f"{p}/{c}.npz") for c in CHANNELS)))
    try:
        ds = load_dataset(cfg.get("old_subset"), cfg.get("new_subset"), cfg.get("old_raw"),
                          cfg.get("new_raw"), allow_missing_new=not cfg.get("require_new", False))
    except Exception as e:
        report.append(("子集/原始特征加载", str(e), False))
        return report
    for recipe, seeds in cfg.get("recipes", {}).items():
        for spec in seeds:
            cover = set()
            for d in ds.run_dirs({"old": spec["old"], "new": spec.get("new")}):
                ap = f"{d}/emb/ann_ids.npy"
                if not os.path.exists(ap):
                    report.append((f"{recipe} seed {spec['seed']} ann_ids", ap, False))
                    continue
                for a in np.load(ap):
                    cover.add(ds.ann_info[int(a)][0])
            ok = set(range(ds.n_clips)) <= cover
            report.append((f"{recipe} seed {spec['seed']} 段覆盖",
                           f"{len(cover)}/{ds.n_clips} 段", ok))
            for k in ("old", "new"):
                p = spec.get(k)
                if p:
                    report.append((f"{recipe} seed {spec['seed']} {k} 特征",
                                   p, os.path.exists(f"{p}/emb/body_fg.npy")))
    for k, label in (("appearance_map", "外观抽样表"),):
        p = cfg.get(k)
        if p:
            report.append((label, p, os.path.exists(p)))
    return report

def _identity_block(ds, cfg, n_boot, seed):
    run_specs = cfg["recipes"]
    res = per_clip_identity(ds, run_specs, channels=CHANNELS, tasks=TASKS)
    th = {**DEFAULT_THRESHOLDS, **cfg.get("thresholds", {})}
    r0 = "R0"
    rows = []
    privacy_p = {}
    for recipe in run_specs:
        for ch in CHANNELS:
            for task in TASKS:
                a = res["per_clip"][recipe][(ch, task)]
                b = res["per_clip"][r0][(ch, task)]
                for metric in ("auc", "top1"):
                    point_a = float(np.nanmean(a[metric]))
                    point_b = float(np.nanmean(b[metric]))
                    delta, diffs = paired_cluster_bootstrap(a[metric], b[metric], ds.subjects,
                                                            n_boot=n_boot, seed=seed)
                    rec = {"recipe": recipe, "channel": ch, "task": task, "metric": metric,
                           "point": point_a, "r0_point": point_b, "delta": delta,
                           "ci_low_95": float(np.nanquantile(diffs, 0.05)),
                           "ci_high_95": float(np.nanquantile(diffs, 0.95)),
                           "n_boot": n_boot,
                           "seed_mean": float(np.mean([res["per_seed"][recipe][s["seed"]][(ch, task)][metric]
                                                       for s in run_specs[recipe]]))}
                    if recipe != "R0" and ch == "body_fg" and task in ("same", "cross_gen") and metric == "auc":
                        rec.update(one_sided(diffs, th["privacy_delta"], "upper"))
                        privacy_p[(recipe, task)] = rec["p_vs_threshold"]
                    rows.append(rec)
    # Holm：同一种隐私指标内、对 4 个配方做校正（两项各自一个家族）
    for task in ("same", "cross_gen"):
        fam = {r: privacy_p[(r, task)] for r in run_specs if (r, task) in privacy_p}
        adj = holm(fam)
        for r, p in adj.items():
            for rec in rows:
                if (rec["recipe"] == r and rec["channel"] == "body_fg"
                        and rec["task"] == task and rec["metric"] == "auc"):
                    rec["holm_p"] = p
    return {"rows": rows, "per_seed": res["per_seed"], "n_clips": ds.n_clips,
            "persons": ds.persons, "random_levels": random_levels(ds)}


def _utility_block(ds, cfg, n_boot, seed):
    res = utility(ds, cfg["recipes"])
    th = {**DEFAULT_THRESHOLDS, **cfg.get("thresholds", {})}
    rows = []
    key_map = {"det_AP": ("det_margin", "lower"), "pose_AP": ("pose_margin", "lower"),
               "kd_dino": ("kd_margin", "upper")}
    for recipe in cfg["recipes"]:
        for metric, (margin_key, side) in key_map.items():
            a = res["per_person"][recipe][metric]
            b = res["per_person"]["R0"][metric]
            delta, diffs = paired_cluster_bootstrap(a, b, ds.persons, n_boot=n_boot, seed=seed)
            rec = {"recipe": recipe, "metric": metric,
                   "point": res["metrics_json"][recipe][metric],
                   "r0_point": res["metrics_json"]["R0"][metric],
                   "delta_metrics_json": res["metrics_json"][recipe][metric] - res["metrics_json"]["R0"][metric],
                   "delta_per_person": delta,
                   "ci_low_95": float(np.nanquantile(diffs, 0.05)),
                   "ci_high_95": float(np.nanquantile(diffs, 0.95)),
                   "n_boot": n_boot, "side": side}
            rec.update(one_sided(diffs, th[margin_key], side))
            rows.append(rec)
    return {"rows": rows, "per_person": {r: {k: v.tolist() for k, v in d.items()}
                                         for r, d in res["per_person"].items()},
            "metrics_json": res["metrics_json"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--skip-utility", action="store_true")
    args = ap.parse_args()

    cfg = load_json(args.config)
    if args.check_inputs:
        print(f"配置：{args.config}")
        for name, path, ok in check_inputs(cfg):
            print(f"[{'OK ' if ok else '缺 '}] {name}: {path}")
        return

    t0 = time.time()
    ds = load_dataset(cfg.get("old_subset"), cfg.get("new_subset"), cfg.get("old_raw"), cfg.get("new_raw"),
                      allow_missing_new=not cfg.get("require_new", False))
    os.makedirs(args.out, exist_ok=True)
    if ds.has_new:
        ds.write_combined_subset(f"{args.out}/combined_subset.json")
    else:
        print("警告：只加载了旧 30 段（新 30 段未就绪）；所有数字是 30 段口径，随机水平 1/30、2/29。")

    ident = _identity_block(ds, cfg, args.n_boot, args.seed)
    util = None if args.skip_utility else _utility_block(ds, cfg, args.n_boot, args.seed)

    out = {"config": cfg, "n_clips": ds.n_clips, "persons": ds.persons,
           "has_new": ds.has_new, "n_boot": args.n_boot, "seed": args.seed,
           "random_levels": ident["random_levels"], "identity": ident["rows"],
           "utility": None if util is None else util["rows"],
           "metrics_json": None if util is None else util["metrics_json"],
           "per_seed": {r: {str(seed): {f"{ch}|{task}": val for (ch, task), val in d.items()}
                            for seed, d in sd.items()} for r, sd in ident["per_seed"].items()},
           "elapsed_seconds": round(time.time() - t0, 1)}
    write_json(out, f"{args.out}/gate_summary.json")

    fields = ["recipe", "channel", "task", "metric", "point", "r0_point", "delta",
              "ci_low_95", "ci_high_95", "p_vs_threshold", "holm_p", "n_boot"]
    with open(f"{args.out}/gate_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in ident["rows"]:
            w.writerow({k: rec.get(k, "") for k in fields})
    if util:
        ufields = ["recipe", "metric", "point", "r0_point", "delta_metrics_json",
                   "delta_per_person", "ci_low_95", "ci_high_95", "p_vs_threshold", "n_boot"]
        with open(f"{args.out}/gate_utility.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ufields)
            w.writeheader()
            for rec in util["rows"]:
                w.writerow({k: rec.get(k, "") for k in ufields})

    print(f"完成：{ds.n_clips} 段 / {len(ds.persons)} 人；{args.n_boot} 次聚类 bootstrap；"
          f"{time.time() - t0:.0f} 秒")
    print("主指标（body_fg）：")
    for rec in ident["rows"]:
        if rec["channel"] == "body_fg" and rec["task"] in ("same", "cross_gen"):
            print(f"  {rec['recipe']} {rec['task']:9s} {rec['metric']:4s} "
                  f"point={rec['point']:.4f} delta={_fmt(rec['delta'])} "
                  f"[{_fmt(rec['ci_low_95'])}, {_fmt(rec['ci_high_95'])}] p={rec.get('p_vs_threshold', float('nan')):.3f}")
    if util:
        print("效用/真实感：")
        for rec in util["rows"]:
            print(f"  {rec['recipe']} {rec['metric']:8s} point={rec['point']:.4f} "
                  f"delta={_fmt(rec['delta_per_person'])} [{_fmt(rec['ci_low_95'])}, {_fmt(rec['ci_high_95'])}]")


if __name__ == "__main__":
    main()
