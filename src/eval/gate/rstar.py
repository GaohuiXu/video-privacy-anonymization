"""R* 选择规则的代码实现（只读 gate_summary.json / 审计聚合，不重算指标）。

规则（方案 W2）：
  1. 候选必须同时满足：同源 AUC 与跨段·对生成 AUC 的“配方 − R0”单侧 95% 上界 < δ=0.02（4 配方 Holm，
     这里用 Holm 校正后的单侧 p < 0.05 等价判断）；姿态 AP 下界 > −0.02；检测 AP 下界 > −0.01；
     KD 上界 < 0.03；会话内一致率 ≥ 0.90；外观注入配方另加听话程度下界 > 1/11 且颜色标注器核验通过。
  2. 在候选里取最快一档（CFG 1 > CFG 2 = CFG 5）；同档外观注入与去外观都可用时取外观注入；
     仍平局按姿态 AP。
  3. 都不满足则 R* = R0。

本脚本在 n_clips != 60 时只打印排序表，不输出 selected（dry-run 不是选择）。
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from eval.gate.common import write_json


def _index(rows, key_fields):
    out = {}
    for r in rows:
        key = tuple(r[k] for k in key_fields)
        out[key] = r
    return out


def _get(rows, recipe, channel, task, metric):
    for r in rows:
        if (r["recipe"] == recipe and r["channel"] == channel and r["task"] == task
                and r["metric"] == metric):
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--audit", default="", help="audit aggregate.json（外观听话程度）")
    ap.add_argument("--color-check", default="", help="color_check.json（颜色标注器核验）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--delta", type=float, default=0.02)
    ap.add_argument("--pose-margin", type=float, default=-0.02)
    ap.add_argument("--det-margin", type=float, default=-0.01)
    ap.add_argument("--kd-margin", type=float, default=0.03)
    ap.add_argument("--within-min", type=float, default=0.90)
    args = ap.parse_args()

    with open(args.summary, encoding="utf-8") as f:
        summary = json.load(f)
    identity = summary["identity"]
    utility = summary.get("utility") or []
    n_clips = summary.get("n_clips")
    recipes = sorted({r["recipe"] for r in identity})
    utility_idx = _index(utility, ("recipe", "metric"))

    audit = {}
    if args.audit and os.path.exists(args.audit):
        with open(args.audit, encoding="utf-8") as f:
            audit = json.load(f)
    color = {}
    if args.color_check and os.path.exists(args.color_check):
        with open(args.color_check, encoding="utf-8") as f:
            color = json.load(f)

    speed = {"R0": 3, "R1": 2, "R2": 1, "R3": 2, "R4": 1}
    appearance = {"R3": True, "R4": True}
    rows = []
    for r in recipes:
        same = _get(identity, r, "body_fg", "same", "auc")
        cross = _get(identity, r, "body_fg", "cross_gen", "auc")
        within = _get(identity, r, "body_fg", "within", "auc")
        pose = utility_idx.get((r, "pose_AP"))
        det = utility_idx.get((r, "det_AP"))
        kd = utility_idx.get((r, "kd_dino"))

        same_holm = same.get("holm_p") if same else None
        cross_holm = cross.get("holm_p") if cross else None
        same_ok = None if same_holm is None else bool(same_holm < 0.05 and same["ci_high_95"] < args.delta)
        cross_ok = None if cross_holm is None else bool(cross_holm < 0.05 and cross["ci_high_95"] < args.delta)
        pose_ok = None if not pose else bool(pose["lower_95"] > args.pose_margin)
        det_ok = None if not det else bool(det["lower_95"] > args.det_margin)
        kd_ok = None if not kd else bool(kd["upper_95"] < args.kd_margin)
        within_ok = None if not within else bool(within["point"] >= args.within_min)

        if r not in appearance:
            app_ok = True
        else:
            # 外观注入：取该配方所有 seed 的听话程度下界的最小值；人工核验要求 color_check 通过
            lows = [v.get("lower_95") for k, v in (audit.get("appearance_compliance") or {}).items()
                    if k.startswith(r + "_") and v.get("lower_95") is not None]
            if not lows:
                app_ok = None
            else:
                app_ok = bool(min(lows) > 1 / 11)
            if color:
                if color.get("status") != "ok":
                    app_ok = None if app_ok is None else False
                elif not color.get("adopt_color_labels", False):
                    # 两个口径都 < 0.8：颜色标注不采用，外观注入配方不能进门禁（R* 只在 R0/R1/R2 里选）
                    app_ok = False

        checks = [same_ok, cross_ok, pose_ok, det_ok, kd_ok, within_ok, app_ok]
        eligible = None if any(c is None for c in checks) else all(checks)
        privacy_excess = max((same["ci_high_95"] - args.delta) if same else 0,
                             (cross["ci_high_95"] - args.delta) if cross else 0)
        pose_delta = (pose["point"] - pose["r0_point"]) if pose else None
        rows.append({
            "recipe": r, "speed_tier": speed.get(r, 99), "appearance": bool(appearance.get(r, False)),
            "same_auc": same["point"] if same else None, "same_delta": same["delta"] if same else None,
            "same_upper": same["ci_high_95"] if same else None, "same_holm_p": same_holm,
            "cross_auc": cross["point"] if cross else None, "cross_delta": cross["delta"] if cross else None,
            "cross_upper": cross["ci_high_95"] if cross else None, "cross_holm_p": cross_holm,
            "within": within["point"] if within else None,
            "pose_AP": pose["point"] if pose else None, "pose_delta": pose_delta,
            "pose_lower": pose["lower_95"] if pose else None,
            "det_AP": det["point"] if det else None, "det_lower": det["lower_95"] if det else None,
            "kd": kd["point"] if kd else None, "kd_upper": kd["upper_95"] if kd else None,
            "meets_privacy_same": same_ok, "meets_privacy_cross": cross_ok,
            "meets_pose": pose_ok, "meets_det": det_ok, "meets_kd": kd_ok,
            "meets_within": within_ok, "meets_appearance": app_ok, "eligible": eligible,
            "privacy_excess": privacy_excess,
        })

    def sort_key(x):
        return (0 if x["eligible"] else 1, x["speed_tier"], 0 if x["appearance"] else 1,
                -(x["pose_delta"] if x["pose_delta"] is not None else -9), x["privacy_excess"])
    rows.sort(key=sort_key)

    # 官方规则是“候选里取最快”；这里只给排序，不替人拍板。60 段才给 selected。
    candidate = next((x for x in rows if x["recipe"] != "R0" and x["eligible"]), None)
    selected = None
    if n_clips == 60:
        selected = "R0" if candidate is None else candidate["recipe"]
    result = {"summary": args.summary, "n_clips": n_clips,
              "thresholds": {"delta": args.delta, "pose_margin": args.pose_margin,
                             "det_margin": args.det_margin, "kd_margin": args.kd_margin,
                             "within_min": args.within_min},
              "ranking": rows, "selected": selected,
              "note": ("30 段 dry-run：只验证排序代码，selected 留空" if n_clips != 60 else
                       "60 段：selected 按预先登记的规则给出；明细见 ranking")}
    os.makedirs(args.out, exist_ok=True)
    write_json(result, f"{args.out}/rstar.json")
    fields = ["recipe", "speed_tier", "appearance", "same_auc", "same_delta", "same_upper", "same_holm_p",
              "cross_auc", "cross_delta", "cross_upper", "cross_holm_p", "within", "pose_AP", "pose_delta",
              "pose_lower", "det_AP", "det_lower", "kd", "kd_upper", "meets_privacy_same",
              "meets_privacy_cross", "meets_pose", "meets_det", "meets_kd", "meets_within",
              "meets_appearance", "eligible"]
    with open(f"{args.out}/rstar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})
    print(f"R* 排序（n_clips={n_clips}，selected={selected}）：")
    for r in rows:
        print(f"  {r['recipe']}: eligible={r['eligible']} speed={r['speed_tier']} "
              f"appearance={r['appearance']} same_upper={r['same_upper']} cross_upper={r['cross_upper']} "
              f"pose_delta={r['pose_delta']} kd_upper={r['kd_upper']} within={r['within']}")
    if n_clips != 60:
        print("  说明：这不是 60 段选择，selected 留空。")


if __name__ == "__main__":
    main()
