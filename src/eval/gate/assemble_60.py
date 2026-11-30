"""把旧 30 段（0–29）与新 30 段（30–59）拼成 60 段子集，并做结构自检。

自检项（不依赖 W2 的 60 段嵌入，只依赖两份清单）：
  1. 旧 30 段段序号 0–29，新 30 段 30–59；合计 60 段、20 人、每人 3 段。
  2. 旧图 id 0–29048、新图 id 30000–59048，互不重叠；每段 49 帧，图 id = 段序号 × 1000 + t（t=0..48）。
  3. 旧标注 id 1–1618、新标注 id 30001–31552，互不重叠；每帧恰好 1 个 e0_target；每段 49 个目标帧。
  4. 所有标注的 image_id 都能在图里找到；所有目标标注的 id 唯一。
  5. 每一段都有且只有 49 张图；每个人恰好 3 段。

用法（先 source src/setup_env.sh 或设 PYTHONPATH=src）：
  PYTHONPATH=src python -m eval.gate.assemble_60 \
    --old-subset $RUNS_DIR/subsets/charades_e2r.json \
    --new-subset $RUNS_DIR/bench/w1_prep/subset_30_59.json \
    --out $RUNS_DIR/bench/w1/gate/out/subset_60.json \
    --report $RUNS_DIR/bench/w1/gate/out/assembly_report.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from eval.gate.common import combine_subsets, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-subset", required=True)
    ap.add_argument("--new-subset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    with open(args.old_subset, encoding="utf-8") as f:
        old = json.load(f)
    with open(args.new_subset, encoding="utf-8") as f:
        new = json.load(f)
    sub = combine_subsets(old, new)

    checks, errors = [], []

    def check(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            errors.append(f"{name}: {detail}")

    old_idx = sorted(c["index"] for c in old["clips"])
    new_idx = sorted(c["index"] for c in new["clips"])
    check("旧段序号 0–29", old_idx == list(range(30)), old_idx)
    check("新段序号 30–59", new_idx == list(range(30, 60)), new_idx)
    check("合计 60 段", len(sub["clips"]) == 60, len(sub["clips"]))

    subjects = [c["subject"] for c in sub["clips"]]
    n_per = Counter(subjects)
    check("20 人", len(n_per) == 20, len(n_per))
    check("每人 3 段", all(v == 3 for v in n_per.values()), dict(n_per))

    old_img = {im["id"] for im in old["images"]}
    new_img = {im["id"] for im in new["images"]}
    check("图 id 互不重叠", not (old_img & new_img), sorted(old_img & new_img)[:5])
    check("旧图 id 0–29048", min(old_img) == 0 and max(old_img) == 29048, [min(old_img), max(old_img)])
    check("新图 id 30000–59048", min(new_img) == 30000 and max(new_img) == 59048, [min(new_img), max(new_img)])
    check("合计 2,940 帧", len(sub["images"]) == 2940, len(sub["images"]))

    old_ann = {a["id"] for a in old["annotations"]}
    new_ann = {a["id"] for a in new["annotations"]}
    check("标注 id 互不重叠", not (old_ann & new_ann), sorted(old_ann & new_ann)[:5])
    check("旧标注 1–1618", min(old_ann) == 1 and max(old_ann) == 1618, [min(old_ann), max(old_ann)])
    check("新标注 30001–31552", min(new_ann) == 30001 and max(new_ann) == 31552, [min(new_ann), max(new_ann)])
    check("合计 3,170 标注", len(sub["annotations"]) == 3170, len(sub["annotations"]))

    img_ids = {im["id"] for im in sub["images"]}
    bad_ref = [a["id"] for a in sub["annotations"] if a["image_id"] not in img_ids]
    check("标注都指向存在的帧", not bad_ref, bad_ref[:5])
    check("标注 id 唯一", len({a["id"] for a in sub["annotations"]}) == len(sub["annotations"]),
          len(sub["annotations"]))

    t_of = {im["id"]: im["t"] for im in sub["images"]}
    frames_of = defaultdict(set)
    for im in sub["images"]:
        frames_of[im["id"] // 1000].add(t_of[im["id"]])
    bad_frames = {ci: sorted(v) for ci, v in frames_of.items() if ci not in range(60) or len(v) != 49}
    check("每段 49 帧", not bad_frames, list(bad_frames.items())[:3])

    target = Counter()
    for a in sub["annotations"]:
        if a.get("e0_target"):
            target[a["image_id"]] += 1
    check("每帧恰好 1 个目标人", all(v == 1 for v in target.values()) and len(target) == 2940,
          {"frames": len(target), "max": max(target.values()) if target else 0})
    target_per_clip = Counter(a["image_id"] // 1000 for a in sub["annotations"] if a.get("e0_target"))
    check("每段 49 个目标帧", all(target_per_clip[ci] == 49 for ci in range(60)),
          {ci: target_per_clip[ci] for ci in range(60) if target_per_clip[ci] != 49})

    # 旧段 0–29、新段 30–59 的 id 区间与段序号一致
    old_img_ok = all(im["id"] // 1000 < 30 for im in old["images"])
    new_img_ok = all(im["id"] // 1000 >= 30 for im in new["images"])
    check("旧图只落在段 0–29", old_img_ok, "")
    check("新图只落在段 30–59", new_img_ok, "")

    write_json(sub, args.out)
    report = {"old_subset": args.old_subset, "new_subset": args.new_subset, "out": args.out,
              "checks": checks, "n_checks": len(checks),
              "n_failed": len(errors), "errors": errors}
    write_json(report, args.report)
    print(f"拼装：{len(sub['clips'])} 段 / {len(n_per)} 人 / {len(sub['images'])} 帧 / "
          f"{len(sub['annotations'])} 标注；自检 {len(checks)} 项，失败 {len(errors)} 项")
    for c in checks:
        print(f"  [{'OK ' if c['ok'] else 'FAIL'}] {c['check']}: {c['detail']}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
