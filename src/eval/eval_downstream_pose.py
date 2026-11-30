"""Stage 3B Step 4a: 下游真实姿态估计端到端训练与评测 (yolo26n-pose, Fine-tune 25 ep + From-Scratch 45 ep)。

双阶段验证：
  1. build_datasets (可在 proto_v2 或 mtd 环境执行):
     构建 4 组与 day4_pose 严格对齐的训练集（13 帧/窗，复用 E4/train_meta 统一标签与完全相同的 30 窗验证集）：
       - v2_14b_250     : 严格 220 窗 train + 30 窗 val（与 proto_v1 / old_r0 / real_250 100% 苹果对苹果）
       - v2_14b_1145    : 全量 ~1,020+ 窗 train (30 训练受试者全部窗口) + 相同 30 窗 val（验证扩量红利）
       - v2_14b_1145_qc : 全量训练窗经 Post-Gen QC (det_ret>=0.80 & sharp>=120) 过滤 + 相同 30 窗 val
       - real_1145      : 同口径全量真实帧上界（与 v2_14b_1145 严格同窗对比）
  2. train_eval (在 mtd 环境 ultralytics 8.4 执行):
     完全复用 day5_train_eval_pose.py (25 ep, lr0=5e-4) 与 day5_from_scratch.py (45 ep, lr0=2e-3) 超参，
     在双测试集 e4_test_home (~1,020 真实家庭未见新人帧, yolo26x-pose 独立教师) 与 coco_val_gt (2,693 人工真值) 上评测！
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.paths import CHARADES_TEST_VIDEOS as CHARADES_TEST, E4_DIR, RUNS, YOLO26_DIR
E4_TRAIN_META = os.path.join(E4_DIR, "train_meta")
DAY4_ROOT = os.path.join(RUNS, "pose_datasets_ref")
DAY4_DS = f"{DAY4_ROOT}/datasets"
PLAN_250_PATH = f"{DAY4_ROOT}/windows_plan_250.json"
GEN_ROOT = os.path.join(RUNS, "downstream_e4_gen")
POSE_OUT = os.path.join(RUNS, "downstream_pose")
DS_OUT = f"{POSE_OUT}/datasets"
FT_RUNS = f"{POSE_OUT}/yolo26n_ft"
SC_RUNS = f"{POSE_OUT}/yolo26n_scratch"
BASE_N = os.path.join(YOLO26_DIR, "yolo26n-pose.pt")
SAMPLE_IDX = list(range(0, 49, 4))  # 13 frames/win, identical to day4_pose
ALL_VARIANTS = ["v2_14b_250", "v2_14b_1145", "v2_14b_1145_qc", "real_1145"]


def write_yaml(path: str, train_dir: str, val_dir: str):
    txt = (
        f"path: {os.path.dirname(os.path.dirname(train_dir))}\n"
        f"train: {train_dir}\n"
        f"val: {val_dir}\n"
        f"kpt_shape: [17, 3]\n"
        f"flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n"
        f"names:\n  0: person\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


def coco_kpts_from_meta(raw_kpts):
    # Match e2r_data.coco_keypoints: threshold 0.30
    arr = np.asarray(raw_kpts, np.float32).reshape(17, 3)
    out = []
    for x, y, c in arr:
        if c >= 0.30 and (x > 0 or y > 0):
            out.append((float(x), float(y), 2))
        else:
            out.append((0.0, 0.0, 0))
    return out


def people_to_yolo_lines(people, w, h):
    lines = []
    for p in people:
        bx, by, bw, bh = p["box"]
        x1 = max(0.0, min(float(w), float(bx)))
        y1 = max(0.0, min(float(h), float(by)))
        x2 = max(0.0, min(float(w), float(bx + bw)))
        y2 = max(0.0, min(float(h), float(by + bh)))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            continue
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        nw = (x2 - x1) / w
        nh = (y2 - y1) / h
        k_arr = coco_kpts_from_meta(p["kpts"])
        parts = [f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"]
        for kx, ky, kv in k_arr:
            if kv > 0:
                nx = max(0.0, min(1.0, kx / w))
                ny = max(0.0, min(1.0, ky / h))
                parts.append(f"{nx:.6f} {ny:.6f} 2")
            else:
                parts.append("0.000000 0.000000 0")
        lines.append(" ".join(parts))
    return lines


def read_window_frames(video_path: str, src_frames):
    cap = cv2.VideoCapture(video_path)
    want = set(src_frames)
    got = {}
    fi = 0
    max_f = max(src_frames)
    while fi <= max_f:
        ret, bgr = cap.read()
        if not ret:
            break
        if fi in want:
            got[fi] = bgr
        fi += 1
    cap.release()
    return [got[idx] for idx in src_frames]


def safe_symlink(src: str, dst: str):
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def build_datasets():
    os.makedirs(DS_OUT, exist_ok=True)
    plan250 = json.load(open(PLAN_250_PATH, encoding="utf-8"))
    plan1145 = json.load(open(f"{GEN_ROOT}/plan_1145.json", encoding="utf-8"))
    qc_path = f"{GEN_ROOT}/qc_manifest_1145.json"
    qc_map = {}
    if os.path.exists(qc_path):
        qc = json.load(open(qc_path, encoding="utf-8"))
        qc_map = {r["clip"]: bool(r["qc_pass"]) for r in qc["records"]}
        print(f"[Build Pose DS] Loaded QC manifest: {qc['n_pass']}/{qc['n_total']} PASS", flush=True)

    train250_clips = {it["clip"] for it in plan250["train"]}
    val250_clips = {it["clip"] for it in plan250["val"]}
    val_subjects = set(plan250["val_subjects"])

    # Prepare shared labels + real_frames dump for all 1,145 clips (13 frames each)
    lbl_root = os.path.join(DS_OUT, "labels_all")
    real_img_pool = os.path.join(DS_OUT, "real_frames_pool")
    os.makedirs(os.path.join(lbl_root, "train"), exist_ok=True)
    os.makedirs(os.path.join(lbl_root, "val"), exist_ok=True)
    os.makedirs(real_img_pool, exist_ok=True)

    for v in ALL_VARIANTS:
        for sp in ("train", "val"):
            os.makedirs(os.path.join(DS_OUT, v, "images", sp), exist_ok=True)
            os.makedirs(os.path.join(DS_OUT, v, "labels", sp), exist_ok=True)

    stats = {v: {"train_wins": 0, "val_wins": 0, "train_imgs": 0, "val_imgs": 0} for v in ALL_VARIANTS}
    t0 = time.time()

    for idx, it in enumerate(plan1145):
        cid = it["clip"]
        subj = it["subject"]
        # Determine role: val250 -> val for ALL variants; train subjects (not in val_subjects) -> train for 1145 variants
        is_val = cid in val250_clips
        is_train_1145 = subj not in val_subjects
        is_train_250 = cid in train250_clips
        if not (is_val or is_train_1145):
            # Other clips of the 4 val_subjects not in val250: excluded from train to keep strict zero-subject-leakage!
            continue

        sp = "val" if is_val else "train"
        gen_dir = os.path.join(GEN_ROOT, "images", cid)
        if not all(os.path.exists(os.path.join(gen_dir, f"{cid}_{t:03d}.jpg")) for t in SAMPLE_IDX):
            continue

        e4m = json.load(open(os.path.join(E4_TRAIN_META, f"{cid}.json"), encoding="utf-8"))
        # Write labels & real frames if missing
        need_real = any(not os.path.exists(os.path.join(real_img_pool, f"{cid}_f{t:02d}.jpg")) for t in SAMPLE_IDX)
        need_lbl = any(not os.path.exists(os.path.join(lbl_root, sp, f"{cid}_f{t:02d}.txt")) for t in SAMPLE_IDX)
        frames = None
        if need_real:
            frames = read_window_frames(os.path.join(CHARADES_TEST, f"{cid}.mp4"), e4m["src_frames"])
        w, h = e4m["size"][0], e4m["size"][1]

        for t in SAMPLE_IDX:
            stem = f"{cid}_f{t:02d}"
            lp = os.path.join(lbl_root, sp, f"{stem}.txt")
            if need_lbl and not os.path.exists(lp):
                lines = people_to_yolo_lines(e4m["people"][t], w, h)
                open(lp, "w", encoding="utf-8").write("\n".join(lines) + ("\n" if lines else ""))
            rp = os.path.join(real_img_pool, f"{stem}.jpg")
            if frames is not None and not os.path.exists(rp):
                cv2.imwrite(rp, frames[t], [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        # Link into variants
        targets = []
        if is_val:
            targets = list(ALL_VARIANTS)
        else:
            if is_train_250:
                targets.append("v2_14b_250")
            targets.append("v2_14b_1145")
            targets.append("real_1145")
            if qc_map.get(cid, True):
                targets.append("v2_14b_1145_qc")

        for v in targets:
            stats[v][f"{sp}_wins"] += 1
            for t in SAMPLE_IDX:
                stem = f"{cid}_f{t:02d}"
                src_img = os.path.join(real_img_pool, f"{stem}.jpg") if v == "real_1145" else os.path.join(gen_dir, f"{cid}_{t:03d}.jpg")
                dst_img = os.path.join(DS_OUT, v, "images", sp, f"{stem}.jpg")
                dst_lbl = os.path.join(DS_OUT, v, "labels", sp, f"{stem}.txt")
                safe_symlink(src_img, dst_img)
                safe_symlink(os.path.join(lbl_root, sp, f"{stem}.txt"), dst_lbl)
                stats[v][f"{sp}_imgs"] += 1

        if (idx + 1) % 200 == 0:
            print(f"[Build Pose DS] processed {idx + 1}/{len(plan1145)} clips ({time.time() - t0:.1f}s)", flush=True)

    for v in ALL_VARIANTS:
        write_yaml(
            os.path.join(DS_OUT, f"{v}.yaml"),
            os.path.join(DS_OUT, v, "images", "train"),
            os.path.join(DS_OUT, v, "images", "val"),
        )
    json.dump(stats, open(os.path.join(POSE_OUT, "dataset_stats.json"), "w"), indent=2)
    print("[Build Pose DS DONE]", json.dumps(stats, indent=2), flush=True)


def eval_model(weights_path: str, data_yaml: str, tag: str):
    from ultralytics import YOLO
    m = YOLO(weights_path)
    r = m.val(
        data=data_yaml, imgsz=640, batch=32, workers=4, plots=False, verbose=False,
        project=os.path.join(POSE_OUT, "val_tmp"), name=tag, exist_ok=True,
    )
    return dict(
        box_mAP=round(float(r.box.map), 4),
        box_mAP50=round(float(r.box.map50), 4),
        pose_mAP=round(float(r.pose.map), 4),
        pose_mAP50=round(float(r.pose.map50), 4),
    )


def train_and_eval(mode: str, variants):
    from ultralytics import YOLO
    home_yaml = os.path.join(DAY4_DS, "e4_test_home.yaml")
    coco_yaml = os.path.join(DAY4_DS, "coco_val_gt.yaml")

    for v in variants:
        data_yaml = os.path.join(DS_OUT, f"{v}.yaml")
        if mode in ("ft", "both"):
            best_pt = os.path.join(FT_RUNS, v, "weights", "best.pt")
            if not os.path.exists(best_pt):
                print(f"\n=== [FT 25ep] {v} ===", flush=True)
                t0 = time.time()
                m = YOLO(BASE_N)
                m.train(
                    data=data_yaml, epochs=25, imgsz=640, batch=32, lr0=5e-4, lrf=0.05,
                    optimizer="AdamW", weight_decay=5e-4, warmup_epochs=2.0, cos_lr=True,
                    seed=42, deterministic=True, workers=4,
                    project=FT_RUNS, name=v, exist_ok=True, plots=False, verbose=False,
                )
                print(f"=== [FT DONE] {v} in {(time.time() - t0)/60:.1f}m ===", flush=True)
        if mode in ("scratch", "both"):
            best_pt = os.path.join(SC_RUNS, v, "weights", "best.pt")
            if not os.path.exists(best_pt):
                print(f"\n=== [SCRATCH 45ep] {v} ===", flush=True)
                t0 = time.time()
                m = YOLO("yolo26n-pose.yaml")
                m.train(
                    data=data_yaml, epochs=45, imgsz=640, batch=32, lr0=2e-3, lrf=0.05,
                    optimizer="AdamW", weight_decay=5e-4, warmup_epochs=3.0, cos_lr=True,
                    pretrained=False, seed=42, deterministic=True, workers=4,
                    project=SC_RUNS, name=v, exist_ok=True, plots=False, verbose=False,
                )
                print(f"=== [SCRATCH DONE] {v} in {(time.time() - t0)/60:.1f}m ===", flush=True)

    # Evaluate all trained variants
    out_res = {"ft": [], "scratch": []}
    for kind, run_root in [("ft", FT_RUNS), ("scratch", SC_RUNS)]:
        if mode not in (kind, "both"):
            continue
        for v in ALL_VARIANTS:
            best_pt = os.path.join(run_root, v, "weights", "best.pt")
            last_pt = os.path.join(run_root, v, "weights", "last.pt")
            if not os.path.exists(best_pt):
                continue
            hb = eval_model(best_pt, home_yaml, f"{kind}_{v}_home_best")
            hl = eval_model(last_pt, home_yaml, f"{kind}_{v}_home_last") if os.path.exists(last_pt) else hb
            cb = eval_model(best_pt, coco_yaml, f"{kind}_{v}_coco_best")
            out_res[kind].append(dict(name=v, home_best=hb, home_last=hl, coco_best=cb))
            print(
                f"[{kind.upper():7s}] {v:16s} | Home Box={hb['box_mAP']:.4f} Pose={hb['pose_mAP']:.4f} "
                f"(last={hl['pose_mAP']:.4f}, AP50={hb['pose_mAP50']:.4f}) | COCO Box={cb['box_mAP']:.4f} Pose={cb['pose_mAP']:.4f}",
                flush=True,
            )

    res_p = os.path.join(POSE_OUT, f"stage3b_pose_results_{mode}.json")
    json.dump(out_res, open(res_p, "w"), indent=2)
    print("Saved ->", res_p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "ft", "scratch", "both"], required=True)
    ap.add_argument("--variants", default=",".join(ALL_VARIANTS))
    args = ap.parse_args()
    if args.stage == "build":
        build_datasets()
    else:
        vs = [v.strip() for v in args.variants.split(",") if v.strip()]
        train_and_eval(args.stage, vs)


if __name__ == "__main__":
    main()
