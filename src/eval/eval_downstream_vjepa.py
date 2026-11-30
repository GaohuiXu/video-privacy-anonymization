"""Stage 3B Step 4b: 为旗舰 14B 生成的 1,145 窗 E4-train 匿名视频提取 V-JEPA 2 ViT-L 特征（与 E4a/E4b 100% 同口径）。

直接复用 src/eval/features_vjepa.py 的 preprocess / crop_union / forward / target_union，
行顺序严格对齐 E4/features/train_real_full.npz，输出至 $RUNS_DIR/downstream_e4_gen/features/train_gen_{full,person}.npz，
随后直接喂入离线探针脚本 e4b_probe.py --gen-dir 完成 32 类 + 12 人体动作类 + 1,000 次 bootstrap 95% CI 评测。
运行环境：官方门禁评测环境（conda pipeline / $EVAL_PYTHON，含 V-JEPA 2 transformers 支持）。
"""
import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import E4_DIR, RUNS
from eval.features_vjepa import MODEL, N_FRAMES, crop_union, forward, preprocess, target_union

GEN_ROOT = os.path.join(RUNS, "downstream_e4_gen")
OUT_DIR = f"{GEN_ROOT}/features"
REPS = ["full", "person"]


def load_order():
    z = np.load(f"{E4_DIR}/features/train_real_full.npz", allow_pickle=False)
    return z["clip"].astype(str), z["subject"].astype(str), z["t0"].astype(np.float32)


def prep_window(clip: str):
    meta = json.load(open(f"{GEN_ROOT}/meta/{clip}.json", encoding="utf-8"))
    e4meta = json.load(open(f"{E4_DIR}/train_meta/{clip}.json", encoding="utf-8"))
    union = target_union(e4meta["people"], e4meta["target_track"])
    if meta.get("n_frames") != N_FRAMES + 1:
        raise RuntimeError(f"{clip} n_frames={meta.get('n_frames')}")
    d = f"{GEN_ROOT}/images/{clip}"
    frames = []
    for t in range(N_FRAMES + 1):
        p = f"{d}/{clip}_{t:03d}.jpg"
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Cannot read {p}")
        frames.append(im)
    h, w = meta["size"][1], meta["size"][0]
    if frames[0].shape[0] != h or frames[0].shape[1] != w:
        raise RuntimeError(f"{clip} shape {frames[0].shape} != {h}x{w}")
    out = {}
    for rep in REPS:
        fr = [crop_union(f, union) for f in frames] if (rep == "person" and union is not None) else frames
        out[rep] = preprocess(fr[:N_FRAMES])
    return out, clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    cv2.setNumThreads(1)

    from transformers import VJEPA2Model
    model = VJEPA2Model.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    print(f"[E4 Feat v2_14b] V-JEPA 2 loaded; VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)

    clips_all, subjects_all, t0_all = load_order()
    feats = {r: [] for r in REPS}
    rows = []
    pending = deque()
    t0 = time.time()
    done = 0

    def consume(fut):
        nonlocal done
        out, clip = fut.result()
        for r in REPS:
            feats[r].append(forward(model, out[r][None], "cuda")[0])
        rows.append(clip)
        done += 1
        if done % 50 == 0 or done == len(clips_all):
            print(f"[E4 Feat v2_14b] {done}/{len(clips_all)} {clip} | {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for clip in clips_all:
            while len(pending) >= 2 * args.workers:
                consume(pending.popleft())
            pending.append(ex.submit(prep_window, str(clip)))
        while pending:
            consume(pending.popleft())

    os.makedirs(OUT_DIR, exist_ok=True)
    clip_out = np.array(rows)
    assert np.array_equal(clip_out, clips_all), "Row order mismatch with E4a!"
    for r in REPS:
        arr = np.stack(feats[r])
        out_p = f"{OUT_DIR}/train_gen_{r}.npz"
        np.savez_compressed(out_p, feats=arr, clip=clip_out, subject=subjects_all, t0=t0_all)
        print(f"-> {out_p} {arr.shape}", flush=True)
    print(f"[E4 Feat v2_14b] DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
