"""E4a 第 3–5 步：在 E4-train 上生成 4 个版本，并用冻结的 V-JEPA 2 ViT-L 提特征。

版本（都作用于同一批窗口；粗轮廓/骨架/模糊复用 anonymize.py、e2r_data.py 的函数，与 E0/E2.R 同口径）：
  real      原帧
  bg        人体粗轮廓内涂灰 128，不画骨架（校准：探针靠场景能拿多少）
  gray_skel 粗轮廓内涂灰 128 + 画 VACE 口径骨架（条件视频本身）
  blur_h    粗轮廓内高斯模糊，σ = 人框高 / 20（E0 的全身模糊·重）
E4-test 只提 real。

两种表示（每窗口 48 帧 = 49 帧去掉最后一帧）：
  full    整帧补边成正方形（黑边，不裁）再缩到 256×256
  person  目标人全窗口框并集外扩 20%（每边各 20%）后裁剪，同样补边、缩到 256
特征：V-JEPA 2 最后一层 token 平均池化（1024 维），冻结、bf16 前向、float32 存盘。

CPU 预处理（解码 + 生成版本 + 缩放）用线程池流水，GPU 只做前向。

输出：$RUNS_DIR/E4/features/{split}_{version}_{rep}.npz（feats, clip, subject, t0, window）

用法（服务器，一张卡一个进程）：
  CUDA_VISIBLE_DEVICES=1 python -u src/eval/features_vjepa.py --split train --workers 10
  CUDA_VISIBLE_DEVICES=2 python -u src/eval/features_vjepa.py --split test  --workers 10
"""
import argparse
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.anonymize import apply_method, coarse_mask
from pipeline.paths import CHARADES_ROOT, E4_DIR, RUNS, VJEPA2_DIR, WEIGHTS
from pipeline.video_io import coarse_union, read_window, structhuman

FEAT_DIR = f"{E4_DIR}/features"
TEST_VIDEOS = f"{CHARADES_ROOT}/videos_test"
MODEL = VJEPA2_DIR
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
VERSIONS = ["real", "bg", "gray_skel", "blur_h"]
REPS = ["full", "person"]
N_FRAMES = 48


def square_pad_resize(img, side=256):
    """补边成正方形（黑边、居中）再缩到 side×side；不改宽高比、不裁人。"""
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    sq = cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(sq, (side, side), interpolation=cv2.INTER_CUBIC)


def preprocess(frames_bgr, side=256):
    """48 帧 BGR → (48, 3, 256, 256) float32，ImageNet 归一化（与 V-JEPA2 预处理一致，但补边不裁）。"""
    out = np.empty((len(frames_bgr), 3, side, side), np.float32)
    for i, f in enumerate(frames_bgr):
        x = square_pad_resize(f, side)[:, :, ::-1].astype(np.float32) / 255.0
        out[i] = ((x - MEAN) / STD).transpose(2, 0, 1)
    return out


def crop_union(frame, union):
    """按目标人全窗口框并集（x0,y0,x1,y1）外扩 20% 裁剪；框贴边。"""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = union
    ex, ey = 0.2 * (x1 - x0), 0.2 * (y1 - y0)
    x0, y0 = max(0, int(np.floor(x0 - ex))), max(0, int(np.floor(y0 - ey)))
    x1, y1 = min(w, int(np.ceil(x1 + ex))), min(h, int(np.ceil(y1 + ey)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return frame
    return frame[y0:y1, x0:x1]


def ann_of(p):
    k = np.asarray(p["kpts"], np.float32)
    return {"bbox": p["box"], "iscrowd": 0, "keypoints": k.reshape(-1).tolist(),
            "num_keypoints": int((k[:, 2] > 0).sum())}


def build_versions(frames, people, size):
    """一窗 49 帧 → {版本: 49 帧 BGR}。people[t] = 该帧每个人（box/kpts/mask/track）。"""
    H, W = size[1], size[0]
    out = {"real": frames, "bg": [], "gray_skel": [], "blur_h": []}
    for t, f in enumerate(frames):
        ppl = people[t]
        boxes = [p["box"] for p in ppl]
        masks = [p["mask"] for p in ppl]
        cm = coarse_union(masks, boxes, H, W)
        b = f.copy()
        b[cm] = 128
        out["bg"].append(b)
        cond, _ = structhuman(f, masks, [p["kpts"] for p in ppl], H, W, union=cm)
        out["gray_skel"].append(cond)
        ppl2 = [(ann_of(p), coarse_mask(mask_utils.decode(p["mask"]).astype(bool), p["box"][3])) for p in ppl]
        out["blur_h"].append(apply_method("body_blur_h", f, ppl2))
    return out


def target_union(people, target_track):
    """目标人全窗口框并集 (x0,y0,x1,y1)；该轨迹没有框时返回 None。"""
    pts = [p["box"] for frame in people for p in frame if p["track"] == target_track]
    if not pts:
        return None
    return [min(b[0] for b in pts), min(b[1] for b in pts),
            max(b[0] + b[2] for b in pts), max(b[1] + b[3] for b in pts)]


@torch.no_grad()
def forward(model, batch, device):
    x = torch.from_numpy(batch).to(device, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(pixel_values_videos=x, skip_predictor=True)
    return out.last_hidden_state.float().mean(1).cpu().numpy()


# ---------- 生产者：一个窗口 / 一段视频 ----------

def prep_train(m):
    frames = read_window(f"{TEST_VIDEOS}/{m['id']}.mp4", m["src_frames"])
    versions = build_versions(frames, m["people"], m["size"])
    union = target_union(m["people"], m["target_track"])
    out = {}
    for v in VERSIONS:
        for r in REPS:
            fr = versions[v]
            if r == "person" and union is not None:
                fr = [crop_union(f, union) for f in fr]
            out[(v, r)] = preprocess(fr[:N_FRAMES])
    return out, m


def prep_test(clip, m):
    all_src = [s for w in m["windows"] for s in w["src_frames"]]
    frames = read_window(f"{TEST_VIDEOS}/{clip}.mp4", all_src)
    res, pos = [], 0
    for wi, w in enumerate(m["windows"]):
        fr = frames[pos:pos + 49]
        pos += 49
        arr = {}
        for r in REPS:
            cropped = [crop_union(f, w["union"]) for f in fr] if r == "person" and w["union"] is not None else fr
            arr[r] = preprocess(cropped[:N_FRAMES])
        res.append((wi, w, arr))
    return res


# ---------- 主流程 ----------

def run_train(model, device, workers, limit=0):
    split = json.load(open(f"{E4_DIR}/split.json", encoding="utf-8"))
    metas = []
    for clip in split["train"]["clips"]:
        p = f"{E4_DIR}/train_meta/{clip}.json"
        if os.path.exists(p):
            m = json.load(open(p, encoding="utf-8"))
            if m["ok"]:
                metas.append(m)
    if limit:
        metas = metas[:limit]
    print(f"E4-train 合格窗口 {len(metas)} 个；版本 {VERSIONS}；表示 {REPS}；{workers} 线程预处理", flush=True)
    feats = {(v, r): [] for v in VERSIONS for r in REPS}
    rows = []
    pending = deque()
    t0 = time.time()
    done = 0

    def consume(fut):
        nonlocal done
        out, m = fut.result()
        for v in VERSIONS:
            for r in REPS:
                feats[(v, r)].append(forward(model, out[(v, r)][None], device)[0])
        rows.append({"clip": m["id"], "subject": m["subject"], "t0": m["window_start_s"]})
        done += 1
        if done % 20 == 0 or done == len(metas):
            print(f"{done}/{len(metas)} {m['id']}  {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for m in metas:
            while len(pending) >= 2 * workers:
                consume(pending.popleft())
            pending.append(ex.submit(prep_train, m))
        while pending:
            consume(pending.popleft())

    for (v, r), fs in feats.items():
        arr = np.stack(fs)
        out = f"{FEAT_DIR}/train_{v}_{r}.npz"
        np.savez_compressed(out, feats=arr, clip=np.array([x["clip"] for x in rows]),
                            subject=np.array([x["subject"] for x in rows]),
                            t0=np.array([x["t0"] for x in rows], np.float32))
        print(f"→ {out} {arr.shape}", flush=True)


def run_test(model, device, workers, limit=0):
    split = json.load(open(f"{E4_DIR}/split.json", encoding="utf-8"))
    metas = {}
    for c in split["test"]["clips"]:
        p = f"{E4_DIR}/test_meta/{c}.json"
        if os.path.exists(p):
            m = json.load(open(p, encoding="utf-8"))
            if m["windows"]:                      # 不足 49 帧的段没有窗口，不提特征
                metas[c] = m
    clips = list(metas)
    if limit:
        clips = clips[:limit]
    print(f"E4-test {len(clips)} 段有窗口（{len(split['test']['clips']) - len(clips)} 段不足 49 帧）；"
          f"{workers} 线程预处理", flush=True)
    feats = {r: [] for r in REPS}
    rows = {r: [] for r in REPS}
    pending = deque()
    t0 = time.time()
    done = windows = 0

    def consume(fut):
        nonlocal done, windows
        res = fut.result()
        for wi, w, arr in res:
            for r in REPS:
                feats[r].append(forward(model, arr[r][None], device)[0])
                rows[r].append({"clip": w["clip"], "subject": w["subject"], "t0": w["t0"], "window": wi})
            windows += 1
        done += 1
        if done % 20 == 0 or done == len(clips):
            print(f"{done}/{len(clips)} 段 {windows} 窗口  {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for clip in clips:
            while len(pending) >= workers:
                consume(pending.popleft())
            m = metas[clip]
            for w in m["windows"]:
                w["clip"], w["subject"] = clip, m["subject"]
            pending.append(ex.submit(prep_test, clip, m))
        while pending:
            consume(pending.popleft())

    for r, fs in feats.items():
        arr = np.stack(fs)
        out = f"{FEAT_DIR}/test_real_{r}.npz"
        np.savez_compressed(out, feats=arr, clip=np.array([x["clip"] for x in rows[r]]),
                            subject=np.array([x["subject"] for x in rows[r]]),
                            t0=np.array([x["t0"] for x in rows[r]], np.float32),
                            window=np.array([x["window"] for x in rows[r]]))
        print(f"→ {out} {arr.shape}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    os.makedirs(FEAT_DIR, exist_ok=True)
    from transformers import VJEPA2Model
    model = VJEPA2Model.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    print(f"V-JEPA 2 载入；显存 {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    (run_train if args.split == "train" else run_test)(model, "cuda", args.workers, args.limit)


if __name__ == "__main__":
    main()
