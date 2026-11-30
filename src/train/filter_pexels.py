"""Commercial Training Data Unpacking & Single-Person Filtering (open-sora-pexels-45k).

Streams split tar shards without merging 80+ GiB archives, filters indoor human action clips via
text whitelist + YOLO11x + DWPose 133-pt visibility checks, and records top-3 reference candidates.
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import tarfile
import time
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import PEXELS_DIR, YOLO11X_PT

HUMAN_RE = re.compile(
    r"\b(person|man|woman|boy|girl|people|individual|someone|lady|gentleman|"
    r"child|teenager|worker|chef|cook|musician|dancer|athlete|student|teacher|"
    r"barista|bartender|baker|artist|painter|mechanic|carpenter)\b",
    re.I,
)
INDOOR_RE = re.compile(
    r"\b(indoor|room|kitchen|living room|bedroom|office|studio|home|house|"
    r"apartment|table|desk|couch|sofa|chair|bed|wall|window|door|hallway|"
    r"floor|carpet|shelf|counter|cabinet|fridge|refrigerator|stove|sink|"
    r"bathroom|dining|cafe|restaurant|shop|store|gym|workshop|classroom|"
    r"library|interior|mirror|wardrobe|closet)\b",
    re.I,
)
BAD_RE = re.compile(
    r"\b(aerial|drone|timelapse|time-lapse|animation|animated|cartoon|3d render|"
    r"microscope|underwater|outer space|traffic|highway|beach|ocean|mountain|"
    r"forest|cityscape|skyline|stadium|crowd of|large crowd|concert|parade|"
    r"group of people|audience|conference|meeting of|party of|many people|"
    r"several people|two people|three people|couple of|a couple|two men|two women)\b",
    re.I,
)


def load_whitelist(score_csv: str):
    wl = {}
    with open(score_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            txt = r.get("text", "")
            nf = float(r.get("num_frames") or 0)
            if nf < 110:
                continue
            if not HUMAN_RE.search(txt) or not INDOOR_RE.search(txt):
                continue
            if BAD_RE.search(txt):
                continue
            norm = r["path"].lstrip("./")
            wl[os.path.basename(norm)] = r
    return wl


class MultiFileStream(io.RawIOBase):
    def __init__(self, paths):
        self.paths = list(paths)
        self.idx = 0
        self.fp = open(self.paths[0], "rb")

    def readable(self):
        return True

    def read(self, n=-1):
        if n == 0 or self.idx >= len(self.paths):
            return b""
        chunks = []
        rem = n
        while True:
            data = self.fp.read(rem if rem > 0 else 1024 * 1024)
            if data:
                chunks.append(data)
                if rem > 0:
                    rem -= len(data)
                    if rem == 0:
                        break
            else:
                self.fp.close()
                self.idx += 1
                if self.idx >= len(self.paths):
                    break
                self.fp = open(self.paths[self.idx], "rb")
        return b"".join(chunks)

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self):
        if not self.fp.closed:
            self.fp.close()
        super().close()


def stage_unpack(args):
    data_dir = args.data_dir
    score_csv = os.path.join(data_dir, "pexels_45k_score.csv")
    shard_dir = os.path.join(data_dir, "shards")
    out_mp4_dir = os.path.join(data_dir, "stage3_mp4")
    os.makedirs(out_mp4_dir, exist_ok=True)

    wl = load_whitelist(score_csv)
    print(f"[unpack] Indoor single-biased whitelist size: {len(wl)}", flush=True)

    shards = [os.path.join(shard_dir, f"pexels_45k.tar.{s}") for s in args.shards.split(",")]
    shards = [p for p in shards if os.path.exists(p)]
    if not shards:
        raise RuntimeError(f"No shard files found under {shard_dir}")
    print(f"[unpack] Streaming shards: {[os.path.basename(p) for p in shards]}", flush=True)

    manifest = []
    seen = set()
    pilot_dir = os.path.join(data_dir, "pilot_mp4")
    if os.path.isdir(pilot_dir):
        for fn in sorted(os.listdir(pilot_dir)):
            if fn in wl and fn not in seen:
                rec = dict(wl[fn])
                rec["local_path"] = os.path.join(pilot_dir, fn)
                manifest.append(rec)
                seen.add(fn)
    print(f"[unpack] Reused {len(seen)} clips from pilot_mp4", flush=True)

    t0 = time.time()
    n_scanned, n_extracted = 0, 0
    stream = io.BufferedReader(MultiFileStream(shards), buffer_size=4 * 1024 * 1024)
    try:
        with tarfile.open(fileobj=stream, mode="r|") as tf:
            for member in tf:
                n_scanned += 1
                if not member.isfile() or not member.name.endswith(".mp4"):
                    continue
                bn = os.path.basename(member.name)
                if bn not in wl or bn in seen:
                    continue
                out_p = os.path.join(out_mp4_dir, bn)
                if not os.path.exists(out_p) or os.path.getsize(out_p) != member.size:
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    tmp_p = out_p + ".tmp"
                    with open(tmp_p, "wb") as dst:
                        while True:
                            buf = src.read(1024 * 1024)
                            if not buf:
                                break
                            dst.write(buf)
                    os.replace(tmp_p, out_p)
                    n_extracted += 1
                rec = dict(wl[bn])
                rec["local_path"] = out_p
                manifest.append(rec)
                seen.add(bn)
                if len(manifest) % 250 == 0:
                    print(
                        f"  [unpack] scanned={n_scanned} matched={len(manifest)} "
                        f"new={n_extracted} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
                if args.max_mp4 > 0 and len(manifest) >= args.max_mp4:
                    break
    except (tarfile.ReadError, EOFError) as e:
        print(f"  [unpack] Reached partial tar tail cleanly ({e}); kept {len(manifest)} complete clips.", flush=True)
    finally:
        stream.close()

    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(
        f"[unpack DONE] scanned={n_scanned} matched={len(manifest)} new={n_extracted} "
        f"-> {args.manifest} ({time.time()-t0:.1f}s)",
        flush=True,
    )


def stage_filter(args):
    from ultralytics import YOLO
    from pipeline.wholebody_pose import WholeBodyPoseExtractor

    man = json.load(open(args.manifest, encoding="utf-8"))
    my_items = [m for i, m in enumerate(man) if i % args.num_shards == args.shard_idx]
    out_p = args.out_json
    if args.num_shards > 1:
        root, ext = os.path.splitext(out_p)
        out_p = f"{root}_s{args.shard_idx}of{args.num_shards}{ext}"

    print(f"[filter s{args.shard_idx}/{args.num_shards}] {len(my_items)}/{len(man)} clips -> {out_p}", flush=True)
    yolo = YOLO(YOLO11X_PT)
    dw = WholeBodyPoseExtractor(device="cuda")

    kept = []
    reasons = Counter()
    t0 = time.time()

    for idx, m in enumerate(my_items):
        lp = m["local_path"]
        if not os.path.exists(lp):
            reasons["missing"] += 1
            continue
        cap = cv2.VideoCapture(lp)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n_frames < 110:
            cap.release()
            reasons["too_short"] += 1
            continue

        probe_idx = np.linspace(8, n_frames - 9, 8).astype(int).tolist()
        frames = []
        for fi in probe_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, bgr = cap.read()
            if ret and bgr is not None:
                frames.append((fi, bgr))
        cap.release()
        if len(frames) < 6:
            reasons["decode_fail"] += 1
            continue

        n_persons_list, h_ratios, body_vis_list, hand_vis_list = [], [], [], []
        ref_cands = []
        for fi, bgr in frames:
            hh, ww = bgr.shape[:2]
            res = yolo.predict(bgr, classes=[0], conf=0.38, verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) else np.zeros((0, 4))
            sig = [b for b in boxes if (b[3] - b[1]) / hh >= 0.18]
            n_persons_list.append(len(sig))
            if len(sig) != 1:
                continue
            b0 = sig[0]
            bw, bh = float(b0[2] - b0[0]), float(b0[3] - b0[1])
            xywh = [float(b0[0]), float(b0[1]), bw, bh]
            h_ratios.append(bh / hh)

            kp, sc = dw.extract_frame(bgr, bboxes_xywh=[xywh])
            if len(kp) > 0:
                bvis = int((sc[0, :17] >= 0.30).sum())
                head_ok = int((sc[0, :5] >= 0.30).sum() >= 2)
                sh_ok = int((sc[0, 5:7] >= 0.30).sum() == 2)
                hvis = int((sc[0, 91:133] >= 0.30).sum())
                body_vis_list.append(bvis)
                hand_vis_list.append(hvis)
                margin_ok = float(b0[0] > ww * 0.02 and b0[2] < ww * 0.98 and b0[1] > hh * 0.015)
                ref_sc = bvis + 0.04 * hvis + 2.0 * (bh / hh) + 2.0 * margin_ok + 2.0 * head_ok + 2.0 * sh_ok
                ref_cands.append({
                    "frame": int(fi),
                    "score": round(float(ref_sc), 2),
                    "bvis": bvis,
                    "head_ok": head_ok,
                    "sh_ok": sh_ok,
                    "h_ratio": round(bh / hh, 3),
                    "box": [round(v, 1) for v in xywh],
                })

        if max(n_persons_list) > 1:
            reasons["multi_person"] += 1
            continue
        if sum(1 for n in n_persons_list if n == 1) < 6:
            reasons["empty_or_unstable"] += 1
            continue
        if not body_vis_list or not ref_cands:
            reasons["no_pose"] += 1
            continue

        med_h = float(np.median(h_ratios))
        med_bvis = float(np.median(body_vis_list))
        med_hvis = float(np.median(hand_vis_list))
        if med_h < 0.28:
            reasons["person_too_small"] += 1
            continue
        if med_bvis < 9.0:
            reasons["extreme_head_only"] += 1
            continue

        ref_cands.sort(key=lambda x: x["score"], reverse=True)
        good_refs = [c for c in ref_cands if c["bvis"] >= 11 and c["head_ok"] and c["sh_ok"] and c["h_ratio"] >= 0.28]
        if not good_refs:
            reasons["no_clean_ref"] += 1
            continue

        rec = dict(m)
        rec["n_frames_cv"] = n_frames
        rec["max_persons"] = 1
        rec["med_person_h_ratio"] = round(med_h, 3)
        rec["med_body_vis"] = round(med_bvis, 1)
        rec["med_hand_vis"] = round(med_hvis, 1)
        rec["best_ref_frame"] = good_refs[0]["frame"]
        rec["best_ref_box"] = good_refs[0]["box"]
        rec["ref_candidates"] = good_refs[:3]
        kept.append(rec)
        reasons["KEPT"] += 1

        if (idx + 1) % 100 == 0 or idx == len(my_items) - 1:
            print(
                f"  [filter s{args.shard_idx}] {idx+1:4d}/{len(my_items)} kept={len(kept)} "
                f"({len(kept)/(idx+1)*100:.1f}%) elapsed={time.time()-t0:.1f}s | {dict(reasons)}",
                flush=True,
            )

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=2)
    print(f"[filter s{args.shard_idx} DONE] kept={len(kept)}/{len(my_items)} -> {out_p}", flush=True)


def stage_merge(args):
    merged = []
    seen = set()
    for i in range(args.num_shards):
        root, ext = os.path.splitext(args.out_json)
        p = f"{root}_s{i}of{args.num_shards}{ext}"
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        for r in json.load(open(p, encoding="utf-8")):
            cid = os.path.basename(r["local_path"])
            if cid not in seen:
                seen.add(cid)
                merged.append(r)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    n_close = sum(1 for r in merged if r["med_body_vis"] < 13.0)
    print(f"[merge DONE] total={len(merged)} single-person clean clips (close-up/bent 9<=vis<13: {n_close}) -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Unpack and filter indoor human clips from open-sora-pexels-45k")
    ap.add_argument("--stage", choices=["unpack", "filter", "merge"], required=True)
    ap.add_argument("--data-dir", default=PEXELS_DIR)
    ap.add_argument("--shards", default="00,01,02,03")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--max-mp4", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.manifest is None:
        args.manifest = os.path.join(args.data_dir, "indoor_raw_manifest.json")
    if args.out_json is None:
        args.out_json = os.path.join(args.data_dir, "single_person_clean.json")
    if args.stage == "unpack":
        stage_unpack(args)
    elif args.stage == "filter":
        stage_filter(args)
    else:
        stage_merge(args)


if __name__ == "__main__":
    main()
