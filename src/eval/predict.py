"""E0 第 3 步：五个冻结模型在九种处理结果上推理，把预测存到 preds/<方法>/（格式见 metrics.py 开头）。

用法：CUDA_VISIBLE_DEVICES=<空卡> python -u predict.py [--tasks det,pose,depth,face,body] [--methods raw,black,...]
      E1：--methods e1_box,e1_mask,e1_mask_depth（原图的预测沿用 E0 那份，不重跑）
      E2：--data charades [--methods e2_raw,...]（视频帧；"真值"是原视频上的提取结果，"原图"是 e2_raw）

几个口径：
  检测    整图跑 YOLO11x，只留 person。
  姿态    用真值框（非 crowd、标了关键点的人）估关键点：只考"找关键点"，不考"找人"。
  深度    整图跑，存 float16，大小同原图。
  人脸    只在 **原图** 上检测一次，把检出的脸和"目标人"配对（与关键点推出的脸框 IoU 最大且 ≥ 0.2）；
          每种处理后的图都在 **同一组 5 个关键点** 上对齐、提特征——量的是"原来那个位置的像素还剩多少身份信息"，
          不受"处理后还检不检得出脸"的影响。后者另记在 face_det.json：在处理后的图上重新检测，原位置还有没有脸。
  全身    目标人的真值框裁剪，提 OSNet 特征。
  全身·内部  E2.C 步 0 的诊断（body_in）：精细掩码以外涂灰再提 OSNet 特征，排除粗掩码那一圈照抄回来的原像素。
  真实感  目标人的真值框裁剪，提 DINOv2 特征（E1 起），算 FD-DINOv2 与 KD。
"""
import argparse
import os
from collections import defaultdict

import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.anonymize import face_box
from pipeline.paths import DATA, METHODS, image_path, load_json, preds_dir, save_json, set_roots

TASKS = ["det", "pose", "depth", "face", "body", "body_in", "dino"]


def box_iou(a, b):
    """两个 [x0, y0, x1, y1] 框的 IoU。"""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def out_dir(method):
    d = preds_dir(method)
    os.makedirs(d, exist_ok=True)
    return d


def run_det(methods, images):
    from pipeline.models import Detector
    det = Detector()
    for m in methods:
        preds = det([image_path(m, im["file_name"]) for im in images])
        res = [{"image_id": im["id"], "category_id": 1, "bbox": [round(float(v), 2) for v in p[:4]],
                "score": round(float(p[4]), 5)} for im, ps in zip(images, preds) for p in ps]
        save_json(res, f"{out_dir(m)}/det.json")
        print(f"det   {m:14s} {len(res)} 个框")


def run_pose(methods, images, anns_by_img):
    from pipeline.models import PoseEstimator
    pose = PoseEstimator("cuda")
    for m in methods:
        res = []
        for im in images:
            anns = [a for a in anns_by_img[im["id"]] if not a["iscrowd"] and a["num_keypoints"] > 0]
            if not anns:
                continue
            rgb = cv2.imread(image_path(m, im["file_name"]))[:, :, ::-1].copy()
            for a, k in zip(anns, pose(rgb, [a["bbox"] for a in anns])):
                res.append({"image_id": im["id"], "category_id": 1, "ann_id": a["id"],   # ann_id：E2 按轨迹算抖动用
                            "keypoints": [round(float(v), 2) for v in k.reshape(-1)],
                            "score": round(float(k[:, 2].mean()), 5)})
        save_json(res, f"{out_dir(m)}/kpts.json")
        print(f"pose  {m:14s} {len(res)} 人")


def run_depth(methods, images):
    from pipeline.models import DepthEstimator
    depth = DepthEstimator("cuda")
    for m in methods:
        d = f"{out_dir(m)}/depth"
        os.makedirs(d, exist_ok=True)
        for im in images:
            rgb = cv2.imread(image_path(m, im["file_name"]))[:, :, ::-1].copy()
            np.save(f"{d}/{im['id']}.npy", depth(rgb).astype(np.float16))
        print(f"depth {m:14s} {len(images)} 张")


def match_faces(fm, images, anns_by_img, raw):
    """原图（raw 方法）上检测人脸，与目标人配对 → {image_id: [(ann_id, 5 个关键点, 人脸框), ...]}。"""
    by_img = {}
    for im in images:
        targets = [a for a in anns_by_img[im["id"]] if a["e0_target"]]
        if not targets:
            continue
        img = cv2.imread(image_path(raw, im["file_name"]))
        h, w = img.shape[:2]
        boxes, kps = fm.detect(img)
        used, items = set(), []
        for a in targets:
            fb = face_box(a, h, w)
            if fb is None or len(boxes) == 0:
                continue
            ious = [0.0 if j in used else box_iou(fb, b[:4]) for j, b in enumerate(boxes)]
            j = int(np.argmax(ious))
            if ious[j] >= 0.2:
                used.add(j)
                items.append((a["id"], kps[j], boxes[j, :4]))
        if items:
            by_img[im["id"]] = items
    return by_img


def run_face(methods, images, anns_by_img, raw):
    from pipeline.models import FaceModels
    fm = FaceModels()
    by_img = match_faces(fm, images, anns_by_img, raw)
    save_json([{"image_id": i, "ann_id": a, "kps": k.tolist(), "box": b.tolist()}
               for i, items in by_img.items() for a, k, b in items], f"{out_dir(raw)}/face_matches.json")
    file_of = {im["id"]: im["file_name"] for im in images}
    for m in methods:
        ann_ids, embs, redetect = [], [], {}
        for i, items in by_img.items():
            img = cv2.imread(image_path(m, file_of[i]))
            embs.append(fm.embed(img, [k for _, k, _ in items]))
            ann_ids += [a for a, _, _ in items]
            boxes, _ = fm.detect(img)
            for a, _, b in items:
                redetect[str(a)] = bool(any(box_iou(b, bb[:4]) >= 0.3 for bb in boxes))
        np.savez(f"{out_dir(m)}/face.npz", ann_ids=np.array(ann_ids), emb=np.concatenate(embs).astype(np.float32))
        save_json(redetect, f"{out_dir(m)}/face_det.json")
        print(f"face  {m:14s} {len(ann_ids)} 张脸，重新检出 {sum(redetect.values())}")


def run_body(methods, images, anns_by_img):
    """全身特征存两版：
      body.npz     真值框整块裁剪，含人身边的背景；
      body_fg.npz  先把该人粗掩码以外的像素涂灰，只留人体本身。
    为什么要第二版（E0 发现）：原图与处理图的背景完全相同，整块裁剪时背景会帮忙"认回"自己——
    人被涂黑也有 5% 能认回，高估了泄露。E1 保留真实背景，只看人体本身才量得准"换人"的效果。
    """
    from pipeline.anonymize import ann_mask, coarse_mask
    from pipeline.models import BodyReID
    reid = BodyReID("cuda")
    for m in methods:
        ann_ids, embs, embs_fg = [], [], []
        for im in images:
            targets = [a for a in anns_by_img[im["id"]] if a["e0_target"]]
            if not targets:
                continue
            img = cv2.imread(image_path(m, im["file_name"]))
            h, w = img.shape[:2]
            embs.append(reid(img, [a["bbox"] for a in targets]))
            for a in targets:
                fg = img.copy()
                fg[~coarse_mask(ann_mask(a, h, w), a["bbox"][3])] = 128
                embs_fg.append(reid(fg, [a["bbox"]]))
            ann_ids += [a["id"] for a in targets]
        ann_ids = np.array(ann_ids)
        np.savez(f"{out_dir(m)}/body.npz", ann_ids=ann_ids, emb=np.concatenate(embs).astype(np.float32))
        np.savez(f"{out_dir(m)}/body_fg.npz", ann_ids=ann_ids, emb=np.concatenate(embs_fg).astype(np.float32))
        print(f"body  {m:14s} {len(ann_ids)} 人")


def run_body_in(methods, images, anns_by_img):
    """诊断用的第三版全身特征 body_in.npz（E2.C 步 0）：把该人 **精细掩码** 以外的像素涂灰，只看人体内部。

    为什么要它：body_fg 涂灰的是粗掩码以外，粗掩码比精细掩码宽一圈（约占可见区域的三成）。以精细掩码为条件的生成方法
    会把这一圈的原像素（人身边的背景、边缘残留）照抄回来，body_fg 就混进了"认背景"。只看精细掩码以内，
    量的才是生成出来的人本身像不像原人。只作诊断，不替换 body_fg。
    """
    from pipeline.anonymize import ann_mask
    from pipeline.models import BodyReID
    reid = BodyReID("cuda")
    for m in methods:
        ann_ids, embs = [], []
        for im in images:
            targets = [a for a in anns_by_img[im["id"]] if a["e0_target"]]
            if not targets:
                continue
            img = cv2.imread(image_path(m, im["file_name"]))
            h, w = img.shape[:2]
            for a in targets:
                inner = img.copy()
                inner[~ann_mask(a, h, w)] = 128
                embs.append(reid(inner, [a["bbox"]]))
            ann_ids += [a["id"] for a in targets]
        np.savez(f"{out_dir(m)}/body_in.npz", ann_ids=np.array(ann_ids), emb=np.concatenate(embs).astype(np.float32))
        print(f"body_in {m:12s} {len(ann_ids)} 人")


def run_dino(methods, images, anns_by_img):
    from pipeline.models import DinoFeatures
    dino = DinoFeatures("cuda")
    for m in methods:
        ann_ids, feats = [], []
        for im in images:
            targets = [a for a in anns_by_img[im["id"]] if a["e0_target"]]
            if not targets:
                continue
            feats.append(dino(cv2.imread(image_path(m, im["file_name"])), [a["bbox"] for a in targets]))
            ann_ids += [a["id"] for a in targets]
        np.savez(f"{out_dir(m)}/dino.npz", ann_ids=np.array(ann_ids), emb=np.concatenate(feats).astype(np.float32))
        print(f"dino  {m:14s} {len(ann_ids)} 人")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="coco", choices=list(DATA), help="coco = E0 子集；charades = E2 的视频帧")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--methods", default=None, help="默认：coco 取 E0 的九种，其余取该数据的方法清单（common.DATA）")
    ap.add_argument("--subset", default=None, help="覆盖该数据的子集清单（W2 的 60 段清单等）")
    ap.add_argument("--images-root", default=None,
                    help="改从 <images-root>/<方法>/ 读处理后的图（W2 的配方图不在 E2R/ 下）")
    ap.add_argument("--preds-root", default=None, help="预测写到 <preds-root>/<方法>/（默认生产目录）")
    args = ap.parse_args()
    set_roots(args.images_root, args.preds_root)      # 必须在下面任何 image_path / preds_dir 之前
    data = dict(DATA[args.data])                      # 复制一份，--subset 只影响这次调用，不改模块常量
    if args.subset:
        data["subset"] = args.subset
    tasks = args.tasks.split(",")
    methods = (args.methods or ",".join(METHODS if args.data == "coco" else data["methods"])).split(",")
    subset = load_json(data["subset"])
    images = subset["images"]
    anns_by_img = defaultdict(list)
    for a in subset["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    if "det" in tasks:
        run_det(methods, images)
    if "pose" in tasks:
        run_pose(methods, images, anns_by_img)
    if "depth" in tasks:
        run_depth(methods, images)
    if "face" in tasks:
        run_face(methods, images, anns_by_img, data["raw"])
    if "body" in tasks:
        run_body(methods, images, anns_by_img)
    if "body_in" in tasks:
        run_body_in(methods, images, anns_by_img)
    if "dino" in tasks:
        run_dino(methods, images, anns_by_img)


if __name__ == "__main__":
    main()
