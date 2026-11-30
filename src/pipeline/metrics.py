"""E0 的五个指标 + 按图 bootstrap 的置信区间。

（原计划由本人实现；2026-09-28 改为助手实现、本人通读。原来 docstring 里的思考题，答案写在对应位置的注释里。）

指标函数只管"算分"，不碰模型：输入都是 predict.py 存下的预测文件。
预测文件（每个方法一个目录：common.preds_dir(方法)；原图的在 E0 下）
  det.json               COCO results：[{"image_id", "category_id": 1, "bbox": [x, y, w, h], "score"}, ...]
  kpts.json              COCO keypoint results（用真值框估姿态）：[{"image_id", "category_id": 1,
                         "keypoints": [x, y, s] × 17, "score"}, ...]
  depth/<image_id>.npy   float16 (H, W)：相对逆深度（越大越近，尺度和偏移未知），大小同原图
  face.npz               ann_ids (N,)、emb (N, 512)：目标人的人脸特征，已 L2 归一化；各方法 N 与顺序相同
  face_det.json          {ann_id: 处理后的图上原位置是否还能检出人脸}
  body.npz               ann_ids (N,)、emb (N, 512)：目标人的全身特征，已 L2 归一化；各方法 N 与顺序相同
  body_fg.npz            同上，但裁剪前把该人粗掩码以外涂灰（去背景版，E0 修正后以它为准）
  dino.npz               ann_ids (N,)、emb (N, 768)：目标人框的 DINOv2 特征，算真实感（E1 起）
"""
import contextlib
import io
from collections import Counter

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ---------- 检测与姿态：COCO AP ----------

def coco_eval(gt_json, res_json, iou_type):
    """跑一遍 COCOeval（只算 person），返回评估器。iou_type："bbox"（检测）或 "keypoints"（姿态，按 OKS）。

    为什么子集里要保留小人和 crowd 的标注：COCOeval 会把"匹配到 crowd 区域的预测"标成忽略、不算误检；
    要是删掉这些标注，检测器在人群里的正确预测会全部被当成误检，AP 被冤枉地压低。
    OKS 是关键点版的 IoU：每个点的误差按人的面积和该点的容差 κ 归一化，过一个高斯，再对标注了的点求平均。
    """
    with contextlib.redirect_stdout(io.StringIO()):        # pycocotools 打印太多，静音
        gt = COCO(gt_json)
        dt = gt.loadRes(res_json)
        E = COCOeval(gt, dt, iou_type)
        E.params.catIds = [1]
        E.evaluate()
        E.accumulate()
        E.summarize()
    return E


def ap_summary(E):
    """→ {"AP", "AP50", "AP75"}（stats 前三项；面积 = 全部）。"""
    return {"AP": float(E.stats[0]), "AP50": float(E.stats[1]), "AP75": float(E.stats[2])}


def detection_ap(gt_json, det_json):
    return ap_summary(coco_eval(gt_json, det_json, "bbox"))


def pose_oks_ap(gt_json, kpt_json):
    return ap_summary(coco_eval(gt_json, kpt_json, "keypoints"))


def _per_image_matches(E):
    """从评估器里取出每张图的匹配结果（面积 = 全部、最大检测数 = 该口径的上限），缓存在 E 上。

    E.evalImgs 的排列是 [类别][面积档][图片]；只有 person 一个类别，所以前 len(imgIds) 项就是"面积 = 全部"。
    每张图存：检测分数、每个 IoU 阈值下是否匹配上、是否忽略、有效真值数。
    """
    if hasattr(E, "_pv0_cache"):
        return E._pv0_cache
    max_det = E.params.maxDets[-1]
    cache = {}
    for idx, img_id in enumerate(E.params.imgIds):
        e = E.evalImgs[idx]
        if e is None:                                         # 这张图既没有真值也没有预测
            cache[img_id] = None
            continue
        cache[img_id] = (np.asarray(e["dtScores"][:max_det]),
                         e["dtMatches"][:, :max_det] > 0,
                         e["dtIgnore"][:, :max_det].astype(bool),
                         int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)))
    E._pv0_cache = cache
    return cache


def ap_on_images(E, img_ids):
    """只用给定的这些图（可以重复）重新算 AP@[.50:.95]——bootstrap 用。

    做法与 COCOeval.accumulate 相同：所有检测按分数排序 → 累积 TP/FP → 精度对召回取"右侧最大"
    → 在 101 个召回点上取精度求平均 → 再对 10 个 IoU 阈值求平均。
    同一张图被抽到两次，就把它的检测和真值都算两次：COCOeval 按 image_id 去重，做不到这一点，所以要自己累积。
    """
    cache = _per_image_matches(E)
    items = [cache[i] for i in img_ids if cache[i] is not None]
    n_gt = sum(it[3] for it in items)
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-np.concatenate([it[0] for it in items]), kind="mergesort")
    tp = np.cumsum(np.concatenate([m & ~ig for _, m, ig, _ in items], axis=1)[:, order], axis=1)
    fp = np.cumsum(np.concatenate([~m & ~ig for _, m, ig, _ in items], axis=1)[:, order], axis=1)
    rec_thrs = E.params.recThrs
    aps = []
    for t in range(tp.shape[0]):
        recall = tp[t] / n_gt
        precision = tp[t] / (tp[t] + fp[t] + np.spacing(1))
        precision = np.maximum.accumulate(precision[::-1])[::-1]   # 让精度随召回单调不增
        idx = np.searchsorted(recall, rec_thrs, side="left")
        q = np.zeros(len(rec_thrs))
        ok = idx < len(precision)
        q[ok] = precision[idx[ok]]
        aps.append(q.mean())
    return float(np.mean(aps))


# ---------- 深度 ----------

def depth_consistency(d_raw, d_proc, person_mask, min_frac=0.05, min_bg_pixels=500):
    """同一张图，原图深度与处理后深度的差异，人体区域和背景分开算 → {"absrel_person", "absrel_bg"}。

    单目深度只有相对值，所以先对齐：在 **背景** 上用最小二乘求 s、t，使 s·d_proc + t ≈ d_raw，
    再算 AbsRel = mean(|s·d_proc + t − d_raw| / d_raw)。
    为什么只用背景求 s、t：人体区域正是被处理过、预期会变的地方；拿它参与对齐，会把"人变了"
    摊成全图的尺度变化，两个区域的数字都会失真。背景没被动过，是可靠的"参照系"。
    只统计 d_raw ≥ min_frac × 该图 99 分位 的像素：逆深度接近 0 的是天空和远景，除以它会让相对误差爆掉。
    背景像素太少（人占满画面）的图无法对齐，返回 NaN，汇总时跳过。
    """
    raw, proc = d_raw.astype(np.float64), d_proc.astype(np.float64)
    valid = raw >= min_frac * np.percentile(raw, 99)
    bg = valid & ~person_mask
    fg = valid & person_mask
    if bg.sum() < min_bg_pixels:
        return {"absrel_person": float("nan"), "absrel_bg": float("nan")}
    A = np.c_[proc[bg], np.ones(bg.sum())]
    s, t = np.linalg.lstsq(A, raw[bg], rcond=None)[0]

    def absrel(sel):
        return float((np.abs(s * proc[sel] + t - raw[sel]) / raw[sel]).mean())

    return {"absrel_person": absrel(fg) if fg.any() else float("nan"), "absrel_bg": absrel(bg)}


# ---------- 人脸与全身：还能不能关联回原图里的自己 ----------

def face_linkage(emb_raw, emb_proc, far=0.01, groups=None):
    """人脸：处理后的脸还能不能和原图里的"自己"对上。第 i 行是同一个人，已 L2 归一化。

    返回 {"sim_mean", "threshold", "verify_rate", "per_item"（每人是否通过，0/1）}。
    阈值不拍脑袋：用"原图 vs 其他人原图"的相似度（冒名对）定，取冒名对里误通过率恰为 far 的分位数。
    通过率越低越匿名。
    groups：每一行是哪个人。视频里同一个人会出现在几十帧里，这些配对不是冒名对，要排除（E2 发现：
    不排除时阈值被抬到 0.84）。不给时只排除自己和自己（E0/E1 的单张图）。
    """
    n = len(emb_raw)
    genuine = np.sum(emb_raw * emb_proc, axis=1)              # 归一化后，点积就是余弦相似度
    other = ~np.eye(n, dtype=bool) if groups is None else np.asarray(groups)[:, None] != np.asarray(groups)[None, :]
    impostor = (emb_raw @ emb_raw.T)[other]
    thr = float(np.quantile(impostor, 1 - far))
    passed = (genuine > thr).astype(float)
    return {"sim_mean": float(genuine.mean()), "threshold": thr, "verify_rate": float(passed.mean()),
            "per_item": passed}


def self_rank1(emb_raw, emb_proc):
    """1:N 自我识别：拿处理后的人（或脸）去所有原图条目里找最像的，是不是正好找回它自己。

    返回 {"rank1", "chance"（随机猜中率 1/N）, "per_item"（每条是否命中，0/1）}。
    全身、人脸都用它。人脸另有阈值式的 face_linkage：脸被彻底抹掉时，face_linkage 有约 7% 的"地板"
    （原图里一些很小、很糊的脸本身就接近"空白脸"的特征，会被误判通过），Rank-1 不受这个影响。
    """
    hit = ((emb_proc @ emb_raw.T).argmax(axis=1) == np.arange(len(emb_raw))).astype(float)
    return {"rank1": float(hit.mean()), "chance": 1.0 / len(emb_raw), "per_item": hit}


# ---------- 真实感：处理后的人与真人的特征分布差多远（E1 起）----------

def frechet_distance(x, y, eps=1e-6):
    """FD：把两组特征各看成一个高斯，算两个高斯之间的 Fréchet 距离。特征用 DINOv2，就是 FD-DINOv2。

    ‖μx − μy‖² + Tr(Σx + Σy − 2(ΣxΣy)^½)。几百个样本对 768 维特征太少，估计有偏，只做同样本量下的相对排序。
    """
    from scipy import linalg
    mu_x, mu_y = x.mean(0), y.mean(0)
    eye = eps * np.eye(x.shape[1])
    sx, sy = np.cov(x, rowvar=False) + eye, np.cov(y, rowvar=False) + eye
    covmean = linalg.sqrtm(sx @ sy).real
    fd = ((mu_x - mu_y) ** 2).sum() + np.trace(sx) + np.trace(sy) - 2 * np.trace(covmean)
    return float(max(fd, 0.0))                          # 理论上 ≥ 0；矩阵开方的数值误差可能给出 -1e-10 之类


def kernel_distance(x, y, groups=None, degree=3, coef0=1.0):
    """KD：多项式核 k(a, b) = (a·b / d + 1)³ 下两组特征的 MMD² 无偏估计（KID 的做法，特征换成 DINOv2）。

    x[i] 与 y[i] 是同一个人（处理后 vs 原图）。groups[i] 标出第 i 行是哪个人（默认各不相同），
    三项核平均都 **不计同一个人的配对**：
      - 交叉项不计：真实感要比的是"像不像真人"这个分布，不是"像不像原来那个人"——后者是隐私维度的事；
      - bootstrap 时同一个人会被抽到两次，两份一模一样的特征若当成"两个人"相比，核值极高，会把 KD
        系统性抬高（E1 第一次汇总时置信区间整个落在点估计上方，就是这个原因），所以同组一律不计。
    没有重复时，这就是标准的无偏估计。小样本下比 FD 可靠；可以略小于 0（无偏估计的正常现象）。
    """
    groups = np.arange(len(x)) if groups is None else np.asarray(groups)
    other = groups[:, None] != groups[None, :]
    d = x.shape[1]
    kxx = (x @ x.T / d + coef0) ** degree
    kyy = (y @ y.T / d + coef0) ** degree
    kxy = (x @ y.T / d + coef0) ** degree
    return float(kxx[other].mean() + kyy[other].mean() - 2 * kxy[other].mean())


# ---------- 置信区间 ----------

def weighted_mean_over_images(values, item_img_ids, sampled_img_ids):
    """按图重采样后的均值：每个条目（一张图、一个人）按它所在的图被抽中的次数加权，NaN 跳过。"""
    count = Counter(np.asarray(sampled_img_ids).tolist())
    w = np.array([count.get(i, 0) for i in item_img_ids], float)
    ok = ~np.isnan(values)
    return float((values[ok] * w[ok]).sum() / w[ok].sum()) if w[ok].sum() > 0 else float("nan")


def bootstrap_ci(stat_fn, image_ids, n_boot=1000, seed=0):
    """按图片做 bootstrap：有放回抽 len(image_ids) 张图，算一次 stat_fn，重复 n_boot 次，取 2.5% / 97.5% 分位数。

    为什么按"图"而不按"人"重采样：同一张图里的几个人共享光照、拍摄条件和处理方式，并不独立；
    按人抽会低估波动，置信区间会假窄。
    """
    rng = np.random.default_rng(seed)
    ids = np.asarray(image_ids)
    vals = [stat_fn(ids[rng.integers(0, len(ids), len(ids))]) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
