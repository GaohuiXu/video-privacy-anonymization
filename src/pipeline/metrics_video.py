"""E2 的视频指标：身份三层（轨迹级）与时序稳定性。和 metrics.py 一样只管算分，不碰模型。

输入都是 predict.py --data charades 存下的逐帧特征和预测，只用"目标人"（每段一个，见 prepare_e2.py）。
记号：ann_info[标注 id] = (段序号, 窗口内帧号 t, 人框高)；n_clips 段，段序号 0 … n_clips-1。

为什么身份要按轨迹算、不再逐帧自比（E0/E1 的 self Rank-1）：同一段里相邻帧几乎一样，逐帧检索时
最像的往往是相邻那一帧而不是"同一帧"，会把"认出来了"误判成"没认出"。改成每段一条轨迹、用平均特征检索。
"""
import numpy as np


# ---------- 身份三层 ----------

def track_features(emb, ann_ids, ann_info, n_clips, part="all", n_frames=81):
    """逐帧特征 → 每段一个轨迹特征 (n_clips, d)：该段目标人各帧特征（先各自归一化）的平均，再归一化。

    part："all" 整个窗口；"first" 前半段（t < 40）；"second" 后半段（t > 40）。中间那帧不用，两半不重叠。
    某段在这一部分没有帧时，该行为 NaN。
    """
    half = n_frames // 2
    sums, counts = np.zeros((n_clips, emb.shape[1])), np.zeros(n_clips)
    for e, a in zip(emb, ann_ids):
        ci, t, _ = ann_info[int(a)]
        if (part == "first" and t >= half) or (part == "second" and t <= half):
            continue
        sums[ci] += e / np.linalg.norm(e)
        counts[ci] += 1
    feats = sums / np.maximum(counts, 1)[:, None]
    feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
    feats[counts == 0] = np.nan
    return feats


def top1_hits(query, gallery, hit, exclude=None):
    """每个查询在图库里找余弦相似度最高的一项，看它是不是命中项 → (Q,) 布尔。

    hit (Q, G)：哪些图库项算命中；exclude (Q, G)：哪些图库项不参与检索（例如查询自己那一段）。
    """
    sims = query @ gallery.T
    if exclude is not None:
        sims = np.where(exclude, -np.inf, sims)
    return hit[np.arange(len(query)), np.argmax(sims, axis=1)]


def identity_linkage(raw_all, m_all, m_first, m_second, subjects):
    """身份三层：每段当一次查询，返回 {指标名: (n_clips,) 布尔，该段是否命中}。

    L1_same    查询 = 该方法第 c 段；图库 = 原视频各段；命中 = 原视频第 c 段。
               量"处理前后能不能对上"，越低越好。
    L1_cross   同上，但图库去掉第 c 段；命中 = 同一个人的其他段。
               量"能不能关联到这个人的其他原始视频"，越低越好。
    L2_cross   查询和图库都是该方法自己的结果（去掉第 c 段）；命中 = 同一个人的其他段。
               量"处理后的各段能不能串起来"，越低越好。原视频上它等于 L1_cross，反映同一人跨段本来有多好认。
    L3_within  查询 = 该方法第 c 段的前半段；图库 = 该方法各段的后半段；命中 = 第 c 段自己。
               量"同一段里还是不是同一个人"，越高越好——跟随要的就是这个。
    """
    n = len(subjects)
    same = np.eye(n, dtype=bool)
    same_person = (subjects[:, None] == subjects[None, :]) & ~same
    return {"L1_same": top1_hits(m_all, raw_all, same),
            "L1_cross": top1_hits(m_all, raw_all, same_person, exclude=same),
            "L2_cross": top1_hits(m_all, m_all, same_person, exclude=same),
            "L3_within": top1_hits(m_first, m_second, same)}


def chance_levels(subjects):
    """随机猜中率。L1_same、L3：1/段数；L1_cross、L2：同一人的其他段数 /（段数 − 1），对各段取平均。"""
    n = len(subjects)
    others = np.array([(subjects == s).sum() - 1 for s in subjects])
    cross = float((others / (n - 1)).mean())
    return {"L1_same": 1 / n, "L1_cross": cross, "L2_cross": cross, "L3_within": 1 / n}


# ---------- 时序 ----------

def adjacent_similarity(emb, ann_ids, ann_info, n_clips):
    """时序一致性：目标人框的 DINOv2 特征，相邻两帧的余弦相似度，按段平均 → (n_clips,)。

    生成的人闪烁、衣服或脸变来变去时会降低。原视频里人在动，本来也到不了 1，所以要和原视频比。
    """
    seqs = [dict() for _ in range(n_clips)]
    for e, a in zip(emb, ann_ids):
        ci, t, _ = ann_info[int(a)]
        seqs[ci][t] = e / np.linalg.norm(e)
    out = np.full(n_clips, np.nan)
    for ci, seq in enumerate(seqs):
        sims = [seq[t] @ seq[t + 1] for t in seq if t + 1 in seq]
        if sims:
            out[ci] = np.mean(sims)
    return out


def keypoint_jitter(kpts, ann_info, n_clips, min_score=0.3):
    """关键点抖动：同一目标人相邻三帧的二阶差分（位置的"加速度"）长度，除以人框高，按段平均 → (n_clips,)。

    kpts：{标注 id: (17, 3) [x, y, 分数]}，predict.py 在处理后的帧上、用参考人框估出的关键点。
    只算三帧里分数都 ≥ min_score 的点。原视频里人在动，本来也不是 0，所以要和原视频比；
    生成的人肢体抖动，或者姿态估计器在伪影上跳来跳去，都会让它变大。
    """
    seqs = [dict() for _ in range(n_clips)]
    for a, k in kpts.items():
        if a in ann_info:
            ci, t, h = ann_info[a]
            seqs[ci][t] = (k, h)
    out = np.full(n_clips, np.nan)
    for ci, seq in enumerate(seqs):
        vals = []
        for t in seq:
            if t - 1 in seq and t + 1 in seq:
                (k0, _), (k1, h), (k2, _) = seq[t - 1], seq[t], seq[t + 1]
                ok = (k0[:, 2] >= min_score) & (k1[:, 2] >= min_score) & (k2[:, 2] >= min_score)
                if ok.any():
                    acc = np.linalg.norm(k2[ok, :2] - 2 * k1[ok, :2] + k0[ok, :2], axis=1)
                    vals.append(acc.mean() / h)
        if vals:
            out[ci] = np.mean(vals)
    return out
