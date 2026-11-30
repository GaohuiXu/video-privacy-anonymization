"""身份指标：同源 / 跨段·对原视频 / 跨段·对生成 / 会话内，逐段 AUC 与 top-1。

AUC 口径与 bench/probe_metrics.py 的 retrieval 相同：对每个查询，真匹配相似度高于冒名者的比例，
并列记 0.5；同源 1 个正例，跨段 2 个正例（60 段、同一人 3 段时），会话内 1 个正例。
"""
import numpy as np

from pipeline import metrics_video as V


def retrieval(query, gallery, pos, exclude=None):
    """每行一次查询；query/gallery 已 L2 归一化，相似度 = 余弦。

    返回 rank（1 起，并列乐观）、rr、auc（真匹配 vs 冒名者的 P(sim_pos > sim_neg)，并列 0.5）、n_pos。
    """
    Q, G = len(query), len(gallery)
    pos = np.asarray(pos, bool)
    exclude = np.zeros((Q, G), bool) if exclude is None else np.asarray(exclude, bool)
    ok_q = ~np.isnan(query).any(1)
    ok_g = ~np.isnan(gallery).any(1)
    S = np.full((Q, G), np.nan)
    if ok_q.any() and ok_g.any():
        S[np.ix_(ok_q, ok_g)] = query[ok_q] @ gallery[ok_g].T
    rank = np.full(Q, np.nan)
    auc = np.full(Q, np.nan)
    n_pos = np.zeros(Q, int)
    for i in range(Q):
        p = pos[i] & ~exclude[i] & ok_g
        neg = ~pos[i] & ~exclude[i] & ok_g
        n_pos[i] = int(p.sum())
        if not p.any() or not neg.any() or not ok_q[i]:
            continue
        s = S[i]
        best = np.nanmax(s[p])
        if not np.isfinite(best):
            continue
        rank[i] = 1.0 + float(np.sum(s[neg] > best))
        pv = s[p][:, None]
        nv = s[neg][None, :]
        gt = pv > nv
        eq = pv == nv
        auc[i] = (float(gt.sum()) + 0.5 * float(eq.sum())) / gt.size
    return {"rank": rank, "auc": auc, "n_pos": n_pos}


def _tracks(emb, ann_ids, ds):
    return {part: V.track_features(emb, ann_ids, ds.ann_info, ds.n_clips, part, n_frames=ds.n_frames)
            for part in ("all", "first", "second")}


def per_clip_identity(ds, run_specs, channels=("body_fg", "body_in", "dino"), tasks=("same", "cross_raw", "cross_gen", "within")):
    """→ per_clip[recipe][(channel, task)] = {"auc": (n_clips,), "top1": (n_clips,)}（3 个种子逐段平均）。

    run_specs: {recipe: [{"seed":0,"old":dir,"new":dir_or_None}, ...]}
    """
    raw = {ch: _tracks(*ds.load_raw(ch), ds) for ch in channels}
    eye = np.eye(ds.n_clips, dtype=bool)
    same_person = (ds.subjects[:, None] == ds.subjects[None, :]) & ~eye

    per_clip, per_seed = {}, {}
    for recipe, seeds in run_specs.items():
        seed_records = []
        for spec in seeds:
            rec = {}
            for ch in channels:
                gen = _tracks(*ds.load_run_channel(spec, ch), ds)
                spec_tasks = {
                    "same": (gen["all"], raw[ch]["all"], eye, None),
                    "cross_raw": (gen["all"], raw[ch]["all"], same_person, eye),
                    "cross_gen": (gen["all"], gen["all"], same_person, eye),
                    "within": (gen["first"], gen["second"], eye, None),
                }
                for task in tasks:
                    q, g, pos, exc = spec_tasks[task]
                    r = retrieval(q, g, pos, exc)
                    rec[(ch, task)] = {
                        "auc": r["auc"],
                        "top1": np.where(np.isnan(r["rank"]), np.nan, (r["rank"] == 1).astype(float)),
                        "rank": r["rank"],
                    }
            seed_records.append(rec)
        per_seed[recipe] = {spec["seed"]: {
            key: {m: float(np.nanmean(rec[key][m])) for m in ("auc", "top1")}
            for key in seed_records[0]} for spec, rec in zip(seeds, seed_records)}
        per_clip[recipe] = {}
        for key in seed_records[0]:
            per_clip[recipe][key] = {
                m: np.nanmean(np.stack([rec[key][m] for rec in seed_records]), axis=0)
                for m in ("auc", "top1")}
    return {"per_clip": per_clip, "per_seed": per_seed, "raw": raw}


def random_levels(ds, tasks=("same", "cross_raw", "cross_gen", "within")):
    """60 段闭集随机水平：同源/会话内 1/60，跨段 2/59（每人 3 段）。"""
    n = ds.n_clips
    out = {}
    for task in tasks:
        out[task] = 1.0 / n if task in ("same", "within") else float(np.mean(
            [(np.sum(ds.subjects == s) - 1) / (n - 1) for s in ds.subjects]))
    return out
