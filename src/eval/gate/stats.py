"""按人聚类的配对 bootstrap、单侧界与 Holm 校正。

每个人有 3 段；重采样人时带上他的全部 3 段（段内相关不被当成独立样本）。
R1–R4 各自对 R0 使用同一组重采样人索引（配对）。
"""
import numpy as np


def paired_cluster_bootstrap(a, b, subjects, n_boot=10000, seed=0):
    """a、b 逐段（或逐人）配对；返回 (点估计差, bootstrap 差分布)。

    subjects 与 a/b 等长。按 subjects 的唯一值做整簇重采样。
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    subjects = np.asarray(subjects)
    uniq = sorted(set(subjects.tolist()))
    idx = {u: np.where(subjects == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, float)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ids = np.concatenate([idx[uniq[j]] for j in pick])
        diffs[i] = np.nanmean(a[ids]) - np.nanmean(b[ids])
    point = float(np.nanmean(a) - np.nanmean(b))
    return point, diffs


def one_sided(diffs, threshold, side):
    """side='upper'：H1 为差 < threshold（隐私）；side='lower'：H1 为差 > threshold（效用/KD）。"""
    diffs = np.asarray(diffs, float)
    if side == "upper":
        return {"upper_95": float(np.nanquantile(diffs, 0.95)),
                "p_vs_threshold": float(np.nanmean(diffs >= threshold))}
    return {"lower_95": float(np.nanquantile(diffs, 0.05)),
            "p_vs_threshold": float(np.nanmean(diffs <= threshold))}


def holm(pvals):
    """Holm step-down；输入 dict，返回同键的校正后 p。"""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
