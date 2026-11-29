"""Partition and forecast scores: adjusted Rand index, VI-lower-bound point partition, sample CRPS."""
import numpy as np


def ari(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ct = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(ct, (a, b), 1)
    c2 = lambda x: x * (x - 1) / 2
    sij, si, sj, n = c2(ct).sum(), c2(ct.sum(1)).sum(), c2(ct.sum(0)).sum(), c2(len(a))
    e = si * sj / n
    return float((sij - e) / (0.5 * (si + sj) - e)) if (0.5 * (si + sj) - e) != 0 else 1.0


def vi_lb_point(zs):
    """Partition among the draws minimising the lower bound of posterior expected VI
    (Wade and Ghahramani, 2018)."""
    psm = (zs[:, :, None] == zs[:, None, :]).mean(0)
    cands = np.unique(zs, axis=0)
    best, bz = np.inf, None
    for c in cands:
        same = (c[:, None] == c[None, :]).astype(float)
        val = (np.log2(same.sum(1)) - 2 * np.log2((same * psm).sum(1)) + np.log2(psm.sum(1))).mean()
        if val < best:
            best, bz = val, c
    return bz, psm


def crps_sample(draws, y):
    x = np.sort(draws)
    m = len(x)
    term1 = np.abs(x - y).mean()
    term2 = (2 * np.arange(1, m + 1) - m - 1) @ x / (m * m)
    return term1 - term2
