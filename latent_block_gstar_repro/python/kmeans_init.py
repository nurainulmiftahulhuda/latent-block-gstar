import numpy as np
from scipy.cluster.vq import kmeans2
def kmeans_labels(D, K, seed=0):
    yt = D["yt"]
    f = np.column_stack([yt.mean(0), (D["Y"] == 0).mean(0),
                         [np.corrcoef(yt[:-1, i], yt[1:, i])[0, 1] for i in range(yt.shape[1])]])
    f = (f - f.mean(0)) / f.std(0)
    best = None
    for s in range(10):
        c, lab = kmeans2(f, K, seed=seed + s, minit="++")
        inertia = ((f - c[lab]) ** 2).sum()
        if len(np.unique(lab)) == K and (best is None or inertia < best[0]):
            best = (inertia, lab)
    lab = best[1]
    order = np.argsort([yt[:, lab == k].mean() for k in range(K)])   # match ordered alpha
    return np.argsort(order)[lab]
