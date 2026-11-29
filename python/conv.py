"""Convergence diagnostics across simulated data sets: four chains per data set, each started from a
different partition (k-means with a different seed, then 20% of labels reassigned at random).
Reports split R-hat and bulk ESS for the continuous parameters and agreement of the chains' point partitions.
Usage: python3 conv.py S1 S2 ... r0 r1 out.jsonl"""
import sys, json, time
import numpy as np
from numpyro.diagnostics import summary
from glb import simulate, subset, fit
from truth2 import scenario, Z_TRUE
from kmeans_init import kmeans_labels
from scoring import ari, vi_lb_point
from mc2 import H, K, WU, NS
from mc3 import scenario3

CHAINS = 4


def data(name, rep):
    if name in ("S5", "S6"):
        truth, T, z, (nr, nc), m = scenario3(name)
        D = simulate(truth, T + H, np.random.default_rng(30_000 * int(name[1]) + rep), z=z, nrow=nr, ncol=nc)
    else:
        truth, T = scenario(name); z, m = Z_TRUE, 5
        D = simulate(truth, T + H, np.random.default_rng(20_000 * int(name[1]) + rep), z=z)
    return subset(D, 0, T), z, m


def run(name, rep):
    D, z, m = data(name, rep)
    N = len(z); rng = np.random.default_rng(777 + rep)
    zk = kmeans_labels(D, K, seed=rep)
    t0 = time.time()
    init = fit(D, K, z_fixed=zk, warmup=WU, samples=NS, seed=rep)
    draws, zhats, starts = [], [], []
    for c in range(CHAINS):
        z0 = kmeans_labels(D, K, seed=1000 * c + rep).copy()
        flip = rng.choice(N, max(1, N // 5), replace=False); z0[flip] = rng.integers(0, K, len(flip))
        starts.append(z0.tolist())
        mc = fit(D, K, z_init=z0, warmup=WU, samples=NS, seed=100 * c + rep, init_from=init, gibbs_m=m)
        s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
        draws.append(s); zhats.append(vi_lb_point(s["z"])[0])
    keys = [k for k in draws[0] if k not in ("z", "pi", "u", "v")]
    stacked = {k: np.stack([d[k] for d in draws]) for k in keys}
    summ = summary(stacked)
    rhat = {k: float(np.max(np.atleast_1d(v["r_hat"]))) for k, v in summ.items()}
    ess = {k: float(np.min(np.atleast_1d(v["n_eff"]))) for k, v in summ.items()}
    pair = [ari(zhats[a], zhats[b]) for a in range(CHAINS) for b in range(a + 1, CHAINS)]
    return dict(scenario=name, rep=rep, time=time.time() - t0, max_rhat=max(rhat.values()), min_ess=min(ess.values()),
                rhat=rhat, ess=ess, min_pairwise_ari=min(pair), ari_true=[ari(zh, z) for zh in zhats],
                start_ari=[ari(np.array(s0), z) for s0 in starts])


if __name__ == "__main__":
    out = sys.argv[-1]
    try:
        done = {(j["scenario"], j["rep"]) for j in map(json.loads, open(out))}
    except FileNotFoundError:
        done = set()
    for name in sys.argv[1:-3]:
        for rep in range(int(sys.argv[-3]), int(sys.argv[-2]) + 1):
            if (name, rep) in done:
                continue
            rec = run(name, rep)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(name, rep, "Rhat", round(rec["max_rhat"], 3), "ESS", round(rec["min_ess"]),
                  "minARI", round(rec["min_pairwise_ari"], 2), "time", round(rec["time"]), flush=True)
