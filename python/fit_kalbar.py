"""Fit the latent-block GSTAR to West Kalimantan.

Usage:
  python3 fit_kalbar.py select  <npz> <outdir>          # K = 1..4 on 2021-2024, one-week-ahead scores on 2025
  python3 fit_kalbar.py final   <npz> <outdir> <K>      # full data, 2 chains, + two-stage benchmark
  python3 fit_kalbar.py sens    <npz> <outdir> <K>      # 2023-2025 only (exact status dates)
"""
import sys, json, time
import numpy as np
from numpyro.diagnostics import summary
from glb import fit, subset, one_step_predictive
from kmeans_init import kmeans_labels
from scoring import vi_lb_point, crps_sample

mode, npz, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
d = dict(np.load(npz, allow_pickle=True))
pos = d["Y"][d["Y"] > 0]
SCALE = float(np.median(pos))                       # Y is analysed in units of its median positive value
D = dict(Y=d["Y"] / SCALE, X=d["X"], I=d["I"], S=d["S"], A=d["A"])
D["yt"] = np.log1p(D["Y"])
year = d["year"]


def scores(draws, D, t0, t1):
    y = D["Y"][t0:t1] * SCALE
    f = draws * SCALE
    crps = np.mean([[crps_sample(f[:, t, i], y[t, i]) for i in range(y.shape[1])] for t in range(y.shape[0])])
    rmse = float(np.sqrt(((f.mean(0) - y) ** 2).mean()))
    lo, hi = np.quantile(f, [0.05, 0.95], axis=0)
    cover = float(((lo <= y) & (y <= hi)).mean())
    return dict(crps=float(crps), rmse=rmse, cover90=cover)


def run_fit(Dsub, K, chains=1, warmup=500, samples=500, seed=0, m=5):
    t0 = time.time()
    if K == 1:
        mc = fit(Dsub, 1, warmup=warmup, samples=samples, chains=chains, seed=seed)
        s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
        s["z"] = np.zeros((len(s["alpha"]), Dsub["A"].shape[0]), dtype=int)
        return mc, s, time.time() - t0, None
    zk = kmeans_labels(Dsub, K, seed=seed)
    mc = fit(Dsub, K, z_init=zk, warmup=warmup, samples=samples, chains=chains, seed=seed, gibbs_m=m)
    s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
    return mc, s, time.time() - t0, zk


if mode == "select":
    T_tr = int((year <= 2024).sum())
    Dtr = subset(D, 0, T_tr)
    res = {}
    for K in (1, 2, 3, 4):
        mc, s, el, zk = run_fit(Dtr, K)
        pred = one_step_predictive(s, s["z"], D, T_tr, len(year), K, np.random.default_rng(K))
        res[K] = dict(time=el, **scores(pred, D, T_tr, len(year)))
        if K > 1:
            zhat, psm = vi_lb_point(s["z"])
            res[K]["zhat"] = zhat.tolist()
            res[K]["sizes"] = np.bincount(zhat, minlength=K).tolist()
        # two-stage benchmark with the same K
        if K > 1:
            mcb = fit(Dtr, K, z_fixed=zk, warmup=500, samples=500, seed=K)
            sb = {k: np.asarray(v) for k, v in mcb.get_samples().items()}
            predb = one_step_predictive(sb, np.tile(zk, (len(sb["alpha"]), 1)), D, T_tr, len(year), K,
                                        np.random.default_rng(10 + K))
            res[K]["two_stage"] = scores(predb, D, T_tr, len(year))
        print(K, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[K].items()}, flush=True)
    json.dump(res, open(f"{outdir}/kalbar_select.json", "w"), indent=1)

elif mode in ("final", "sens"):
    K = int(sys.argv[4])
    Dsub = D if mode == "final" else subset(D, int((year < 2023).sum()), len(year))
    mc, s, el, zk = run_fit(Dsub, K, chains=4, warmup=2000, samples=10000, seed=11, m=Dsub["A"].shape[0])
    grp = mc.get_samples(group_by_chain=True)
    summ = summary({k: v for k, v in grp.items() if k != "z"})
    zhat, psm = vi_lb_point(s["z"])
    out = dict(K=K, time=el, scale=SCALE, zhat=zhat.tolist(), names=d["names"].tolist(),
               membership_prob=[np.bincount(s["z"][:, i], minlength=K).tolist() for i in range(s["z"].shape[1])],
               max_rhat=float(max(np.max(np.atleast_1d(v["r_hat"])) for v in summ.values())),
               min_ess=float(min(np.min(np.atleast_1d(v["n_eff"])) for v in summ.values())))
    for k in ["alpha", "phi", "rho", "delta", "alpha0", "delta0", "phi0", "rho0", "beta", "beta0", "kappa", "theta"]:
        v = np.asarray(s[k])
        out[k] = dict(mean=np.atleast_1d(v.mean(0)).tolist(),
                      q05=np.atleast_1d(np.quantile(v, 0.05, axis=0)).tolist(),
                      q95=np.atleast_1d(np.quantile(v, 0.95, axis=0)).tolist())
    np.savez(f"{outdir}/kalbar_{mode}_K{K}_samples.npz", **{k: np.asarray(v) for k, v in s.items()}, psm=psm)
    json.dump(out, open(f"{outdir}/kalbar_{mode}_K{K}.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("K", "time", "zhat", "max_rhat", "min_ess")}))
