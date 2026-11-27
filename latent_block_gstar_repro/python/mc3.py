"""Additional Monte Carlo scenarios for the latent-block GSTAR.
S5: N = 30 districts (5 x 6 lattice), baseline parameters, K = 3 non-contiguous blocks.
S6: no block structure: every district has the same coefficients and Theta = 0; the model is fitted with K = 3.
Usage: python3 mc3.py S5 0 99 out.jsonl"""
import sys, json, time
import numpy as np
from glb import simulate, subset, fit, forecast
from truth2 import BASE, Z_TRUE
from kmeans_init import kmeans_labels
from scoring import ari, vi_lb_point
from mc2 import score, block_summary, H, K, WU, NS

_R = Z_TRUE.reshape(5, 3)
Z30 = np.hstack([_R, (_R[::-1] + 1) % 3]).ravel()   # second half: rows reversed, labels shifted; largest same-block patch has 3 districts
BLOCK_KEYS = ["alpha", "phi", "rho", "delta", "alpha0", "delta0"]


def scenario3(name):
    t = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in BASE.items()}
    if name == "S5":
        return t, 156, Z30, (5, 6), 10
    if name == "S6":
        for k in BLOCK_KEYS:
            t[k] = np.full(3, t[k].mean())
        t["alpha"] = t["alpha"] + np.array([-1e-3, 0.0, 1e-3])     # strictly ordered, numerically equal
        t["theta"] = np.zeros(6)
        return t, 156, Z_TRUE, (5, 3), 5
    raise ValueError(name)


def run_rep(name, rep):
    truth, T, z, (nr, nc), m = scenario3(name)
    rng = np.random.default_rng(30_000 * int(name[1]) + rep)
    D = simulate(truth, T + H, rng, z=z, nrow=nr, ncol=nc)
    Dtr = subset(D, 0, T)
    zk = kmeans_labels(Dtr, K, seed=rep)
    rec = dict(scenario=name, rep=rep, T=T, N=int(len(z)), zero_share=float((D["Y"][:T] == 0).mean()))
    frng = np.random.default_rng(rep)
    t0 = time.time()
    mc2 = fit(Dtr, K, z_fixed=zk, warmup=WU, samples=NS, seed=rep)
    s = {k: np.asarray(v) for k, v in mc2.get_samples().items()}
    rec["two_stage"] = dict(time=time.time() - t0, ari=ari(zk, z), blocks=block_summary(s, truth),
                            **score(forecast(s, np.tile(zk, (len(s["alpha"]), 1)), D, T, H, K, frng), D, T))
    t0 = time.time()
    mc = fit(Dtr, K, z_init=zk, warmup=WU, samples=NS, seed=rep, init_from=mc2, gibbs_m=m)
    s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
    zhat, _ = vi_lb_point(s["z"])
    spread = {k: float(np.ptp(np.asarray(s[k]).mean(0))) for k in ["phi", "rho", "delta", "alpha0", "delta0"]}
    rec["proposed"] = dict(time=time.time() - t0, ari=ari(zhat, z), zhat=zhat.tolist(),
                           n_blocks=int(len(np.unique(zhat))), spread=spread,
                           post_true_label=float((s["z"] == z).mean()), blocks=block_summary(s, truth),
                           **score(forecast(s, s["z"], D, T, H, K, frng), D, T))
    t0 = time.time()
    mc = fit(Dtr, 1, warmup=WU, samples=NS, seed=rep)
    s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
    z1 = np.zeros((len(s["alpha"]), D["A"].shape[0]), dtype=int)
    rec["gstar_k1"] = dict(time=time.time() - t0, **score(forecast(s, z1, D, T, H, 1, frng), D, T))
    if name == "S6":   # coverage of the common values by the single-block fit
        rec["gstar_k1"]["cover"] = {k: int(np.quantile(np.asarray(s[k])[:, 0], .05) <= truth[k][0] <= np.quantile(np.asarray(s[k])[:, 0], .95))
                                    for k in ["phi", "rho", "delta", "delta0"]}
    return rec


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
            rec = run_rep(name, rep)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(name, rep, "ARI", round(rec["proposed"]["ari"], 2), "blocks", rec["proposed"]["n_blocks"],
                  "times", [round(rec[k]["time"]) for k in ("two_stage", "proposed", "gstar_k1")], flush=True)
