"""Monte Carlo study for the latent-block GSTAR. Usage: python3 mc2.py S1 0 2 out.jsonl"""
import sys, json, time
import numpy as np
from glb import simulate, subset, fit, forecast
from truth2 import scenario, Z_TRUE
from kmeans_init import kmeans_labels
from scoring import ari, vi_lb_point, crps_sample

H, K, WU, NS = 8, 3, 300, 300
BLOCK_PARS = ["phi", "rho", "delta", "delta0"]


def score(fc, D, T):
    yobs = D["Y"][T:T + H]
    crps = np.array([[crps_sample(fc[:, h, i], yobs[h, i]) for i in range(yobs.shape[1])] for h in range(H)])
    rmse = np.sqrt(((fc.mean(0) - yobs) ** 2).mean(1))
    return dict(crps_h1=float(crps[0].mean()), crps_h1_4=float(crps[:4].mean()), crps_h1_8=float(crps.mean()),
                rmse_h1=float(rmse[0]), rmse_h1_4=float(np.sqrt((rmse[:4] ** 2).mean())))


def block_summary(s, truth):
    res = {}
    for p in BLOCK_PARS:
        v = np.asarray(s[p]); lo, hi = np.quantile(v, [0.05, 0.95], axis=0)
        res[p] = dict(mean=v.mean(0).tolist(), cover=((lo <= truth[p]) & (truth[p] <= hi)).astype(int).tolist())
    th = np.asarray(s["theta"]); lo, hi = np.quantile(th, [0.05, 0.95], axis=0)
    res["theta"] = dict(mean=th.mean(0).tolist(), cover=((lo <= truth["theta"]) & (truth["theta"] <= hi)).astype(int).tolist())
    return res


def run_rep(name, rep):
    truth, T = scenario(name)
    rng = np.random.default_rng(20_000 * int(name[1]) + rep)
    D = simulate(truth, T + H, rng, z=Z_TRUE)
    Dtr = subset(D, 0, T)
    zk = kmeans_labels(Dtr, K, seed=rep)
    rec = dict(scenario=name, rep=rep, T=T, zero_share=float((D["Y"][:T] == 0).mean()))
    frng = np.random.default_rng(rep)
    t0 = time.time()
    mc2 = fit(Dtr, K, z_fixed=zk, warmup=WU, samples=NS, seed=rep)
    s = {k: np.asarray(v) for k, v in mc2.get_samples().items()}
    rec["two_stage"] = dict(time=time.time() - t0, ari=ari(zk, Z_TRUE), blocks=block_summary(s, truth),
                            **score(forecast(s, np.tile(zk, (len(s["alpha"]), 1)), D, T, H, K, frng), D, T))
    t0 = time.time()
    mc = fit(Dtr, K, z_init=zk, warmup=WU, samples=NS, seed=rep, init_from=mc2)
    s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
    zhat, _ = vi_lb_point(s["z"])
    rec["proposed"] = dict(time=time.time() - t0, ari=ari(zhat, Z_TRUE), zhat=zhat.tolist(),
                           post_true_label=float((s["z"] == Z_TRUE).mean()), blocks=block_summary(s, truth),
                           **score(forecast(s, s["z"], D, T, H, K, frng), D, T))
    t0 = time.time()
    mc = fit(Dtr, 1, warmup=WU, samples=NS, seed=rep)
    s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
    z1 = np.zeros((len(s["alpha"]), D["A"].shape[0]), dtype=int)
    rec["gstar_k1"] = dict(time=time.time() - t0, **score(forecast(s, z1, D, T, H, 1, frng), D, T))
    return rec


if __name__ == "__main__":
    name, r0, r1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    try:
        done = {(j["scenario"], j["rep"]) for j in map(json.loads, open(out))}
    except FileNotFoundError:
        done = set()
    for rep in range(r0, r1 + 1):
        if (name, rep) in done:
            continue
        rec = run_rep(name, rep)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(name, rep, "ARI", round(rec["proposed"]["ari"], 2), "times",
              [round(rec[m]["time"]) for m in ("two_stage", "proposed", "gstar_k1")], flush=True)
