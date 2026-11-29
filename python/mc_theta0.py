"""Monte Carlo: latent-block GSTAR with Theta fixed at 0, on the same simulated data sets as mc2.py.
Usage: python3 mc_theta0.py S1 0 99 out.jsonl"""
import sys, json, time
import numpy as np
import glb
glb.PRIOR["theta_zero"] = True
from glb import simulate, subset, fit, forecast
from truth2 import scenario, Z_TRUE
from kmeans_init import kmeans_labels
from scoring import ari, vi_lb_point
from mc2 import score, block_summary, H, K, WU, NS


def run_rep(name, rep):
    truth, T = scenario(name)
    rng = np.random.default_rng(20_000 * int(name[1]) + rep)      # same seed as mc2.py -> same data
    D = simulate(truth, T + H, rng, z=Z_TRUE)
    Dtr = subset(D, 0, T)
    zk = kmeans_labels(Dtr, K, seed=rep)
    frng = np.random.default_rng(10_000 + rep)
    t0 = time.time()
    init = fit(Dtr, K, z_fixed=zk, warmup=WU, samples=NS, seed=rep)
    mc = fit(Dtr, K, z_init=zk, warmup=WU, samples=NS, seed=rep, init_from=init)
    s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
    zhat, _ = vi_lb_point(s["z"])
    return dict(scenario=name, rep=rep, T=T, theta0=dict(
        time=time.time() - t0, ari=ari(zhat, Z_TRUE), zhat=zhat.tolist(), blocks=block_summary(s, truth),
        **score(forecast(s, s["z"], D, T, H, K, frng), D, T)))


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
            print(name, rep, "ARI", round(rec["theta0"]["ari"], 2), "time", round(rec["theta0"]["time"]), flush=True)
