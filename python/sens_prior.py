"""Prior sensitivity (Appendix B): refit K = 2 with wider priors. Usage: python3 sens_prior.py theta|delta ../output/prior/sens_prior_theta.json"""
import sys, json, numpy as np
from numpyro.diagnostics import summary
import glb
from glb import fit
from kmeans_init import kmeans_labels
from scoring import vi_lb_point
which, out = sys.argv[1], sys.argv[2]
if which == "theta":
    glb.PRIOR["theta_sd"] = 2.5
else:
    glb.PRIOR["delta_sd"] = 2.5
d = dict(np.load("../data/kalbar_prepared.npz", allow_pickle=True))
SCALE = float(np.median(d["Y"][d["Y"] > 0]))
D = dict(Y=d["Y"] / SCALE, X=d["X"], I=d["I"], S=d["S"], A=d["A"]); D["yt"] = np.log1p(D["Y"])
zk = kmeans_labels(D, 2, seed=7)
mc = fit(D, 2, z_init=zk, warmup=1500, samples=4000, chains=4, seed=13, gibbs_m=14)
g = mc.get_samples(group_by_chain=True); s = mc.get_samples()
summ = summary({k: v for k, v in g.items() if k != "z"})
zhat, _ = vi_lb_point(np.asarray(s["z"]))
res = dict(prior=dict(glb.PRIOR), zhat=zhat.tolist(),
           p_block2=np.asarray(s["z"]).mean(0).round(3).tolist(),
           max_rhat=float(max(np.max(np.atleast_1d(v["r_hat"])) for v in summ.values())))
for k in ["phi", "rho", "delta", "delta0", "theta", "alpha0"]:
    v = np.asarray(s[k]); res[k] = dict(mean=v.mean(0).round(3).tolist(), q05=np.quantile(v, .05, 0).round(3).tolist(),
                                       q95=np.quantile(v, .95, 0).round(3).tolist())
json.dump(res, open(out, "w"), indent=1); print(json.dumps({k: res[k] for k in ("prior", "zhat", "max_rhat")}))
