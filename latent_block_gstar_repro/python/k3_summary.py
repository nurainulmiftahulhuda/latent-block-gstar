"""Pool the two long K = 3 runs (8 chains) into the same output format as fit_kalbar.py final."""
import json, numpy as np
from numpyro.diagnostics import summary
from scoring import vi_lb_point
a = dict(np.load("../output/k3long_cons_samples.npz")); b = dict(np.load("../output/k3long_alt_samples.npz"))
keys = [k for k in a if k not in ("z", "u", "v", "pi")]
grp = lambda s: {k: s[k].reshape(4, len(s["z"]) // 4, *s[k].shape[1:]) for k in keys}
ga, gb = grp(a), grp(b)
summ = summary({k: np.concatenate([ga[k], gb[k]]) for k in keys})
s = {k: np.concatenate([a[k], b[k]]) for k in a}
zhat, psm = vi_lb_point(s["z"][::5])
names = json.load(open("../output/kalbar_final_K3.json"))["names"]
out = dict(K=3, chains=8, zhat=zhat.tolist(), names=names,
           membership_prob=[np.bincount(s["z"][:, i], minlength=3).tolist() for i in range(14)],
           max_rhat=float(max(np.max(np.atleast_1d(v["r_hat"])) for v in summ.values())),
           min_ess=float(min(np.min(np.atleast_1d(v["n_eff"])) for v in summ.values())),
           rhat={k: float(np.max(np.atleast_1d(v["r_hat"]))) for k, v in summ.items()},
           ess={k: float(np.min(np.atleast_1d(v["n_eff"]))) for k, v in summ.items()})
for k in ["alpha", "phi", "rho", "delta", "alpha0", "delta0", "phi0", "rho0", "beta", "beta0", "kappa", "theta"]:
    v = np.asarray(s[k]); out[k] = dict(mean=np.atleast_1d(v.mean(0)).tolist(), q05=np.atleast_1d(np.quantile(v, .05, 0)).tolist(),
                                        q95=np.atleast_1d(np.quantile(v, .95, 0)).tolist())
json.dump(out, open("../output/kalbar_long_K3.json", "w"), indent=1)
thin = {k: v[::10] for k, v in s.items()}
np.savez("../output/kalbar_long_K3_samples.npz", **thin, psm=psm)
print(out["max_rhat"], out["min_ess"], out["zhat"], {k: round(v, 3) for k, v in out["rhat"].items()})
