"""Competing model: latent-block GSTAR with Theta fixed at 0 (contiguity weights), West Kalimantan.
(i) fit to 2021-2024 with the model-selection settings, one-week-ahead CRPS for 2025;
(ii) fit to 2021-2025 for the partition and block parameters."""
import sys, json, numpy as np
sys.argv = ["x", "select", "../data/kalbar_prepared.npz", "../output"]
exec(open("fit_kalbar.py").read().split('if mode == "select":')[0])
import glb; glb.PRIOR["theta_zero"] = True
out = {}
T_tr = int((year <= 2024).sum()); Dtr = subset(D, 0, T_tr)
for K in (2, 3):
    mc, s, el, zk = run_fit(Dtr, K)
    pred = one_step_predictive(s, s["z"], D, T_tr, len(year), K, np.random.default_rng(K))
    zhat, _ = vi_lb_point(s["z"])
    out[f"select_K{K}"] = dict(time=el, zhat=zhat.tolist(), **scores(pred, D, T_tr, len(year)))
    print(K, out[f"select_K{K}"], flush=True)
mc, s, el, zk = run_fit(D, 2, chains=2, warmup=1000, samples=2000, seed=11, m=D["A"].shape[0])
zhat, psm = vi_lb_point(s["z"])
summ = {}
for k in ("alpha", "phi", "rho", "delta", "alpha0", "delta0", "phi0", "rho0", "beta", "beta0", "kappa"):
    v = np.asarray(s[k]); summ[k] = dict(mean=v.mean(0).tolist(), q05=np.quantile(v, .05, 0).tolist(), q95=np.quantile(v, .95, 0).tolist())
out["final_K2"] = dict(time=el, zhat=zhat.tolist(), membership=psm.diagonal().tolist() if psm.ndim == 2 else None,
                       post_same_as_zhat=[float((s["z"][:, i][:, None] == s["z"]).mean()) for i in range(1)], pars=summ)
json.dump(out, open("../output/theta0.json", "w"), indent=1)
print("final zhat", zhat.tolist(), flush=True)
