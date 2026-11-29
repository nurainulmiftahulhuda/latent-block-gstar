"""Refit K=1 and K=2 on 2021-2024 (same settings as model selection) and store one-week-ahead predictive draws for 2025."""
import sys, json, numpy as np
sys.argv = ["x", "select", "../data/kalbar_prepared.npz", "../output"]
exec(open("fit_kalbar.py").read().split('if mode == "select":')[0])
T_tr = int((year <= 2024).sum()); Dtr = subset(D, 0, T_tr); out = {}
for K in (1, 2):
    mc, s, el, zk = run_fit(Dtr, K)
    pred = one_step_predictive(s, s["z"], D, T_tr, len(year), K, np.random.default_rng(K), ndraw=500)
    sc = scores(pred, D, T_tr, len(year)); print(K, sc, flush=True)
    out[f"K{K}"] = pred * SCALE
    y = D["Y"][T_tr:] * SCALE
    out[f"crps_district_K{K}"] = np.array([np.mean([crps_sample(pred[:, t, i] * SCALE, y[t, i]) for t in range(y.shape[0])])
                                           for i in range(y.shape[1])])
np.savez("../output/pred2025.npz", y=D["Y"][T_tr:] * SCALE, t0=T_tr, **out)
