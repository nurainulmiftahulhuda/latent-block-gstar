"""Longer K = 3 run: four chains from the given start partition, 4000 warm-up and 30000 retained iterations."""
import sys, json, numpy as np
label = sys.argv[1]
sys.argv = ["x", "final", "../data/kalbar_prepared.npz", "../output"]
exec(open("fit_kalbar.py").read().split('if mode == "select":')[0])
K = 3; N = D["A"].shape[0]
zstar = np.array([2, 1, 0, 2, 0, 0, 1, 2, 2, 2, 2, 2, 1, 2])
z0 = zstar.copy()
if label == "alt": z0[1] = 0; z0[13] = 1
seed = 31 if label == "cons" else 32
init = fit(D, K, z_fixed=z0, warmup=1000, samples=1000, seed=seed)
mc = fit(D, K, z_init=z0, warmup=4000, samples=30000, chains=4, seed=seed, init_from=init, gibbs_m=N)
s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
np.savez(f"../output/k3long_{label}_samples.npz", **s)
print("done", label, flush=True)
