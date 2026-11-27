"""K = 3, West Kalimantan: (i) log-likelihood of each chain of the earlier run; (ii) a longer four-chain run
started from the partition on which three of the four earlier chains agreed; (iii) the same longer run from
k-means starts with different seeds, to see whether the second mode is found again and how it compares."""
import sys, json, numpy as np
sys.argv = ["x", "final", "../data/kalbar_prepared.npz", "../output"]
exec(open("fit_kalbar.py").read().split('if mode == "select":')[0])
import jax.numpy as jnp
from glb import build, loglik, to_jax
from numpyro.diagnostics import summary
Dj = to_jax(D); K = 3; N = D["A"].shape[0]

def chain_ll(samples, nchain, thin=100):
    n = len(samples["z"]) // nchain; out = []
    for c in range(nchain):
        vals = []
        for t in range(c * n, (c + 1) * n, thin):
            s = {k: jnp.asarray(v[t]) for k, v in samples.items() if k not in ("psm",)}
            vals.append(float(loglik(jnp.asarray(samples["z"][t]), build(s, K), Dj)))
        out.append(float(np.mean(vals)))
    return out

old = dict(np.load("../output/kalbar_final_K3_samples.npz"))
res = {"old_chain_loglik": chain_ll(old, 4)}
print("old chains loglik", res["old_chain_loglik"], flush=True)

zstar = np.array([2, 1, 0, 2, 0, 0, 1, 2, 2, 2, 2, 2, 1, 2])

def run(label, z0, seed):
    init = fit(D, K, z_fixed=z0, warmup=1000, samples=1000, seed=seed)
    mc = fit(D, K, z_init=z0, warmup=4000, samples=10000, chains=4, seed=seed, init_from=init, gibbs_m=N)
    s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
    grp = mc.get_samples(group_by_chain=True)
    summ = summary({k: v for k, v in grp.items() if k != "z"})
    zhat, psm = vi_lb_point(s["z"])
    n = len(s["z"]) // 4
    r = dict(zhat=zhat.tolist(),
             max_rhat=float(max(np.max(np.atleast_1d(v["r_hat"])) for v in summ.values())),
             min_ess=float(min(np.min(np.atleast_1d(v["n_eff"])) for v in summ.values())),
             rhat={k: float(np.max(np.atleast_1d(v["r_hat"]))) for k, v in summ.items()},
             chain_zhat=[vi_lb_point(s["z"][c * n:(c + 1) * n])[0].tolist() for c in range(4)],
             membership=[np.bincount(s["z"][:, i], minlength=K).tolist() for i in range(N)],
             chain_loglik=chain_ll(s, 4))
    for k in ["alpha", "phi", "rho", "delta", "alpha0", "delta0", "phi0", "rho0", "beta", "beta0", "kappa", "theta"]:
        v = np.asarray(s[k]); r[k] = dict(mean=np.atleast_1d(v.mean(0)).tolist(),
                                          q05=np.atleast_1d(np.quantile(v, .05, 0)).tolist(), q95=np.atleast_1d(np.quantile(v, .95, 0)).tolist())
    res[label] = r
    np.savez(f"../output/k3_{label}_samples.npz", **s, psm=psm)
    json.dump(res, open("../output/k3_converge.json", "w"), indent=1)
    print(label, r["max_rhat"], r["min_ess"], r["zhat"], r["chain_loglik"], flush=True)

run("consensus_start", zstar, 21)
# second-mode partition seen in the earlier run (Kapuas Hulu in block 1, Sintang in block 2)
zalt = zstar.copy(); zalt[1] = 0; zalt[13] = 1
run("altmode_start", zalt, 22)
