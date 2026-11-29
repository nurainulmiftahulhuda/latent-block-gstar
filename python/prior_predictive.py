"""Prior predictive check (Appendix A): simulate West Kalimantan series from the priors (K = 2)
using the observed covariates, emergency status, season and adjacency, and compare summaries
with the data."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

rng = np.random.default_rng(2026)
d = dict(np.load("../data/kalbar_prepared.npz", allow_pickle=True))
Yobs = d["Y"]; SCALE = float(np.median(Yobs[Yobs > 0]))
X, I, S, A = d["X"], d["I"], d["S"], d["A"]
T, N = Yobs.shape; K = 2; q = X.shape[-1]


def draw_prior():
    while True:
        alpha = np.sort(rng.normal(0, 2.5, K))
        phi, rho = rng.normal(0, 0.5, K), rng.normal(0, 0.5, K)
        if np.all(np.abs(phi) + np.abs(rho) < 1):
            break
    th = np.zeros((K, K)); th[~np.eye(K, dtype=bool)] = rng.normal(0, 1, K * (K - 1))
    return dict(alpha=alpha, phi=phi, rho=rho, delta=rng.normal(0, 1, K), beta=rng.normal(0, 1, q),
                eta=rng.normal(0, 1, 4), alpha0=rng.normal(0, 2.5, K), phi0=rng.normal(), rho0=rng.normal(),
                delta0=rng.normal(0, 1, K), beta0=rng.normal(0, 1, q), eta0=rng.normal(0, 1, 4),
                kappa=rng.gamma(2, 1), theta=th, z=rng.choice(K, N, p=rng.dirichlet(np.ones(K))))


def simulate(p):
    z = p["z"]; Wn = A * np.exp(p["theta"][z][:, z]); W = Wn / Wn.sum(1, keepdims=True)
    Y = np.zeros((T, N)); lag = np.zeros(N)
    for t in range(T):
        slag = W @ lag
        logmu = (p["alpha"][z] + p["phi"][z] * lag + p["rho"][z] * slag + X[t] @ p["beta"]
                 + S[t] @ p["eta"] + p["delta"][z] * I[t])
        lp = (p["alpha0"][z] + p["phi0"] * lag + p["rho0"] * slag + X[t] @ p["beta0"]
              + S[t] @ p["eta0"] + p["delta0"][z] * I[t])
        occ = rng.uniform(size=N) < 1 / (1 + np.exp(-np.clip(lp, -30, 30)))
        mu = np.exp(np.clip(logmu, -30, 30))
        Y[t] = np.where(occ, rng.gamma(p["kappa"], mu / p["kappa"]), 0.0)
        lag = np.log1p(Y[t])
    return Y * SCALE


def summ(Y):
    pos = Y[Y > 0]
    return dict(zero=float((Y == 0).mean()), q95=float(np.quantile(pos, 0.95)) if len(pos) else 0.0,
                mx=float(Y.max()))


sims = [summ(simulate(draw_prior())) for _ in range(1000)]
obs = summ(Yobs)
out = {"observed": obs}
for k in ["zero", "q95", "mx"]:
    v = np.array([s[k] for s in sims])
    out[k] = dict(q05=float(np.quantile(v, .05)), q50=float(np.median(v)), q95=float(np.quantile(v, .95)),
                  frac_below_obs=float((v < obs[k]).mean()))
json.dump(out, open("../output/prior/prior_predictive.json", "w"), indent=1)
print(json.dumps(out, indent=1))

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
labs = [("zero", "share of zero district-weeks", False), ("q95", "95th percentile of positive FRP (MW)", True),
        ("mx", "maximum FRP (MW)", True)]
for a, (k, lab, lg) in zip(ax, labs):
    v = np.array([s[k] for s in sims])
    if lg:
        v = np.log10(np.maximum(v, 1e-2)); a.axvline(np.log10(obs[k]), color="#E45756", lw=2)
        a.set_xlabel(r"$\log_{10}$ " + lab, fontsize=8)
    else:
        a.axvline(obs[k], color="#E45756", lw=2); a.set_xlabel(lab, fontsize=8)
    a.hist(v, bins=40, color="#4C78A8", alpha=0.8)
    a.tick_params(labelsize=7)
ax[0].set_ylabel("prior draws", fontsize=8)
for a, l in zip(ax, "abc"):
    a.set_title(f"({l})", fontsize=9, loc="left")
plt.tight_layout(); plt.savefig("../output/figures/fig_prior_predictive.png", dpi=200)
