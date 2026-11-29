"""Latent-block GSTAR (no edge component).

Node component: hurdle-Gamma with block-specific GSTAR intensity and occurrence intercepts.
Spatial weights: w_ij(z) = a_ij exp(theta[z_i, z_j]) / sum_m a_im exp(theta[z_i, z_m]),
with theta[k, k] = 0 (a same-block neighbour is the reference) and free off-diagonal entries,
so theta[k, l] is the log weight a block-k district gives a block-l neighbour relative to a
same-block neighbour. theta need not be symmetric.
Labels z: random-scan Gibbs by exact enumeration over K.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import random, lax
from jax.scipy.special import gammaln
import numpyro
import numpyro.distributions as dist
from numpyro.distributions import constraints
from numpyro.infer import MCMC, NUTS, HMCGibbs, init_to_value

jax.config.update("jax_enable_x64", True)
PERIOD = 52.18
PRIOR = {"theta_sd": 1.0, "delta_sd": 1.0, "theta_zero": False}   # theta_zero: fix Theta = 0 (contiguity weights)   # prior scales (changed in the sensitivity analysis)


def offdiag(vec, K):
    M = jnp.zeros((K, K))
    if K == 1:
        return M
    idx = np.where(~np.eye(K, dtype=bool))
    return M.at[idx].set(vec)


def lattice(nrow, ncol):
    N = nrow * ncol
    A = np.zeros((N, N))
    for r in range(nrow):
        for c in range(ncol):
            i = r * ncol + c
            if c + 1 < ncol:
                A[i, i + 1] = A[i + 1, i] = 1
            if r + 1 < nrow:
                A[i, i + ncol] = A[i + ncol, i] = 1
    return A


def phi_rho(u, v):
    rho = jnp.tanh(u)
    return (1 - jnp.abs(rho)) * jnp.tanh(v), rho


def build(s, K):
    phi, rho = phi_rho(s["u"], s["v"])
    out = dict(alpha=s["alpha"], phi=phi, rho=rho, delta=s["delta"], beta=s["beta"], eta=s["eta"],
               alpha0=s["alpha0"], phi0=s["phi0"], rho0=s["rho0"], delta0=s["delta0"],
               beta0=s["beta0"], eta0=s["eta0"], kappa=s["kappa"])
    out["theta"] = offdiag(s["theta"], K) if (K > 1 and "theta" in s) else jnp.zeros((K, K))
    return out


def weights(z, Th, A):
    Wn = A * jnp.exp(Th[z][:, z])
    return Wn / Wn.sum(1, keepdims=True)


def node_terms(z, p, D):
    """Log-likelihood contributions, array (T-1, N)."""
    W = weights(z, p["theta"], D["A"])
    lag = D["yt"][:-1]
    slag = lag @ W.T
    Y, X, I, S = D["Y"][1:], D["X"][1:], D["I"][1:], D["S"][1:]
    logmu = (p["alpha"][z] + p["phi"][z] * lag + p["rho"][z] * slag + X @ p["beta"]
             + (S @ p["eta"])[:, None] + p["delta"][z] * I)
    lp = (p["alpha0"][z] + p["phi0"] * lag + p["rho0"] * slag + X @ p["beta0"]
          + (S @ p["eta0"])[:, None] + p["delta0"][z] * I)
    k = p["kappa"]
    yp = jnp.where(Y > 0, Y, 1.0)
    lg = k * (jnp.log(k) - logmu) + (k - 1) * jnp.log(yp) - k * yp * jnp.exp(-logmu) - gammaln(k)
    return jnp.where(Y > 0, -jax.nn.softplus(-lp) + lg, -jax.nn.softplus(lp))


def loglik(z, p, D):
    return node_terms(z, p, D).sum()


def model(D, K, z_fixed=None):
    N = D["A"].shape[0]
    q = D["X"].shape[-1]
    H = D["S"].shape[-1]
    if z_fixed is None:
        pi = numpyro.sample("pi", dist.Dirichlet(jnp.ones(K)))
        z = numpyro.sample("z", dist.Categorical(pi).expand([N]).to_event(1))
    else:
        z = z_fixed
    alpha = numpyro.sample("alpha", dist.ImproperUniform(constraints.ordered_vector, (), (K,)))
    numpyro.factor("alpha_prior", dist.Normal(0, 2.5).log_prob(alpha).sum())
    u = numpyro.sample("u", dist.ImproperUniform(constraints.real, (), (K,)))
    v = numpyro.sample("v", dist.ImproperUniform(constraints.real, (), (K,)))
    phi, rho = phi_rho(u, v)
    jac = jnp.log1p(-rho ** 2) + jnp.log1p(-jnp.abs(rho)) + jnp.log1p(-jnp.tanh(v) ** 2)
    numpyro.factor("phirho_prior", (dist.Normal(0, 0.5).log_prob(phi)
                                    + dist.Normal(0, 0.5).log_prob(rho) + jac).sum())
    s = dict(alpha=alpha, u=u, v=v)
    s["delta"] = numpyro.sample("delta", dist.Normal(0, PRIOR["delta_sd"]).expand([K]).to_event(1))
    s["beta"] = numpyro.sample("beta", dist.Normal(0, 1).expand([q]).to_event(1))
    s["eta"] = numpyro.sample("eta", dist.Normal(0, 1).expand([H]).to_event(1))
    s["alpha0"] = numpyro.sample("alpha0", dist.Normal(0, 2.5).expand([K]).to_event(1))
    s["phi0"] = numpyro.sample("phi0", dist.Normal(0, 1))
    s["rho0"] = numpyro.sample("rho0", dist.Normal(0, 1))
    s["delta0"] = numpyro.sample("delta0", dist.Normal(0, PRIOR["delta_sd"]).expand([K]).to_event(1))
    s["beta0"] = numpyro.sample("beta0", dist.Normal(0, 1).expand([q]).to_event(1))
    s["eta0"] = numpyro.sample("eta0", dist.Normal(0, 1).expand([H]).to_event(1))
    s["kappa"] = numpyro.sample("kappa", dist.Gamma(2.0, 1.0))
    if PRIOR["theta_zero"]:
        numpyro.deterministic("theta", jnp.zeros(max(K * (K - 1), 1)))
    else:
        s["theta"] = numpyro.sample("theta", dist.Normal(0, PRIOR["theta_sd"]).expand([max(K * (K - 1), 1)]).to_event(1))
    numpyro.deterministic("phi", phi)
    numpyro.deterministic("rho", rho)
    numpyro.factor("loglik", loglik(z, build(s, K), D))


def make_gibbs(D, K, m=5):
    N = D["A"].shape[0]
    m = min(m, N)

    def gibbs_fn(rng_key, gibbs_sites, hmc_sites):
        p = build(hmc_sites, K)
        logpi = jnp.log(hmc_sites["pi"])
        k1, k2 = random.split(rng_key)
        order = random.permutation(k1, N)[:m]
        keys = random.split(k2, m)

        def body(n, z):
            i = order[n]
            ll = jax.vmap(lambda k: loglik(z.at[i].set(k), p, D))(jnp.arange(K)) + logpi
            return z.at[i].set(random.categorical(keys[n], ll))

        return {"z": lax.fori_loop(0, m, body, gibbs_sites["z"])}

    return gibbs_fn


def to_jax(D):
    return {k: jnp.asarray(v) for k, v in D.items() if isinstance(v, np.ndarray) and k in
            ("Y", "yt", "X", "I", "S", "A")}


def _nuts(**kw):
    return NUTS(model, target_accept_prob=0.85, max_tree_depth=8, dense_mass=True, **kw)


def fit(D, K, z_init=None, z_fixed=None, warmup=500, samples=500, chains=1, seed=0,
        init_from=None, gibbs_m=5, pre_warmup=300):
    Dj = to_jax(D)
    if z_fixed is not None or K == 1:
        zf = jnp.zeros(D["A"].shape[0], dtype=jnp.int32) if K == 1 else jnp.asarray(z_fixed, dtype=jnp.int32)
        mc = MCMC(_nuts(), num_warmup=warmup, num_samples=samples, num_chains=chains,
                  chain_method="sequential", progress_bar=False)
        mc.run(random.PRNGKey(seed), Dj, K, zf)
        return mc
    z0 = jnp.asarray(z_init, dtype=jnp.int32)
    if init_from is None:
        init_from = MCMC(_nuts(), num_warmup=pre_warmup, num_samples=100, progress_bar=False)
        init_from.run(random.PRNGKey(seed + 1000), Dj, K, z0)
    vals = {k: jnp.median(v, 0) for k, v in init_from.get_samples().items() if k not in ("z", "phi", "rho") and not (k == "theta" and PRIOR["theta_zero"])}
    vals["pi"] = jnp.bincount(z0, length=K) / z0.shape[0] * 0.9 + 0.1 / K
    vals["z"] = z0
    kern = HMCGibbs(_nuts(init_strategy=init_to_value(values=vals)), gibbs_fn=make_gibbs(Dj, K, gibbs_m),
                    gibbs_sites=["z"])
    mc = MCMC(kern, num_warmup=warmup, num_samples=samples, num_chains=chains,
              chain_method="sequential", progress_bar=False)
    zinit = z0 if chains == 1 else jnp.tile(z0, (chains, 1))
    mc.run(random.PRNGKey(seed), Dj, K, init_params={"z": zinit})
    return mc


# ----------------------------------------------------------------- simulation
def province_intervention(T, rng):
    """Province-wide status: each year switched on at a random week in 8..30 and off at week 44."""
    t = np.arange(T)
    wk = t % 52
    I = np.zeros(T)
    for y in range(int(np.ceil(T / 52))):
        on = rng.integers(8, 31)
        I[(t // 52 == y) & (wk >= on) & (wk < 44)] = 1
    return I


def simulate(truth, T, rng, z, nrow=5, ncol=3):
    A = lattice(nrow, ncol)
    N = A.shape[0]
    K = len(truth["alpha"])
    t = np.arange(T)
    S = np.column_stack([np.cos(2 * np.pi * t / PERIOD), np.sin(2 * np.pi * t / PERIOD)])
    x = 0.8 * np.cos(2 * np.pi * t / PERIOD + 0.5)[:, None] + rng.normal(0, 0.6, (T, N))
    x = (x - x.mean()) / x.std()
    X = x[:, :, None]
    Iprov = province_intervention(T, rng)
    I = np.repeat(Iprov[:, None], N, axis=1)
    W = np.asarray(weights(jnp.asarray(z), offdiag(jnp.asarray(truth["theta"]), K), jnp.asarray(A)))
    Y = np.zeros((T, N)); yt = np.zeros((T, N))
    for tt in range(T):
        lag = yt[tt - 1] if tt > 0 else np.zeros(N)
        slag = W @ lag
        logmu = (truth["alpha"][z] + truth["phi"][z] * lag + truth["rho"][z] * slag + truth["beta"] * x[tt]
                 + S[tt] @ truth["eta"] + truth["delta"][z] * I[tt])
        lp = (truth["alpha0"][z] + truth["phi0"] * lag + truth["rho0"] * slag + truth["beta0"] * x[tt]
              + S[tt] @ truth["eta0"] + truth["delta0"][z] * I[tt])
        occ = rng.uniform(size=N) < 1 / (1 + np.exp(-lp))
        k = truth["kappa"]
        Y[tt] = np.where(occ, rng.gamma(k, np.exp(logmu) / k), 0.0)
        yt[tt] = np.log1p(Y[tt])
    return dict(Y=Y, yt=yt, X=X, I=I, S=S, A=A, z=np.asarray(z), Iprov=Iprov)


def subset(D, t0, t1):
    out = dict(D)
    for k in ["Y", "yt", "X", "I", "S"]:
        out[k] = D[k][t0:t1]
    return out


# ----------------------------------------------------------------- forecasting
def forecast(samples, z_draws, D, T, H, K, rng, ndraw=200):
    """Forward simulation of weeks T..T+H-1; returns (ndraw, H, N)."""
    N = D["A"].shape[0]
    idx = rng.choice(len(z_draws), min(ndraw, len(z_draws)), replace=False)
    out = np.zeros((len(idx), H, N))
    for d, s in enumerate(idx):
        z = np.asarray(z_draws[s])
        g = lambda k: np.asarray(samples[k][s])
        Th = np.asarray(offdiag(jnp.asarray(g("theta")), K)) if K > 1 else np.zeros((1, 1))
        Wn = D["A"] * np.exp(Th[z][:, z])
        W = Wn / Wn.sum(1, keepdims=True)
        lag = D["yt"][T - 1].copy()
        k = float(g("kappa"))
        for h in range(H):
            t = T + h
            slag = W @ lag
            logmu = (g("alpha")[z] + g("phi")[z] * lag + g("rho")[z] * slag + D["X"][t] @ g("beta")
                     + D["S"][t] @ g("eta") + g("delta")[z] * D["I"][t])
            lp = (g("alpha0")[z] + g("phi0") * lag + g("rho0") * slag + D["X"][t] @ g("beta0")
                  + D["S"][t] @ g("eta0") + g("delta0")[z] * D["I"][t])
            occ = rng.uniform(size=N) < 1 / (1 + np.exp(-lp))
            y = np.where(occ, rng.gamma(k, np.exp(logmu) / k), 0.0)
            out[d, h] = y
            lag = np.log1p(y)
    return out


def one_step_predictive(samples, z_draws, D, t0, t1, K, rng, ndraw=200):
    """One-week-ahead predictive draws for weeks t0..t1-1 using observed lags; (ndraw, t1-t0, N)."""
    N = D["A"].shape[0]
    idx = rng.choice(len(z_draws), min(ndraw, len(z_draws)), replace=False)
    out = np.zeros((len(idx), t1 - t0, N))
    for d, s in enumerate(idx):
        z = np.asarray(z_draws[s])
        g = lambda k: np.asarray(samples[k][s])
        Th = np.asarray(offdiag(jnp.asarray(g("theta")), K)) if K > 1 else np.zeros((1, 1))
        Wn = D["A"] * np.exp(Th[z][:, z])
        W = Wn / Wn.sum(1, keepdims=True)
        k = float(g("kappa"))
        lag = D["yt"][t0 - 1:t1 - 1]
        slag = lag @ W.T
        X, I, S = D["X"][t0:t1], D["I"][t0:t1], D["S"][t0:t1]
        logmu = (g("alpha")[z] + g("phi")[z] * lag + g("rho")[z] * slag + X @ g("beta")
                 + (S @ g("eta"))[:, None] + g("delta")[z] * I)
        lp = (g("alpha0")[z] + g("phi0") * lag + g("rho0") * slag + X @ g("beta0")
              + (S @ g("eta0"))[:, None] + g("delta0")[z] * I)
        occ = rng.uniform(size=lp.shape) < 1 / (1 + np.exp(-lp))
        out[d] = np.where(occ, rng.gamma(k, np.exp(logmu) / k), 0.0)
    return out
