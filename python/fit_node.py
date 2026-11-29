"""Compare Tweedie vs hurdle-Gamma for the node component (K=1 GSTAR-type mean).

Usage: python3 fit_node.py [../data/kalbar_weekly.csv] [../output/likelihood]
"""
import sys, json
import numpy as np, pandas as pd
from scipy import optimize, special, stats

csv = sys.argv[1] if len(sys.argv) > 1 else '../data/kalbar_weekly.csv'
outdir = sys.argv[2] if len(sys.argv) > 2 else '../output/likelihood'
x = pd.read_csv(csv)

# ---------------- data ----------------
wide = lambda col: x.pivot_table(index=['iso_year', 'iso_week'], columns='district', values=col).sort_index()
frp = wide('frp_max_mw')
names = list(frp.columns)
key = frp.index.to_frame(index=False).astype(int)
Y = frp.values.astype(float)                              # T x N
TEMP = wide('temperature')[names].values.astype(float)
WIND = wide('wind_speed')[names].values.astype(float)
assert not np.isnan(TEMP).any() and not np.isnan(WIND).any()
T, N = Y.shape
week = key.iso_week.values

yt = np.log1p(Y)
# spatial lag used for this comparison: mean of all other districts
W = (np.ones((N, N)) - np.eye(N)) / (N - 1)
slag = yt @ W.T

z = lambda a: (a - a.mean()) / a.std()
rows = []
for t in range(1, T):
    for i in range(N):
        om = 2 * np.pi * week[t] / 52.18
        rows.append(dict(i=i, t=t, y=Y[t, i], lag=yt[t-1, i], slag=slag[t-1, i],
                         temp=TEMP[t, i], wind=WIND[t, i],
                         c1=np.cos(om), s1=np.sin(om), c2=np.cos(2*om), s2=np.sin(2*om)))
d = pd.DataFrame(rows)
d['temp'] = z(d.temp); d['wind'] = z(d.wind)
y = d.y.values
base = ['lag', 'slag', 'temp', 'wind', 'c1', 's1', 'c2', 's2']

def design(dist_int):
    if dist_int:
        D = pd.get_dummies(d.i, prefix='d').astype(float).values
        return np.column_stack([D, d[base].values])
    return np.column_stack([np.ones(len(d)), d[base].values])

# ---------------- Tweedie ----------------
J = np.arange(1, 400)

def tw_logpdf(y, mu, phi, p):
    lam = mu ** (2 - p) / (phi * (2 - p))
    a = (2 - p) / (p - 1)
    scale = phi * (p - 1) * mu ** (p - 1)
    out = -lam.copy()
    pos = y > 0
    yp, lp, sp = y[pos], lam[pos], scale[pos]
    lj = (J[None, :] * np.log(lp[:, None]) - lp[:, None] - special.gammaln(J[None, :] + 1)
          + (J[None, :] * a - 1) * np.log(yp[:, None]) - yp[:, None] / sp[:, None]
          - special.gammaln(J[None, :] * a) - J[None, :] * a * np.log(sp[:, None]))
    out[pos] = special.logsumexp(lj, axis=1)
    return out

def tw_cdf(y, mu, phi, p):
    lam = mu ** (2 - p) / (phi * (2 - p))
    a = (2 - p) / (p - 1)
    scale = phi * (p - 1) * mu ** (p - 1)
    pj = stats.poisson.pmf(J[None, :], lam[:, None])
    gj = stats.gamma.cdf(y[:, None], J[None, :] * a, scale=scale[:, None])
    return np.exp(-lam) + (pj * gj).sum(1)

def fit_tweedie(X):
    k = X.shape[1]
    def nll(th):
        b, lphi, lp = th[:k], th[k], th[k+1]
        p = 1.01 + 0.98 * special.expit(lp)
        mu = np.exp(np.clip(X @ b, -20, 20))
        return -tw_logpdf(y, mu, np.exp(lphi), p).sum()
    th0 = np.zeros(k + 2); th0[0 if X.shape[1] == 9 else slice(0, 14)] = np.log(y.mean())
    r = optimize.minimize(nll, th0, method='L-BFGS-B', options=dict(maxiter=5000))
    b = r.x[:k]; phi = np.exp(r.x[k]); p = 1.01 + 0.98 * special.expit(r.x[k+1])
    mu = np.exp(X @ b)
    p0 = np.exp(-mu ** (2 - p) / (phi * (2 - p)))
    F = tw_cdf(y, mu, phi, p)
    return dict(ll=-r.fun, k=k + 2, p0=p0, F=F, Fminus=np.where(y > 0, F, 0.0),
                extra=dict(phi=phi, p=p), conv=r.success)

# ---------------- hurdle-Gamma ----------------
def fit_hurdle(X):
    k = X.shape[1]
    o = (y > 0).astype(float)
    def nll_b(b):
        eta = X @ b
        return -(o * eta - np.logaddexp(0, eta)).sum()
    rb = optimize.minimize(nll_b, np.zeros(k), method='L-BFGS-B')
    pz = special.expit(X @ rb.x)
    Xp, yp = X[y > 0], y[y > 0]
    def nll_g(th):
        b, lk = th[:k], th[k]
        kap = np.exp(lk); m = np.exp(np.clip(Xp @ b, -20, 20))
        return -stats.gamma.logpdf(yp, kap, scale=m / kap).sum()
    th0 = np.zeros(k + 1)
    rg = optimize.minimize(nll_g, th0, method='L-BFGS-B', options=dict(maxiter=5000))
    kap = np.exp(rg.x[k]); m = np.exp(X @ rg.x[:k])
    ll = -rb.fun - rg.fun
    F = (1 - pz) + pz * stats.gamma.cdf(y, kap, scale=m / kap)
    return dict(ll=ll, k=2 * k + 1, p0=1 - pz, F=F, Fminus=np.where(y > 0, F, 0.0),
                extra=dict(shape=kap), conv=rb.success and rg.success)

# ---------------- run and summarise ----------------
rng = np.random.default_rng(1)
res, pit = {}, {}
for dist_int in [False, True]:
    X = design(dist_int)
    for name, fn in [('Tweedie', fit_tweedie), ('Hurdle-Gamma', fit_hurdle)]:
        f = fn(X)
        lab = f"{name} | {'district intercepts' if dist_int else 'global intercept'}"
        # randomised PIT for mixed distributions
        lo = np.where(y > 0, f['F'], 0.0)
        hi = np.where(y > 0, f['F'], f['p0'])
        u = rng.uniform(lo, hi)
        pit[lab] = u
        hist = np.histogram(u, bins=10, range=(0, 1))[0]
        zd = pd.DataFrame(dict(i=d.i, obs=(y == 0), pred=f['p0'])).groupby('i').mean()
        res[lab] = dict(
            loglik=round(f['ll'], 1), params=f['k'], AIC=round(2 * f['k'] - 2 * f['ll'], 1),
            obs_zero=round((y == 0).mean(), 3), pred_zero=round(f['p0'].mean(), 3),
            max_abs_zero_err_district=round((zd.obs - zd.pred).abs().max(), 3),
            pit_chi2=round(stats.chisquare(hist).statistic, 1),
            pit_hist=hist.tolist(), extra={k: round(float(v), 3) for k, v in f['extra'].items()},
            converged=bool(f['conv']))
        res[lab]['zero_by_district'] = {names[i]: [round(a, 3), round(b, 3)] for i, (a, b) in zd.iterrows()}

json.dump(res, open(f'{outdir}/node_compare.json', 'w'), indent=1)
np.savez(f'{outdir}/pit.npz', **{k.replace(' ', '_').replace('|', ''): v for k, v in pit.items()})
for k, v in res.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ('zero_by_district', 'pit_hist')})
