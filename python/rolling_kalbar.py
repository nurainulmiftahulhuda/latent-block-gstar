"""Rolling-origin validation for West Kalimantan.
Selection: origins at the start of 2023 and 2024; each fit uses all earlier weeks and forecasts that year one week ahead.
Candidates: K = 1..4 with free Theta, K = 2..4 with Theta = 0. The candidate with the lowest mean CRPS over 2023-2024 is selected.
Test: 2025 only, with origins at weeks 1, 14, 27 and 40 (refit on all earlier weeks, forecast the next 13 weeks).
Models scored on 2025: the selected model, GSTAR K = 1, the two-stage version of the selected K, and both K = 2 variants."""
import sys, json, numpy as np
sys.argv = ["x", "select", "../data/kalbar_prepared.npz", "../output"]
exec(open("fit_kalbar.py").read().split('if mode == "select":')[0])
import glb
week = d["week"]
OUT = "../output/rolling.json"
try:
    res = json.load(open(OUT))
except FileNotFoundError:
    res = {}


def save():
    json.dump(res, open(OUT, "w"), indent=1)


def run(Dtr, K, theta_zero, two_stage=False, seed=0):
    glb.PRIOR["theta_zero"] = theta_zero
    if two_stage:
        zk = kmeans_labels(Dtr, K, seed=seed)
        mc = fit(Dtr, K, z_fixed=zk, warmup=500, samples=500, seed=seed)
        s = {k: np.asarray(v) for k, v in mc.get_samples().items()}
        s["z"] = np.tile(zk, (len(s["alpha"]), 1))
    else:
        _, s, _, _ = run_fit(Dtr, K, seed=seed)
    glb.PRIOR["theta_zero"] = False
    return s


def fold(name, K, tz, t0, t1, two_stage=False):
    key = f"{name}|K{K}|{'theta0' if tz else 'free'}|{'2st' if two_stage else 'joint'}|{t0}-{t1}"
    if key in res:
        return res[key]
    s = run(subset(D, 0, t0), K, tz, two_stage, seed=K)
    pred = one_step_predictive(s, s["z"], D, t0, t1, K, np.random.default_rng(K + t0))
    y = D["Y"][t0:t1] * SCALE; f = pred * SCALE
    crps = [[crps_sample(f[:, t, i], y[t, i]) for i in range(y.shape[1])] for t in range(y.shape[0])]
    lo, hi = np.quantile(f, [0.05, 0.95], axis=0)
    res[key] = dict(crps_sum=float(np.sum(crps)), n=int(np.size(crps)), se2=float(((f.mean(0) - y) ** 2).sum()),
                    cover=float(((lo <= y) & (y <= hi)).sum()))
    save(); print(key, round(res[key]["crps_sum"] / res[key]["n"], 3), flush=True)
    return res[key]


def agg(parts):
    n = sum(p["n"] for p in parts)
    return dict(crps=sum(p["crps_sum"] for p in parts) / n, rmse=float(np.sqrt(sum(p["se2"] for p in parts) / n)),
                cover90=sum(p["cover"] for p in parts) / n, n=n)


start = {y: int(np.argmax(year == y)) for y in (2023, 2024, 2025)}
end = {2023: start[2024], 2024: start[2025], 2025: len(year)}
cands = [(K, False) for K in (1, 2, 3, 4)] + [(K, True) for K in (2, 3, 4)]
sel = {}
for K, tz in cands:
    parts = [fold("sel", K, tz, start[y], end[y]) for y in (2023, 2024)]
    sel[f"K{K}|{'theta0' if tz else 'free'}"] = agg(parts)
best = min(sel, key=lambda k: sel[k]["crps"])
res["selection"] = sel; res["selected"] = best; save()
print("selected", best, flush=True)
Kb, tzb = int(best.split("|")[0][1:]), best.endswith("theta0")
origins = [start[2025] + o for o in (0, 13, 26, 39)] + [len(year)]
test_models = {"selected": (Kb, tzb, False), "gstar_k1": (1, False, False), "two_stage_selectedK": (max(Kb, 2), tzb, True),
               "K2_free": (2, False, False), "K2_theta0": (2, True, False)}
test = {}
for lab, (K, tz, ts) in test_models.items():
    parts = [fold("test", K, tz, origins[j], origins[j + 1], two_stage=ts) for j in range(4)]
    test[lab] = agg(parts)
res["test2025"] = test; save()
print(json.dumps({"selection": sel, "selected": best, "test": test}, indent=1))
