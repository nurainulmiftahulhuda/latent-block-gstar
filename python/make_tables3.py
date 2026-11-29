"""LaTeX tables for Section 3 (revised): main results with the Theta = 0 model, parameter recovery,
additional scenarios S5-S6, and convergence diagnostics.
Usage: python3 make_tables3.py [../output/tables_sim.tex]
Reads the result files from ../output/simulation/ (a file of the same name in the working folder takes precedence)."""
import sys, json, glob, os
import numpy as np
from truth2 import scenario
from mc3 import scenario3

def load(*fs):
    out = []
    for f in fs:
        f = f if os.path.exists(f) else os.path.join('..', 'output', 'simulation', f)
        try: out += [json.loads(l) for l in open(f)]
        except FileNotFoundError: pass
    return out

main = load("r2_A.jsonl", "r2_B.jsonl"); th0 = load("r_theta0.jsonl", "r_theta0B.jsonl")
s56 = load("r_s56.jsonl", "r_s56B.jsonl"); conv = load("r_conv.jsonl", "r_convB.jsonl")
dedup = lambda rs: list({(r["scenario"], r["rep"]): r for r in rs}.values())
main, th0, s56, conv = map(dedup, (main, th0, s56, conv))
SC = ["S1", "S2", "S3", "S4"]
PARS = [("phi", r"\phi_k"), ("rho", r"\rho_k"), ("delta", r"\delta_k"), ("delta0", r"\delta^0_k")]

def ms(x, d=2):
    x = np.asarray(x, float)
    if len(x) == 0: return "--"
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return f"{x.mean():.{d}f}" + (f" ({se:.{d}f})" if np.isfinite(se) else "")

def close(L):
    if L[-1] == r"\midrule": L[-1] = r"\bottomrule"
    return L

L = []
# ---------------- main table
L += [r"\begin{table}[ht]", r"\centering",
      r"\caption{Partition recovery and forecast accuracy, averaged over replications (Monte Carlo standard errors in parentheses). ARI: adjusted Rand index of the point partition; CRPS and RMSE of forecasts of $Y_{i,T+h}$; lower is better for CRPS and RMSE. The latent-block model with $\boldsymbol\Theta=\mathbf 0$ was fitted in S1 and S3, where the true $\boldsymbol\Theta$ is furthest from zero.}",
      r"\label{tab:sim_main}", r"\small", r"\begin{tabular}{llcccc}", r"\toprule",
      r" & & & \multicolumn{2}{c}{CRPS} & RMSE\\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-6}", r"Scenario & Method & ARI & $h=1$ & $h=1$--$4$ & $h=1$--$4$\\", r"\midrule"]
for s in SC:
    rs = [r for r in main if r["scenario"] == s]
    if not rs: continue
    t0 = {r["rep"]: r["theta0"] for r in th0 if r["scenario"] == s}
    rows = [("Latent-block", [r["proposed"] for r in rs], True)]
    if t0: rows.append((r"\quad with $\boldsymbol\Theta=\mathbf 0$", list(t0.values()), True))
    rows += [("Two-stage", [r["two_stage"] for r in rs], True), ("GSTAR ($K=1$)", [r["gstar_k1"] for r in rs], False)]
    for j, (lab, xs, has_ari) in enumerate(rows):
        n = ""
        L.append(" & ".join([f"{s} ($R={len(rs)}$)" if j == 0 else "", lab + n,
                             ms([x["ari"] for x in xs]) if has_ari else "--", ms([x["crps_h1"] for x in xs]),
                             ms([x["crps_h1_4"] for x in xs]), ms([x["rmse_h1_4"] for x in xs], 1)]) + r"\\")
    L.append(r"\midrule")
L = close(L) + [r"\end{tabular}", r"\end{table}", ""]

# ---------------- parameter recovery
def par_rows(rs, truth, meths):
    out = []
    for j, (p, lab) in enumerate(PARS):
        row = [f"${lab}$"]
        for m in meths:
            est = np.array([r[m]["blocks"][p]["mean"] for r in rs]); err = est - truth[p]
            cov = np.array([r[m]["blocks"][p]["cover"] for r in rs])
            row += [f"{err.mean():.3f}", f"{np.sqrt((err ** 2).mean()):.3f}", f"{cov.mean():.2f}"]
        out.append(row)
    return out
L += [r"\begin{table}[ht]", r"\centering",
      r"\caption{Recovery of block-specific parameters: bias and RMSE of the posterior mean and empirical coverage of 90\% credible intervals, pooled over the three blocks. With $R=100$ replications the Monte Carlo standard error of a pooled coverage near 0.90 is about 0.02.}",
      r"\label{tab:sim_par}", r"\small", r"\begin{tabular}{llcccccc}", r"\toprule",
      r" & & \multicolumn{3}{c}{Latent-block GSTAR} & \multicolumn{3}{c}{Two-stage}\\",
      r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
      r"Scenario & Parameter & Bias & RMSE & Cover. & Bias & RMSE & Cover.\\", r"\midrule"]
for s in SC:
    rs = [r for r in main if r["scenario"] == s]
    if not rs: continue
    truth, _ = scenario(s)
    for j, row in enumerate(par_rows(rs, truth, ["proposed", "two_stage"])):
        L.append(" & ".join([s if j == 0 else ""] + row) + r"\\")
    L.append(r"\midrule")
L = close(L) + [r"\end{tabular}", r"\end{table}", ""]

# ---------------- S5 and S6
L += [r"\begin{table}[ht]", r"\centering",
      r"\caption{Additional scenarios. S5: 30 districts on a $5\times6$ lattice with three non-contiguous blocks. S6: no block structure (all districts share the same coefficients and $\boldsymbol\Theta=\mathbf 0$), fitted with $K=3$. Coverage of 90\% intervals pooled over blocks and over $\phi_k,\rho_k,\delta_k,\delta^0_k$; in S6 it refers to the common true values. Monte Carlo standard errors in parentheses.}",
      r"\label{tab:sim_extra}", r"\small", r"\begin{tabular}{llcccc}", r"\toprule",
      r"Scenario & Method & ARI & Blocks used & CRPS, $h=1$--$4$ & Coverage\\", r"\midrule"]
for s in ["S5", "S6"]:
    rs = [r for r in s56 if r["scenario"] == s]
    if not rs: continue
    truth, *_ = scenario3(s)
    def cov(m):
        return np.mean([np.mean(r[m]["blocks"][p]["cover"]) for r in rs for p, _ in PARS])
    rows = [("Latent-block", "proposed"), ("Two-stage", "two_stage"), ("GSTAR ($K=1$)", "gstar_k1")]
    for j, (lab, m) in enumerate(rows):
        ari = ms([r[m]["ari"] for r in rs]) if (m != "gstar_k1" and s == "S5") else "--"
        nb = ms([r[m]["n_blocks"] for r in rs], 2) if m == "proposed" else ("3" if m == "two_stage" else "1")
        if m == "gstar_k1":
            cv = f"{np.mean([np.mean(list(r[m]['cover'].values())) for r in rs]):.2f}" if s == "S6" else "--"
        else:
            cv = f"{cov(m):.2f}"
        L.append(" & ".join([f"{s} ($R={len(rs)}$)" if j == 0 else "", lab, ari, nb,
                             ms([r[m]["crps_h1_4"] for r in rs]), cv]) + r"\\")
    L.append(r"\midrule")
L = close(L) + [r"\end{tabular}", r"\end{table}", ""]

# ---------------- convergence
L += [r"\begin{table}[ht]", r"\centering",
      r"\caption{Convergence across simulated data sets: four chains per data set, each started from a different partition. $\widehat R_{\max}$ and $\mathrm{ESS}_{\min}$ are the largest split-$\widehat R$ and smallest bulk effective sample size over all continuous parameters of a fit; agreement is the share of data sets in which the four chains return the same point partition. In S6 the summaries use the shared parameters only, because the coefficients of empty blocks are not identified.}",
      r"\label{tab:sim_conv}", r"\small", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{lcccccc}", r"\toprule",
      r" & & & \multicolumn{2}{c}{Share with $\widehat R_{\max}$} & & \\", r"\cmidrule(lr){4-5}",
      r"Scenario & Data sets & Median $\widehat R_{\max}$ & $<1.01$ & $<1.05$ & Median $\mathrm{ESS}_{\min}$ & Agreement\\", r"\midrule"]
for s in ["S1", "S2", "S3", "S4", "S5", "S6"]:
    rs = [r for r in conv if r["scenario"] == s]
    if not rs: continue
    SH = ("beta", "eta", "phi0", "rho0", "beta0", "eta0", "kappa")
    if s == "S6":   # empty blocks are not identified; use the shared parameters only
        rh = np.array([max(r["rhat"][k] for k in SH) for r in rs]); es = np.array([min(r["ess"][k] for k in SH) for r in rs])
    else:
        rh = np.array([r["max_rhat"] for r in rs]); es = np.array([r["min_ess"] for r in rs])
    ag = np.mean([r["min_pairwise_ari"] > 0.999 for r in rs])
    L.append(f"{s} & {len(rs)} & {np.median(rh):.3f} & {np.mean(rh < 1.01):.2f} & {np.mean(rh < 1.05):.2f} & {np.median(es):.0f} & {ag:.2f}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(sys.argv[1] if len(sys.argv) > 1 else "../output/tables_sim.tex", "w").write("\n".join(L) + "\n")
print({s: sum(r["scenario"] == s for r in main) for s in SC}, "th0", len(th0), "s56", len(s56), "conv", len(conv))
