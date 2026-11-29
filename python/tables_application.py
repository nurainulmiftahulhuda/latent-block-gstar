"""Tables 10 and 11 of the paper (Section 4) from the saved application results.

Usage: python3 tables_application.py
Reads  ../output/rolling.json          (rolling_kalbar.py)
       ../output/kalbar_final_K2.json  (fit_kalbar.py final ... 2)
Writes ../output/table_app_k.tex, ../output/table_app_par.tex (table bodies)
"""
import json

r = json.load(open("../output/rolling.json"))
sel, test = r["selection"], r["test2025"]
dash = "-- & -- & --"
fmt = lambda d: f"{d['crps']:.2f} & {d['rmse']:.1f} & {d['cover90']:.2f}"
rows = [("GSTAR ($K=1$)", "K1|free", "gstar_k1"),
        ("Latent-block, $K=2$", "K2|free", "K2_free"),
        ("Latent-block, $K=3$", "K3|free", "selected"),
        ("Latent-block, $K=4$", "K4|free", None),
        ("Latent-block, $K=2$, $\\boldsymbol\\Theta=\\mathbf 0$", "K2|theta0", "K2_theta0"),
        ("Latent-block, $K=3$, $\\boldsymbol\\Theta=\\mathbf 0$", "K3|theta0", None),
        ("Latent-block, $K=4$, $\\boldsymbol\\Theta=\\mathbf 0$", "K4|theta0", None),
        ("Two-stage, $K=3$", None, "two_stage_selectedK")]
L = [f"{lab} & {fmt(sel[a]) if a else dash} & {fmt(test[b]) if b else dash}\\\\" for lab, a, b in rows]
open("../output/table_app_k.tex", "w").write("\n".join(L) + "\n")
print("Selected model:", r["selected"]); print("\n".join(L))

f = json.load(open("../output/kalbar_final_K2.json"))
ci = lambda p, j: f"${f[p]['mean'][j]:.2f}$ $({f[p]['q05'][j]:.2f},\\ {f[p]['q95'][j]:.2f})$".replace("-0.00", "0.00")
blocks = [("Intensity intercept $\\alpha_k$", "alpha"), ("Persistence $\\phi_k$", "phi"),
          ("Transmission $\\rho_k$", "rho"), ("Emergency status, intensity $\\delta_k$", "delta"),
          ("Occurrence intercept $\\alpha^0_k$", "alpha0"), ("Emergency status, occurrence $\\delta^0_k$", "delta0"),
          ("$\\theta_{12}$, $\\theta_{21}$", "theta")]
L = [f"{lab} & {ci(p, 0)} & {ci(p, 1)}\\\\" for lab, p in blocks]
L += ["\\midrule",
      f"\\multicolumn{{3}}{{l}}{{Shared: $\\phi^0={ci('phi0', 0)[1:]}, $\\rho^0={ci('rho0', 0)[1:]}, $\\kappa={ci('kappa', 0)[1:]}}}\\\\",
      f"\\multicolumn{{3}}{{l}}{{Intensity: temperature {ci('beta', 0)}, wind {ci('beta', 1)}, log area {ci('beta', 2)}}}\\\\",
      f"\\multicolumn{{3}}{{l}}{{Occurrence: temperature {ci('beta0', 0)}, wind {ci('beta0', 1)}, log area {ci('beta0', 2)}}}\\\\"]
open("../output/table_app_par.tex", "w").write("\n".join(L) + "\n")
print("\nPartition:", dict(zip(f["names"], f["zhat"]))); print(f"max R-hat {f['max_rhat']:.3f}, min ESS {f['min_ess']:.0f}")
print("\n".join(L))
