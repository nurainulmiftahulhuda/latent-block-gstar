"""Figure S2 (Section S3, Tweedie vs hurdle-Gamma with district intercepts): randomised PIT
histograms and observed vs predicted share of zero weeks by district.

Usage: python3 fig_likelihood.py   (reads ../output/likelihood/node_compare.json written by fit_node.py)
"""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

res = json.load(open("../output/likelihood/node_compare.json"))
fam = [("Tweedie", "#C0573E", "o"), ("Hurdle-Gamma", "#2E6DB4", "s")]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, (name, col, _), tag in zip(ax[:2], fam, "ab"):
    h = np.array(res[f"{name} | district intercepts"]["pit_hist"])
    a.bar(np.arange(10) / 10 + 0.05, h, width=0.09, color=col)
    a.axhline(h.sum() / 10, ls="--", color="k", lw=1)
    a.set_xlabel("PIT"); a.set_ylabel("count"); a.set_title(f"({tag}) {name}: randomised PIT", fontsize=10)
for name, col, mk in fam:
    zd = res[f"{name} | district intercepts"]["zero_by_district"]
    obs, pred = np.array(list(zd.values())).T
    ax[2].scatter(obs, pred, color=col, marker=mk, s=22, label=name, zorder=3)
ax[2].plot([0, 1], [0, 1], "k--", lw=1)
ax[2].set_xlabel("observed share of zero weeks"); ax[2].set_ylabel("predicted share")
ax[2].set_title("(c) zero weeks by district", fontsize=10); ax[2].legend(frameon=False)
plt.tight_layout(); plt.savefig("../output/figures/node_family_check.png", dpi=200)
