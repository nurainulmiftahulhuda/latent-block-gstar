"""One-week-ahead predictive distributions for 2025 (model fitted to 2021-2024), latent-block GSTAR K=2."""
import datetime as dt, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
d = np.load("../data/kalbar_prepared.npz", allow_pickle=True); names = list(d["names"])
p = np.load("../output/pred2025.npz"); y, t0, F = p["y"], int(p["t0"]), p["K2"]
dates = [dt.date.fromisocalendar(int(a), int(b), 4) for a, b in zip(d["year"][t0:], d["week"][t0:])]
lo, med, hi = np.quantile(F, [0.05, 0.5, 0.95], axis=0); mean = F.mean(0)
gain = 1 - p["crps_district_K2"] / p["crps_district_K1"]
order = np.argsort((d["Y"] == 0).mean(0))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
fig, axes = plt.subplots(7, 2, figsize=(11, 10), sharex=True)
for ax, i in zip(axes.ravel(), order):
    ax.fill_between(dates, lo[:, i], hi[:, i], color="#c9d6e8", lw=0, step="mid")
    ax.plot(dates, mean[:, i], color="#2F5597", lw=1.0)
    out = (y[:, i] < lo[:, i]) | (y[:, i] > hi[:, i])
    ax.plot(np.array(dates)[~out], y[~out, i], "o", ms=2.6, color="#222", mec="none")
    ax.plot(np.array(dates)[out], y[out, i], "o", ms=3.2, mfc="white", mec="#C0392B", mew=0.9)
    ax.set_ylim(0, max(hi[:, i].max(), y[:, i].max()) * 1.18)
    cov = 1 - out.mean()
    g = 100 * gain[i]
    info = f"coverage {cov:.0%}, CRPS " + (f"{g:.0f}% lower" if g >= 0 else f"{-g:.0f}% higher") + " than GSTAR"
    ax.text(0.01, 0.97, names[i], transform=ax.transAxes, va="top", fontsize=7.5, color="#222", fontweight="bold")
    ax.text(0.01, 0.80, info, transform=ax.transAxes, va="top", fontsize=6.5, color="#555")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#999"); ax.spines["bottom"].set_color("#999")
    ax.tick_params(colors="#444", length=2); ax.grid(axis="y", color="#eee", lw=0.5)
for ax in axes[-1]:
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
fig.supylabel("weekly maximum FRP (MW), 2025", fontsize=8.5, x=0.01)
fig.legend(handles=[Patch(color="#c9d6e8", label="90% predictive interval"),
                    Line2D([0], [0], color="#2F5597", lw=1, label="predictive mean"),
                    Line2D([0], [0], marker="o", ls="", ms=3, color="#222", label="observed, inside interval"),
                    Line2D([0], [0], marker="o", ls="", ms=3.5, mfc="white", mec="#C0392B", label="observed, outside interval")],
           loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.997))
fig.tight_layout(rect=(0.015, 0, 1, 0.975), h_pad=0.6, w_pad=1.5)
plt.savefig("../output/figures/fig_pred2025.png", dpi=220)
print(dict(zip([names[i] for i in order], np.round(gain[order] * 100, 1))))
print("overall cov", 1 - ((y < lo) | (y > hi)).mean())
