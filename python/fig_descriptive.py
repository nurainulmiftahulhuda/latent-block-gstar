"""Descriptive overview of weekly FRP, 2021-2025: provincial series, district-by-week heatmap, zero-week shares."""
import datetime as dt, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
d = np.load("../data/kalbar_prepared.npz", allow_pickle=True)
Y, names = d["Y"], list(d["names"]); T, N = Y.shape
dates = np.array([dt.date.fromisocalendar(int(y), int(w), 4) for y, w in zip(d["year"], d["week"])])
dn = mdates.date2num(dates)
status = np.r_[d["I"][1:, 0], 0]
zero = (Y == 0).mean(0)
order = np.argsort(zero)                         # most active district on top
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
fig = plt.figure(figsize=(11, 6.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 2.6], width_ratios=[1, 0.13, 0.02], hspace=0.08, wspace=0.03)
runs, t = [], 0
while t < T:
    if status[t]:
        s = t
        while t < T and status[t]: t += 1
        runs.append((dn[s] - 3.5, dn[t - 1] + 3.5))
    else: t += 1
# (a) provincial series
ax = fig.add_subplot(gs[0, 0])
for a, b in runs: ax.axvspan(a, b, color="#e6e6e3", lw=0)
ax.plot(dn, Y.max(1), color="#333", lw=0.9, label="maximum over districts")
ax.plot(dn, np.nanmedian(np.where(Y > 0, Y, np.nan), 1), color="#B5482E", lw=0.9, label="median over districts with a detection")
ax.set_xlim(dn[0] - 3.5, dn[-1] + 3.5); ax.set_ylim(0, None)
ax.set_ylabel("FRP (MW)"); ax.xaxis.set_major_locator(mdates.YearLocator()); ax.tick_params(which="both", labelbottom=False, length=2)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.tick_params(axis="x", which="minor", labelbottom=False, length=0)
ax.grid(axis="y", color="#eee", lw=0.5)
h, l = ax.get_legend_handles_labels()
ax.legend(h + [Patch(color="#e6e6e3")], l + ["emergency status in force"], frameon=False, ncol=3,
          loc="upper left", bbox_to_anchor=(0, 1.22), fontsize=7.5)
ax.text(-0.155, 1.02, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold")
# (b) heatmap
axh = fig.add_subplot(gs[1, 0], sharex=ax)
M = np.ma.masked_equal(Y[:, order].T, 0)
from matplotlib.colors import ListedColormap
cm = ListedColormap(plt.get_cmap("OrRd")(np.linspace(0.15, 1, 256))); cm.set_bad("white")
im = axh.pcolormesh(np.r_[dn - 3.5, dn[-1] + 3.5], np.arange(N + 1), M, cmap=cm,
                    norm=LogNorm(vmin=1, vmax=Y.max()), shading="flat")
axh.set_ylim(N, 0); axh.set_yticks(np.arange(N) + 0.5); axh.set_yticklabels([names[i] for i in order])
axh.xaxis.set_major_locator(mdates.YearLocator()); axh.xaxis.set_major_formatter(plt.NullFormatter())
mid = [mdates.date2num(dt.date(y, 7, 2)) for y in range(2021, 2026)]
axh.xaxis.set_minor_locator(plt.FixedLocator(mid)); axh.xaxis.set_minor_formatter(plt.FixedFormatter([str(y) for y in range(2021, 2026)]))
axh.tick_params(axis="x", which="minor", length=0, pad=4)
for y in range(2022, 2026): axh.axvline(mdates.date2num(dt.date(y, 1, 1)), color="#555", lw=0.6)
axh.tick_params(length=2)
for y in range(1, N): axh.axhline(y, color="white", lw=0.6)
axh.text(-0.155, 1.0, "(b)", transform=axh.transAxes, fontsize=9, fontweight="bold")
# (c) zero-week share
axz = fig.add_subplot(gs[1, 1], sharey=axh)
axz.barh(np.arange(N) + 0.5, zero[order] * 100, height=0.62, color="#9a9a96")
for k, v in enumerate(zero[order]): axz.text(v * 100 + 2, k + 0.5, f"{v:.0%}", va="center", fontsize=6.8, color="#444")
axz.set_xlim(0, 125); axz.set_xticks([0, 50, 100]); axz.tick_params(labelleft=False, length=2)
axz.set_xlabel("zero weeks (%)")
for sp in ("top", "right", "left"): axz.spines[sp].set_visible(False)
axz.text(0, 1.0, "(c)", transform=axz.transAxes, fontsize=9, fontweight="bold", va="bottom")
cax = fig.add_subplot(gs[1, 2])
cb = fig.colorbar(im, cax=cax); cb.set_label("weekly maximum FRP (MW), log scale; white = no detection", fontsize=7)
cb.set_ticks([1, 3, 10, 30, 100, 300]); cb.set_ticklabels(["1", "3", "10", "30", "100", "300"])
fig.subplots_adjust(left=0.13, right=0.94, top=0.92, bottom=0.07)
plt.savefig("../output/figures/fig_descriptive.png", dpi=220)
