"""Posterior mean of W(z): (a) heatmap ordered by block, (b) directed influence network on the map."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.lines import Line2D
import shapefile
from shapely.geometry import shape
W = np.load("../output/W_post.npz", allow_pickle=True)
Wb, A = W["Wbar"], W["A"]; names = list(W["names"])
res = json.load(open("../output/kalbar_final_K2.json")); z = np.array(res["zhat"])
cols = ["#2F6EB5", "#E45756"]
short = {"Bengkayang": "BKY", "Kapuas Hulu": "KPH", "Kayong Utara": "KKU", "Ketapang": "KTP",
         "Kota Pontianak": "PTK", "Kota Singkawang": "SKW", "Kubu Raya": "KKR", "Landak": "LDK",
         "Melawi": "MLW", "Mempawah": "MPW", "Sambas": "SBS", "Sanggau": "SGU", "Sekadau": "SKD", "Sintang": "STG"}
ab = [short[n] for n in names]
order = np.r_[np.where(z == 0)[0], np.where(z == 1)[0]]; n1 = (z == 0).sum()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig = plt.figure(figsize=(12, 5.4))
# (a) heatmap
ax = fig.add_axes([0.05, 0.10, 0.36, 0.78])
M = Wb[np.ix_(order, order)]
Mm = np.ma.masked_where(A[np.ix_(order, order)] == 0, M)
cm = plt.get_cmap("Purples").copy(); cm.set_bad("#f4f4f2")
im = ax.imshow(Mm, cmap=cm, vmin=0, vmax=1)
for a in range(14):
    for b in range(14):
        if A[order[a], order[b]]:
            v = M[a, b]
            ax.text(b, a, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=6.3,
                    color="white" if v > 0.55 else "#222")
ax.set_xticks(range(14)); ax.set_yticks(range(14))
ax.set_xticklabels([ab[i] for i in order], rotation=90); ax.set_yticklabels([ab[i] for i in order])
for t, i in zip(ax.get_xticklabels(), order): t.set_color(cols[z[i]])
for t, i in zip(ax.get_yticklabels(), order): t.set_color(cols[z[i]])
for p in (n1 - 0.5,):
    ax.axhline(p, color="#333", lw=1); ax.axvline(p, color="#333", lw=1)
ax.set_xticks(np.arange(-.5, 14), minor=True); ax.set_yticks(np.arange(-.5, 14), minor=True)
ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
ax.set_xlabel("neighbour $j$ (source)"); ax.set_ylabel("district $i$ (receiver)")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label(r"posterior mean $\hat w_{ij}$")
ax.set_title(r"(a) $\hat{W}$; rows sum to one, grey = not adjacent", fontsize=10)
# (b) network on map
ax2 = fig.add_axes([0.47, 0.03, 0.52, 0.88])
polys = [shape(s.__geo_interface__) for s in shapefile.Reader(shp=open("../data/kalbar.shp", "rb")).shapes()]
pts = []
for i, p in enumerate(polys):
    for g in (p.geoms if p.geom_type == "MultiPolygon" else [p]):
        x, y = g.exterior.xy; ax2.fill(x, y, color=cols[z[i]], alpha=0.13, ec="white", lw=0.8)
    c = p.representative_point(); pts.append([c.x, c.y])
pts = np.array(pts)
# nudge the two small cities away from their large neighbours
for nm, dx, dy in [("Kota Pontianak", -0.05, 0.0), ("Kota Singkawang", -0.05, 0.03)]:
    k = names.index(nm); pts[k] += [dx, dy]
for i in range(14):
    for j in range(14):
        if A[i, j]:
            w = Wb[i, j]
            ar = FancyArrowPatch(pts[j], pts[i], connectionstyle="arc3,rad=0.18",
                                 arrowstyle="-|>,head_length=4,head_width=2.2", mutation_scale=1,
                                 lw=0.4 + 4.2 * w, color=cols[z[j]], alpha=0.8,
                                 shrinkA=7, shrinkB=7, zorder=2)
            ax2.add_patch(ar)
ax2.scatter(pts[:, 0], pts[:, 1], s=60, c=[cols[k] for k in z], ec="white", lw=1.2, zorder=3)
for i in range(14):
    ax2.text(pts[i, 0], pts[i, 1] + 0.11, ab[i], ha="center", fontsize=7.5, zorder=4,
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
ax2.set_aspect("equal"); ax2.axis("off")
leg = [Line2D([0], [0], color=cols[0], lw=2.5, label="from a block 1 district"),
       Line2D([0], [0], color=cols[1], lw=2.5, label="from a block 2 district")]
leg += [Line2D([0], [0], color="#555", lw=0.4 + 4.2 * w, label=f"$\\hat w_{{ij}}={w}$") for w in (0.15, 0.5, 1.0)]
ax2.legend(handles=leg, frameon=False, loc="lower left", fontsize=7.5)
ax2.set_title(r"(b) arrow $j\to i$: weight district $i$ gives to lagged FRP of neighbour $j$", fontsize=10)
plt.savefig("../output/figures/fig_weights.png", dpi=220)
