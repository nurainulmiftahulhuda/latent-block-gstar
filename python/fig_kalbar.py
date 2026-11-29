"""Map of estimated blocks and forest plot of block-specific effects (West Kalimantan)."""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import shapefile
from shapely.geometry import shape
res = json.load(open(sys.argv[1])); smp = np.load(sys.argv[2]); shp = sys.argv[3]; out = sys.argv[4]
K = res["K"]; names = res["names"]
prob = np.array(res["membership_prob"], float); prob /= prob.sum(1, keepdims=True)
zhat = np.array(res["zhat"])
polys = [shape(s.__geo_interface__) for s in shapefile.Reader(shp=open(shp, "rb")).shapes()]
cols = ["#2F6EB5", "#E45756", "#54A24B", "#F58518"]
fig = plt.figure(figsize=(11.5, 4.6))
ax = fig.add_axes([0.01, 0.05, 0.43, 0.85])
for i, p in enumerate(polys):
    geoms = p.geoms if p.geom_type == "MultiPolygon" else [p]
    for g in geoms:
        x, y = g.exterior.xy
        ax.fill(x, y, color=cols[zhat[i]], alpha=0.35 + 0.65 * prob[i, zhat[i]], ec="white", lw=0.8)
    c = p.representative_point()
    lab = names[i].replace("Kota ", "Kota\n") if names[i].startswith("Kota") else names[i]
    if names[i] in ("Kota Pontianak", "Kota Singkawang"):
        ax.annotate(lab.replace("\n", " "), (c.x, c.y), xytext=(c.x - 1.3, c.y + (0.35 if "Singk" in lab else -0.35)),
                    fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
    else:
        ax.text(c.x, c.y, lab, fontsize=7, ha="center", va="center")
for k in range(K):
    ax.fill([], [], color=cols[k], label=f"block {k+1}")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_aspect("equal"); ax.axis("off")
x0, x1 = ax.get_xlim(); ax.set_xlim(x0 - 0.9, x1)
ax.set_title("(a) point partition; shading = posterior probability", fontsize=10)
# locator globe
from mpl_toolkits.basemap import Basemap
axg = fig.add_axes([0.31, 0.11, 0.14, 0.33])
m = Basemap(projection="ortho", lat_0=0, lon_0=112, resolution="l", ax=axg)
m.drawmapboundary(fill_color="#eef3f7", color="#888", linewidth=0.6)
m.fillcontinents(color="#d9d9d6", lake_color="#eef3f7")
m.drawcoastlines(linewidth=0.25, color="#999")
m.drawparallels(range(-60, 61, 30), linewidth=0.2, color="#bbb", dashes=[1, 0])
m.drawmeridians(range(0, 360, 30), linewidth=0.2, color="#bbb", dashes=[1, 0])
for p in polys:
    for g in (p.geoms if p.geom_type == "MultiPolygon" else [p]):
        lon, lat = g.exterior.xy; x, y = m(list(lon), list(lat)); axg.fill(x, y, color="#222", lw=0)
x0b, y0b = m(108.0, -3.3); x1b, y1b = m(114.5, 2.4)
axg.plot([x0b, x1b, x1b, x0b, x0b], [y0b, y0b, y1b, y1b, y0b], color="#222", lw=0.7)
axg.set_title("West Kalimantan", fontsize=7, pad=2)

# forest plot
ax2 = fig.add_axes([0.52, 0.12, 0.46, 0.76])
pars = [("phi", r"$\phi_k$"), ("rho", r"$\rho_k$"), ("delta", r"$\delta_k$"), ("delta0", r"$\delta^0_k$")]
yl, yt = [], []
pos = 0
for p, lab in pars:
    v = smp[p]
    for k in range(K):
        q = np.quantile(v[:, k], [0.05, 0.5, 0.95])
        ax2.plot([q[0], q[2]], [pos, pos], color=cols[k], lw=2)
        ax2.plot(q[1], pos, "o", color=cols[k], ms=5)
        yt.append(pos); yl.append(f"{lab}, block {k+1}")
        pos -= 1
    pos -= 0.6
ax2.axvline(0, color="grey", lw=0.8, ls="--")
ax2.set_yticks(yt); ax2.set_yticklabels(yl, fontsize=8)
ax2.set_xlabel("posterior median and 90% credible interval", fontsize=8); ax2.tick_params(axis="x", labelsize=8)
ax2.set_title("(b) block-specific dynamics and emergency-status associations", fontsize=10)
plt.savefig(out, dpi=200)
