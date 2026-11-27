"""Prepare West Kalimantan data for the latent-block GSTAR.

Outputs data/kalbar_prepared.npz with Y (T x N), X (T x N x q), I (T x N), S (T x 4), A (N x N),
names, weeks, area. Uses the 14 polygons of Kalimantan_Barat.shp (no attribute table; order
matched to names by location, which is alphabetical) and the "(KALBAR)" sheets of the DIPA file.
"""
import sys, datetime as dt
import numpy as np, pandas as pd
import shapefile
from shapely.geometry import shape
from shapely.ops import transform
import pyproj

xlsx, shp, out = sys.argv[1], sys.argv[2], sys.argv[3]

NAMES = ["Bengkayang", "Kapuas Hulu", "Kayong Utara", "Ketapang", "Kota Pontianak", "Kota Singkawang",
         "Kubu Raya", "Landak", "Melawi", "Mempawah", "Sambas", "Sanggau", "Sekadau", "Sintang"]

# ---------------- geometry
r = shapefile.Reader(shp=open(shp, "rb"))
polys = [shape(s.__geo_interface__).buffer(0) for s in r.shapes()]
cent = np.array([[p.centroid.x, p.centroid.y] for p in polys])
# sanity checks on the name assignment (lon, lat of centroids)
assert cent[1, 0] > 112 and cent[3, 1] < -1.5 and cent[10, 1] > 1.2, "polygon order not as expected"
assert polys[4].area == min(p.area for p in polys), "Kota Pontianak should be the smallest polygon"
proj = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True).transform   # equal area
area_km2 = np.array([transform(proj, p).area / 1e6 for p in polys])
N = len(polys)
A = np.zeros((N, N))
for i in range(N):
    for j in range(i + 1, N):
        if polys[i].buffer(1e-4).intersection(polys[j].buffer(1e-4)).length > 0 or \
           polys[i].buffer(1e-4).intersects(polys[j].buffer(1e-4)):
            inter = polys[i].buffer(1e-3).intersection(polys[j].buffer(1e-3))
            if inter.area > 0:
                A[i, j] = A[j, i] = 1

# ---------------- weekly series
x = pd.ExcelFile(xlsx)
frp = x.parse("FRP (KALBAR)")
assert list(frp.columns[2:]) == NAMES
key = frp[["iso_year", "iso_week"]].astype(int)
Y = frp[NAMES].fillna(0).values.astype(float)

tmp = key.merge(x.parse("SUHU (KALBAR)"), on=["iso_year", "iso_week"], how="left")
strip = lambda n: n.replace("Kota ", "")
TEMP = tmp[[strip(n) for n in NAMES]].values.astype(float)

w = x.parse("KECEPATAN ANGIN (KALBAR)")
spd = w.iloc[1:, [0, 1] + list(range(31, 45))].copy()
spd.columns = ["iso_year", "iso_week"] + list(w.iloc[0, 31:45])
spd = spd.astype(float)
spd[["iso_year", "iso_week"]] = spd[["iso_year", "iso_week"]].astype(int)
WIND = key.merge(spd, on=["iso_year", "iso_week"], how="left")[[strip(n) for n in NAMES]].values.astype(float)
assert not np.isnan(TEMP).any() and not np.isnan(WIND).any()

T = len(key)
z = lambda a: (a - a.mean()) / a.std()
la = np.log(area_km2)
X = np.stack([z(TEMP), z(WIND), np.repeat(((la - la.mean()) / la.std())[None, :], T, 0)], axis=-1)

# ---------------- province-wide emergency status (siaga darurat bencana asap)
# exact: 2023-2025; assumed end 31 Oct for 2021 and start 28 Jul / end 31 Oct for 2022 (see text)
PERIODS = [("2021-02-25", "2021-10-31"), ("2022-07-28", "2022-10-31"), ("2023-02-24", "2023-10-31"),
           ("2024-07-16", "2024-10-31"), ("2025-04-17", "2025-10-31")]
days = [(dt.date.fromisoformat(a), dt.date.fromisoformat(b)) for a, b in PERIODS]
Iweek = np.zeros(T)
for t, (yy, ww) in enumerate(key.values):
    monday = dt.date.fromisocalendar(int(yy), int(ww), 1)
    week_days = [monday + dt.timedelta(d) for d in range(7)]
    on = sum(any(a <= d <= b for a, b in days) for d in week_days)
    Iweek[t] = 1.0 if on >= 4 else 0.0
# status in force in the previous week (reduces feedback from current-week fire)
Ilag = np.concatenate([[0.0], Iweek[:-1]])
I = np.repeat(Ilag[:, None], N, axis=1)
exact = np.array([yy >= 2023 for yy, ww in key.values])

wk = key.iso_week.values
S = np.column_stack([np.cos(2 * np.pi * h * wk / 52.18) if f == "c" else np.sin(2 * np.pi * h * wk / 52.18)
                     for h in (1, 2) for f in ("c", "s")])

np.savez(out, Y=Y, yt=np.log1p(Y), X=X, I=I, S=S, A=A, names=np.array(NAMES),
         year=key.iso_year.values, week=wk, area_km2=area_km2, centroid=cent, exact_status=exact)
print("T", T, "N", N, "zero share", round((Y == 0).mean(), 3))
print("weeks with status (lagged):", int(Ilag.sum()), "by year:",
      {int(y): int(Ilag[key.iso_year.values == y].sum()) for y in np.unique(key.iso_year)})
print("neighbours per district:", dict(zip(NAMES, A.sum(1).astype(int))))
print("area km2:", dict(zip(NAMES, area_km2.round(0))))
