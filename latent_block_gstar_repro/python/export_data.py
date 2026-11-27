"""Write the processed West Kalimantan data set as plain CSV files for the reproducibility package."""
import numpy as np, pandas as pd, datetime as dt, sys
sys.argv = ["x"]
d = np.load("data/kalbar_prepared.npz", allow_pickle=True)
names = list(d["names"]); T, N = d["Y"].shape
x = pd.ExcelFile("data/dipa.xlsx")
frp = x.parse("FRP (KALBAR)"); key = frp[["iso_year", "iso_week"]].astype(int)
strip = lambda n: n.replace("Kota ", "")
TEMP = key.merge(x.parse("SUHU (KALBAR)"), on=["iso_year", "iso_week"], how="left")[[strip(n) for n in names]].values.astype(float)
w = x.parse("KECEPATAN ANGIN (KALBAR)")
spd = w.iloc[1:, [0, 1] + list(range(31, 45))].copy(); spd.columns = ["iso_year", "iso_week"] + list(w.iloc[0, 31:45])
spd = spd.astype(float); spd[["iso_year", "iso_week"]] = spd[["iso_year", "iso_week"]].astype(int)
WIND = key.merge(spd, on=["iso_year", "iso_week"], how="left")[[strip(n) for n in names]].values.astype(float)
assert np.allclose(d["Y"], frp[names].fillna(0).values)
rows = []
for t in range(T):
    for i in range(N):
        rows.append(dict(iso_year=int(d["year"][t]), iso_week=int(d["week"][t]),
                         week_start=dt.date.fromisocalendar(int(d["year"][t]), int(d["week"][t]), 1).isoformat(),
                         district=names[i], frp_max_mw=d["Y"][t, i], temperature=TEMP[t, i], wind_speed=WIND[t, i],
                         temperature_std=d["X"][t, i, 0], wind_speed_std=d["X"][t, i, 1], log_area_std=d["X"][t, i, 2],
                         status_lag1=int(d["I"][t, i]), status_dates_exact=int(d["exact_status"][t])))
pd.DataFrame(rows).to_csv("repro/data/kalbar_weekly.csv", index=False)
pd.DataFrame(dict(district=names, area_km2=d["area_km2"].round(2), centroid_lon=d["centroid"][:, 0].round(5),
                  centroid_lat=d["centroid"][:, 1].round(5))).to_csv("repro/data/districts.csv", index=False)
pd.DataFrame(d["A"].astype(int), index=names, columns=names).to_csv("repro/data/adjacency.csv")
pd.DataFrame([("2021-02-25", "2021-10-31", "start exact, end assumed"), ("2022-07-28", "2022-10-31", "both assumed"),
              ("2023-02-24", "2023-10-31", "exact"), ("2024-07-16", "2024-10-31", "exact"), ("2025-04-17", "2025-10-31", "exact")],
             columns=["start", "end", "note"]).to_csv("repro/data/status_periods.csv", index=False)
print(T, N, len(rows))
