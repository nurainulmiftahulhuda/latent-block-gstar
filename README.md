# Latent-block GSTAR for weekly fire radiative power in West Kalimantan

Code, processed data and saved results for the paper *A latent-block GSTAR model for weekly fire
radiative power in West Kalimantan* (Huda, Slaoui and Imro'ah).

Every table and figure in the paper and in the Supplementary Material can be rebuilt in a few
minutes from the saved results in `output/`. The MCMC runs that produced those results can also be
repeated from scratch with the scripts and seeds listed below.

## 1. Software

| | Version used |
|---|---|
| Python | 3.13.18 |
| jax | 0.12.1 |
| numpyro | 0.22.0 |
| numpy | 2.3.5 |
| scipy | 1.18.1 |
| pandas | 3.0.5 |
| matplotlib | 3.10.9 |
| pyshp, shapely (maps only) | 2.3.1, 2.2.0 |
| R (independent implementation) | 4.3.3, base R only |

```
pip install -r requirements.txt
```

All results were computed on CPU. Older versions of jax/numpyro should work, but draws for a given
seed are only guaranteed identical with the versions above.

## 2. Folder layout

| Folder | What it holds |
|---|---|
| `data/` | Processed data (CSV and NumPy archive) and district boundaries (`kalbar.shp`) |
| `python/` | Implementation used for all results in the paper, plus table and figure scripts |
| `R/` | Independent implementation in base R (Section 7) |
| `output/` | Saved results; figure and table scripts write to `output/figures/` and `output/*.tex` |

**Run every Python script from inside `python/`**; all paths are relative to that folder.

## 3. Quick start: rebuild all tables and figures from the saved results

```
cd python
python3 make_tables3.py          # Tables 6-8 and Table S3      -> ../output/tables_sim.tex
python3 tables_application.py    # Tables 10-11                 -> ../output/table_app_k.tex, table_app_par.tex
python3 fig_design2.py           # Figure 2
python3 fig_descriptive.py       # Figure 3
python3 fig_kalbar.py ../output/kalbar_final_K2.json ../output/kalbar_final_K2_samples.npz ../data/kalbar.shp ../output/figures/fig_kalbar.png        # Figure 4
python3 prior_predictive.py      # Figure S1 (prior draws, about 15 s)
python3 fit_node.py              # Table S2, columns 1-4 (about 1-2 min)
python3 holdout_node.py          # Table S2, log score 2025
python3 fig_likelihood.py        # Figure S2
python3 weights_post.py          # posterior mean weight matrix  -> ../output/W_post.npz
python3 table_weights.py         # Table S4                      -> ../output/table_weights.tex
python3 fig_weights.py           # Figure S3
python3 fig_pred.py              # Figure S4
python3 fig_kalbar_K3.py ../output/kalbar_final_K3.json ../output/kalbar_final_K3_samples.npz ../data/kalbar.shp ../output/figures/fig_kalbar_K3.png  # Figure S5
```

Figures are written to `output/figures/` under the file names used in the manuscript source.

## 4. Map from results to scripts

### Main text

| Item | Content | Script | Saved result it reads |
|---|---|---|---|
| Table 1 | Priors | `glb.py` (model definition, `PRIOR`) | — |
| Tables 4-5 | Simulation truth and scenarios | `truth2.py`, `mc3.py` (S5-S6) | — |
| Table 6 | Partition recovery, forecasts | `mc2.py`, `mc_theta0.py`, `mc3.py` → `make_tables3.py` | `output/simulation/r2_*.jsonl`, `r_theta0*.jsonl`, `r_s56*.jsonl` |
| Table 7 | Parameter recovery | `mc2.py` → `make_tables3.py` | `output/simulation/r2_*.jsonl` |
| Table 8 | Scenarios S5-S6 | `mc3.py` → `make_tables3.py` | `output/simulation/r_s56*.jsonl` |
| Table 9 | Emergency-status periods | — | `data/status_periods.csv` |
| Table 10 | Rolling-origin selection and 2025 test | `rolling_kalbar.py` → `tables_application.py` | `output/rolling.json` |
| Table 11 | Posterior summaries, K = 2 | `fit_kalbar.py final ... 2` → `tables_application.py` | `output/kalbar_final_K2.json` |
| Eqs. (fitted model) | Posterior means | `fit_kalbar.py final ... 2` | `output/kalbar_final_K2.json` |
| Θ = 0 statement (Sec. 4.2) | K = 2 with Θ = 0, 2021-2025 | `theta0_kalbar.py` | `output/theta0.json` |
| Figure 1 | Dependence structure | drawn in LaTeX (TikZ) | — |
| Figure 2 | Simulation design | `fig_design2.py` | — (simulates with seed 7) |
| Figure 3 | Descriptive plot | `fig_descriptive.py` | `data/kalbar_prepared.npz` |
| Figure 4 | Partition map and coefficients, K = 2 | `fig_kalbar.py` | `output/kalbar_final_K2.json`, `output/kalbar_final_K2_samples.npz` |

### Supplementary Material

| Item | Content | Script | Saved result it reads |
|---|---|---|---|
| S1, Figure S1 | Prior predictive check | `prior_predictive.py` | writes `output/prior/prior_predictive.json` |
| S2, Table S1 | Prior sensitivity | `sens_prior.py theta ...`, `sens_prior.py delta ...` | `output/prior/sens_prior_theta.json`, `sens_prior_delta.json` |
| S3, Table S2 | Tweedie vs hurdle-Gamma | `fit_node.py`, `holdout_node.py` | `output/likelihood/node_compare.json`, `node_holdout.json` |
| S3, Figure S2 | PIT and zero shares | `fig_likelihood.py` | `output/likelihood/node_compare.json` |
| S4, Table S3 | Convergence on simulated data | `conv.py` → `make_tables3.py` | `output/simulation/r_conv*.jsonl` |
| S5, Table S4, Figure S3 | Posterior mean weight matrix | `weights_post.py` → `table_weights.py`, `fig_weights.py` | `output/kalbar_final_K2_samples.npz` → `output/W_post.npz` |
| S6, Figure S4 | 2025 predictive distributions | `predict_kalbar.py` → `fig_pred.py` | `output/pred2025.npz` |
| S7, Table S5 | Three-block model, eight long chains | `k3_long.py cons`, `k3_long.py alt` → `k3_summary.py` | `output/kalbar_long_K3.json` |
| S7, Figure S5 | Three-block partition and coefficients | `fit_kalbar.py final ... 3` → `fig_kalbar_K3.py` | `output/kalbar_final_K3.json`, `output/kalbar_final_K3_samples.npz` |

The posterior draws of the eight long K = 3 chains (about 100 MB) are not included; `k3_long.py`
recreates them and `k3_summary.py` turns them into `kalbar_long_K3.json`, which is included.

## 5. Re-running the MCMC from scratch

```
cd python
# Application (Section 4)
python3 fit_kalbar.py final ../data/kalbar_prepared.npz ../output 2   # K = 2, 4 chains, 2000 warm-up + 10000 draws
python3 fit_kalbar.py final ../data/kalbar_prepared.npz ../output 3   # K = 3, same settings
python3 rolling_kalbar.py                                             # Table 10
python3 theta0_kalbar.py                                              # K = 2 with Theta = 0
python3 predict_kalbar.py                                             # draws for Figure S4
python3 k3_long.py cons; python3 k3_long.py alt; python3 k3_summary.py
python3 sens_prior.py theta ../output/prior/sens_prior_theta.json
python3 sens_prior.py delta ../output/prior/sens_prior_delta.json

# Simulation (Section 3); each call appends one JSON line per replication and can be resumed
python3 mc2.py S1 0 99 r2_S1.jsonl          # repeat for S2, S3, S4
python3 mc_theta0.py S1 S2 S3 S4 0 99 r_theta0.jsonl
python3 mc3.py S5 S6 0 49 r_s56.jsonl
python3 conv.py S1 S2 S3 S4 S5 S6 0 9 r_conv.jsonl
python3 make_tables3.py                     # uses files in the working folder if present, otherwise output/simulation/
```

The MCMC runs are the expensive part; the simulation study was run in parallel batches, which is why
the saved results are split into `*_A`/`*_B` (or `*`/`*B`) files.

## 6. Random seeds

All randomness is controlled by explicit seeds (NumPy `default_rng` for data, starting partitions and
forecasts; `jax.random.PRNGKey` for MCMC).

| Script | Seeds |
|---|---|
| `mc2.py` (S1-S4) | data `20000*s + r` (s = scenario number, r = replication); k-means `r`; MCMC `r`; forecasts `r` |
| `mc_theta0.py` | same data seeds as `mc2.py` (identical data sets); k-means and MCMC `r`; forecasts `10000 + r` |
| `mc3.py` (S5-S6) | data `30000*s + r`; k-means, MCMC and forecasts `r` |
| `conv.py` | data as in `mc2.py`/`mc3.py`; label perturbation `777 + r`; chain c: k-means `1000*c + r`, MCMC `100*c + r` |
| `fit_kalbar.py final` | k-means and MCMC `11`; predictive draws `K` |
| `rolling_kalbar.py` | k-means and MCMC `K`; predictive draws `K + t0` (t0 = origin week) |
| `theta0_kalbar.py` | MCMC `11` |
| `predict_kalbar.py` | predictive draws `K` |
| `k3_long.py` | `31` (start from preliminary partition), `32` (alternative start) |
| `sens_prior.py` | k-means `7`, MCMC `13` |
| `prior_predictive.py` | `2026` |
| `fit_node.py` | randomised PIT `1` |
| `fig_design2.py` | `7` |

## 7. R implementation

The R code in `R/` is a separate implementation in base R (no packages), provided for readers who do
not use Python. Run from inside `R/`:

```
Rscript 01_fit_kalbar.R            # K = 2 fit to 2021-2025 (seed 11)
Rscript 02_rolling_validation.R    # rolling-origin selection (2023-2024) and test (2025)
Rscript 03_simulation.R S1 1 100   # Monte Carlo, scenario S1, replications 1-100 (seed 20000*s + r)
```

It updates the labels and block proportions by the same exact Gibbs steps, but uses adaptive
random-walk Metropolis for the continuous parameters instead of NUTS. The log-likelihood agrees with
the Python implementation to six decimal places, and on the West Kalimantan data it returns the same
partition and posterior means within Monte Carlo error. Because R and NumPy use different random
number generators, the R simulation draws different data sets from the same seeds; the numbers in
the paper come from the Python code.

## 8. Data

`data/kalbar_weekly.csv` has one row per district and ISO week, 2021 week 1 to 2025 week 52
(14 districts × 260 weeks):

| Column | Meaning |
|---|---|
| `iso_year`, `iso_week`, `week_start` | ISO week and its Monday |
| `district` | District or city (kabupaten/kota) |
| `frp_max_mw` | Weekly maximum fire radiative power over the district, MW (NASA FIRMS, MODIS); 0 = no detection |
| `temperature`, `wind_speed` | Weekly district averages from MERRA-2 (NASA Giovanni), units as in the source |
| `temperature_std`, `wind_speed_std` | The same, standardised over all district-weeks |
| `log_area_std` | Standardised log district area |
| `status_lag1` | 1 if the province-wide emergency status for smoke was in force in the previous week (at least 4 of 7 days) |
| `status_dates_exact` | 1 for 2023-2025, where both status dates are documented; 0 where a date was assumed |

`data/adjacency.csv` is the 14 × 14 contiguity matrix (shared boundary), `data/districts.csv` gives
area (km², equal-area projection EPSG:6933) and centroid, `data/status_periods.csv` the
emergency-status periods, and `data/kalbar.shp` the district polygons in the row order of
`districts.csv` (used for the maps only). `data/kalbar_prepared.npz` holds the same data in the form
read by the Python code. `prep_kalbar.py` and `export_data.py` document how the processed data were
built from the raw project files, which are not included.

## Citation

Please cite the paper when using the code or data. FRP data: NASA FIRMS (MODIS Collection 6.1);
meteorological data: MERRA-2 via NASA Giovanni.
