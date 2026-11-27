# Latent-block GSTAR for weekly fire radiative power in West Kalimantan

Code and processed data for the paper *A latent-block GSTAR model for weekly fire radiative power in
West Kalimantan* (Huda, Slaoui, Imro'ah and Ayyash).

## Contents

| Folder | What it holds |
|---|---|
| `data/` | Processed data set (CSV) and the same data as a NumPy archive |
| `R/` | Complete implementation in base R (no packages needed) |
| `python/` | The implementation used for the results in the paper (JAX/NumPyro) |
| `output/` | Created by the Python scripts |

## Data

`data/kalbar_weekly.csv` has one row per district and ISO week, 2021 week 1 to 2025 week 52
(14 districts x 260 weeks):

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

`data/adjacency.csv` is the 14 x 14 contiguity matrix (shared boundary), `data/districts.csv` gives
area (km2, equal-area projection EPSG:6933) and centroid, and `data/status_periods.csv` the
emergency-status periods used.

## R

Run the scripts from inside `R/`:

```
Rscript 01_fit_kalbar.R            # K = 2 fit to 2021-2025: partition, posterior summaries
Rscript 02_rolling_validation.R    # rolling-origin selection (2023-2024) and test (2025)
Rscript 03_simulation.R S1 1 100   # Monte Carlo study, scenario S1, replications 1-100
```

`glb_functions.R` contains the model, the sampler, prediction, scoring and the simulator.
The R sampler updates the labels and block proportions by exact Gibbs steps, as in the paper, but
uses adaptive random-walk Metropolis (started at the posterior mode) for the continuous
parameters instead of NUTS. It targets the same posterior: on the West Kalimantan data it returns
the same partition and posterior means within Monte Carlo error of the values reported in the paper.
The log-likelihood agrees with the Python implementation to six decimal places.

## Python

```
cd python
python3 fit_kalbar.py final ../data/kalbar_prepared.npz ../output 2   # final fit, 4 chains
python3 rolling_kalbar.py                                             # rolling-origin validation
python3 theta0_kalbar.py                                              # model with Theta = 0
python3 mc2.py S1 0 99 res.jsonl                                      # Monte Carlo, S1-S4
python3 mc_theta0.py S1 0 99 res_theta0.jsonl                         # Theta = 0 on the same data sets
python3 mc3.py S5 0 49 res_s56.jsonl                                  # S5 (30 districts), S6 (no blocks)
python3 conv.py S1 0 9 res_conv.jsonl                                 # four-chain convergence checks
python3 make_tables3.py tables_sim.tex                                # tables of Section 3
```

`make_tables3.py` reads the result files from the working folder; the result files used for the
paper are in `output/simulation/` (copy them next to the script to rebuild the tables), and the
application results (final fits, rolling-origin validation, Theta = 0 fit) are in `output/`.

```
```

Requirements: Python 3.10+, jax, numpyro, numpy, scipy, pandas. `prep_kalbar.py` and
`export_data.py` rebuild the processed data from the project workbook and the district boundary
file, which are not included; the processed data are.

## Licence and citation

Please cite the paper when using the code or data. FRP data: NASA FIRMS (MODIS Collection 6.1);
meteorological data: MERRA-2 via NASA Giovanni.
