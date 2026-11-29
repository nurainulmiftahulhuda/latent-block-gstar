# Rolling-origin validation (Section 4.2).
# Selection: origins at the start of 2023 and 2024, each fit on all earlier weeks, one-week-ahead forecasts
# for that year; candidates K = 1..4 (free Theta) and K = 2..4 (Theta = 0). Test: 2025 only, refitting at
# weeks 1, 14, 27 and 40 of 2025.
source("glb_functions.R"); source("load_kalbar.R")
D <- load_kalbar()
first <- function(y) which(D$year == y)[1]
score_fold <- function(K, tz, t0, t1, two_stage = FALSE, iters = 40000) {
  Dtr <- subset_data(D, 1, t0 - 1)
  zf <- if (two_stage) kmeans_labels(Dtr, K, seed = K) else NULL
  f <- fit_glb(Dtr, K, n_iter = iters, burn = iters / 2, thin = 20, z_fixed = zf, theta_zero = tz,
               seed = K, verbose = FALSE)
  pr <- one_step_predictive(f, D, t0, t1, seed = K + t0)
  y <- D$Y[t0:t1, , drop = FALSE] * D$scale
  c(score_forecasts(pr * D$scale, y), n = length(y))
}
pool <- function(parts) {
  n <- sapply(parts, `[[`, "n")
  c(crps = sum(sapply(parts, `[[`, "crps") * n) / sum(n),
    rmse = sqrt(sum(sapply(parts, `[[`, "rmse")^2 * n) / sum(n)),
    cover90 = sum(sapply(parts, `[[`, "cover90") * n) / sum(n))
}
cands <- rbind(data.frame(K = 1:4, tz = FALSE), data.frame(K = 2:4, tz = TRUE))
sel <- t(sapply(seq_len(nrow(cands)), function(r) {
  parts <- lapply(c(2023, 2024), function(y) as.list(score_fold(cands$K[r], cands$tz[r], first(y), first(y + 1) - 1)))
  pool(parts)
}))
rownames(sel) <- paste0("K", cands$K, ifelse(cands$tz, " Theta=0", ""))
print(round(sel, 3))
b <- which.min(sel[, "crps"]); Kb <- cands$K[b]; tzb <- cands$tz[b]
origins <- c(first(2025) + c(0, 13, 26, 39), nrow(D$Y) + 1)
test_fold <- function(K, tz, ts) pool(lapply(1:4, function(j) as.list(score_fold(K, tz, origins[j], origins[j + 1] - 1, ts))))
test <- rbind(selected = test_fold(Kb, tzb, FALSE), gstar_K1 = test_fold(1, FALSE, FALSE),
              two_stage = test_fold(max(Kb, 2), tzb, TRUE))
print(round(test, 3))
