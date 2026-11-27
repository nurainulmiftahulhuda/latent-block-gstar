# Monte Carlo study (Section 3). Usage:  Rscript 03_simulation.R S1 1 100
# Scenarios S1-S4 as in the paper; each replication simulates T + 8 weeks, fits the two-stage model,
# the latent-block GSTAR and the single-block GSTAR to the first T weeks, and scores 1-8-week forecasts.
source("glb_functions.R")
args <- commandArgs(trailingOnly = TRUE)
scen <- if (length(args)) args[1] else "S1"; r0 <- if (length(args) > 1) as.integer(args[2]) else 1
r1 <- if (length(args) > 2) as.integer(args[3]) else 10
Z_TRUE <- c(0, 0, 2, 1, 2, 2, 1, 0, 1, 2, 1, 0, 0, 1, 2) + 1
base <- list(alpha = c(0, 0.7, 1.4), phi = c(0.10, 0.25, 0.40), rho = c(0.10, 0.20, 0.30),
             delta = c(0, -0.4, -0.8), beta = 0.3, eta = c(0.6, 0.2), alpha0 = c(-1, 0, 1), phi0 = 0.4,
             rho0 = 0.3, delta0 = c(0, -0.4, -0.8), beta0 = 0.5, eta0 = c(1, 0.3), kappa = 2,
             theta = c(-1, 0.5, -0.5, 1, -1, -0.5))
scenario <- function(name) {
  t <- base; T <- 156
  if (name == "S2") {
    for (k in c("alpha", "phi", "rho", "delta", "alpha0", "delta0")) t[[k]] <- 0.5 * (t[[k]] + mean(t[[k]]))
    t$theta <- 0.5 * t$theta
  } else if (name == "S3") {
    t$rho <- c(0.15, 0.30, 0.45); t$phi <- c(0.10, 0.20, 0.30); t$theta <- 1.5 * t$theta
  } else if (name == "S4") T <- 104
  list(truth = t, T = T)
}
H <- 8; K <- 3; sc <- scenario(scen)
res <- list()
for (rep in r0:r1) {
  set.seed(20000 * as.integer(substr(scen, 2, 2)) + rep)
  Dfull <- simulate_glb(sc$truth, sc$T + H, Z_TRUE)
  Dtr <- subset_data(Dfull, 1, sc$T)
  yobs <- Dfull$Y[sc$T + 1:H, ]
  zk <- kmeans_labels(Dtr, K, seed = rep)
  f2 <- fit_glb(Dtr, K, n_iter = 30000, burn = 10000, thin = 20, z_fixed = zk, seed = rep, verbose = FALSE)
  fj <- fit_glb(Dtr, K, n_iter = 30000, burn = 10000, thin = 20, z_init = zk, gibbs_m = 5, seed = rep, verbose = FALSE)
  f1 <- fit_glb(Dtr, 1, n_iter = 30000, burn = 10000, thin = 20, seed = rep, verbose = FALSE)
  zhat <- vi_lb_point(fj$z)$z
  cover <- function(f, nm) { M <- do.call(rbind, lapply(f$draws, `[[`, nm)); q <- apply(M, 2, quantile, c(.05, .95))
                             as.integer(q[1, ] <= sc$truth[[nm]] & sc$truth[[nm]] <= q[2, ]) }
  res[[length(res) + 1]] <- data.frame(
    scenario = scen, rep = rep, ari_kmeans = ari(zk, Z_TRUE), ari_joint = ari(zhat, Z_TRUE),
    crps_two_stage = score_forecasts(forecast_glb(f2, Dfull, sc$T, H, seed = rep), yobs)[["crps"]],
    crps_joint = score_forecasts(forecast_glb(fj, Dfull, sc$T, H, seed = rep), yobs)[["crps"]],
    crps_gstar = score_forecasts(forecast_glb(f1, Dfull, sc$T, H, seed = rep), yobs)[["crps"]],
    cover_phi_joint = mean(cover(fj, "phi")), cover_rho_joint = mean(cover(fj, "rho")),
    cover_phi_two_stage = mean(cover(f2, "phi")), cover_rho_two_stage = mean(cover(f2, "rho")))
  cat(scen, rep, "ARI", round(res[[length(res)]]$ari_joint, 2), "\n")
}
out <- do.call(rbind, res)
write.csv(out, sprintf("sim_%s_%d_%d.csv", scen, r0, r1), row.names = FALSE)
print(colMeans(out[, -(1:2)]))
