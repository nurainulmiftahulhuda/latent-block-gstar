# Fit the latent-block GSTAR (K = 2) to West Kalimantan, 2021-2025, and summarise the posterior.
# Run from this folder:  Rscript 01_fit_kalbar.R
source("glb_functions.R"); source("load_kalbar.R")
D <- load_kalbar()
fit <- fit_glb(D, K = 2, n_iter = 120000, burn = 40000, thin = 40, gibbs_every = 10, seed = 11)
pp <- vi_lb_point(fit$z)
cat("\nPoint partition:\n"); print(split(D$districts, pp$z))
cat("\nPosterior probability of block 2:\n"); print(round(setNames(colMeans(fit$z == 2), D$districts), 2))
cat("\nPosterior means and 90% intervals:\n"); print(lapply(summarise_fit(fit), round, 2))
saveRDS(fit, "fit_kalbar_K2.rds")
