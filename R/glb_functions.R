# Latent-block GSTAR with hurdle-Gamma likelihood: core functions (base R only).
#
# Model (Section 2 of the paper), for district i and week t:
#   P(Y_it > 0) = p_it,  Y_it | Y_it > 0 ~ Gamma(shape = kappa, mean = mu_it)
#   log mu_it   = alpha[z_i] + phi[z_i] * yt_{i,t-1} + rho[z_i] * sum_j w_ij(z) yt_{j,t-1}
#                 + x_it' beta + s_t' eta + delta[z_i] * I_t
#   logit p_it  = alpha0[z_i] + phi0 * yt_{i,t-1} + rho0 * sum_j w_ij(z) yt_{j,t-1}
#                 + x_it' beta0 + s_t' eta0 + delta0[z_i] * I_t
#   w_ij(z)     = a_ij exp(theta[z_i, z_j]) / sum_m a_im exp(theta[z_i, z_m]),  theta[k, k] = 0
# with yt = log(1 + Y). Y is analysed in units of the median positive value.
#
# Inference: the labels z are updated by exact Gibbs steps, pi by its Dirichlet full conditional,
# and the continuous parameters by adaptive random-walk Metropolis on an unconstrained scale,
# started from the posterior mode with the partition held fixed. This targets the same posterior
# as the Gibbs-NUTS sampler used for the paper (Python); only the update for the continuous
# parameters differs.

# ------------------------------------------------------------------ data
# D is a list with Y (T x N), yt (T x N), X (T x N x q array), I (T x N), S (T x H), A (N x N)
make_data <- function(Y, X, I, S, A) {
  list(Y = Y, yt = log1p(Y), X = X, I = I, S = S, A = A)
}

subset_data <- function(D, t0, t1) {           # weeks t0..t1 (1-based, inclusive)
  idx <- t0:t1
  list(Y = D$Y[idx, , drop = FALSE], yt = D$yt[idx, , drop = FALSE], X = D$X[idx, , , drop = FALSE],
       I = D$I[idx, , drop = FALSE], S = D$S[idx, , drop = FALSE], A = D$A)
}

# ------------------------------------------------------------------ parameters
# unconstrained vector -> named list; layout depends on K, q, H and whether theta is fixed at 0
par_layout <- function(K, q, H, theta_zero = FALSE) {
  sizes <- c(a = K, u = K, v = K, delta = K, beta = q, eta = H, alpha0 = K, phi0 = 1, rho0 = 1,
             delta0 = K, beta0 = q, eta0 = H, logkappa = 1,
             theta = if (theta_zero || K == 1) 0 else K * (K - 1))
  ends <- cumsum(sizes)
  list(sizes = sizes, starts = ends - sizes + 1, ends = ends, d = sum(sizes), K = K, q = q, H = H,
       theta_zero = theta_zero)
}

# entries of th are ordered row-major over off-diagonal cells: (1,2),(1,3),...,(2,1),(2,3),...
theta_matrix <- function(th, K) {
  M <- matrix(0, K, K)
  if (K > 1 && length(th)) {
    k <- 0
    for (r in 1:K) for (c in 1:K) if (r != c) { k <- k + 1; M[r, c] <- th[k] }
  }
  M
}

unpack <- function(x, L) {
  g <- function(nm) if (L$sizes[[nm]] == 0) numeric(0) else x[L$starts[[nm]]:L$ends[[nm]]]
  a <- g("a"); K <- L$K
  alpha <- if (K == 1) a else cumsum(c(a[1], exp(a[-1])))          # ordered intercepts
  u <- g("u"); v <- g("v")
  rho <- tanh(u); phi <- (1 - abs(rho)) * tanh(v)                   # |phi| + |rho| < 1
  list(alpha = alpha, phi = phi, rho = rho, delta = g("delta"), beta = g("beta"), eta = g("eta"),
       alpha0 = g("alpha0"), phi0 = g("phi0"), rho0 = g("rho0"), delta0 = g("delta0"),
       beta0 = g("beta0"), eta0 = g("eta0"), kappa = exp(g("logkappa")),
       theta = theta_matrix(g("theta"), K), a = a, u = u, v = v, logkappa = g("logkappa"))
}

log_prior <- function(x, L) {
  p <- unpack(x, L); K <- L$K
  lp <- sum(dnorm(p$alpha, 0, 2.5, log = TRUE))
  if (K > 1) lp <- lp + sum(p$a[-1])                                 # Jacobian of the ordering map
  lp <- lp + sum(dnorm(p$phi, 0, 0.5, log = TRUE) + dnorm(p$rho, 0, 0.5, log = TRUE)
                 + log1p(-p$rho^2) + log1p(-abs(p$rho)) + log1p(-tanh(p$v)^2))
  lp <- lp + sum(dnorm(p$delta, 0, 1, log = TRUE)) + sum(dnorm(p$beta, 0, 1, log = TRUE)) +
    sum(dnorm(p$eta, 0, 1, log = TRUE)) + sum(dnorm(p$alpha0, 0, 2.5, log = TRUE)) +
    dnorm(p$phi0, 0, 1, log = TRUE) + dnorm(p$rho0, 0, 1, log = TRUE) +
    sum(dnorm(p$delta0, 0, 1, log = TRUE)) + sum(dnorm(p$beta0, 0, 1, log = TRUE)) +
    sum(dnorm(p$eta0, 0, 1, log = TRUE))
  lp <- lp + dgamma(p$kappa, 2, 1, log = TRUE) + p$logkappa          # Jacobian of log
  if (L$sizes[["theta"]] > 0) lp <- lp + sum(dnorm(x[L$starts[["theta"]]:L$ends[["theta"]]], 0, 1, log = TRUE))
  lp
}

weights_matrix <- function(z, Th, A) {
  Wn <- A * exp(Th[z, z, drop = FALSE])
  Wn / rowSums(Wn)
}

# predictors for weeks 2..T given the observed lags; returns list(logmu, lp) of (T-1) x N matrices
predictors <- function(z, p, D) {
  T <- nrow(D$Y); N <- ncol(D$Y)
  W <- weights_matrix(z, p$theta, D$A)
  lag <- D$yt[-T, , drop = FALSE]
  slag <- lag %*% t(W)
  Xb <- Xb0 <- 0
  for (k in seq_len(dim(D$X)[3])) {
    Xb <- Xb + D$X[-1, , k] * p$beta[k]; Xb0 <- Xb0 + D$X[-1, , k] * p$beta0[k]
  }
  seas <- as.vector(D$S[-1, , drop = FALSE] %*% p$eta); seas0 <- as.vector(D$S[-1, , drop = FALSE] %*% p$eta0)
  I <- D$I[-1, , drop = FALSE]
  rep_z <- function(v) matrix(v[z], T - 1, N, byrow = TRUE)
  logmu <- rep_z(p$alpha) + rep_z(p$phi) * lag + rep_z(p$rho) * slag + Xb + seas + rep_z(p$delta) * I
  lp <- rep_z(p$alpha0) + p$phi0 * lag + p$rho0 * slag + Xb0 + seas0 + rep_z(p$delta0) * I
  list(logmu = logmu, lp = lp)
}

softplus <- function(x) ifelse(x > 30, x, log1p(exp(x)))

# log-likelihood contributions, (T-1) x N
node_loglik <- function(z, p, D) {
  pr <- predictors(z, p, D)
  Y <- D$Y[-1, , drop = FALSE]; k <- p$kappa
  pos <- Y > 0; yp <- ifelse(pos, Y, 1)
  lg <- k * (log(k) - pr$logmu) + (k - 1) * log(yp) - k * yp * exp(-pr$logmu) - lgamma(k)
  ifelse(pos, -softplus(-pr$lp) + lg, -softplus(pr$lp))
}

loglik <- function(z, p, D) sum(node_loglik(z, p, D))

log_post_x <- function(x, z, D, L) {
  p <- unpack(x, L)
  if (any(!is.finite(c(p$alpha, p$kappa)))) return(-Inf)
  v <- loglik(z, p, D) + log_prior(x, L)
  if (is.finite(v)) v else -Inf
}

# ------------------------------------------------------------------ initial values
kmeans_labels <- function(D, K, seed = 0) {
  if (K == 1) return(rep(1L, ncol(D$Y)))
  yt <- D$yt; Tn <- nrow(yt)
  f <- cbind(colMeans(yt), colMeans(D$Y == 0),
             sapply(seq_len(ncol(yt)), function(i) suppressWarnings(cor(yt[-Tn, i], yt[-1, i]))))
  f[!is.finite(f)] <- 0
  f <- scale(f); f[!is.finite(f)] <- 0
  set.seed(seed)
  km <- kmeans(f, centers = K, nstart = 20)
  ord <- order(sapply(1:K, function(k) mean(yt[, km$cluster == k])))   # match ordered alpha
  match(km$cluster, ord)
}

# posterior mode for fixed z (optim, BFGS); returns mode and an approximate covariance
fit_mode <- function(D, K, z, theta_zero = FALSE, x0 = NULL, maxit = 2000) {
  L <- par_layout(K, dim(D$X)[3], ncol(D$S), theta_zero)
  if (is.null(x0)) {
    x0 <- numeric(L$d)
    if (K > 1) x0[L$starts[["a"]]:L$ends[["a"]]] <- c(-0.5, rep(log(0.5), K - 1))
    x0[L$starts[["logkappa"]]] <- 0
  }
  f <- function(x) { v <- log_post_x(x, z, D, L); if (is.finite(v)) -v else 1e10 }
  o <- optim(x0, f, method = "BFGS", control = list(maxit = maxit, reltol = 1e-10))
  Hs <- optimHess(o$par, f)
  S <- tryCatch(solve(Hs), error = function(e) NULL)
  if (is.null(S) || any(!is.finite(S)) || any(eigen(S, symmetric = TRUE, only.values = TRUE)$values <= 0))
    S <- diag(0.01, L$d)
  list(x = o$par, cov = (S + t(S)) / 2, L = L, value = -o$value)
}

# ------------------------------------------------------------------ sampler
# Gibbs for z (m randomly chosen labels per sweep) and pi; adaptive Metropolis for x.
fit_glb <- function(D, K, n_iter = 60000, burn = 20000, thin = 20, z_init = NULL, z_fixed = NULL,
                    theta_zero = FALSE, gibbs_every = 2, gibbs_m = NULL, seed = 1, verbose = TRUE) {
  set.seed(seed)
  N <- ncol(D$Y)
  if (is.null(gibbs_m)) gibbs_m <- N
  z <- if (!is.null(z_fixed)) z_fixed else if (!is.null(z_init)) z_init else kmeans_labels(D, K, seed)
  m0 <- fit_mode(D, K, z, theta_zero)
  L <- m0$L; x <- m0$x; d <- L$d
  Sig <- m0$cov; sc <- 2.38^2 / d
  cholS <- chol(sc * Sig + diag(1e-10, d))
  lpost <- log_post_x(x, z, D, L)
  pi_ <- rep(1 / K, K)
  keep <- seq(burn + thin, n_iter, by = thin)
  out_x <- matrix(NA, length(keep), d); out_z <- matrix(NA_integer_, length(keep), N)
  mu_run <- x; C_run <- Sig; acc <- 0; j <- 0
  for (it in 1:n_iter) {
    # continuous parameters: random-walk Metropolis with proposal covariance adapted during burn-in
    prop <- x + as.vector(rnorm(d) %*% cholS)
    lp_new <- log_post_x(prop, z, D, L)
    if (log(runif(1)) < lp_new - lpost) { x <- prop; lpost <- lp_new; acc <- acc + 1 }
    if (it <= burn && it > 500) {
      w <- 1 / (it - 500 + 1)
      dx <- x - mu_run; mu_run <- mu_run + w * dx
      C_run <- (1 - w) * C_run + w * tcrossprod(dx)
      if (it %% 200 == 0) {
        ar <- acc / it
        sc <- sc * exp(ifelse(ar > 0.234, 0.05, -0.05))
        cholS <- tryCatch(chol(sc * C_run + diag(1e-8, d)), error = function(e) cholS)
      }
    }
    # labels and block proportions
    if (is.null(z_fixed) && K > 1 && it %% gibbs_every == 0) {
      p <- unpack(x, L)
      for (i in sample.int(N, gibbs_m)) {
        ll <- sapply(1:K, function(k) { zz <- z; zz[i] <- k; loglik(zz, p, D) }) + log(pi_)
        pr <- exp(ll - max(ll)); z[i] <- sample.int(K, 1, prob = pr)
      }
      g <- rgamma(K, 1 + tabulate(z, K)); pi_ <- g / sum(g)
      lpost <- log_post_x(x, z, D, L)
    }
    if (it %in% keep) { j <- j + 1; out_x[j, ] <- x; out_z[j, ] <- z }
    if (verbose && it %% 10000 == 0) cat(sprintf("iter %d  acceptance %.2f\n", it, acc / it))
  }
  draws <- lapply(seq_len(nrow(out_x)), function(s) unpack(out_x[s, ], L))
  list(x = out_x, z = out_z, draws = draws, L = L, K = K, acceptance = acc / n_iter, theta_zero = theta_zero)
}

# posterior summaries of the block-indexed and shared parameters
summarise_fit <- function(fit, probs = c(0.05, 0.95)) {
  nm <- c("alpha", "phi", "rho", "delta", "alpha0", "delta0", "phi0", "rho0", "beta", "beta0", "kappa")
  if (fit$K > 1 && !fit$theta_zero) nm <- c(nm, "theta")
  res <- list()
  for (n in nm) {
    M <- if (n == "theta") t(sapply(fit$draws, function(p) p$theta[row(p$theta) != col(p$theta)]))
         else do.call(rbind, lapply(fit$draws, function(p) p[[n]]))
    if (is.null(dim(M))) M <- matrix(M, ncol = 1)
    res[[n]] <- rbind(mean = colMeans(M), apply(M, 2, quantile, probs = probs))
  }
  res
}

# ------------------------------------------------------------------ point partition
# Minimiser, over the sampled partitions, of the posterior expected lower bound to the variation of
# information (Wade and Ghahramani, 2018).
vi_lb_point <- function(Z) {
  N <- ncol(Z)
  psm <- matrix(0, N, N)
  for (s in seq_len(nrow(Z))) psm <- psm + outer(Z[s, ], Z[s, ], "==")
  psm <- psm / nrow(Z)
  cand <- unique(Z)
  score <- apply(cand, 1, function(c) {
    same <- outer(c, c, "==")
    sum(log2(rowSums(same))) - 2 * sum(log2(rowSums(same * psm)))
  })
  list(z = cand[which.min(score), ], psm = psm)
}

ari <- function(a, b) {
  tab <- table(a, b); n <- sum(tab)
  cmb <- function(x) sum(x * (x - 1) / 2)
  idx <- cmb(tab); ea <- cmb(rowSums(tab)); eb <- cmb(colSums(tab)); tot <- n * (n - 1) / 2
  exp_idx <- ea * eb / tot; mx <- (ea + eb) / 2
  if (mx == exp_idx) return(1)
  (idx - exp_idx) / (mx - exp_idx)
}

# ------------------------------------------------------------------ prediction and scoring
# one-week-ahead predictive draws for weeks t0..t1 of D (1-based), using observed lags
one_step_predictive <- function(fit, D, t0, t1, ndraw = 200, seed = 1) {
  set.seed(seed)
  S <- length(fit$draws); idx <- sample.int(S, min(ndraw, S))
  N <- ncol(D$Y); H <- t1 - t0 + 1
  out <- array(0, c(length(idx), H, N))
  for (r in seq_along(idx)) {
    p <- fit$draws[[idx[r]]]; z <- fit$z[idx[r], ]
    Dw <- subset_data(D, t0 - 1, t1)
    pr <- predictors(z, p, Dw)
    occ <- matrix(runif(H * N) < plogis(pr$lp), H, N)
    out[r, , ] <- ifelse(occ, matrix(rgamma(H * N, p$kappa, p$kappa / exp(pr$logmu)), H, N), 0)
  }
  out
}

crps_sample <- function(f, y) {     # sample-based CRPS
  mean(abs(f - y)) - 0.5 * mean(abs(outer(f, f, "-")))
}

score_forecasts <- function(draws, y) {   # draws: S x H x N, y: H x N
  H <- nrow(y); N <- ncol(y)
  crps <- mean(sapply(1:H, function(h) sapply(1:N, function(i) crps_sample(draws[, h, i], y[h, i]))))
  m <- apply(draws, c(2, 3), mean)
  lo <- apply(draws, c(2, 3), quantile, 0.05); hi <- apply(draws, c(2, 3), quantile, 0.95)
  c(crps = crps, rmse = sqrt(mean((m - y)^2)), cover90 = mean(lo <= y & y <= hi))
}

# ------------------------------------------------------------------ simulation
lattice <- function(nrow, ncol) {
  N <- nrow * ncol; A <- matrix(0, N, N)
  for (r in 0:(nrow - 1)) for (c in 0:(ncol - 1)) {
    i <- r * ncol + c + 1
    if (c + 1 < ncol) A[i, i + 1] <- A[i + 1, i] <- 1
    if (r + 1 < nrow) A[i, i + ncol] <- A[i + ncol, i] <- 1
  }
  A
}

province_intervention <- function(T) {   # on at a random week in 8..30 of each year, off at week 44
  t <- 0:(T - 1); wk <- t %% 52; I <- numeric(T)
  for (y in 0:(ceiling(T / 52) - 1)) {
    on <- sample(8:30, 1); I[(t %/% 52 == y) & wk >= on & wk < 44] <- 1
  }
  I
}

simulate_glb <- function(truth, T, z, nrow = 5, ncol = 3, period = 52) {
  A <- lattice(nrow, ncol); N <- nrow(A); K <- length(truth$alpha)
  t <- 0:(T - 1)
  S <- cbind(cos(2 * pi * t / period), sin(2 * pi * t / period))
  x <- 0.8 * cos(2 * pi * t / period + 0.5) + matrix(rnorm(T * N, 0, 0.6), T, N)
  x <- (x - mean(x)) / sd(as.vector(x))
  I <- matrix(province_intervention(T), T, N)
  W <- weights_matrix(z, theta_matrix(truth$theta, K), A)
  Y <- yt <- matrix(0, T, N)
  for (tt in 1:T) {
    lag <- if (tt > 1) yt[tt - 1, ] else rep(0, N)
    slag <- as.vector(W %*% lag)
    logmu <- truth$alpha[z] + truth$phi[z] * lag + truth$rho[z] * slag + truth$beta * x[tt, ] +
      sum(S[tt, ] * truth$eta) + truth$delta[z] * I[tt, ]
    lp <- truth$alpha0[z] + truth$phi0 * lag + truth$rho0 * slag + truth$beta0 * x[tt, ] +
      sum(S[tt, ] * truth$eta0) + truth$delta0[z] * I[tt, ]
    occ <- runif(N) < plogis(lp)
    Y[tt, ] <- ifelse(occ, rgamma(N, truth$kappa, truth$kappa / exp(logmu)), 0)
    yt[tt, ] <- log1p(Y[tt, ])
  }
  list(Y = Y, yt = yt, X = array(x, c(T, N, 1)), I = I, S = S, A = A)
}

# forward simulation of h-step forecasts for weeks T+1..T+H (requires future X, I, S in Dfull)
forecast_glb <- function(fit, Dfull, T, H, ndraw = 200, seed = 1) {
  set.seed(seed)
  S <- length(fit$draws); idx <- sample.int(S, min(ndraw, S)); N <- ncol(Dfull$Y)
  out <- array(0, c(length(idx), H, N))
  for (r in seq_along(idx)) {
    p <- fit$draws[[idx[r]]]; z <- fit$z[idx[r], ]
    W <- weights_matrix(z, p$theta, Dfull$A)
    lag <- Dfull$yt[T, ]
    for (h in 1:H) {
      tt <- T + h; slag <- as.vector(W %*% lag)
      xb <- xb0 <- 0
      for (k in seq_len(dim(Dfull$X)[3])) { xb <- xb + Dfull$X[tt, , k] * p$beta[k]; xb0 <- xb0 + Dfull$X[tt, , k] * p$beta0[k] }
      logmu <- p$alpha[z] + p$phi[z] * lag + p$rho[z] * slag + xb + sum(Dfull$S[tt, ] * p$eta) + p$delta[z] * Dfull$I[tt, ]
      lp <- p$alpha0[z] + p$phi0 * lag + p$rho0 * slag + xb0 + sum(Dfull$S[tt, ] * p$eta0) + p$delta0[z] * Dfull$I[tt, ]
      y <- ifelse(runif(N) < plogis(lp), rgamma(N, p$kappa, p$kappa / exp(logmu)), 0)
      out[r, h, ] <- y; lag <- log1p(y)
    }
  }
  out
}
