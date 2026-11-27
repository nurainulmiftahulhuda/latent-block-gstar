# Build the analysis data set for West Kalimantan from the CSV files in ../data
load_kalbar <- function(dir = file.path("..", "data")) {
  w <- read.csv(file.path(dir, "kalbar_weekly.csv"), stringsAsFactors = FALSE)
  A <- as.matrix(read.csv(file.path(dir, "adjacency.csv"), row.names = 1, check.names = FALSE))
  districts <- rownames(A)
  w <- w[order(w$iso_year, w$iso_week, match(w$district, districts)), ]
  weeks <- unique(w[, c("iso_year", "iso_week")])
  T <- nrow(weeks); N <- length(districts)
  wide <- function(col) matrix(w[[col]], T, N, byrow = TRUE, dimnames = list(NULL, districts))
  Y <- wide("frp_max_mw")
  scale <- median(Y[Y > 0])                         # analysed in units of the median positive FRP
  X <- array(c(wide("temperature_std"), wide("wind_speed_std"), wide("log_area_std")), c(T, N, 3))
  wk <- weeks$iso_week
  S <- cbind(cos(2 * pi * wk / 52.18), sin(2 * pi * wk / 52.18), cos(4 * pi * wk / 52.18), sin(4 * pi * wk / 52.18))
  D <- make_data(Y / scale, X, wide("status_lag1"), S, A)
  D$scale <- scale; D$year <- weeks$iso_year; D$week <- wk; D$districts <- districts
  D
}
