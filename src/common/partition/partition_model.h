#pragma once

#include <RcppArmadillo.h>

#include <cmath>
#include <string>

namespace partition_model {

enum class Mode { joint, direct, independent_dp };

inline Mode from_rho(double rho) {
  if (std::isnan(rho) || rho < 0.0) Rcpp::stop("rho must be non-negative or Inf.");
  if (rho == 0.0) return Mode::joint;
  if (std::isinf(rho)) return Mode::independent_dp;
  return Mode::direct;
}

inline std::string name(Mode mode) {
  if (mode == Mode::joint) return "joint";
  if (mode == Mode::independent_dp) return "independent_dp";
  return "direct";
}

inline double lambda_from_rho(double rho, double preceding, double harmonic) {
  const Mode mode = from_rho(rho);
  if (mode == Mode::joint) return 1.0;
  if (mode == Mode::independent_dp) return 0.0;
  const double den = preceding + rho * harmonic;
  return den > 0.0 ? preceding / den : 0.0;
}

inline double rho_from_lambda(double lambda, int observations, double harmonic) {
  if (!std::isfinite(lambda) || lambda < 0.0 || lambda > 1.0)
    Rcpp::stop("lambda must be a finite scalar in [0, 1].");
  if (lambda == 1.0) return 0.0;
  if (lambda == 0.0) return R_PosInf;
  return static_cast<double>(observations - 1) * (1.0 - lambda) /
    (lambda * harmonic);
}

struct Weights {
  double joint;
  double split_coefficient;
};

inline Weights binary_split_weights(double preceding, double rho, double harmonic) {
  const Mode mode = from_rho(rho);
  if (mode == Mode::joint) return {1.0, 0.0};
  if (mode == Mode::independent_dp) return {0.0, 1.0 / harmonic};
  const double den = preceding + rho * harmonic;
  if (!(den > 0.0)) Rcpp::stop("invalid binary-split mixture denominator.");
  return {preceding / den, rho / den};
}

}  // namespace partition_model
