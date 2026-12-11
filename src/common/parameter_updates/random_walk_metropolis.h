#pragma once

// Random-walk Metropolis updates for the actually active positive parameters.

#include <RcppArmadillo.h>
#include "theta_rho_helpers.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace parameter_updates {

enum class RWMParameter : int { theta = 0, rho = 1 };

inline std::vector<RWMParameter> active_rwm_parameters(bool update_theta,
                                                        bool update_rho) {
  std::vector<RWMParameter> out;
  if (update_theta) out.push_back(RWMParameter::theta);
  if (update_rho) out.push_back(RWMParameter::rho);
  return out;
}

struct AdaptiveRWMState {
  const bool adaptive;
  const double target_accept;
  const double gain_exponent;
  const double covariance_regularization;
  const int covariance_adapt_start;
  const double gain_offset;
  const std::vector<RWMParameter> active;
  const arma::mat initial_covariance;
  double log_global_scale = 0.0;
  std::uint64_t attempts = 0;
  std::uint64_t accepts = 0;
  std::uint64_t state_count = 0;
  arma::vec running_mean;
  arma::mat centered_sum;
  double last_gain = NA_REAL;

  AdaptiveRWMState(bool update_theta, bool update_rho,
                   const arma::vec& log_proposal_var,
                   bool adaptive_ = false,
                   double target_accept_ = 0.234,
                   double gain_exponent_ = 2.0 / 3.0,
                   double covariance_regularization_ = 1e-8,
                   int covariance_adapt_start_ = 100,
                   double gain_offset_ = 10.0)
      : adaptive(adaptive_), target_accept(target_accept_),
        gain_exponent(gain_exponent_),
        covariance_regularization(covariance_regularization_),
        covariance_adapt_start(covariance_adapt_start_),
        gain_offset(gain_offset_), active(active_rwm_parameters(update_theta, update_rho)),
        initial_covariance(make_initial_covariance(active, log_proposal_var)),
        running_mean(active.size(), arma::fill::zeros),
        centered_sum(active.size(), active.size(), arma::fill::zeros) {
    if (!(target_accept > 0.0 && target_accept < 1.0) || !std::isfinite(target_accept))
      Rcpp::stop("rwm_target_accept must be finite and in (0, 1).");
    if (!(gain_exponent > 0.5 && gain_exponent <= 1.0) || !std::isfinite(gain_exponent))
      Rcpp::stop("rwm_adapt_exponent must be finite and in (0.5, 1].");
    if (!(covariance_regularization > 0.0) || !std::isfinite(covariance_regularization))
      Rcpp::stop("rwm_cov_regularization must be finite and > 0.");
    if (covariance_adapt_start < 2)
      Rcpp::stop("rwm_cov_adapt_start must be an integer >= 2.");
  }

  static arma::mat make_initial_covariance(
      const std::vector<RWMParameter>& active,
      const arma::vec& log_proposal_var) {
    arma::mat out(active.size(), active.size(), arma::fill::zeros);
    for (std::size_t j = 0; j < active.size(); ++j) {
      const arma::uword source = active[j] == RWMParameter::theta ? 0 : 1;
      const double value = log_proposal_var.n_elem > source
        ? log_proposal_var[source]
        : (log_proposal_var.n_elem ? log_proposal_var[0] : 0.01);
      if (!(value > 0.0) || !std::isfinite(value))
        Rcpp::stop("active rwm_log_proposal_var entries must be finite and > 0.");
      out(j, j) = value;
    }
    return out;
  }

  arma::vec coordinates(double theta, double rho) const {
    arma::vec z(active.size());
    for (std::size_t j = 0; j < active.size(); ++j) {
      // IDP excludes rho structurally, so log(Inf) is never formed.
      z[j] = std::log(active[j] == RWMParameter::theta ? theta : rho);
    }
    return z;
  }

  Rcpp::CharacterVector active_names() const {
    Rcpp::CharacterVector out(active.size());
    for (std::size_t j = 0; j < active.size(); ++j)
      out[j] = active[j] == RWMParameter::theta ? "theta" : "rho";
    return out;
  }

  arma::mat empirical_covariance() const {
    if (state_count < 2) return initial_covariance;
    return centered_sum / static_cast<double>(state_count - 1);
  }

  arma::mat proposal_covariance() const {
    arma::mat base = (adaptive && attempts >= static_cast<std::uint64_t>(covariance_adapt_start))
      ? empirical_covariance() : initial_covariance;
    if (adaptive && attempts >= static_cast<std::uint64_t>(covariance_adapt_start))
      base.diag() += covariance_regularization;
    return std::exp(log_global_scale) * base;
  }

  arma::mat base_covariance() const {
    arma::mat base = adaptive ? empirical_covariance() : initial_covariance;
    if (adaptive && base.n_rows > 0) base.diag() += covariance_regularization;
    return base;
  }

  void observe(const arma::vec& z) {
    ++state_count;
    if (state_count == 1) {
      running_mean = z;
      return;
    }
    const arma::vec delta = z - running_mean;
    running_mean += delta / static_cast<double>(state_count);
    centered_sum += delta * (z - running_mean).t();
    centered_sum = 0.5 * (centered_sum + centered_sum.t());
  }

  void initialize_if_needed(const arma::vec& z) {
    if (adaptive && state_count == 0) observe(z);
  }

  void record(const arma::vec& realized_z, bool accepted,
              double acceptance_probability) {
    ++attempts;
    if (accepted) ++accepts;
    if (!adaptive) return;
    observe(realized_z);  // Rejections deliberately contribute repeated states.
    // Algorithm 12 and eqs. (28)--(29), Luengo et al. (2020): diminishing
    // Robbins--Monro adaptation uses the acceptance probability, not its draw.
    last_gain = std::pow(static_cast<double>(attempts) + gain_offset,
                         -gain_exponent);
    log_global_scale += last_gain * (acceptance_probability - target_accept);
  }

  double acceptance_rate() const {
    return attempts ? static_cast<double>(accepts) / static_cast<double>(attempts)
                    : NA_REAL;
  }
};

inline double rwm_log_target_z(const arma::imat& C, double theta, double rho,
                               const AdaptiveRWMState& state,
                               double a_theta, double b_theta,
                               double a_rho, double b_rho,
                               const std::vector<int>& order) {
  const bool update_theta = std::find(state.active.begin(), state.active.end(),
    RWMParameter::theta) != state.active.end();
  const bool update_rho = std::find(state.active.begin(), state.active.end(),
    RWMParameter::rho) != state.active.end();
  double out = loglik_theta_rho_order(C, theta, rho, order) +
    logprior_theta_rho(theta, rho, a_theta, b_theta, a_rho, b_rho,
                       update_theta, update_rho);
  if (update_theta) out += std::log(theta);
  if (update_rho) out += std::log(rho);
  return out;
}

inline Rcpp::List rwm_step_theta_rho(
    const arma::imat& C, double theta, double rho, AdaptiveRWMState& state,
    double a_theta, double b_theta, double a_rho, double b_rho,
    const std::vector<int>& order, std::mt19937_64& rng) {
  const arma::vec current_z = state.coordinates(theta, rho);
  state.initialize_if_needed(current_z);
  if (state.active.empty()) {
    return Rcpp::List::create(
      Rcpp::_["theta"] = theta, Rcpp::_["rho"] = rho,
      Rcpp::_["accepted"] = false, Rcpp::_["log_alpha"] = NA_REAL,
      Rcpp::_["acceptance_probability"] = NA_REAL,
      Rcpp::_["log_proposal"] = arma::vec(),
      Rcpp::_["proposal_covariance"] = arma::mat(),
      Rcpp::_["global_scale_used"] = std::exp(state.log_global_scale),
      Rcpp::_["adaptation_gain"] = NA_REAL);
  }

  const double scale_used = std::exp(state.log_global_scale);
  const arma::mat proposal_cov = state.proposal_covariance();
  std::normal_distribution<double> norm01(0.0, 1.0);
  arma::vec proposal_z = current_z;
  if (!state.adaptive) {
    // Preserve the historical fixed-diagonal proposal and RNG order exactly.
    for (arma::uword j = 0; j < proposal_z.n_elem; ++j)
      proposal_z[j] += std::sqrt(proposal_cov(j, j)) * norm01(rng);
  } else {
    arma::mat lower;
    if (!arma::chol(lower, proposal_cov, "lower"))
      Rcpp::stop("Adaptive RWM proposal covariance is not positive definite.");
    arma::vec noise(proposal_z.n_elem);
    for (arma::uword j = 0; j < noise.n_elem; ++j) noise[j] = norm01(rng);
    proposal_z += lower * noise;
  }

  double theta_prop = theta;
  double rho_prop = rho;
  for (std::size_t j = 0; j < state.active.size(); ++j) {
    if (state.active[j] == RWMParameter::theta) theta_prop = std::exp(proposal_z[j]);
    else rho_prop = std::exp(proposal_z[j]);
  }
  const double logpi = rwm_log_target_z(C, theta, rho, state,
    a_theta, b_theta, a_rho, b_rho, order);
  const double logpi_prop = rwm_log_target_z(C, theta_prop, rho_prop, state,
    a_theta, b_theta, a_rho, b_rho, order);
  const double log_alpha = logpi_prop - logpi;
  double alpha = 0.0;
  if (std::isfinite(log_alpha)) alpha = std::min(1.0, std::exp(log_alpha));
  else if (log_alpha == R_PosInf) alpha = 1.0;
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const double u = uniform(rng);
  const bool accepted = (log_alpha == R_PosInf) ||
    (std::isfinite(log_alpha) && std::log(u) < log_alpha);
  const double theta_out = accepted ? theta_prop : theta;
  const double rho_out = accepted ? rho_prop : rho;
  state.record(accepted ? proposal_z : current_z, accepted, alpha);

  return Rcpp::List::create(
    Rcpp::_["log_proposal"] = proposal_z,
    Rcpp::_["theta"] = theta_out, Rcpp::_["rho"] = rho_out,
    Rcpp::_["accepted"] = accepted, Rcpp::_["log_alpha"] = log_alpha,
    Rcpp::_["acceptance_probability"] = alpha,
    Rcpp::_["proposal_covariance"] = proposal_cov,
    Rcpp::_["global_scale_used"] = scale_used,
    Rcpp::_["adaptation_gain"] = state.last_gain);
}

}  // namespace parameter_updates
