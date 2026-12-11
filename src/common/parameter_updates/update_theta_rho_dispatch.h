#pragma once

#include "random_walk_metropolis.h"

namespace parameter_updates {

inline Rcpp::List update_global_parameters(
    const arma::imat& C, double& theta, double& rho, double& lambda,
    int observations, double recombination_weight, bool update_theta,
    bool update_rho,
    AdaptiveRWMState& rwm_state,
    double a_theta, double b_theta,
    double a_rho, double b_rho,
    const std::vector<int>& order,
    std::mt19937_64& rng) {
  bool accepted = false;
  double log_alpha = NA_REAL;
  double acceptance_probability = NA_REAL;
  double rwm_scale_used = std::exp(rwm_state.log_global_scale);
  double rwm_adaptation_gain = NA_REAL;

  if (update_theta || update_rho) {
    Rcpp::List out = rwm_step_theta_rho(
      C, theta, rho, rwm_state, a_theta, b_theta, a_rho, b_rho, order, rng
    );
    theta = Rcpp::as<double>(out["theta"]);
    rho = Rcpp::as<double>(out["rho"]);
    accepted = Rcpp::as<bool>(out["accepted"]);
    log_alpha = Rcpp::as<double>(out["log_alpha"]);
    acceptance_probability = Rcpp::as<double>(out["acceptance_probability"]);
    rwm_scale_used = Rcpp::as<double>(out["global_scale_used"]);
    rwm_adaptation_gain = Rcpp::as<double>(out["adaptation_gain"]);
    if (update_rho) {
      lambda = partition_model::lambda_from_rho(
        rho, static_cast<double>(observations - 1), recombination_weight
      );
    }
  }

  return Rcpp::List::create(
    Rcpp::_["accepted"] = accepted,
    Rcpp::_["log_alpha"] = log_alpha,
    Rcpp::_["acceptance_probability"] = acceptance_probability,
    Rcpp::_["rwm_global_scale_used"] = rwm_scale_used,
    Rcpp::_["rwm_adaptation_gain"] = rwm_adaptation_gain
  );
}

}  // namespace parameter_updates
