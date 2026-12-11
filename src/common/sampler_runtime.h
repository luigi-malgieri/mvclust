#pragma once

#include <RcppArmadillo.h>

#include "parameter_updates/random_walk_metropolis.h"

#include <vector>
#include <cmath>
#include <numeric>
#include <random>

namespace sampler_runtime {

template <class Sweep, class ComponentOutput>
Rcpp::List run_steps(
    int steps, int V, int N, int burn, int thin, bool store_burn,
    int& iteration, double& theta, double& rho, double& lambda,
    bool update_theta, bool update_rho,
    parameter_updates::AdaptiveRWMState& rwm_state,
    const arma::imat& C, Sweep&& sweep,
    bool include_components, ComponentOutput&& component_output) {
  if (steps <= 0) Rcpp::stop("n_iter must be > 0.");
  const int start_store = store_burn ? 0 : burn;
  int n_store = 0;
  for (int j = 0; j < steps; ++j) {
    const int it = iteration + j;
    if (it >= start_store && ((it - start_store) % thin == 0)) ++n_store;
  }

  arma::imat C_chain(V * N, n_store);
  arma::vec theta_chain(n_store);
  arma::vec rho_chain(n_store);
  arma::vec theta_rho_accepted_chain(steps);
  arma::vec theta_rho_log_alpha_chain(steps);
  arma::ivec rwm_accepted_chain(steps);
  arma::vec rwm_log_alpha_chain(steps);
  arma::vec rwm_global_scale_chain(steps);
  arma::vec rwm_acceptance_probability_chain(steps);
  arma::vec rwm_adaptation_gain_chain(steps);
  theta_rho_accepted_chain.fill(arma::datum::nan);
  theta_rho_log_alpha_chain.fill(arma::datum::nan);
  rwm_accepted_chain.fill(NA_INTEGER);
  rwm_log_alpha_chain.fill(arma::datum::nan);
  rwm_global_scale_chain.fill(arma::datum::nan);
  rwm_acceptance_probability_chain.fill(arma::datum::nan);
  rwm_adaptation_gain_chain.fill(arma::datum::nan);
  int theta_rho_accept_count = 0;

  int s = 0;
  for (int j = 0; j < steps; ++j) {
    const int it = iteration;
    Rcpp::List diag = sweep();
    const bool accepted = Rcpp::as<bool>(diag["accepted"]);
    const bool theta_rho_active = update_theta || update_rho;
    if (theta_rho_active && accepted) ++theta_rho_accept_count;
    if (theta_rho_active) {
      theta_rho_accepted_chain[j] = accepted ? 1 : 0;
      theta_rho_log_alpha_chain[j] = Rcpp::as<double>(diag["log_alpha"]);
      rwm_accepted_chain[j] = accepted ? 1 : 0;
      rwm_log_alpha_chain[j] = Rcpp::as<double>(diag["log_alpha"]);
    }
    rwm_global_scale_chain[j] = Rcpp::as<double>(diag["rwm_global_scale_used"]);
    rwm_acceptance_probability_chain[j] = Rcpp::as<double>(diag["acceptance_probability"]);
    rwm_adaptation_gain_chain[j] = Rcpp::as<double>(diag["rwm_adaptation_gain"]);
    if (it >= start_store && ((it - start_store) % thin == 0)) {
      for (int v = 0; v < V; ++v)
        for (int i = 0; i < N; ++i) C_chain(v * N + i, s) = C(v, i);
      theta_chain[s] = theta;
      rho_chain[s++] = rho;
    }
    ++iteration;
    if (((it + 1) % 1000) == 0 || j + 1 == steps) {
      Rcpp::Rcout << "[mvclust] iter " << (it + 1)
                  << " | theta=" << theta << " | rho=" << rho
                  << " | lambda=" << lambda << std::endl;
    }
  }

  Rcpp::List out = Rcpp::List::create(
    Rcpp::_["C_chain"] = C_chain,
    Rcpp::_["theta_chain"] = theta_chain, Rcpp::_["rho_chain"] = rho_chain,
    Rcpp::_["theta_rho_accepted_chain"] = theta_rho_accepted_chain,
    Rcpp::_["theta_rho_log_alpha_chain"] = theta_rho_log_alpha_chain,
    Rcpp::_["rwm_accepted_chain"] = rwm_accepted_chain,
    Rcpp::_["rwm_log_alpha_chain"] = rwm_log_alpha_chain,
    Rcpp::_["theta_rho_acceptance_rate"] = (update_theta || update_rho)
      ? (double)theta_rho_accept_count / (double)steps : NA_REAL,
    Rcpp::_["rwm_global_scale_chain"] = rwm_global_scale_chain,
    Rcpp::_["rwm_acceptance_probability_chain"] = rwm_acceptance_probability_chain,
    Rcpp::_["rwm_adaptation_gain_chain"] = rwm_adaptation_gain_chain,
    Rcpp::_["rwm_adaptive"] = rwm_state.adaptive,
    Rcpp::_["rwm_active_parameters"] = rwm_state.active_names(),
    Rcpp::_["rwm_active_dimension"] = static_cast<int>(rwm_state.active.size()),
    Rcpp::_["rwm_final_global_scale"] = std::exp(rwm_state.log_global_scale),
    Rcpp::_["rwm_final_covariance"] = rwm_state.base_covariance(),
    Rcpp::_["rwm_final_proposal_covariance"] = rwm_state.proposal_covariance(),
    Rcpp::_["rwm_empirical_covariance"] = rwm_state.empirical_covariance(),
    Rcpp::_["rwm_running_mean"] = rwm_state.running_mean,
    Rcpp::_["rwm_centered_sum"] = rwm_state.centered_sum,
    Rcpp::_["rwm_state_count"] = static_cast<double>(rwm_state.state_count),
    Rcpp::_["rwm_update_count"] = static_cast<double>(rwm_state.attempts),
    Rcpp::_["rwm_acceptance_rate"] = rwm_state.active.empty() ? NA_REAL : rwm_state.acceptance_rate(),
    Rcpp::_["rwm_target_accept"] = rwm_state.target_accept,
    Rcpp::_["rwm_adapt_exponent"] = rwm_state.gain_exponent,
    Rcpp::_["rwm_cov_regularization"] = rwm_state.covariance_regularization,
    Rcpp::_["rwm_cov_adapt_start"] = rwm_state.covariance_adapt_start,
    Rcpp::_["theta_rho_update_method"] = "rwm",
    Rcpp::_["rwm_log_proposal_var"] = arma::vec(rwm_state.initial_covariance.diag())
  );
  if (include_components) out.push_back(component_output(), "component_params");
  out.push_back(V, "V");
  out.push_back(N, "N");
  out.push_back(iteration, "iteration");
  return out;
}

template <class LabelUpdate, class AtomUpdate, class GlobalUpdate>
Rcpp::List sweep(int observations, std::mt19937_64& rng, LabelUpdate&& update_label,
                 AtomUpdate&& update_atoms, GlobalUpdate&& update_global) {
  std::vector<int> order(observations);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  for (int i : order) update_label(i);
  update_atoms();
  return update_global(order);
}

}  // namespace sampler_runtime
