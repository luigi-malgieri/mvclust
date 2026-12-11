// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

#include <array>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>

#include "common/utils/binding_utils.h"
#include "collapsed/sampler.h"
#include "collapsed/gaussian_nig.h"

using namespace Rcpp;

// Likelihood-dispatched persistent collapsed backend for arbitrary V >= 2.
// [[Rcpp::export]]
SEXP mv_collapsed_create_cpp(Rcpp::List y_views,
                             std::string family,
                             int burn,
                             int thin,
                             bool store_burn,
                             double rho,
                             double theta,
                             SEXP prior_hyp_views,
                             uint64_t seed,
                             std::string init,
                             SEXP C_init,
                             int random_K,
                             SEXP update_pars,
                             SEXP rwm_log_proposal_var,
                             bool adaptive_rwm,
                             double rwm_target_accept,
                             double rwm_adapt_exponent,
                             double rwm_cov_regularization,
                             int rwm_cov_adapt_start,
                             double gamma_a_theta,
                             double gamma_b_theta,
                             double gamma_a_rho,
                             double gamma_b_rho) {
  const int V = y_views.size();
  if (V < 2) stop("mv_collapsed requires at least two views.");
  if (burn < 0) stop("burn must be non-negative.");
  if (thin <= 0) stop("thin must be positive.");

  arma::imat C0;
  if (init == "use_C") {
    if (Rf_isNull(C_init)) stop("init='use_C' requires C_init.");
    C0 = Rcpp::as<arma::imat>(C_init);
  } else {
    C0.set_size(0, 0);
  }
  const std::array<bool, 2> update_flags = parse_update_pars(update_pars);
  const arma::vec rwm_log_var = parse_two_positive_values(
    rwm_log_proposal_var, 0.01, "rwm_log_proposal_var"
  );

  std::vector<RowMajorReal> y_rm;
  y_rm.reserve(V);
  for (int v = 0; v < V; ++v) y_rm.emplace_back(Rcpp::as<arma::mat>(y_views[v]));

  const bool spherical = family == "gaussian_spherical";
  if (!(family == "gaussian_diag" || spherical)) stop("Unknown collapsed family.");

  Rcpp::List ph(prior_hyp_views);
  if (ph.size() != V) stop("prior_hyp_views must have one entry per view.");
  std::vector<arma::vec> hypv;
  hypv.reserve(V);
  for (int v = 0; v < V; ++v) {
    arma::vec hyp = Rcpp::as<arma::vec>(ph[v]);
    if (hyp.n_elem != 4) stop("Each prior_hyp_views entry must have length 4.");
    hypv.push_back(hyp);
  }

  GaussianNIGCollapsedLikelihood gaussian(std::move(y_rm), hypv, spherical);
  return Rcpp::XPtr<CollapsedSampler>(new CollapsedSamplerEngine<GaussianNIGCollapsedLikelihood>(
    std::move(gaussian), V, 0, burn, thin, store_burn,
    rho, theta, seed, init,
    C0, random_K, update_flags,
    rwm_log_var, adaptive_rwm, rwm_target_accept, rwm_adapt_exponent,
      rwm_cov_regularization, rwm_cov_adapt_start, gamma_a_theta,
    gamma_b_theta, gamma_a_rho, gamma_b_rho
  ), true);
}

// [[Rcpp::export]]
Rcpp::List mv_collapsed_run_cpp(SEXP pointer, int n_iter) {
  Rcpp::XPtr<CollapsedSampler> sampler(pointer);
  return sampler->run_steps(n_iter);
}

// [[Rcpp::export]]
Rcpp::List mv_collapsed_state_cpp(SEXP pointer) {
  Rcpp::XPtr<CollapsedSampler> sampler(pointer);
  return sampler->state();
}
