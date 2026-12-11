// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

#include <cstdint>
#include <string>

#include "common/partition/prior_sampler.h"

using namespace Rcpp;

// [[Rcpp::export]]
Rcpp::List simulate_no_likelihood_multiview(int V,
                                            int N,
                                            int n_iter,
                                            int burn,
                                            int thin,
                                            bool store_burn = false,
                                            double theta = 1.0,
                                            double rho = 1.0,
                                            uint64_t seed = 12345,
                                            std::string init = "all1",
                                            SEXP C_init = R_NilValue,
                                            int random_K = 10,
                                            bool sample_labels_joint = true) {
  if (!sample_labels_joint) stop("sample_labels_joint must be TRUE.");
  if (burn < 0) stop("burn must be non-negative.");
  arma::imat C0;
  if (init == "use_C") {
    if (Rf_isNull(C_init)) stop("init='use_C' requires C_init (V x N integer matrix).");
    C0 = Rcpp::as<arma::imat>(C_init);
  } else {
    C0.set_size(0, 0);
  }

  NoLikelihoodMultiViewSampler sampler(
    V, N, n_iter, burn, thin, store_burn,
    theta, rho, seed, init, C0, random_K
  );
  return sampler.run();
}
