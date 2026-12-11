\name{mvclust}
\alias{mvclust}
\alias{mv_collapsed}
\alias{mv_conditional}
\alias{simulate_no_likelihood_multiview}
\title{Dirichlet Coupling for Multiview Clustering}
\description{
Fit the DIRECT Gaussian clustering models or simulate partitions from the DIRECT prior.
}
\usage{
mv_collapsed(y_views, family = c("gaussian_diag", "gaussian_spherical"),
  prior_hyp_views, burn = 0L, thin = 1L, store_burn = FALSE, rho = 1, theta = 1,
  lambda = NULL, seed = 12345, init = c("all1", "random", "use_C"), C_init =
  NULL, random_K = 10L, update_pars = c(TRUE, TRUE),
  theta_rho_update_method = "rwm", rwm_log_proposal_var = NULL, adaptive_rwm =
  FALSE, rwm_target_accept = 0.234, rwm_adapt_exponent = 2 / 3,
  rwm_cov_regularization = 1e-8, rwm_cov_adapt_start = 100L, theta_prior =
  "gamma", rho_prior = "gamma", gamma_a_theta = 2, gamma_b_theta = 2,
  gamma_a_rho = 2, gamma_b_rho = 2, gamma_a = NULL,
  sample_labels_joint = TRUE)

mv_conditional(y_views, family = "gaussian_location_mix", prior_hyp_views, burn
  = 0L, thin = 1L, store_burn = FALSE, rho = 1, theta = 1, lambda = NULL, seed =
  12345, init = c("all1", "random", "use_C"), C_init = NULL, random_K = 10L,
  update_pars = c(TRUE, TRUE), theta_rho_update_method = "rwm",
  rwm_log_proposal_var = NULL, adaptive_rwm = FALSE, rwm_target_accept = 0.234,
  rwm_adapt_exponent = 2 / 3, rwm_cov_regularization = 1e-8, rwm_cov_adapt_start
  = 100L, theta_prior = "gamma", rho_prior = "gamma", gamma_a_theta = 2,
  gamma_b_theta = 2, gamma_a_rho = 2, gamma_b_rho = 2, gamma_a = NULL,
  sample_labels_joint = TRUE)

simulate_no_likelihood_multiview(V, N, n_iter, burn, thin, store_burn = FALSE,
  theta = 1.0, rho = 1.0, seed = 12345L, init = "all1", C_init = NULL, random_K
  = 10L, sample_labels_joint = TRUE)
}
\arguments{
  \item{y_views}{List of at least two numeric matrices with the same subjects in the same row order.}
  \item{family}{Collapsed Gaussian model with diagonal (\code{"gaussian_diag"}) or spherical
  (\code{"gaussian_spherical"}) cluster covariance, or conditional Gaussian location mixture
  (\code{"gaussian_location_mix"}) with variances shared across clusters.}
  \item{prior_hyp_views}{One vector \code{c(mu0, kappa0, alpha0, beta0)} per view.
  The entries give the prior mean, mean precision multiplier, and inverse-gamma shape and scale.}
  \item{V, N}{Number of views and subjects for prior simulation.}
  \item{n_iter}{Number of iterations to run.}
  \item{burn, thin, store_burn}{Number of burn-in iterations, thinning interval,
  and whether to retain burn-in draws.}
  \item{theta}{Positive concentration parameter.}
  \item{rho}{Coupling parameter. Zero gives a shared partition and
  \code{Inf} gives independent partitions conditional on \code{theta}. A finite
  positive value uses the coupled DIRECT model.}
  \item{lambda}{Legacy alternative to \code{rho}; \code{lambda = 0} gives independent partitions.}
  \item{seed}{Sampler seed.}
  \item{init, C_init, random_K}{Initialize with one cluster per view (\code{"all1"}),
  random labels (\code{"random"}, with \code{random_K} possible labels), or supplied
  labels (\code{"use_C"}, with a views-by-subjects matrix of positive integers \code{C_init}).}
  \item{update_pars}{Logical flags for updating \code{theta} and then \code{rho}.
  A single flag applies to both.}
  \item{theta_rho_update_method, theta_prior, rho_prior}{
  Parameter updates use random-walk Metropolis (\code{"rwm"}) with
  \code{"gamma"} priors for \code{theta} and \code{rho}.}
  \item{rwm_log_proposal_var, adaptive_rwm}{Random-walk proposal variance on the log
  parameter scale and whether to adapt the proposal.}
  \item{rwm_target_accept, rwm_adapt_exponent, rwm_cov_regularization, rwm_cov_adapt_start}{
  Target acceptance, adaptation exponent, covariance ridge, and first covariance adaptation iteration.}
  \item{gamma_a_theta, gamma_b_theta, gamma_a_rho, gamma_b_rho}{
  Gamma prior shapes (\code{a}) and rates (\code{b}).}
  \item{gamma_a}{Legacy common Gamma shape for both parameters.}
  \item{sample_labels_joint}{Use joint label updates across views. Set to \code{TRUE}.}
}
\value{
The fitted samplers return an environment. Call \code{fit$run(n_iter)} to add
draws to \code{fit$draws}. The prior simulator returns its draws directly
as a list. In each case, columns of \code{C_chain} are draws, with rows
grouped in consecutive blocks of subjects by view.
}
\examples{
x <- seq(-2, 2, length.out = 12)
views <- list(cbind(x, x^2), cbind(sin(x), cos(x)))
fit <- mv_collapsed(views, family = "gaussian_spherical",
                    prior_hyp_views = rep(list(c(0, 1, 2, 2)), 2),
                    rho = 1, burn = 5, update_pars = FALSE)
invisible(fit$run(20))
dim(fit$draws$C_chain)
}
