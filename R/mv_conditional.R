mv_conditional <- function(y_views,
                           family = "gaussian_location_mix",
                           prior_hyp_views,
                           burn = 0L,
                           thin = 1L,
                           store_burn = FALSE,
                           rho = 1,
                           theta = 1,
                           lambda = NULL,
                           seed = 12345,
                           init = c("all1", "random", "use_C"),
                           C_init = NULL,
                           random_K = 10L,
                           update_pars = c(TRUE, TRUE),
                           theta_rho_update_method = "rwm",
                           rwm_log_proposal_var = NULL,
                           adaptive_rwm = FALSE,
                           rwm_target_accept = 0.234,
                           rwm_adapt_exponent = 2 / 3,
                           rwm_cov_regularization = 1e-8,
                           rwm_cov_adapt_start = 100L,
                           theta_prior = "gamma",
                           rho_prior = "gamma",
                           gamma_a_theta = 2,
                           gamma_b_theta = 2,
                           gamma_a_rho = 2,
                           gamma_b_rho = 2,
                           gamma_a = NULL,
                           sample_labels_joint = TRUE) {
  rho_supplied <- !missing(rho) && !is.null(rho)
  if (is.null(rho) && !is.null(lambda)) rho <- 1
  lambda_supplied <- !missing(lambda)
  gamma_a_supplied <- !missing(gamma_a)
  gamma_a_theta_supplied <- !missing(gamma_a_theta)
  gamma_a_rho_supplied <- !missing(gamma_a_rho)
  family <- match.arg(family, "gaussian_location_mix")
  init <- match.arg(init)
  if (!is.list(y_views) || length(y_views) < 2L) {
    stop("y_views must be a list containing at least two matrices.", call. = FALSE)
  }
  if (!is.list(prior_hyp_views) || length(prior_hyp_views) != length(y_views)) {
    stop("prior_hyp_views must have one entry per view.", call. = FALSE)
  }

  if (!identical(sample_labels_joint, TRUE)) {
    stop("sample_labels_joint must be TRUE.", call. = FALSE)
  }

  N <- nrow(y_views[[1L]])
  if (is.null(N) || any(vapply(y_views, nrow, integer(1L)) != N)) {
    stop("All y_views must be matrices with the same number of rows.", call. = FALSE)
  }
  partition <- .mv_resolve_partition(
    rho, rho_supplied, lambda, lambda_supplied, N, length(y_views)
  )
  rho <- partition$rho
  lambda <- partition$lambda
  partition_model <- partition$partition_model
  shapes <- .mv_resolve_gamma_shapes(
    gamma_a, gamma_a_supplied, gamma_a_theta, gamma_a_theta_supplied,
    gamma_a_rho, gamma_a_rho_supplied
  )
  gamma_a_theta <- shapes$theta
  gamma_a_rho <- shapes$rho
  .mv_validate_update_options(update_pars, theta_rho_update_method,
                              theta_prior, rho_prior)
  .mv_validate_adaptive_rwm(adaptive_rwm, rwm_target_accept,
                            rwm_adapt_exponent, rwm_cov_regularization,
                            rwm_cov_adapt_start)

  config <- mget(names(formals(mv_conditional)), envir = environment(),
                 inherits = FALSE)
  config$partition_model <- partition_model
  create_backend <- function() {
    mv_conditional_create_cpp(
      family, y_views, as.integer(burn), as.integer(thin), store_burn,
      rho, theta, prior_hyp_views, seed, init, C_init,
      as.integer(random_K), update_pars, rwm_log_proposal_var, adaptive_rwm,
      rwm_target_accept, rwm_adapt_exponent, rwm_cov_regularization,
      as.integer(rwm_cov_adapt_start),
      gamma_a_theta, gamma_b_theta, gamma_a_rho, gamma_b_rho
    )
  }
  .mv_sampler_object(
    config, create_backend, mv_conditional_run_cpp,
    mv_conditional_state_cpp, c("mv_conditional", "mv_sampler")
  )
}
