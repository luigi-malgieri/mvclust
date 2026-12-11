.mv_read_only <- function(getter, name) {
  force(getter)
  force(name)
  function(value) {
    if (!missing(value)) stop(name, " is read-only; use an object method.", call. = FALSE)
    getter()
  }
}

.mv_bind <- function(env, name, getter) {
  makeActiveBinding(name, .mv_read_only(getter, name), env)
}

.mv_join_results <- function(parts) {
  if (!length(parts)) return(NULL)
  matrix_fields <- "C_chain"
  vector_fields <- c(
    "theta_chain", "rho_chain",
    "theta_rho_accepted_chain", "theta_rho_log_alpha_chain",
    "rwm_global_scale_chain", "rwm_acceptance_probability_chain",
    "rwm_adaptation_gain_chain", "rwm_accepted_chain", "rwm_log_alpha_chain"
  )
  out <- parts[[length(parts)]]
  for (field in matrix_fields) {
    out[[field]] <- do.call(cbind, lapply(parts, `[[`, field))
  }
  for (field in vector_fields) {
    out[[field]] <- do.call(rbind, lapply(parts, `[[`, field))
  }
  out$rwm_acceptance_rate <- if (all(is.na(out$rwm_accepted_chain))) NA_real_ else mean(out$rwm_accepted_chain, na.rm = TRUE)
  out$theta_rho_acceptance_rate <- if (all(is.na(out$theta_rho_accepted_chain))) NA_real_ else mean(out$theta_rho_accepted_chain, na.rm = TRUE)
  out
}

.mv_sampler_object <- function(config, create_backend, run_backend,
                               state_backend, classes) {
  private <- new.env(parent = emptyenv())
  private$pointer <- create_backend()
  private$parts <- list()
  private$last_run <- NULL
  object <- new.env(parent = emptyenv())

  object$run <- function(n_iter) {
    if (length(n_iter) != 1L || is.na(n_iter) || n_iter <= 0 ||
        n_iter != as.integer(n_iter)) {
      stop("n_iter must be one positive integer.", call. = FALSE)
    }
    result <- run_backend(private$pointer, as.integer(n_iter))
    private$parts[[length(private$parts) + 1L]] <- result
    private$last_run <- result
    invisible(object)
  }

  object$reset <- function() {
    private$pointer <- create_backend()
    private$parts <- list()
    private$last_run <- NULL
    invisible(object)
  }

  .mv_bind(object, "config", function() config)
  .mv_bind(object, "state", function() state_backend(private$pointer))
  .mv_bind(object, "draws", function() .mv_join_results(private$parts))
  .mv_bind(object, "diagnostics", function() {
    draws <- .mv_join_results(private$parts)
    if (is.null(draws)) return(NULL)
    draws[c("theta_rho_accepted_chain", "theta_rho_log_alpha_chain",
            "rwm_global_scale_chain",
            "rwm_acceptance_probability_chain", "rwm_adaptation_gain_chain",
            "rwm_accepted_chain", "rwm_log_alpha_chain",
            "rwm_acceptance_rate", "rwm_final_global_scale",
            "rwm_final_covariance", "rwm_final_proposal_covariance",
            "rwm_empirical_covariance", "rwm_running_mean",
            "rwm_centered_sum", "rwm_state_count", "rwm_update_count",
            "rwm_target_accept", "rwm_adapt_exponent",
            "rwm_cov_regularization", "rwm_cov_adapt_start", "rwm_active_parameters",
            "theta_rho_acceptance_rate",
            "rwm_active_dimension")]
  })
  .mv_bind(object, "last_run", function() private$last_run)
  class(object) <- classes
  lockEnvironment(object, bindings = TRUE)
  object
}

.mv_harmonic_number <- function(n) {
  if (n <= 0L) return(0)
  sum(1 / seq_len(n))
}

.mv_resolve_partition <- function(rho, rho_supplied, lambda, lambda_supplied,
                                  N, V) {
  lambda_supplied <- isTRUE(lambda_supplied) && !is.null(lambda)
  if (isTRUE(rho_supplied) && lambda_supplied) {
    stop("Supply only rho; lambda is a deprecated compatibility alias.",
         call. = FALSE)
  }
  H <- .mv_harmonic_number(V - 1L)
  if (lambda_supplied) {
    if (!is.numeric(lambda) || length(lambda) != 1L || is.na(lambda) ||
        !is.finite(lambda) || lambda < 0 || lambda > 1) {
      stop("lambda must be one finite number in [0, 1].", call. = FALSE)
    }
    warning("lambda is deprecated; use rho. Its conversion depends on N and V.",
            call. = FALSE)
    if (lambda == 1) {
      rho <- 0
    } else if (lambda == 0) {
      rho <- Inf
    } else {
      if (N <= 1L || H <= 0) {
        stop("An interior lambda cannot be converted when N <= 1 or V <= 1.",
             call. = FALSE)
      }
      rho <- (N - 1) * (1 - lambda) / (lambda * H)
    }
  }
  if (!is.numeric(rho) || length(rho) != 1L || is.na(rho) ||
      is.nan(rho) || rho < 0) {
    stop("rho must be one non-negative number or Inf.", call. = FALSE)
  }
  partition_model <- if (rho == 0) "joint" else if (is.infinite(rho)) {
    "independent_dp"
  } else {
    "direct"
  }
  derived_lambda <- if (rho == 0) 1 else if (is.infinite(rho)) 0 else {
    (N - 1) / ((N - 1) + rho * H)
  }
  list(rho = as.numeric(rho), lambda = derived_lambda,
       partition_model = partition_model)
}

.mv_resolve_gamma_shapes <- function(gamma_a, gamma_a_supplied,
                                     gamma_a_theta, gamma_a_theta_supplied,
                                     gamma_a_rho, gamma_a_rho_supplied) {
  alias_supplied <- isTRUE(gamma_a_supplied) && !is.null(gamma_a)
  if (alias_supplied &&
      (isTRUE(gamma_a_theta_supplied) || isTRUE(gamma_a_rho_supplied))) {
    stop("gamma_a cannot be combined with gamma_a_theta or gamma_a_rho.",
         call. = FALSE)
  }
  if (alias_supplied) {
    warning("gamma_a is deprecated; use gamma_a_theta and gamma_a_rho.",
            call. = FALSE)
    gamma_a_theta <- gamma_a
    gamma_a_rho <- gamma_a
  }
  values <- c(gamma_a_theta = gamma_a_theta, gamma_a_rho = gamma_a_rho)
  if (!is.numeric(values) || length(values) != 2L || anyNA(values) ||
      any(!is.finite(values)) || any(values <= 0)) {
    stop("gamma_a_theta and gamma_a_rho must be positive finite numbers.",
         call. = FALSE)
  }
  list(theta = as.numeric(gamma_a_theta), rho = as.numeric(gamma_a_rho))
}

mv_collapsed <- function(y_views,
                         family = c("gaussian_diag", "gaussian_spherical"),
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
  family <- match.arg(family)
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

  config <- mget(names(formals(mv_collapsed)), envir = environment(),
                 inherits = FALSE)
  config$partition_model <- partition_model

  create_backend <- function() {
    mv_collapsed_create_cpp(
      y_views, family, as.integer(burn), as.integer(thin), store_burn,
      rho, theta, prior_hyp_views, seed, init, C_init,
      as.integer(random_K), update_pars, rwm_log_proposal_var, adaptive_rwm,
      rwm_target_accept, rwm_adapt_exponent, rwm_cov_regularization,
      as.integer(rwm_cov_adapt_start),
      gamma_a_theta, gamma_b_theta, gamma_a_rho, gamma_b_rho
    )
  }
  .mv_sampler_object(
    config, create_backend, mv_collapsed_run_cpp,
    mv_collapsed_state_cpp, c("mv_collapsed", "mv_sampler")
  )
}
