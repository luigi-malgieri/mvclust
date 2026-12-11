.mv_validate_adaptive_rwm <- function(adaptive_rwm, rwm_target_accept,
                                      rwm_adapt_exponent,
                                      rwm_cov_regularization,
                                      rwm_cov_adapt_start = 100L) {
  if (!is.logical(adaptive_rwm) || length(adaptive_rwm) != 1L || is.na(adaptive_rwm))
    stop("adaptive_rwm must be TRUE or FALSE.", call. = FALSE)
  scalar <- function(x) is.numeric(x) && length(x) == 1L && !is.na(x) && is.finite(x)
  if (!scalar(rwm_target_accept) || rwm_target_accept <= 0 || rwm_target_accept >= 1)
    stop("rwm_target_accept must be finite and in (0, 1).", call. = FALSE)
  if (!scalar(rwm_adapt_exponent) || rwm_adapt_exponent <= 0.5 || rwm_adapt_exponent > 1)
    stop("rwm_adapt_exponent must be finite and in (0.5, 1].", call. = FALSE)
  if (!scalar(rwm_cov_regularization) || rwm_cov_regularization <= 0)
    stop("rwm_cov_regularization must be finite and > 0.", call. = FALSE)
  if (!is.numeric(rwm_cov_adapt_start) || length(rwm_cov_adapt_start) != 1L ||
      is.na(rwm_cov_adapt_start) || !is.finite(rwm_cov_adapt_start) ||
      rwm_cov_adapt_start != as.integer(rwm_cov_adapt_start) || rwm_cov_adapt_start < 2)
    stop("rwm_cov_adapt_start must be a finite integer >= 2.", call. = FALSE)
  invisible(NULL)
}

.mv_validate_update_options <- function(update_pars, method, theta_prior, rho_prior) {
  if (is.null(update_pars)) update_pars <- TRUE
  if (!is.logical(update_pars) || !length(update_pars) ||
      length(update_pars) > 2L || anyNA(update_pars))
    stop("update_pars must contain one or two logical flags.", call. = FALSE)
  if (!identical(tolower(method), "rwm"))
    stop("Parameter estimation uses random-walk Metropolis (rwm).", call. = FALSE)
  if (!identical(theta_prior, "gamma") || !identical(rho_prior, "gamma"))
    stop("Parameter estimation uses Gamma priors.", call. = FALSE)
  invisible(NULL)
}
