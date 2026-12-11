#ifndef MVCLUST_COMMON_UTILS_BINDING_UTILS_H
#define MVCLUST_COMMON_UTILS_BINDING_UTILS_H

#include <RcppArmadillo.h>

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "data_views.h"
#include "utils.h"
static std::array<bool, 2> parse_update_pars(SEXP update_pars_sexp) {
  if (Rf_isNull(update_pars_sexp)) {
    return {true, true};
  }

  Rcpp::LogicalVector update_pars(update_pars_sexp);
  if (update_pars.size() == 1) {
    const bool flag = (update_pars[0] == TRUE);
    return {flag, flag};
  }
  if (update_pars.size() == 2) {
    return {(update_pars[0] == TRUE), (update_pars[1] == TRUE)};
  }
  stop("update_pars must be a logical vector of length 1 or 2.");
}

static arma::vec parse_two_positive_values(SEXP x, double default_value, const char* name) {
  arma::vec out(2);
  out.fill(default_value);
  if (Rf_isNull(x)) return out;

  Rcpp::NumericVector values(x);
  if (values.size() != 1 && values.size() != 2) {
    stop("%s must be a numeric vector of length 1 or 2.", name);
  }
  out[0] = values[0];
  out[1] = values.size() == 2 ? values[1] : values[0];
  // Positivity/finiteness is validated only after the model and update flags
  // select active RWM coordinates. Inactive coordinates (notably rho in IDP)
  // must not influence proposal construction or validation.
  return out;
}

#endif
