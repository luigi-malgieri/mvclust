#pragma once

#include <RcppArmadillo.h>
#include "../utils/utils.h"
#include "../partition/partition_model.h"

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace parameter_updates {

inline double harmonic_number(int n) {
  double out = 0.0;
  for (int k = 1; k <= n; ++k) out += 1.0 / (double)k;
  return out;
}

inline int popcount_mask(uint32_t mask) {
  int out = 0;
  while (mask) {
    out += (int)(mask & 1u);
    mask >>= 1u;
  }
  return out;
}

inline double beta_function_int(int a, int b) {
  return std::exp(std::lgamma((double)a) + std::lgamma((double)b) - std::lgamma((double)(a + b)));
}

inline uint64_t pack_key_from_masked_tuple(const std::vector<int>& tuple, uint32_t mask) {
  std::vector<int> subset;
  subset.reserve(tuple.size());
  for (int v = 0; v < (int)tuple.size(); ++v) {
    if (mask & (1u << v)) subset.push_back(tuple[v]);
  }
  return pack_key_from_vec(subset);
}

inline bool all_components_new_in_mask(const std::vector<int>& tuple,
                                       uint32_t mask,
                                       const std::vector<std::unordered_map<int, int>>& marginal_counts) {
  for (int v = 0; v < (int)tuple.size(); ++v) {
    if (!(mask & (1u << v))) continue;
    const int label = tuple[v];
    const auto it = marginal_counts[v].find(label);
    if (it != marginal_counts[v].end() && it->second > 0) return false;
  }
  return true;
}

inline double block_polya_predictive(
    const std::vector<int>& tuple, uint32_t mask, int i, double theta,
    const std::vector<std::unordered_map<int, int>>& marginal_counts,
    const std::vector<std::unordered_map<uint64_t, int>>& subset_counts) {
  const auto it = subset_counts[mask].find(pack_key_from_masked_tuple(tuple, mask));
  const int count = (it == subset_counts[mask].end()) ? 0 : it->second;
  const double denominator = static_cast<double>(i) + theta;
  if (count > 0) return static_cast<double>(count) / denominator;
  if (all_components_new_in_mask(tuple, mask, marginal_counts)) return theta / denominator;
  return 0.0;
}

inline std::vector<uint32_t> binary_split_masks(int V) {
  std::vector<uint32_t> masks;
  if (V < 2 || V >= 32) Rcpp::stop("theta/rho update requires 2 <= V < 32.");
  const uint32_t full = (1u << V) - 1u;
  for (uint32_t mask = 1u; mask < full; ++mask) {
    const uint32_t comp = full ^ mask;
    if (mask > comp) continue;
    masks.push_back(mask);
  }
  return masks;
}

inline double loglik_theta_rho_order(const arma::imat& C,
                                              double theta,
                                              double rho,
                                              const std::vector<int>& order) {
  int V = C.n_rows;
  int N = C.n_cols;
  if (V < 2 || V >= 32) Rcpp::stop("theta/rho update requires 2 <= V < 32.");
  if ((int)order.size() != N) Rcpp::stop("theta/rho permutation has wrong length.");
  std::vector<bool> seen(N, false);
  for (int obs : order) {
    if (obs < 0 || obs >= N || seen[obs])
      Rcpp::stop("theta/rho order must be a permutation of 0,...,N-1.");
    seen[obs] = true;
  }

  double loglik = 0.0;

  std::vector<std::unordered_map<int, int>> marginal_counts(V);
  std::vector<std::unordered_map<uint64_t, int>> subset_counts(1u << V);
  const std::vector<uint32_t> split_masks = binary_split_masks(V);
  const uint32_t full_mask = (1u << V) - 1u;
  const double c_recomb = harmonic_number(V - 1);
  const partition_model::Mode mode = partition_model::from_rho(rho);

  if (N == 0) return 0.0;

  std::vector<int> first_tuple(V);
  const int first_obs = order[0];
  for (int v = 0; v < V; ++v) {
    first_tuple[v] = C(v, first_obs);
  }

  for (uint32_t mask = 1u; mask <= full_mask; ++mask) {
    subset_counts[mask][pack_key_from_masked_tuple(first_tuple, mask)] = 1;
  }
  for (int v = 0; v < V; ++v) {
    marginal_counts[v][C(v, first_obs)] = 1;
  }

  for (int pos = 1; pos < N; ++pos) {
    int i = pos;
    const int obs = order[pos];

    std::vector<int> current_tuple(V);
    for (int v = 0; v < V; ++v) {
      current_tuple[v] = C(v, obs);
    }

    const double joint_predictive = block_polya_predictive(
      current_tuple, full_mask, i, theta, marginal_counts, subset_counts);

    double recomb_predictive = 0.0;
    for (uint32_t mask : split_masks) {
        const uint32_t comp = full_mask ^ mask;
        const int left_size = popcount_mask(mask);
        const int right_size = V - left_size;
        const double split_weight = beta_function_int(left_size, right_size) / c_recomb;

        const double left_pred = block_polya_predictive(
          current_tuple, mask, i, theta, marginal_counts, subset_counts);
        const double right_pred = block_polya_predictive(
          current_tuple, comp, i, theta, marginal_counts, subset_counts);

        recomb_predictive += split_weight * left_pred * right_pred;
    }

    double predictive = joint_predictive;
    const double preceding = static_cast<double>(pos);
    if (mode == partition_model::Mode::direct) {
      const partition_model::Weights weights =
        partition_model::binary_split_weights(preceding, rho, c_recomb);
      const double recomb_mass = weights.split_coefficient * c_recomb;
      predictive = weights.joint * joint_predictive
        + recomb_mass * recomb_predictive;
    } else if (mode == partition_model::Mode::independent_dp) {
      predictive = 1.0;
      for (int v = 0; v < V; ++v) {
        predictive *= block_polya_predictive(
          current_tuple, 1u << v, i, theta, marginal_counts, subset_counts);
      }
    }

    if (!(predictive > 0.0) || !std::isfinite(predictive))
      Rcpp::stop("partition pseudo-likelihood is zero or non-finite for this order.");

    loglik += std::log(predictive);

    for (uint32_t mask = 1u; mask <= full_mask; ++mask) {
      subset_counts[mask][pack_key_from_masked_tuple(current_tuple, mask)] += 1;
    }
    for (int v = 0; v < V; ++v) {
      marginal_counts[v][C(v, obs)] += 1;
    }
  }

  return loglik;
}

inline double logprior_theta_rho(double theta,
                                 double rho,
                                 double a_theta,
                                 double b_theta,
                                 double a_rho,
                                 double b_rho,
                                 bool include_theta = true,
                                 bool include_rho = true) {
  if ((include_theta && theta <= 0.0) ||
      (include_rho && (!(rho > 0.0) || !std::isfinite(rho))))
    return -arma::datum::inf;

  double out = 0.0;

  if (include_theta) out += (a_theta - 1.0) * std::log(theta) - b_theta * theta;
  if (include_rho) out += (a_rho - 1.0) * std::log(rho) - b_rho * rho;
  return out;
}

}  // namespace parameter_updates
