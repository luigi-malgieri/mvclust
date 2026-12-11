#pragma once

#include "../utils/utils.h"
#include <cmath>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

namespace joint_labels {

// Mixed-radix enumeration: retain weights, not a copy of every label tuple.
template <class PriorMass>
std::vector<int> sample(const std::vector<std::vector<int>>& choices,
                        const std::vector<std::vector<double>>& log_likelihood,
                        PriorMass prior_mass, std::mt19937_64& rng) {
  const int V = choices.size();
  std::size_t total = 1;
  for (const auto& view : choices) {
    if (view.empty() || total > static_cast<std::size_t>(std::numeric_limits<int>::max()) / view.size())
      Rcpp::stop("Too many joint label candidates.");
    total *= view.size();
  }
  std::vector<int> labels(V);
  std::vector<std::size_t> digits(V);
  std::vector<double> logw(total, -std::numeric_limits<double>::infinity());
  for (std::size_t j = 0; j < total; ++j) {
    std::size_t index = j;
    double tilt = 0.0;
    for (int v = 0; v < V; ++v) {
      const std::size_t digit = index % choices[v].size();
      index /= choices[v].size();
      digits[v] = digit;
      labels[v] = choices[v][digit];
      tilt += log_likelihood[v][digit];
    }
    const double p = [&]() {
      if constexpr (std::is_invocable_v<PriorMass, const std::vector<int>&,
                                        const std::vector<std::size_t>&>)
        return prior_mass(labels, digits);
      else
        return prior_mass(labels);
    }();
    if (p > 0.0) logw[j] = std::log(p) + tilt;
  }
  if (!std::isfinite(log_sum_exp(logw)))
    Rcpp::stop("Joint label weights have no finite normalizing constant.");
  std::size_t selected = sample_log_weights(rng, logw);
  for (int v = 0; v < V; ++v) {
    labels[v] = choices[v][selected % choices[v].size()];
    selected /= choices[v].size();
  }
  return labels;
}

}  // namespace joint_labels
