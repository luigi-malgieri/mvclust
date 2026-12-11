#pragma once

#include <RcppArmadillo.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

using namespace Rcpp;

static inline double log_sum_exp(const std::vector<double>& logw) {
  double m = -std::numeric_limits<double>::infinity();
  for (double v : logw) m = std::max(m, v);
  double s = 0.0;
  for (double v : logw) s += std::exp(v - m);
  return m + std::log(s);
}

static inline int sample_log_weights(std::mt19937_64& rng, const std::vector<double>& logw) {
  const double lse = log_sum_exp(logw);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  const double u = unif(rng);
  
  double cdf = 0.0;
  for (int i = 0; i < (int)logw.size(); ++i) {
    cdf += std::exp(logw[i] - lse);
    if (u <= cdf) return i;
  }
  return (int)logw.size() - 1;
}

static inline uint64_t pack_key_from_vec(const std::vector<int>& kv) {
  uint64_t key = 0;
  for (int v = 0; v < (int)kv.size(); ++v) {
    key |= (uint64_t)(kv[v] & 0xFFFF) << (16 * v);
  }
  return key;
}

static inline int unpack_k(uint64_t key, int v) {
  return (int)((key >> (16 * v)) & 0xFFFFu);
}

static inline uint64_t set_k(uint64_t key, int v, int new_k) {
  const uint64_t mask = (uint64_t)0xFFFFu << (16 * v);
  key &= ~mask;
  key |= (uint64_t)(new_k & 0xFFFFu) << (16 * v);
  return key;
}
