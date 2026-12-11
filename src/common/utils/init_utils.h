#pragma once

#include <RcppArmadillo.h>

#include <cstddef>
#include <random>
#include <unordered_map>
#include <vector>

using namespace Rcpp;

static inline void validate_C_shape_and_values(const arma::imat& C0, int V, int N) {
  if ((int)C0.n_rows != V || (int)C0.n_cols != N) {
    Rcpp::stop("C_init must be a V x N integer matrix (rows=views, cols=observations).");
  }
  for (int v = 0; v < V; ++v) {
    for (int i = 0; i < N; ++i) {
      if (C0((arma::uword)v, (arma::uword)i) <= 0) {
        Rcpp::stop("C_init must contain only positive labels (>= 1).");
      }
    }
  }
}

static inline arma::imat make_C_all1(int V, int N) {
  arma::imat C0(V, N);
  C0.ones();
  return C0;
}

static inline arma::imat make_C_random(std::mt19937_64& rng, int V, int N, int random_K) {
  if (random_K <= 0) Rcpp::stop("random_K must be > 0.");
  arma::imat C0(V, N);
  std::uniform_int_distribution<int> d(1, random_K);
  for (int v = 0; v < V; ++v) for (int i = 0; i < N; ++i) C0((arma::uword)v, (arma::uword)i) = d(rng);
  return C0;
}

static inline arma::imat compact_labels_per_view(const arma::imat& C0, std::vector<int>& K_v_out) {
  const int V = (int)C0.n_rows;
  const int N = (int)C0.n_cols;
  
  arma::imat Cc(V, N);
  K_v_out.assign(V, 0);
  
  for (int v = 0; v < V; ++v) {
    std::unordered_map<int, int> map_old_to_new;
    map_old_to_new.reserve((std::size_t)N * 2);
    
    int next_label = 1;
    for (int i = 0; i < N; ++i) {
      const int old_k = C0((arma::uword)v, (arma::uword)i);
      auto it = map_old_to_new.find(old_k);
      if (it == map_old_to_new.end()) {
        map_old_to_new.emplace(old_k, next_label);
        Cc((arma::uword)v, (arma::uword)i) = next_label;
        next_label++;
      } else {
        Cc((arma::uword)v, (arma::uword)i) = it->second;
      }
    }
    K_v_out[v] = next_label - 1;
  }
  return Cc;
}
