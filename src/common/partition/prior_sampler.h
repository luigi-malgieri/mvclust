#pragma once

#include <RcppArmadillo.h>

#include "binary_split_prior.h"
#include "joint_labels.h"
#include "partition_state.h"
#include "partition_model.h"
#include "../utils/init_utils.h"
#include "../utils/utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace Rcpp;

// Likelihood-free reference sampler for the same binary-split partition prior.
class NoLikelihoodMultiViewSampler {
public:
  NoLikelihoodMultiViewSampler(int V_, int N_, int n_iter_, int burn_, int thin_,
      bool store_burn_, double theta_, double rho_, uint64_t seed_,
      const std::string& init_, const arma::imat& C_init_, int random_K_)
    : V(V_), N(N_), theta(theta_), rho(rho_), n_iter(n_iter_), burn(burn_),
      thin(thin_), store_burn(store_burn_), rng(seed_), partition(V, N),
      C(partition.C), K_v(partition.K_v), n_marg(partition.n_marg),
      free_labels(partition.free_labels), prior(V),
      partition_mode(partition_model::from_rho(rho_)) {
    if (V < 2) stop("V must be at least 2.");
    if (N <= 0) stop("N must be > 0.");
    if (!(theta > 0.0)) stop("theta must be > 0.");
    if (n_iter <= 0) stop("n_iter must be > 0.");
    if (thin <= 0) stop("thin must be > 0.");

    if (init_ == "all1") init_from_C(make_C_all1(V, N));
    else if (init_ == "random") init_from_C(make_C_random(rng, V, N, random_K_));
    else if (init_ == "use_C") {
      validate_C_shape_and_values(C_init_, V, N);
      init_from_C(C_init_);
    } else stop("init must be one of: 'all1', 'random', 'use_C'.");
  }

  List run() {
    const int start = store_burn ? 0 : burn;
    const int n_store = n_iter <= start ? 0 : (n_iter - start + thin - 1) / thin;
    arma::imat C_chain(V * N, n_store);
    arma::vec theta_chain(n_store), rho_chain(n_store);
    int s = 0;
    for (int it = 0; it < n_iter; ++it) {
      sweep();
      if (it >= start && (it - start) % thin == 0) {
        for (int v = 0; v < V; ++v)
          for (int i = 0; i < N; ++i) C_chain(v * N + i, s) = C(v, i);
        theta_chain[s] = theta;
        rho_chain[s] = rho;
        ++s;
      }
    }
    return List::create(_["C_chain"] = C_chain, _["theta_chain"] = theta_chain,
      _["rho_chain"] = rho_chain, _["V"] = V, _["N"] = N);
  }

private:
  const int V, N;
  double theta, rho;
  int n_iter, burn, thin;
  bool store_burn;
  std::mt19937_64 rng;
  PartitionState partition;
  arma::imat& C;
  std::vector<int>& K_v;
  std::vector<std::vector<int>>& n_marg;
  std::vector<std::vector<int>>& free_labels;
  binary_split::Prior prior;
  partition_model::Mode partition_mode;
  std::vector<int> observation_order;

  void init_from_C(const arma::imat& raw) {
    std::vector<int> compact_K;
    C = compact_labels_per_view(raw, compact_K);
    K_v = compact_K;
    n_marg.assign(V, std::vector<int>());
    free_labels.assign(V, std::vector<int>());
    for (int v = 0; v < V; ++v) {
      n_marg[v].assign(K_v[v] + 1, 0);
      for (int i = 0; i < N; ++i) ++n_marg[v][C(v, i)];
    }
    prior.rebuild(C);
  }

  void remove_i(int i, std::vector<int>& labels) {
    labels.resize(V);
    prior.remove(C, i);
    for (int v = 0; v < V; ++v) {
      const int k = C(v, i);
      labels[v] = k;
      if (--n_marg[v][k] < 0) stop("negative marginal count.");
      if (n_marg[v][k] == 0) partition.release_label(v, k);
      C(v, i) = 0;
    }
  }

  double singleton_mass(int v, int k) const {
    const double den = static_cast<double>(N - 1) + theta;
    if (k == 0 || k >= static_cast<int>(n_marg[v].size()) || n_marg[v][k] == 0)
      return theta / den;
    return static_cast<double>(n_marg[v][k]) / den;
  }

  double assignment_prior(const std::vector<int>& labels) const {
    if (partition_mode != partition_model::Mode::independent_dp)
      return prior.mass(labels, n_marg, theta, rho, N);
    double out = 1.0;
    for (int v = 0; v < V; ++v) out *= singleton_mass(v, labels[v]);
    return out;
  }

  void add_i(int i, const std::vector<int>& labels) {
    for (int v = 0; v < V; ++v) {
      C(v, i) = labels[v];
      ++n_marg[v][labels[v]];
    }
    prior.add(C, i);
  }

  void sweep() {
    observation_order.resize(N);
    std::iota(observation_order.begin(), observation_order.end(), 0);
    std::shuffle(observation_order.begin(), observation_order.end(), rng);
    for (int i : observation_order) {
      std::vector<int> labels;
      remove_i(i, labels);
      std::vector<std::vector<int>> choices(V);
      std::vector<std::vector<double>> tilt(V);
      for (int v = 0; v < V; ++v) {
        for (int k = 1; k <= K_v[v]; ++k)
          if (n_marg[v][k] > 0) choices[v].push_back(k);
        choices[v].push_back(0);
        tilt[v].assign(choices[v].size(), 0.0);
      }
      labels = joint_labels::sample(choices, tilt,
        [this](const std::vector<int>& x) { return assignment_prior(x); }, rng);
      for (int v = 0; v < V; ++v)
        if (labels[v] == 0) labels[v] = partition.allocate_label(v);
      add_i(i, labels);
    }
  }
};
