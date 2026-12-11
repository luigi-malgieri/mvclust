#pragma once

#include <RcppArmadillo.h>

#include "../common/parameter_updates/update_theta_rho_dispatch.h"
#include "../common/partition/binary_split_prior.h"
#include "../common/partition/joint_labels.h"
#include "../common/partition/partition_state.h"
#include "../common/partition/partition_model.h"
#include "../common/sampler_runtime.h"
#include "../common/utils/init_utils.h"
#include "../common/utils/utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace Rcpp;

class ConditionalSampler {
public:
  virtual ~ConditionalSampler() = default;
  virtual Rcpp::List run_steps(int steps) = 0;
  virtual Rcpp::List state() const = 0;
};

template <class Likelihood>
class ConditionalSamplerEngine : public ConditionalSampler {
public:
  ConditionalSamplerEngine(
      Likelihood likelihood_, int n_iter_, int burn_, int thin_, bool store_burn_,
      double rho_, double theta_, uint64_t seed_, const std::string& init_,
      const arma::imat& C_init_, int random_K_,
      const std::array<bool, 2>& update_pars_,
      const arma::vec& rwm_log_proposal_var_, bool adaptive_rwm_,
      double rwm_target_accept_, double rwm_adapt_exponent_,
      double rwm_cov_regularization_, int rwm_cov_adapt_start_,
      double gamma_a_theta_, double gamma_b_theta_,
      double gamma_a_rho_, double gamma_b_rho_)
    : V(likelihood_.view_count()), N(likelihood_.observations(0)),
      lambda(partition_model::lambda_from_rho(rho_, N - 1, parameter_updates::harmonic_number(V - 1))),
      theta(theta_), rho(rho_), n_iter(n_iter_), burn(burn_), thin(thin_),
      store_burn(store_burn_), rng(seed_), update_theta(update_pars_[0]),
      update_rho(update_pars_[1] && partition_model::from_rho(rho_) == partition_model::Mode::direct),
      partition_mode(partition_model::from_rho(rho_)),
      rwm_state(update_theta, update_rho, rwm_log_proposal_var_, adaptive_rwm_,
                rwm_target_accept_, rwm_adapt_exponent_, rwm_cov_regularization_, rwm_cov_adapt_start_),
      gamma_a_theta(gamma_a_theta_),
      gamma_b_theta(gamma_b_theta_), gamma_a_rho(gamma_a_rho_), gamma_b_rho(gamma_b_rho_),
      partition(V, N), C(partition.C), K_v(partition.K_v),
      n_marg(partition.n_marg), free_labels(partition.free_labels),
      prior(V), likelihood(std::move(likelihood_)) {
    if (V <= 0) stop("Need at least 1 view.");
    for (int v = 0; v < V; ++v)
      if (likelihood.observations(v) != N) stop("All views must have same N.");
    if (!(theta > 0.0)) stop("theta must be > 0.");

    if (init_ == "all1") init_from_C(make_C_all1(V, N));
    else if (init_ == "random") init_from_C(make_C_random(rng, V, N, random_K_));
    else if (init_ == "use_C") {
      validate_C_shape_and_values(C_init_, V, N);
      init_from_C(C_init_);
    } else stop("init must be one of: 'all1', 'random', 'use_C'.");
    sample_component_parameters();
  }

  List run() { return run_steps(n_iter); }

  List run_steps(int steps) override {
    return sampler_runtime::run_steps(
      steps, V, N, burn, thin, store_burn, iteration, theta, rho, lambda,
      update_theta, update_rho, rwm_state,
      C,
      [this]() { return sweep(); }, true,
      [this]() { return component_params_as_list(); });
  }

  List state() const override {
    return List::create(_["C"] = C, _["theta"] = theta, _["rho"] = rho,
      _["lambda"] = lambda, _["component_params"] = component_params_as_list(),
      _["partition_model"] = partition_model::name(partition_mode),
      _["last_sweep_permutation"] = Rcpp::wrap(last_sweep_permutation),
      _["iteration"] = iteration, _["K_v"] = Rcpp::wrap(K_v),
      _["n_marg"] = Rcpp::wrap(n_marg),
      _["free_labels"] = Rcpp::wrap(free_labels), _["V"] = V, _["N"] = N);
  }

private:
  const int V, N;
  double lambda, theta, rho;
  int n_iter, burn, thin, iteration = 0;
  bool store_burn;
  std::mt19937_64 rng;
  bool update_theta, update_rho;
  partition_model::Mode partition_mode;
  parameter_updates::AdaptiveRWMState rwm_state;
  double gamma_a_theta, gamma_b_theta, gamma_a_rho, gamma_b_rho;
  PartitionState partition;
  arma::imat& C;
  std::vector<int>& K_v;
  std::vector<std::vector<int>>& n_marg;
  std::vector<std::vector<int>>& free_labels;
  binary_split::Prior prior;
  Likelihood likelihood;
  std::vector<int> last_sweep_permutation;

  double recombination_weight() const { return prior.harmonic_weight(); }
  int alloc_label(int v) { return partition.allocate_label(v); }
  void release_label(int v, int k) { partition.release_label(v, k); }
  void sample_component_parameters() { likelihood.draw_atoms(n_marg, rng); }
  Rcpp::List component_params_as_list() const { return likelihood.atoms(K_v); }

  void init_from_C(const arma::imat& raw) {
    std::vector<int> compact_K;
    C = compact_labels_per_view(raw, compact_K);
    K_v = compact_K;
    free_labels.assign(V, std::vector<int>());
    n_marg.assign(V, std::vector<int>());
    for (int v = 0; v < V; ++v) {
      n_marg[v].assign(K_v[v] + 1, 0);
      likelihood.ensure_cluster(v, K_v[v]);
      for (int k = 1; k <= K_v[v]; ++k) likelihood.clear_cluster(v, k);
      for (int i = 0; i < N; ++i) {
        const int k = C(v, i);
        ++n_marg[v][k];
        likelihood.add_observation(i, v, k);
      }
    }
    prior.rebuild(C);
  }

  void remove_i(int i, std::vector<int>& labels) {
    labels.resize(V);
    prior.remove(C, i);
    for (int v = 0; v < V; ++v) {
      const int k = C(v, i);
      labels[v] = k;
      likelihood.remove_observation(i, v, k);
      if (--n_marg[v][k] < 0) stop("negative marginal count.");
      if (n_marg[v][k] == 0) release_label(v, k);
      C(v, i) = 0;
    }
  }

  void add_i(int i, const std::vector<int>& labels) {
    for (int v = 0; v < V; ++v) {
      C(v, i) = labels[v];
      likelihood.add_observation(i, v, labels[v]);
      ++n_marg[v][labels[v]];
    }
    prior.add(C, i);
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

  void update_joint(int i, std::vector<int>& labels) {
    std::vector<std::vector<int>> choices(V);
    std::vector<std::vector<double>> log_likelihood(V);
    for (int v = 0; v < V; ++v) {
      for (int k = 1; k <= K_v[v]; ++k) {
        if (n_marg[v][k] <= 0) continue;
        choices[v].push_back(k);
        log_likelihood[v].push_back(likelihood.log_likelihood_existing(i, v, k));
      }
      likelihood.prepare_candidate(v, rng);
      choices[v].push_back(0);
      log_likelihood[v].push_back(likelihood.log_likelihood_candidate(i, v));
    }
    if (partition_mode == partition_model::Mode::direct && V >= 3) {
      const binary_split::Prior::Factorized factorized(
        prior, choices, log_likelihood, n_marg, theta, rho, N);
      labels = factorized.sample(rng);
    } else {
      labels = joint_labels::sample(choices, log_likelihood,
        [this](const std::vector<int>& x) { return assignment_prior(x); }, rng);
    }
    for (int v = 0; v < V; ++v) {
      if (labels[v] == 0) {
        const int k = alloc_label(v);
        likelihood.ensure_cluster(v, k);
        likelihood.clear_cluster(v, k);
        likelihood.commit_candidate(v, k);
        labels[v] = k;
      } else {
        likelihood.discard_candidate(v);
      }
    }
  }

  Rcpp::List sweep() {
    return sampler_runtime::sweep(
      N, rng,
      [this](int i) {
        std::vector<int> labels;
        remove_i(i, labels);
        update_joint(i, labels);
        add_i(i, labels);
      },
      [this]() { sample_component_parameters(); },
      [this](const std::vector<int>& order) {
        last_sweep_permutation.resize(order.size());
        for (std::size_t j = 0; j < order.size(); ++j)
          last_sweep_permutation[j] = order[j] + 1;
        return parameter_updates::update_global_parameters(
          C, theta, rho, lambda, N, recombination_weight(), update_theta,
          update_rho, rwm_state,
          gamma_a_theta, gamma_b_theta, gamma_a_rho, gamma_b_rho,
          order, rng);
      });
  }
};
