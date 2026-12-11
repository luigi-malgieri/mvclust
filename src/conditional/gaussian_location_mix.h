#pragma once

#include <RcppArmadillo.h>

#include "../common/utils/data_views.h"

#include <cmath>
#include <limits>
#include <random>
#include <vector>

using namespace Rcpp;

struct GaussianConditionalLocationMixComponentParams {
  arma::vec mu;

  void init(int p) {
    mu.zeros(p);
  }
};

static inline double log_normal_diag_location_mix_density(const double* x,
                                             const GaussianConditionalLocationMixComponentParams& par,
                                             const arma::vec& sigma2,
                                             int p) {
  static const double log_2pi = std::log(2.0 * M_PI);
  double acc = 0.0;
  for (int j = 0; j < p; ++j) {
    const double s2 = sigma2[j];
    if (!(s2 > 0.0) || !std::isfinite(s2)) stop("Invalid conditional Gaussian location mix variance.");
    const double d = x[j] - par.mu[j];
    acc += -0.5 * (log_2pi + std::log(s2) + (d * d) / s2);
  }
  return acc;
}

static inline double draw_inverse_gamma_location_mix(std::mt19937_64& rng,
                                        double shape,
                                        double scale) {
  if (!(shape > 0.0) || !(scale > 0.0) ||
      !std::isfinite(shape) || !std::isfinite(scale)) {
    stop("Invalid inverse-gamma parameters while sampling conditional Gaussian location mix parameters.");
  }
  std::gamma_distribution<double> gamma(shape, 1.0 / scale);
  const double precision = gamma(rng);
  if (!(precision > 0.0) || !std::isfinite(precision)) {
    return std::numeric_limits<double>::max();
  }
  return 1.0 / precision;
}

struct GaussianLocationMixVarianceConditional {
  double shape;
  arma::vec scale;
  int occupied_components;
};

static inline GaussianConditionalLocationMixComponentParams
sample_gaussian_location_mix_component(int n,
                              const arma::vec& sum_y,
                              const arma::vec& sigma2,
                              double mu0,
                              double kappa0,
                              std::mt19937_64& rng) {
  if (!(kappa0 > 0.0)) stop("kappa0 must be > 0");

  const int p = (int)sum_y.n_elem;
  GaussianConditionalLocationMixComponentParams out;
  out.init(p);

  const double k_n = kappa0 + (double)n;

  for (int j = 0; j < p; ++j) {
    const double s2_shared = sigma2[j];
    if (!(s2_shared > 0.0) || !std::isfinite(s2_shared)) stop("Invalid shared conditional Gaussian location mix variance.");
    const double s1 = (n > 0) ? sum_y[j] : 0.0;
    const double mu_n = (kappa0 * mu0 + s1) / k_n;
    std::normal_distribution<double> normal(mu_n, std::sqrt(s2_shared / k_n));
    out.mu[j] = normal(rng);
  }

  return out;
}

static inline GaussianLocationMixVarianceConditional
gaussian_location_mix_variance_conditional(
    const std::vector<arma::vec>& sum_y,
    const std::vector<arma::vec>& sum_y2,
    const std::vector<GaussianConditionalLocationMixComponentParams>& params,
    const std::vector<int>& n_counts,
    double mu0,
    double kappa0,
    double alpha0,
    double beta0) {
  if (!(kappa0 > 0.0)) stop("kappa0 must be > 0");
  if (!(alpha0 > 0.0)) stop("alpha0 must be > 0");
  if (!(beta0 > 0.0)) stop("beta0 must be > 0");
  if (sum_y.empty()) return {alpha0, arma::vec(), 0};

  const int p = (int)sum_y[0].n_elem;
  arma::vec scale(p);
  double n_total = 0.0;
  int k_occupied = 0;
  for (int k = 1; k < (int)n_counts.size(); ++k) {
    n_total += (double)n_counts[k];
    if (n_counts[k] > 0) ++k_occupied;
  }
  const double a_n = alpha0 + 0.5 * (n_total + (double)k_occupied);

  for (int j = 0; j < p; ++j) {
    double rss = 0.0;
    double prior_quad = 0.0;
    for (int k = 1; k < (int)n_counts.size(); ++k) {
      const int n_k = n_counts[k];
      if (n_k <= 0) continue;
      const int idx = k - 1;
      const double mu_k = params[idx].mu[j];
      rss += sum_y2[idx][j] - 2.0 * mu_k * sum_y[idx][j] + (double)n_k * mu_k * mu_k;
      const double prior_delta = mu_k - mu0;
      prior_quad += prior_delta * prior_delta;
    }
    double beta_n = beta0 + 0.5 * (rss + kappa0 * prior_quad);
    if (!(beta_n > 0.0) || !std::isfinite(beta_n)) {
      beta_n = std::numeric_limits<double>::min();
    }
    scale[j] = beta_n;
  }

  return {a_n, scale, k_occupied};
}

static inline arma::vec sample_gaussian_location_mix_variance(
    const std::vector<arma::vec>& sum_y,
    const std::vector<arma::vec>& sum_y2,
    const std::vector<GaussianConditionalLocationMixComponentParams>& params,
    const std::vector<int>& n_counts,
    double mu0,
    double kappa0,
    double alpha0,
    double beta0,
    std::mt19937_64& rng) {
  const GaussianLocationMixVarianceConditional conditional =
    gaussian_location_mix_variance_conditional(
      sum_y, sum_y2, params, n_counts, mu0, kappa0, alpha0, beta0
    );
  arma::vec out(conditional.scale.n_elem);
  for (arma::uword j = 0; j < conditional.scale.n_elem; ++j) {
    out[j] = draw_inverse_gamma_location_mix(
      rng, conditional.shape, conditional.scale[j]
    );
  }

  return out;
}

class GaussianConditionalLocationMixMarginalView {
public:
  GaussianConditionalLocationMixMarginalView(RowMajorReal yv_,
                                  double mu0_,
                                  double kappa0_,
                                  double alpha0_,
                                  double beta0_)
    : yv(std::move(yv_)), N(yv.N), P(yv.P),
      mu0(mu0_), kappa0(kappa0_), alpha0(alpha0_), beta0(beta0_) {

    if (!(kappa0 > 0.0)) stop("kappa0 must be > 0");
    if (!(alpha0 > 0.0)) stop("alpha0 must be > 0");
    if (!(beta0 > 0.0)) stop("beta0 must be > 0");
    sigma2_shared.ones(P);
    aux_param.init(P);
  }

  int p() const { return P; }
  const RowMajorReal& Y() const { return yv; }

  void ensure_K(int K) {
    if (K <= (int)sum_y.size()) return;

    const int old = (int)sum_y.size();
    sum_y.resize(K);
    sum_y2.resize(K);
    params.resize(K);

    for (int idx = old; idx < K; ++idx) {
      sum_y[idx].zeros(P);
      sum_y2[idx].zeros(P);
      params[idx].init(P);
    }
  }

  void clear_cluster(int k1_based) {
    if (k1_based <= 0) return;
    ensure_K(k1_based);
    const int idx = k1_based - 1;
    sum_y[idx].zeros();
    sum_y2[idx].zeros();
  }

  void add_obs(int i, int k1_based) {
    if (k1_based <= 0) stop("add_obs on marginal with k=0.");
    ensure_K(k1_based);
    const int idx = k1_based - 1;

    const double* yi = yv.row_ptr(i);
    arma::vec& s1 = sum_y[idx];
    arma::vec& s2 = sum_y2[idx];

    for (int j = 0; j < P; ++j) {
      const double x = yi[j];
      s1[j] += x;
      s2[j] += x * x;
    }
  }

  void remove_obs(int i, int k1_based) {
    if (k1_based <= 0) stop("remove_obs on marginal with k=0.");
    const int idx = k1_based - 1;

    const double* yi = yv.row_ptr(i);
    arma::vec& s1 = sum_y[idx];
    arma::vec& s2 = sum_y2[idx];

    for (int j = 0; j < P; ++j) {
      const double x = yi[j];
      s1[j] -= x;
      s2[j] -= x * x;
    }
  }

  void sample_component_parameter(int k1_based, int n_k, std::mt19937_64& rng) {
    if (k1_based <= 0) stop("sample_component_parameter with k=0.");
    ensure_K(k1_based);
    const int idx = k1_based - 1;
    params[idx] = sample_gaussian_location_mix_component(n_k, sum_y[idx],
                                                sigma2_shared, mu0, kappa0, rng);
  }

  void sample_all_component_parameters(const std::vector<int>& n_counts,
                                       std::mt19937_64& rng) {
    const int K = (int)sum_y.size();
    for (int k = 1; k <= K; ++k) {
      const int n_k = (k < (int)n_counts.size()) ? n_counts[k] : 0;
      sample_component_parameter(k, n_k, rng);
    }
    sigma2_shared = sample_gaussian_location_mix_variance(
      sum_y, sum_y2, params, n_counts, mu0, kappa0, alpha0, beta0, rng
    );
  }

  void refresh_aux_param(std::mt19937_64& rng) {
    arma::vec z1(P, arma::fill::zeros);
    aux_param = sample_gaussian_location_mix_component(0, z1, sigma2_shared, mu0, kappa0, rng);
  }

  void commit_aux_to_cluster(int k1_based) {
    if (k1_based <= 0) stop("commit_aux_to_cluster with k=0.");
    ensure_K(k1_based);
    params[k1_based - 1] = aux_param;
  }

  double log_lik_existing(int i, int k1_based) const {
    if (k1_based <= 0 || k1_based > (int)params.size()) stop("Invalid conditional Gaussian location mix cluster label.");
    return log_normal_diag_location_mix_density(yv.row_ptr(i), params[k1_based - 1], sigma2_shared, P);
  }

  double log_lik_aux(int i) const {
    return log_normal_diag_location_mix_density(yv.row_ptr(i), aux_param, sigma2_shared, P);
  }

  const arma::vec& mu(int k1_based) const {
    if (k1_based <= 0 || k1_based > (int)params.size()) stop("Invalid conditional Gaussian location mix cluster label.");
    return params[k1_based - 1].mu;
  }

  const arma::vec& sigma2() const { return sigma2_shared; }

  Rcpp::List params_as_list(int K) const {
    Rcpp::List mu_list(K);
    for (int k = 1; k <= K; ++k) {
      mu_list[k - 1] = mu(k);
    }
    return Rcpp::List::create(Rcpp::_["mu"] = mu_list,
                              Rcpp::_["sigma2"] = sigma2_shared);
  }

  void erase_cluster_and_compact(int k1_based) {
    if (k1_based <= 0) stop("Cannot erase k=0 (marginal).");
    const int idx = k1_based - 1;
    sum_y.erase(sum_y.begin() + idx);
    sum_y2.erase(sum_y2.begin() + idx);
    params.erase(params.begin() + idx);
  }

private:
  RowMajorReal yv;
  const int N;
  const int P;

  double mu0, kappa0, alpha0, beta0;

  std::vector<arma::vec> sum_y;
  std::vector<arma::vec> sum_y2;
  std::vector<GaussianConditionalLocationMixComponentParams> params;
  arma::vec sigma2_shared;
  GaussianConditionalLocationMixComponentParams aux_param;
};

struct GaussianConditionalLocationMixJointCluster {
  int n = 0;
  std::vector<arma::vec> sum_y;
  std::vector<arma::vec> sum_y2;
  std::vector<GaussianConditionalLocationMixComponentParams> params;

  void init(int V, const std::vector<int>& p_views) {
    n = 0;
    sum_y.resize(V);
    sum_y2.resize(V);
    params.resize(V);
    for (int v = 0; v < V; ++v) {
      sum_y[v].zeros(p_views[v]);
      sum_y2[v].zeros(p_views[v]);
      params[v].init(p_views[v]);
    }
  }
};

#include "../common/utils/utils.h"

#include <unordered_map>
#include <utility>

class GaussianLocationMixConditionalLikelihood {
public:
  GaussianLocationMixConditionalLikelihood(std::vector<RowMajorReal> data,
                                           const std::vector<arma::vec>& hypers)
    : hypers(hypers) {
    if (data.size() != hypers.size()) Rcpp::stop("Need one prior per view.");
    views.reserve(data.size());
    candidate_ready.assign(data.size(), false);
    for (std::size_t v = 0; v < data.size(); ++v) {
      if (hypers[v].n_elem != 4) Rcpp::stop("Each prior must contain four hyperparameters.");
      views.emplace_back(std::move(data[v]), hypers[v][0], hypers[v][1],
                         hypers[v][2], hypers[v][3]);
    }
  }

  int view_count() const { return (int)views.size(); }
  int dimension(int view) const { return views[view].p(); }
  int observations(int view) const { return views[view].Y().N; }
  const RowMajorReal& data(int view) const { return views[view].Y(); }

  void ensure_cluster(int view, int label) { views[view].ensure_K(label); }
  void clear_cluster(int view, int label) { views[view].clear_cluster(label); }
  void erase_cluster_and_compact(int view, int label) { views[view].erase_cluster_and_compact(label); }
  void add_observation(int observation, int view, int label) { views[view].add_obs(observation, label); }
  void remove_observation(int observation, int view, int label) { views[view].remove_obs(observation, label); }
  double log_likelihood_existing(int observation, int view, int label) const {
    return views[view].log_lik_existing(observation, label);
  }
  void prepare_candidate(int view, std::mt19937_64& rng) {
    views[view].refresh_aux_param(rng);
    candidate_ready[view] = true;
  }
  double log_likelihood_candidate(int observation, int view) const {
    if (!candidate_ready[view]) Rcpp::stop("Conditional candidate not prepared.");
    return views[view].log_lik_aux(observation);
  }
  void commit_candidate(int view, int label) {
    if (!candidate_ready[view]) Rcpp::stop("Conditional candidate not prepared.");
    views[view].commit_aux_to_cluster(label);
    candidate_ready[view] = false;
  }
  void discard_candidate(int view) { candidate_ready[view] = false; }

  void draw_atoms(const std::vector<std::vector<int>>& counts, std::mt19937_64& rng) {
    for (std::size_t v = 0; v < views.size(); ++v) {
      views[v].sample_all_component_parameters(counts[v], rng);
    }
    for (auto& entry : joint_stats) {
      auto& cluster = entry.second;
      for (std::size_t v = 0; v < views.size(); ++v) {
        cluster.params[v] = sample_gaussian_location_mix_component(
          cluster.n, cluster.sum_y[v], views[v].sigma2(),
          hypers[v][0], hypers[v][1], rng);
      }
    }
  }

  Rcpp::List atoms(const std::vector<int>& clusters) const {
    Rcpp::List out(views.size());
    for (std::size_t v = 0; v < views.size(); ++v) out[v] = views[v].params_as_list(clusters[v]);
    return out;
  }

  void clear_joint_clusters() { joint_stats.clear(); }
  void reserve_joint_clusters(std::size_t size) { joint_stats.reserve(size); }
  bool has_joint_cluster(uint64_t key) const { return joint_stats.find(key) != joint_stats.end(); }
  void create_joint_cluster(uint64_t key) {
    GaussianConditionalLocationMixJointCluster cluster;
    cluster.init(view_count(), dimensions());
    if (has_pending_joint_new && pending_joint_new_key == key) {
      cluster.params = pending_joint_new.params;
      has_pending_joint_new = false;
    }
    joint_stats.emplace(key, std::move(cluster));
  }
  void erase_joint_cluster(uint64_t key) { joint_stats.erase(key); }
  void add_joint_observation(int observation, uint64_t key) {
    auto it = joint_stats.find(key);
    if (it == joint_stats.end()) Rcpp::stop("joint stats missing on add.");
    ++it->second.n;
    update_joint_sums(observation, it->second, 1.0);
  }
  void remove_joint_observation(int observation, uint64_t key) {
    auto it = joint_stats.find(key);
    if (it == joint_stats.end()) Rcpp::stop("joint stats missing on remove.");
    --it->second.n;
    update_joint_sums(observation, it->second, -1.0);
  }
  double log_joint_existing(int observation, uint64_t key) const {
    const auto it = joint_stats.find(key);
    if (it == joint_stats.end()) Rcpp::stop("joint stats missing in likelihood.");
    double result = 0.0;
    for (std::size_t v = 0; v < views.size(); ++v) {
      const RowMajorReal& y = views[v].Y();
      result += log_normal_diag_location_mix_density(
        y.row_ptr(observation), it->second.params[v], views[v].sigma2(), y.P);
    }
    return result;
  }
  double log_joint_new(int observation, std::mt19937_64& rng) {
    joint_aux_new.init(view_count(), dimensions());
    has_joint_aux_new = true;
    double result = 0.0;
    for (std::size_t v = 0; v < views.size(); ++v) {
      arma::vec zeros(dimension((int)v), arma::fill::zeros);
      joint_aux_new.params[v] = sample_gaussian_location_mix_component(
        0, zeros, views[v].sigma2(), hypers[v][0], hypers[v][1], rng);
      const RowMajorReal& y = views[v].Y();
      result += log_normal_diag_location_mix_density(
        y.row_ptr(observation), joint_aux_new.params[v], views[v].sigma2(), y.P);
    }
    return result;
  }
  void keep_joint_candidate(uint64_t key) {
    if (!has_joint_aux_new) Rcpp::stop("Missing auxiliary parameters for selected tuple.");
    pending_joint_new.init(view_count(), dimensions());
    pending_joint_new.params = joint_aux_new.params;
    pending_joint_new_key = key;
    has_pending_joint_new = true;
    has_joint_aux_new = false;
  }
  void compact_joint_labels(int view, int removed_label) {
    std::unordered_map<uint64_t, GaussianConditionalLocationMixJointCluster> compacted;
    compacted.reserve(joint_stats.size() * 2);
    for (auto& entry : joint_stats) {
      uint64_t key = entry.first;
      const int label = unpack_k(key, view);
      if (label == removed_label) continue;
      if (label > removed_label) key = set_k(key, view, label - 1);
      if (compacted.find(key) != compacted.end()) Rcpp::stop("Unexpected key merge during compaction.");
      compacted.emplace(key, std::move(entry.second));
    }
    joint_stats.swap(compacted);
  }

private:
  std::vector<int> dimensions() const {
    std::vector<int> out(views.size());
    for (std::size_t v = 0; v < views.size(); ++v) out[v] = views[v].p();
    return out;
  }
  void update_joint_sums(int observation,
                         GaussianConditionalLocationMixJointCluster& cluster,
                         double sign) {
    for (std::size_t v = 0; v < views.size(); ++v) {
      const RowMajorReal& y = views[v].Y();
      const double* row = y.row_ptr(observation);
      for (int j = 0; j < y.P; ++j) {
        cluster.sum_y[v][j] += sign * row[j];
        cluster.sum_y2[v][j] += sign * row[j] * row[j];
      }
    }
  }

  std::vector<GaussianConditionalLocationMixMarginalView> views;
  std::vector<arma::vec> hypers;
  std::vector<bool> candidate_ready;
  std::unordered_map<uint64_t, GaussianConditionalLocationMixJointCluster> joint_stats;
  GaussianConditionalLocationMixJointCluster joint_aux_new;
  bool has_joint_aux_new = false;
  GaussianConditionalLocationMixJointCluster pending_joint_new;
  uint64_t pending_joint_new_key = 0;
  bool has_pending_joint_new = false;
};
