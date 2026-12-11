#pragma once

#include <RcppArmadillo.h>

#include "../common/utils/data_views.h"

#include <cmath>
#include <vector>

using namespace Rcpp;

static inline double log_student_t(double x, double mu, double scale2, double df) {
  const double z = (x - mu);
  const double term1 = R::lgammafn(0.5 * (df + 1.0)) - R::lgammafn(0.5 * df);
  const double term2 = -0.5 * (std::log(df) + std::log(M_PI)) - 0.5 * std::log(scale2);
  const double term3 = -0.5 * (df + 1.0) * std::log1p((z * z) / (df * scale2));
  return term1 + term2 + term3;
}

static inline double log_student_t_mv_isotropic(const double* x,
                                                const arma::vec& mu,
                                                double scale2,
                                                double df,
                                                int p) {
  double quad = 0.0;
  for (int j = 0; j < p; ++j) {
    const double d = x[j] - mu[j];
    quad += d * d;
  }
  const double term1 = R::lgammafn(0.5 * (df + (double)p)) - R::lgammafn(0.5 * df);
  const double term2 = -0.5 * (double)p * (std::log(df) + std::log(M_PI) + std::log(scale2));
  const double term3 = -0.5 * (df + (double)p) * std::log1p(quad / (df * scale2));
  return term1 + term2 + term3;
}

class GaussianNIGMarginalView {
public:
  GaussianNIGMarginalView(RowMajorReal yv_, double mu0_, double kappa0_, double alpha0_, double beta0_, bool spherical_ = false)
    : yv(std::move(yv_)), N(yv.N), P(yv.P),
      mu0(mu0_), kappa0(kappa0_), alpha0(alpha0_), beta0(beta0_),
      spherical(spherical_) {
    
    if (!(kappa0 > 0.0)) stop("kappa0 must be > 0");
    if (!(alpha0 > 0.0)) stop("alpha0 must be > 0");
    if (!(beta0 > 0.0))  stop("beta0 must be > 0");
  }

  const RowMajorReal& Y() const { return yv; }
  
  void ensure_K(int K) {
    if (K <= (int)sum_y.size()) return;
    
    const int old = (int)sum_y.size();
    sum_y.resize(K);
    sum_y2.resize(K);
    sum_s1.resize(K, 0.0);
    sum_s1_sq.resize(K, 0.0);
    sum_s2.resize(K, 0.0);
    
    for (int idx = old; idx < K; ++idx) {
      sum_y[idx].zeros(P);
      sum_y2[idx].zeros(P);
    }
  }
  
  void clear_cluster(int k1_based) {
    if (k1_based <= 0) return;
    ensure_K(k1_based);
    const int idx = k1_based - 1;
    sum_y[idx].zeros();
    sum_y2[idx].zeros();
    sum_s1[idx] = 0.0;
    sum_s1_sq[idx] = 0.0;
    sum_s2[idx] = 0.0;
  }
  
  void add_obs(int i, int k1_based) {
    if (k1_based <= 0) stop("add_obs on marginal with k=0.");
    ensure_K(k1_based);
    const int idx = k1_based - 1;
    
    const double* yi = yv.row_ptr(i);
    arma::vec& s1 = sum_y[idx];
    arma::vec& s2 = sum_y2[idx];
    double s1_add = 0.0;
    double s1_sq_add = 0.0;
    double s2_add = 0.0;
    
    for (int j = 0; j < P; ++j) {
      const double x = yi[j];
      s1[j] += x;
      if (!spherical) s2[j] += x * x;
      s1_add += x;
      s1_sq_add += s1[j] * s1[j] - (s1[j] - x) * (s1[j] - x);
      s2_add += x * x;
    }
    sum_s1[idx] += s1_add;
    sum_s1_sq[idx] += s1_sq_add;
    sum_s2[idx] += s2_add;
  }
  
  void remove_obs(int i, int k1_based) {
    if (k1_based <= 0) stop("remove_obs on marginal with k=0.");
    const int idx = k1_based - 1;
    
    const double* yi = yv.row_ptr(i);
    arma::vec& s1 = sum_y[idx];
    arma::vec& s2 = sum_y2[idx];
    double s1_rem = 0.0;
    double s1_sq_rem = 0.0;
    double s2_rem = 0.0;
    
    for (int j = 0; j < P; ++j) {
      const double x = yi[j];
      const double old_s1 = s1[j];
      s1[j] -= x;
      if (!spherical) s2[j] -= x * x;
      s1_rem += x;
      s1_sq_rem += old_s1 * old_s1 - s1[j] * s1[j];
      s2_rem += x * x;
    }
    sum_s1[idx] -= s1_rem;
    sum_s1_sq[idx] -= s1_sq_rem;
    sum_s2[idx] -= s2_rem;
  }
  
  double log_pred_existing(int i, int k1_based, int n_k) const {
    const int idx = k1_based - 1;
    const double* yi = yv.row_ptr(i);

    
    const arma::vec& S1 = sum_y[idx];
    const arma::vec& S2 = sum_y2[idx];
    
    const double k_n = kappa0 + (double)n_k;

    if (spherical) {
      const double a_n = alpha0 + 0.5 * (double)n_k * (double)P;
      const double A = kappa0 * mu0;
      const double q = (double)P * A * A + 2.0 * A * sum_s1[idx] + sum_s1_sq[idx];
      const double ss = sum_s2[idx];
      const double beta_n = beta0 + 0.5 * (ss + kappa0 * (double)P * mu0 * mu0 - q / k_n);
      const double df = 2.0 * a_n;
      const double scale2 = beta_n * (k_n + 1.0) / (a_n * k_n);
      const double inv_k_n = 1.0 / k_n;
      const double inv_k_n_sq = inv_k_n * inv_k_n;
      double x_norm2 = 0.0;
      double x_dot_t = 0.0;
      for (int j = 0; j < P; ++j) {
        const double x = yi[j];
        x_norm2 += x * x;
        x_dot_t += x * (A + S1[j]);
      }
      const double quad = x_norm2 - 2.0 * inv_k_n * x_dot_t + inv_k_n_sq * q;
      const double term1 = R::lgammafn(0.5 * (df + (double)P)) - R::lgammafn(0.5 * df);
      const double term2 = -0.5 * (double)P * (std::log(df) + std::log(M_PI) + std::log(scale2));
      const double term3 = -0.5 * (df + (double)P) * std::log1p(quad / (df * scale2));
      return term1 + term2 + term3;
    }

    const double a_n = alpha0 + 0.5 * (double)n_k;
    const double df = 2.0 * a_n;
    const double log_t_const =
      R::lgammafn(0.5 * (df + 1.0)) -
      R::lgammafn(0.5 * df) -
      0.5 * (std::log(df) + std::log(M_PI));
    
    double acc = 0.0;
    for (int j = 0; j < P; ++j) {
      const double s1 = S1[j];
      const double s2 = S2[j];
      
      const double mu_n = (kappa0 * mu0 + s1) / k_n;
      const double beta_n = beta0 + 0.5 * (s2 + kappa0 * mu0 * mu0 - k_n * mu_n * mu_n);
      
      const double scale2 = beta_n * (k_n + 1.0) / (a_n * k_n);
      const double z = yi[j] - mu_n;
      acc += log_t_const - 0.5 * std::log(scale2) -
        0.5 * (df + 1.0) * std::log1p((z * z) / (df * scale2));
    }
    return acc;
  }
  
  double log_pred_new(int i) const {
    const double* yi = yv.row_ptr(i);


    if (spherical) {
      const double k_n = kappa0;
      const double a_n = alpha0;
      const double df = 2.0 * a_n;
      const double scale2 = beta0 * (k_n + 1.0) / (a_n * k_n);
      double quad = 0.0;
      for (int j = 0; j < P; ++j) {
        const double d = yi[j] - mu0;
        quad += d * d;
      }
      const double term1 = R::lgammafn(0.5 * (df + (double)P)) - R::lgammafn(0.5 * df);
      const double term2 = -0.5 * (double)P * (std::log(df) + std::log(M_PI) + std::log(scale2));
      const double term3 = -0.5 * (df + (double)P) * std::log1p(quad / (df * scale2));
      return term1 + term2 + term3;
    }

    const double k_n = kappa0;
    const double a_n = alpha0;
    const double df = 2.0 * a_n;
    const double scale2 = beta0 * (k_n + 1.0) / (a_n * k_n);
    const double log_t_const =
      R::lgammafn(0.5 * (df + 1.0)) -
      R::lgammafn(0.5 * df) -
      0.5 * (std::log(df) + std::log(M_PI)) -
      0.5 * std::log(scale2);
    double acc = 0.0;
    for (int j = 0; j < P; ++j) {
      const double z = yi[j] - mu0;
      acc += log_t_const - 0.5 * (df + 1.0) * std::log1p((z * z) / (df * scale2));
    }
    return acc;
  }
  
  void erase_cluster_and_compact(int k1_based) {
    if (k1_based <= 0) stop("Cannot erase k=0 (marginal).");
    const int idx = k1_based - 1;
    sum_y.erase(sum_y.begin() + idx);
    sum_y2.erase(sum_y2.begin() + idx);
    sum_s1.erase(sum_s1.begin() + idx);
    sum_s1_sq.erase(sum_s1_sq.begin() + idx);
    sum_s2.erase(sum_s2.begin() + idx);
  }
  
private:
  RowMajorReal yv;
  const int N;
  const int P;
  
  double mu0, kappa0, alpha0, beta0;
  bool spherical;
  
  std::vector<arma::vec> sum_y;
  std::vector<arma::vec> sum_y2;
  std::vector<double> sum_s1;
  std::vector<double> sum_s1_sq;
  std::vector<double> sum_s2;
};

struct GaussianNIGJointCluster {
  int n = 0;
  std::vector<arma::vec> sum_y;
  std::vector<arma::vec> sum_y2;
  std::vector<double> sum_s1;
  std::vector<double> sum_s1_sq;
  std::vector<double> sum_s2;
  
  void init(int V, const std::vector<int>& p_views) {
    n = 0;
    sum_y.resize(V);
    sum_y2.resize(V);
    sum_s1.assign(V, 0.0);
    sum_s1_sq.assign(V, 0.0);
    sum_s2.assign(V, 0.0);
    for (int v = 0; v < V; ++v) {
      sum_y[v].zeros(p_views[v]);
      sum_y2[v].zeros(p_views[v]);
    }
  }
};

#include <utility>
#include <unordered_map>
#include <vector>

class GaussianNIGCollapsedLikelihood {
public:
  GaussianNIGCollapsedLikelihood(std::vector<RowMajorReal> data,
                                 const std::vector<arma::vec>& nig_hypers,
                                 bool spherical)
    : spherical_likelihood(spherical),
      nig_hypers(nig_hypers) {
    if (nig_hypers.size() != data.size()) {
      Rcpp::stop("Need one NIG prior per view.");
    }
    views.reserve(data.size());
    for (std::size_t v = 0; v < data.size(); ++v) {
      const arma::vec& hyp = nig_hypers[v];
      if (hyp.n_elem != 4) {
        Rcpp::stop("Each NIG prior must contain four hyperparameters.");
      }
      views.emplace_back(
        std::move(data[v]), hyp[0], hyp[1], hyp[2], hyp[3], spherical
      );
    }
  }

  int observations(int view) const { return views[view].Y().N; }
  int dimension(int view) const { return views[view].Y().P; }

  void ensure_cluster(int view, int label) {
    views[view].ensure_K(label);
  }

  void clear_cluster(int view, int label) {
    views[view].clear_cluster(label);
  }

  void erase_cluster_and_compact(int view, int label) {
    views[view].erase_cluster_and_compact(label);
  }

  void add_observation(int observation, int view, int label) {
    views[view].add_obs(observation, label);
  }

  void remove_observation(int observation, int view, int label) {
    views[view].remove_obs(observation, label);
  }

  double log_predictive_existing(
      int observation, int view, int label, int count) const {
    return views[view].log_pred_existing(observation, label, count);
  }

  double log_predictive_new(int observation, int view) const {
    return views[view].log_pred_new(observation);
  }

  const RowMajorReal& data(int view) const { return views[view].Y(); }

  void clear_joint_clusters() { joint_stats.clear(); }
  void reserve_joint_clusters(std::size_t size) { joint_stats.reserve(size); }
  bool has_joint_cluster(uint64_t key) const {
    return joint_stats.find(key) != joint_stats.end();
  }

  void create_joint_cluster(uint64_t key) {
    GaussianNIGJointCluster cluster;
    std::vector<int> dimensions(views.size());
    for (std::size_t v = 0; v < views.size(); ++v) dimensions[v] = views[v].Y().P;
    cluster.init((int)views.size(), dimensions);
    joint_stats.emplace(key, std::move(cluster));
  }

  void erase_joint_cluster(uint64_t key) { joint_stats.erase(key); }

  void add_joint_observation(int observation, uint64_t key) {
    auto it = joint_stats.find(key);
    if (it == joint_stats.end()) Rcpp::stop("joint stats missing on add.");
    GaussianNIGJointCluster& cluster = it->second;
    ++cluster.n;
    for (std::size_t v = 0; v < views.size(); ++v) {
      const RowMajorReal& data = views[v].Y();
      const double* row = data.row_ptr(observation);
      arma::vec& sum = cluster.sum_y[v];
      arma::vec& sum_sq = cluster.sum_y2[v];
      double scalar_sum = 0.0, scalar_sum_sq = 0.0, scalar_sq_sum = 0.0;
      for (int j = 0; j < data.P; ++j) {
        const double value = row[j];
        const double old_sum = sum[j];
        sum[j] += value;
        if (!spherical_likelihood) sum_sq[j] += value * value;
        scalar_sum += value;
        scalar_sum_sq += sum[j] * sum[j] - old_sum * old_sum;
        scalar_sq_sum += value * value;
      }
      cluster.sum_s1[v] += scalar_sum;
      cluster.sum_s1_sq[v] += scalar_sum_sq;
      cluster.sum_s2[v] += scalar_sq_sum;
    }
  }

  void remove_joint_observation(int observation, uint64_t key) {
    auto it = joint_stats.find(key);
    if (it == joint_stats.end()) Rcpp::stop("joint stats missing on remove.");
    GaussianNIGJointCluster& cluster = it->second;
    --cluster.n;
    for (std::size_t v = 0; v < views.size(); ++v) {
      const RowMajorReal& data = views[v].Y();
      const double* row = data.row_ptr(observation);
      arma::vec& sum = cluster.sum_y[v];
      arma::vec& sum_sq = cluster.sum_y2[v];
      double scalar_sum = 0.0, scalar_sum_sq = 0.0, scalar_sq_sum = 0.0;
      for (int j = 0; j < data.P; ++j) {
        const double value = row[j];
        const double old_sum = sum[j];
        sum[j] -= value;
        if (!spherical_likelihood) sum_sq[j] -= value * value;
        scalar_sum += value;
        scalar_sum_sq += old_sum * old_sum - sum[j] * sum[j];
        scalar_sq_sum += value * value;
      }
      cluster.sum_s1[v] -= scalar_sum;
      cluster.sum_s1_sq[v] -= scalar_sum_sq;
      cluster.sum_s2[v] -= scalar_sq_sum;
    }
  }

  double log_predictive_joint_new(int observation) const {
    double result = 0.0;
    for (std::size_t v = 0; v < views.size(); ++v) {
      result += log_predictive_new(observation, (int)v);
    }
    return result;
  }

  double log_predictive_joint_existing(int observation, uint64_t key) const {
    const auto it = joint_stats.find(key);
    if (it == joint_stats.end()) Rcpp::stop("joint stats missing in predictive.");
    const GaussianNIGJointCluster& cluster = it->second;
    if (spherical_likelihood) return log_predictive_joint_spherical(observation, cluster);
    return log_predictive_joint_diagonal(observation, cluster);
  }

  void compact_joint_labels(int view, int removed_label) {
    std::unordered_map<uint64_t, GaussianNIGJointCluster> compacted;
    compacted.reserve(joint_stats.size() * 2);
    for (auto& entry : joint_stats) {
      uint64_t key = entry.first;
      const int label = unpack_k(key, view);
      if (label == removed_label) continue;
      if (label > removed_label) key = set_k(key, view, label - 1);
      if (compacted.find(key) != compacted.end()) {
        Rcpp::stop("Unexpected key merge during compaction.");
      }
      compacted.emplace(key, std::move(entry.second));
    }
    joint_stats.swap(compacted);
  }

private:
  double log_predictive_joint_spherical(
      int observation, const GaussianNIGJointCluster& cluster) const {
    double result = 0.0;
    for (std::size_t v = 0; v < views.size(); ++v) {
      const RowMajorReal& data = views[v].Y();
      const double* row = data.row_ptr(observation);
      const arma::vec& sum = cluster.sum_y[v];
      const arma::vec& hyp = nig_hypers[v];
      const double kappa = hyp[1] + cluster.n;
      const double alpha = hyp[2] + 0.5 * cluster.n * data.P;
      const double prior_sum = hyp[1] * hyp[0];
      const double q = data.P * prior_sum * prior_sum +
        2.0 * prior_sum * cluster.sum_s1[v] + cluster.sum_s1_sq[v];
      const double beta = hyp[3] + 0.5 * (cluster.sum_s2[v] +
        hyp[1] * data.P * hyp[0] * hyp[0] - q / kappa);
      const double df = 2.0 * alpha;
      const double scale2 = beta * (kappa + 1.0) / (alpha * kappa);
      double norm2 = 0.0, dot = 0.0;
      for (int j = 0; j < data.P; ++j) {
        norm2 += row[j] * row[j];
        dot += row[j] * (prior_sum + sum[j]);
      }
      const double inv = 1.0 / kappa;
      const double quad = norm2 - 2.0 * inv * dot + inv * inv * q;
      result += R::lgammafn(0.5 * (df + data.P)) - R::lgammafn(0.5 * df)
        - 0.5 * data.P * (std::log(df) + std::log(M_PI) + std::log(scale2))
        - 0.5 * (df + data.P) * std::log1p(quad / (df * scale2));
    }
    return result;
  }

  double log_predictive_joint_diagonal(
      int observation, const GaussianNIGJointCluster& cluster) const {
    double result = 0.0;
    for (std::size_t v = 0; v < views.size(); ++v) {
      const RowMajorReal& data = views[v].Y();
      const double* row = data.row_ptr(observation);
      const arma::vec& hyp = nig_hypers[v];
      const double kappa = hyp[1] + cluster.n;
      const double alpha = hyp[2] + 0.5 * cluster.n;
      const double df = 2.0 * alpha;
      const double constant = R::lgammafn(0.5 * (df + 1.0)) -
        R::lgammafn(0.5 * df) - 0.5 * (std::log(df) + std::log(M_PI));
      for (int j = 0; j < data.P; ++j) {
        const double mean = (hyp[1] * hyp[0] + cluster.sum_y[v][j]) / kappa;
        const double beta = hyp[3] + 0.5 * (cluster.sum_y2[v][j] +
          hyp[1] * hyp[0] * hyp[0] - kappa * mean * mean);
        const double scale2 = beta * (kappa + 1.0) / (alpha * kappa);
        const double residual = row[j] - mean;
        result += constant - 0.5 * std::log(scale2) -
          0.5 * (df + 1.0) * std::log1p(residual * residual / (df * scale2));
      }
    }
    return result;
  }

  bool spherical_likelihood;
  std::vector<arma::vec> nig_hypers;
  std::vector<GaussianNIGMarginalView> views;
  std::unordered_map<uint64_t, GaussianNIGJointCluster> joint_stats;
};
