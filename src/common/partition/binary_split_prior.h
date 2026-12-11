#pragma once

#include <RcppArmadillo.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#include "partition_model.h"

namespace binary_split {

struct VectorHash {
  std::size_t operator()(const std::vector<int>& x) const noexcept {
    std::size_t h = 1469598103934665603ULL;
    for (int value : x) {
      h ^= static_cast<std::size_t>(value) + 0x9e3779b9U;
      h *= 1099511628211ULL;
    }
    return h;
  }
};

struct Block {
  std::vector<int> views;
  std::unordered_map<std::vector<int>, int, VectorHash> counts;
};

struct Split {
  int left;
  int right;
  double beta_weight;
};

// Sparse leave-one-out counts for every block needed by the full joint term
// and by every unordered, non-trivial binary split.  Split enumeration fixes
// view zero on the left, so {I,I^c} is represented exactly once.
class Prior {
public:
  explicit Prior(int views) : V(views) {
    if (V <= 0) Rcpp::stop("binary-split prior needs at least one view.");
    std::vector<int> full(V);
    for (int v = 0; v < V; ++v) full[v] = v;
    full_block = block_index(full);
    if (V > 1) enumerate_splits(1, std::vector<int>{0}, std::vector<int>());
    harmonic = 0.0;
    for (int j = 1; j < V; ++j) harmonic += 1.0 / static_cast<double>(j);
  }

  void rebuild(const arma::imat& C) {
    for (Block& block : blocks) block.counts.clear();
    for (arma::uword i = 0; i < C.n_cols; ++i) add(C, static_cast<int>(i));
  }

  void remove(const arma::imat& C, int i) { change(C, i, -1); }
  void add(const arma::imat& C, int i) { change(C, i, 1); }

  double mass(const std::vector<int>& labels,
              const std::vector<std::vector<int>>& n_marg,
              double theta, double rho, int sample_size) const {
    if (static_cast<int>(labels.size()) != V) Rcpp::stop("binary-split label length mismatch.");
    const double polya_denominator = static_cast<double>(sample_size - 1) + theta;
    if (!(polya_denominator > 0.0)) Rcpp::stop("invalid Polya denominator.");
    const double n_minus_one = static_cast<double>(sample_size - 1);
    const partition_model::Weights weights =
      partition_model::binary_split_weights(n_minus_one, rho, harmonic);
    double out = weights.joint * block_mass(full_block, labels, n_marg, theta, polya_denominator);
    for (const Split& split : splits) {
      const double q_split = weights.split_coefficient * split.beta_weight;
      out += q_split * block_mass(split.left, labels, n_marg, theta, polya_denominator)
               * block_mass(split.right, labels, n_marg, theta, polya_denominator);
    }
    return out;
  }

  // Candidate-specific tables. Each block is evaluated once per distinct
  // projection of the Cartesian candidate set, rather than once per tuple.
  class Prepared {
  public:
    Prepared(const Prior& prior, const std::vector<std::vector<int>>& choices,
             const std::vector<std::vector<int>>& n_marg,
             double theta, double rho, int sample_size)
      : owner(prior) {
      if (static_cast<int>(choices.size()) != owner.V)
        Rcpp::stop("binary-split candidate length mismatch.");
      std::size_t total = 1;
      for (const auto& view : choices) {
        if (view.empty() ||
            total > static_cast<std::size_t>(std::numeric_limits<int>::max()) / view.size())
          Rcpp::stop("Too many joint label candidates.");
        total *= view.size();
      }
      const double den = static_cast<double>(sample_size - 1) + theta;
      if (!(den > 0.0)) Rcpp::stop("invalid Polya denominator.");
      const auto weights = partition_model::binary_split_weights(
        static_cast<double>(sample_size - 1), rho, owner.harmonic);
      joint_weight = weights.joint;
      split_weights.reserve(owner.splits.size());
      for (const Split& split : owner.splits)
        split_weights.push_back(weights.split_coefficient * split.beta_weight);
      tables.reserve(owner.blocks.size());
      for (std::size_t b = 0; b < owner.blocks.size(); ++b) {
        const Block& block = owner.blocks[b];
        Table table;
        table.strides.resize(block.views.size());
        std::size_t size = 1;
        for (std::size_t j = 0; j < block.views.size(); ++j) {
          table.strides[j] = size;
          size *= choices[block.views[j]].size();
        }
        table.masses.resize(size);
        std::vector<int> labels(owner.V, 0);
        for (std::size_t index = 0; index < size; ++index) {
          std::size_t rest = index;
          for (int v : block.views) {
            const std::size_t digit = rest % choices[v].size();
            rest /= choices[v].size();
            labels[v] = choices[v][digit];
          }
          table.masses[index] = owner.block_mass(static_cast<int>(b), labels,
                                                  n_marg, theta, den);
        }
        tables.push_back(std::move(table));
      }
    }

    double mass(const std::vector<std::size_t>& digits) const {
      double out = joint_weight * block(owner.full_block, digits);
      for (std::size_t j = 0; j < owner.splits.size(); ++j) {
        const Split& split = owner.splits[j];
        out += split_weights[j] * block(split.left, digits)
             * block(split.right, digits);
      }
      return out;
    }

  private:
    struct Table {
      std::vector<std::size_t> strides;
      std::vector<double> masses;
    };
    const Prior& owner;
    double joint_weight;
    std::vector<double> split_weights;
    std::vector<Table> tables;

    double block(int id, const std::vector<std::size_t>& digits) const {
      const Block& descriptor = owner.blocks[id];
      const Table& table = tables[id];
      std::size_t index = 0;
      for (std::size_t j = 0; j < descriptor.views.size(); ++j)
        index += digits[descriptor.views[j]] * table.strides[j];
      return table.masses[index];
    }
  };

  // Exact latent-component draw. Each Polya block is summed only over its
  // occupied tuples and the all-NEW tuple; no Cartesian candidate tensor.
  class Factorized {
  public:
    Factorized(const Prior& prior, const std::vector<std::vector<int>>& choices,
               const std::vector<std::vector<double>>& log_likelihood,
               const std::vector<std::vector<int>>& n_marg,
               double theta, double rho, int sample_size)
      : owner(prior) {
      if (static_cast<int>(choices.size()) != owner.V ||
          log_likelihood.size() != choices.size() ||
          n_marg.size() != choices.size())
        Rcpp::stop("factorized candidate length mismatch.");
      const double den = static_cast<double>(sample_size - 1) + theta;
      if (!(den > 0.0) || !(theta > 0.0))
        Rcpp::stop("invalid factorized Polya parameters.");
      std::vector<std::vector<double>> tilt(owner.V);
      for (int v = 0; v < owner.V; ++v) {
        if (choices[v].size() != log_likelihood[v].size() ||
            n_marg[v].empty()) Rcpp::stop("factorized candidate mismatch.");
        tilt[v].assign(n_marg[v].size(), -std::numeric_limits<double>::infinity());
        for (std::size_t j = 0; j < choices[v].size(); ++j) {
          const int k = choices[v][j];
          if (k < 0 || k >= static_cast<int>(tilt[v].size()))
            Rcpp::stop("factorized candidate outside marginal counts.");
          tilt[v][k] = log_likelihood[v][j];
        }
      }
      const double log_den = std::log(den);
      distributions.resize(owner.blocks.size());
      for (std::size_t id = 0; id < owner.blocks.size(); ++id) {
        const Block& block = owner.blocks[id];
        auto& dist = distributions[id];
        dist.keys.reserve(block.counts.size() + 1);
        dist.log_weights.reserve(block.counts.size() + 1);
        for (const auto& entry : block.counts) {
          double log_weight = std::log(static_cast<double>(entry.second)) - log_den;
          bool candidate = true;
          for (std::size_t j = 0; j < block.views.size(); ++j) {
            const int v = block.views[j], k = entry.first[j];
            if (k < 0 || k >= static_cast<int>(tilt[v].size()) ||
                !std::isfinite(tilt[v][k])) { candidate = false; break; }
            log_weight += tilt[v][k];
          }
          if (candidate) {
            dist.keys.push_back(&entry.first);
            dist.log_weights.push_back(log_weight);
          }
        }
        double log_new = std::log(theta) - log_den;
        for (int v : block.views) log_new += tilt[v][0];
        dist.keys.push_back(nullptr);
        dist.log_weights.push_back(log_new);
        dist.log_z = log_sum(dist.log_weights);
      }
      const auto weights = partition_model::binary_split_weights(
        static_cast<double>(sample_size - 1), rho, owner.harmonic);
      component_log_weights.reserve(owner.splits.size() + 1);
      component_log_weights.push_back(
        weighted_log(weights.joint, distributions[owner.full_block].log_z));
      for (const Split& split : owner.splits) {
        const double q = weights.split_coefficient * split.beta_weight;
        component_log_weights.push_back(weighted_log(
          q, distributions[split.left].log_z + distributions[split.right].log_z));
      }
      log_z = log_sum(component_log_weights);
      if (!std::isfinite(log_z))
        Rcpp::stop("Factorized joint weights have no finite normalizing constant.");
    }

    std::vector<int> sample(std::mt19937_64& rng) const {
      std::vector<int> labels(owner.V, 0);
      const std::size_t component = draw(component_log_weights, log_z, rng);
      if (component == 0) {
        draw_block(owner.full_block, labels, rng);
      } else {
        const Split& split = owner.splits[component - 1];
        draw_block(split.left, labels, rng);
        draw_block(split.right, labels, rng);
      }
      return labels;
    }

    double log_normalizer() const { return log_z; }
    const std::vector<double>& log_component_weights() const {
      return component_log_weights;
    }
    std::vector<double> log_block_normalizers() const {
      std::vector<double> out;
      out.reserve(distributions.size());
      for (const auto& dist : distributions) out.push_back(dist.log_z);
      return out;
    }

  private:
    struct Distribution {
      std::vector<const std::vector<int>*> keys;
      std::vector<double> log_weights;
      double log_z = -std::numeric_limits<double>::infinity();
    };
    const Prior& owner;
    std::vector<Distribution> distributions;
    std::vector<double> component_log_weights;
    double log_z;

    static double log_sum(const std::vector<double>& values) {
      double largest = -std::numeric_limits<double>::infinity();
      for (double value : values) largest = std::max(largest, value);
      if (!std::isfinite(largest)) return largest;
      double sum = 0.0;
      for (double value : values) sum += std::exp(value - largest);
      return largest + std::log(sum);
    }

    static double weighted_log(double weight, double log_value) {
      return weight > 0.0 ? std::log(weight) + log_value
                          : -std::numeric_limits<double>::infinity();
    }

    static std::size_t draw(const std::vector<double>& log_weights,
                            double log_total, std::mt19937_64& rng) {
      std::uniform_real_distribution<double> uniform(0.0, 1.0);
      const double u = uniform(rng);
      double cdf = 0.0;
      std::size_t last_finite = 0;
      for (std::size_t j = 0; j < log_weights.size(); ++j) {
        if (!std::isfinite(log_weights[j])) continue;
        last_finite = j;
        cdf += std::exp(log_weights[j] - log_total);
        if (u <= cdf) return j;
      }
      return last_finite;
    }

    void draw_block(int id, std::vector<int>& labels, std::mt19937_64& rng) const {
      const Distribution& dist = distributions[id];
      const Block& block = owner.blocks[id];
      const auto* key = dist.keys[draw(dist.log_weights, dist.log_z, rng)];
      for (std::size_t j = 0; j < block.views.size(); ++j)
        labels[block.views[j]] = key ? (*key)[j] : 0;
    }
  };

  double harmonic_weight() const { return harmonic; }
  std::size_t split_count() const { return splits.size(); }

private:
  int V;
  int full_block = -1;
  double harmonic = 0.0;
  std::vector<Block> blocks;
  std::vector<Split> splits;

  static double beta_integer(int a, int b) {
    return std::exp(std::lgamma(static_cast<double>(a))
                    + std::lgamma(static_cast<double>(b))
                    - std::lgamma(static_cast<double>(a + b)));
  }

  int block_index(std::vector<int> views) {
    std::sort(views.begin(), views.end());
    for (std::size_t j = 0; j < blocks.size(); ++j) {
      if (blocks[j].views == views) return static_cast<int>(j);
    }
    blocks.push_back(Block{std::move(views), {}});
    return static_cast<int>(blocks.size() - 1);
  }

  void enumerate_splits(int v, std::vector<int> left, std::vector<int> right) {
    if (v == V) {
      if (right.empty()) return;
      const int a = static_cast<int>(left.size());
      const int b = static_cast<int>(right.size());
      splits.push_back(Split{block_index(std::move(left)), block_index(std::move(right)),
                             beta_integer(a, b)});
      return;
    }
    std::vector<int> left_next = left;
    left_next.push_back(v);
    enumerate_splits(v + 1, std::move(left_next), right);
    right.push_back(v);
    enumerate_splits(v + 1, std::move(left), std::move(right));
  }

  std::vector<int> key(const Block& block, const arma::imat& C, int i) const {
    std::vector<int> out;
    out.reserve(block.views.size());
    for (int v : block.views) out.push_back(C(v, i));
    return out;
  }

  std::vector<int> key(const Block& block, const std::vector<int>& labels) const {
    std::vector<int> out;
    out.reserve(block.views.size());
    for (int v : block.views) out.push_back(labels[v]);
    return out;
  }

  void change(const arma::imat& C, int i, int delta) {
    for (Block& block : blocks) {
      const std::vector<int> tuple = key(block, C, i);
      auto it = block.counts.find(tuple);
      if (delta < 0) {
        if (it == block.counts.end() || it->second <= 0) Rcpp::stop("missing binary-split block count.");
        if (--it->second == 0) block.counts.erase(it);
      } else if (it == block.counts.end()) {
        block.counts.emplace(tuple, 1);
      } else {
        ++it->second;
      }
    }
  }

  double block_mass(int block_id, const std::vector<int>& labels,
                    const std::vector<std::vector<int>>& n_marg,
                    double theta, double den) const {
    const Block& block = blocks[block_id];
    bool entirely_new = true;
    for (int v : block.views) {
      const int k = labels[v];
      if (k > 0 && k < static_cast<int>(n_marg[v].size()) && n_marg[v][k] > 0) {
        entirely_new = false;
        break;
      }
    }
    if (entirely_new) return theta / den;
    const auto it = block.counts.find(key(block, labels));
    return (it == block.counts.end()) ? 0.0 : static_cast<double>(it->second) / den;
  }
};

}  // namespace binary_split
