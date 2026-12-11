#pragma once

#include <RcppArmadillo.h>

#include <algorithm>
#include <vector>

// Likelihood-free storage used by both sampler engines. Labels remain stable
// during a sweep: empty slots are recorded and reused before K_v grows.
class PartitionState {
private:
  const int V;
  const int N;

public:
  PartitionState(int views, int observations)
    : V(views), N(observations), C(views, observations), K_v(views, 0),
      n_marg(views), free_labels(views) {}

  arma::imat C;
  std::vector<int> K_v;
  std::vector<std::vector<int>> n_marg;
  std::vector<std::vector<int>> free_labels;
  int allocate_label(int v) {
    if (!free_labels[v].empty()) {
      const int k = free_labels[v].back();
      free_labels[v].pop_back();
      return k;
    }
    ++K_v[v];
    n_marg[v].push_back(0);
    return K_v[v];
  }

  void release_label(int v, int k) {
    if (k > 0 && k <= K_v[v]) free_labels[v].push_back(k);
  }

};
