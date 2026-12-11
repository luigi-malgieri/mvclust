#pragma once

#include <RcppArmadillo.h>

#include <cstddef>
#include <vector>

struct RowMajorReal {
  int N = 0;
  int P = 0;
  std::vector<double> data; // N*P
  
  RowMajorReal() = default;
  
  explicit RowMajorReal(const arma::mat& y) {
    N = (int)y.n_rows;
    P = (int)y.n_cols;
    data.resize((std::size_t)N * (std::size_t)P);
    
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < P; ++j) {
        data[(std::size_t)i * (std::size_t)P + (std::size_t)j] = y((arma::uword)i, (arma::uword)j);
      }
    }
  }
  
  inline const double* row_ptr(int i) const {
    return &data[(std::size_t)i * (std::size_t)P];
  }
};
