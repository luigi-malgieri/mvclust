# mvclust

R implementation of DIRECT (Dirichlet Coupling for Multiview Clustering)
for the Gaussian analyses and prior simulations in the accompanying paper.

Install from the repository root with R and a C++17 toolchain.

~~~sh
Rscript -e 'install.packages(c("Rcpp", "RcppArmadillo"))'
R CMD INSTALL .
~~~

~~~r
library(mvclust)
x <- seq(-2, 2, length.out = 12)
views <- list(cbind(x, x^2), cbind(sin(x), cos(x)))
fit <- mv_collapsed(views, family = "gaussian_spherical",
                    prior_hyp_views = rep(list(c(0, 1, 2, 2)), 2),
                    rho = 1, burn = 5, update_pars = FALSE)
invisible(fit$run(20))
dim(fit$draws$C_chain)
~~~

See `?mvclust` for the collapsed sampler, conditional Gaussian
location-mixture sampler, and prior simulator.
