\name{falcata.ranger}
\alias{falcata.ranger}
\alias{predict.falcata.ranger}
\alias{falcata.treeInfo}
\title{Drop-in ranger-compatible Random Forests backed by Falcata (CPU and CUDA)}
\usage{
falcata.ranger(
  formula = NULL,
  data = NULL,
  num.trees = 500L,
  mtry = NULL,
  importance = "none",
  min.node.size = NULL,
  max.depth = NULL,
  replace = TRUE,
  sample.fraction = ifelse(replace, 1, 0.632),
  case.weights = NULL,
  class.weights = NULL,
  splitrule = NULL,
  num.random.splits = 1L,
  alpha = 0.5,
  minprop = 0.1,
  split.select.weights = NULL,
  always.split.variables = NULL,
  respect.unordered.factors = "ignore",
  scale.permutation.importance = FALSE,
  local.importance = FALSE,
  probability = FALSE,
  classification = NULL,
  quantreg = FALSE,
  keep.inbag = FALSE,
  holdout = FALSE,
  num.threads = NULL,
  seed = 42L,
  dependent.variable.name = NULL,
  x = NULL,
  y = NULL,
  device = "auto"
)

\method{predict}{falcata.ranger}(
  object,
  data,
  type = "response",
  se.method = "infjack",
  quantiles = c(0.1, 0.5, 0.9),
  num.threads = NULL,
  ...
)

falcata.treeInfo(object, tree = 1L)
}
\arguments{
\item{formula}{Optional formula describing the model to fit.}
\item{data}{A \code{data.frame} or numeric matrix.}
\item{num.trees}{Number of trees (default \code{500L}).}
\item{mtry}{Number of variables to possibly split at in each node.}
\item{importance}{Variable importance mode: \code{"none"}, \code{"impurity"}, \code{"impurity_corrected"}, or \code{"permutation"}.}
\item{min.node.size}{Minimal node size to split at.}
\item{max.depth}{Maximal tree depth (\code{NULL} or 0 for unlimited).}
\item{replace}{Sample with replacement.}
\item{sample.fraction}{Fraction of observations to sample (scalar or per-class vector).}
\item{case.weights}{Optional non-negative observation sampling weights.}
\item{class.weights}{Optional class weights for classification / probability forests.}
\item{splitrule}{Splitting rule: \code{"variance"}, \code{"gini"}, \code{"extratrees"}, \code{"hellinger"}, \code{"maxstat"}, \code{"beta"}, or \code{"poisson"}.}
\item{num.random.splits}{Number of random splits for \code{splitrule = "extratrees"}.}
\item{alpha}{Significance threshold for \code{splitrule = "maxstat"}.}
\item{minprop}{Lower quantile of covariate distribution for \code{splitrule = "maxstat"}.}
\item{split.select.weights}{Optional per-feature sampling weights (vector or per-tree matrix/list).}
\item{always.split.variables}{Optional feature indices (1-based) or column names always considered.}
\item{respect.unordered.factors}{Handling of unordered factors: \code{"ignore"} or \code{"order"}.}
\item{scale.permutation.importance}{Scale permutation importance by standard error.}
\item{local.importance}{Compute local (per-sample) permutation importance.}
\item{probability}{Grow a probability forest.}
\item{classification}{Force classification mode.}
\item{quantreg}{Grow a quantile regression forest.}
\item{keep.inbag}{Keep inbag observation counts per tree.}
\item{holdout}{Hold-out mode using \code{case.weights == 0} as out-of-bag set.}
\item{num.threads}{Number of CPU threads.}
\item{seed}{Random seed.}
\item{dependent.variable.name}{Name of response column in \code{data}.}
\item{x}{Optional predictor matrix or \code{data.frame}.}
\item{y}{Optional response vector.}
\item{device}{Execution device: \code{"auto"}, \code{"cpu"}, or \code{"cuda"}.}
\item{object}{A fitted \code{falcata.ranger} object.}
\item{type}{Prediction type: \code{"response"}, \code{"se"}, \code{"terminalNodes"}, or \code{"quantiles"}.}
\item{se.method}{Standard error method: \code{"infjack"} or \code{"jack"}.}
\item{quantiles}{Quantile levels in \code{[0, 1]} for \code{type = "quantiles"}.}
\item{tree}{1-based tree index.}
\item{...}{Unused.}
}
\value{
\code{falcata.ranger} returns a fitted \code{"falcata.ranger"} object; \code{predict.falcata.ranger} returns a list with \code{predictions} (and optional \code{se}); \code{falcata.treeInfo} returns a \code{data.frame} of tree nodes.
}
\description{
Drop-in \code{ranger}-compatible Random Forests with probability forests, extra-trees, quantile regression, AIR importance, seven split rules, ordered unordered factors, and jackknife/infinitesimal jackknife standard errors.
}
