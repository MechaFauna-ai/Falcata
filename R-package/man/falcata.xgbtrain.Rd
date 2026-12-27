\name{falcata.xgbtrain}
\alias{falcata.xgbtrain}
\alias{falcata.use_in_scDblFinder}
\title{Drop-in Falcata engine replacement for scDblFinder}
\usage{
falcata.xgbtrain(
  d2,
  ctype,
  nrounds = NULL,
  max_depth = 6L,
  nfold = 5L,
  eta = 1,
  tree_method = "exact",
  subsample = 0.75,
  nthreads = 1L,
  metric = "logloss",
  device = "cpu",
  ...
)

falcata.use_in_scDblFinder(device = "cpu")
}
\arguments{
\item{d2}{Numeric feature matrix or \code{data.frame} of doublet features.}
\item{ctype}{Factor, logical, or integer vector of doublet labels.}
\item{nrounds}{Number of boosting rounds (\code{<= 1} selects rounds via \code{nfold}-fold CV).}
\item{max_depth}{Maximum tree depth.}
\item{nfold}{Number of CV folds when \code{nrounds <= 1}.}
\item{eta}{Learning rate.}
\item{tree_method}{Ignored compatibility argument from \code{xgboost}.}
\item{subsample}{Row subsampling fraction.}
\item{nthreads}{Number of CPU threads.}
\item{metric}{Evaluation metric (\code{"logloss"} or \code{"auc"}).}
\item{device}{Execution backend: \code{"cpu"} or \code{"cuda"}.}
\item{...}{Additional ignored compatibility arguments.}
}
\value{
\code{falcata.xgbtrain} returns a fitted \code{lgb.Booster} object; \code{falcata.use_in_scDblFinder} invisibly returns the original \code{scDblFinder:::.xgbtrain} function.
}
\description{
Replaces \code{scDblFinder:::.xgbtrain} with Falcata's native gradient boosting engine (\code{lgb.cv} + \code{lgb.train}) on CPU or CUDA.
}
