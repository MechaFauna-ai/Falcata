#' @name falcata.xgbtrain
#' @title Drop-in Falcata replacement for scDblFinder's internal .xgbtrain()
#' @description Mirrors \code{scDblFinder:::.xgbtrain} using Falcata's \code{lgb.cv} and
#'   \code{lgb.train} (CPU, CUDA, or Metal), matching objective (\code{binary}), early stopping on
#'   cross-validated \code{binary_logloss}, and probability prediction outputs in \code{[0, 1]}.
#' @param d2 Numeric feature matrix (or data.frame) of neighborhood/doublet features.
#' @param ctype Factor or integer/logical vector of doublet labels (\code{0}/\code{1} or 2-level factor).
#' @param nrounds Number of boosting rounds: if \code{<= 1}, selects rounds via \code{nfold}-fold
#'   CV (0 = minimum CV loss; \code{(0, 1]} = \code{nrounds}-SE rule matching \code{scDblFinder}).
#' @param max_depth Maximum tree depth (default \code{6}).
#' @param nfold Number of cross-validation folds when \code{nrounds <= 1} (default \code{5}).
#' @param eta Learning rate (default \code{1}, matching \code{scDblFinder}'s \code{.xgbtrain}).
#' @param tree_method Ignored compatibility argument from \code{xgboost}.
#' @param subsample Row subsampling fraction (default \code{0.75}).
#' @param nthreads Number of threads (default \code{1}).
#' @param metric Evaluation metric: \code{"logloss"} (default) or \code{"auc"}.
#' @param device Execution backend: \code{"cpu"} (default), \code{"cuda"}, or \code{"metal"}.
#' @param ... Additional ignored compatibility arguments.
#' @return A fitted \code{lgb.Booster} object whose \code{predict(fit, as.matrix(preds))}
#'   returns predicted doublet probabilities in \code{[0, 1]}.
#' @export
falcata.xgbtrain <- function(
  d2,
  ctype,
  nrounds = NULL,
  max_depth = 6L,
  nfold = 5L,
  eta = 1.0,
  tree_method = "exact",
  subsample = 0.75,
  nthreads = 1L,
  metric = "logloss",
  device = "cpu",
  ...
) {
  if (is.factor(ctype)) {
    y <- as.numeric(as.integer(ctype) - 1L)
  } else if (is.logical(ctype)) {
    y <- as.numeric(ctype)
  } else {
    y <- as.numeric(ctype)
  }
  if (is.null(nrounds)) nrounds <- 0L
  if (!is.numeric(nrounds) || nrounds < 0.0) {
    stop("If given, `nrounds` must be a non-negative number!")
  }

  x_mat <- as.matrix(d2)
  storage.mode(x_mat) <- "double"
  flc_metric <- if (identical(tolower(metric), "logloss")) "binary_logloss" else tolower(metric)
  max_leaves <- min(63L, as.integer(2L ^ min(as.integer(max_depth), 6L)))

  params <- list(
    objective = "binary",
    metric = flc_metric,
    max_depth = as.integer(max_depth),
    num_leaves = max_leaves,
    learning_rate = as.numeric(eta),
    bagging_fraction = as.numeric(subsample),
    bagging_freq = if (as.numeric(subsample) < 1.0) 1L else 0L,
    min_data_in_leaf = 5L,
    num_threads = as.integer(nthreads),
    device_type = device,
    verbose = -1L
  )

  dtrain <- lgb.Dataset(data = x_mat, label = y)

  eff_rounds <- as.integer(nrounds)
  if (nrounds <= 1.0) {
    cv_res <- lgb.cv(
      params = params,
      data = dtrain,
      nrounds = 200L,
      nfold = as.integer(nfold),
      early_stopping_rounds = 2L,
      verbose = -1L
    )
    vals <- unlist(cv_res$record_evals$valid[[flc_metric]]$eval)
    stds <- unlist(cv_res$record_evals$valid[[flc_metric]]$eval_err)
    best <- which.min(vals)
    if (nrounds == 0.0) {
      eff_rounds <- as.integer(best)
    } else {
      thresh <- vals[best] + as.numeric(nrounds) * stds[best]
      eff_rounds <- as.integer(min(which(vals <= thresh)))
    }
  }
  if (is.na(eff_rounds) || eff_rounds < 1L) eff_rounds <- 1L

  lgb.train(
    params = params,
    data = dtrain,
    nrounds = eff_rounds,
    verbose = -1L
  )
}

#' @name falcata.use_in_scDblFinder
#' @title Swap scDblFinder's internal xgboost engine with Falcata
#' @description Patches \code{scDblFinder:::.xgbtrain} in the loaded \code{scDblFinder}
#'   namespace to route gradient boosting through \code{\link{falcata.xgbtrain}}.
#' @param device Execution backend: \code{"cpu"}, \code{"cuda"}, or \code{"metal"}.
#' @return Invisibly returns the original \code{scDblFinder:::.xgbtrain} function so
#'   callers can restore it if desired.
#' @export
falcata.use_in_scDblFinder <- function(device = "cpu") {
  if (!requireNamespace("scDblFinder", quietly = TRUE)) {
    stop("Package 'scDblFinder' must be installed to swap its boosting engine.")
  }
  ns <- asNamespace("scDblFinder")
  orig <- get(".xgbtrain", envir = ns)
  wrapper <- function(d2, ctype, nrounds = NULL, max_depth = 6L, nfold = 5L, eta = 1.0,
                      tree_method = "exact", subsample = 0.75, nthreads = 1L,
                      metric = "logloss", ...) {
    falcata.xgbtrain(
      d2 = d2, ctype = ctype, nrounds = nrounds, max_depth = max_depth,
      nfold = nfold, eta = eta, tree_method = tree_method, subsample = subsample,
      nthreads = nthreads, metric = metric, device = device, ...
    )
  }
  utils::assignInNamespace(".xgbtrain", wrapper, ns = "scDblFinder")
  invisible(orig)
}
