#' @name falcata.ranger
#' @title Drop-in ranger-compatible Random Forests backed by Falcata (CPU & CUDA)
#' @description Trains a regression, classification, probability, or quantile regression
#'   random forest using argument names matching \code{ranger::ranger()}.
#' @param formula Optional formula describing the model to fit.
#' @param data Optional \code{data.frame} or matrix containing predictors and response.
#' @param num.trees Number of trees (default \code{500L}).
#' @param mtry Number of variables to possibly split at in each node (default \code{NULL},
#'   meaning \code{floor(sqrt(p))}).
#' @param importance Variable importance mode: \code{"none"}, \code{"impurity"},
#'   \code{"impurity_corrected"}, or \code{"permutation"}.
#' @param min.node.size Minimal node size to split at (default \code{NULL}: 5 for regression,
#'   1 for classification, 10 for probability).
#' @param max.depth Maximal tree depth (\code{NULL} or 0 for unlimited).
#' @param replace Sample with replacement (default \code{TRUE}).
#' @param sample.fraction Fraction of observations to sample (scalar or per-class vector).
#' @param case.weights Optional non-negative observation sampling weights.
#' @param class.weights Optional class weights for classification / probability forests.
#' @param splitrule Splitting rule: \code{"variance"}, \code{"gini"}, \code{"extratrees"},
#'   \code{"hellinger"}, \code{"maxstat"}, \code{"beta"}, \code{"poisson"}, or
#'   \code{"geurts"} (extra-trees as published and as in scikit-learn).
#' @param num.random.splits Number of random splits for \code{splitrule = "extratrees"}.
#' @param alpha Significance threshold for \code{splitrule = "maxstat"}.
#' @param minprop Lower quantile of covariate distribution for \code{splitrule = "maxstat"}.
#' @param split.select.weights Optional per-feature sampling probabilities (numeric vector or
#'   matrix of shape \code{[num.trees, p]}).
#' @param always.split.variables Optional feature indices (1-based) or column names always
#'   considered for splitting.
#' @param respect.unordered.factors Handling of unordered factors: \code{"ignore"} or \code{"order"}.
#' @param scale.permutation.importance Scale permutation importance by standard error.
#' @param local.importance Compute local (per-sample) permutation importance.
#' @param probability Grow a probability forest (default \code{FALSE}).
#' @param classification Force classification mode even for numeric response.
#' @param quantreg Grow a quantile regression forest (default \code{FALSE}).
#' @param keep.inbag Keep inbag observation counts per tree (required for \code{se}).
#' @param holdout Hold-out mode using \code{case.weights == 0} as out-of-bag set.
#' @param num.threads Number of CPU threads (\code{NULL} or 0 uses all available cores).
#' @param seed Random seed (default \code{42L}).
#' @param dependent.variable.name Name of response column in \code{data}.
#' @param x Optional predictor matrix or \code{data.frame} (alternative to \code{formula}/\code{data}).
#' @param y Optional response vector (used with \code{x}).
#' @param device Execution device: \code{"auto"}, \code{"cpu"}, or \code{"cuda"}.
#' @return An object of class \code{"falcata.ranger"}.
#' @export
falcata.ranger <- function(
  formula = NULL,
  data = NULL,
  num.trees = 500L,
  mtry = NULL,
  importance = "none",
  min.node.size = NULL,
  max.depth = NULL,
  replace = TRUE,
  sample.fraction = if (replace) 1.0 else 0.632,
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
) {
  if (!is.null(formula) && !is.null(data)) {
    mf <- stats::model.frame(formula = formula, data = data, na.action = stats::na.pass)
    y_raw <- stats::model.response(mf)
    x_df <- mf[, -1L, drop = FALSE]
  } else if (!is.null(dependent.variable.name) && !is.null(data)) {
    y_raw <- data[[dependent.variable.name]]
    x_df <- data[, setdiff(colnames(data), dependent.variable.name), drop = FALSE]
  } else if (!is.null(x) && !is.null(y)) {
    x_df <- x
    y_raw <- y
  } else {
    stop("falcata.ranger: provide (formula, data), (data, dependent.variable.name), or (x, y).")
  }

  col_names <- colnames(x_df)
  if (is.data.frame(x_df)) {
    is_cat <- as.integer(vapply(x_df, function(col) is.factor(col) && !is.ordered(col), logical(1L)))
    x_cols <- lapply(x_df, function(col) {
      if (is.factor(col)) as.numeric(col) - 1.0 else as.numeric(col)
    })
    x_mat <- matrix(unlist(x_cols, use.names = FALSE), nrow = nrow(x_df), ncol = ncol(x_df))
    colnames(x_mat) <- col_names
  } else {
    x_mat <- as.matrix(x_df)
    storage.mode(x_mat) <- "double"
    is_cat <- integer(ncol(x_mat))
  }

  is_cls <- isTRUE(probability) || isTRUE(classification) || is.factor(y_raw) || is.character(y_raw)
  class_levels <- NULL
  if (is_cls) {
    y_fac <- as.factor(y_raw)
    class_levels <- levels(y_fac)
    y_num <- as.numeric(y_fac) - 1.0
    num_classes <- length(class_levels)
    task_code <- if (isTRUE(probability)) 2L else 1L
    sr <- if (is.null(splitrule)) "gini" else splitrule
    mns <- if (is.null(min.node.size)) (if (isTRUE(probability)) 10L else 1L) else as.integer(min.node.size)
  } else {
    y_num <- as.numeric(y_raw)
    num_classes <- 1L
    task_code <- 0L
    sr <- if (is.null(splitrule)) "variance" else splitrule
    mns <- if (is.null(min.node.size)) 5L else as.integer(min.node.size)
  }

  sr_map <- c(variance = 0L, gini = 1L, extratrees = 2L, hellinger = 3L, maxstat = 4L, beta = 5L,
              poisson = 6L, geurts = 7L)
  imp_map <- c(none = 0L, impurity = 1L, impurity_corrected = 2L, permutation = 3L)
  fac_map <- c(ignore = 0L, order = 1L)
  dev_map <- c(auto = 0L, cpu = 1L, cuda = 2L, gpu = 2L)

  sr_code <- unname(sr_map[[tolower(sr)]])
  imp_code <- unname(imp_map[[tolower(importance)]])
  fac_code <- unname(fac_map[[tolower(respect.unordered.factors)]])
  dev_code <- unname(dev_map[[tolower(device)]])

  eff_mtry <- if (is.null(mtry)) 0L else as.integer(mtry)
  eff_depth <- if (is.null(max.depth)) 0L else as.integer(max.depth)
  eff_threads <- if (is.null(num.threads)) 0L else as.integer(num.threads)

  pcsf <- NULL
  scalar_sf <- 1.0
  if (length(sample.fraction) > 1L) {
    pcsf <- as.numeric(sample.fraction)
    scalar_sf <- mean(pcsf)
  } else {
    scalar_sf <- as.numeric(sample.fraction)
  }

  ssw_per_tree <- 0L
  ssw_vec <- NULL
  if (!is.null(split.select.weights)) {
    if (identical(class(split.select.weights), "list")) {
      ssw_vec <- as.numeric(do.call(c, split.select.weights))
      ssw_per_tree <- 1L
    } else if (is.matrix(split.select.weights)) {
      ssw_vec <- as.numeric(t(split.select.weights))
      ssw_per_tree <- 1L
    } else {
      ssw_vec <- as.numeric(split.select.weights)
    }
  }

  asv_idx <- NULL
  if (!is.null(always.split.variables)) {
    if (is.character(always.split.variables)) {
      asv_idx <- as.integer(match(always.split.variables, col_names) - 1L)
    } else {
      asv_idx <- as.integer(always.split.variables) - 1L
    }
  }

  int_params <- as.integer(c(
    num_classes, task_code, sr_code, as.integer(num.trees), eff_mtry, mns, eff_depth, 254L,
    as.integer(isTRUE(replace)), as.integer(num.random.splits), imp_code,
    as.integer(isTRUE(scale.permutation.importance)), as.integer(isTRUE(local.importance)),
    as.integer(isTRUE(quantreg)), as.integer(isTRUE(keep.inbag)), as.integer(isTRUE(holdout)),
    fac_code, as.integer(seed), eff_threads, dev_code, 0L, ssw_per_tree
  ))
  dbl_params <- as.numeric(c(scalar_sf, alpha, minprop))

  cw_arg <- if (is.null(case.weights)) NULL else as.numeric(case.weights)
  clw_arg <- if (is.null(class.weights)) NULL else as.numeric(class.weights)
  cat_arg <- if (any(is_cat != 0L)) is_cat else NULL

  fit <- .Call(
    FLC_RangerForestFit_R,
    x_mat, y_num, int_params, dbl_params,
    cw_arg, clw_arg, pcsf, ssw_vec, asv_idx, cat_arg
  )
  if (!is.null(col_names)) {
    names(fit$variable.importance) <- col_names
    names(fit$variable.importance.normalized) <- col_names
  }
  fit$num.trees <- as.integer(num.trees)
  fit$num.independent.variables <- ncol(x_mat)
  fit$treetype <- if (task_code == 0L) {
    "Regression"
  } else if (task_code == 2L) {
    "Probability estimation"
  } else {
    "Classification"
  }
  fit$class.levels <- class_levels
  fit$feature.names <- col_names
  class(fit) <- "falcata.ranger"
  return(fit)
}

#' @name predict.falcata.ranger
#' @title Predict from a fitted falcata.ranger model
#' @description Predict responses, class probabilities, standard errors (\code{jack}/\code{infjack}),
#'   terminal node IDs, or conditional quantiles.
#' @param object A fitted \code{falcata.ranger} object.
#' @param data New predictor \code{data.frame} or numeric matrix.
#' @param type Prediction type: \code{"response"}, \code{"se"}, \code{"terminalNodes"}, or \code{"quantiles"}.
#' @param se.method Standard error method when \code{type = "se"}: \code{"infjack"} or \code{"jack"}.
#' @param quantiles Numeric vector of quantiles in \code{[0, 1]} when \code{type = "quantiles"}.
#' @param num.threads Number of CPU threads (\code{NULL} or 0 uses all cores).
#' @param ... Unused.
#' @return A list containing \code{predictions} (and \code{se} when \code{type = "se"}).
#' @export
predict.falcata.ranger <- function(
  object,
  data,
  type = "response",
  se.method = "infjack",
  quantiles = c(0.1, 0.5, 0.9),
  num.threads = NULL,
  ...
) {
  if (is.data.frame(data)) {
    if (!is.null(object$feature.names) && all(object$feature.names %in% colnames(data))) {
      data <- data[, object$feature.names, drop = FALSE]
    }
    x_cols <- lapply(data, function(col) {
      if (is.factor(col)) as.numeric(col) - 1.0 else as.numeric(col)
    })
    x_mat <- matrix(unlist(x_cols, use.names = FALSE), nrow = nrow(data), ncol = ncol(data))
  } else {
    x_mat <- as.matrix(data)
    storage.mode(x_mat) <- "double"
  }
  nt <- if (is.null(num.threads)) 0L else as.integer(num.threads)

  if (identical(type, "terminalNodes")) {
    nodes <- .Call(FLC_RangerForestPredictTerminalNodes_R, object$handle, x_mat, nt)
    return(list(predictions = nodes))
  }
  if (identical(type, "quantiles")) {
    q_mat <- .Call(FLC_RangerForestPredictQuantiles_R, object$handle, x_mat, as.numeric(quantiles), nt)
    colnames(q_mat) <- paste0("quantile= ", quantiles)
    return(list(predictions = q_mat))
  }
  se_code <- if (identical(type, "se")) {
    if (identical(tolower(se.method), "jack")) 1L else 2L
  } else {
    0L
  }
  out <- .Call(FLC_RangerForestPredict_R, object$handle, x_mat, se_code, nt)
  if (!is.null(object$class.levels) && is.matrix(out$predictions)) {
    colnames(out$predictions) <- object$class.levels
    if (identical(object$treetype, "Classification") && identical(type, "response")) {
      idx <- max.col(out$predictions, ties.method = "first")
      out$predictions <- factor(object$class.levels[idx], levels = object$class.levels)
    }
  }
  return(out)
}

#' @name falcata.treeInfo
#' @title Extract tree structure from a falcata.ranger model
#' @description Mirrors \code{ranger::treeInfo()} returning a \code{data.frame} of nodes.
#' @param object A fitted \code{falcata.ranger} object.
#' @param tree 1-based tree index (default \code{1L}).
#' @return A \code{data.frame} describing the tree nodes.
#' @export
falcata.treeInfo <- function(object, tree = 1L) {
  raw <- .Call(FLC_RangerForestGetTreeInfo_R, object$handle, as.integer(tree) - 1L)
  lc <- raw$leftChild
  rc <- raw$rightChild
  sv <- raw$splitvarID
  sval <- raw$splitval
  is_term <- lc < 0L
  lc[is_term] <- NA_integer_
  rc[rc < 0L] <- NA_integer_
  sv[sv < 0L] <- NA_integer_
  sval[is_term] <- NA_real_
  df <- data.frame(
    nodeID = seq_along(raw$leftChild) - 1L,
    leftChild = lc,
    rightChild = rc,
    splitvarID = sv,
    splitval = sval,
    terminal = is_term,
    leafCount = raw$leafCount
  )
  if (!is.null(object$feature.names)) {
    sname <- rep(NA_character_, length(sv))
    non_na <- !is.na(sv)
    sname[non_na] <- object$feature.names[sv[non_na] + 1L]
    df$splitvarName <- sname
  }
  return(df)
}
