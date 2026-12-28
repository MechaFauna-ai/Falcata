.oob_params <- function(...) {
    return(utils::modifyList(
        list(
            objective = "regression"
            , learning_rate = 0.5
            , num_leaves = 7L
            , bagging_freq = 1L
            , bagging_fraction = 0.7
            , bagging_seed = 11L
            , oob_early_stopping_window = 5L
            , num_threads = .LGB_MAX_THREADS
            , verbose = .LGB_VERBOSITY
        )
        , list(...)
    ))
}

.oob_data <- function(n = 800L) {
    set.seed(708L)
    X <- matrix(rnorm(n * 4L), nrow = n)
    return(list(X = X, y = X[, 1L] + rnorm(n)))
}

test_that("oob_early_stopping_window ends lgb.train()", {
    d <- .oob_data()
    bst <- lgb.train(
        params = .oob_params()
        , data = lgb.Dataset(d$X, label = d$y)
        , nrounds = 300L
        , verbose = .LGB_VERBOSITY
    )
    stops <- bst$oob_stop_iterations()
    expect_type(stops, "integer")
    expect_length(stops, 1L)
    expect_gte(stops, 5L)
    expect_lt(stops, 300L)
    expect_identical(bst$current_iter(), stops)

    # the same trees as training that many rounds without the parameter
    plain <- lgb.train(
        params = .oob_params(oob_early_stopping_window = 0L)
        , data = lgb.Dataset(d$X, label = d$y)
        , nrounds = stops
        , verbose = .LGB_VERBOSITY
    )
    expect_length(plain$oob_stop_iterations(), 0L)
    expect_identical(plain$current_iter(), stops)
    expect_identical(predict(bst, d$X), predict(plain, d$X))
})

test_that("oob_early_stopping_window ends lgb.train() when no split is left", {
    d <- .oob_data()
    rounds <- 0L
    count_rounds <- function(env) {
        rounds <<- rounds + 1L
    }
    bst <- lgb.train(
        params = .oob_params()
        , data = lgb.Dataset(d$X, label = rep(3.0, nrow(d$X)))
        , nrounds = 300L
        , verbose = .LGB_VERBOSITY
        , callbacks = list(count_rounds)
    )
    expect_identical(rounds, 5L)
    expect_identical(bst$oob_stop_iterations(), 1L)
    expect_equal(predict(bst, d$X), rep(3.0, nrow(d$X)), tolerance = .LGB_NUMERIC_TOLERANCE)
})

test_that("oob_early_stopping_window ends lgb.cv() once every fold has stopped", {
    d <- .oob_data()
    cv <- lgb.cv(
        params = .oob_params(metric = "l2")
        , data = lgb.Dataset(d$X, label = d$y)
        , nrounds = 300L
        , nfold = 3L
        , verbose = .LGB_VERBOSITY
    )
    stops <- vapply(cv$boosters, function(fd) fd$booster$oob_stop_iterations(), integer(1L))
    expect_true(all(stops > 0L))
    expect_lt(max(stops), 300L)
    expect_length(cv$record_evals$valid$l2$eval, max(stops))
})
