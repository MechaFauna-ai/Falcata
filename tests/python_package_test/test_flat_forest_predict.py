import re

import numpy as np
from scipy import sparse

import falcata as flc


def _as_two_target_vector_model(model: str) -> str:
    output = []
    for line in model.splitlines():
        if line.startswith("num_class="):
            output.append("num_class=2")
        elif line.startswith("objective="):
            output.append("objective=multi_regression num_class:2")
        elif line.startswith("leaf_value="):
            values = [
                float(value) for value in line.removeprefix("leaf_value=").split()
            ]
            widened = [item for value in values for item in (value, -1.5 * value)]
            output.append("leaf_value_dim=2")
            output.append("leaf_value=" + " ".join(map(repr, widened)))
        else:
            output.append(line)
    rebuilt = "\n".join(output) + "\n"
    tree_start = rebuilt.index("Tree=0\n")
    tree_end = rebuilt.index("end of trees\n", tree_start)
    payload = rebuilt[tree_start:tree_end]
    starts = [m.start() for m in re.finditer(r"(?m)^Tree=\d+\n", payload)]
    boundaries = starts[1:] + [len(payload)]
    sizes = [end - start for start, end in zip(starts, boundaries)]
    return re.sub(
        r"(?m)^tree_sizes=.*$",
        "tree_sizes=" + " ".join(map(str, sizes)),
        rebuilt,
        count=1,
    )


def _inject_edge_values(X, cat_cols):
    X = X.copy()
    edge_vals = [
        np.nan,
        -0.0,
        0.0,
        1e-36,
        -1e-36,
        -0.5,
        -1.0,
        -10.0,
        np.inf,
        -np.inf,
        1e300,
        2147483647.5,
        63.9,
        64.0,
        299.0,
        350.0,
    ]
    for idx, val in enumerate(edge_vals):
        if idx < X.shape[0]:
            X[idx, idx % X.shape[1]] = val
            if cat_cols:
                X[idx, cat_cols[idx % len(cat_cols)]] = val
    return X


def _assert_bit_exact(bst, X_full, check_early_stop=True):
    X_csr = sparse.csr_matrix(X_full)
    kwargs_list = [
        {"device": "cpu"},
        {"device": "cpu", "raw_score": True},
        {"device": "cpu", "pred_leaf": True},
        {"device": "cpu", "start_iteration": 2, "num_iteration": 7},
    ]
    if check_early_stop:
        kwargs_list.append(
            {
                "device": "cpu",
                "pred_early_stop": True,
                "pred_early_stop_freq": 3,
                "pred_early_stop_margin": 0.5,
            }
        )
    for kwargs in kwargs_list:
        ref = bst.predict(X_csr, **kwargs)
        np.testing.assert_array_equal(bst.predict(X_full, **kwargs), ref)
        np.testing.assert_array_equal(
            bst.predict(np.asfortranarray(X_full), **kwargs), ref
        )
        for n in (1, 7):
            np.testing.assert_array_equal(bst.predict(X_full[:n], **kwargs), ref[:n])


def test_flat_forest_categorical_and_linear_parity():
    rng = np.random.default_rng(2026)

    # 1. Low-cardinality (<=32, 33..64) + high-cardinality (>64, >256) categorical features,
    #    both zero_as_missing=False and zero_as_missing=True, binary & multiclass (K=3, K=5)
    n_train, n_test, n_feat = 1200, 1000, 16
    cat_cols = [0, 1, 2, 3]
    cards = [12, 48, 96, 280]
    X_tr = rng.standard_normal((n_train, n_feat)).astype(np.float64)
    X_te = rng.standard_normal((n_test, n_feat)).astype(np.float64)
    signal = 0.5 * X_tr[:, 4] - 0.3 * X_tr[:, 5]
    for col, card in zip(cat_cols, cards):
        X_tr[:, col] = rng.integers(0, card, size=n_train)
        X_te[:, col] = rng.integers(0, card, size=n_test)
        w = rng.standard_normal(card)
        signal += 0.4 * w[X_tr[:, col].astype(np.int64)]
    X_te = _inject_edge_values(X_te, cat_cols)
    y_bin = (signal > np.median(signal)).astype(np.int32)
    y_mc3 = rng.integers(0, 3, size=n_train).astype(np.int32)
    y_mc5 = rng.integers(0, 5, size=n_train).astype(np.int32)

    for params, y, check_es in [
        (
            {
                "objective": "binary",
                "num_leaves": 31,
                "max_bin_by_feature": [512] * 4 + [255] * (n_feat - 4),
                "min_data_per_group": 5,
                "device_type": "cpu",
                "num_threads": 2,
                "seed": 11,
                "verbose": -1,
            },
            y_bin,
            True,
        ),
        (
            {
                "objective": "binary",
                "num_leaves": 31,
                "zero_as_missing": True,
                "max_bin_by_feature": [512] * 4 + [255] * (n_feat - 4),
                "min_data_per_group": 5,
                "device_type": "cpu",
                "num_threads": 2,
                "seed": 12,
                "verbose": -1,
            },
            y_bin,
            True,
        ),
        (
            {
                "objective": "multiclass",
                "num_class": 3,
                "num_leaves": 23,
                "max_bin_by_feature": [512] * 4 + [255] * (n_feat - 4),
                "min_data_per_group": 5,
                "device_type": "cpu",
                "num_threads": 2,
                "seed": 13,
                "verbose": -1,
            },
            y_mc3,
            True,
        ),
        (
            {
                "objective": "multiclass",
                "num_class": 5,
                "num_leaves": 23,
                "max_bin_by_feature": [512] * 4 + [255] * (n_feat - 4),
                "min_data_per_group": 5,
                "device_type": "cpu",
                "num_threads": 2,
                "seed": 14,
                "verbose": -1,
            },
            y_mc5,
            True,
        ),
        # 2. Mixed numerical + categorical + linear_tree=True, and pure numerical linear_tree=True
        (
            {
                "objective": "regression",
                "linear_tree": True,
                "num_leaves": 15,
                "max_bin_by_feature": [512] * 4 + [255] * (n_feat - 4),
                "min_data_per_group": 5,
                "device_type": "cpu",
                "num_threads": 2,
                "seed": 15,
                "verbose": -1,
            },
            signal,
            False,
        ),
        (
            {
                "objective": "regression",
                "linear_tree": True,
                "num_leaves": 15,
                "device_type": "cpu",
                "num_threads": 2,
                "seed": 16,
                "verbose": -1,
            },
            signal,
            False,
        ),
    ]:
        use_cat = cat_cols if params["seed"] != 16 else []
        bst = flc.train(
            params,
            flc.Dataset(X_tr, y, categorical_feature=use_cat),
            num_boost_round=13,
        )
        _assert_bit_exact(bst, X_te, check_early_stop=check_es)
        # Also test a purely float-finite batch to exercise the block_float_finite fast path
        _assert_bit_exact(bst, X_te[32:96], check_early_stop=check_es)

    # 3. Wide-feature (>128 cols) categorical & linear models to exercise the 4-tree lockstep path
    X_wide_tr = rng.standard_normal((400, 140)).astype(np.float64)
    X_wide_te = rng.standard_normal((32, 140)).astype(np.float64)
    X_wide_tr[:, 0] = rng.integers(0, 24, size=400)
    X_wide_tr[:, 1] = rng.integers(0, 120, size=400)
    X_wide_te[:, 0] = rng.integers(0, 24, size=32)
    X_wide_te[:, 1] = rng.integers(0, 120, size=32)
    X_wide_te = _inject_edge_values(X_wide_te, [0, 1])
    y_wide = (X_wide_tr[:, 2] + 0.3 * (X_wide_tr[:, 0] % 3) > 0).astype(np.int32)
    bst_wide_cat = flc.train(
        {
            "objective": "binary",
            "num_leaves": 15,
            "min_data_per_group": 5,
            "device_type": "cpu",
            "num_threads": 2,
            "seed": 17,
            "verbose": -1,
        },
        flc.Dataset(X_wide_tr, y_wide, categorical_feature=[0, 1]),
        num_boost_round=12,
    )
    _assert_bit_exact(bst_wide_cat, X_wide_te, check_early_stop=True)

    bst_wide_lin = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "num_leaves": 15,
            "device_type": "cpu",
            "num_threads": 2,
            "seed": 18,
            "verbose": -1,
        },
        flc.Dataset(X_wide_tr, X_wide_tr[:, 2] * 2.0 - X_wide_tr[:, 3]),
        num_boost_round=12,
    )
    _assert_bit_exact(bst_wide_lin, X_wide_te, check_early_stop=False)

    # 4. Vector-leaf (multi-target) categorical & zero_as_missing models (both narrow 4-row and wide 4-tree paths)
    for zero_as_missing in (False, True):
        bst_cat_scalar = flc.train(
            {
                "objective": "regression",
                "num_leaves": 23,
                "zero_as_missing": zero_as_missing,
                "max_bin_by_feature": [512] * 4 + [255] * (n_feat - 4),
                "min_data_per_group": 5,
                "device_type": "cpu",
                "num_threads": 2,
                "seed": 19 if not zero_as_missing else 20,
                "verbose": -1,
            },
            flc.Dataset(X_tr, signal, categorical_feature=cat_cols),
            num_boost_round=12,
        )
        bst_cat_vec = flc.Booster(
            model_str=_as_two_target_vector_model(bst_cat_scalar.model_to_string())
        )
        _assert_bit_exact(bst_cat_vec, X_te[:128], check_early_stop=False)

    bst_wide_cat_vec = flc.Booster(
        model_str=_as_two_target_vector_model(bst_wide_cat.model_to_string())
    )
    _assert_bit_exact(bst_wide_cat_vec, X_wide_te, check_early_stop=False)
