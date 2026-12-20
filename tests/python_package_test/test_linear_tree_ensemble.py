# coding: utf-8
"""Tests for native C++ FLC_EnsembleTrainFoldMembers and linear_tree=True DiverseEnsemble families (#902)."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.ensemble import train_fold_members

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def test_linear_tree_ensemble_cpu_and_compress():
    """Native C++ FLC_EnsembleTrainFoldMembers trains linear_tree families on CPU with compress() & pickle parity."""
    rng = np.random.default_rng(9024)
    n = 900
    X = rng.standard_normal((n, 6)).astype(np.float32)
    y = (
        3.5 * X[:, 0] - 2.2 * X[:, 1] + 1.4 * X[:, 2] + 0.35 * X[:, 0] * (X[:, 3] > 0) + 0.15 * rng.standard_normal(n)
    ).astype(np.float32)
    X_tr, X_te, y_tr, y_te = X[:700], X[700:], y[:700], y[700:]

    ens_off = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=60,
        early_stopping_rounds=15,
        include_linear_trees=False,
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_tr)
    ens_on = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=60,
        early_stopping_rounds=15,
        include_linear_trees=True,
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_tr)

    assert any(sp.name == "gbdt_linear_d4" for sp in ens_on.specs_)
    p_off = ens_off.predict(X_te)
    p_on = ens_on.predict(X_te)
    rmse_off = float(np.sqrt(np.mean((p_off - y_te) ** 2)))
    rmse_on = float(np.sqrt(np.mean((p_on - y_te) ** 2)))
    assert rmse_on < rmse_off

    ens_on.compress("auto", X_sample=X_tr)
    np.testing.assert_allclose(ens_on.predict(X_te), p_on, rtol=1e-4, atol=1e-4)
    rt = pickle.loads(pickle.dumps(ens_on))
    np.testing.assert_allclose(rt.predict(X_te), p_on, rtol=1e-4, atol=1e-4)

    # Incompatible base_params (zero_as_missing=True) safely skips auto-linear trees.
    ens_zam = flc.DiverseEnsemble(
        task="regression",
        preset="standard",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_linear_trees="auto",
        base_params={"zero_as_missing": True, "num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X_tr[:250], y_tr[:250])
    assert not any(sp.name.startswith("gbdt_linear") for sp in ens_zam.specs_)

    # Wrapper ABI bounds checks reject short fold_ids and mismatched mask shapes.
    ds_chk = flc.Dataset(X_tr[:60], label=y_tr[:60], params={"linear_tree": True}, free_raw_data=False).construct()
    with pytest.raises(ValueError, match="fold_ids length"):
        train_fold_members(
            train_set=ds_chk,
            base_params={"objective": "regression", "linear_tree": True, "device_type": "cpu"},
            member_overrides=[{}],
            member_fold_ids=[0],
            member_max_iterations=[5],
            member_early_stopping_rounds=[5],
            member_oof_groups=[0],
            num_oof_groups=1,
            fold_ids=np.zeros(5, dtype=np.uint8),
            num_boost_round=5,
            early_stopping_rounds=5,
        )
    with pytest.raises(ValueError, match="member_feature_masks shape"):
        train_fold_members(
            train_set=ds_chk,
            base_params={"objective": "regression", "linear_tree": True, "device_type": "cpu"},
            member_overrides=[{}],
            member_fold_ids=[0],
            member_max_iterations=[5],
            member_early_stopping_rounds=[5],
            member_oof_groups=[0],
            num_oof_groups=1,
            fold_ids=(np.arange(60) % 2).astype(np.uint8),
            num_boost_round=5,
            early_stopping_rounds=5,
            member_feature_masks=np.ones((1, 2), dtype=np.uint8),
        )


@cuda_only
def test_linear_tree_ensemble_cuda_binary_and_regression():
    """Native C++ FLC_EnsembleTrainFoldMembers trains linear_tree families on CUDA GPU cleanly."""
    rng = np.random.default_rng(9025)
    n = 1000
    X = rng.standard_normal((n, 6)).astype(np.float32)
    z = 2.5 * X[:, 0] - 1.8 * X[:, 1] + 0.9 * X[:, 2]
    y_bin = (z + 0.4 * rng.standard_normal(n) > 0.0).astype(np.float32)
    y_reg = (z + 0.15 * rng.standard_normal(n)).astype(np.float32)

    for task, y in (("regression", y_reg), ("binary", y_bin)):
        ens = flc.DiverseEnsemble(
            task=task,
            preset="fast",
            nfold=3,
            num_boost_round=60,
            early_stopping_rounds=15,
            include_linear_trees=True,
            device_type="cuda",
            seed=42,
        ).fit(X[:800], y[:800])
        p = ens.predict(X[800:])
        assert p.shape == (200,)
        assert np.all(np.isfinite(p))
