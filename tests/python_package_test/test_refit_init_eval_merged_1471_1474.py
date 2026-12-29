"""Regression tests for refit, init_model=<RF>, eval/add_valid after refit, and merged ensemble refit.

Covers:
- #1471: CLI task=refit respects boosting=rf (and GBDT refuses to refit an RF model)
- #1472: train(boosting=gbdt|dart, init_model=<RF>) and CLI input_model=<RF> average the forest's trees
- #1473: eval, add_valid, and ResetTrainingData of a refitted Booster score all refitted trees
- #1474: refit of merged boosted and mixed ensembles ([gbdt, gbdt], [gbdt, rf], [dart, gbdt], DiverseEnsemble)
         handles large label means, weights, intercepts, and text/FALB round-trips
"""

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import falcata as flc
from falcata import DiverseEnsemble, ModelSpec
from falcata.basic import _LIB, _c_int_array, _safe_call

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="needs CUDA")),
]
FOREST = {"boosting": "rf", "bagging_fraction": 0.6, "bagging_freq": 1, "feature_fraction": 0.8}


def _cli_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "falcata",
        repo_root / "build" / "falcata",
        repo_root / "build-cuda" / "falcata",
        repo_root / "build-cpu" / "falcata",
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    pytest.skip("falcata CLI binary not built")


def _make_reg_data(seed=0, n=600, p=5, mean=5.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = X[:, 0] * X[:, 1] + np.sin(2.0 * X[:, 2]) + 0.3 * rng.normal(size=n) + mean
    return X, y


def _params(objective="regression", device="cpu", **extra):
    p = {"objective": objective, "num_leaves": 15, "verbosity": -1, "device_type": device, "num_threads": 2}
    p.update(extra)
    return p


# ---------------------------------------------------------------------------
# Issue #1471: CLI task=refit on random forests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_rate", [0.0, 0.5, 0.9, 1.0])
def test_cli_task_refit_random_forest_matches_python(tmp_path, device, decay_rate):
    cli = _cli_path()
    X, y = _make_reg_data(seed=0, n=600, p=4, mean=5.0)
    csv_path = tmp_path / "train.csv"
    np.savetxt(csv_path, np.c_[y, X], delimiter=",", fmt="%.17g")

    rf_txt = tmp_path / "rf.txt"
    rf_falb = tmp_path / "rf.falb"
    forest = flc.train(_params("regression", device, **FOREST), flc.Dataset(X, y), 10)
    forest.save_model(str(rf_txt))
    forest.save_model(str(rf_falb), format="falb")

    py_pred = flc.Booster(model_file=str(rf_txt)).refit(X, y, decay_rate=decay_rate).predict(X)
    for fmt, in_path in (("text", rf_txt), ("falb", rf_falb)):
        out_path = tmp_path / f"refit_{fmt}.txt"
        subprocess.run(
            [
                str(cli),
                "task=refit",
                "boosting=rf",
                "bagging_fraction=0.6",
                "bagging_freq=1",
                "feature_fraction=0.8",
                "num_leaves=15",
                "objective=regression",
                f"data={csv_path}",
                f"input_model={in_path}",
                f"output_model={out_path}",
                f"output_result={tmp_path / f'pred_{fmt}.txt'}",
                f"refit_decay_rate={decay_rate}",
                f"device_type={device}",
                "num_threads=2",
                "verbosity=-1",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cli_pred = flc.Booster(model_file=str(out_path)).predict(X)
        np.testing.assert_allclose(cli_pred, py_pred, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_cli_task_refit_merged_random_forest_and_gbdt_guard(tmp_path, device):
    cli = _cli_path()
    X, y = _make_reg_data(seed=1, n=500, p=4, mean=10.0)
    csv_path = tmp_path / "train.csv"
    np.savetxt(csv_path, np.c_[y, X], delimiter=",", fmt="%.17g")

    rf1 = flc.train(_params("regression", device, seed=1, **FOREST), flc.Dataset(X, y), 6)
    rf2 = flc.train(_params("regression", device, seed=2, **FOREST), flc.Dataset(X, y), 6)
    merged = flc.merge_boosters([rf1, rf2], weights=[0.3, 0.7], intercept=0.5)
    rf_path = tmp_path / "rf1.txt"
    merged_path = tmp_path / "merged_rf.txt"
    rf1.save_model(str(rf_path))
    merged.save_model(str(merged_path))

    # CLI task=refit with boosting=rf works on a merged random forest too.
    out_merged = tmp_path / "out_merged.txt"
    subprocess.run(
        [
            str(cli),
            "task=refit",
            "boosting=rf",
            "bagging_fraction=0.6",
            "bagging_freq=1",
            "feature_fraction=0.8",
            "num_leaves=15",
            "objective=regression",
            f"data={csv_path}",
            f"input_model={merged_path}",
            f"output_model={out_merged}",
            f"output_result={tmp_path / 'pred_merged.txt'}",
            "refit_decay_rate=0.5",
            f"device_type={device}",
            "num_threads=2",
            "verbosity=-1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    py_pred = flc.Booster(model_file=str(merged_path)).refit(X, y, decay_rate=0.5).predict(X)
    cli_pred = flc.Booster(model_file=str(out_merged)).predict(X)
    np.testing.assert_allclose(cli_pred, py_pred, rtol=1e-6, atol=1e-6)

    # CLI task=refit with default boosting=gbdt on an RF model must fail loudly instead of silently corrupting it.
    bad = subprocess.run(
        [
            str(cli),
            "task=refit",
            "boosting=gbdt",
            "objective=regression",
            f"data={csv_path}",
            f"input_model={rf_path}",
            f"output_model={tmp_path / 'bad.txt'}",
            f"output_result={tmp_path / 'pred_bad.txt'}",
            "refit_decay_rate=0.9",
            f"device_type={device}",
            "num_threads=2",
            "verbosity=-1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "boosting=rf" in (bad.stdout + bad.stderr)


# ---------------------------------------------------------------------------
# Issue #1472: init_model=<random forest> with boosting=gbdt / dart / CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["gbdt", "dart"])
@pytest.mark.parametrize("rf_rounds", [1, 5, 10])
def test_train_init_model_rf_matches_merged_rf(tmp_path, device, boosting, rf_rounds):
    X, y = _make_reg_data(seed=0, n=600, p=4, mean=5.0)
    X_val, y_val = _make_reg_data(seed=9, n=200, p=4, mean=5.0)
    rf_params = _params("regression", device, **FOREST)
    boost_extra = {"cuda_plan": "auto,nonquant_deterministic:on"} if device == "cuda" else {}
    boost_params = _params("regression", device, boosting=boosting, metric="l2", **boost_extra)

    forest = flc.train(rf_params, flc.Dataset(X, y), rf_rounds)
    merged = flc.merge_boosters([forest], weights=[1.0])

    # Test Booster in memory, saved text model, and saved FALB model.
    rf_txt = tmp_path / "rf.txt"
    rf_falb = tmp_path / "rf.falb"
    forest.save_model(str(rf_txt))
    forest.save_model(str(rf_falb), format="falb")

    evals_ref: dict = {}
    tr_ref = flc.Dataset(X, y)
    val_ref = flc.Dataset(X_val, y_val, reference=tr_ref)
    m_ref = flc.train(
        boost_params,
        tr_ref,
        15,
        valid_sets=[val_ref],
        valid_names=["v"],
        init_model=merged,
        callbacks=[flc.record_evaluation(evals_ref)],
    )
    p_ref = m_ref.predict(X_val)

    for init in (forest, str(rf_txt), str(rf_falb)):
        evals: dict = {}
        tr = flc.Dataset(X, y)
        val = flc.Dataset(X_val, y_val, reference=tr)
        model = flc.train(
            boost_params,
            tr,
            15,
            valid_sets=[val],
            valid_names=["v"],
            init_model=init,
            callbacks=[flc.record_evaluation(evals)],
        )
        np.testing.assert_allclose(model.predict(X_val), p_ref, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            model.predict(X_val, num_iteration=rf_rounds), forest.predict(X_val), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(evals["v"]["l2"], evals_ref["v"]["l2"], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["binary", "poisson", "multiclassova"])
def test_train_init_model_rf_other_objectives(device, objective):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(500, 4))
    sig = X[:, 0] - 0.5 * X[:, 1] + 0.2 * rng.normal(size=500)
    extra = {}
    if objective == "binary":
        y = (sig > 0).astype(float)
    elif objective == "poisson":
        y = np.exp(0.3 * sig + 2.0)
    else:
        y = np.digitize(sig, [-0.4, 0.4])
        extra["num_class"] = 3

    forest = flc.train(_params(objective, device, **FOREST, **extra), flc.Dataset(X, y), 8)
    merged = flc.merge_boosters([forest], weights=[1.0])
    det = {"cuda_plan": "auto,nonquant_deterministic:on"} if device == "cuda" else {}
    m_rf = flc.train(_params(objective, device, **extra, **det), flc.Dataset(X, y), 10, init_model=forest)
    m_mg = flc.train(_params(objective, device, **extra, **det), flc.Dataset(X, y), 10, init_model=merged)
    np.testing.assert_allclose(m_rf.predict(X), m_mg.predict(X), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(m_rf.predict(X, num_iteration=8), forest.predict(X), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("device", DEVICES)
def test_cli_train_input_model_rf_with_gbdt_and_rf(tmp_path, device):
    cli = _cli_path()
    X, y = _make_reg_data(seed=2, n=500, p=4, mean=5.0)
    csv_path = tmp_path / "train.csv"
    np.savetxt(csv_path, np.c_[y, X], delimiter=",", fmt="%.17g")

    rf_path = tmp_path / "rf.txt"
    forest = flc.train(_params("regression", device, **FOREST), flc.Dataset(X, y), 10)
    forest.save_model(str(rf_path))

    # CLI task=train boosting=gbdt input_model=rf.txt averages the RF and boosts on top.
    out_gbdt = tmp_path / "gbdt_from_rf.txt"
    subprocess.run(
        [
            str(cli),
            "task=train",
            "boosting=gbdt",
            "objective=regression",
            "num_leaves=15",
            "num_iterations=15",
            f"data={csv_path}",
            f"input_model={rf_path}",
            f"output_model={out_gbdt}",
            f"device_type={device}",
            "num_threads=2",
            "verbosity=-1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_gbdt = flc.Booster(model_file=str(out_gbdt))
    py_ref = flc.train(
        _params("regression", device),
        flc.Dataset(X, y),
        15,
        init_model=flc.merge_boosters([forest], weights=[1.0]),
    )
    np.testing.assert_allclose(cli_gbdt.predict(X, num_iteration=10), forest.predict(X), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cli_gbdt.predict(X), py_ref.predict(X), rtol=1e-5, atol=1e-5)

    # CLI task=train boosting=rf input_model=rf.txt must STILL continue as an averaging RF.
    out_rf = tmp_path / "rf_cont.txt"
    subprocess.run(
        [
            str(cli),
            "task=train",
            "boosting=rf",
            "bagging_fraction=0.6",
            "bagging_freq=1",
            "feature_fraction=0.8",
            "objective=regression",
            "num_leaves=15",
            "num_iterations=5",
            f"data={csv_path}",
            f"input_model={rf_path}",
            f"output_model={out_rf}",
            f"device_type={device}",
            "num_threads=2",
            "verbosity=-1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_rf = flc.Booster(model_file=str(out_rf))
    assert cli_rf.current_iteration() == 15
    assert cli_rf.predict(X).mean() == pytest.approx(y.mean(), abs=0.2)


# ---------------------------------------------------------------------------
# Issue #1473: eval, add_valid, and ResetTrainingData after refit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["rf", "gbdt", "dart"])
def test_eval_and_add_valid_after_refit(tmp_path, device, kind):
    X, y = _make_reg_data(seed=0, n=600, p=4, mean=5.0)
    X_val, y_val = _make_reg_data(seed=3, n=250, p=4, mean=5.0)
    extra = FOREST if kind == "rf" else {"boosting": kind}
    rounds = 10 if kind == "rf" else 30

    tr = flc.Dataset(X, y, free_raw_data=False)
    trained = flc.train(_params("regression", device, metric="l2", **extra), tr, rounds, keep_training_booster=True)
    txt_path = tmp_path / f"{kind}.txt"
    falb_path = tmp_path / f"{kind}.falb"
    trained.save_model(str(txt_path))
    trained.save_model(str(falb_path), format="falb")

    for src in (trained, flc.Booster(model_file=str(txt_path)), flc.Booster(model_file=str(falb_path))):
        refitted = src.refit(X, y, decay_rate=0.5, dataset_params={"metric": "l2"})
        expected_tr = float(np.mean((refitted.predict(X) - y) ** 2))
        expected_val = float(np.mean((refitted.predict(X_val) - y_val) ** 2))

        assert refitted.eval_train()[0][2] == pytest.approx(expected_tr, rel=1e-5)

        val_ds = flc.Dataset(X_val, y_val, reference=refitted.train_set)
        ev = refitted.eval(val_ds, "v")[0][2]
        assert ev == pytest.approx(expected_val, rel=1e-5)

        val_ds2 = flc.Dataset(X_val, y_val, reference=refitted.train_set)
        refitted.add_valid(val_ds2, "v2")
        assert refitted.eval_valid()[-1][2] == pytest.approx(expected_val, rel=1e-5)

        # ResetTrainingData on the refitted booster must also score all refitted trees.
        new_tr = flc.Dataset(X_val, y_val, reference=refitted.train_set)
        refitted.update(train_set=new_tr)
        # After 1 additional update on new_tr (or directly via eval_train if no update):
        # Verify eval_train matches predict on new_tr right after update.
        assert refitted.eval_train()[0][2] == pytest.approx(
            float(np.mean((refitted.predict(X_val) - y_val) ** 2)), rel=1e-4
        )


@pytest.mark.parametrize("device", DEVICES)
def test_eval_after_refit_categorical_missing_and_new_bins(device):
    rng = np.random.default_rng(11)
    n = 500
    X = rng.normal(size=(n, 5))
    X[:, 2] = rng.integers(0, 6, size=n)
    X[rng.random(n) < 0.1, 0] = np.nan
    X[:, 4] = 3.0  # constant feature
    y = 2.0 * np.nan_to_num(X[:, 0]) + (X[:, 2] >= 3).astype(float) * 3.0 + 10.0

    X2 = rng.normal(size=(n, 5)) * 1.3 + 0.2
    X2[:, 2] = rng.integers(0, 6, size=n)
    X2[rng.random(n) < 0.1, 0] = np.nan
    X2[:, 4] = 3.0  # constant feature dropped in new Dataset
    y2 = 2.0 * np.nan_to_num(X2[:, 0]) + (X2[:, 2] >= 3).astype(float) * 3.0 + 10.0

    p = _params("regression", device, metric="l2", categorical_feature=[2])
    trained = flc.train(p, flc.Dataset(X, y, categorical_feature=[2]), 20)
    # Reloaded from string (no training bin metadata) and refitted on new data X2 (different bins + constant feature).
    loaded = flc.Booster(model_str=trained.model_to_string())
    refitted = loaded.refit(X2, y2, decay_rate=0.5, categorical_feature=[2], dataset_params={"metric": "l2"})
    val_ds = flc.Dataset(X2, y2, reference=refitted.train_set)
    ev = refitted.eval(val_ds, "v")[0][2]
    expected = float(np.mean((refitted.predict(X2) - y2) ** 2))
    assert ev == pytest.approx(expected, rel=0.05)
    assert ev < 0.1 * float(np.mean(y2**2))


# ---------------------------------------------------------------------------
# Issue #1474: refit of merged boosted and mixed ensembles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mean", [-50.0, 0.0, 50.0])
@pytest.mark.parametrize("combo", ["gbdt_gbdt", "gbdt_rf", "rf_gbdt", "dart_gbdt"])
def test_refit_merged_boosted_and_mixed_matches_merge_of_refits(tmp_path, device, mean, combo):
    X, y = _make_reg_data(seed=0, n=1200, p=6, mean=mean)
    X_te, y_te = _make_reg_data(seed=42, n=400, p=6, mean=mean)
    p = _params("regression", device, feature_fraction=0.8)

    g1 = flc.train({**p, "seed": 0, "learning_rate": 0.1}, flc.Dataset(X, y), 30)
    g2 = flc.train({**p, "seed": 1, "learning_rate": 0.15}, flc.Dataset(X, y), 25)
    fr = flc.train({**p, **FOREST, "seed": 2}, flc.Dataset(X, y), 20)
    dt = flc.train({**p, "boosting": "dart", "seed": 3}, flc.Dataset(X, y), 20)

    members_map = {
        "gbdt_gbdt": ([g1, g2], [0.4, 0.6], 1.5),
        "gbdt_rf": ([g1, fr], [0.5, 0.5], -0.75),
        "rf_gbdt": ([fr, g1], [0.3, 0.7], 0.0),
        "dart_gbdt": ([dt, g1], [0.5, 0.5], 0.25),
    }
    members, weights, intercept = members_map[combo]
    merged = flc.merge_boosters(members, weights=weights, intercept=intercept)

    for decay_rate in (0.0, 0.5, 0.9, 1.0):
        ref_merged = merged.refit(X, y, decay_rate=decay_rate, dataset_params={"metric": "l2"})
        expected = flc.merge_boosters(
            [m.refit(X, y, decay_rate=decay_rate) for m in members],
            weights=weights,
            intercept=intercept,
        )
        np.testing.assert_allclose(ref_merged.predict(X_te), expected.predict(X_te), rtol=1e-6, atol=1e-5)
        # eval_train and eval_valid after refit must match predict too.
        assert ref_merged.eval_train()[0][2] == pytest.approx(
            float(np.mean((ref_merged.predict(X) - y) ** 2)), rel=1e-5
        )
        assert ref_merged.eval(flc.Dataset(X_te, y_te, reference=ref_merged.train_set), "te")[0][2] == pytest.approx(
            float(np.mean((ref_merged.predict(X_te) - y_te) ** 2)), rel=1e-4
        )

    # Verify text and FALB round-trip preserve merged_members= metadata.
    txt_path = tmp_path / f"{combo}.txt"
    falb_path = tmp_path / f"{combo}.falb"
    merged.save_model(str(txt_path))
    merged.save_model(str(falb_path), format="falb")
    assert "merged_members=" in merged.model_to_string()
    expected_09 = flc.merge_boosters(
        [m.refit(X, y, decay_rate=0.9) for m in members],
        weights=weights,
        intercept=intercept,
    )
    for path in (txt_path, falb_path):
        reloaded = flc.Booster(model_file=str(path))
        np.testing.assert_allclose(
            reloaded.refit(X, y, decay_rate=0.9).predict(X_te),
            expected_09.predict(X_te),
            rtol=1e-5,
            atol=1e-4,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_refit_merged_nested_negative_weights_and_refit_many(device):
    X, y = _make_reg_data(seed=4, n=800, p=5, mean=80.0)
    y_shift = y + 3.0
    p = _params("regression", device, feature_fraction=0.8)
    g1 = flc.train({**p, "seed": 1}, flc.Dataset(X, y), 20)
    g2 = flc.train({**p, "seed": 2}, flc.Dataset(X, y), 20)
    rf = flc.train({**p, **FOREST, "seed": 3}, flc.Dataset(X, y), 15)

    # Nested merge + negative stacking weight + intercept.
    inner = flc.merge_boosters([g1, rf], weights=[0.7, 0.3], intercept=1.2)
    outer = flc.merge_boosters([inner, g2], weights=[1.1, -0.1], intercept=-0.5)

    r_outer = outer.refit(X, y_shift, decay_rate=0.7)
    exp_inner = flc.merge_boosters(
        [g1.refit(X, y_shift, decay_rate=0.7), rf.refit(X, y_shift, decay_rate=0.7)],
        weights=[0.7, 0.3],
        intercept=1.2,
    )
    exp_outer = flc.merge_boosters(
        [exp_inner, g2.refit(X, y_shift, decay_rate=0.7)],
        weights=[1.1, -0.1],
        intercept=-0.5,
    )
    np.testing.assert_allclose(r_outer.predict(X), exp_outer.predict(X), rtol=1e-6, atol=1e-5)

    # refit_many matches separate refit calls on merged ensembles.
    targets = np.column_stack([y, y_shift])
    many = outer.refit_many(X, targets, decay_rate=0.7)
    np.testing.assert_allclose(many[0].predict(X), outer.refit(X, y, decay_rate=0.7).predict(X), rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(many[1].predict(X), r_outer.predict(X), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["binary", "multiclass", "poisson"])
def test_refit_merged_boosted_non_regression_objectives(device, objective):
    rng = np.random.default_rng(19)
    X = rng.normal(size=(600, 5))
    sig = X[:, 0] * X[:, 1] + 0.5 * X[:, 2] + 0.2 * rng.normal(size=600)
    extra = {}
    if objective == "binary":
        y = (sig > 0.3).astype(float)
    elif objective == "poisson":
        y = np.full(600, 5000.0) * np.exp(0.1 * sig)
    else:
        y = np.digitize(sig, [-0.4, 0.5])
        extra["num_class"] = 3

    g1 = flc.train(_params(objective, device, seed=1, **extra), flc.Dataset(X, y), 15)
    g2 = flc.train(_params(objective, device, seed=2, **extra), flc.Dataset(X, y), 15)
    merged = flc.merge_boosters([g1, g2], weights=[0.4, 0.6])
    for d in (0.0, 0.5, 0.9, 1.0):
        ref_m = merged.refit(X, y, decay_rate=d)
        exp = flc.merge_boosters([g1.refit(X, y, decay_rate=d), g2.refit(X, y, decay_rate=d)], weights=[0.4, 0.6])
        np.testing.assert_allclose(ref_m.predict(X), exp.predict(X), rtol=1e-5, atol=1e-5)


def test_diverse_ensemble_to_booster_refit_large_mean():
    X, y = _make_reg_data(seed=5, n=800, p=5, mean=100.0)
    X_te, y_te = _make_reg_data(seed=6, n=300, p=5, mean=100.0)
    ens = DiverseEnsemble(
        specs=[
            ModelSpec("gbdt0", {"num_leaves": 15, "learning_rate": 0.1}),
            ModelSpec("gbdt1", {"num_leaves": 11, "learning_rate": 0.08}),
            ModelSpec("rf0", {**FOREST, "num_leaves": 15}),
        ],
        task="regression",
        device_type="cpu",
        nfold=3,
        num_boost_round=25,
        seed=0,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=False,
        base_params={"num_threads": 2, "verbosity": -1},
    ).fit(X, y)
    bst = ens.to_booster()
    rmse0 = float(np.sqrt(np.mean((bst.predict(X_te) - y_te) ** 2)))
    for d in (0.0, 0.5, 0.9, 1.0):
        pred = bst.refit(X, y, decay_rate=d).predict(X_te)
        rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
        assert rmse < 1.15 * rmse0


def test_corrupt_merged_members_rejected():
    X, y = _make_reg_data(seed=0, n=200, p=4, mean=5.0)
    g1 = flc.train(_params("regression", "cpu", seed=1), flc.Dataset(X, y), 4)
    g2 = flc.train(_params("regression", "cpu", seed=2), flc.Dataset(X, y), 4)
    text = flc.merge_boosters([g1, g2]).model_to_string()
    assert "merged_members=" in text
    bad_count = text.replace("merged_members=1:", "merged_members=999:", 1)
    assert bad_count != text
    with pytest.raises(flc.basic.FalcataError, match="merged_members"):
        flc.Booster(model_str=bad_count)
    bad_kind = text.replace(":g:", ":z:", 1)
    assert bad_kind != text
    with pytest.raises(flc.basic.FalcataError, match="merged_members"):
        flc.Booster(model_str=bad_kind)


# ---------------------------------------------------------------------------
# Edge-case regression tests from adversarial reviews
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_refit_single_leaf_linear_tree_eval_and_add_valid(device):
    rng = np.random.default_rng(101)
    X = rng.normal(size=(300, 3))
    y = 2.5 * X[:, 0] - 1.2 * X[:, 1] + 7.0 + 0.1 * rng.normal(size=300)
    X_val = rng.normal(size=(150, 3))
    y_val = 2.5 * X_val[:, 0] - 1.2 * X_val[:, 1] + 7.0 + 0.1 * rng.normal(size=150)

    # min_data_in_leaf=300 forces single-leaf linear trees (num_leaves == 1, is_linear == True).
    p = _params("regression", device, linear_tree=True, min_data_in_leaf=300, metric="l2")
    trained = flc.train(p, flc.Dataset(X, y, params={"linear_tree": True}, free_raw_data=False), 4)
    loaded = flc.Booster(model_str=trained.model_to_string())
    refitted = loaded.refit(
        X, y, decay_rate=0.5, dataset_params={"linear_tree": True, "metric": "l2", "min_data_in_leaf": 300}
    )
    expected = float(np.mean((refitted.predict(X_val) - y_val) ** 2))
    val_ds = flc.Dataset(X_val, y_val, reference=refitted.train_set, params={"linear_tree": True}, free_raw_data=False)
    assert refitted.eval(val_ds, "v")[0][2] == pytest.approx(expected, rel=1e-4)
    refitted.add_valid(val_ds, "v2")
    assert refitted.eval_valid()[-1][2] == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_categorical_with_nan_and_pruned_categories_eval(device):
    rng = np.random.default_rng(102)
    n = 600
    X = np.column_stack([rng.normal(size=n), rng.integers(0, 8, size=n).astype(float)])
    X[rng.random(n) < 0.15, 1] = np.nan
    y = np.where(np.isnan(X[:, 1]), -3.0, np.where(X[:, 1] < 4, 2.0, 8.0)) + 0.5 * X[:, 0]

    X_val = np.column_stack([rng.normal(size=300), rng.integers(0, 8, size=300).astype(float)])
    X_val[rng.random(300) < 0.2, 1] = np.nan
    y_val = np.where(np.isnan(X_val[:, 1]), -3.0, np.where(X_val[:, 1] < 4, 2.0, 8.0)) + 0.5 * X_val[:, 0]

    p = _params("regression", device, metric="l2", min_data_per_group=5, cat_smooth=1.0)
    trained = flc.train(p, flc.Dataset(X, y, categorical_feature=[1]), 15)
    loaded = flc.Booster(model_str=trained.model_to_string())
    refitted = loaded.refit(X, y, decay_rate=0.5, categorical_feature=[1], dataset_params={"metric": "l2"})
    val_ds = flc.Dataset(X_val, y_val, reference=refitted.train_set, categorical_feature=[1])
    ev = refitted.eval(val_ds, "v")[0][2]
    expected = float(np.mean((refitted.predict(X_val) - y_val) ** 2))
    assert ev == pytest.approx(expected, rel=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_3_equal_weight_poisson_text_reload(tmp_path, device):
    rng = np.random.default_rng(103)
    X = rng.normal(size=(500, 4))
    y = np.full(500, 5000.0) * np.exp(0.15 * X[:, 0] - 0.1 * X[:, 1])
    members = [flc.train(_params("poisson", device, seed=s), flc.Dataset(X, y), 12) for s in (1, 2, 3)]
    merged = flc.merge_boosters(members, weights=[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    txt = tmp_path / "poisson3.txt"
    merged.save_model(str(txt))
    reloaded = flc.Booster(model_file=str(txt))
    for d in (0.0, 0.5, 0.9):
        pred = reloaded.refit(X, y, decay_rate=d).predict(X)
        exp = flc.merge_boosters(
            [m.refit(X, y, decay_rate=d) for m in members],
            weights=[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ).predict(X)
        assert np.all(np.isfinite(pred))
        np.testing.assert_allclose(pred, exp, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_nested_cancelling_intercepts(device):
    X, y = _make_reg_data(seed=104, n=500, p=4, mean=40.0)
    g1 = flc.train(_params("regression", device, seed=1), flc.Dataset(X, y), 12)
    g2 = flc.train(_params("regression", device, seed=2), flc.Dataset(X, y), 12)
    inner = flc.merge_boosters([g1, g2], weights=[0.5, 0.5], intercept=1.0)
    outer = flc.merge_boosters([inner], weights=[1.0], intercept=-1.0)
    reloaded = flc.Booster(model_str=outer.model_to_string())
    pred = reloaded.refit(X, y + 5.0, decay_rate=0.5).predict(X)
    exp = flc.merge_boosters(
        [g1.refit(X, y + 5.0, decay_rate=0.5), g2.refit(X, y + 5.0, decay_rate=0.5)],
        weights=[0.5, 0.5],
        intercept=0.0,
    ).predict(X)
    np.testing.assert_allclose(pred, exp, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_merged_balanced_to_imbalanced_binary(device):
    rng = np.random.default_rng(105)
    X = rng.normal(size=(600, 4))
    sig = X[:, 0] - 0.7 * X[:, 1]
    # Balanced training labels -> BoostFromScore == 0 -> first tree keeps non-unit shrinkage.
    y_bal = (sig > np.median(sig)).astype(float)
    # Imbalanced refit labels -> BoostFromScore != 0 -> triggers rebuild_first_tree == 2 per member.
    y_imb = (sig > np.quantile(sig, 0.85)).astype(float)
    g1 = flc.train(_params("binary", device, seed=1), flc.Dataset(X, y_bal), 12)
    g2 = flc.train(_params("binary", device, seed=2), flc.Dataset(X, y_bal), 12)
    merged = flc.merge_boosters([g1, g2], weights=[0.4, 0.6])
    for d in (0.0, 0.5, 0.9):
        pred = merged.refit(X, y_imb, decay_rate=d).predict(X)
        exp = flc.merge_boosters(
            [g1.refit(X, y_imb, decay_rate=d), g2.refit(X, y_imb, decay_rate=d)],
            weights=[0.4, 0.6],
        ).predict(X)
        np.testing.assert_allclose(pred, exp, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_merged_linear_gbdt_and_breiman_rf(device):
    rng = np.random.default_rng(106)
    X = rng.normal(size=(500, 4))
    y_reg = 3.0 * X[:, 0] + X[:, 1] ** 2 + 60.0 + 0.2 * rng.normal(size=500)
    g_lin = flc.train(
        _params("regression", device, linear_tree=True, seed=1),
        flc.Dataset(X, y_reg, params={"linear_tree": True}, free_raw_data=False),
        10,
    )
    g_std = flc.train(_params("regression", device, seed=2), flc.Dataset(X, y_reg), 10)
    merged_lin = flc.merge_boosters([g_lin, g_std], weights=[0.5, 0.5])
    pred_lin = merged_lin.refit(X, y_reg + 2.0, decay_rate=0.5, dataset_params={"linear_tree": True}).predict(X)
    exp_lin = flc.merge_boosters(
        [
            g_lin.refit(X, y_reg + 2.0, decay_rate=0.5, dataset_params={"linear_tree": True}),
            g_std.refit(X, y_reg + 2.0, decay_rate=0.5),
        ],
        weights=[0.5, 0.5],
    ).predict(X)
    np.testing.assert_allclose(pred_lin, exp_lin, rtol=1e-4, atol=1e-3)

    # Breiman binary RF merged with binary GBDT.
    y_bin = (X[:, 0] + 0.5 * X[:, 1] > 0.4).astype(float)
    rf_b = flc.train(
        _params("binary", device, **FOREST, rf_breiman_leaves=True, rf_leaf_smoothing=2.0, seed=1),
        flc.Dataset(X, y_bin),
        10,
    )
    gb_b = flc.train(_params("binary", device, seed=2), flc.Dataset(X, y_bin), 10)
    merged_b = flc.merge_boosters([gb_b, rf_b], weights=[0.5, 0.5])
    reloaded_b = flc.Booster(model_str=merged_b.model_to_string())
    for d in (0.0, 0.5):
        pred_b = reloaded_b.refit(X, y_bin, decay_rate=d).predict(X)
        exp_b = flc.merge_boosters(
            [gb_b.refit(X, y_bin, decay_rate=d), rf_b.refit(X, y_bin, decay_rate=d)],
            weights=[0.5, 0.5],
        ).predict(X)
        np.testing.assert_allclose(pred_b, exp_b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_forest_with_gbdt_override_rejected(device):
    X, y = _make_reg_data(seed=107, n=300, p=4, mean=5.0)
    forest = flc.train(_params("regression", device, **FOREST), flc.Dataset(X, y), 8)
    with pytest.raises(flc.basic.FalcataError, match="boosting=rf"):
        forest.refit(X, y, decay_rate=0.5, dataset_params={"boosting": "gbdt"})


@pytest.mark.parametrize("device", DEVICES)
def test_refit_inplace_continued_booster_no_double_counting(device):
    X, y = _make_reg_data(seed=108, n=500, p=4, mean=25.0)
    X_val, y_val = _make_reg_data(seed=109, n=200, p=4, mean=25.0)
    base = flc.train(_params("regression", device, seed=1), flc.Dataset(X, y), 10)
    tr = flc.Dataset(X, y, free_raw_data=False)
    val = flc.Dataset(X_val, y_val, reference=tr, free_raw_data=False)
    cont = flc.train(
        _params("regression", device, metric="l2", seed=2),
        tr,
        10,
        valid_sets=[val],
        valid_names=["v"],
        init_model=base,
        keep_training_booster=True,
    )
    # In-place FLC_BoosterRefit via internal refit call on the live training booster must not double-count base.
    leaves = cont.predict(X, pred_leaf=True).astype(np.int32).reshape(-1)
    ptr, _, _ = _c_int_array(leaves)
    _safe_call(_LIB.FLC_BoosterRefit(cont._handle, ptr, ctypes.c_int32(X.shape[0]), ctypes.c_int32(20)))
    expected_tr = float(np.mean((cont.predict(X) - y) ** 2))
    expected_val = float(np.mean((cont.predict(X_val) - y_val) ** 2))
    assert cont.eval_train()[0][2] == pytest.approx(expected_tr, rel=1e-4)
    assert cont.eval_valid()[0][2] == pytest.approx(expected_val, rel=1e-4)
    assert expected_tr < 5.0


@pytest.mark.parametrize("device", DEVICES)
def test_refit_then_nesterov_rollback_preserves_refitted_trees(device):
    X, y = _make_reg_data(seed=110, n=500, p=4, mean=15.0)
    X_val, y_val = _make_reg_data(seed=111, n=200, p=4, mean=15.0)
    base = flc.train(_params("regression", device, metric="l2"), flc.Dataset(X, y), 10)
    refitted = flc.Booster(model_str=base.model_to_string()).refit(
        X, y, decay_rate=0.5, dataset_params={"metric": "l2"}
    )
    val = flc.Dataset(X_val, y_val, reference=refitted.train_set)
    refitted.add_valid(val, "v")
    refitted.reset_parameter({"nesterov": True})
    for _ in range(5):
        refitted.update()
    refitted.rollback_one_iter()
    assert refitted.eval_train()[0][2] == pytest.approx(float(np.mean((refitted.predict(X) - y) ** 2)), rel=1e-4)
    assert refitted.eval_valid()[0][2] == pytest.approx(
        float(np.mean((refitted.predict(X_val) - y_val) ** 2)), rel=1e-4
    )


@pytest.mark.parametrize("device", DEVICES)
def test_refit_merged_trees_per_gradient(device):
    X, y = _make_reg_data(seed=112, n=600, p=5, mean=30.0)
    p = _params("regression", device, learning_rate=0.5, trees_per_gradient=4, feature_fraction=0.8)
    g1 = flc.train({**p, "seed": 1}, flc.Dataset(X, y), 12)
    g2 = flc.train({**p, "seed": 2}, flc.Dataset(X, y), 12)
    merged = flc.merge_boosters([g1, g2], weights=[0.5, 0.5])
    reloaded = flc.Booster(model_str=merged.model_to_string())
    for d in (0.0, 0.5):
        pred = reloaded.refit(X, y, decay_rate=d).predict(X)
        exp = flc.merge_boosters(
            [g1.refit(X, y, decay_rate=d), g2.refit(X, y, decay_rate=d)], weights=[0.5, 0.5]
        ).predict(X)
        np.testing.assert_allclose(pred, exp, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_eval_after_refit_linear_tree_ambiguous_bin_uses_raw(device):
    rng = np.random.default_rng(113)
    X = rng.normal(size=(400, 3))
    y = 2.0 * (X[:, 0] > 0.15) + 0.5 * X[:, 1] + 5.0
    X_val = rng.normal(size=(200, 3))
    y_val = 2.0 * (X_val[:, 0] > 0.15) + 0.5 * X_val[:, 1] + 5.0
    p = _params("regression", device, linear_tree=True, max_bin=63, metric="l2")
    trained = flc.train(p, flc.Dataset(X, y, params={"linear_tree": True, "max_bin": 63}, free_raw_data=False), 8)
    loaded = flc.Booster(model_str=trained.model_to_string())
    # Refit with coarse max_bin=3 so split thresholds straddle bins; raw values must resolve them exactly.
    refitted = loaded.refit(X, y, decay_rate=0.5, dataset_params={"linear_tree": True, "max_bin": 3, "metric": "l2"})
    val_ds = flc.Dataset(
        X_val, y_val, reference=refitted.train_set, params={"linear_tree": True, "max_bin": 3}, free_raw_data=False
    )
    ev = refitted.eval(val_ds, "v")[0][2]
    expected = float(np.mean((refitted.predict(X_val) - y_val) ** 2))
    assert ev == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_inplace_continued_add_valid_reset_train_and_rollback(device):
    X, y = _make_reg_data(seed=114, n=400, p=4, mean=25.0)
    X_val, y_val = _make_reg_data(seed=115, n=200, p=4, mean=25.0)
    X_new, y_new = _make_reg_data(seed=116, n=400, p=4, mean=25.0)
    base = flc.train(_params("regression", device, seed=1), flc.Dataset(X, y), 10)

    def _refit_inplace(bst, data_x):
        leaves = bst.predict(data_x, pred_leaf=True).astype(np.int32).reshape(-1)
        ptr, _, _ = _c_int_array(leaves)
        _safe_call(
            _LIB.FLC_BoosterRefit(bst._handle, ptr, ctypes.c_int32(data_x.shape[0]), ctypes.c_int32(bst.num_trees()))
        )

    # 1. Continue -> in-place refit -> add_valid -> update(train_set=new) -> Nesterov rollback.
    tr = flc.Dataset(X, y, free_raw_data=False)
    cont = flc.train(
        _params("regression", device, metric="l2", seed=2),
        tr,
        6,
        init_model=base,
        keep_training_booster=True,
    )
    _refit_inplace(cont, X)
    v_late = cont.train_set.create_valid(X_val, y_val)
    cont.add_valid(v_late, "v_late")
    assert cont.eval_valid()[0][2] == pytest.approx(float(np.mean((cont.predict(X_val) - y_val) ** 2)), rel=1e-4)
    tr_new = cont.train_set.create_valid(X_new, y_new)
    cont.reset_parameter({"nesterov": True})
    cont.update(train_set=tr_new)
    for _ in range(3):
        cont.update()
    cont.rollback_one_iter()
    assert cont.eval_train()[0][2] == pytest.approx(float(np.mean((cont.predict(X_new) - y_new) ** 2)), rel=1e-4)
    assert cont.eval_valid()[0][2] == pytest.approx(float(np.mean((cont.predict(X_val) - y_val) ** 2)), rel=1e-4)

    # 2. Continue -> update(train_set=new) -> in-place refit (must still suppress base init_score).
    tr2 = flc.Dataset(X, y, free_raw_data=False)
    cont2 = flc.train(
        _params("regression", device, metric="l2", seed=3),
        tr2,
        6,
        init_model=base,
        keep_training_booster=True,
    )
    tr2_new = cont2.train_set.create_valid(X_new, y_new)
    cont2.update(train_set=tr2_new)
    _refit_inplace(cont2, X_new)
    pred2 = cont2.predict(X_new)
    assert pred2.mean() == pytest.approx(y_new.mean(), abs=1.0)
    assert cont2.eval_train()[0][2] == pytest.approx(float(np.mean((pred2 - y_new) ** 2)), rel=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_merged_dart_skip_drop_poisson_no_nan(device):
    rng = np.random.default_rng(117)
    X = rng.normal(size=(500, 4))
    y = np.full(500, 5000.0) * np.exp(0.1 * X[:, 0] - 0.1 * X[:, 1])
    g = flc.train(_params("poisson", device, seed=1), flc.Dataset(X, y), 10)
    d_mod = flc.train(_params("poisson", device, boosting="dart", skip_drop=1.0, seed=2), flc.Dataset(X, y), 10)
    merged = flc.merge_boosters([g, d_mod], weights=[0.5, 0.5])
    pred = merged.refit(X, y, decay_rate=0.5).predict(X)
    exp = flc.merge_boosters(
        [g.refit(X, y, decay_rate=0.5), d_mod.refit(X, y, decay_rate=0.5)], weights=[0.5, 0.5]
    ).predict(X)
    assert np.all(np.isfinite(pred))
    np.testing.assert_allclose(pred, exp, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_refit_merged_mixed_boost_from_average_and_prefix_save(device):
    X, y = _make_reg_data(seed=118, n=500, p=4, mean=25.0)
    g_no = flc.train(_params("regression", device, boost_from_average=False, seed=1), flc.Dataset(X, y), 10)
    g_yes = flc.train(_params("regression", device, boost_from_average=True, seed=2), flc.Dataset(X, y), 10)
    for members in ([g_no, g_yes], [g_yes, g_no]):
        merged = flc.merge_boosters(members, weights=[0.5, 0.5])
        reloaded = flc.Booster(model_str=merged.model_to_string())
        got = reloaded.refit(X, y, decay_rate=0.5).predict(X)
        exp = flc.merge_boosters([m.refit(X, y, decay_rate=0.5) for m in members], weights=[0.5, 0.5]).predict(X)
        np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-4)

    # Prefix save after update() retains merged_members= for the original merged prefix.
    m = flc.merge_boosters([g_yes, g_yes], weights=[0.5, 0.5])
    r = m.refit(X, y, decay_rate=0.5)
    orig_iters = r.current_iteration()
    r.update()
    prefix_str = r.model_to_string(num_iteration=orig_iters)
    assert "merged_members=" in prefix_str
    prefix_bst = flc.Booster(model_str=prefix_str)
    mse = float(np.mean((prefix_bst.refit(X, y, decay_rate=0.5).predict(X) - y) ** 2))
    assert mse < 5.0
