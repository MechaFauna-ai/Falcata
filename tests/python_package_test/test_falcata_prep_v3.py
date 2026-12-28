"""Tests for PR 23 (Falcata-Prep v3): 2-stage top-48 interactions, frequency encoding, row stats, datetime parser."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.feature_pool import FeaturePool, parse_datetime_column_native

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def test_native_datetime_parser_formats_and_edge_cases():
    # ISO YYYY-MM-DD + timestamps + leap day + missing
    iso_vals = [
        "1970-01-01",
        "2024-02-29",
        "2024-03-01 12:00:00",
        "2024-03-02T06:00:00Z",
        None,
        "",
        "not-a-date",
        "2021-02-29",  # invalid non-leap day -> NaN
        "2020-07-04",
        "2022-12-31",
        "2019-01-15",
        "2018-06-30",
        "2017-09-01",
        "2016-02-29",
        "2015-11-11",
        "2014-05-05",
    ]
    # 12 valid / 14 non-empty = 85.7% >= 85%
    fmt, feats = parse_datetime_column_native(iso_vals)
    assert fmt == 1
    assert feats is not None
    assert feats.shape == (len(iso_vals), 6)
    assert feats.dtype == np.float64
    # 1970-01-01: epoch_days=0, year=1970, month=1, day=1, dow=3 (Thu), doy=1
    np.testing.assert_allclose(feats[0], [0.0, 1970.0, 1.0, 1.0, 3.0, 1.0], atol=1e-5)
    # 2024-02-29 (leap): doy=60
    assert feats[1, 1] == 2024.0
    assert feats[1, 2] == 2.0
    assert feats[1, 3] == 29.0
    assert feats[1, 5] == 60.0
    # 2024-03-01 12:00:00: fractional +0.5 day, doy=61
    assert np.isclose(feats[2, 0] - feats[1, 0], 1.5, atol=1e-6)
    assert feats[2, 5] == 61.0
    # Missing / invalid entries -> NaN
    for bad_i in (4, 5, 6, 7):
        assert np.all(np.isnan(feats[bad_i]))

    # Timezone offsets (+HH:MM, +HHMM, -HH:MM) convert to UTC, and malformed suffixes are rejected
    tz_vals = [
        "2024-01-01T12:00:00Z",
        "2024-01-01T14:00:00+02:00",
        "2024-01-01T14:00:00+0200",
        "2024-01-01T06:30:00-05:30",
        "2024-01-02T00:00:00Z",
        "2024-01-02T00:01:00Z",  # 1 minute later: preserved in float64
        "2024-01-02T",  # malformed trailing T -> NaN
        "2024-01-02T12:00:00+02:",  # malformed trailing colon -> NaN
    ]
    fmt_tz, feats_tz = parse_datetime_column_native(tz_vals, format_hint=1)
    assert fmt_tz == 1
    assert feats_tz is not None
    # Rows 0..3 represent the exact same UTC instant
    np.testing.assert_allclose(feats_tz[1, 0], feats_tz[0, 0], atol=1e-12)
    np.testing.assert_allclose(feats_tz[2, 0], feats_tz[0, 0], atol=1e-12)
    np.testing.assert_allclose(feats_tz[3, 0], feats_tz[0, 0], atol=1e-12)
    # 1-minute difference preserved accurately in float64
    assert np.isclose(feats_tz[5, 0] - feats_tz[4, 0], 1.0 / 1440.0, rtol=1e-9, atol=1e-12)
    assert np.all(np.isnan(feats_tz[6]))
    assert np.all(np.isnan(feats_tz[7]))

    # Sorted column with >256 identical leading dates is still detected as non-constant
    sorted_vals = ["2020-01-01"] * 300 + ["2021-06-15"] * 300
    fmt_sorted, feats_sorted = parse_datetime_column_native(sorted_vals)
    assert fmt_sorted == 1
    assert feats_sorted is not None
    assert feats_sorted[0, 1] == 2020.0
    assert feats_sorted[-1, 1] == 2021.0

    # EU DD-MM-YYYY (Marketing_Campaign Dt_Customer style)
    eu_vals = ["04-09-2012", "18-03-2014", "25-11-2013", "31-01-2013", "15-06-2014", "28-02-2013"]
    fmt_eu, feats_eu = parse_datetime_column_native(eu_vals)
    assert fmt_eu == 2
    assert feats_eu is not None
    assert feats_eu[0, 1] == 2012.0
    assert feats_eu[0, 2] == 9.0
    assert feats_eu[0, 3] == 4.0
    assert feats_eu[1, 1] == 2014.0
    assert feats_eu[1, 2] == 3.0
    assert feats_eu[1, 3] == 18.0

    # US MM/DD/YYYY (disambiguated by day > 12 in second field)
    us_vals = ["09/24/2012", "03/18/2014", "11/25/2013", "01/31/2013", "06/15/2014", "02/28/2013"]
    fmt_us, feats_us = parse_datetime_column_native(us_vals)
    assert fmt_us == 3
    assert feats_us is not None
    assert feats_us[0, 1] == 2012.0
    assert feats_us[0, 2] == 9.0
    assert feats_us[0, 3] == 24.0

    # Fixed format_hint parses test rows consistently even on 1-row and 0-row batches
    fmt_one, feats_one = parse_datetime_column_native(["04-09-2012"], format_hint=2)
    assert fmt_one == 2
    assert feats_one is not None
    assert feats_one.shape == (1, 6)
    np.testing.assert_allclose(feats_one[0], feats_eu[0], atol=1e-6)

    fmt_empty, feats_empty = parse_datetime_column_native([], format_hint=2)
    assert fmt_empty == 2
    assert feats_empty is not None
    assert feats_empty.shape == (0, 6)

    fmt_empty0, feats_empty0 = parse_datetime_column_native([], format_hint=0)
    assert fmt_empty0 == 0
    assert feats_empty0 is None

    # Invalid format_hint rejected before C narrowing
    for bad_hint in (-1, 4, 2**32, True):
        with pytest.raises(ValueError, match="format_hint"):
            parse_datetime_column_native(["2024-01-01"], format_hint=bad_hint)

    # Non-datetime strings / numeric IDs / constant dates cleanly rejected (fmt == 0)
    for non_dt in [
        ["red", "green", "blue", "yellow", "purple"],
        ["1001", "1002", "1003", "1004", "1005"],
        ["2020-01-01"] * 10,  # constant -> rejected
    ]:
        f0, arr0 = parse_datetime_column_native(non_dt)
        assert f0 == 0
        assert arr0 is None


def test_feature_pool_v3_top48_screening_and_low_card_int_dual_view():
    rng = np.random.default_rng(2026)
    n = 1500
    d = 45
    X = rng.standard_normal((n, d)).astype(np.float32)
    # Weak marginal signals on cols 0..25 so they dominate the first 26 rank slots
    y = np.zeros(n, dtype=np.float64)
    for j in range(26):
        y += (0.18 - 0.002 * j) * X[:, j]
    # Pure zero-marginal interaction planted on cols 34 and 38 (outside the old top-16 window)
    y += 2.5 * (X[:, 34] * X[:, 38]) + 0.1 * rng.standard_normal(n)
    # Add a low-cardinality discrete integer column (card=8) at col 44 that strongly determines col 0
    X[:, 44] = rng.integers(0, 8, size=n).astype(np.float32)
    X[:, 0] = X[:, 0] * 0.2 + X[:, 44] * 1.5

    fids = np.arange(n, dtype=np.uint8) % 5
    fp = FeaturePool(
        max_interactions=8,
        max_groupby_pairs=4,
        max_freq_cols=4,
        enable_row_stats=True,
        enable_low_card_int_groupby=True,
        min_interaction_gain=0.05,
    )
    X_tr = fp.fit_transform(X, y, fold_ids=fids, copy_orig=True, dtype=np.float32)
    assert fp.is_fitted_
    assert fp.num_interactions_ >= 1
    assert fp.num_groupby_ >= 1  # picked up col 44 via low-card int dual-view
    assert fp.num_freq_ >= 1  # picked up col 44 for frequency encoding
    assert fp.num_row_stats_ == 6  # 6 continuous numeric row summaries (no binary block)
    assert X_tr.shape == (n, d + fp.num_generated_features_)
    assert np.all(np.isfinite(X_tr))

    # Serialization round-trip (v3) preserves exact transform output
    s = fp.to_string()
    assert "version=3" in s
    fp2 = FeaturePool.from_string(s)
    assert fp2.num_freq_ == fp.num_freq_
    assert fp2.num_row_stats_ == fp.num_row_stats_
    np.testing.assert_array_equal(
        fp.transform(X[:100], copy_orig=True, dtype=np.float32),
        fp2.transform(X[:100], copy_orig=True, dtype=np.float32),
    )

    # Legacy pickle state without v3 attributes deserializes and refits cleanly
    legacy_state = fp.__getstate__()
    for k in ("max_freq_cols", "enable_row_stats", "enable_low_card_int_groupby", "num_freq_", "num_row_stats_"):
        legacy_state.pop(k, None)
    legacy_fp = FeaturePool.__new__(FeaturePool)
    legacy_fp.__setstate__(legacy_state)
    assert legacy_fp.max_freq_cols == 0
    assert legacy_fp.enable_row_stats == 0
    assert legacy_fp.enable_low_card_int_groupby is False
    X_refit = legacy_fp.fit_transform(X[:200], y[:200], copy_orig=True, dtype=np.float32)
    assert X_refit.shape[0] == 200


def test_feature_pool_v3_large_float64_overflow_and_v2_compat():
    rng = np.random.default_rng(99)
    n = 200
    # Extreme 1e160 finite float64 values must not overflow row-stats variance into NaN/0 inv_std
    X_huge = rng.standard_normal((n, 8)).astype(np.float64) * 1e160
    fids = np.arange(n, dtype=np.uint8) % 4
    fp_huge = FeaturePool(max_interactions=0, max_groupby_pairs=0, max_freq_cols=0, enable_row_stats=2)
    out_huge = fp_huge.fit_transform(X_huge, fold_ids=fids, copy_orig=False, dtype=np.float32)
    assert fp_huge.is_fitted_
    assert fp_huge.num_row_stats_ == 6
    assert np.all(np.isfinite(out_huge))
    reloaded = FeaturePool.from_string(fp_huge.to_string())
    np.testing.assert_array_equal(
        fp_huge.transform(X_huge[:20], copy_orig=False, dtype=np.float32),
        reloaded.transform(X_huge[:20], copy_orig=False, dtype=np.float32),
    )

    # Backward-compatible v2 serialization when no v3 blocks are active
    X_plain = rng.standard_normal((300, 6)).astype(np.float32)
    y_plain = (X_plain[:, 0] * X_plain[:, 1] + 0.1 * rng.standard_normal(300)).astype(np.float64)
    fp_v2 = FeaturePool(max_interactions=2, max_groupby_pairs=0, max_freq_cols=0, enable_row_stats=False)
    fp_v2.fit_transform(X_plain, y_plain, copy_orig=True, dtype=np.float32)
    assert "version=2" in fp_v2.to_string()


@pytest.mark.parametrize("device", DEVICES)
def test_feature_pool_v3_binary_and_continuous_row_stats_booster_cpu_cuda_parity(device):
    rng = np.random.default_rng(77)
    n = 900
    # 10 binary 0/1 columns (triggers 4 binary-IDF row stats) + 8 continuous columns (triggers 6 num row stats)
    X_bin = (rng.random((n, 10)) < np.linspace(0.05, 0.5, 10)).astype(np.float32)
    X_num = rng.standard_normal((n, 8)).astype(np.float32)
    X_num[rng.random((n, 8)) < 0.25] = 0.0
    X_cat = rng.integers(0, 6, size=(n, 2)).astype(np.float32)
    X = np.hstack([X_bin, X_num, X_cat]).astype(np.float32)
    y = X_bin.sum(axis=1) * 0.4 + X_num[:, 0] * X_num[:, 1] + (X_cat[:, 0] == 2) * 0.8 + 0.2 * rng.standard_normal(n)
    y = (y > np.median(y)).astype(np.float32)
    fids = np.arange(n, dtype=np.uint8) % 4

    fp = FeaturePool(
        max_interactions=4,
        max_groupby_pairs=2,
        max_freq_cols=4,
        enable_row_stats=True,
        enable_low_card_int_groupby=True,
    )
    X_aug = fp.fit_transform(
        X, y, numeric_cols=list(range(18)), categorical_cols=[18, 19], fold_ids=fids, dtype=np.float32
    )
    assert fp.num_row_stats_ == 10  # 4 binary-IDF + 6 continuous numeric
    assert fp.num_freq_ == 2

    # Train Booster on augmented features, attach embedded FeaturePool v3, and verify CPU & CUDA predict parity
    ds = flc.Dataset(X_aug, label=y, categorical_feature=[18, 19], params={"verbose": -1})
    bst = flc.train(
        {"objective": "binary", "num_leaves": 15, "learning_rate": 0.1, "device_type": "cpu", "verbose": -1},
        ds,
        num_boost_round=15,
    )
    bst.set_feature_pool(fp)
    assert bst.has_feature_pool

    X_te = X[:120].copy()
    # Include an all-NaN row and unseen category to test NaN/unseen robustness on both CPU and CUDA
    X_te[0, :] = np.nan
    X_te[1, 18] = 999.0
    pred_manual = flc.Booster(model_str=bst.model_to_string().split("\nfeature_pool:\n")[0]).predict(
        fp.transform(X_te, copy_orig=True, dtype=np.float32)
    )
    pred_emb = bst.predict(X_te, device=device)
    np.testing.assert_allclose(pred_emb, pred_manual, rtol=1e-5, atol=1e-5)

    # Full Booster model_to_string -> reload preserves v3 FeaturePool identically
    bst_reloaded = flc.Booster(model_str=bst.model_to_string())
    assert bst_reloaded.has_feature_pool
    np.testing.assert_allclose(bst_reloaded.predict(X_te, device=device), pred_emb, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_diverse_ensemble_v3_datetime_schema_order_and_max_defaults(device):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(555)
    n = 400
    # Two date columns + binary/numeric blocks + explicit integer categorical_feature after dates
    base_days = rng.integers(0, 700, size=n)
    end_days = base_days + rng.integers(1, 90, size=n)
    dates_a = [f"{(int(d) % 28) + 1:02d}-{((int(d) // 28) % 12) + 1:02d}-{2012 + (int(d) // 336)}" for d in base_days]
    dates_b = [f"{(int(d) % 28) + 1:02d}-{((int(d) // 28) % 12) + 1:02d}-{2012 + (int(d) // 336)}" for d in end_days]
    df = pd.DataFrame({"Dt_Start": pd.Categorical(dates_a), "Dt_End": pd.Categorical(dates_b)})
    for i in range(7):
        df[f"bin_{i}"] = (rng.random(n) < 0.3).astype(np.float32)
    for i in range(7):
        df[f"num_{i}"] = rng.standard_normal(n).astype(np.float32)
    df["cat_a"] = pd.Categorical([f"g_{k}" for k in rng.integers(0, 6, size=n)])
    cat_orig_idx = list(df.columns).index("cat_a")
    y = ((base_days > 350).astype(np.float32) * 1.5 + df["num_0"].to_numpy() + rng.normal(0, 0.3, size=n) > 0.7).astype(
        np.float32
    )

    # Verify preset="max" auto-enables oblique_rank_gauss while cat_ctr_rsfc remains opt-in
    ens_std = flc.DiverseEnsemble(task="binary", preset="standard")
    assert ens_std.cat_ctr_rsfc is False
    assert ens_std.oblique_rank_gauss is False
    ens_max_cfg = flc.DiverseEnsemble(task="binary", preset="max")
    assert ens_max_cfg.cat_ctr_rsfc is False
    assert ens_max_cfg.oblique_rank_gauss == "auto"

    ens = flc.DiverseEnsemble(
        task="binary",
        preset="standard",
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=10,
        include_oblique=False,
        include_linear_trees=False,
        freq_encoding=True,
        row_stats=True,
        base_params={"categorical_feature": [cat_orig_idx]},
        device_type=device,
        seed=42,
    ).fit(df, y)
    assert ens.datetime_cols_parsed_ == ["Dt_Start", "Dt_End"]
    assert ens.feature_pool_ is not None
    assert ens.feature_pool_.num_row_stats_ == 10
    assert ens.feature_pool_.num_freq_ >= 1

    df_sub = df.iloc[:40]
    p1 = ens.predict(df_sub)
    assert np.all(np.isfinite(p1))

    # Reordering input columns at inference time must produce identical predictions
    reordered_cols = ["Dt_End", "cat_a", "num_0", "Dt_Start"] + [
        c for c in df.columns if c not in ("Dt_End", "cat_a", "num_0", "Dt_Start")
    ]
    p_reordered = ens.predict(df_sub[reordered_cols])
    np.testing.assert_allclose(p_reordered, p1, rtol=1e-6, atol=1e-6)

    # Pickle round-trip preserves datetime specs + FeaturePool v3 identically
    restored = pickle.loads(pickle.dumps(ens))
    np.testing.assert_allclose(restored.predict(df_sub[reordered_cols]), p1, rtol=1e-6, atol=1e-6)


def test_diverse_ensemble_compression_auto_parses_raw_date_strings():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(123)
    n = 160
    days = rng.integers(0, 500, size=n)
    dates = [f"2024-{((int(d) // 28) % 12) + 1:02d}-{(int(d) % 28) + 1:02d}" for d in days]
    base_df = pd.DataFrame(
        {
            "num0": rng.standard_normal(n).astype(np.float32),
            "num1": rng.standard_normal(n).astype(np.float32),
            "num2": rng.standard_normal(n).astype(np.float32),
            "cat0": pd.Categorical([f"c_{k}" for k in rng.integers(0, 5, size=n)]),
            "when": dates,
        }
    )
    y = ((days > 250).astype(np.float32) + 0.8 * base_df["num0"].to_numpy() > 0.5).astype(np.float32)
    bp = {"num_threads": 2, "deterministic": True, "force_col_wise": True}

    # Raw object date strings (with and without categoricals), StringDtype, and explicit X_sample must parse & fit.
    df_nocat = base_df.drop(columns=["cat0"])
    df_strdtype = base_df.copy()
    df_strdtype["when"] = pd.Series(dates, dtype="string")
    for df_case, comp, comp_kw in (
        (base_df, "auto", None),
        (base_df, "lossless-encoding", None),
        (df_nocat, "auto", None),
        (df_strdtype, "auto", None),
        (base_df, "auto", {"X_sample": base_df.iloc[:40]}),
        (base_df, "dynamic", {"X_sample": base_df.iloc[:40], "device": "cpu"}),
    ):
        ens = flc.DiverseEnsemble(
            task="binary",
            preset="standard",
            nfold=3,
            num_boost_round=8,
            early_stopping_rounds=4,
            include_oblique=False,
            include_linear_trees=False,
            compression=comp,
            compression_kwargs=comp_kw,
            parse_datetimes="auto",
            device_type="cpu",
            base_params=bp,
            seed=0,
        ).fit(df_case, y)
        assert ens.datetime_cols_parsed_ == ["when"]
        preds = ens.predict(df_case.iloc[:20])
        assert preds.shape == (20,)
        assert np.all(np.isfinite(preds))
        restored = pickle.loads(pickle.dumps(ens))
        np.testing.assert_allclose(restored.predict(df_case.iloc[:20]), preds, rtol=1e-6, atol=1e-6)

    # Categorical date strings stay unparsed under compression="auto" + parse_datetimes="auto".
    df_cat_dt = base_df.copy()
    df_cat_dt["when"] = pd.Categorical(dates)
    ens_cat = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=8,
        early_stopping_rounds=4,
        include_oblique=False,
        include_linear_trees=False,
        compression="auto",
        parse_datetimes="auto",
        device_type="cpu",
        base_params=bp,
        seed=0,
    ).fit(df_cat_dt, y)
    assert ens_cat.datetime_cols_parsed_ == []
    assert np.all(np.isfinite(ens_cat.predict(df_cat_dt.iloc[:20])))

    # Nested L2 evaluation must actually run and apply the same string-only datetime policy as outer fit.
    n_nested = 320
    days_n = rng.integers(0, 500, size=n_nested)
    dates_n = [f"2024-{((int(d) // 28) % 12) + 1:02d}-{(int(d) % 28) + 1:02d}" for d in days_n]
    df_mixed_dt = pd.DataFrame(
        {
            "num0": rng.standard_normal(n_nested).astype(np.float32),
            "num1": rng.standard_normal(n_nested).astype(np.float32),
            "num2": rng.standard_normal(n_nested).astype(np.float32),
            "cat0": pd.Categorical([f"c_{k}" for k in rng.integers(0, 5, size=n_nested)]),
            "when": dates_n,
            "cat_when": pd.Categorical(dates_n),
        }
    )
    y_nested = ((days_n > 250).astype(np.float32) + 0.8 * df_mixed_dt["num0"].to_numpy() > 0.5).astype(np.float32)
    inner_clones: list[flc.DiverseEnsemble] = []
    ens_nested = flc.DiverseEnsemble(
        task="binary",
        specs=[
            flc.ModelSpec("d1a", {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.1}),
            flc.ModelSpec("d1b", {"max_depth": 2, "num_leaves": 4, "learning_rate": 0.08}),
        ],
        nfold=3,
        num_boost_round=10,
        early_stopping_rounds=4,
        include_oblique=False,
        include_linear_trees=False,
        meta_learner="gbdt_residual",
        l2_eval_mode="nested",
        compression="auto",
        parse_datetimes="auto",
        device_type="cpu",
        base_params=bp,
        seed=0,
    )
    orig_clone = ens_nested._clone_for_nested_l2

    def _spy_clone(*, inner_nfold: int, tr_idx: np.ndarray) -> flc.DiverseEnsemble:
        inner = orig_clone(inner_nfold=inner_nfold, tr_idx=tr_idx)
        inner_clones.append(inner)
        return inner

    ens_nested._clone_for_nested_l2 = _spy_clone  # type: ignore[method-assign]
    ens_nested.fit(df_mixed_dt, y_nested)
    assert ens_nested.l2_eval_mode_ == "nested"
    assert len(inner_clones) == 3
    for inner in inner_clones:
        assert inner.datetime_cols_parsed_ == ["when"]
    assert ens_nested.datetime_cols_parsed_ == ["when"]
    assert np.all(np.isfinite(ens_nested.predict(df_mixed_dt.iloc[:20])))
