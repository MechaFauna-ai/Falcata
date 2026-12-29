"""Validate per-tree FALB slice bounds, offset ordering, and optional sections."""

import struct
from pathlib import Path

import numpy as np
import pytest

import falcata as flc

_HEADER_SIZE = 32
_SECTION_ENTRY_SIZE = 40
_TREE_RECORD_SIZE = 56

_FLAG_HAS_STATS = 1 << 0
_FLAG_HAS_DIAGNOSTICS = 1 << 1

_SEC_TREE_INDEX = 2
_SEC_LEAF_VALUE = 10
_SEC_STATS = 13
_SEC_DIAGNOSTICS = 14
_SEC_OBLIQUE_TREE_COUNTS = 15
_SEC_OBLIQUE_BOUNDARIES = 16
_SEC_LINEAR_LEAF_NUM_FEATS = 22
_SEC_LINEAR_COEFFS = 24

_REC_NUM_LEAVES = 0
_REC_NUM_CAT = 4
_REC_NODE_OFFSET = 16
_REC_LEAF_OFFSET = 24

_FIXTURE_DIR = Path(__file__).resolve().parents[1] / "gates" / "falb_fixtures"


def _section_table(data: bytes) -> dict[int, tuple[int, int, int, int, int, int, int]]:
    num_sections = struct.unpack_from("<I", data, 24)[0]
    table = {}
    for i in range(num_sections):
        entry_off = _HEADER_SIZE + i * _SECTION_ENTRY_SIZE
        sid, dtype, codec, shuffle, offset, stored_len, raw_len = struct.unpack_from("<IIIIQQQ", data, entry_off)
        table[sid] = (entry_off, dtype, codec, shuffle, offset, stored_len, raw_len)
    return table


def _tree_records(data: bytes) -> tuple[int, list[tuple[int, int, int, int, int, int, int, int, float]]]:
    _, _, codec, _, offset, stored_len, _ = _section_table(data)[_SEC_TREE_INDEX]
    assert codec == 0
    num_trees = struct.unpack_from("<Q", data, 16)[0]
    assert stored_len == num_trees * _TREE_RECORD_SIZE
    records = [struct.unpack_from("<IIiIQQQQd", data, offset + i * _TREE_RECORD_SIZE) for i in range(num_trees)]
    return offset, records


def _set_tree_field(data: bytearray, tree_index_off: int, tree_idx: int, field_off: int, fmt: str, value: int) -> None:
    struct.pack_into(f"<{fmt}", data, tree_index_off + tree_idx * _TREE_RECORD_SIZE + field_off, value)


def _drop_section(data: bytes, section_id: int) -> bytes:
    """Remove one section table entry without altering the remaining payloads."""
    num_sections = struct.unpack_from("<I", data, 24)[0]
    payloads = []
    for i in range(num_sections):
        entry_off = _HEADER_SIZE + i * _SECTION_ENTRY_SIZE
        sid, dtype, codec, shuffle, offset, stored_len, raw_len = struct.unpack_from("<IIIIQQQ", data, entry_off)
        if sid != section_id:
            payloads.append((sid, dtype, codec, shuffle, data[offset : offset + stored_len], raw_len))
    assert len(payloads) == num_sections - 1
    out_fixed = bytearray(data[:_HEADER_SIZE])
    struct.pack_into("<I", out_fixed, 24, len(payloads))
    table_bytes = bytearray(len(payloads) * _SECTION_ENTRY_SIZE)
    body = bytearray()
    cur = _HEADER_SIZE + len(table_bytes)
    for i, (sid, dtype, codec, shuffle, payload, raw_len) in enumerate(payloads):
        pad = (-cur) % 8
        if pad:
            body.extend(b"\x00" * pad)
            cur += pad
        struct.pack_into(
            "<IIIIQQQ",
            table_bytes,
            i * _SECTION_ENTRY_SIZE,
            sid,
            dtype,
            codec,
            shuffle,
            cur,
            len(payload),
            raw_len,
        )
        body.extend(payload)
        cur += len(payload)
    return bytes(out_fixed + table_bytes + body)


def _rewrite_section_payload(data: bytes, section_id: int, new_payload: bytes) -> bytes:
    """Replace one raw section's payload, relocating it to the end of the buffer."""
    table = _section_table(data)
    entry_off, dtype, codec, shuffle, _, _, _ = table[section_id]
    assert codec == 0
    out = bytearray(data)
    pad = (-len(out)) % 8
    if pad:
        out.extend(b"\x00" * pad)
    new_off = len(out)
    out.extend(new_payload)
    struct.pack_into(
        "<IIIIQQQ",
        out,
        entry_off,
        section_id,
        dtype,
        codec,
        shuffle,
        new_off,
        len(new_payload),
        len(new_payload),
    )
    return bytes(out)


def _train_regression(num_boost_round: int = 3, num_leaves: int = 4, min_data_in_leaf: int = 5):
    rng = np.random.default_rng(7)
    x = rng.standard_normal((120, 4))
    y = x[:, 0] * 2.0 - x[:, 1] + 0.1 * rng.standard_normal(120)
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "num_leaves": num_leaves,
        "min_data_in_leaf": min_data_in_leaf,
        "num_threads": 1,
        "seed": 7,
        "deterministic": True,
        "verbosity": -1,
    }
    return flc.train(params, flc.Dataset(x, label=y), num_boost_round=num_boost_round), x


def _train_categorical():
    rng = np.random.default_rng(11)
    x = np.column_stack([rng.integers(0, 6, size=120).astype(float), rng.standard_normal(120)])
    y = (x[:, 0] == 1).astype(float) + 0.5 * x[:, 1]
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "num_leaves": 4,
        "min_data_in_leaf": 4,
        "cat_smooth": 0,
        "cat_l2": 0,
        "max_cat_to_onehot": 16,
        "num_threads": 1,
        "seed": 11,
        "verbosity": -1,
    }
    return flc.train(params, flc.Dataset(x, label=y, categorical_feature=[0]), num_boost_round=2), x


def _train_linear():
    rng = np.random.default_rng(13)
    x = rng.uniform(-2.0, 2.0, size=(200, 4))
    y = 3.0 * x[:, 0] + np.abs(x[:, 1]) + 0.05 * rng.standard_normal(200)
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "linear_tree": True,
        "num_leaves": 4,
        "min_data_in_leaf": 15,
        "linear_lambda": 0.05,
        "num_threads": 1,
        "seed": 13,
        "verbosity": -1,
    }
    return flc.train(params, flc.Dataset(x, label=y, params={"linear_tree": True}), num_boost_round=2), x


def _train_oblique():
    rng = np.random.default_rng(17)
    x = rng.standard_normal((240, 6))
    y = 2.0 * (x[:, 0] + x[:, 1]) - (x[:, 2] - x[:, 3]) + 0.05 * rng.standard_normal(240)
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "split_axis": "sparse_oblique",
        "sparse_oblique_num_projections_exponent": 1.3,
        "num_leaves": 4,
        "min_data_in_leaf": 10,
        "num_threads": 1,
        "seed": 17,
        "verbosity": -1,
    }
    # Constructed before training, so it must name the device: unset, it is laid out for CUDA where a GPU is present.
    ds_params = {"device_type": "cpu", "min_data_in_leaf": 10, "split_axis": "sparse_oblique"}
    ds = flc.Dataset(x, label=y, params=ds_params).construct()
    return flc.train(params, ds, num_boost_round=2), x


def _train_vector_leaf():
    rng = np.random.default_rng(19)
    x = rng.standard_normal((160, 4))
    y = np.column_stack([x[:, 0] * 1.5 - x[:, 1], -x[:, 0] + 0.7 * x[:, 2]])
    params = {
        "objective": "multi_regression",
        "num_class": 2,
        "device_type": "cpu",
        "tree_mode": "vector_leaf",
        "num_leaves": 4,
        "min_data_in_leaf": 10,
        "num_threads": 1,
        "seed": 19,
        "verbosity": -1,
    }
    return flc.train(params, flc.Dataset(x, label=y), num_boost_round=2), x


def _train_pgbm():
    rng = np.random.default_rng(23)
    x = rng.standard_normal((160, 4))
    y = x[:, 0] - 0.5 * x[:, 1] + 0.1 * rng.standard_normal(160)
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "pgbm_leaf_variance": True,
        "pgbm_tree_correlation": 0.1,
        "num_leaves": 4,
        "min_data_in_leaf": 10,
        "num_threads": 1,
        "seed": 23,
        "verbosity": -1,
    }
    return flc.train(params, flc.Dataset(x, label=y), num_boost_round=2), x


def _train_mixed_constant():
    rng = np.random.default_rng(29)
    x = rng.standard_normal((200, 4))
    y = (x[:, 0] > 0).astype(float)
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "device_type": "cpu",
        "num_leaves": 8,
        "min_data_in_leaf": 5,
        "num_threads": 1,
        "seed": 29,
        "verbosity": -1,
    }
    return flc.train(params, flc.Dataset(x, label=y), num_boost_round=3), x


@pytest.mark.parametrize("compress_level", [0, 6])
@pytest.mark.parametrize(
    ("with_stats", "with_diagnostics"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_well_formed_regression_roundtrip(compress_level, with_stats, with_diagnostics):
    bst, x = _train_regression()
    blob = bst.model_to_binary(
        with_stats=with_stats,
        with_diagnostics=with_diagnostics,
        compress_level=compress_level,
    )
    loaded = flc.Booster(model_bin=blob)
    np.testing.assert_array_equal(loaded.predict(x), bst.predict(x))
    if with_stats:
        np.testing.assert_allclose(
            loaded.predict(x[:8], pred_contrib=True),
            bst.predict(x[:8], pred_contrib=True),
            atol=1e-9,
        )
    if with_diagnostics:
        np.testing.assert_array_equal(
            loaded.feature_importance(importance_type="gain"),
            bst.feature_importance(importance_type="gain"),
        )


def test_well_formed_variants_roundtrip():
    for builder in (_train_categorical, _train_linear, _train_oblique, _train_vector_leaf, _train_mixed_constant):
        bst, x = builder()
        for level in (0, 6):
            blob = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=level)
            loaded = flc.Booster(model_bin=blob)
            np.testing.assert_array_equal(loaded.predict(x), bst.predict(x))
    bst_pgbm, x_pgbm = _train_pgbm()
    mu_ref, var_ref = bst_pgbm.predict_pgbm(x_pgbm, device="cpu")
    for level in (0, 6):
        blob = bst_pgbm.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=level)
        loaded = flc.Booster(model_bin=blob)
        mu, var = loaded.predict_pgbm(x_pgbm, device="cpu")
        np.testing.assert_array_equal(mu, mu_ref)
        np.testing.assert_array_equal(var, var_ref)


def test_well_formed_constant_and_empty_optional_sections():
    bst, x = _train_regression(num_boost_round=2, num_leaves=4, min_data_in_leaf=500)
    assert all(t["tree_structure"].get("leaf_value") is not None for t in bst.dump_model()["tree_info"])
    for level in (0, 6):
        blob = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=level)
        loaded = flc.Booster(model_bin=blob)
        np.testing.assert_array_equal(loaded.predict(x), bst.predict(x))


def test_frozen_fixtures_load_and_match():
    for meta in sorted(_FIXTURE_DIR.glob("*/meta.json")):
        d = meta.parent
        x = np.load(d / "X.npy")
        want = np.load(d / "preds.npy")
        got = flc.Booster(model_file=str(d / "model.falb")).predict(x)
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=0)


def test_oversized_stats_and_diagnostics_still_load_valid_offsets():
    bst, x = _train_regression()
    blob = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    table = _section_table(blob)
    for sid in (_SEC_STATS, _SEC_DIAGNOSTICS):
        _, _, _, _, off, slen, _ = table[sid]
        padded = _rewrite_section_payload(blob, sid, blob[off : off + slen] + b"\x00" * 32)
        loaded = flc.Booster(model_bin=padded)
        np.testing.assert_array_equal(loaded.predict(x), bst.predict(x))


@pytest.mark.parametrize(
    ("tree_idx", "field_off", "value_fn"),
    [
        # Cross-array read: leaf_offset enters leaf_count in kSecStats.
        (0, _REC_LEAF_OFFSET, lambda nl, nn: nl - 1),
        # Non-zero start / overlap for tree 0.
        (0, _REC_LEAF_OFFSET, lambda nl, nn: 1),
        (0, _REC_NODE_OFFSET, lambda nl, nn: 1),
        # Cross-array read: node_offset enters internal_count / internal_value.
        (0, _REC_NODE_OFFSET, lambda nl, nn: nn),
        # Decreasing offsets on tree 1.
        (1, _REC_LEAF_OFFSET, lambda nl, nn: 0),
        (1, _REC_NODE_OFFSET, lambda nl, nn: 0),
        # Overflow in offset * sizeof(float) / sizeof(double) / offset + count.
        (0, _REC_LEAF_OFFSET, lambda nl, nn: 1 << 62),
        (0, _REC_LEAF_OFFSET, lambda nl, nn: 1 << 61),
        (0, _REC_LEAF_OFFSET, lambda nl, nn: (1 << 64) - 1),
        (0, _REC_NODE_OFFSET, lambda nl, nn: 1 << 62),
        (0, _REC_NODE_OFFSET, lambda nl, nn: 1 << 61),
        (0, _REC_NODE_OFFSET, lambda nl, nn: (1 << 64) - 1),
    ],
)
def test_corrupt_tree_offsets_rejected(tree_idx, field_off, value_fn):
    bst, _ = _train_regression()
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    idx_off, recs = _tree_records(raw)
    total_leaves = sum(r[0] for r in recs)
    total_nodes = sum(r[0] - 1 for r in recs)
    mutated = bytearray(raw)
    _set_tree_field(mutated, idx_off, tree_idx, field_off, "Q", value_fn(total_leaves, total_nodes))
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=bytes(mutated))


@pytest.mark.parametrize(
    ("field_off", "offset_fn"),
    [(_REC_LEAF_OFFSET, lambda nl, nn: nl - 1), (_REC_NODE_OFFSET, lambda nl, nn: nn)],
)
def test_cross_array_stats_and_diagnostics_even_with_oversized_core_sections(field_off, offset_fn):
    """With core leaf_value/node sections padded, only sub-array slice bounds catch cross-array reads."""
    bst, _ = _train_regression()
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    padded = raw
    for sid in (3, 4, 7, 8, 9, _SEC_LEAF_VALUE, _SEC_STATS, _SEC_DIAGNOSTICS):
        _, _, _, _, off, slen, _ = _section_table(padded)[sid]
        padded = _rewrite_section_payload(padded, sid, padded[off : off + slen] + b"\x00" * 64)
    idx_off, recs = _tree_records(padded)
    total_leaves = sum(r[0] for r in recs)
    total_nodes = sum(r[0] - 1 for r in recs)

    mutated = bytearray(padded)
    _set_tree_field(mutated, idx_off, 0, field_off, "Q", offset_fn(total_leaves, total_nodes))
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=bytes(mutated))


def test_num_cat_exceeding_internal_nodes_with_padded_cat_section_rejected():
    bst, _ = _train_categorical()
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    _, _, _, _, cb_off, cb_len, _ = _section_table(raw)[11]
    padded = _rewrite_section_payload(raw, 11, raw[cb_off : cb_off + cb_len] + b"\x00" * 32)
    idx_off, recs = _tree_records(padded)
    mutated = bytearray(padded)
    _set_tree_field(mutated, idx_off, 0, _REC_NUM_CAT, "I", recs[0][0])
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=bytes(mutated))


def test_oblique_count_exceeding_internal_nodes_with_padded_section_rejected():
    bst, _ = _train_oblique()
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    _, _, _, _, oc_off, oc_len, _ = _section_table(raw)[_SEC_OBLIQUE_TREE_COUNTS]
    _, _, _, _, ob_off, ob_len, _ = _section_table(raw)[_SEC_OBLIQUE_BOUNDARIES]
    padded = _rewrite_section_payload(raw, _SEC_OBLIQUE_BOUNDARIES, raw[ob_off : ob_off + ob_len] + b"\x00" * 64)
    _, recs = _tree_records(padded)
    bad_oc = bytearray(padded[oc_off : oc_off + oc_len])
    struct.pack_into("<I", bad_oc, 0, recs[0][0])
    mutated = _rewrite_section_payload(padded, _SEC_OBLIQUE_TREE_COUNTS, bytes(bad_oc))
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=mutated)


def test_constant_tree_nonzero_node_offset_rejected():
    bst, _ = _train_regression(num_boost_round=2, num_leaves=4, min_data_in_leaf=500)
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    idx_off, recs = _tree_records(raw)
    assert all(r[0] == 1 for r in recs)
    mutated = bytearray(raw)
    _set_tree_field(mutated, idx_off, 0, _REC_NODE_OFFSET, "Q", 1)
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=bytes(mutated))


@pytest.mark.parametrize(
    ("field_off", "value"),
    [
        (_REC_NUM_LEAVES, 0x80000000),
        (_REC_NUM_CAT, 0x80000000),
    ],
)
def test_negative_after_int_cast_counts_rejected(field_off, value):
    bst, _ = _train_regression()
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    idx_off, _ = _tree_records(raw)
    mutated = bytearray(raw)
    _set_tree_field(mutated, idx_off, 0, field_off, "I", value)
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=bytes(mutated))


def test_num_cat_exceeding_internal_nodes_rejected():
    bst, _ = _train_categorical()
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    idx_off, recs = _tree_records(raw)
    mutated = bytearray(raw)
    _set_tree_field(mutated, idx_off, 0, _REC_NUM_CAT, "I", recs[0][0])
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=bytes(mutated))


def test_oblique_counts_and_boundaries_rejected():
    bst, _ = _train_oblique()
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    table = _section_table(raw)
    _, _, _, _, oc_off, oc_len, _ = table[_SEC_OBLIQUE_TREE_COUNTS]
    _, recs = _tree_records(raw)

    for bad_count in (0x80000000, recs[0][0]):
        bad_oc = bytearray(raw[oc_off : oc_off + oc_len])
        struct.pack_into("<I", bad_oc, 0, bad_count)
        mutated = _rewrite_section_payload(raw, _SEC_OBLIQUE_TREE_COUNTS, bytes(bad_oc))
        with pytest.raises(flc.basic.FalcataError, match="FALB:"):
            flc.Booster(model_bin=mutated)

    _, _, _, _, ob_off, ob_len, _ = table[_SEC_OBLIQUE_BOUNDARIES]
    bad_ob = bytearray(raw[ob_off : ob_off + ob_len])
    nob = struct.unpack_from("<I", raw, oc_off)[0]
    if nob > 0:
        struct.pack_into("<I", bad_ob, nob * 4, 0x7FFFFFFF)
        mutated = _rewrite_section_payload(raw, _SEC_OBLIQUE_BOUNDARIES, bytes(bad_ob))
        with pytest.raises(flc.basic.FalcataError, match="FALB:"):
            flc.Booster(model_bin=mutated)


def test_linear_term_count_exceeding_coeffs_rejected():
    bst, _ = _train_linear()
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    table = _section_table(raw)
    _, _, _, _, ln_off, ln_len, _ = table[_SEC_LINEAR_LEAF_NUM_FEATS]
    _, _, _, _, lc_off, lc_len, _ = table[_SEC_LINEAR_COEFFS]
    # Shorten only linear_coeffs by one double so linear_features still has room.
    if lc_len >= 8:
        mutated = _rewrite_section_payload(raw, _SEC_LINEAR_COEFFS, raw[lc_off : lc_off + lc_len - 8])
        with pytest.raises(flc.basic.FalcataError, match="FALB:"):
            flc.Booster(model_bin=mutated)
    # Bump first leaf's term count past both sections.
    bad_ln = bytearray(raw[ln_off : ln_off + ln_len])
    struct.pack_into("<I", bad_ln, 0, struct.unpack_from("<I", bad_ln, 0)[0] + 1000)
    mutated = _rewrite_section_payload(raw, _SEC_LINEAR_LEAF_NUM_FEATS, bytes(bad_ln))
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=mutated)


@pytest.mark.parametrize("section_id", [_SEC_STATS, _SEC_DIAGNOSTICS])
def test_missing_or_truncated_optional_sections_rejected(section_id):
    bst, _ = _train_regression()
    raw = bst.model_to_binary(with_stats=True, with_diagnostics=True, compress_level=0)
    flags = struct.unpack_from("<Q", raw, 8)[0]
    if section_id == _SEC_STATS:
        assert flags & _FLAG_HAS_STATS
    else:
        assert flags & _FLAG_HAS_DIAGNOSTICS

    missing = _drop_section(raw, section_id)
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=missing)

    _, _, _, _, off, slen, _ = _section_table(raw)[section_id]
    short = _rewrite_section_payload(raw, section_id, raw[off : off + slen - 1])
    with pytest.raises(flc.basic.FalcataError, match="FALB:"):
        flc.Booster(model_bin=short)
