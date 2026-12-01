# coding: utf-8
import filecmp
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pytest

import falcata as lgb

from .utils import np_assert_array_equal

pa = pytest.importorskip("pyarrow")


# ----------------------------------------------------------------------------------------------- #
#                                            UTILITIES                                            #
# ----------------------------------------------------------------------------------------------- #

_INTEGER_TYPES = [
    pa.int8(),
    pa.int16(),
    pa.int32(),
    pa.int64(),
    pa.uint8(),
    pa.uint16(),
    pa.uint32(),
    pa.uint64(),
]
_FLOAT_TYPES = [
    pa.float32(),
    pa.float64(),
]


def generate_simple_arrow_table(empty_chunks: bool = False) -> pa.Table:
    c: list[list[int]] = [[]] if empty_chunks else []
    columns = [
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.uint8()),
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.int8()),
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.uint16()),
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.int16()),
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.uint32()),
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.int32()),
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.uint64()),
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.int64()),
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.float32()),
        pa.chunked_array(c + [[1, 2, 3]] + c + [[4, 5]] + c, type=pa.float64()),
        pa.chunked_array(c + [[True, True, False]] + c + [[False, True]] + c, type=pa.bool_()),
    ]
    return pa.Table.from_arrays(columns, names=[f"col_{i}" for i in range(len(columns))])


def generate_nullable_arrow_table(dtype: Any) -> pa.Table:
    columns = [
        pa.chunked_array([[1, None, 3, 4, 5]], type=dtype),
        pa.chunked_array([[None, 2, 3, 4, 5]], type=dtype),
        pa.chunked_array([[1, 2, 3, 4, None]], type=dtype),
        pa.chunked_array([[None, None, None, None, None]], type=dtype),
    ]
    return pa.Table.from_arrays(columns, names=[f"col_{i}" for i in range(len(columns))])


def generate_dummy_arrow_table() -> pa.Table:
    col1 = pa.chunked_array([[1, 2, 3], [4, 5]], type=pa.uint8())
    col2 = pa.chunked_array([[0.5, 0.6], [0.1, 0.8, 1.5]], type=pa.float32())
    return pa.Table.from_arrays([col1, col2], names=["a", "b"])


def generate_random_arrow_table(
    num_columns: int,
    num_datapoints: int,
    seed: int,
    generate_nulls: bool = True,
    values: Optional[np.ndarray] = None,
) -> pa.Table:
    columns = [
        generate_random_arrow_array(num_datapoints, seed + i, generate_nulls=generate_nulls, values=values)
        for i in range(num_columns)
    ]
    names = [f"col_{i}" for i in range(num_columns)]
    return pa.Table.from_arrays(columns, names=names)


def generate_random_arrow_array(
    num_datapoints: int,
    seed: int,
    generate_nulls: bool = True,
    values: Optional[np.ndarray] = None,
) -> pa.ChunkedArray:
    generator = np.random.default_rng(seed)
    data = (
        generator.standard_normal(num_datapoints)
        if values is None
        else generator.choice(values, size=num_datapoints, replace=True)
    )

    # Set random nulls
    if generate_nulls:
        indices = generator.choice(len(data), size=num_datapoints // 10)
        data[indices] = None

    # Split data into <=2 random chunks
    split_points = np.sort(generator.choice(np.arange(1, num_datapoints), 2, replace=False))
    split_points = np.concatenate([[0], split_points, [num_datapoints]])
    chunks = [data[split_points[i] : split_points[i + 1]] for i in range(len(split_points) - 1)]
    chunks = [chunk for chunk in chunks if len(chunk) > 0]

    # Turn chunks into array
    return pa.chunked_array(chunks, type=pa.float32())


def dummy_dataset_params() -> Dict[str, Any]:
    return {
        "min_data_in_bin": 1,
        "min_data_in_leaf": 1,
    }


# ----------------------------------------------------------------------------------------------- #
#                                            UNIT TESTS                                           #
# ----------------------------------------------------------------------------------------------- #

# ------------------------------------------- DATASET ------------------------------------------- #


def assert_datasets_equal(tmp_path: Path, lhs: lgb.Dataset, rhs: lgb.Dataset):
    lhs._dump_text(tmp_path / "arrow.txt")
    rhs._dump_text(tmp_path / "pandas.txt")
    assert filecmp.cmp(tmp_path / "arrow.txt", tmp_path / "pandas.txt")


@pytest.mark.parametrize(
    ("arrow_table_fn", "dataset_params"),
    [  # Use lambda functions here to minimize memory consumption
        (generate_simple_arrow_table, dummy_dataset_params()),
        (lambda: generate_simple_arrow_table(empty_chunks=True), dummy_dataset_params()),
        (generate_dummy_arrow_table, dummy_dataset_params()),
        (lambda: generate_nullable_arrow_table(pa.float32()), dummy_dataset_params()),
        (lambda: generate_nullable_arrow_table(pa.int32()), dummy_dataset_params()),
        (lambda: generate_random_arrow_table(3, 1000, 42), {}),
        (lambda: generate_random_arrow_table(100, 10000, 43), {}),
    ],
)
def test_dataset_construct_fuzzy(tmp_path, arrow_table_fn, dataset_params):
    arrow_table = arrow_table_fn()

    arrow_dataset = lgb.Dataset(arrow_table, params=dataset_params)
    arrow_dataset.construct()

    pandas_dataset = lgb.Dataset(arrow_table.to_pandas(), params=dataset_params)
    pandas_dataset.construct()

    assert_datasets_equal(tmp_path, arrow_dataset, pandas_dataset)


def test_dataset_construct_fuzzy_boolean(tmp_path):
    boolean_data = generate_random_arrow_table(10, 10000, 42, generate_nulls=False, values=np.array([True, False]))

    float_schema = pa.schema([pa.field(f"col_{i}", pa.float32()) for i in range(len(boolean_data.columns))])
    float_data = boolean_data.cast(float_schema)

    arrow_dataset = lgb.Dataset(boolean_data)
    arrow_dataset.construct()

    pandas_dataset = lgb.Dataset(float_data.to_pandas())
    pandas_dataset.construct()

    assert_datasets_equal(tmp_path, arrow_dataset, pandas_dataset)


# -------------------------------------------- FIELDS ------------------------------------------- #


def test_dataset_construct_fields_fuzzy():
    arrow_table = generate_random_arrow_table(3, 1000, 42)
    arrow_labels = generate_random_arrow_array(1000, 42, generate_nulls=False)
    arrow_weights = generate_random_arrow_array(1000, 42, generate_nulls=False)
    arrow_groups = pa.chunked_array([[300, 400, 50], [250]], type=pa.int32())

    arrow_dataset = lgb.Dataset(arrow_table, label=arrow_labels, weight=arrow_weights, group=arrow_groups)
    arrow_dataset.construct()

    pandas_dataset = lgb.Dataset(
        arrow_table.to_pandas(),
        label=arrow_labels.to_numpy(),
        weight=arrow_weights.to_numpy(),
        group=arrow_groups.to_numpy(),
    )
    pandas_dataset.construct()

    # Check for equality
    for field in ("label", "weight", "group"):
        np_assert_array_equal(arrow_dataset.get_field(field), pandas_dataset.get_field(field), strict=True)
    np_assert_array_equal(arrow_dataset.get_label(), pandas_dataset.get_label(), strict=True)
    np_assert_array_equal(arrow_dataset.get_weight(), pandas_dataset.get_weight(), strict=True)


# -------------------------------------------- LABELS ------------------------------------------- #


@pytest.mark.parametrize(
    "label_data",
    [
        [[0, 1, 0, 0, 1]],
        [[0], [1, 0, 0, 1]],
        [[], [0], [1, 0, 0, 1]],
        [[0], [], [1, 0], [], [], [0, 1], []],
    ],
)
@pytest.mark.parametrize("arrow_type", _INTEGER_TYPES + _FLOAT_TYPES)
def test_dataset_construct_labels(label_data, arrow_type):
    data = generate_dummy_arrow_table()
    labels = pa.chunked_array(label_data, type=arrow_type)
    dataset = lgb.Dataset(data, label=labels, params=dummy_dataset_params())
    dataset.construct()

    expected = np.array([0, 1, 0, 0, 1], dtype=np.float32)
    np_assert_array_equal(expected, dataset.get_label(), strict=True)


@pytest.mark.parametrize(
    "label_data",
    [
        [[False, True, False, False, True]],
        [[False], [True, False, False, True]],
        [[], [False], [True, False, False, True]],
        [[False], [], [True, False], [], [], [False, True], []],
    ],
)
def test_dataset_construct_labels_boolean(label_data):
    data = generate_dummy_arrow_table()
    labels = pa.chunked_array(label_data, type=pa.bool_())
    dataset = lgb.Dataset(data, label=labels, params=dummy_dataset_params())
    dataset.construct()

    expected = np.array([0, 1, 0, 0, 1], dtype=np.float32)
    np_assert_array_equal(expected, dataset.get_label(), strict=True)


# ------------------------------------------- WEIGHTS ------------------------------------------- #


def test_dataset_construct_weights_none():
    data = generate_dummy_arrow_table()
    weight = pa.chunked_array([[1, 1, 1, 1, 1]])
    dataset = lgb.Dataset(data, weight=weight, params=dummy_dataset_params())
    dataset.construct()
    assert dataset.get_weight() is None
    assert dataset.get_field("weight") is None


@pytest.mark.parametrize(
    "weight_data",
    [
        [[3, 0.7, 1.5, 0.5, 0.1]],
        [[3], [0.7, 1.5, 0.5, 0.1]],
        [[], [3], [0.7, 1.5, 0.5, 0.1]],
        [[3], [0.7], [], [], [1.5, 0.5, 0.1], []],
    ],
)
@pytest.mark.parametrize("arrow_type", _FLOAT_TYPES)
def test_dataset_construct_weights(weight_data, arrow_type):
    data = generate_dummy_arrow_table()
    weights = pa.chunked_array(weight_data, type=arrow_type)
    dataset = lgb.Dataset(data, weight=weights, params=dummy_dataset_params())
    dataset.construct()

    expected = np.array([3, 0.7, 1.5, 0.5, 0.1], dtype=np.float32)
    np_assert_array_equal(expected, dataset.get_weight(), strict=True)


# -------------------------------------------- GROUPS ------------------------------------------- #


@pytest.mark.parametrize(
    "group_data",
    [
        [[2, 3]],
        [[2], [3]],
        [[], [2, 3]],
        [[2], [], [3], []],
    ],
)
@pytest.mark.parametrize("arrow_type", _INTEGER_TYPES)
def test_dataset_construct_groups(group_data, arrow_type):
    data = generate_dummy_arrow_table()
    groups = pa.chunked_array(group_data, type=arrow_type)
    dataset = lgb.Dataset(data, group=groups, params=dummy_dataset_params())
    dataset.construct()

    expected = np.array([0, 2, 5], dtype=np.int32)
    np_assert_array_equal(expected, dataset.get_field("group"), strict=True)


# ----------------------------------------- INIT SCORES ----------------------------------------- #


@pytest.mark.parametrize(
    "init_score_data",
    [
        [[0, 1, 2, 3, 3]],
        [[0, 1, 2], [3, 3]],
        [[], [0, 1, 2], [3, 3]],
        [[0, 1], [], [], [2], [3, 3], []],
    ],
)
@pytest.mark.parametrize("arrow_type", _INTEGER_TYPES + _FLOAT_TYPES)
def test_dataset_construct_init_scores_array(init_score_data, arrow_type):
    data = generate_dummy_arrow_table()
    init_scores = pa.chunked_array(init_score_data, type=arrow_type)
    dataset = lgb.Dataset(data, init_score=init_scores, params=dummy_dataset_params())
    dataset.construct()

    expected = np.array([0, 1, 2, 3, 3], dtype=np.float64)
    np_assert_array_equal(expected, dataset.get_init_score(), strict=True)


def test_dataset_construct_init_scores_table():
    data = generate_dummy_arrow_table()
    init_scores = pa.Table.from_arrays(
        [
            generate_random_arrow_array(5, seed=1, generate_nulls=False),
            generate_random_arrow_array(5, seed=2, generate_nulls=False),
            generate_random_arrow_array(5, seed=3, generate_nulls=False),
        ],
        names=["a", "b", "c"],
    )
    dataset = lgb.Dataset(data, init_score=init_scores, params=dummy_dataset_params())
    dataset.construct()

    actual = dataset.get_init_score()
    expected = init_scores.to_pandas().to_numpy().astype(np.float64)
    np_assert_array_equal(expected, actual, strict=True)


# ------------------------------------------ PREDICTION ----------------------------------------- #


def assert_equal_predict_arrow_pandas(booster: lgb.Booster, data: pa.Table):
    p_arrow = booster.predict(data)
    p_pandas = booster.predict(data.to_pandas())
    np_assert_array_equal(p_arrow, p_pandas, strict=True)

    p_raw_arrow = booster.predict(data, raw_score=True)
    p_raw_pandas = booster.predict(data.to_pandas(), raw_score=True)
    np_assert_array_equal(p_raw_arrow, p_raw_pandas, strict=True)

    p_leaf_arrow = booster.predict(data, pred_leaf=True)
    p_leaf_pandas = booster.predict(data.to_pandas(), pred_leaf=True)
    np_assert_array_equal(p_leaf_arrow, p_leaf_pandas, strict=True)

    p_pred_contrib_arrow = booster.predict(data, pred_contrib=True)
    p_pred_contrib_pandas = booster.predict(data.to_pandas(), pred_contrib=True)
    np_assert_array_equal(p_pred_contrib_arrow, p_pred_contrib_pandas, strict=True)

    p_first_iter_arrow = booster.predict(data, start_iteration=0, num_iteration=1, raw_score=True)
    p_first_iter_pandas = booster.predict(data.to_pandas(), start_iteration=0, num_iteration=1, raw_score=True)
    np_assert_array_equal(p_first_iter_arrow, p_first_iter_pandas, strict=True)


def test_predict_regression():
    data_float = generate_random_arrow_table(10, 10000, 42)
    data_bool = generate_random_arrow_table(1, 10000, 42, generate_nulls=False, values=np.array([True, False]))
    data = pa.Table.from_arrays(data_float.columns + data_bool.columns, names=data_float.schema.names + ["col_bool"])

    dataset = lgb.Dataset(
        data,
        label=generate_random_arrow_array(10000, 43, generate_nulls=False),
        params=dummy_dataset_params(),
    )
    booster = lgb.train(
        {"objective": "regression", "num_leaves": 7},
        dataset,
        num_boost_round=5,
    )
    assert_equal_predict_arrow_pandas(booster, data)


def test_predict_binary_classification():
    data = generate_random_arrow_table(10, 10000, 42)
    dataset = lgb.Dataset(
        data,
        label=generate_random_arrow_array(10000, 43, generate_nulls=False, values=np.arange(2)),
        params=dummy_dataset_params(),
    )
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 7},
        dataset,
        num_boost_round=5,
    )
    assert_equal_predict_arrow_pandas(booster, data)


def test_predict_multiclass_classification():
    data = generate_random_arrow_table(10, 10000, 42)
    dataset = lgb.Dataset(
        data,
        label=generate_random_arrow_array(10000, 43, generate_nulls=False, values=np.arange(5)),
        params=dummy_dataset_params(),
    )
    booster = lgb.train(
        {"objective": "multiclass", "num_leaves": 7, "num_class": 5},
        dataset,
        num_boost_round=5,
    )
    assert_equal_predict_arrow_pandas(booster, data)


def test_predict_ranking():
    data = generate_random_arrow_table(10, 10000, 42)
    dataset = lgb.Dataset(
        data,
        label=generate_random_arrow_array(10000, 43, generate_nulls=False, values=np.arange(4)),
        group=np.array([1000, 2000, 3000, 4000]),
        params=dummy_dataset_params(),
    )
    booster = lgb.train(
        {"objective": "lambdarank", "num_leaves": 7},
        dataset,
        num_boost_round=5,
    )
    assert_equal_predict_arrow_pandas(booster, data)


def test_arrow_feature_name_auto():
    data = generate_dummy_arrow_table()
    dataset = lgb.Dataset(
        data,
        label=pa.chunked_array([[0, 1, 0, 0, 1]]),
        params=dummy_dataset_params(),
        categorical_feature=["a"],
    )
    booster = lgb.train({"num_leaves": 7}, dataset, num_boost_round=5)
    assert booster.feature_name() == ["a", "b"]


def test_arrow_feature_name_manual():
    data = generate_dummy_arrow_table()
    dataset = lgb.Dataset(
        data,
        label=pa.chunked_array([[0, 1, 0, 0, 1]]),
        params=dummy_dataset_params(),
        feature_name=["c", "d"],
        categorical_feature=["c"],
    )
    booster = lgb.train({"num_leaves": 7}, dataset, num_boost_round=5)
    assert booster.feature_name() == ["c", "d"]


def pyarrow_array_equal(arr1: pa.ChunkedArray, arr2: pa.ChunkedArray) -> bool:
    """Similar to ``np.array_equal()``, but for ``pyarrow.Array`` objects.

    ``pyarrow.Array`` objects with identical values do not compare equal if any of those
    values are nulls. This function treats them as equal.
    """
    if len(arr1) != len(arr2):
        return False

    np1 = arr1.to_numpy()
    np2 = arr2.to_numpy()
    return np.array_equal(np1, np2, equal_nan=True)


def test_get_data_arrow_table():
    original_table = generate_simple_arrow_table()
    dataset = lgb.Dataset(original_table, free_raw_data=False)
    dataset.construct()

    returned_data = dataset.get_data()
    assert isinstance(returned_data, pa.Table)
    assert returned_data.schema == original_table.schema
    assert returned_data.shape == original_table.shape

    for column_name in original_table.column_names:
        original_column = original_table[column_name]
        returned_column = returned_data[column_name]

        assert original_column.type == returned_column.type
        assert original_column.num_chunks == returned_column.num_chunks
        assert pyarrow_array_equal(original_column, returned_column)

        for i in range(original_column.num_chunks):
            original_chunk_array = pa.chunked_array([original_column.chunk(i)])
            returned_chunk_array = pa.chunked_array([returned_column.chunk(i)])
            assert pyarrow_array_equal(original_chunk_array, returned_chunk_array)


def test_get_data_arrow_table_subset(rng):
    original_table = generate_random_arrow_table(num_columns=3, num_datapoints=1000, seed=42)
    dataset = lgb.Dataset(original_table, free_raw_data=False)
    dataset.construct()

    subset_size = 100
    used_indices = rng.choice(a=original_table.shape[0], size=subset_size, replace=False)
    used_indices = sorted(used_indices)

    subset_dataset = dataset.subset(used_indices).construct()
    expected_subset = original_table.take(used_indices)
    subset_data = subset_dataset.get_data()

    assert isinstance(subset_data, pa.Table)
    assert subset_data.schema == expected_subset.schema
    assert subset_data.shape == expected_subset.shape
    assert len(subset_data) == len(used_indices)
    assert subset_data.shape == (subset_size, 3)

    for column_name in expected_subset.column_names:
        expected_col = expected_subset[column_name]
        returned_col = subset_data[column_name]
        assert expected_col.type == returned_col.type
        assert pyarrow_array_equal(expected_col, returned_col)


def test_dataset_with_reference_rejects_extra_arrow_columns(rng):
    # each Arrow column is pushed as the reference's column of the same index: a column past the
    # reference's features used to write outside its feature maps (heap-buffer-overflow)
    X = rng.normal(size=(100, 3))
    reference = lgb.Dataset(X, label=X[:, 0], free_raw_data=False).construct()
    wider = pa.table({f"c{i}": rng.normal(size=50) for i in range(4)})
    valid = lgb.Dataset(wider, label=np.zeros(50), reference=reference)
    with pytest.raises(lgb.basic.FalcataError, match=r"number of columns in the Arrow data \(4\) is not the same"):
        valid.construct()

    # the same number of columns still works, and bins the values like the reference does
    same = pa.table({f"c{i}": X[:50, i] for i in range(3)})
    valid = lgb.Dataset(same, label=np.zeros(50), reference=reference).construct()
    assert valid.num_feature() == 3
    expected = lgb.Dataset(X[:50], label=np.zeros(50), reference=reference).construct()
    assert valid.feature_num_bin(0) == expected.feature_num_bin(0)


@pytest.mark.parametrize("linear_tree", [False, True])
def test_arrow_direct_multichunk_sliced_nulls_and_lut_parity(tmp_path, linear_tree):
    rng = np.random.default_rng(2026)
    n = 1200  # > 512 so 8-bit/bool LUT path engages
    m = n + 31
    mask = rng.random(m) < 0.08
    f32 = rng.standard_normal(m).astype(np.float32)
    f64 = rng.standard_normal(m).astype(np.float64)
    i8 = rng.integers(-60, 60, size=m, dtype=np.int8)
    u8 = rng.integers(0, 200, size=m, dtype=np.uint8)
    b = rng.integers(0, 2, size=m).astype(bool)
    const_col = np.full(m, 7.0, dtype=np.float32)
    tbl = pa.table(
        {
            "f32_null": pa.array(f32, mask=mask),
            "f64_null": pa.array(f64, mask=mask),
            "i8_null": pa.array(i8, mask=mask),
            "u8_null": pa.array(u8, mask=mask),
            "b_null": pa.array(b, mask=mask),
            "i8_clean": pa.array(i8),
            "b_clean": pa.array(b),
            "const": pa.array(const_col),
        }
    )
    sliced = pa.concat_tables([tbl.slice(13, 401), tbl.slice(13 + 401, n - 401)])
    X_np = np.column_stack([col.to_numpy(zero_copy_only=False).astype(np.float64) for col in sliced.columns])
    y = rng.standard_normal(n).astype(np.float32)
    params = {"verbosity": -1, "num_threads": 4, "linear_tree": linear_tree}
    ds_arrow = lgb.Dataset(sliced, label=y, params=params).construct()
    ds_np = lgb.Dataset(X_np, label=y, feature_name=sliced.column_names, params=params).construct()
    p_a = tmp_path / "arrow.bin"
    p_n = tmp_path / "np.bin"
    ds_arrow.save_binary(p_a)
    ds_np.save_binary(p_n)
    assert p_a.read_bytes() == p_n.read_bytes()


def test_arrow_short_wide_group_parallel_efb_and_reference(tmp_path):
    rng = np.random.default_rng(77)
    # 120 rows < 4 * 64, 32 columns >= 4 -> exercises group-parallel branch + LUT-disabled path
    # plus mutually exclusive sparse one-hot columns (EFB bundling + SparseBin) and 16/32/64-bit ints.
    n = 120
    cols = {}
    mask = rng.random(n) < 0.1
    # 12 mutually exclusive sparse one-hot features -> EFB bundles
    for k in range(12):
        arr = np.where((np.arange(n) % 12) == k, np.float32(1 + (k % 3)), np.float32(0.0))
        cols[f"oh{k}"] = pa.array(arr)
    # Sparse conflicting pair + multi-type columns with nulls
    cols["i8"] = pa.array(rng.integers(-50, 50, size=n, dtype=np.int8), mask=mask)
    cols["u8"] = pa.array(rng.integers(0, 100, size=n, dtype=np.uint8), mask=mask)
    cols["b0"] = pa.array(rng.integers(0, 2, size=n).astype(bool), mask=mask)
    cols["i16"] = pa.array(rng.integers(-1000, 1000, size=n, dtype=np.int16), mask=mask)
    cols["i32"] = pa.array(rng.integers(-100000, 100000, size=n, dtype=np.int32), mask=mask)
    cols["i64"] = pa.array(rng.integers(-1000000, 1000000, size=n, dtype=np.int64), mask=mask)
    cols["u16"] = pa.array(rng.integers(0, 1000, size=n, dtype=np.uint16), mask=mask)
    cols["u32"] = pa.array(rng.integers(0, 100000, size=n, dtype=np.uint32), mask=mask)
    cols["u64"] = pa.array(rng.integers(0, 1000000, size=n, dtype=np.uint64), mask=mask)
    for k in range(11):
        cols[f"d{k}"] = pa.array(rng.standard_normal(n).astype(np.float32))
    tbl = pa.table(cols)
    X_np = np.column_stack([col.to_numpy(zero_copy_only=False).astype(np.float64) for col in tbl.columns])
    y = rng.standard_normal(n).astype(np.float32)
    params = {"verbosity": -1, "num_threads": 4, "min_data_in_bin": 1}
    ds_a = lgb.Dataset(tbl, label=y, params=params).construct()
    ds_n = lgb.Dataset(X_np, label=y, feature_name=tbl.column_names, params=params).construct()
    pa_bin = tmp_path / "sw_a.bin"
    np_bin = tmp_path / "sw_n.bin"
    ds_a.save_binary(pa_bin)
    ds_n.save_binary(np_bin)
    assert pa_bin.read_bytes() == np_bin.read_bytes()

    # Reference (validation) dataset path
    va = lgb.Dataset(tbl, label=y, reference=ds_a, params=params).construct()
    vn = lgb.Dataset(X_np, label=y, reference=ds_n, params=params).construct()
    va_bin = tmp_path / "val_a.bin"
    vn_bin = tmp_path / "val_n.bin"
    va.save_binary(va_bin)
    vn.save_binary(vn_bin)
    assert va_bin.read_bytes() == vn_bin.read_bytes()


def test_predict_arrow_direct_columnar_edge_cases(rng):
    n_train = 256
    X_train = rng.normal(size=(n_train, 11))
    y_train = (X_train[:, 0] - 0.3 * X_train[:, 1] + rng.normal(scale=0.2, size=n_train) > 0).astype(np.int32)
    bst = lgb.train(
        {"objective": "binary", "num_leaves": 15, "verbose": -1, "num_threads": 2, "seed": 11},
        lgb.Dataset(X_train, y_train),
        num_boost_round=10,
    )
    y_mc = rng.integers(0, 3, size=n_train).astype(np.int32)
    bst_mc = lgb.train(
        {"objective": "multiclass", "num_class": 3, "num_leaves": 15, "verbose": -1, "num_threads": 2, "seed": 12},
        lgb.Dataset(X_train, y_mc),
        num_boost_round=6,
    )

    n = 150
    all_types = [
        pa.int8(),
        pa.int16(),
        pa.int32(),
        pa.int64(),
        pa.uint8(),
        pa.uint16(),
        pa.uint32(),
        pa.uint64(),
        pa.float32(),
        pa.float64(),
        pa.bool_(),
    ]

    def _make_chunk(nrows, seed):
        r = np.random.default_rng(seed)
        cols = []
        for tp in all_types:
            if nrows == 0:
                cols.append(pa.array([], type=tp))
                continue
            mask = r.random(nrows) < 0.1
            if tp == pa.bool_():
                vals = r.integers(0, 2, size=nrows) == 1
            elif pa.types.is_floating(tp):
                vals = r.normal(size=nrows)
            else:
                vals = r.integers(0, 50, size=nrows)
            cols.append(pa.array(vals, type=tp, mask=mask))
        return pa.table(cols, names=[f"c{j}" for j in range(11)])

    def _table_to_f64(t):
        return np.column_stack(
            [t.column(j).cast(pa.float64()).to_numpy(zero_copy_only=False) for j in range(t.num_columns)]
        )

    tbl = pa.concat_tables([_make_chunk(0, 1), _make_chunk(53, 2), _make_chunk(0, 3), _make_chunk(97, 4)])
    assert len(tbl) == n
    for t in [tbl, tbl.slice(19, 100)]:
        arr_ref = _table_to_f64(t)
        for kwargs in [
            {},
            {"raw_score": True},
            {"pred_leaf": True},
            {"pred_contrib": True},
            {"pred_early_stop": True, "pred_early_stop_freq": 3, "pred_early_stop_margin": 0.5},
        ]:
            np_assert_array_equal(bst.predict(t, **kwargs), bst.predict(arr_ref, **kwargs), strict=True)
        np_assert_array_equal(
            bst_mc.predict(t, pred_contrib=True), bst_mc.predict(arr_ref, pred_contrib=True), strict=True
        )

    # Fewer and extra columns with predict_disable_shape_check=True
    short_tbl = tbl.select([f"c{j}" for j in range(6)])
    with pytest.raises(lgb.basic.FalcataError, match="number of features in data"):
        bst.predict(short_tbl)
    np_assert_array_equal(
        bst.predict(short_tbl, predict_disable_shape_check=True),
        bst.predict(_table_to_f64(short_tbl), predict_disable_shape_check=True),
        strict=True,
    )
    wide_tbl = tbl.append_column("extra", pa.array(np.ones(n, dtype=np.float64)))
    np_assert_array_equal(
        bst.predict(wide_tbl, predict_disable_shape_check=True),
        bst.predict(_table_to_f64(wide_tbl), predict_disable_shape_check=True),
        strict=True,
    )

    # Unsupported Arrow column type must fail cleanly
    bad_tbl = tbl.set_column(0, "c0", pa.array([f"s{i}" for i in range(n)], type=pa.string()))
    with pytest.raises(lgb.basic.FalcataError, match="Unsupported Arrow type"):
        bst.predict(bad_tbl)

    # 0-row Arrow table
    empty_tbl = _make_chunk(0, 5)
    assert len(bst.predict(empty_tbl)) == 0
