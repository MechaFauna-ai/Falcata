"""Data and fits of the ensemble parity recorder.

The sizes, counts and list of fits are fixed by the design of the move of the
ensemble logic into the engine; later steps of that move do not change them.
"""

from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp


class Data(NamedTuple):
    """One generated dataset."""

    X: Any
    y: np.ndarray
    task: str
    num_class: Optional[int] = None


def _frame(rng: np.random.Generator, n: int, n_num: int, levels: List[int], missing: List[float]) -> pd.DataFrame:
    num = rng.standard_normal((n, n_num))
    for j, rate in enumerate(missing):
        num[rng.random(n) < rate, j] = np.nan
    df = pd.DataFrame(num, columns=[f"num{j}" for j in range(n_num)])
    for j, k in enumerate(levels):
        df[f"cat{j}"] = pd.Categorical.from_codes(rng.integers(0, k, n), categories=[f"v{i}" for i in range(k)])
    return df


def _signal(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    z = np.zeros(len(df))
    for name in df.columns:
        col = df[name]
        if isinstance(col.dtype, pd.CategoricalDtype):
            z += 0.6 * rng.standard_normal(len(col.cat.categories))[col.cat.codes.to_numpy()]
        elif col.dtype.kind == "f":
            z += rng.standard_normal() * 0.3 * np.nan_to_num(col.to_numpy())
    z += 0.5 * np.nan_to_num(df["num0"].to_numpy() * df["num1"].to_numpy())
    return (z - z.mean()) / z.std()


def binary_balanced() -> Data:
    rng = np.random.default_rng(101)
    n = 8000
    df = _frame(rng, n, 20, [2, 2, 5, 20, 100, 400], [0.05, 0.2, 0.6])
    z = _signal(df, rng)
    days = rng.integers(0, 730, n)
    df["when"] = (pd.Timestamp("2024-01-01") + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
    z += 0.5 * np.sin(2 * np.pi * days / 365.0)
    y = (z + rng.standard_normal(n) > 0).astype(np.float32)
    # 20 numeric + 6 categorical + 1 datetime, padded to 30 columns with noise.
    for j in range(20, 23):
        df[f"num{j}"] = rng.standard_normal(n)
    return Data(df, y, "binary")


def binary_rare() -> Data:
    rng = np.random.default_rng(102)
    n = 3000
    df = _frame(rng, n, 16, [2, 2, 5, 20, 100, 400], [0.05, 0.2, 0.6])
    z = _signal(df, rng)
    days = rng.integers(0, 730, n)
    df["when"] = (pd.Timestamp("2024-01-01") + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
    for j in range(16, 18):
        df[f"num{j}"] = rng.standard_normal(n)
    score = z + rng.standard_normal(n)
    y = (score > np.quantile(score, 0.97)).astype(np.float32)
    return Data(df, y, "binary")


def regression_skewed() -> Data:
    rng = np.random.default_rng(103)
    n = 12000
    df = _frame(rng, n, 17, [3, 12, 60], [0.1, 0.3])
    y = np.exp(_signal(df, rng) + 0.5 * rng.standard_normal(n)).astype(np.float32)
    return Data(df, y, "regression")


def multiclass_uneven() -> Data:
    rng = np.random.default_rng(104)
    n = 2000
    df = _frame(rng, n, 13, [4, 25], [])
    score = _signal(df, rng) + 0.7 * rng.standard_normal(n)
    y = np.searchsorted(np.quantile(score, [0.5, 0.8, 0.95]), score).astype(np.float32)
    return Data(df, y, "multiclass", 4)


def _sparse(rng: np.random.Generator, n: int, p: int) -> sp.csr_matrix:
    return sp.random(n, p, density=0.02, format="csr", random_state=rng, data_rvs=rng.standard_normal)


def sparse_regression() -> Data:
    rng = np.random.default_rng(105)
    X = _sparse(rng, 5000, 300)
    y = np.asarray(X @ rng.standard_normal(300)).ravel() + 0.3 * rng.standard_normal(5000)
    return Data(X, y.astype(np.float32), "regression")


def sparse_binary() -> Data:
    rng = np.random.default_rng(106)
    X = _sparse(rng, 5000, 300)
    z = np.asarray(X @ rng.standard_normal(300)).ravel()
    return Data(X, (z + 0.5 * rng.standard_normal(5000) > 0).astype(np.float32), "binary")


def balanced_pruned() -> Data:
    """Return the balanced set plus 8 almost empty columns, so that sparse pruning applies."""
    base = binary_balanced()
    rng = np.random.default_rng(107)
    X = base.X.copy()
    for j in range(8):
        col = rng.standard_normal(len(X))
        col[rng.random(len(X)) < 0.99] = np.nan
        X[f"empty{j}"] = col
    return Data(X, base.y, base.task)


DATASETS: Dict[str, Callable[[], Data]] = {
    "balanced": binary_balanced,
    "rare": binary_rare,
    "regression": regression_skewed,
    "multiclass": multiclass_uneven,
    "sparse": sparse_regression,
    "sparse_binary": sparse_binary,
    "balanced_pruned": balanced_pruned,
}
DENSE = ("balanced", "rare", "regression", "multiclass")

REDUCED = {
    "num_boost_round": 40,
    "early_stopping_rounds": 10,
    "stage1_rounds": 20,
    "stage1_early_stopping": 5,
    "stage2_top_k": 6,
    "neural_max_epochs": 10,
    "rff_n_features": 64,
}


class Cell(NamedTuple):
    """One fit of the correctness matrix."""

    name: str
    data: str
    kwargs: Dict[str, Any]
    kind: str = "diverse"  # "diverse", "ensemble" or "time_limit_check"
    select: bool = False  # also try every selector on the stored out-of-fold predictions
    paths: Tuple[str, ...] = ()  # the special paths the cell is for; compare.py fails a run that did not use them
    refuses: Tuple[str, ...] = ()  # selectors that are expected to refuse this ensemble


# Which special path a fit takes because of its data or of its tag.
DATA_PATHS = {
    "rare": ("small_n", "imbalance"),
    "regression": ("skewed_target",),
    "multiclass": ("small_n",),
    "sparse": ("small_n",),
    "sparse_binary": ("small_n",),
    "balanced_pruned": ("sparse_pruning",),
}
TAG_PATHS = {
    "by_family": ("by_family",),
    "user_specs": ("user_specs",),
    "nested_ctr": ("nested_ctr",),
    "repeats": ("repeats",),
    "sigmoid2": ("sigmoid2",),
    "compressed": ("compressed", "datetimes"),
    "second_level": ("second_level",),
    "weak_second_level": ("second_level_applied",),
    "tomek_skipped": ("tomek_skipped",),
    "time_limit": ("time_limit_set",),
}


def correctness_cells() -> List[Cell]:
    cells: List[Cell] = []

    def diverse(preset: str, data: str, seed: int = 0, tag: str = "", **kw: Any) -> None:
        name = f"{preset}-{data}-s{seed}" + (f"-{tag}" if tag else "")
        select = preset == "standard" and seed == 0 and not tag and data in DENSE
        paths = DATA_PATHS.get(data, ()) + TAG_PATHS.get(tag, ())
        if preset in ("max", "tabarena"):
            paths += ("successive_halving", "rff", "neural")
        if data == "rare" and preset != "fast" and tag != "tomek_skipped":
            paths += ("tomek",)
        cells.append(Cell(name, data, {"preset": preset, "seed": seed, **kw}, select=select, paths=paths))

    for data in (*DENSE, "sparse"):
        diverse("standard", data, 0)
        diverse("standard", data, 1)
        diverse("fast", data, 0)
    for data in ("balanced", "regression"):
        diverse("automl", data)
    for data in ("balanced", "regression", "multiclass"):
        diverse("max", data)
    diverse("tabarena", "balanced")

    diverse("standard", "balanced", tag="by_family", batch_mode="by_family")
    diverse("standard", "balanced", tag="user_specs", specs="user")
    diverse("standard", "balanced", tag="nested_ctr", cat_ctr=True, cat_ctr_nested=True)
    diverse("standard", "balanced", tag="repeats", n_repeats=2)
    diverse("standard", "balanced", tag="sigmoid2", base_params={"sigmoid": 2.0})
    diverse("standard", "balanced", tag="compressed", compression="auto", parse_datetimes=True)
    diverse("standard", "balanced", tag="second_level", meta_learner="gbdt_residual")
    diverse("standard", "sparse_binary", tag="binary")

    diverse("standard", "balanced", tag="weak_second_level", meta_learner="gbdt_residual", specs="weak")
    diverse("standard", "balanced_pruned")
    diverse("standard", "rare", tag="tomek_skipped", tomek_max_pairs=1)
    diverse("standard", "balanced", tag="time_limit", time_limit=3600)
    # Limits that are reached: only how the fit ends is recorded.
    cells.append(Cell("time-limit-reached", "balanced", {}, kind="time_limit_check", paths=("time_limit_reached",)))

    # The rare set has a categorical with more bins than CUDA takes with quantized gradients.
    for policy in ("none", "subsample", "bootstrap", "rus", "ros", "weighted"):
        # quant_mode too: deterministic=True on CUDA otherwise turns quantized gradients on again.
        kw = {"policy": policy, "params": {"use_quantized_grad": False, "quant_mode": "none"}}
        cells.append(Cell(f"ensemble-{policy}", "rare", kw, kind="ensemble"))
    for policy in ("none", "rus"):
        cells.append(Cell(f"ensemble-sparse-{policy}", "sparse_binary", {"policy": policy}, kind="ensemble"))
    return cells


def processor_step_cell(cell: Cell) -> bool:
    """Whether a cell is in the set that every step runs on the processor."""
    if cell.kind == "ensemble":
        return True
    if cell.name.endswith("-user_specs"):
        return True
    if cell.name == "standard-rare-s0":
        return True
    # The one cell in which the second level is applied: it is compared exactly here.
    if cell.name == "standard-balanced-s0-weak_second_level":
        return True
    return cell.name.startswith("fast-") and cell.name.endswith("-s0")


SELECTORS_BINARY = (
    "best",
    "mean",
    "prob_mean",
    "rank_mean",
    "top_k",
    "caruana",
    "caruana_auc",
    "caruana_pr_auc",
    "nn_ridge",
    "nn_ridge_simplex",
    "nn_logistic",
    "nn_logistic_simplex",
    "caruana_auc_calibrated",
    "caruana_pr_auc_calibrated",
    "pr_auc_blend",
    "auc_blend",
    "roc_auc_optimal",
)
SELECTORS_REGRESSION = ("best", "mean", "top_k", "caruana", "nn_ridge", "nn_ridge_simplex")
SELECTORS_MULTICLASS = ("nn_logistic", "nn_logistic_simplex")

# Speed block: (rows, member list, rounds, folds). "six"/"four" are fixed member lists.
SPEED_SIZES = ((5_000, "six", 50, 5), (100_000, "standard", 50, 5), (1_000_000, "four", 50, 3))


def weak_specs() -> List[Any]:
    """Return two deliberately weak members, which leave the second level something to add."""
    from falcata import ModelSpec  # noqa: PLC0415

    return [ModelSpec(f"gbdt_depth{d}", {"max_depth": d, "learning_rate": 0.05}) for d in (1, 2)]


def user_specs(n: int) -> List[Any]:
    """Return the first ``n`` of six families that need no preset (a fixed member list)."""
    from falcata import ModelSpec  # noqa: PLC0415

    specs = [
        ModelSpec("gbdt_31", {"num_leaves": 31, "learning_rate": 0.1}),
        ModelSpec("gbdt_127", {"num_leaves": 127, "learning_rate": 0.05}),
        ModelSpec("gbdt_depth4", {"max_depth": 4, "num_leaves": 15, "learning_rate": 0.1}),
        ModelSpec("extra_trees", {"extra_trees": True, "num_leaves": 63}),
        ModelSpec("rf", {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.7, "feature_fraction": 0.7}),
        ModelSpec("dart", {"boosting": "dart", "num_leaves": 31}),
    ]
    return specs[:n]
