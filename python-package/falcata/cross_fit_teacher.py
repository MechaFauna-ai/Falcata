# coding: utf-8
"""Regression students trained on labels mixed with a cross-fitted teacher that sees training-only features."""

import ctypes
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .basic import (
    _LIB,
    Booster,
    _choose_param_value,
    _ConfigAliases,
    _data_from_pandas,
    _is_scipy_spmatrix,
    _param_dict_to_str,
    _safe_call,
)
from .compat import pd_DataFrame

__all__ = ["CrossFitTeacherResult", "cross_fit_teacher"]


@dataclass
class CrossFitTeacherResult:
    """Students and out-of-fold predictions returned by :func:`cross_fit_teacher`.

    Attributes
    ----------
    student : Booster or None
        Student trained on all rows, an ordinary model of ``X``. None with ``final_student=False``.
    fold_students : list of Booster
        The student of every outer fold, trained without that fold.
    oof_predictions : numpy array of shape (n_rows,)
        Prediction of every row by the student of its fold, in the order of the input rows.
    fold_ids : numpy array of shape (n_rows,)
        Fold of every row, as uint8.
    outer_targets : numpy array of shape (n_folds, n_rows)
        Training targets of the fold students, NaN for the rows of the outer fold itself.
    final_targets : numpy array of shape (n_rows,) or None
        Training targets of ``student``. Not used for ``oof_predictions``.
    stats : dict
        ``num_teacher_fits`` and the seconds spent on building datasets, training and predicting.
    extra_fold_ids : numpy array of shape (n_extra,) or None
        Fold of every extra example, as uint8. The extra examples have no out-of-fold predictions.
    outer_extra_targets : numpy array of shape (n_folds, n_extra) or None
        Labels of the extra examples for the fold students, NaN for the examples of the outer fold itself.
    final_extra_targets : numpy array of shape (n_extra,) or None
        Labels of the extra examples for ``student``.
    """

    student: Optional[Booster]
    fold_students: List[Booster]
    oof_predictions: np.ndarray
    fold_ids: np.ndarray
    outer_targets: np.ndarray
    final_targets: Optional[np.ndarray]
    stats: Dict[str, float] = field(default_factory=dict)
    extra_fold_ids: Optional[np.ndarray] = None
    outer_extra_targets: Optional[np.ndarray] = None
    final_extra_targets: Optional[np.ndarray] = None


@dataclass
class _Matrix:
    values: np.ndarray
    names: Optional[List[str]]
    categorical: List[int]
    pandas_categorical: Optional[List[List]]
    category_positions: List[int] = field(default_factory=list)

    def c_args(self) -> Tuple[Any, ...]:
        return (
            self.values.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(0 if self.values.dtype == np.float32 else 1),
            ctypes.c_int32(self.values.shape[1]),
            ctypes.c_int(1 if self.values.flags.c_contiguous else 0),
        )


def _typed(level: Any) -> Tuple[type, Any]:
    value = level.item() if isinstance(level, np.generic) else level
    return type(value), value


def _check_like(data: Any, name: str, like: _Matrix) -> None:
    """Refuse frames whose categorical columns or their levels differ from the labeled rows."""
    positions = [i for i, dtype in enumerate(data.dtypes) if str(dtype) == "category"]
    if positions != like.category_positions:
        raise ValueError(f"{name} must have the same categorical columns as the labeled rows")
    categorical = [data.columns[i] for i in positions]
    for column, levels in zip(categorical, like.pandas_categorical or [], strict=False):
        # Compared with their types: pandas may match True to 1, or a float to a nearby integer.
        known = {_typed(level) for level in levels}
        used = data[column].cat.remove_unused_categories().cat.categories
        unknown = [level for level in used if _typed(level) not in known]
        if unknown:
            raise ValueError(
                f"column {column} of {name} has levels that the labeled rows do not declare: {unknown[:5]}. "
                "Add them to the categories of both frames"
            )


def _dense(data: Any, name: str, like: Optional[_Matrix] = None) -> _Matrix:
    if _is_scipy_spmatrix(data):
        raise TypeError(f"{name} must be a dense array or DataFrame; sparse matrices are not supported")
    if np.ma.is_masked(data):
        raise ValueError(f"{name} must not have masked entries; use NaN for missing values")
    names: Optional[List[str]] = None
    categorical: List[int] = []
    pandas_categorical = None
    if isinstance(data, pd_DataFrame) and like is not None and like.names is not None:
        _check_like(data, name, like)
        if not len(data):  # pandas conversion refuses empty frames
            return _Matrix(np.empty((0, like.values.shape[1]), like.values.dtype), like.names, [], None)
    positions: List[int] = []
    if isinstance(data, pd_DataFrame):
        positions = [i for i, dtype in enumerate(data.dtypes) if str(dtype) == "category"]
        data, names, cat_names, pandas_categorical = _data_from_pandas(
            data, "auto", "auto", None if like is None else like.pandas_categorical
        )
        columns = {str(c): i for i, c in enumerate(names)}
        categorical = [columns[str(c)] for c in cat_names]
    values = np.asarray(data)
    if values.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {values.shape}")
    if max(values.shape) > np.iinfo(np.int32).max:
        raise ValueError(f"{name} is too large: {values.shape}")
    if like is not None and (values.shape[1] != like.values.shape[1] or names != like.names):
        raise ValueError(
            f"{name} must have the columns of the labeled rows ({like.names or like.values.shape[1]}), "
            f"got {names or values.shape[1]}"
        )
    if values.dtype not in (np.float32, np.float64):
        # X as in Booster.predict(). Z is never predicted from by the student and keeps wide integers apart.
        wide = name.endswith("Z") or (like is not None and like.values.dtype == np.float64)
        narrow = not wide or np.can_cast(values.dtype, np.float32)
        values = values.astype(np.float32 if narrow else np.float64)
    if not (values.flags.c_contiguous or values.flags.f_contiguous):
        values = np.ascontiguousarray(values)
    return _Matrix(values, names, categorical, pandas_categorical, positions)


def _column(data: Any, dtype: Any, n_rows: int, name: str) -> np.ndarray:
    if np.ma.is_masked(data):
        raise ValueError(f"{name} must not have masked entries")
    values = np.asarray(data)
    if values.shape not in ((n_rows,), (n_rows, 1)):
        raise ValueError(f"{name} must have one entry per row ({n_rows}), got shape {values.shape}")
    return np.ascontiguousarray(values.reshape(-1), dtype=dtype)


def _available(data: Any, n_rows: int) -> np.ndarray:
    values = _column(data, None, n_rows, "z_available")
    if values.dtype == object and all(isinstance(v, (bool, np.bool_)) for v in values):
        values = values.astype(bool)
    if values.dtype.kind not in "biuf" or not np.isin(values, (0, 1)).all():
        raise ValueError("z_available must be True or False for every row, without missing values")
    return values.astype(np.uint8)


def _group_values(data: Any, n_rows: int, name: str) -> np.ndarray:
    """Return the groups of all rows and refuse missing ones, which compare unequal and would hide split groups."""
    if isinstance(data, (list, tuple)):  # numpy would turn a NaN between strings into the string "nan"
        values = np.empty(len(data), dtype=object)
        values[:] = data
        if np.asarray(data).dtype.kind == "i":
            values = np.asarray(data)
        data = values
    values = _column(data, None, n_rows, name)
    if values.dtype.kind == "i":
        return values
    if values.dtype.kind in "mM":  # tolist() turns nanoseconds, and with them missing times, into integers
        times = np.empty(n_rows, dtype=object)
        times[:] = list(values)
        values = times
    for i, group in enumerate(values.tolist()):
        try:
            missing = group is None or bool(group != group)  # noqa: PLR0124
        except TypeError:  # pandas.NA
            missing = True
        if missing:
            raise ValueError(f"{name} must not be missing, but row {i} has none")
    return values


def _group_numbers(groups: np.ndarray) -> Dict[Any, int]:
    """Map groups to numbers in their own order, which breaks ties between folds."""
    different = dict.fromkeys(groups.tolist())
    types = {type(group) for group in different}
    if len(types) > 1 and any(issubclass(t, (np.datetime64, np.timedelta64)) for t in types):
        raise ValueError("groups must not mix numpy times with other types, which can be equal but hash differently")
    try:
        return {group: i for i, group in enumerate(sorted(different))}
    except TypeError:  # types that cannot be compared
        return {group: i for i, group in enumerate(different)}


def _pointer(array: Optional[np.ndarray], ctype: Any) -> Any:
    return None if array is None else array.ctypes.data_as(ctypes.POINTER(ctype))


def _params_string(params: Optional[Dict[str, Any]], num_boost_round: int, categorical: List[int]) -> bytes:
    given = {k: v for k, v in (params or {}).items() if v is not None}
    merged = _choose_param_value("num_iterations", given, num_boost_round)
    if not any(alias in merged for alias in _ConfigAliases.get("objective")):
        merged["objective"] = "regression"
    if categorical and not any(alias in merged for alias in _ConfigAliases.get("categorical_feature")):
        merged["categorical_feature"] = categorical
    return _param_dict_to_str(merged).encode("utf-8")


def cross_fit_teacher(
    X: Any,
    y: Any,
    Z: Any,
    *,
    alpha: float,
    student_params: Optional[Dict[str, Any]] = None,
    teacher_params: Optional[Dict[str, Any]] = None,
    num_boost_round: int = 100,
    teacher_num_boost_round: int = 100,
    z_available: Optional[Any] = None,
    weight: Optional[Any] = None,
    groups: Optional[Any] = None,
    fold_ids: Optional[Any] = None,
    nfold: Optional[int] = None,
    seed: int = 0,
    final_student: bool = True,
    extra_X: Optional[Any] = None,
    extra_Z: Optional[Any] = None,
    extra_parents: Optional[Any] = None,
    extra_groups: Optional[Any] = None,
    extra_weight: Optional[Any] = None,
) -> CrossFitTeacherResult:
    """Train regression students on ``X`` whose labels are mixed with a teacher that also sees ``Z``.

    ``Z`` holds measurements that exist for training rows only. For every outer fold F and other fold K, a teacher is
    trained on ``[X, Z]`` without F and K and predicts ``q`` for K. The student of F learns
    ``(1 - alpha) * y + alpha * q`` (``y`` where ``Z`` is missing) from ``X`` outside F and predicts F. Neither the
    labels nor the ``Z`` of a fold can change its out-of-fold predictions. The teachers are discarded.

    A biased teacher can make the student worse than plain labels, so compare ``oof_predictions`` with those of
    ``alpha=0``, which trains no teacher.

    ``extra_X`` and ``extra_Z`` add training examples without a label, for example extra windows of a recording. The
    teacher labels them, and they belong to the fold of the rows they were made from: the student of F trains on those
    of the other folds, each labeled by the teacher without F and its own fold. They are never predicted or scored.

    Parameters
    ----------
    X : numpy array or pandas DataFrame of shape (n_rows, n_features)
        Features that are also there at prediction time.
    y : array-like of shape (n_rows,)
        Observed labels.
    Z : numpy array or pandas DataFrame of shape (n_rows, n_training_only_features)
        Features for the teacher only. Pandas categorical columns are refused, because their codes depend on the levels
        in all folds. Pass fixed integer codes and name the columns in ``categorical_feature`` of ``teacher_params``.
        That list counts the columns of ``[X, Z]`` and replaces detection, so it must name those of ``X`` as well.
    alpha : float
        Share of the teacher in the targets, from 0 to 1.
    student_params, teacher_params : dict or None, optional (default=None)
        Training parameters. The objective must be squared loss, and early stopping is refused. Each model trains on the
        ``device_type`` of its own parameters. ``categorical_feature`` in ``teacher_params`` counts the columns of
        ``[X, Z]``; unordered categorical columns of DataFrames are found automatically.
    num_boost_round, teacher_num_boost_round : int, optional (default=100)
        Fixed number of rounds, unless the parameters name one.
    z_available : array-like of shape (n_rows,) or None, optional (default=None)
        True where ``Z`` was measured. None means everywhere.
    weight : array-like of shape (n_rows,) or None, optional (default=None)
        Row weights of teacher and student.
    groups : array-like of shape (n_rows,) or None, optional (default=None)
        Rows of one group are kept in one fold. Given together with ``fold_ids``, folds that split a group are refused.
    fold_ids : array-like of int of shape (n_rows,) or None, optional (default=None)
        Fold of every row, from 0. At least three folds are needed, because the other outer folds are the inner folds.
    nfold : int or None, optional (default=None)
        Number of folds to build without ``fold_ids``. None means 5.
    seed : int, optional (default=0)
        Seed of the folds built without ``groups``. The models use the seeds in their parameters.
    final_student : bool, optional (default=True)
        Whether to train the student on all rows, with teachers of its own.
    extra_X, extra_Z : numpy array or pandas DataFrame or None, optional (default=None)
        Extra training examples, with the columns of ``X`` and ``Z``. ``alpha`` does not apply to them: their label is
        the prediction of the teacher.
    extra_parents : array-like of int of shape (n_extra,) or (n_extra, n_parents) or None, optional (default=None)
        Rows of ``X`` that each example was made from, -1 for unused entries. They must share a group and a fold.
    extra_groups : array-like of shape (n_extra,) or None, optional (default=None)
        Group of each example, one of ``groups``. This or ``extra_parents`` is required with ``extra_X``.
    extra_weight : array-like of shape (n_extra,) or None, optional (default=None)
        Weights of the extra examples, 1 by default.

    Returns
    -------
    result : CrossFitTeacherResult
        The students, the out-of-fold predictions and the targets they were trained on.
    """
    x, z = _dense(X, "X"), _dense(Z, "Z")
    if z.categorical or z.pandas_categorical:
        # Their codes number the levels of all rows, so a level of the outer fold would change those of the others.
        raise ValueError("Z must not have pandas categorical columns; pass fixed integer codes and categorical_feature")
    n_rows = x.values.shape[0]
    if z.values.shape[0] != n_rows:
        raise ValueError(f"X and Z must have the same rows, got {n_rows} and {z.values.shape[0]}")
    label = _column(y, np.float32, n_rows, "y")
    weights = None if weight is None else _column(weight, np.float32, n_rows, "weight")
    available = None
    if z_available is not None:
        available = _available(z_available, n_rows)
    group_codes = None
    numbers: Dict[Any, int] = {}
    if groups is not None:
        group_values = _group_values(groups, n_rows, "groups")
        if group_values.dtype.kind == "i":
            group_codes = group_values.astype(np.int64)
        else:
            numbers = _group_numbers(group_values)
            group_codes = np.array([numbers[g] for g in group_values.tolist()], dtype=np.int64)
    folds_in = None
    if fold_ids is not None:
        folds_in = _column(fold_ids, None, n_rows, "fold_ids")
        if not np.issubdtype(folds_in.dtype, np.integer):
            raise ValueError(f"fold_ids must be integers, got {folds_in.dtype}")
        if n_rows and (folds_in.min() < 0 or folds_in.max() > 254):
            raise ValueError("fold_ids must lie in [0, 254]")
        folds_in = folds_in.astype(np.int32)
    if folds_in is not None and n_rows:
        max_folds = int(folds_in.max()) + 1
    else:
        max_folds = 5 if nfold is None else int(nfold)

    if (extra_X is None) != (extra_Z is None):
        raise ValueError("extra_X and extra_Z must be given together")
    if extra_X is None and any(v is not None for v in (extra_parents, extra_groups, extra_weight)):
        raise ValueError("extra_parents, extra_groups and extra_weight need extra_X and extra_Z")
    n_extra = 0
    extra_args: Tuple[Any, ...] = (None, ctypes.c_int(0), ctypes.c_int(1)) * 2
    parents = extra_codes = extra_weights = None
    if extra_X is not None:
        extra_x, extra_z = _dense(extra_X, "extra_X", x), _dense(extra_Z, "extra_Z", z)
        n_extra = extra_x.values.shape[0]
        if extra_z.values.shape[0] != n_extra:
            raise ValueError(
                f"extra_X and extra_Z must have the same rows, got {n_extra} and {extra_z.values.shape[0]}"
            )
        if extra_z.categorical:
            raise ValueError("extra_Z must not have pandas categorical columns")
        extra_args = tuple(a for m in (extra_x, extra_z) for i, a in enumerate(m.c_args()) if i != 2)
        if extra_parents is not None:
            if np.ma.is_masked(extra_parents):
                raise ValueError("extra_parents must not have masked entries; use -1 for unused ones")
            parents = np.asarray(extra_parents)
            if parents.ndim == 1:
                parents = parents[:, None]
            if parents.ndim != 2 or parents.shape[0] != n_extra or parents.dtype.kind not in "iu":
                raise ValueError(f"extra_parents must hold integers, one row per extra example ({n_extra})")
            if parents.size and (parents.min() < -1 or parents.max() >= n_rows):
                raise ValueError(f"extra_parents must be rows of X (0 to {n_rows - 1}) or -1")
            parents = np.ascontiguousarray(parents, dtype=np.int32)
        if extra_groups is not None:
            if group_codes is None:
                raise ValueError("extra_groups needs groups")
            wanted = _group_values(extra_groups, n_extra, "extra_groups")
            if group_values.dtype.kind == "i" and wanted.dtype.kind == "i":
                extra_codes = wanted.astype(np.int64)
            else:
                if group_values.dtype.kind == "i":
                    numbers = {group: group for group in np.unique(group_codes).tolist()}
                for i, group in enumerate(wanted.tolist()):
                    if group not in numbers:
                        raise ValueError(f"the group of extra example {i} ({group!r}) has no labeled row")
                extra_codes = np.array([numbers[g] for g in wanted.tolist()], dtype=np.int64)
        if extra_weight is not None:
            extra_weights = _column(extra_weight, np.float32, n_extra, "extra_weight")

    settings = f"alpha={float(alpha)!r} seed={int(seed)}" + ("" if nfold is None else f" nfold={int(nfold)}")
    names = None
    if x.names is not None:
        names = (ctypes.c_char_p * len(x.names))(*[n.encode("utf-8") for n in x.names])
    slots = min(max(max_folds, 1), 255)
    fold_handles = (ctypes.c_void_p * slots)()
    final_handle = ctypes.c_void_p()
    folds = np.empty(n_rows, dtype=np.int32)
    oof = np.empty(n_rows, dtype=np.float64)
    outer_targets = np.empty((slots, n_rows), dtype=np.float32)
    final_targets = np.empty(n_rows, dtype=np.float32) if final_student else None
    stats = np.zeros(6, dtype=np.float64)
    extra_folds = np.empty(n_extra, dtype=np.int32)
    outer_extra = np.empty((slots, n_extra), dtype=np.float32)
    final_extra = np.empty(n_extra, dtype=np.float32) if final_student else None
    teacher_categorical = x.categorical + [x.values.shape[1] + c for c in z.categorical]
    _safe_call(
        _LIB.FLC_CrossFitTeacherTrainEx(
            *x.c_args(),
            *z.c_args(),
            ctypes.c_int32(n_rows),
            _pointer(label, ctypes.c_float),
            _pointer(weights, ctypes.c_float),
            _pointer(available, ctypes.c_uint8),
            _pointer(folds_in, ctypes.c_int32),
            _pointer(group_codes, ctypes.c_int64),
            names,
            *extra_args,
            ctypes.c_int32(n_extra),
            _pointer(parents, ctypes.c_int32),
            ctypes.c_int32(0 if parents is None else parents.shape[1]),
            _pointer(extra_codes, ctypes.c_int64),
            _pointer(extra_weights, ctypes.c_float),
            _params_string(student_params, num_boost_round, x.categorical),
            _params_string(teacher_params, teacher_num_boost_round, teacher_categorical),
            settings.encode("utf-8"),
            ctypes.c_int32(slots),
            fold_handles,
            ctypes.byref(final_handle) if final_student else None,
            _pointer(folds, ctypes.c_int32),
            _pointer(oof, ctypes.c_double),
            _pointer(outer_targets, ctypes.c_float),
            _pointer(final_targets, ctypes.c_float),
            _pointer(stats, ctypes.c_double),
            _pointer(extra_folds, ctypes.c_int32),
            _pointer(outer_extra, ctypes.c_float),
            _pointer(final_extra, ctypes.c_float),
        )
    )
    handles = [ctypes.c_void_p(h) for h in fold_handles] + ([final_handle] if final_student else [])
    boosters: List[Booster] = []
    try:
        for handle in handles:
            boosters.append(Booster._from_handle(handle))
    except Exception:
        for handle in handles[len(boosters) + 1 :]:  # _from_handle() has freed the one it failed on
            _LIB.FLC_BoosterFree(handle)
        raise
    student = boosters.pop() if final_student else None
    for booster in boosters + ([] if student is None else [student]):
        booster.pandas_categorical = x.pandas_categorical
    return CrossFitTeacherResult(
        student=student,
        fold_students=boosters,
        oof_predictions=oof,
        fold_ids=folds.astype(np.uint8),
        outer_targets=outer_targets,
        final_targets=final_targets,
        stats={
            "num_teacher_fits": int(stats[1]),
            "dataset_s": float(stats[2]),
            "teacher_s": float(stats[3]),
            "student_s": float(stats[4]),
            "predict_s": float(stats[5]),
        },
        extra_fold_ids=None if extra_X is None else extra_folds.astype(np.uint8),
        outer_extra_targets=None if extra_X is None else outer_extra,
        final_extra_targets=None if extra_X is None else final_extra,
    )
