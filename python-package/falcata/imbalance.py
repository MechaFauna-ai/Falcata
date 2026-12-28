# coding: utf-8
"""Imbalanced learning and unified ``uint8`` sample-multiplicity primitives for Falcata.

Every row-level sampling policy in Falcata — random subsampling, bootstrap bagging,
k-fold CV holdout masking, Random Undersampling (RUS), Random Oversampling (ROS), and
exact Tomek Links cleaning — produces a single 1-byte-per-row ``uint8`` multiplicity
vector ``row_mult[0..N-1]``:

- ``0``      : excluded row (held-out fold, removed Tomek link, dropped majority, or OOB)
- ``1``      : active row with weight 1x
- ``2..255`` : active row replicated ``m`` times with zero data copying or re-binning

Independent policies compose via saturating multiplication (``compose_row_mult``) and
plug directly into ``Booster.set_row_mult(row_mult)`` or ``falcata.train(..., row_mult=...)``.
"""

import ctypes
import math
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Tuple, Union

import numpy as np

from .basic import _LIB, _safe_call

__all__ = [
    "Subsample",
    "Bootstrap",
    "FoldMask",
    "BalancedRUS",
    "BalancedROS",
    "build_row_mult",
    "compose_row_mult",
    "find_tomek_links",
    "find_tomek_links_cv",
    "prior_odds_shift",
    "recalibrate_prior",
    "ImbalanceProfile",
    "imbalance_profile",
]

# Policy IDs matching Falcata::RowMultPolicy in include/Falcata/utils/row_mult.hpp
_POLICY_ALL = 0
_POLICY_SUBSAMPLE = 1
_POLICY_BOOTSTRAP = 2
_POLICY_FOLD_MASK = 3
_POLICY_BALANCED_RUS = 4
_POLICY_BALANCED_ROS = 5
_POLICY_BALANCED_RUS_DYNAMIC = 6

_DEVICE_MAP = {
    "auto": 0,
    "cpu": 1,
    "cuda": 2,
    "gpu": 2,
}

_TOMEK_DEVICE_MAP = {
    **_DEVICE_MAP,
    "metal": 3,
}


@dataclass(frozen=True)
class Subsample:
    """Bernoulli row subsampling (each row kept independently with probability ``fraction``)."""

    fraction: float = 0.8

    def __post_init__(self) -> None:
        if not (0.0 < float(self.fraction) <= 1.0):
            raise ValueError(f"Subsample fraction must be in (0, 1], got {self.fraction}")


@dataclass(frozen=True)
class Bootstrap:
    """Poisson(1) bootstrap bagging (integer multiplicities clamped to ``uint8`` ``[0, 255]``)."""


@dataclass(frozen=True)
class FoldMask:
    """Cross-validation fold mask (``0`` where ``fold_ids == holdout_fold``, ``1`` elsewhere)."""

    fold_ids: np.ndarray
    holdout_fold: int

    def __post_init__(self) -> None:
        if int(self.holdout_fold) < 0 or int(self.holdout_fold) > 255:
            raise ValueError(f"holdout_fold must be in [0, 255], got {self.holdout_fold}")


@dataclass(frozen=True)
class BalancedRUS:
    """Random Undersampling (keep all minority rows, Bernoulli-subsample majority rows).

    Parameters
    ----------
    ratio : float or ``"auto"``, optional (default=1.0)
        Target minority-to-majority ratio after undersampling (e.g. ``1.0`` targets 1:1
        balance, ``0.2`` targets 1:5). ``"auto"`` chooses a mild data-adaptive ratio
        ``min(0.5, max(0.05, 5.0 * minority_rate))`` so severely skewed datasets retain
        ample majority coverage.
    """

    ratio: Union[float, str] = 1.0
    dynamic: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.ratio, str):
            if self.ratio != "auto":
                raise ValueError(f"BalancedRUS ratio must be a positive float or 'auto', got {self.ratio!r}")
        elif not (float(self.ratio) > 0.0 and math.isfinite(float(self.ratio))):
            raise ValueError(f"BalancedRUS ratio must be > 0, got {self.ratio}")

    def resolve_ratio(self, y: np.ndarray) -> float:
        """Resolve ``ratio`` (including ``'auto'``) against binary labels ``y``."""
        if not isinstance(self.ratio, str):
            return float(self.ratio)
        return imbalance_profile(y).auto_ratio

    def _native_param(self) -> float:
        """Ratio as passed to the C API (``-1`` = auto, resolved natively per member)."""
        return -1.0 if isinstance(self.ratio, str) else float(self.ratio)


@dataclass(frozen=True)
class BalancedROS:
    """Zero-copy Random Oversampling (integer ``uint8`` multiplicities ``1..255`` for minority rows).

    Parameters
    ----------
    ratio : float or ``"auto"``, optional (default=1.0)
        Target minority-to-majority ratio after oversampling (e.g. ``1.0`` targets 1:1).
        ``"auto"`` uses the same mild data-adaptive ratio as :class:`BalancedRUS`
        (``min(0.5, max(0.05, 5.0 * minority_rate))``), which keeps minority multiplicities
        small on severely skewed data instead of replicating each positive hundreds of times.
    stochastic : bool, optional (default=True)
        If True, draws ``1 + Poisson(M - 1)`` per minority row for diversity across seeds/members;
        if False, assigns deterministic floor/ceil multiplicities matching expected ``M``.
    """

    ratio: Union[float, str] = 1.0
    stochastic: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.ratio, str):
            if self.ratio != "auto":
                raise ValueError(f"BalancedROS ratio must be a positive float or 'auto', got {self.ratio!r}")
        elif not (float(self.ratio) > 0.0 and math.isfinite(float(self.ratio))):
            raise ValueError(f"BalancedROS ratio must be > 0, got {self.ratio}")

    def resolve_ratio(self, y: np.ndarray) -> float:
        """Resolve ``ratio`` (including ``'auto'``) against binary labels ``y``."""
        if not isinstance(self.ratio, str):
            return float(self.ratio)
        return imbalance_profile(y).auto_ratio

    def _native_param(self) -> float:
        """Ratio as passed to the C API (``-1`` = auto, resolved natively per member)."""
        return -1.0 if isinstance(self.ratio, str) else float(self.ratio)


RowPolicy = Union[Subsample, Bootstrap, FoldMask, BalancedRUS, BalancedROS]


def _row_policy_args(rows: Optional[RowPolicy]) -> Tuple[int, float, int]:
    """Map a member row policy to the C API ``(policy code, row_param, row_stochastic)`` triple.

    ``FoldMask`` is not a member policy here: pass CV folds through ``fold_ids`` instead.
    """
    if rows is None:
        return _POLICY_ALL, 1.0, 1
    if isinstance(rows, Subsample):
        return _POLICY_SUBSAMPLE, float(rows.fraction), 1
    if isinstance(rows, Bootstrap):
        return _POLICY_BOOTSTRAP, 1.0, 1
    if isinstance(rows, BalancedRUS):
        policy = _POLICY_BALANCED_RUS_DYNAMIC if rows.dynamic else _POLICY_BALANCED_RUS
        return policy, rows._native_param(), 1
    if isinstance(rows, BalancedROS):
        return _POLICY_BALANCED_ROS, rows._native_param(), 1 if rows.stochastic else 0
    raise TypeError(
        f"Unsupported member row policy {type(rows).__name__}; expected Subsample, Bootstrap, "
        "BalancedRUS, BalancedROS or None"
    )


class ImbalanceProfile(NamedTuple):
    """Result of :func:`imbalance_profile`."""

    minority_rate: float
    minority_label: int
    auto_ratio: float
    is_imbalanced: bool


def imbalance_profile(y: Any, *, sample_weight: Any = None, threshold: float = 0.15) -> ImbalanceProfile:
    """Summarise binary labels natively (``FLC_EnsembleImbalanceProfile``).

    Returns the (weighted) minority-class rate, the minority label, the adaptive ``"auto"`` ratio
    used by :class:`BalancedRUS` / :class:`BalancedROS`, and whether ``minority_rate < threshold``.
    """
    y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float32).ravel())
    w_ptr: Any = None
    if sample_weight is not None:
        w_arr = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float32).ravel())
        if w_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"sample_weight length ({w_arr.shape[0]}) != y length ({y_arr.shape[0]})")
        w_ptr = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    rate = ctypes.c_double(0.0)
    label = ctypes.c_int(1)
    ratio = ctypes.c_double(1.0)
    apply = ctypes.c_int(0)
    _safe_call(
        _LIB.FLC_EnsembleImbalanceProfile(
            y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_ptr,
            ctypes.c_int64(y_arr.shape[0]),
            ctypes.c_double(float(threshold)),
            ctypes.byref(rate),
            ctypes.byref(label),
            ctypes.byref(ratio),
            ctypes.byref(apply),
        )
    )
    return ImbalanceProfile(float(rate.value), int(label.value), float(ratio.value), bool(apply.value))


_MAX_INT32 = 0x7FFFFFFF


def _validate_binary_labels(y: Any, name: str = "y") -> np.ndarray:
    arr = np.ascontiguousarray(y, dtype=np.float32).ravel()
    if arr.size > _MAX_INT32:
        raise ValueError(f"{name} length ({arr.size}) exceeds int32 maximum")
    if arr.size > 0:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite binary values (0 or 1)")
        if not np.all((arr == 0.0) | (arr == 1.0)):
            raise ValueError(f"{name} must contain only binary labels 0 and 1")
    return arr


def _as_uint8_mult(arr: Any, name: str = "row_mult") -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {a.shape}")
    if a.shape[0] > _MAX_INT32:
        raise ValueError(f"{name} length ({a.shape[0]}) exceeds int32 maximum")
    if a.dtype == np.bool_:
        return a.astype(np.uint8, copy=False)
    if a.dtype == np.uint8:
        return np.ascontiguousarray(a)
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must have integer or bool dtype, got {a.dtype}")
    if a.size > 0 and (int(a.min()) < 0 or int(a.max()) > 255):
        raise ValueError(f"{name} entries must lie in [0, 255], got [{int(a.min())}, {int(a.max())}]")
    return np.ascontiguousarray(a, dtype=np.uint8)


def compose_row_mult(*mults: np.ndarray) -> np.ndarray:
    """Compose one or more ``uint8`` row multiplicity vectors via saturating multiplication.

    Each element is computed natively in C++ as ``min(255, prod_k mults[k][i])``.
    """
    if len(mults) == 0:
        raise ValueError("compose_row_mult requires at least one array")
    arrays = [np.ascontiguousarray(_as_uint8_mult(m, name=f"mults[{idx}]")) for idx, m in enumerate(mults)]
    n = arrays[0].shape[0]
    for idx, a in enumerate(arrays[1:], start=1):
        if a.shape[0] != n:
            raise ValueError(f"All row_mult arrays must have the same length ({n}), got {a.shape[0]} at index {idx}")
    out = np.empty(n, dtype=np.uint8)
    ptr_arr = (ctypes.POINTER(ctypes.c_uint8) * len(arrays))(
        *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) for a in arrays)
    )
    _safe_call(
        _LIB.FLC_ComposeRowMult(
            ctypes.c_int(len(arrays)),
            ptr_arr,
            ctypes.c_int64(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(0),
        )
    )
    return out


def _call_build_row_mult(
    policy: int,
    num_data: int,
    *,
    labels: Optional[np.ndarray] = None,
    fold_ids: Optional[np.ndarray] = None,
    holdout_fold: int = 0,
    param: float = 1.0,
    stochastic: bool = False,
    seed: int = 42,
    stream_id: int = 0,
    device: str = "cpu",
) -> np.ndarray:
    if num_data < 0 or num_data > _MAX_INT32:
        raise ValueError(f"num_data must be in [0, {_MAX_INT32}], got {num_data}")
    if int(holdout_fold) < 0 or int(holdout_fold) > 255:
        raise ValueError(f"holdout_fold must be in [0, 255], got {holdout_fold}")
    dev_key = str(device).lower()
    if dev_key not in _DEVICE_MAP:
        raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
    device_code = _DEVICE_MAP[dev_key]

    out = np.empty(num_data, dtype=np.uint8)
    if num_data == 0:
        return out
    lbl_ptr = ctypes.POINTER(ctypes.c_float)()
    lbl_arr = None
    if labels is not None:
        lbl_arr = _validate_binary_labels(labels, name="labels")
        if lbl_arr.shape[0] != num_data:
            raise ValueError(f"labels length ({lbl_arr.shape[0]}) must match num_data ({num_data})")
        lbl_ptr = lbl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    fold_ptr = ctypes.POINTER(ctypes.c_uint8)()
    fold_arr = None
    if fold_ids is not None:
        fold_arr = _as_uint8_mult(fold_ids, name="fold_ids")
        if fold_arr.shape[0] != num_data:
            raise ValueError(f"fold_ids length ({fold_arr.shape[0]}) must match num_data ({num_data})")
        fold_ptr = fold_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    _safe_call(
        _LIB.FLC_BuildRowMult(
            ctypes.c_int32(policy),
            ctypes.c_int32(num_data),
            lbl_ptr,
            fold_ptr,
            ctypes.c_uint8(int(holdout_fold)),
            ctypes.c_double(float(param)),
            ctypes.c_int(1 if stochastic else 0),
            ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
            ctypes.c_uint32(int(stream_id) & 0xFFFFFFFF),
            ctypes.c_int(device_code),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    )
    return out


def build_row_mult(
    y: Optional[np.ndarray] = None,
    *,
    num_data: Optional[int] = None,
    rows: Optional[RowPolicy] = None,
    fold_ids: Optional[np.ndarray] = None,
    holdout_fold: Optional[int] = None,
    base_mask: Optional[np.ndarray] = None,
    seed: int = 42,
    stream_id: int = 0,
    device: str = "cpu",
) -> np.ndarray:
    """Build a unified ``uint8`` ``row_mult[0..N-1]`` vector using Falcata's stateless Philox generators.

    Composes any combination of ``base_mask`` (e.g. from :func:`find_tomek_links`),
    CV ``fold_ids``/``holdout_fold``, and ``rows`` (:class:`Subsample`, :class:`Bootstrap`,
    :class:`FoldMask`, :class:`BalancedRUS`, :class:`BalancedROS`) via saturating multiplication.
    """
    y_arr: Optional[np.ndarray] = None
    if y is not None:
        y_arr = np.ascontiguousarray(y, dtype=np.float32).ravel()
    inferred_n = num_data
    for arr in (y_arr, fold_ids, base_mask, rows.fold_ids if isinstance(rows, FoldMask) else None):
        if arr is not None:
            arr_n = int(np.asarray(arr).ravel().shape[0])
            if inferred_n is None:
                inferred_n = arr_n
            elif inferred_n != arr_n:
                raise ValueError(f"Mismatched row counts: expected {inferred_n}, got {arr_n}")
    if inferred_n is None:
        raise ValueError("build_row_mult requires at least one of y, num_data, fold_ids, or base_mask")

    parts = []
    if base_mask is not None:
        parts.append(_as_uint8_mult(base_mask, name="base_mask"))

    if fold_ids is not None:
        if holdout_fold is None:
            raise ValueError("holdout_fold must be provided when fold_ids is set")
        if int(holdout_fold) < 0 or int(holdout_fold) > 255:
            raise ValueError(f"holdout_fold must be in [0, 255], got {holdout_fold}")
        parts.append(
            _call_build_row_mult(
                _POLICY_FOLD_MASK,
                inferred_n,
                fold_ids=fold_ids,
                holdout_fold=holdout_fold,
                device=device,
            )
        )

    if rows is None:
        if not parts:
            parts.append(_call_build_row_mult(_POLICY_ALL, inferred_n, device=device))
    elif isinstance(rows, Subsample):
        parts.append(
            _call_build_row_mult(
                _POLICY_SUBSAMPLE,
                inferred_n,
                param=rows.fraction,
                seed=seed,
                stream_id=stream_id,
                device=device,
            )
        )
    elif isinstance(rows, Bootstrap):
        parts.append(
            _call_build_row_mult(
                _POLICY_BOOTSTRAP,
                inferred_n,
                seed=seed,
                stream_id=stream_id,
                device=device,
            )
        )
    elif isinstance(rows, FoldMask):
        parts.append(
            _call_build_row_mult(
                _POLICY_FOLD_MASK,
                inferred_n,
                fold_ids=rows.fold_ids,
                holdout_fold=rows.holdout_fold,
                device=device,
            )
        )
    elif isinstance(rows, BalancedRUS):
        if y_arr is None:
            raise ValueError("BalancedRUS requires binary labels y")
        y_bin = _validate_binary_labels(y_arr, name="y")
        parts.append(
            _call_build_row_mult(
                _POLICY_BALANCED_RUS,
                inferred_n,
                labels=y_bin,
                param=rows._native_param(),
                seed=seed,
                stream_id=stream_id,
                device=device,
            )
        )
    elif isinstance(rows, BalancedROS):
        if y_arr is None:
            raise ValueError("BalancedROS requires binary labels y")
        y_bin = _validate_binary_labels(y_arr, name="y")
        parts.append(
            _call_build_row_mult(
                _POLICY_BALANCED_ROS,
                inferred_n,
                labels=y_bin,
                param=rows._native_param(),
                stochastic=rows.stochastic,
                seed=seed,
                stream_id=stream_id,
                device=device,
            )
        )
    else:
        raise TypeError(f"Unsupported row policy: {type(rows).__name__}")

    if len(parts) == 1:
        return parts[0]
    return compose_row_mult(*parts)


def find_tomek_links(
    X: Any,
    y: Any,
    *,
    standardize: bool = True,
    remove: str = "majority",
    device: str = "auto",
) -> Tuple[np.ndarray, int, float]:
    """Detect exact Tomek links (mutual opposite-class 1-NN pairs) on GPU or CPU.

    Uses a 2-pass minority-seeded algorithm with ``O(2 * N_min * N * F)`` complexity —
    50-500x fewer FLOPs than naive ``O(N^2 * F)`` all-pairs search on imbalanced datasets —
    while producing the exact same mutual 1-NN pairs.

    Parameters
    ----------
    X : array-like of shape (N, F)
        Numeric feature matrix (converted to contiguous float32).
    y : array-like of shape (N,)
        Binary labels (values > 0.5 treated as positive).
    standardize : bool, optional (default=True)
        Z-score each feature (ignoring non-finite entries, mapping non-finite to 0)
        before computing Euclidean distances.
    remove : ``"majority"`` or ``"both"``, optional (default=``"majority"``)
        Whether to mark only the majority-class endpoint or both endpoints for removal.
    device : ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"metal"``, optional (default=``"auto"``)
        Execution backend. ``"auto"`` uses CUDA when available, Apple Silicon Metal for
        large matrices (``N >= 2,000``) when built with Metal, else OpenMP CPU.

    Returns
    -------
    keep_mult : np.ndarray of shape (N,), dtype=np.uint8
        Unified ``row_mult`` vector (``1`` = keep row, ``0`` = removed Tomek link),
        ready to pass directly to ``falcata.train(..., row_mult=keep_mult)`` or
        compose with :func:`compose_row_mult`.
    num_links : int
        Number of mutual 1-NN Tomek link pairs detected.
    elapsed_ms : float
        Wall-clock execution time in milliseconds.
    """
    X_arr = np.ascontiguousarray(X, dtype=np.float32)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X_arr.shape}")
    y_arr = _validate_binary_labels(y, name="y")
    n_rows, n_features = X_arr.shape
    if n_rows > _MAX_INT32 or n_features > _MAX_INT32:
        raise ValueError(f"X shape ({n_rows}, {n_features}) exceeds int32 limits")
    if y_arr.shape[0] != n_rows:
        raise ValueError(f"y length ({y_arr.shape[0]}) must match X rows ({n_rows})")
    if n_features <= 0:
        raise ValueError(f"X must have at least 1 feature, got {n_features}")
    if remove == "majority":
        remove_mode = 0
    elif remove == "both":
        remove_mode = 1
    else:
        raise ValueError(f"remove must be 'majority' or 'both', got {remove!r}")
    dev_key = str(device).lower()
    if dev_key not in _TOMEK_DEVICE_MAP:
        raise ValueError(f"device must be 'auto', 'cpu', 'cuda', or 'metal', got {device!r}")
    device_code = _TOMEK_DEVICE_MAP[dev_key]

    keep_mult = np.ones(n_rows, dtype=np.uint8)
    num_links = ctypes.c_int32(0)
    elapsed_ms = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_FindTomekLinks(
            X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(n_rows),
            ctypes.c_int32(n_features),
            ctypes.c_int(1 if standardize else 0),
            ctypes.c_int(remove_mode),
            ctypes.c_int(device_code),
            keep_mult.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(num_links),
            ctypes.byref(elapsed_ms),
        )
    )
    return keep_mult, int(num_links.value), float(elapsed_ms.value)


def find_tomek_links_cv(
    X: Any,
    y: Any,
    fold_ids: Any,
    *,
    standardize: bool = True,
    remove: str = "majority",
    device: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """CV-clean single-pass Tomek Links detection on GPU or CPU (``FLC_FindTomekLinksCV``).

    Returns ``(keep_mult, exempt_fold, num_links, elapsed_ms)``. For any majority row removed due to
    a minority partner in a different fold, ``exempt_fold[q]`` records that partner's fold ID so
    CV members do not drop training rows solely because of held-out labels.
    """
    X_arr = np.ascontiguousarray(X, dtype=np.float32)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X_arr.shape}")
    y_arr = _validate_binary_labels(y, name="y")
    fids = _as_uint8_mult(fold_ids, name="fold_ids")
    n_rows, n_features = X_arr.shape
    if n_rows > _MAX_INT32 or n_features > _MAX_INT32:
        raise ValueError(f"X shape ({n_rows}, {n_features}) exceeds int32 limits")
    if y_arr.shape[0] != n_rows:
        raise ValueError(f"y length ({y_arr.shape[0]}) must match X rows ({n_rows})")
    if fids.shape[0] != n_rows:
        raise ValueError(f"fold_ids length ({fids.shape[0]}) must match X rows ({n_rows})")
    if n_features <= 0:
        raise ValueError(f"X must have at least 1 feature, got {n_features}")
    if remove == "majority":
        remove_mode = 0
    elif remove == "both":
        remove_mode = 1
    else:
        raise ValueError(f"remove must be 'majority' or 'both', got {remove!r}")
    dev_key = str(device).lower()
    if dev_key not in _TOMEK_DEVICE_MAP:
        raise ValueError(f"device must be 'auto', 'cpu', 'cuda', or 'metal', got {device!r}")
    device_code = _TOMEK_DEVICE_MAP[dev_key]

    keep_mult = np.ones(n_rows, dtype=np.uint8)
    exempt_fold = np.full(n_rows, 255, dtype=np.uint8)
    num_links = ctypes.c_int32(0)
    elapsed_ms = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_FindTomekLinksCV(
            X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            fids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(n_rows),
            ctypes.c_int32(n_features),
            ctypes.c_int(1 if standardize else 0),
            ctypes.c_int(remove_mode),
            ctypes.c_int(device_code),
            keep_mult.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            exempt_fold.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(num_links),
            ctypes.byref(elapsed_ms),
        )
    )
    return keep_mult, exempt_fold, int(num_links.value), float(elapsed_ms.value)


def prior_odds_shift(true_prior: float, train_prior: float) -> float:
    """Compute the exact log-odds shift to map balanced-training scores back to ``true_prior``.

    Implements Elkan (2001): ``delta = log(odds(true_prior) / odds(train_prior))``.
    """
    p_true = float(true_prior)
    p_train = float(train_prior)
    if not (0.0 < p_true < 1.0):
        raise ValueError(f"true_prior must be in (0, 1), got {true_prior}")
    if not (0.0 < p_train < 1.0):
        raise ValueError(f"train_prior must be in (0, 1), got {train_prior}")
    return float(math.log((p_true / (1.0 - p_true)) / (p_train / (1.0 - p_train))))


def recalibrate_prior(
    preds: Any,
    *,
    true_prior: float,
    train_prior: float,
    is_raw_score: bool = False,
) -> np.ndarray:
    """Recalibrate binary predictions trained under a resampled prior back to ``true_prior``.

    Parameters
    ----------
    preds : array-like
        Predicted probabilities in ``(0, 1)`` (if ``is_raw_score=False``) or raw log-odds
        margins (if ``is_raw_score=True``).
    true_prior : float
        Empirical positive prevalence of the target population in ``(0, 1)``.
    train_prior : float
        Effective positive prevalence seen during training (e.g. ``0.5`` after 1:1 RUS/ROS).
    is_raw_score : bool, optional (default=False)
        Whether ``preds`` are already raw log-odds margins.

    Returns
    -------
    recalibrated : np.ndarray of dtype float64
        Recalibrated probabilities (if ``is_raw_score=False``) or recalibrated raw margins
        (if ``is_raw_score=True``).
    """
    arr = np.asarray(preds, dtype=np.float64)
    orig_shape = arr.shape
    flat = np.ascontiguousarray(arr.ravel(), dtype=np.float64)
    # Validate priors up front so ValueError matches prior_odds_shift contract even for empty arrays.
    prior_odds_shift(true_prior=true_prior, train_prior=train_prior)
    out = np.empty(flat.shape, dtype=np.float64)
    _safe_call(
        _LIB.FLC_RecalibratePrior(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(flat.size),
            ctypes.c_double(float(true_prior)),
            ctypes.c_double(float(train_prior)),
            ctypes.c_int(1 if is_raw_score else 0),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(0),
        )
    )
    return out.reshape(orig_shape)
