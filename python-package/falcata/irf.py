"""Iterative Random Forests (iRF) and Generalized Random Intersection Trees (gRIT).

Implements Basu, Kumbier, Brown & Yu (2018, PNAS; arXiv:1706.08457) over Falcata's
native CPU & CUDA ``fit_many`` engine:
  1. Iteratively fits weighted random forests where each iteration samples features
     with probability proportional to the previous iteration's impurity importances.
  2. Exports every root-to-leaf decision path (feature set, branch signs, leaf size,
     leaf prediction) directly from the native forest structure.
  3. Runs native OpenMP-parallel Generalized Random Intersection Trees (gRIT) over
     the leaf-size-weighted decision paths across ``B`` bootstrap stability replicates
     trained together in one ``fit_many`` GPU/CPU batch.
"""

import ctypes
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._sklearn_params import _SklearnParamsMixin
from .basic import _LIB, _safe_call
from .fit_many import FitManyBinnedMatrix, FitManyResult, fit_many


@dataclass
class DecisionPaths:
    """CSR representation of root-to-leaf decision paths exported from a fitted forest."""

    n_models: int
    n_paths: int
    model_idx: np.ndarray
    tree_idx: np.ndarray
    leaf_value: np.ndarray
    leaf_weight: np.ndarray
    indptr: np.ndarray
    features: np.ndarray
    signs: np.ndarray

    def as_list(self, max_paths: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return decision paths as Python dicts with feature sets, signs, leaf_weight, and leaf_value."""
        lim = self.n_paths if max_paths is None else min(self.n_paths, int(max_paths))
        out: List[Dict[str, Any]] = []
        for p in range(lim):
            s = int(self.indptr[p])
            e = int(self.indptr[p + 1])
            out.append(
                {
                    "model_idx": int(self.model_idx[p]),
                    "tree_idx": int(self.tree_idx[p]),
                    "features": tuple(int(v) for v in self.features[s:e]),
                    "signs": tuple(int(v) for v in self.signs[s:e]),
                    "leaf_weight": int(self.leaf_weight[p]),
                    "leaf_value": float(self.leaf_value[p]),
                }
            )
        return out


@dataclass
class InteractionResult:
    """One candidate feature interaction recovered by Generalized RIT."""

    features: Tuple[int, ...]
    signs: Optional[Tuple[int, ...]]
    feature_names: Tuple[str, ...]
    order: int
    stability: float
    prevalence: float
    precision: float


@dataclass
class IRFResult:
    """Fitted Iterative Random Forest and stability-scored high-order interactions."""

    interactions: List[InteractionResult]
    feature_importances_: np.ndarray
    weight_history_: np.ndarray
    paths: DecisionPaths
    n_bootstrap: int
    peak_gpu_mb: float
    _final_model: Optional[FitManyResult] = None

    def predict(self, X: Any, *, num_threads: int = 0) -> np.ndarray:
        """Predict with the final weighted random forest."""
        if self._final_model is None:
            raise ValueError("Final model was not retained.")
        return self._final_model.predict(X, num_threads=num_threads).ravel()

    def to_records(self) -> List[Dict[str, Any]]:
        """Return recovered interactions as a list of plain dicts (DataFrame-ready)."""
        rows: List[Dict[str, Any]] = []
        for inter in self.interactions:
            if inter.signs is not None:
                label = "_".join(
                    f"{nm}{'+' if sg > 0 else '-'}" for nm, sg in zip(inter.feature_names, inter.signs, strict=True)
                )
            else:
                label = "_".join(inter.feature_names)
            rows.append(
                {
                    "interaction": label,
                    "features": inter.features,
                    "order": inter.order,
                    "stability": inter.stability,
                    "prevalence": inter.prevalence,
                    "precision": inter.precision,
                }
            )
        return rows

    def close(self) -> None:
        """Release retained native model handle."""
        if self._final_model is not None:
            self._final_model.close()
            self._final_model = None


def export_decision_paths(result: FitManyResult) -> DecisionPaths:
    """Export every reachable root-to-leaf decision path from a ``fit_many(..., keep_models=True)`` result."""
    with result._lock:
        if result._model_handle is None:
            raise ValueError("export_decision_paths requires a FitManyResult created with keep_models=True.")
        n_paths_c = ctypes.c_int32(0)
        n_entries_c = ctypes.c_int32(0)
        _safe_call(
            _LIB.FLC_FitManyExportPaths(
                result._model_handle,
                ctypes.byref(n_paths_c),
                ctypes.byref(n_entries_c),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        )
        n_paths = int(n_paths_c.value)
        n_entries = int(n_entries_c.value)
        model_idx = np.empty(n_paths, dtype=np.int32)
        tree_idx = np.empty(n_paths, dtype=np.int32)
        leaf_value = np.empty(n_paths, dtype=np.float64)
        leaf_weight = np.empty(n_paths, dtype=np.int32)
        indptr = np.empty(n_paths + 1, dtype=np.int32)
        features = np.empty(max(1, n_entries), dtype=np.int32)
        signs = np.empty(max(1, n_entries), dtype=np.int8)

        _safe_call(
            _LIB.FLC_FitManyExportPaths(
                result._model_handle,
                ctypes.byref(n_paths_c),
                ctypes.byref(n_entries_c),
                model_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                tree_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                leaf_value.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                leaf_weight.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                features.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                signs.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
        )
        n_models = int(result._n_models)
    return DecisionPaths(
        n_models=n_models,
        n_paths=n_paths,
        model_idx=model_idx,
        tree_idx=tree_idx,
        leaf_value=leaf_value,
        leaf_weight=leaf_weight,
        indptr=indptr,
        features=features[:n_entries].copy(),
        signs=signs[:n_entries].copy(),
    )


def generalized_rit(
    paths: DecisionPaths,
    *,
    target_threshold: Optional[float] = 0.5,
    signed: bool = False,
    n_rit_trees: int = 500,
    rit_depth: int = 5,
    n_child: int = 2,
    min_inter_size: int = 2,
    max_inter_size: int = 5,
    max_interactions: int = 200,
    feature_names: Optional[Sequence[str]] = None,
    seed: int = 42,
    num_threads: int = 0,
) -> List[InteractionResult]:
    """Run native OpenMP-parallel Generalized Random Intersection Trees (gRIT) over decision paths."""
    if paths.n_paths <= 0:
        return []
    thr = float("nan") if target_threshold is None else float(target_threshold)
    max_int = max(1, int(max_interactions))
    max_sz = max(int(min_inter_size), int(max_inter_size))

    n_out_c = ctypes.c_int32(0)
    inter_indptr = np.empty(max_int + 1, dtype=np.int32)
    inter_items = np.empty(max_int * max_sz, dtype=np.int32)
    stability = np.empty(max_int, dtype=np.float64)
    prevalence = np.empty(max_int, dtype=np.float64)
    precision = np.empty(max_int, dtype=np.float64)

    _safe_call(
        _LIB.FLC_GeneralizedRIT(
            ctypes.c_int32(int(paths.n_models)),
            ctypes.c_int32(int(paths.n_paths)),
            paths.model_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            paths.leaf_weight.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            paths.leaf_value.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            paths.indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            paths.features.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            paths.signs.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            ctypes.c_double(thr),
            ctypes.c_int32(1 if signed else 0),
            ctypes.c_int32(int(n_rit_trees)),
            ctypes.c_int32(int(rit_depth)),
            ctypes.c_int32(int(n_child)),
            ctypes.c_int32(int(min_inter_size)),
            ctypes.c_int32(max_sz),
            ctypes.c_int32(max_int),
            ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
            ctypes.c_int32(int(num_threads)),
            ctypes.byref(n_out_c),
            inter_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            inter_items.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            stability.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            prevalence.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            precision.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )

    n_found = int(n_out_c.value)
    results: List[InteractionResult] = []
    for i in range(n_found):
        s = int(inter_indptr[i])
        e = int(inter_indptr[i + 1])
        raw_items = inter_items[s:e]
        if signed:
            feats = tuple(int(v >> 1) for v in raw_items)
            sgn: Optional[Tuple[int, ...]] = tuple(1 if (int(v) & 1) else -1 for v in raw_items)
        else:
            feats = tuple(int(v) for v in raw_items)
            sgn = None
        names = tuple(feature_names[f] if feature_names is not None else f"f{f}" for f in feats)
        results.append(
            InteractionResult(
                features=feats,
                signs=sgn,
                feature_names=names,
                order=len(feats),
                stability=float(stability[i]),
                prevalence=float(prevalence[i]),
                precision=float(precision[i]),
            )
        )
    return results


def irf(
    X: Any,
    y: Any,
    *,
    task: str = "binary",
    n_iter: int = 5,
    n_estimators: int = 200,
    max_depth: int = 8,
    min_child_samples: int = 5,
    max_features: Union[str, int, float] = "sqrt",
    n_bootstrap: int = 30,
    n_rit_trees: int = 500,
    rit_depth: int = 5,
    n_child: int = 2,
    min_inter_size: int = 2,
    max_inter_size: int = 5,
    max_interactions: int = 200,
    signed: bool = False,
    target_threshold: Optional[float] = None,
    feature_names: Optional[Sequence[str]] = None,
    weight_floor: float = 0.0,
    device: str = "auto",
    gpu_device_id: int = 0,
    seed: int = 42,
    num_threads: int = 0,
    max_bin: int = 254,
) -> IRFResult:
    """Fit Iterative Random Forests (Basu et al. 2018 PNAS) and score high-order interactions.

    Parameters
    ----------
    X : array-like, DataFrame, scipy.sparse, or AnnData of shape ``(n_rows, n_features)``
        Feature matrix, binned once and shared across all iterations and bootstrap replicates.
    y : array-like of shape ``(n_rows,)``
        Binary ``{0, 1}`` or continuous target vector.
    task : ``{"binary", "regression"}``, default ``"binary"``
        Prediction task.
    n_iter : int, default ``5``
        Number of iterative feature-reweighting random forest rounds.
    n_estimators : int, default ``200``
        Trees per forest (and per bootstrap stability replicate).
    n_bootstrap : int, default ``30``
        Number of bootstrap stability replicates trained together in ONE ``fit_many`` batch.
    signed : bool, default ``False``
        When True, run signed iRF (distinguishing ``feature+`` vs ``feature-`` split directions).
    target_threshold : float, optional
        Minimum leaf value for paths sampled by gRIT. Defaults to ``0.5`` for binary tasks
        and the 75th percentile of ``y`` for regression.
    """
    if hasattr(X, "columns") and feature_names is None:
        feature_names = [str(c) for c in X.columns]
    elif hasattr(X, "var_names") and feature_names is None:
        feature_names = [str(c) for c in X.var_names]

    y_arr = np.asarray(y, dtype=np.float32).ravel()
    binned = FitManyBinnedMatrix(X, max_bin=max_bin, num_threads=num_threads)
    n_rows = binned.n_rows
    n_features = binned.n_features
    if y_arr.shape[0] != n_rows:
        binned.close()
        raise ValueError(f"y length ({y_arr.shape[0]}) must match X rows ({n_rows}).")

    if target_threshold is None:
        if task.lower() in ("binary", "classification", "logloss"):
            thr_val: Optional[float] = 0.5
        else:
            thr_val = float(np.nanpercentile(y_arr, 75.0))
    else:
        thr_val = float(target_threshold)

    try:
        weights = np.ones(n_features, dtype=np.float64) / float(n_features)
        weight_hist = np.empty((max(1, int(n_iter)), n_features), dtype=np.float64)
        peak_gpu = 0.0
        final_res: Optional[FitManyResult] = None

        for it in range(max(1, int(n_iter))):
            is_last = it == max(1, int(n_iter)) - 1
            res = fit_many(
                binned,
                y_arr[:, None],
                learner="rf",
                tasks=task,
                seeds=[int(seed) + it * 1009],
                feature_weights=None if it == 0 else weights,
                n_estimators=int(n_estimators),
                max_depth=int(max_depth),
                min_child_samples=int(min_child_samples),
                bootstrap=True,
                max_features=max_features,
                device=device,
                gpu_device_id=gpu_device_id,
                num_threads=num_threads,
                keep_models=is_last,
            )
            peak_gpu = max(peak_gpu, res.peak_gpu_mb)
            imp = res.importances_gain[0].copy()
            weight_hist[it] = imp
            if is_last:
                final_res = res
            else:
                # Update sampling weights for next iteration (with optional small floor).
                w_next = np.maximum(imp, float(weight_floor))
                if float(np.sum(w_next)) > 0.0:
                    weights = w_next / float(np.sum(w_next))
                else:
                    weights = np.ones(n_features, dtype=np.float64) / float(n_features)

        assert final_res is not None
        final_imp = weight_hist[-1].copy()
        w_boot = np.maximum(final_imp, float(weight_floor))
        if float(np.sum(w_boot)) > 0.0:
            w_boot = w_boot / float(np.sum(w_boot))
        else:
            w_boot = np.ones(n_features, dtype=np.float64) / float(n_features)

        # Bootstrap stability loop trained in ONE batched fit_many call!
        n_boot = max(1, int(n_bootstrap))
        if n_boot == 1:
            boot_paths = export_decision_paths(final_res)
        else:
            rng = np.random.default_rng(int(seed) + 77777)
            # Outer bootstrap replicate row weights (integer multinomial counts per replicate)
            # matching Basu et al. (2018) outer bootstrap stability replicates!
            boot_w = np.zeros((n_rows, n_boot), dtype=np.float32)
            for b in range(n_boot):
                idx = rng.integers(0, n_rows, size=n_rows)
                boot_w[:, b] = np.bincount(idx, minlength=n_rows).astype(np.float32)
            Y_boot = np.broadcast_to(y_arr[:, None], (n_rows, n_boot))
            boot_seeds = [int(seed) + 50_000 + b for b in range(n_boot)]
            boot_res = fit_many(
                binned,
                Y_boot,
                learner="rf",
                tasks=task,
                seeds=boot_seeds,
                row_weights=boot_w,
                feature_weights=w_boot,
                n_estimators=int(n_estimators),
                max_depth=int(max_depth),
                min_child_samples=int(min_child_samples),
                bootstrap=True,
                max_features=max_features,
                device=device,
                gpu_device_id=gpu_device_id,
                num_threads=num_threads,
                keep_models=True,
            )
            peak_gpu = max(peak_gpu, boot_res.peak_gpu_mb)
            try:
                boot_paths = export_decision_paths(boot_res)
            finally:
                boot_res.close()

        inters = generalized_rit(
            boot_paths,
            target_threshold=thr_val,
            signed=signed,
            n_rit_trees=n_rit_trees,
            rit_depth=rit_depth,
            n_child=n_child,
            min_inter_size=min_inter_size,
            max_inter_size=max_inter_size,
            max_interactions=max_interactions,
            feature_names=feature_names,
            seed=int(seed) + 99_991,
            num_threads=num_threads,
        )

        return IRFResult(
            interactions=inters,
            feature_importances_=final_imp,
            weight_history_=weight_hist,
            paths=boot_paths,
            n_bootstrap=n_boot,
            peak_gpu_mb=peak_gpu,
            _final_model=final_res,
        )
    finally:
        binned.close()


class IterativeRandomForest(_SklearnParamsMixin):
    """Scikit-learn-style Iterative Random Forest estimator for high-order interaction discovery."""

    def _sklearn_estimator_type(self) -> str:
        return "classifier" if str(self.task).lower() in ("binary", "classification", "logloss") else "regressor"

    def __init__(
        self,
        *,
        task: str = "binary",
        n_iter: int = 5,
        n_estimators: int = 200,
        max_depth: int = 8,
        min_child_samples: int = 5,
        max_features: Union[str, int, float] = "sqrt",
        n_bootstrap: int = 30,
        n_rit_trees: int = 500,
        rit_depth: int = 5,
        n_child: int = 2,
        min_inter_size: int = 2,
        max_inter_size: int = 5,
        signed: bool = False,
        target_threshold: Optional[float] = None,
        device: str = "auto",
        random_state: int = 42,
        n_jobs: int = 0,
    ) -> None:
        self.task = task
        self.n_iter = n_iter
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.max_features = max_features
        self.n_bootstrap = n_bootstrap
        self.n_rit_trees = n_rit_trees
        self.rit_depth = rit_depth
        self.n_child = n_child
        self.min_inter_size = min_inter_size
        self.max_inter_size = max_inter_size
        self.signed = signed
        self.target_threshold = target_threshold
        self.device = device
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.result_: Optional[IRFResult] = None

    def fit(self, X: Any, y: Any, feature_names: Optional[Sequence[str]] = None) -> "IterativeRandomForest":
        """Fit iterative random forests and run bootstrap-stabilized gRIT."""
        if self.result_ is not None:
            self.result_.close()
        self.result_ = irf(
            X,
            y,
            task=self.task,
            n_iter=self.n_iter,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            max_features=self.max_features,
            n_bootstrap=self.n_bootstrap,
            n_rit_trees=self.n_rit_trees,
            rit_depth=self.rit_depth,
            n_child=self.n_child,
            min_inter_size=self.min_inter_size,
            max_inter_size=self.max_inter_size,
            signed=self.signed,
            target_threshold=self.target_threshold,
            feature_names=feature_names,
            device=self.device,
            seed=self.random_state,
            num_threads=self.n_jobs,
        )
        self.feature_importances_ = self.result_.feature_importances_
        self.interactions_ = self.result_.interactions
        if self._sklearn_estimator_type() == "classifier":
            self.classes_ = np.unique(np.asarray(y))
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict using the final weighted random forest."""
        if self.result_ is None:
            raise ValueError("IterativeRandomForest is not fitted yet.")
        preds = self.result_.predict(X, num_threads=int(self.n_jobs))
        if self.task.lower() in ("binary", "classification", "logloss"):
            return (preds >= 0.5).astype(np.int32)
        return preds

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities for binary tasks."""
        if self.result_ is None:
            raise ValueError("IterativeRandomForest is not fitted yet.")
        p1 = np.clip(self.result_.predict(X, num_threads=int(self.n_jobs)), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def score(self, X: Any, y: Any) -> float:
        """Return accuracy for classification tasks or :math:`R^2` for regression tasks."""
        y_arr = np.asarray(y)
        preds = self.predict(X)
        if self._sklearn_estimator_type() == "classifier":
            return float(np.mean(preds == y_arr))
        y_f = y_arr.astype(np.float64)
        p_f = preds.astype(np.float64)
        ss_res = float(np.sum((y_f - p_f) ** 2))
        ss_tot = float(np.sum((y_f - np.mean(y_f)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0.0 else (1.0 if ss_res == 0.0 else 0.0)


__all__ = [
    "DecisionPaths",
    "IRFResult",
    "InteractionResult",
    "IterativeRandomForest",
    "export_decision_paths",
    "generalized_rit",
    "irf",
]
