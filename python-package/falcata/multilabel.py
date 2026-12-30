# coding: utf-8
"""Multi-label and multi-output models: batched ``fit_many`` binary relevance, classifier chains, and vector-leaf SketchBoost."""

from typing import Any, List, Optional, Sequence, Union

import numpy as np

from ._sklearn_params import _SklearnParamsMixin
from .basic import Booster, Dataset, _resolve_device_type
from .engine import train
from .fit_many import FitManyBinnedMatrix, FitManyResult, fit_many


def _to_f32_2d(arr: Any, name: str) -> np.ndarray:
    if hasattr(arr, "toarray") and hasattr(arr, "nnz"):
        out = np.ascontiguousarray(arr.toarray(), dtype=np.float32)
    else:
        out = np.ascontiguousarray(arr, dtype=np.float32)
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {out.shape}.")
    return out


class MultiOutputFalcataClassifier(_SklearnParamsMixin):
    """Binary-relevance multi-label classifier backed by a single batched ``fit_many`` call (CPU & CUDA).

    Every label's model is bit-identical to training an independent single-label ``fit_many`` model
    with the same per-label seed.
    """

    _estimator_type = "classifier"
    _is_multi_output = True

    def __init__(
        self,
        *,
        learner: str = "gbdt",
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        max_features: Union[str, int, float] = 1.0,
        reg_lambda: float = 1.0,
        min_child_samples: int = 2,
        early_stopping_window: int = 0,
        seed: int = 42,
        device: str = "auto",
        num_threads: int = 0,
        max_active_slots: int = 0,
        max_bin: int = 254,
    ) -> None:
        self.learner = learner
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.max_features = max_features
        self.reg_lambda = reg_lambda
        self.min_child_samples = min_child_samples
        self.early_stopping_window = early_stopping_window
        self.seed = seed
        self.device = device
        self.num_threads = num_threads
        self.max_active_slots = max_active_slots
        self.max_bin = max_bin
        self._result: Optional[FitManyResult] = None
        self.n_labels_: int = 0

    def fit(self, X: Any, Y: Any) -> "MultiOutputFalcataClassifier":
        """Fit ``L`` independent binary classifiers in one batched ``fit_many`` call."""
        X_arr = _to_f32_2d(X, "X")
        Y_arr = _to_f32_2d(Y, "Y")
        if X_arr.shape[0] != Y_arr.shape[0]:
            raise ValueError(f"X rows ({X_arr.shape[0]}) != Y rows ({Y_arr.shape[0]}).")
        self.n_labels_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=np.int64) for _ in range(self.n_labels_)]
        seed = int(self.seed)
        seeds = [int((seed + j * 1009) & 0xFFFFFFFF) for j in range(self.n_labels_)]
        self._result = fit_many(
            X_arr,
            Y_arr,
            learner=self.learner,
            tasks="binary",
            seeds=seeds,
            n_estimators=int(self.n_estimators),
            max_depth=int(self.max_depth),
            learning_rate=float(self.learning_rate),
            subsample=float(self.subsample),
            bootstrap=self.learner == "rf",
            max_features=self.max_features,
            reg_lambda=float(self.reg_lambda),
            min_child_samples=int(self.min_child_samples),
            early_stopping_window=int(self.early_stopping_window),
            max_bin=int(self.max_bin),
            device=self.device,
            num_threads=int(self.num_threads),
            max_active_slots=int(self.max_active_slots),
            keep_models=True,
        )
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return predicted positive-class probabilities of shape ``(n_samples, n_labels)``."""
        if self._result is None:
            raise ValueError("Model is not fitted yet.")
        return self._result.predict(_to_f32_2d(X, "X"))

    def predict(self, X: Any, threshold: float = 0.5) -> np.ndarray:
        """Return binary multi-label predictions of shape ``(n_samples, n_labels)``."""
        return (self.predict_proba(X) >= threshold).astype(np.int32)

    def score(self, X: Any, Y: Any) -> float:
        """Return subset exact-match accuracy across all labels."""
        Y_arr = np.asarray(Y)
        return float(np.mean(np.all(self.predict(X) == Y_arr, axis=1)))


class MultiOutputFalcataRegressor(_SklearnParamsMixin):
    """Multi-output regressor backed by a single batched ``fit_many`` call (CPU & CUDA)."""

    _estimator_type = "regressor"
    _is_multi_output = True

    def __init__(
        self,
        *,
        learner: str = "gbdt",
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        max_features: Union[str, int, float] = 1.0,
        reg_lambda: float = 1.0,
        min_child_samples: int = 2,
        early_stopping_window: int = 0,
        seed: int = 42,
        device: str = "auto",
        num_threads: int = 0,
        max_active_slots: int = 0,
        max_bin: int = 254,
    ) -> None:
        self.learner = learner
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.max_features = max_features
        self.reg_lambda = reg_lambda
        self.min_child_samples = min_child_samples
        self.early_stopping_window = early_stopping_window
        self.seed = seed
        self.device = device
        self.num_threads = num_threads
        self.max_active_slots = max_active_slots
        self.max_bin = max_bin
        self._result: Optional[FitManyResult] = None
        self.n_outputs_: int = 0

    def fit(self, X: Any, Y: Any) -> "MultiOutputFalcataRegressor":
        """Fit ``T`` independent regressors in one batched ``fit_many`` call."""
        X_arr = _to_f32_2d(X, "X")
        Y_arr = _to_f32_2d(Y, "Y")
        self.n_outputs_ = Y_arr.shape[1]
        seed = int(self.seed)
        seeds = [int((seed + j * 1009) & 0xFFFFFFFF) for j in range(self.n_outputs_)]
        self._result = fit_many(
            X_arr,
            Y_arr,
            learner=self.learner,
            tasks="regression",
            seeds=seeds,
            n_estimators=int(self.n_estimators),
            max_depth=int(self.max_depth),
            learning_rate=float(self.learning_rate),
            subsample=float(self.subsample),
            bootstrap=self.learner == "rf",
            max_features=self.max_features,
            reg_lambda=float(self.reg_lambda),
            min_child_samples=int(self.min_child_samples),
            early_stopping_window=int(self.early_stopping_window),
            max_bin=int(self.max_bin),
            device=self.device,
            num_threads=int(self.num_threads),
            max_active_slots=int(self.max_active_slots),
            keep_models=True,
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Return multi-output predictions of shape ``(n_samples, n_outputs)``."""
        if self._result is None:
            raise ValueError("Model is not fitted yet.")
        return self._result.predict(_to_f32_2d(X, "X"))

    def score(self, X: Any, Y: Any) -> float:
        """Return uniform-average coefficient of determination :math:`R^2` across outputs."""
        y_true = np.asarray(Y, dtype=np.float64)
        y_pred = np.asarray(self.predict(X), dtype=np.float64)
        ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
        ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=0)
        nonzero = ss_tot > 0.0
        r2 = np.where(nonzero, 1.0 - ss_res / np.where(nonzero, ss_tot, 1.0), np.where(ss_res == 0.0, 1.0, 0.0))
        return float(np.mean(r2))


class FalcataClassifierChain(_SklearnParamsMixin):
    """Classifier chain (Read et al. 2011) trained in ONE batched ``fit_many`` pass over ``[X, Y]``.

    At training time every link uses the true earlier labels as extra features, so all ``L`` links
    are independent and train simultaneously via per-link CSR ``feature_masks``.
    """

    _estimator_type = "classifier"
    _is_multi_output = True

    def __init__(
        self,
        *,
        order: Optional[Sequence[int]] = None,
        learner: str = "gbdt",
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        max_features: Union[str, int, float] = 1.0,
        reg_lambda: float = 1.0,
        min_child_samples: int = 2,
        seed: int = 42,
        device: str = "auto",
        num_threads: int = 0,
        max_active_slots: int = 0,
        max_bin: int = 254,
    ) -> None:
        self.order = order
        self.learner = learner
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.max_features = max_features
        self.reg_lambda = reg_lambda
        self.min_child_samples = min_child_samples
        self.seed = seed
        self.device = device
        self.num_threads = num_threads
        self.max_active_slots = max_active_slots
        self.max_bin = max_bin
        self._result: Optional[FitManyResult] = None
        self.order_: List[int] = []
        self.n_features_in_: int = 0
        self.n_labels_: int = 0

    def fit(self, X: Any, Y: Any) -> "FalcataClassifierChain":
        """Fit all ``L`` chain classifiers simultaneously in one ``fit_many`` batch."""
        X_arr = _to_f32_2d(X, "X")
        Y_arr = _to_f32_2d(Y, "Y")
        n_feat = X_arr.shape[1]
        n_lbl = Y_arr.shape[1]
        self.n_features_in_ = n_feat
        self.n_labels_ = n_lbl
        self.classes_ = [np.array([0, 1], dtype=np.int64) for _ in range(n_lbl)]

        if self.order is None:
            self.order_ = list(range(n_lbl))
        else:
            self.order_ = [int(i) for i in self.order]
            if sorted(self.order_) != list(range(n_lbl)):
                raise ValueError(f"order must be a permutation of 0..{n_lbl - 1}.")

        # Concatenate [X, Y] once, bin once, and give link k features [0..p-1] + earlier chain labels!
        XY = np.ascontiguousarray(np.hstack([X_arr, Y_arr]), dtype=np.float32)
        base_feats = list(range(n_feat))
        masks: List[List[int]] = []
        Y_ordered = np.empty_like(Y_arr)
        for pos, lbl_idx in enumerate(self.order_):
            earlier = [n_feat + self.order_[prev] for prev in range(pos)]
            masks.append(base_feats + earlier)
            Y_ordered[:, pos] = Y_arr[:, lbl_idx]

        seed = int(self.seed)
        seeds = [int((seed + pos * 1009) & 0xFFFFFFFF) for pos in range(n_lbl)]
        self._result = fit_many(
            XY,
            Y_ordered,
            learner=self.learner,
            tasks="binary",
            seeds=seeds,
            feature_masks=masks,
            n_estimators=int(self.n_estimators),
            max_depth=int(self.max_depth),
            learning_rate=float(self.learning_rate),
            subsample=float(self.subsample),
            bootstrap=self.learner == "rf",
            max_features=self.max_features,
            reg_lambda=float(self.reg_lambda),
            min_child_samples=int(self.min_child_samples),
            max_bin=int(self.max_bin),
            device=self.device,
            num_threads=int(self.num_threads),
            max_active_slots=int(self.max_active_slots),
            keep_models=True,
        )
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict multi-label probabilities sequentially along the chain order."""
        if self._result is None:
            raise ValueError("Model is not fitted yet.")
        X_arr = _to_f32_2d(X, "X")
        n_test = X_arr.shape[0]
        XY_buf = np.zeros((n_test, self.n_features_in_ + self.n_labels_), dtype=np.float32)
        XY_buf[:, : self.n_features_in_] = X_arr
        probs = np.empty((n_test, self.n_labels_), dtype=np.float64)

        for pos, lbl_idx in enumerate(self.order_):
            all_p = self._result.predict(XY_buf)
            p_pos = all_p[:, pos]
            probs[:, lbl_idx] = p_pos
            XY_buf[:, self.n_features_in_ + lbl_idx] = (p_pos >= 0.5).astype(np.float32)
        return probs

    def predict(self, X: Any, threshold: float = 0.5) -> np.ndarray:
        """Predict binary multi-label targets of shape ``(n_samples, n_labels)``."""
        return (self.predict_proba(X) >= threshold).astype(np.int32)

    def score(self, X: Any, Y: Any) -> float:
        """Return subset exact-match accuracy across all labels."""
        Y_arr = np.asarray(Y)
        return float(np.mean(np.all(self.predict(X) == Y_arr, axis=1)))


class FalcataClassifierChainEnsemble(_SklearnParamsMixin):
    """Ensemble of ``n_chains`` Classifier Chains with random label orderings trained in ONE ``fit_many`` batch."""

    _estimator_type = "classifier"
    _is_multi_output = True

    def __init__(
        self,
        *,
        n_chains: int = 5,
        learner: str = "gbdt",
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        max_features: Union[str, int, float] = 1.0,
        reg_lambda: float = 1.0,
        min_child_samples: int = 2,
        seed: int = 42,
        device: str = "auto",
        num_threads: int = 0,
        max_active_slots: int = 0,
        max_bin: int = 254,
    ) -> None:
        self.n_chains = n_chains
        self.learner = learner
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.max_features = max_features
        self.reg_lambda = reg_lambda
        self.min_child_samples = min_child_samples
        self.seed = seed
        self.device = device
        self.num_threads = num_threads
        self.max_active_slots = max_active_slots
        self.max_bin = max_bin
        self._result: Optional[FitManyResult] = None
        self.orders_: List[List[int]] = []
        self.n_features_in_: int = 0
        self.n_labels_: int = 0

    def fit(self, X: Any, Y: Any) -> "FalcataClassifierChainEnsemble":
        """Bin ``[X, Y]`` ONCE and fit all ``n_chains * n_labels`` models in ONE ``fit_many`` call."""
        X_arr = _to_f32_2d(X, "X")
        Y_arr = _to_f32_2d(Y, "Y")
        n_feat = X_arr.shape[1]
        n_lbl = Y_arr.shape[1]
        self.n_features_in_ = n_feat
        self.n_labels_ = n_lbl
        self.classes_ = [np.array([0, 1], dtype=np.int64) for _ in range(n_lbl)]

        n_chains = max(1, int(self.n_chains))
        seed = int(self.seed)
        rng = np.random.default_rng(seed)
        self.orders_ = [rng.permutation(n_lbl).tolist() for _ in range(n_chains)]
        XY = np.ascontiguousarray(np.hstack([X_arr, Y_arr]), dtype=np.float32)
        binned_xy = FitManyBinnedMatrix(XY, max_bin=int(self.max_bin), num_threads=int(self.num_threads))

        base_feats = list(range(n_feat))
        masks: List[List[int]] = []
        Y_cols: List[np.ndarray] = []
        seeds: List[int] = []
        for c_idx, order in enumerate(self.orders_):
            for pos, lbl_idx in enumerate(order):
                earlier = [n_feat + order[prev] for prev in range(pos)]
                masks.append(base_feats + earlier)
                Y_cols.append(Y_arr[:, lbl_idx])
                seeds.append(int((seed + c_idx * 100003 + pos * 1009) & 0xFFFFFFFF))

        Y_all = np.ascontiguousarray(np.column_stack(Y_cols), dtype=np.float32)
        self._result = fit_many(
            binned_xy,
            Y_all,
            learner=self.learner,
            tasks="binary",
            seeds=seeds,
            feature_masks=masks,
            n_estimators=int(self.n_estimators),
            max_depth=int(self.max_depth),
            learning_rate=float(self.learning_rate),
            subsample=float(self.subsample),
            bootstrap=self.learner == "rf",
            max_features=self.max_features,
            reg_lambda=float(self.reg_lambda),
            min_child_samples=int(self.min_child_samples),
            device=self.device,
            num_threads=int(self.num_threads),
            max_active_slots=int(self.max_active_slots),
            keep_models=True,
        )
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Average predicted probabilities across all random-order chains."""
        if self._result is None:
            raise ValueError("Model is not fitted yet.")
        X_arr = _to_f32_2d(X, "X")
        n_test = X_arr.shape[0]
        acc = np.zeros((n_test, self.n_labels_), dtype=np.float64)
        for c_idx, order in enumerate(self.orders_):
            XY_buf = np.zeros((n_test, self.n_features_in_ + self.n_labels_), dtype=np.float32)
            XY_buf[:, : self.n_features_in_] = X_arr
            base_m = c_idx * self.n_labels_
            for pos, lbl_idx in enumerate(order):
                p_pos = self._result.predict(XY_buf)[:, base_m + pos]
                acc[:, lbl_idx] += p_pos
                XY_buf[:, self.n_features_in_ + lbl_idx] = (p_pos >= 0.5).astype(np.float32)
        return acc / float(len(self.orders_))

    def predict(self, X: Any, threshold: float = 0.5) -> np.ndarray:
        """Return thresholded ensemble binary predictions."""
        return (self.predict_proba(X) >= threshold).astype(np.int32)

    def score(self, X: Any, Y: Any) -> float:
        """Return subset exact-match accuracy across all labels."""
        Y_arr = np.asarray(Y)
        return float(np.mean(np.all(self.predict(X) == Y_arr, axis=1)))


class VectorLeafMultiLabelClassifier(_SklearnParamsMixin):
    """Single shared-structure vector-leaf GBDT with SketchBoost output sketching (CPU & CUDA)."""

    _estimator_type = "classifier"
    _is_multi_output = True

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.1,
        sketch_method: str = "top_k",
        sketch_dim: int = 16,
        reg_lambda: float = 1.0,
        seed: int = 42,
        device: str = "auto",
        num_threads: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.sketch_method = sketch_method
        self.sketch_dim = sketch_dim
        self.reg_lambda = reg_lambda
        self.seed = seed
        self.device = device
        self.num_threads = num_threads
        self.booster_: Optional[Booster] = None
        self.n_labels_: int = 0

    def fit(self, X: Any, Y: Any) -> "VectorLeafMultiLabelClassifier":
        """Fit a single vector-leaf multi-label GBDT using SketchBoost output sketching."""
        X_arr = _to_f32_2d(X, "X")
        Y_arr = _to_f32_2d(Y, "Y")
        self.n_labels_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=np.int64) for _ in range(self.n_labels_)]
        if self.device == "cpu":
            dev_str = "cpu"
        elif self.device in ("cuda", "gpu"):
            dev_str = "cuda"
        elif self.device == "metal":
            dev_str = "metal"
        else:
            # Preserve existing CPU default on non-Metal hosts; route "auto" to Metal on Apple Silicon.
            dev_str = "metal" if _resolve_device_type("auto") == "metal" else "cpu"
        self._resolved_device_ = dev_str
        ds_params = {"device_type": dev_str}
        dtrain = Dataset(X_arr, label=Y_arr, params=ds_params)
        params = {
            "objective": "multi_label",
            "num_class": self.n_labels_,
            "tree_mode": "vector_leaf",
            "sketch_method": self.sketch_method,
            "sketch_dim": min(int(self.sketch_dim), self.n_labels_),
            "num_leaves": int(self.num_leaves),
            "max_depth": int(self.max_depth),
            "learning_rate": float(self.learning_rate),
            "lambda_l2": float(self.reg_lambda),
            "device_type": dev_str,
            "seed": int(self.seed),
            "verbose": -1,
        }
        if int(self.num_threads) > 0:
            params["num_threads"] = int(self.num_threads)
        self.booster_ = train(params, dtrain, num_boost_round=int(self.n_estimators))
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return predicted probabilities of shape ``(n_samples, n_labels)``."""
        if self.booster_ is None:
            raise ValueError("Model is not fitted yet.")
        X_arr = _to_f32_2d(X, "X")
        pred_dev = (
            "metal"
            if (getattr(self, "_resolved_device_", "cpu") == "metal" and _resolve_device_type("auto") == "metal")
            else "cpu"
        )
        preds = np.asarray(self.booster_.predict(X_arr, device=pred_dev), dtype=np.float64)
        return preds.reshape(X_arr.shape[0], self.n_labels_)

    def predict(self, X: Any, threshold: float = 0.5) -> np.ndarray:
        """Return thresholded multi-label binary predictions."""
        return (self.predict_proba(X) >= threshold).astype(np.int32)

    def score(self, X: Any, Y: Any) -> float:
        """Return subset exact-match accuracy across all labels."""
        Y_arr = np.asarray(Y)
        return float(np.mean(np.all(self.predict(X) == Y_arr, axis=1)))


__all__ = [
    "FalcataClassifierChain",
    "FalcataClassifierChainEnsemble",
    "MultiOutputFalcataClassifier",
    "MultiOutputFalcataRegressor",
    "VectorLeafMultiLabelClassifier",
]
