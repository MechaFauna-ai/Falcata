# coding: utf-8
"""Statistically-backed feature selection (Boruta, Altmann, Vita/Janitza) built on ``fit_many``."""

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from .fit_many import FitManyBinnedMatrix, fit_many


@dataclass
class BorutaResult:
    """Result of ``falcata.select.boruta()``."""

    decision: np.ndarray  # str array of {"Confirmed", "Tentative", "Rejected"}
    support_: np.ndarray  # bool[p]: Confirmed features
    support_weak_: np.ndarray  # bool[p]: Tentative features
    ranking_: np.ndarray  # int[p]: 1=Confirmed, 2=Tentative, 3+=Rejected
    importance_history: np.ndarray  # float64[n_runs, p]
    shadow_max_history: np.ndarray  # float64[n_runs]
    hits: np.ndarray  # int32[p]
    n_runs: int
    feature_names: List[str]


@dataclass
class SelectionPValuesResult:
    """Result of ``falcata.select.altmann()`` or ``falcata.select.vita()``."""

    importance: np.ndarray  # float64[p]
    pvalue: np.ndarray  # float64[p]
    pvalue_bh: np.ndarray  # float64[p] (Benjamini-Hochberg adjusted)
    feature_names: List[str]
    null_importances: Optional[np.ndarray] = None  # float64[n_perm, p] for Altmann
    null_size: int = 0


def _bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg step-up FDR adjustment."""
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adj = ranked * (float(m) / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    return out


def _prepare_xy(
    X: Any,
    y: Any,
    task: str,
    feature_names: Optional[Sequence[str]],
) -> Tuple[np.ndarray, np.ndarray, str, List[str]]:
    if hasattr(X, "columns") and hasattr(X, "to_numpy"):
        names = [str(c) for c in X.columns] if feature_names is None else [str(c) for c in feature_names]
        X_arr = np.ascontiguousarray(X.to_numpy(dtype=np.float32, copy=False), dtype=np.float32)
    elif hasattr(X, "toarray") and hasattr(X, "nnz"):
        X_arr = np.ascontiguousarray(X.toarray(), dtype=np.float32)
        names = [f"f{i}" for i in range(X_arr.shape[1])] if feature_names is None else [str(c) for c in feature_names]
    else:
        X_arr = np.ascontiguousarray(X, dtype=np.float32)
        names = [f"f{i}" for i in range(X_arr.shape[1])] if feature_names is None else [str(c) for c in feature_names]
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X_arr.shape}.")

    y_raw = np.asarray(y).ravel()
    if y_raw.shape[0] != X_arr.shape[0]:
        raise ValueError(f"X rows ({X_arr.shape[0]}) != y length ({y_raw.shape[0]}).")

    t_key = task.lower()
    if t_key == "auto":
        uniq = np.unique(y_raw[np.isfinite(y_raw)]) if y_raw.dtype.kind in ("f", "i", "u") else np.unique(y_raw)
        if uniq.size == 2 and (y_raw.dtype.kind in ("i", "u", "b", "U", "S", "O") or set(uniq.tolist()) <= {0.0, 1.0}):
            t_key = "binary"
        else:
            t_key = "regression"

    if t_key in ("binary", "classification"):
        uniq, inv = np.unique(y_raw, return_inverse=True)
        if uniq.size != 2:
            raise ValueError(f"Binary classification expects 2 unique classes, got {uniq.size}.")
        y_f32 = inv.astype(np.float32)
        t_key = "binary"
    elif t_key == "regression":
        y_f32 = np.ascontiguousarray(y_raw, dtype=np.float32)
    else:
        raise ValueError(f"Unknown task={task!r}; expected 'auto', 'regression', or 'binary'.")

    return X_arr, y_f32, t_key, names


def boruta(
    X: Any,
    y: Any,
    *,
    task: str = "auto",
    max_runs: int = 100,
    p_value: float = 0.01,
    perc: float = 100.0,
    two_step: bool = True,
    n_estimators: int = 500,
    max_depth: int = 7,
    min_child_samples: int = 2,
    max_features: Union[str, int, float] = "sqrt",
    seed: int = 42,
    device: str = "auto",
    num_threads: int = 0,
    max_active_slots: int = 0,
    max_bin: int = 254,
    feature_names: Optional[Sequence[str]] = None,
) -> BorutaResult:
    """Boruta all-relevant feature selection (Kursa & Rudnicki 2010) with zero-copy Feistel shadow features.

    Bins ``X`` once and runs each iteration through ``fit_many`` with virtual permuted shadow columns
    (indices ``[p, 2p)``) so shadow matrices are never allocated in host or GPU memory.
    """
    from scipy.stats import binomtest  # noqa: PLC0415  # optional: the module must import without scipy

    X_arr, y_f32, eff_task, names = _prepare_xy(X, y, task, feature_names)
    n_rows, n_feat = X_arr.shape
    if n_rows <= 2 or n_feat == 0:
        raise ValueError("X must have at least 3 rows and 1 feature.")

    binned = FitManyBinnedMatrix(X_arr, max_bin=max_bin, num_threads=num_threads)
    Y_col = y_f32[:, None]

    # Status: 0 = Tentative, 1 = Confirmed, -1 = Rejected
    status = np.zeros(n_feat, dtype=np.int8)
    hits = np.zeros(n_feat, dtype=np.int32)
    reject_iter = np.full(n_feat, max_runs + 1, dtype=np.int32)
    imp_hist: List[np.ndarray] = []
    shadow_hist: List[float] = []

    for run in range(1, int(max_runs) + 1):
        tentative = np.flatnonzero(status == 0)
        if tentative.size == 0:
            break
        active_real = np.flatnonzero(status >= 0)
        # Ensure at least 5 shadow features (Boruta's shadow-pool floor when few active features remain).
        if active_real.size >= 5:
            shadow_src = active_real
        else:
            reps = (5 + active_real.size - 1) // active_real.size
            shadow_src = np.tile(active_real, reps)[:5]

        # Build feature mask: real indices in [0, p) + virtual Feistel shadows in [p, 2p).
        # Note: if shadow_src has duplicates when active_real < 5, deduplicate mask indices.
        mask = [int(f) for f in active_real] + [int(f) + n_feat for f in np.unique(shadow_src)]

        res = fit_many(
            binned,
            Y_col,
            learner="rf",
            tasks=[eff_task],
            seeds=[int((seed + run * 1009) & 0xFFFFFFFF)],
            feature_masks=[mask],
            n_features_out=2 * n_feat,
            perm_seeds=[int((seed ^ 0x5A5A5A5A) + run * 7919) & 0xFFFFFFFF],
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            min_child_samples=int(min_child_samples),
            bootstrap=True,
            max_features=max_features,
            device=device,
            num_threads=num_threads,
            max_active_slots=max_active_slots,
            keep_models=False,
        )

        # Unnormalized gain importances over [0, 2p): first p are real, last p are zero-copy shadows.
        imp_all = res.importances_gain_raw[0]
        imp_real = imp_all[:n_feat]
        imp_shadow = imp_all[n_feat:]
        active_shadow_vals = imp_shadow[np.unique(shadow_src)]
        shadow_thr = float(np.percentile(active_shadow_vals, perc)) if active_shadow_vals.size > 0 else 0.0

        imp_hist.append(imp_real.copy())
        shadow_hist.append(shadow_thr)

        # Update hits for tentative features that strictly beat shadow threshold.
        for f in tentative:
            if imp_real[f] > shadow_thr:
                hits[f] += 1

        # Binomial significance testing with Bonferroni / two-step Benjamini-Hochberg correction.
        n_test = int(tentative.size)
        p_acc = np.array([binomtest(int(hits[f]), run, p=0.5, alternative="greater").pvalue for f in tentative])
        p_rej = np.array([binomtest(int(hits[f]), run, p=0.5, alternative="less").pvalue for f in tentative])

        if two_step:
            # boruta_py / Boruta two-step: FDR (BH) + Bonferroni guard across current iterations.
            acc_mask = (_bh_adjust(p_acc) <= p_value) & (p_acc <= p_value / max(1, run))
            rej_mask = (_bh_adjust(p_rej) <= p_value) & (p_rej <= p_value / max(1, run))
        else:
            bonf = p_value / max(1, n_test)
            acc_mask = p_acc <= bonf
            rej_mask = p_rej <= bonf

        for idx_local, f in enumerate(tentative):
            if acc_mask[idx_local]:
                status[f] = 1
            elif rej_mask[idx_local]:
                status[f] = -1
                reject_iter[f] = run

    decisions = np.where(status == 1, "Confirmed", np.where(status == 0, "Tentative", "Rejected"))
    support = status == 1
    support_weak = status == 0
    ranking = np.ones(n_feat, dtype=np.int32)
    ranking[status == 0] = 2
    rej_idx = np.flatnonzero(status == -1)
    if rej_idx.size > 0:
        # Later-rejected features receive better (smaller) ranks starting at 3.
        mean_imp = np.mean(np.vstack(imp_hist), axis=0) if imp_hist else np.zeros(n_feat)
        rej_order = rej_idx[np.lexsort((-mean_imp[rej_idx], -reject_iter[rej_idx]))]
        for rank_off, f in enumerate(rej_order):
            ranking[f] = 3 + rank_off

    return BorutaResult(
        decision=decisions,
        support_=support,
        support_weak_=support_weak,
        ranking_=ranking,
        importance_history=np.vstack(imp_hist) if imp_hist else np.zeros((0, n_feat), dtype=np.float64),
        shadow_max_history=np.asarray(shadow_hist, dtype=np.float64),
        hits=hits,
        n_runs=len(imp_hist),
        feature_names=names,
    )


def altmann(
    X: Any,
    y: Any,
    *,
    task: str = "auto",
    n_permutations: int = 100,
    n_estimators: int = 500,
    max_depth: int = 7,
    min_child_samples: int = 2,
    max_features: Union[str, int, float] = "sqrt",
    seed: int = 42,
    device: str = "auto",
    num_threads: int = 0,
    max_active_slots: int = 0,
    max_bin: int = 254,
    feature_names: Optional[Sequence[str]] = None,
) -> SelectionPValuesResult:
    """Altmann et al. (2010) / ``ranger::importance_pvalues(..., method='altmann')`` in ONE ``fit_many`` batch.

    Bins ``X`` once and fits the observed forest plus all ``n_permutations`` response-permuted null
    forests simultaneously in a single batched CPU/GPU call.
    """
    X_arr, y_f32, eff_task, names = _prepare_xy(X, y, task, feature_names)
    n_rows = X_arr.shape[0]
    n_perm = max(1, int(n_permutations))

    rng = np.random.default_rng(int(seed))
    Y_batch = np.empty((n_rows, 1 + n_perm), dtype=np.float32)
    Y_batch[:, 0] = y_f32
    for b in range(n_perm):
        Y_batch[:, 1 + b] = y_f32[rng.permutation(n_rows)]

    seeds = [int((seed + k * 1009) & 0xFFFFFFFF) for k in range(1 + n_perm)]
    binned = FitManyBinnedMatrix(X_arr, max_bin=max_bin, num_threads=num_threads)
    res = fit_many(
        binned,
        Y_batch,
        learner="rf",
        tasks=eff_task,
        seeds=seeds,
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        min_child_samples=int(min_child_samples),
        bootstrap=True,
        max_features=max_features,
        device=device,
        num_threads=num_threads,
        max_active_slots=max_active_slots,
        keep_models=False,
    )

    obs_imp = res.importances_gain_raw[0].astype(np.float64)
    null_imp = res.importances_gain_raw[1:].astype(np.float64)
    # Exact ranger::importance_pvalues(method='altmann') empirical p-value: (count(null >= obs) + 1) / (B + 1).
    ge_cnt = np.sum(null_imp >= obs_imp[None, :], axis=0)
    pvals = (ge_cnt.astype(np.float64) + 1.0) / float(n_perm + 1)

    return SelectionPValuesResult(
        importance=obs_imp,
        pvalue=pvals,
        pvalue_bh=_bh_adjust(pvals),
        feature_names=names,
        null_importances=null_imp,
        null_size=n_perm,
    )


def vita(
    X: Any,
    y: Any,
    *,
    task: str = "auto",
    n_folds: int = 2,
    n_estimators: int = 500,
    max_depth: int = 7,
    min_child_samples: int = 2,
    max_features: Union[str, int, float] = "sqrt",
    seed: int = 42,
    device: str = "auto",
    num_threads: int = 0,
    max_active_slots: int = 0,
    max_bin: int = 254,
    feature_names: Optional[Sequence[str]] = None,
) -> SelectionPValuesResult:
    """Vita / Janitza et al. (2018) cross-validated permutation importance & non-positive null p-values.

    Matches ``ranger::importance_pvalues(..., method='janitza')``: fits ``n_folds`` cross-validated
    forests in a single ``fit_many`` batch using row-weight masks, computes holdout permutation
    importance on each validation fold, and mirrors non-positive importances around 0 to form the
    empirical null distribution ``M = M_neg U {0} U (-M_neg)``.
    """
    X_arr, y_f32, eff_task, names = _prepare_xy(X, y, task, feature_names)
    n_rows, n_feat = X_arr.shape
    k_folds = max(2, int(n_folds))

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_rows)
    fold_ids = np.empty(n_rows, dtype=np.int32)
    fold_ids[perm] = np.arange(n_rows, dtype=np.int32) % k_folds

    Y_folds = np.repeat(y_f32[:, None], k_folds, axis=1)
    W_folds = np.ones((n_rows, k_folds), dtype=np.float32)
    for k in range(k_folds):
        W_folds[fold_ids == k, k] = 0.0

    seeds = [int((seed + k * 2027) & 0xFFFFFFFF) for k in range(k_folds)]
    binned = FitManyBinnedMatrix(X_arr, max_bin=max_bin, num_threads=num_threads)
    res = fit_many(
        binned,
        Y_folds,
        learner="rf",
        tasks=eff_task,
        seeds=seeds,
        row_weights=W_folds,
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        min_child_samples=int(min_child_samples),
        bootstrap=True,
        max_features=max_features,
        device=device,
        num_threads=num_threads,
        max_active_slots=max_active_slots,
        keep_models=True,
    )

    def _loss(y_true: np.ndarray, pred: np.ndarray) -> float:
        if eff_task == "binary":
            p_clip = np.clip(pred, 1e-12, 1.0 - 1e-12)
            return float(np.mean((y_true - p_clip) ** 2))
        return float(np.mean((y_true - pred) ** 2))

    # Compute holdout cross-validated permutation importance per feature across all k_folds.
    cv_imp = np.zeros(n_feat, dtype=np.float64)
    base_preds_all = res.predict(X_arr)
    for k in range(k_folds):
        val_mask = fold_ids == k
        X_val = X_arr[val_mask]
        y_val = y_f32[val_mask].astype(np.float64)
        n_val = X_val.shape[0]
        if n_val <= 1:
            continue
        base_loss = _loss(y_val, base_preds_all[val_mask, k])
        # Only features actually split on in fold k can have non-zero permutation importance!
        used_feats = np.flatnonzero(res.importances_split[k] > 0)
        X_perm = X_val.copy()
        for f in used_feats:
            orig_col = X_val[:, f]
            X_perm[:, f] = orig_col[rng.permutation(n_val)]
            p_perm = res.predict(X_perm)[:, k]
            cv_imp[f] += (_loss(y_val, p_perm) - base_loss) / float(k_folds)
            X_perm[:, f] = orig_col

    # Janitza / Vita mirrored non-positive empirical null distribution:
    #   M = {v : v <= 0} U {-v : v < 0}
    neg = cv_imp[cv_imp < 0.0]
    zeros = cv_imp[cv_imp == 0.0]
    if neg.size == 0:
        # Degenerate case (all importances strictly > 0): conservative p=1.0 for non-positive, small for positive.
        pvals = np.where(cv_imp > 0.0, 1.0 / float(n_feat + 1), 1.0)
        null_n = 0
    else:
        null_dist = np.concatenate([neg, zeros, -neg])
        null_n = int(null_dist.size)
        # Empirical upper-tail p-value P(M >= imp[j]) (exact Janitza 2018 / ranger::importance_pvalues)
        pvals = np.array([float(np.mean(null_dist >= v)) for v in cv_imp], dtype=np.float64)

    return SelectionPValuesResult(
        importance=cv_imp,
        pvalue=pvals,
        pvalue_bh=_bh_adjust(pvals),
        feature_names=names,
        null_importances=None,
        null_size=null_n,
    )


__all__ = ["BorutaResult", "SelectionPValuesResult", "altmann", "boruta", "vita"]
