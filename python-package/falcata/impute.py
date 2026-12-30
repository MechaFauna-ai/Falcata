# coding: utf-8
"""Chained-forest imputation (missForest / missRanger with PMM) built on ``fit_many`` (CPU & CUDA)."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._sklearn_params import _SklearnParamsMixin
from .fit_many import FitManyBinnedMatrix, FitManyResult, fit_many


@dataclass
class MissForestResult:
    """Result returned by ``falcata.impute.missforest()``."""

    X_imputed: Any
    oob_error: Dict[str, float]  # per-column NRMSE (continuous) or PFC (categorical)
    oob_nrmse: float  # aggregate continuous OOB NRMSE
    oob_pfc: float  # aggregate categorical OOB PFC
    n_iter: int
    mode: str
    imputer: "MissForestImputer"


def _pmm_match(
    pred_obs: np.ndarray,
    y_obs: np.ndarray,
    pred_miss: np.ndarray,
    pmm_k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Predictive Mean Matching (matching ``missRanger``): match each missing prediction to k nearest observed."""
    k = max(1, min(int(pmm_k), int(pred_obs.size)))
    order = np.argsort(pred_obs, kind="mergesort")
    sorted_p = pred_obs[order]
    sorted_y = y_obs[order]
    n_obs = sorted_p.size
    pos = np.searchsorted(sorted_p, pred_miss)
    out = np.empty(pred_miss.size, dtype=np.float64)
    for i in range(pred_miss.size):
        c = int(pos[i])
        lo = max(0, c - k)
        hi = min(n_obs, c + k)
        window_idx = np.arange(lo, hi)
        dists = np.abs(sorted_p[window_idx] - pred_miss[i])
        if window_idx.size > k:
            top_k_local = np.argpartition(dists, k - 1)[:k]
            cand = window_idx[top_k_local]
        else:
            cand = window_idx
        pick = int(cand[int(rng.integers(0, cand.size))])
        out[i] = float(sorted_y[pick])
    return out


class MissForestImputer(_SklearnParamsMixin):
    """Chained-forest imputer supporting mixed continuous/categorical data, PMM, and out-of-sample ``transform``.

    Parameters
    ----------
    max_iter : int, default ``10``
        Maximum number of chained imputation iterations.
    n_estimators : int, default ``100``
        Number of trees per column forest.
    max_depth : int, default ``8``
        Maximum tree depth per forest.
    max_features : ``"sqrt"``, float, or int, default ``"sqrt"``
        Candidate features sampled per split node.
    mode : ``{"jacobi", "sequential"}``, default ``"jacobi"``
        - ``"jacobi"`` (default): bins the current matrix once per iteration and trains all incomplete
          columns simultaneously in a single ``fit_many`` batch (ideal for GPU and wide omics tables).
        - ``"sequential"``: original Stekhoven & Bühlmann (2012) Gauss-Seidel ordering, updating each
          column in order of increasing missingness before fitting the next column.
    pmm_k : int, default ``0``
        If ``> 0``, apply Predictive Mean Matching (``missRanger``) drawing from the ``pmm_k`` nearest
        observed donors for continuous columns (typically ``3`` or ``5``).
    categorical_features : sequence of int or str, optional
        Indices or column names of categorical columns (pandas category/object columns are auto-detected).
    seed : int, default ``42``
        Deterministic RNG seed.
    device : ``{"auto", "cpu", "cuda"}``, default ``"auto"``
        Execution backend.
    """

    def __init__(
        self,
        *,
        max_iter: int = 10,
        n_estimators: int = 100,
        max_depth: int = 8,
        min_child_samples: int = 2,
        max_features: Union[str, int, float] = "sqrt",
        mode: str = "jacobi",
        pmm_k: int = 0,
        categorical_features: Optional[Sequence[Union[int, str]]] = None,
        seed: int = 42,
        device: str = "auto",
        num_threads: int = 0,
        max_active_slots: int = 0,
        max_bin: int = 254,
    ) -> None:
        if mode not in ("jacobi", "sequential"):
            raise ValueError(f"mode must be 'jacobi' or 'sequential', got {mode!r}.")
        self.max_iter = int(max_iter)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_child_samples = int(min_child_samples)
        self.max_features = max_features
        self.mode = mode
        self.pmm_k = int(pmm_k)
        self.categorical_features = categorical_features
        self.seed = int(seed)
        self.device = device
        self.num_threads = int(num_threads)
        self.max_active_slots = int(max_active_slots)
        self.max_bin = int(max_bin)

    def _encode_input(
        self, X: Any, *, fit_schema: bool
    ) -> Tuple[np.ndarray, np.ndarray, List[str], bool, Optional[Any]]:
        """Encode ndarray / DataFrame into float32 matrix + boolean missing mask."""
        is_df = hasattr(X, "columns") and hasattr(X, "dtypes")
        orig_index = X.index if is_df else None
        if is_df:
            col_names = [str(c) for c in X.columns]
            n_rows, n_cols = X.shape
            if fit_schema:
                cat_set = set()
                if self.categorical_features is not None:
                    for v in self.categorical_features:
                        cat_set.add(col_names.index(v) if isinstance(v, str) else int(v))
                self._cat_cols_: List[int] = []
                self._cat_categories_: Dict[int, np.ndarray] = {}
                for j, c in enumerate(X.columns):
                    dt = X[c].dtype
                    if j in cat_set or str(dt) == "category" or dt.kind == "O" or str(dt).startswith("string"):
                        self._cat_cols_.append(j)
            arr = np.empty((n_rows, n_cols), dtype=np.float32)
            for j, c in enumerate(X.columns):
                s = X[c]
                if j in self._cat_cols_:
                    if fit_schema:
                        cat_s = s.astype("category")
                        self._cat_categories_[j] = np.asarray(cat_s.cat.categories)
                        codes = cat_s.cat.codes.to_numpy(dtype=np.float32)
                    else:
                        cats = self._cat_categories_[j]
                        cat_map = {val: idx for idx, val in enumerate(cats.tolist())}
                        codes = np.array(
                            [
                                cat_map.get(val, -1)
                                if not (val is None or (isinstance(val, float) and np.isnan(val)))
                                else -1
                                for val in s.tolist()
                            ],
                            dtype=np.float32,
                        )
                    arr[:, j] = np.where(codes < 0, np.nan, codes)
                else:
                    arr[:, j] = s.to_numpy(dtype=np.float32)
        else:
            raw = np.asarray(X, dtype=np.float32)
            if raw.ndim != 2:
                raise ValueError(f"Expected 2-D array, got shape {raw.shape}.")
            n_rows, n_cols = raw.shape
            col_names = [f"col_{j}" for j in range(n_cols)]
            arr = raw.copy()
            if fit_schema:
                self._cat_cols_ = []
                self._cat_categories_ = {}
                if self.categorical_features is not None:
                    for v in self.categorical_features:
                        j = int(v)
                        self._cat_cols_.append(j)
                        obs = arr[:, j][np.isfinite(arr[:, j])]
                        uniq = np.unique(obs)
                        self._cat_categories_[j] = uniq
                # Remap categorical columns to dense 0..K-1 codes.
                for j in self._cat_cols_:
                    cats = self._cat_categories_[j]
                    col = arr[:, j]
                    mapped = np.full(n_rows, np.nan, dtype=np.float32)
                    for code, val in enumerate(cats):
                        mapped[col == val] = float(code)
                    arr[:, j] = mapped
            else:
                for j in self._cat_cols_:
                    cats = self._cat_categories_[j]
                    col = arr[:, j]
                    mapped = np.full(n_rows, np.nan, dtype=np.float32)
                    for code, val in enumerate(cats):
                        mapped[col == val] = float(code)
                    arr[:, j] = mapped

        miss_mask = ~np.isfinite(arr)
        return arr, miss_mask, col_names, is_df, orig_index

    def _decode_output(self, arr: np.ndarray, col_names: List[str], is_df: bool, orig_index: Any) -> Any:
        if is_df:
            import pandas as pd  # noqa: PLC0415

            data: Dict[str, Any] = {}
            for j, name in enumerate(col_names):
                if j in self._cat_cols_:
                    cats = self._cat_categories_[j]
                    codes = np.clip(np.rint(arr[:, j]).astype(np.int64), 0, max(0, len(cats) - 1))
                    data[name] = pd.Categorical.from_codes(codes, categories=cats)
                else:
                    data[name] = arr[:, j].astype(np.float64)
            return pd.DataFrame(data, index=orig_index)

        out = arr.copy()
        for j in self._cat_cols_:
            cats = self._cat_categories_[j]
            if len(cats) > 0:
                codes = np.clip(np.rint(out[:, j]).astype(np.int64), 0, len(cats) - 1)
                out[:, j] = cats[codes].astype(np.float32)
        return out

    def fit_transform(self, X: Any) -> MissForestResult:
        """Fit chained forests on incomplete ``X`` and return a :class:`MissForestResult`."""
        arr, miss_mask, col_names, is_df, orig_index = self._encode_input(X, fit_schema=True)
        n_rows, n_cols = arr.shape
        self._col_names_ = col_names
        self._n_cols_ = n_cols
        cat_set = set(self._cat_cols_)

        # Step 1: Initial mean/mode fill (remembered for out-of-sample transform).
        self._init_fill_ = np.zeros(n_cols, dtype=np.float32)
        X_cur = arr.copy()
        for j in range(n_cols):
            obs = arr[~miss_mask[:, j], j]
            if obs.size == 0:
                fill_val = 0.0
            elif j in cat_set:
                vals, cnts = np.unique(obs, return_counts=True)
                fill_val = float(vals[int(np.argmax(cnts))])
            else:
                fill_val = float(np.mean(obs))
            self._init_fill_[j] = np.float32(fill_val)
            X_cur[miss_mask[:, j], j] = self._init_fill_[j]

        miss_counts = miss_mask.sum(axis=0)
        incomplete_cols = [
            int(j) for j in np.argsort(miss_counts, kind="mergesort") if miss_counts[j] > 0 and miss_counts[j] < n_rows
        ]
        self._incomplete_cols_ = incomplete_cols
        self._final_models_: List[Tuple[int, str, int, FitManyResult, Optional[np.ndarray], Optional[np.ndarray]]] = []

        if not incomplete_cols:
            out_x = self._decode_output(X_cur, col_names, is_df, orig_index)
            return MissForestResult(
                X_imputed=out_x,
                oob_error={},
                oob_nrmse=float("nan"),
                oob_pfc=float("nan"),
                n_iter=0,
                mode=self.mode,
                imputer=self,
            )

        rng = np.random.default_rng(self.seed)
        prev_delta_num = float("inf")
        prev_delta_cat = float("inf")
        prev_X = X_cur.copy()
        best_X = X_cur.copy()
        best_oob: Dict[str, float] = {}
        best_models: List[Tuple[int, str, int, FitManyResult, Optional[np.ndarray], Optional[np.ndarray]]] = []
        n_iter_done = 0

        for it in range(1, self.max_iter + 1):
            X_old = X_cur.copy()
            iter_oob: Dict[str, float] = {}
            iter_models: List[Tuple[int, str, int, FitManyResult, Optional[np.ndarray], Optional[np.ndarray]]] = []

            if self.mode == "jacobi":
                # Batched Jacobi iteration: bin X_cur ONCE and train ALL incomplete columns in ONE fit_many call!
                binned = FitManyBinnedMatrix(X_cur, max_bin=self.max_bin, num_threads=self.num_threads)
                Y_cols: List[np.ndarray] = []
                W_cols: List[np.ndarray] = []
                tasks: List[str] = []
                excl: List[int] = []
                seeds: List[int] = []
                col_slices: List[Tuple[int, int, int, int]] = []  # (col_j, start_m, n_models_for_j, n_classes)

                for j in incomplete_cols:
                    obs_w = (~miss_mask[:, j]).astype(np.float32)
                    st_m = len(Y_cols)
                    if j in cat_set:
                        n_cls = max(2, len(self._cat_categories_[j]))
                        if n_cls == 2:
                            Y_cols.append((X_cur[:, j] >= 0.5).astype(np.float32))
                            W_cols.append(obs_w)
                            tasks.append("binary")
                            excl.append(j)
                            seeds.append(int((self.seed + it * 10007 + j * 97) & 0xFFFFFFFF))
                            col_slices.append((j, st_m, 1, 2))
                        else:
                            for c in range(n_cls):
                                Y_cols.append((np.rint(X_cur[:, j]) == c).astype(np.float32))
                                W_cols.append(obs_w)
                                tasks.append("binary")
                                excl.append(j)
                                seeds.append(int((self.seed + it * 10007 + j * 97 + c) & 0xFFFFFFFF))
                            col_slices.append((j, st_m, n_cls, n_cls))
                    else:
                        Y_cols.append(X_cur[:, j].astype(np.float32))
                        W_cols.append(obs_w)
                        tasks.append("regression")
                        excl.append(j)
                        seeds.append(int((self.seed + it * 10007 + j * 97) & 0xFFFFFFFF))
                        col_slices.append((j, st_m, 1, 1))

                Y_mat = np.ascontiguousarray(np.column_stack(Y_cols), dtype=np.float32)
                W_mat = np.ascontiguousarray(np.column_stack(W_cols), dtype=np.float32)
                res = fit_many(
                    binned,
                    Y_mat,
                    learner="rf",
                    tasks=tasks,
                    seeds=seeds,
                    exclude_feature=excl,
                    row_weights=W_mat,
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    min_child_samples=self.min_child_samples,
                    bootstrap=True,
                    max_features=self.max_features,
                    device=self.device,
                    num_threads=self.num_threads,
                    max_active_slots=self.max_active_slots,
                    return_oob_predictions=True,
                    return_train_predictions=True,
                    keep_models=True,
                )

                assert res.train_predictions is not None
                assert res.oob_predictions is not None
                for j, st_m, cnt_m, n_cls in col_slices:
                    m_mask = miss_mask[:, j]
                    o_mask = ~m_mask
                    if j in cat_set:
                        if n_cls == 2:
                            p_miss = res.train_predictions[m_mask, st_m]
                            X_cur[m_mask, j] = (p_miss >= 0.5).astype(np.float32)
                            oob_p = res.oob_predictions[o_mask, st_m]
                            valid = np.isfinite(oob_p)
                            if np.any(valid):
                                y_true = (arr[o_mask, j][valid] >= 0.5).astype(np.int32)
                                y_hat = (oob_p[valid] >= 0.5).astype(np.int32)
                                iter_oob[col_names[j]] = float(np.mean(y_hat != y_true))
                        else:
                            p_miss = res.train_predictions[m_mask, st_m : st_m + cnt_m]
                            X_cur[m_mask, j] = np.argmax(p_miss, axis=1).astype(np.float32)
                            oob_p = res.oob_predictions[o_mask, st_m : st_m + cnt_m]
                            valid = np.all(np.isfinite(oob_p), axis=1)
                            if np.any(valid):
                                y_true = np.rint(arr[o_mask, j][valid]).astype(np.int32)
                                y_hat = np.argmax(oob_p[valid], axis=1).astype(np.int32)
                                iter_oob[col_names[j]] = float(np.mean(y_hat != y_true))
                        iter_models.append((j, "cat", n_cls, res, None, None))
                    else:
                        p_miss = res.train_predictions[m_mask, st_m]
                        p_obs = res.train_predictions[o_mask, st_m]
                        y_obs = arr[o_mask, j].astype(np.float64)
                        if self.pmm_k > 0:
                            X_cur[m_mask, j] = _pmm_match(p_obs, y_obs, p_miss, self.pmm_k, rng).astype(np.float32)
                        else:
                            X_cur[m_mask, j] = p_miss.astype(np.float32)
                        oob_p = res.oob_predictions[o_mask, st_m]
                        valid = np.isfinite(oob_p)
                        var_y = float(np.var(y_obs[valid])) if np.any(valid) else 0.0
                        if np.any(valid) and var_y > 1e-12:
                            mse = float(np.mean((y_obs[valid] - oob_p[valid]) ** 2))
                            iter_oob[col_names[j]] = float(np.sqrt(mse / var_y))
                        iter_models.append((j, "num", st_m, res, p_obs.copy(), y_obs.copy()))
            else:
                # Sequential Gauss-Seidel missForest ordering (updates X_cur after each column).
                for j in incomplete_cols:
                    m_mask = miss_mask[:, j]
                    o_mask = ~m_mask
                    obs_w = o_mask.astype(np.float32)[:, None]
                    if j in cat_set:
                        n_cls = max(2, len(self._cat_categories_[j]))
                        if n_cls == 2:
                            Y_j = (X_cur[:, j] >= 0.5).astype(np.float32)[:, None]
                            t_j = ["binary"]
                            ex_j = [j]
                            sd_j = [int((self.seed + it * 10007 + j * 97) & 0xFFFFFFFF)]
                        else:
                            Y_j = np.column_stack(
                                [(np.rint(X_cur[:, j]) == c).astype(np.float32) for c in range(n_cls)]
                            )
                            obs_w = np.repeat(obs_w, n_cls, axis=1)
                            t_j = ["binary"] * n_cls
                            ex_j = [j] * n_cls
                            sd_j = [int((self.seed + it * 10007 + j * 97 + c) & 0xFFFFFFFF) for c in range(n_cls)]
                    else:
                        n_cls = 1
                        Y_j = X_cur[:, j].astype(np.float32)[:, None]
                        t_j = ["regression"]
                        ex_j = [j]
                        sd_j = [int((self.seed + it * 10007 + j * 97) & 0xFFFFFFFF)]

                    res_j = fit_many(
                        X_cur,
                        Y_j,
                        learner="rf",
                        tasks=t_j,
                        seeds=sd_j,
                        exclude_feature=ex_j,
                        row_weights=obs_w,
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        min_child_samples=self.min_child_samples,
                        bootstrap=True,
                        max_features=self.max_features,
                        max_bin=self.max_bin,
                        device=self.device,
                        num_threads=self.num_threads,
                        max_active_slots=self.max_active_slots,
                        return_oob_predictions=True,
                        return_train_predictions=True,
                        keep_models=True,
                    )
                    assert res_j.train_predictions is not None
                    assert res_j.oob_predictions is not None
                    if j in cat_set:
                        if n_cls == 2:
                            X_cur[m_mask, j] = (res_j.train_predictions[m_mask, 0] >= 0.5).astype(np.float32)
                            oob_p = res_j.oob_predictions[o_mask, 0]
                            valid = np.isfinite(oob_p)
                            if np.any(valid):
                                iter_oob[col_names[j]] = float(
                                    np.mean((oob_p[valid] >= 0.5) != (arr[o_mask, j][valid] >= 0.5))
                                )
                        else:
                            X_cur[m_mask, j] = np.argmax(res_j.train_predictions[m_mask], axis=1).astype(np.float32)
                            oob_p = res_j.oob_predictions[o_mask]
                            valid = np.all(np.isfinite(oob_p), axis=1)
                            if np.any(valid):
                                iter_oob[col_names[j]] = float(
                                    np.mean(
                                        np.argmax(oob_p[valid], axis=1)
                                        != np.rint(arr[o_mask, j][valid]).astype(np.int32)
                                    )
                                )
                        iter_models.append((j, "cat", n_cls, res_j, None, None))
                    else:
                        p_miss = res_j.train_predictions[m_mask, 0]
                        p_obs = res_j.train_predictions[o_mask, 0]
                        y_obs = arr[o_mask, j].astype(np.float64)
                        if self.pmm_k > 0:
                            X_cur[m_mask, j] = _pmm_match(p_obs, y_obs, p_miss, self.pmm_k, rng).astype(np.float32)
                        else:
                            X_cur[m_mask, j] = p_miss.astype(np.float32)
                        oob_p = res_j.oob_predictions[o_mask, 0]
                        valid = np.isfinite(oob_p)
                        var_y = float(np.var(y_obs[valid])) if np.any(valid) else 0.0
                        if np.any(valid) and var_y > 1e-12:
                            iter_oob[col_names[j]] = float(np.sqrt(np.mean((y_obs[valid] - oob_p[valid]) ** 2) / var_y))
                        iter_models.append((j, "num", 0, res_j, p_obs.copy(), y_obs.copy()))

            # Stekhoven & Buhlmann (2012) stopping criterion.
            num_cols_inc = [j for j in incomplete_cols if j not in cat_set]
            cat_cols_inc = [j for j in incomplete_cols if j in cat_set]
            delta_num = 0.0
            if num_cols_inc:
                diff = X_cur[:, num_cols_inc].astype(np.float64) - X_old[:, num_cols_inc].astype(np.float64)
                denom = float(np.sum(X_cur[:, num_cols_inc].astype(np.float64) ** 2))
                delta_num = float(np.sum(diff * diff)) / max(denom, 1e-12)
            delta_cat = 0.0
            if cat_cols_inc:
                n_na_cat = int(miss_mask[:, cat_cols_inc].sum())
                changed = int(np.sum(np.rint(X_cur[:, cat_cols_inc]) != np.rint(X_old[:, cat_cols_inc])))
                delta_cat = float(changed) / max(1, n_na_cat)

            n_iter_done = it
            improved = (not num_cols_inc or delta_num < prev_delta_num) and (
                not cat_cols_inc or delta_cat <= prev_delta_cat
            )
            if it > 1 and not improved:
                # Restore previous iteration's matrix (exact missForest stopping rule).
                best_X = prev_X
                break

            prev_delta_num = delta_num
            prev_delta_cat = delta_cat
            prev_X = X_cur.copy()
            best_X = X_cur.copy()
            best_oob = iter_oob
            best_models = iter_models
            if (not num_cols_inc or delta_num < 1e-6) and (not cat_cols_inc or delta_cat == 0.0):
                break

        self._final_models_ = best_models
        self._jacobi_col_slices_ = None
        num_oobs = [best_oob[col_names[j]] for j in incomplete_cols if j not in cat_set and col_names[j] in best_oob]
        cat_oobs = [best_oob[col_names[j]] for j in incomplete_cols if j in cat_set and col_names[j] in best_oob]
        agg_nrmse = float(np.mean(num_oobs)) if num_oobs else float("nan")
        agg_pfc = float(np.mean(cat_oobs)) if cat_oobs else float("nan")

        out_x = self._decode_output(best_X, col_names, is_df, orig_index)
        return MissForestResult(
            X_imputed=out_x,
            oob_error=best_oob,
            oob_nrmse=agg_nrmse,
            oob_pfc=agg_pfc,
            n_iter=n_iter_done,
            mode=self.mode,
            imputer=self,
        )

    def transform(self, X: Any) -> Any:
        """Apply fitted chained forests out-of-sample to impute new incomplete data ``X``."""
        arr, miss_mask, col_names, is_df, orig_index = self._encode_input(X, fit_schema=False)
        X_cur = arr.copy()
        for j in range(self._n_cols_):
            X_cur[miss_mask[:, j], j] = self._init_fill_[j]

        if not self._final_models_:
            return self._decode_output(X_cur, col_names, is_df, orig_index)

        rng = np.random.default_rng(self.seed + 99991)
        if self.mode == "jacobi":
            # Shared FitManyResult holds all models; predict once per pass (2 passes for chained refinement).
            shared_res = self._final_models_[0][3]
            for _ in range(2):
                preds = shared_res.predict(X_cur)
                cursor = 0
                for j, kind, arg, _res, p_obs, y_obs in self._final_models_:
                    m_mask = miss_mask[:, j]
                    if kind == "cat":
                        n_cls = arg
                        cnt_m = 1 if n_cls == 2 else n_cls
                        if np.any(m_mask):
                            if n_cls == 2:
                                X_cur[m_mask, j] = (preds[m_mask, cursor] >= 0.5).astype(np.float32)
                            else:
                                X_cur[m_mask, j] = np.argmax(preds[m_mask, cursor : cursor + cnt_m], axis=1).astype(
                                    np.float32
                                )
                        cursor += cnt_m
                    else:
                        if np.any(m_mask):
                            p_miss = preds[m_mask, cursor]
                            if self.pmm_k > 0 and p_obs is not None and y_obs is not None:
                                X_cur[m_mask, j] = _pmm_match(p_obs, y_obs, p_miss, self.pmm_k, rng).astype(np.float32)
                            else:
                                X_cur[m_mask, j] = p_miss.astype(np.float32)
                        cursor += 1
        else:
            for _ in range(2):
                for j, kind, arg, res_j, p_obs, y_obs in self._final_models_:
                    m_mask = miss_mask[:, j]
                    if not np.any(m_mask):
                        continue
                    preds = res_j.predict(X_cur)
                    if kind == "cat":
                        if arg == 2:
                            X_cur[m_mask, j] = (preds[m_mask, 0] >= 0.5).astype(np.float32)
                        else:
                            X_cur[m_mask, j] = np.argmax(preds[m_mask], axis=1).astype(np.float32)
                    else:
                        p_miss = preds[m_mask, 0]
                        if self.pmm_k > 0 and p_obs is not None and y_obs is not None:
                            X_cur[m_mask, j] = _pmm_match(p_obs, y_obs, p_miss, self.pmm_k, rng).astype(np.float32)
                        else:
                            X_cur[m_mask, j] = p_miss.astype(np.float32)

        return self._decode_output(X_cur, col_names, is_df, orig_index)


def missforest(
    X: Any,
    *,
    max_iter: int = 10,
    n_estimators: int = 100,
    max_depth: int = 8,
    min_child_samples: int = 2,
    max_features: Union[str, int, float] = "sqrt",
    mode: str = "jacobi",
    pmm_k: int = 0,
    categorical_features: Optional[Sequence[Union[int, str]]] = None,
    n_imputations: int = 1,
    seed: int = 42,
    device: str = "auto",
    num_threads: int = 0,
    max_active_slots: int = 0,
    max_bin: int = 254,
) -> Union[MissForestResult, List[MissForestResult]]:
    """Chained-forest imputation (Stekhoven & Bühlmann 2012 ``missForest`` + ``missRanger`` PMM).

    Defaults to ``mode="jacobi"`` (all columns within an iteration trained as one batched ``fit_many``
    call on CPU or CUDA); pass ``mode="sequential"`` for the original Gauss-Seidel ordering.
    Set ``n_imputations > 1`` for multiple imputation with independent seeds.
    """
    n_imp = max(1, int(n_imputations))
    results: List[MissForestResult] = []
    for m in range(n_imp):
        imp = MissForestImputer(
            max_iter=max_iter,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_child_samples=min_child_samples,
            max_features=max_features,
            mode=mode,
            pmm_k=pmm_k,
            categorical_features=categorical_features,
            seed=int(seed) + m * 1009,
            device=device,
            num_threads=num_threads,
            max_active_slots=max_active_slots,
            max_bin=max_bin,
        )
        results.append(imp.fit_transform(X))
    return results[0] if n_imp == 1 else results


__all__ = ["MissForestImputer", "MissForestResult", "missforest"]
