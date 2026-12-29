# coding: utf-8
"""Gene Regulatory Network inference (GENIE3, GRNBoost2, SCENIC+ region-to-gene) built on ``fit_many``."""

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .fit_many import FitManyBinnedMatrix, fit_many

DEMON_SEED = 666
EARLY_STOP_WINDOW_LENGTH = 25

RF_KWARGS: Dict[str, Any] = {
    "n_estimators": 1000,
    "max_features": "sqrt",
    "max_depth": 8,
    "min_child_samples": 1,
    "bootstrap": True,
}

ET_KWARGS: Dict[str, Any] = {
    "n_estimators": 1000,
    "max_features": "sqrt",
    "max_depth": 8,
    "min_child_samples": 1,
    "bootstrap": False,
}

GBM_KWARGS: Dict[str, Any] = {
    "learning_rate": 0.01,
    "n_estimators": 500,
    "max_features": 0.1,
    "max_depth": 3,
    "subsample": 1.0,
}

SGBM_KWARGS: Dict[str, Any] = {
    "learning_rate": 0.01,
    "n_estimators": 5000,
    "max_features": 0.1,
    "max_depth": 3,
    "subsample": 0.9,
}


def _extract_matrix_and_names(
    data: Any,
    names: Optional[Sequence[str]],
    *,
    layer: Optional[str] = None,
    kind: str = "gene",
) -> Tuple[Any, List[str]]:
    """Normalize ndarray / DataFrame / scipy.sparse / AnnData into (matrix, col_names) without densifying sparse."""
    # AnnData duck-typing (avoid eager anndata import)
    if hasattr(data, "X") and hasattr(data, "var_names"):
        mat = data.layers[layer] if (layer is not None and hasattr(data, "layers")) else data.X
        col_names = [str(g) for g in data.var_names] if names is None else [str(g) for g in names]
        return mat, col_names
    # pandas DataFrame
    if hasattr(data, "columns") and hasattr(data, "to_numpy"):
        col_names = [str(c) for c in data.columns] if names is None else [str(c) for c in names]
        return data.to_numpy(dtype=np.float32, copy=False), col_names
    # scipy sparse or numpy array
    mat = data
    n_cols = int(mat.shape[1])
    if names is None:
        col_names = [f"{kind}_{i}" for i in range(n_cols)]
    else:
        col_names = [str(g) for g in names]
        if len(col_names) != n_cols:
            raise ValueError(f"{kind}_names length ({len(col_names)}) != matrix columns ({n_cols}).")
    return mat, col_names


def _slice_columns_float32(mat: Any, col_indices: Sequence[int]) -> np.ndarray:
    """Extract only requested columns as C-contiguous float32 (avoids densifying non-TF columns of sparse input)."""
    idx = np.asarray(col_indices, dtype=np.int64)
    if hasattr(mat, "tocsc") and hasattr(mat, "nnz"):
        sub = mat.tocsc()[:, idx]
        return np.ascontiguousarray(sub.toarray(), dtype=np.float32)
    arr = np.asarray(mat)
    return np.ascontiguousarray(arr[:, idx], dtype=np.float32)


def _is_oob_heuristic_supported(regressor_type: str, regressor_kwargs: Mapping[str, Any]) -> bool:
    rt = regressor_type.upper()
    sub = float(regressor_kwargs.get("subsample", 1.0))
    return rt in ("GBM", "SGBM", "GBDT") and sub < 1.0


def diy(
    expression_data: Any,
    regressor_type: str = "GBM",
    regressor_kwargs: Optional[Mapping[str, Any]] = None,
    gene_names: Optional[Sequence[str]] = None,
    tf_names: Union[str, Sequence[str], None] = "all",
    client_or_address: Any = None,
    early_stop_window_length: int = EARLY_STOP_WINDOW_LENGTH,
    limit: Optional[int] = None,
    seed: Optional[int] = DEMON_SEED,
    verbose: bool = False,
    *,
    device: str = "auto",
    num_threads: int = 0,
    max_active_slots: int = 0,
    max_bin: int = 254,
    layer: Optional[str] = None,
) -> Any:
    """Drop-in replacement for ``arboreto.algo.diy`` backed by Falcata's batched ``fit_many`` engine.

    Matches ``arboreto/core.py`` semantics:

    - Excludes each target gene from its own candidate regulators (no self-regulation edges).
    - For stochastic GBM (``subsample < 1``), stops each target independently when the mean
      OOB loss improvement over the last ``early_stop_window_length`` (default 25) rounds turns
      negative, and multiplies normalized importances by ``n_iters_fitted`` so edge weights remain
      comparable across targets.
    - Returns a ``pandas.DataFrame`` with columns ``['TF', 'target', 'importance']``, filtered to
      ``importance > 0`` and sorted descending by ``importance``.
    """
    import pandas as pd  # noqa: PLC0415

    del client_or_address, verbose  # accepted for 1-line arboreto drop-in compatibility

    mat, all_genes = _extract_matrix_and_names(expression_data, gene_names, layer=layer, kind="gene")
    n_cells, n_genes = int(mat.shape[0]), int(mat.shape[1])
    if n_cells <= 1 or n_genes <= 1:
        return pd.DataFrame(columns=["TF", "target", "importance"])

    if tf_names is None or (isinstance(tf_names, str) and tf_names.lower() == "all"):
        tf_set = set(all_genes)
    else:
        tf_set = {str(t) for t in tf_names}

    tf_col_indices = [i for i, g in enumerate(all_genes) if g in tf_set]
    tf_list = [all_genes[i] for i in tf_col_indices]
    if not tf_col_indices:
        return pd.DataFrame(columns=["TF", "target", "importance"])

    tf_name_to_pos = {name: pos for pos, name in enumerate(tf_list)}

    rt = regressor_type.upper()
    if rt == "RF":
        defaults = RF_KWARGS
        learner = "rf"
    elif rt == "ET":
        defaults = ET_KWARGS
        learner = "extra_trees"
    elif rt in ("GBM", "SGBM", "GBDT"):
        defaults = SGBM_KWARGS if rt == "SGBM" else GBM_KWARGS
        learner = "gbdt"
    else:
        raise ValueError(f"Unsupported regressor_type={regressor_type!r}; expected 'RF', 'ET', or 'GBM'.")

    kw: Dict[str, Any] = dict(defaults)
    if regressor_kwargs is not None:
        kw.update(regressor_kwargs)

    use_oob_es = _is_oob_heuristic_supported(rt, kw)
    eff_es_win = int(early_stop_window_length) if use_oob_es else 0

    # Extract TF matrix once and bin once on CPU/GPU.
    X_tf = _slice_columns_float32(mat, tf_col_indices)
    binned_tf = FitManyBinnedMatrix(X_tf, max_bin=max_bin, num_threads=num_threads)

    # Extract targets in chunks to bound host memory on wide single-cell matrices.
    base_seed = DEMON_SEED if seed is None else int(seed)
    chunk_size = max(1, min(n_genes, 4096))
    n_tfs = len(tf_list)

    tf_col_out: List[np.ndarray] = []
    tgt_col_out: List[np.ndarray] = []
    imp_col_out: List[np.ndarray] = []
    tf_names_arr = np.asarray(tf_list, dtype=object)

    for g0 in range(0, n_genes, chunk_size):
        g1 = min(n_genes, g0 + chunk_size)
        batch_indices = list(range(g0, g1))
        Y_chunk = _slice_columns_float32(mat, batch_indices)

        # Skip constant targets (zero variance) just like arboreto.
        var_mask = np.nanstd(Y_chunk, axis=0) > 1e-12
        active_local = np.flatnonzero(var_mask)
        if active_local.size == 0:
            continue

        active_genes = [all_genes[g0 + int(i)] for i in active_local]
        Y_act = np.ascontiguousarray(Y_chunk[:, active_local], dtype=np.float32)

        # Exclude target gene itself from its own TF predictors (exact arboreto clean() semantics).
        excl = [tf_name_to_pos.get(g, -1) for g in active_genes]
        # Skip targets where removing self leaves zero TFs.
        valid_pos = [k for k, ex in enumerate(excl) if (n_tfs - (1 if ex >= 0 else 0)) > 0]
        if not valid_pos:
            continue
        if len(valid_pos) < len(active_genes):
            active_genes = [active_genes[k] for k in valid_pos]
            Y_act = np.ascontiguousarray(Y_act[:, valid_pos], dtype=np.float32)
            excl = [excl[k] for k in valid_pos]

        # Per-target deterministic seeds (same seed gives identical target model regardless of batching).
        seeds = [int((base_seed + (g0 + int(active_local[k])) * 1009) & 0xFFFFFFFF) for k in valid_pos]

        res = fit_many(
            binned_tf,
            Y_act,
            learner=learner,
            tasks="regression",
            seeds=seeds,
            exclude_feature=excl,
            n_estimators=int(kw.get("n_estimators", 500)),
            max_depth=int(kw.get("max_depth", 3 if learner == "gbdt" else 8)),
            min_child_samples=int(kw.get("min_child_samples", kw.get("min_samples_leaf", 2))),
            learning_rate=float(kw.get("learning_rate", 0.01)),
            reg_lambda=float(kw.get("reg_lambda", 1.0)),
            subsample=float(kw.get("subsample", 1.0)),
            bootstrap=bool(kw.get("bootstrap", learner == "rf")),
            max_features=kw.get("max_features", "sqrt" if learner != "gbdt" else 0.1),
            early_stopping_window=eff_es_win,
            device=device,
            num_threads=num_threads,
            max_active_slots=max_active_slots,
            keep_models=False,
        )

        # Exact arboreto/core.py:to_feature_importances() scaling:
        #   - Stochastic GBM with OOB early stopping: normalized_importances * n_iters_fitted
        #   - RF / ET / fixed-round GBM: normalized_importances
        imp_mat = res.importances_gain.copy()
        if use_oob_es:
            imp_mat *= res.n_iters.astype(np.float64)[:, None]

        # Enforce strictly zero self-edge weight and extract all positive edges.
        for row_i, ex in enumerate(excl):
            if 0 <= ex < n_tfs:
                imp_mat[row_i, ex] = 0.0

        nz_t, nz_f = np.nonzero(imp_mat > 0.0)
        if nz_t.size > 0:
            tgt_names_arr = np.asarray(active_genes, dtype=object)
            tf_col_out.append(tf_names_arr[nz_f])
            tgt_col_out.append(tgt_names_arr[nz_t])
            imp_col_out.append(imp_mat[nz_t, nz_f])

    if not imp_col_out:
        return pd.DataFrame(columns=["TF", "target", "importance"])

    all_tf = np.concatenate(tf_col_out)
    all_tgt = np.concatenate(tgt_col_out)
    all_imp = np.concatenate(imp_col_out)

    order = np.argsort(-all_imp, kind="mergesort")
    if limit is not None and int(limit) > 0 and order.size > int(limit):
        order = order[: int(limit)]

    return pd.DataFrame(
        {
            "TF": all_tf[order],
            "target": all_tgt[order],
            "importance": all_imp[order],
        }
    )


def grnboost2(
    expression_data: Any,
    gene_names: Optional[Sequence[str]] = None,
    tf_names: Union[str, Sequence[str], None] = "all",
    client_or_address: Any = None,
    early_stop_window_length: int = EARLY_STOP_WINDOW_LENGTH,
    limit: Optional[int] = None,
    seed: Optional[int] = DEMON_SEED,
    verbose: bool = False,
    *,
    learning_rate: float = 0.01,
    n_estimators: int = 5000,
    max_features: Union[str, float, int] = 0.1,
    subsample: float = 0.9,
    max_depth: int = 3,
    device: str = "auto",
    num_threads: int = 0,
    max_active_slots: int = 0,
    max_bin: int = 254,
    layer: Optional[str] = None,
) -> Any:
    """Drop-in replacement for ``arboreto.algo.grnboost2`` powered by Falcata ``fit_many`` (CPU & CUDA)."""
    return diy(
        expression_data=expression_data,
        regressor_type="GBM",
        regressor_kwargs={
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "max_features": max_features,
            "subsample": subsample,
            "max_depth": max_depth,
        },
        gene_names=gene_names,
        tf_names=tf_names,
        client_or_address=client_or_address,
        early_stop_window_length=early_stop_window_length,
        limit=limit,
        seed=seed,
        verbose=verbose,
        device=device,
        num_threads=num_threads,
        max_active_slots=max_active_slots,
        max_bin=max_bin,
        layer=layer,
    )


def genie3(
    expression_data: Any,
    gene_names: Optional[Sequence[str]] = None,
    tf_names: Union[str, Sequence[str], None] = "all",
    client_or_address: Any = None,
    limit: Optional[int] = None,
    seed: Optional[int] = DEMON_SEED,
    verbose: bool = False,
    *,
    regressor_type: str = "RF",
    n_estimators: int = 1000,
    max_features: Union[str, float, int] = "sqrt",
    max_depth: int = 8,
    min_child_samples: int = 1,
    device: str = "auto",
    num_threads: int = 0,
    max_active_slots: int = 0,
    max_bin: int = 254,
    layer: Optional[str] = None,
) -> Any:
    """Drop-in replacement for ``arboreto.algo.genie3`` (RF or ET) powered by Falcata ``fit_many`` (CPU & CUDA)."""
    rt = regressor_type.upper()
    if rt not in ("RF", "ET"):
        raise ValueError(f"genie3 regressor_type must be 'RF' or 'ET', got {regressor_type!r}.")
    return diy(
        expression_data=expression_data,
        regressor_type=rt,
        regressor_kwargs={
            "n_estimators": n_estimators,
            "max_features": max_features,
            "max_depth": max_depth,
            "min_child_samples": min_child_samples,
            "bootstrap": rt == "RF",
        },
        gene_names=gene_names,
        tf_names=tf_names,
        client_or_address=client_or_address,
        early_stop_window_length=0,
        limit=limit,
        seed=seed,
        verbose=verbose,
        device=device,
        num_threads=num_threads,
        max_active_slots=max_active_slots,
        max_bin=max_bin,
        layer=layer,
    )


def _build_window_masks(
    region_names: Sequence[str],
    gene_names: Sequence[str],
    region_coords: Any,
    gene_coords: Any,
    window_bp: int,
) -> List[List[int]]:
    """Build per-gene candidate region index lists within ``+/- window_bp`` of each gene (SCENIC+ default 150 kb)."""
    # Group region coordinates by chromosome for fast binary search.
    by_chrom: Dict[str, List[Tuple[int, int, int]]] = {}
    if hasattr(region_coords, "iterrows"):
        for idx, (_, row) in enumerate(region_coords.iterrows()):
            ch = str(row["chrom"] if "chrom" in row else row.iloc[0])
            st = int(row["start"] if "start" in row else row.iloc[1])
            en = int(row["end"] if "end" in row else row.iloc[2])
            by_chrom.setdefault(ch, []).append((st, en, idx))
    else:
        for idx, item in enumerate(region_coords):
            ch, st, en = str(item[0]), int(item[1]), int(item[2])
            by_chrom.setdefault(ch, []).append((st, en, idx))

    chrom_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ch, entries in by_chrom.items():
        entries.sort(key=lambda x: x[0])
        chrom_arrays[ch] = (
            np.array([e[0] for e in entries], dtype=np.int64),
            np.array([e[1] for e in entries], dtype=np.int64),
            np.array([e[2] for e in entries], dtype=np.int32),
        )

    masks: List[List[int]] = []
    if hasattr(gene_coords, "iterrows"):
        gene_iter = [
            (
                str(row["chrom"] if "chrom" in row else row.iloc[0]),
                int(row["start"] if "start" in row else row.iloc[1]),
                int(row["end"] if "end" in row else (row.iloc[2] if len(row) > 2 else row.iloc[1])),
            )
            for _, row in gene_coords.iterrows()
        ]
    else:
        gene_iter = [(str(it[0]), int(it[1]), int(it[2]) if len(it) > 2 else int(it[1])) for it in gene_coords]

    if len(gene_iter) != len(gene_names):
        raise ValueError(f"gene_coords length ({len(gene_iter)}) != gene_names length ({len(gene_names)}).")
    if sum(len(v) for v in by_chrom.values()) != len(region_names):
        raise ValueError("region_coords length must match region_names length.")

    for ch, gst, gen in gene_iter:
        if ch not in chrom_arrays:
            masks.append([])
            continue
        r_st, r_en, r_idx = chrom_arrays[ch]
        lo = gst - int(window_bp)
        hi = gen + int(window_bp)
        # Region overlaps [lo, hi] iff r_st <= hi and r_en >= lo
        right = int(np.searchsorted(r_st, hi, side="right"))
        cand = np.flatnonzero(r_en[:right] >= lo)
        masks.append(sorted(int(r_idx[k]) for k in cand))
    return masks


def region_to_gene(
    region_data: Any,
    gene_data: Any,
    *,
    region_names: Optional[Sequence[str]] = None,
    gene_names: Optional[Sequence[str]] = None,
    region_masks: Optional[Any] = None,
    region_coords: Optional[Any] = None,
    gene_coords: Optional[Any] = None,
    window_bp: int = 150_000,
    method: str = "grnboost2",
    n_estimators: Optional[int] = None,
    learning_rate: float = 0.01,
    max_features: Union[str, float, int] = 0.1,
    subsample: float = 0.9,
    max_depth: int = 3,
    early_stop_window_length: int = EARLY_STOP_WINDOW_LENGTH,
    limit: Optional[int] = None,
    seed: int = DEMON_SEED,
    device: str = "auto",
    num_threads: int = 0,
    max_active_slots: int = 0,
    max_bin: int = 254,
    region_layer: Optional[str] = None,
    gene_layer: Optional[str] = None,
) -> Any:
    """SCENIC+ enhancer/region-to-gene importance inference via per-gene feature masks in ``fit_many``.

    Supply either ``region_masks`` (mapping ``{gene_name: [region_names_or_indices]}``, list of per-gene
    index sequences, or CSR matrix of shape ``(n_genes, n_regions)``) OR genomic coordinates
    ``(region_coords, gene_coords)`` (defaults to ``window_bp=150_000``, i.e. ±150 kb around each gene,
    matching SCENIC+ ``enhancer_to_gene.py``).
    """
    import pandas as pd  # noqa: PLC0415

    r_mat, r_names = _extract_matrix_and_names(region_data, region_names, layer=region_layer, kind="region")
    g_mat, g_names = _extract_matrix_and_names(gene_data, gene_names, layer=gene_layer, kind="gene")
    if int(r_mat.shape[0]) != int(g_mat.shape[0]):
        raise ValueError(f"region_data rows ({r_mat.shape[0]}) != gene_data rows ({g_mat.shape[0]}).")

    n_regions = len(r_names)
    n_genes = len(g_names)
    r_name_to_idx = {name: i for i, name in enumerate(r_names)}

    if region_masks is None:
        if region_coords is not None and gene_coords is not None:
            per_gene_masks = _build_window_masks(r_names, g_names, region_coords, gene_coords, window_bp)
        else:
            per_gene_masks = [list(range(n_regions)) for _ in range(n_genes)]
    elif isinstance(region_masks, Mapping):
        per_gene_masks = []
        for g in g_names:
            raw_list = region_masks.get(g, ())
            idxs = [r_name_to_idx[x] if isinstance(x, str) else int(x) for x in raw_list]
            per_gene_masks.append(sorted({i for i in idxs if 0 <= i < n_regions}))
    elif hasattr(region_masks, "tocsr") and hasattr(region_masks, "indptr"):
        csr = region_masks.tocsr()
        per_gene_masks = [
            sorted(int(c) for c in csr.indices[csr.indptr[i] : csr.indptr[i + 1]]) for i in range(n_genes)
        ]
    else:
        per_gene_masks = [sorted({int(x) for x in seq}) for seq in region_masks]

    # Bin the shared region matrix once!
    X_reg = _slice_columns_float32(r_mat, list(range(n_regions)))
    binned_reg = FitManyBinnedMatrix(X_reg, max_bin=max_bin, num_threads=num_threads)

    Y_all = _slice_columns_float32(g_mat, list(range(n_genes)))
    m_key = method.lower()
    if m_key in ("grnboost2", "sgbm", "gbm", "gbdt"):
        learner = "gbdt"
        eff_n_est = 5000 if n_estimators is None else int(n_estimators)
        use_es = m_key in ("grnboost2", "sgbm") or subsample < 1.0
        eff_es = int(early_stop_window_length) if use_es else 0
        eff_sub = subsample if use_es else 1.0
        eff_boot = False
    elif m_key in ("rf", "genie3"):
        learner = "rf"
        eff_n_est = 1000 if n_estimators is None else int(n_estimators)
        use_es = False
        eff_es = 0
        eff_sub = 1.0
        eff_boot = True
    elif m_key in ("et", "extra_trees"):
        learner = "extra_trees"
        eff_n_est = 1000 if n_estimators is None else int(n_estimators)
        use_es = False
        eff_es = 0
        eff_sub = 1.0
        eff_boot = False
    else:
        raise ValueError(f"Unknown method={method!r}; expected 'grnboost2', 'gbm', 'rf', or 'et'.")

    # Filter to genes with non-empty candidate masks and non-zero expression variance.
    valid_genes = [i for i in range(n_genes) if len(per_gene_masks[i]) > 0 and float(np.nanstd(Y_all[:, i])) > 1e-12]
    if not valid_genes:
        return pd.DataFrame(columns=["region", "target", "importance"])

    Y_act = np.ascontiguousarray(Y_all[:, valid_genes], dtype=np.float32)
    masks_act = [per_gene_masks[i] for i in valid_genes]
    seeds = [int((seed + i * 1009) & 0xFFFFFFFF) for i in valid_genes]

    res = fit_many(
        binned_reg,
        Y_act,
        learner=learner,
        tasks="regression",
        seeds=seeds,
        feature_masks=masks_act,
        n_estimators=eff_n_est,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=eff_sub,
        bootstrap=eff_boot,
        max_features=max_features,
        early_stopping_window=eff_es,
        device=device,
        num_threads=num_threads,
        max_active_slots=max_active_slots,
        keep_models=False,
    )

    imp_mat = res.importances_gain.copy()
    if use_es:
        imp_mat *= res.n_iters.astype(np.float64)[:, None]

    r_arr = np.asarray(r_names, dtype=object)
    g_arr = np.asarray([g_names[i] for i in valid_genes], dtype=object)
    nz_t, nz_r = np.nonzero(imp_mat > 0.0)
    if nz_t.size == 0:
        return pd.DataFrame(columns=["region", "target", "importance"])

    vals = imp_mat[nz_t, nz_r]
    order = np.argsort(-vals, kind="mergesort")
    if limit is not None and int(limit) > 0 and order.size > int(limit):
        order = order[: int(limit)]

    return pd.DataFrame(
        {
            "region": r_arr[nz_r[order]],
            "target": g_arr[nz_t[order]],
            "importance": vals[order],
        }
    )


__all__ = ["diy", "genie3", "grnboost2", "region_to_gene"]
