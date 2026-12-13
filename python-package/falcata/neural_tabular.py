# coding: utf-8
"""Optional PyTorch TabM-mini (BatchEnsemble MLP) tabular neural candidate for DiverseEnsemble.

PyTorch is imported lazily inside model construction/training so core ``falcata`` retains
zero hard dependency on PyTorch.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .compat import PANDAS_INSTALLED, pd_DataFrame

__all__ = ["TabularTabM", "is_torch_available"]


def is_torch_available() -> bool:
    """Return True if PyTorch can be imported."""
    try:
        import torch  # noqa: F401, PLC0415

        return True
    except ImportError:
        return False


def _require_torch() -> Any:
    try:
        import torch  # noqa: PLC0415

        return torch
    except ImportError as err:
        raise ImportError(
            "TabularTabM requires PyTorch (e.g. `pip install torch`). "
            "Core Falcata tree ensembles work without PyTorch; pass `include_neural=False` "
            "or install PyTorch to enable the GPU TabM neural candidate."
        ) from err


class _TabularPreprocessor:
    """Leak-free numeric (median + asinh + z-score) and categorical integer encoder."""

    def __init__(self) -> None:
        self.is_dataframe_: bool = False
        self.num_cols_: List[Any] = []
        self.cat_cols_: List[Any] = []
        self.num_medians_: np.ndarray = np.empty(0, dtype=np.float64)
        self.num_scales_: np.ndarray = np.empty(0, dtype=np.float64)
        self.z_means_: np.ndarray = np.empty(0, dtype=np.float64)
        self.z_stds_: np.ndarray = np.empty(0, dtype=np.float64)
        self.cat_maps_: List[Dict[Any, int]] = []
        self.cat_cardinalities_: List[int] = []
        self.n_num_: int = 0

    def fit(self, X: Any) -> "_TabularPreprocessor":
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            self.is_dataframe_ = True
            self.cat_cols_ = [
                c
                for c in X.columns
                if str(X[c].dtype) in ("category", "object", "string") or str(X[c].dtype).startswith("str")
            ]
            self.num_cols_ = [c for c in X.columns if c not in set(self.cat_cols_)]
            if self.num_cols_:
                X_num = X[self.num_cols_].to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
            else:
                X_num = np.empty((len(X), 0), dtype=np.float64)
            self.cat_maps_ = []
            self.cat_cardinalities_ = []
            for c in self.cat_cols_:
                col_vals = X[c]
                if str(col_vals.dtype) == "category":
                    cats = list(col_vals.cat.categories)
                else:
                    cats = list(col_vals.dropna().unique().tolist())
                cmap = {v: idx + 1 for idx, v in enumerate(cats)}
                self.cat_maps_.append(cmap)
                self.cat_cardinalities_.append(len(cmap) + 1)  # index 0 = <UNK>/missing
        else:
            self.is_dataframe_ = False
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2-D input array, got shape {arr.shape}")
            X_num = arr
            self.num_cols_ = list(range(arr.shape[1]))
            self.cat_cols_ = []
            self.cat_maps_ = []
            self.cat_cardinalities_ = []

        self.n_num_ = int(X_num.shape[1])
        if self.n_num_ > 0:
            medians = np.zeros(self.n_num_, dtype=np.float64)
            scales = np.ones(self.n_num_, dtype=np.float64)
            z_means = np.zeros(self.n_num_, dtype=np.float64)
            z_stds = np.ones(self.n_num_, dtype=np.float64)
            for j in range(self.n_num_):
                col = X_num[:, j]
                finite = col[np.isfinite(col)]
                if finite.size == 0:
                    continue
                med = float(np.median(finite))
                q25, q75 = np.percentile(finite, [25.0, 75.0])
                iqr = float(q75 - q25)
                std = float(np.std(finite))
                sc = iqr / 1.349 if iqr > 1e-8 else (std if std > 1e-8 else 1.0)
                filled = np.where(np.isfinite(col), col, med)
                trans = np.arcsinh((filled - med) / sc)
                zm = float(np.mean(trans))
                zs = float(np.std(trans))
                medians[j] = med
                scales[j] = sc
                z_means[j] = zm
                z_stds[j] = zs if zs > 1e-8 else 1.0
            self.num_medians_ = medians
            self.num_scales_ = scales
            self.z_means_ = z_means
            self.z_stds_ = z_stds
        return self

    def transform(self, X: Any) -> Tuple[np.ndarray, List[np.ndarray]]:
        if self.is_dataframe_:
            if not (PANDAS_INSTALLED and isinstance(X, pd_DataFrame)):
                raise ValueError("TabularTabM was fitted on a pandas DataFrame; pass a DataFrame to predict().")
            if self.num_cols_:
                X_num_raw = X[self.num_cols_].to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
            else:
                X_num_raw = np.empty((len(X), 0), dtype=np.float64)
            cat_arrays: List[np.ndarray] = []
            for c, cmap in zip(self.cat_cols_, self.cat_maps_, strict=True):
                vals = X[c].tolist()
                codes = np.fromiter((cmap.get(v, 0) for v in vals), dtype=np.int64, count=len(vals))
                cat_arrays.append(codes)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != self.n_num_:
                raise ValueError(f"Expected 2-D input with {self.n_num_} numeric features, got shape {arr.shape}")
            X_num_raw = arr
            cat_arrays = []

        if self.n_num_ > 0:
            bad = ~np.isfinite(X_num_raw)
            if np.any(bad):
                X_num_raw = np.where(bad, self.num_medians_[None, :], X_num_raw)
            trans = np.arcsinh((X_num_raw - self.num_medians_[None, :]) / self.num_scales_[None, :])
            z = np.clip((trans - self.z_means_[None, :]) / self.z_stds_[None, :], -8.0, 8.0)
            X_num_out = np.ascontiguousarray(z, dtype=np.float32)
        else:
            X_num_out = np.empty((len(X), 0), dtype=np.float32)
        return X_num_out, cat_arrays


def _build_tabm_module(
    torch: Any,
    *,
    n_num: int,
    cat_cardinalities: Sequence[int],
    k: int,
    d_block: int,
    n_blocks: int,
    dropout: float,
) -> Any:
    """Build a TabM-mini BatchEnsemble MLP module using PyTorch."""
    nn = torch.nn
    ModuleBase: Any = nn.Module

    class _BatchEnsembleLinear(ModuleBase):
        """Shared linear weight with k rank-1 multiplicative input/output adapters and per-head bias."""

        def __init__(self, in_features: int, out_features: int, n_heads: int, *, init_r: bool = True) -> None:
            super().__init__()
            self.linear = nn.Linear(in_features, out_features, bias=False)
            self.bias = nn.Parameter(torch.zeros(n_heads, out_features))
            if init_r:
                # TabM-mini: learnable input adapter r initialized around 1.0 with slight diversity.
                r = torch.ones(n_heads, in_features) + 0.1 * torch.randn(n_heads, in_features)
                self.r = nn.Parameter(r)
            else:
                self.r = None

        def forward(self, x: Any) -> Any:
            # x: (B, K, in_features)
            if self.r is not None:
                x = x * self.r.unsqueeze(0)
            return self.linear(x) + self.bias.unsqueeze(0)

    class _TabMMiniNet(ModuleBase):
        def __init__(self) -> None:
            super().__init__()
            self.k = k
            self.embeddings = nn.ModuleList()
            emb_total = 0
            for card in cat_cardinalities:
                dim = min(32, max(4, int(round(1.6 * (max(2, card) ** 0.56)))))
                self.embeddings.append(nn.Embedding(card, dim))
                emb_total += dim
            in_dim = n_num + emb_total
            if in_dim <= 0:
                raise ValueError("TabularTabM requires at least one numeric or categorical feature.")
            self.input_proj = _BatchEnsembleLinear(in_dim, d_block, k, init_r=True)
            self.input_norm = nn.LayerNorm(d_block)
            self.blocks = nn.ModuleList()
            for _ in range(n_blocks):
                self.blocks.append(
                    nn.ModuleDict(
                        {
                            "norm": nn.LayerNorm(d_block),
                            "fc1": _BatchEnsembleLinear(d_block, d_block, k, init_r=False),
                            "drop": nn.Dropout(dropout),
                            "fc2": _BatchEnsembleLinear(d_block, d_block, k, init_r=False),
                        }
                    )
                )
            self.head_norm = nn.LayerNorm(d_block)
            self.head_weight = nn.Parameter(torch.empty(k, d_block))
            self.head_bias = nn.Parameter(torch.zeros(k))
            nn.init.normal_(self.head_weight, mean=0.0, std=1.0 / math.sqrt(d_block))

        def forward(self, x_num: Any, x_cats: List[Any]) -> Any:
            parts: List[Any] = []
            if x_num.shape[1] > 0:
                parts.append(x_num)
            for emb, xc in zip(self.embeddings, x_cats, strict=True):
                parts.append(emb(xc))
            h0 = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
            # Broadcast to (B, K, in_dim)
            h = h0.unsqueeze(1).expand(-1, self.k, -1)
            h = torch.nn.functional.silu(self.input_norm(self.input_proj(h)))
            for blk in self.blocks:
                res = h
                u = blk["norm"](h)
                u = torch.nn.functional.silu(blk["fc1"](u))
                u = blk["drop"](u)
                u = blk["fc2"](u)
                h = res + 0.5 * u
            h = self.head_norm(h)
            # (B, K) per-head raw logits / standardized regression outputs
            return torch.einsum("bkd,kd->bk", h, self.head_weight) + self.head_bias.unsqueeze(0)

    return _TabMMiniNet()


class TabularTabM:
    """GPU-accelerated TabM-mini (BatchEnsemble MLP) for binary classification and regression.

    Implements the ``ExternalModelSpec`` contract (``fit(X_train, y_train, X_val=..., y_val=...)``
    and ``predict_raw(X)``) so it plugs directly into :class:`falcata.DiverseEnsemble`.
    """

    def __init__(
        self,
        *,
        task: str = "binary",
        k: int = 16,
        d_block: int = 256,
        n_blocks: int = 3,
        dropout: float = 0.15,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 50,
        patience: int = 10,
        batch_size: Optional[int] = None,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        if task not in ("binary", "regression"):
            raise ValueError(f"task must be 'binary' or 'regression', got {task!r}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if d_block < 8:
            raise ValueError(f"d_block must be >= 8, got {d_block}")
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
        self.task = task
        self.k = int(k)
        self.d_block = int(d_block)
        self.n_blocks = int(n_blocks)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.device = device
        self.seed = int(seed)

        self.preprocessor_: Optional[_TabularPreprocessor] = None
        self.model_: Any = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.best_epoch_: int = 0
        self.best_val_loss_: float = float("inf")
        self.resolved_device_: str = "cpu"

    def _resolve_device(self, torch: Any) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return self.device

    def fit(
        self,
        X_train: Any,
        y_train: np.ndarray,
        *,
        X_val: Optional[Any] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "TabularTabM":
        """Fit the TabM-mini BatchEnsemble MLP with optional early stopping on ``(X_val, y_val)``."""
        torch = _require_torch()
        dev = self._resolve_device(torch)
        self.resolved_device_ = dev

        torch.manual_seed(self.seed)
        if dev.startswith("cuda"):
            torch.cuda.manual_seed_all(self.seed)
        rng = np.random.default_rng(self.seed)

        prep = _TabularPreprocessor().fit(X_train)
        self.preprocessor_ = prep
        X_tr_num, X_tr_cats = prep.transform(X_train)
        y_tr = np.asarray(y_train, dtype=np.float32).ravel()

        if self.task == "regression":
            self.y_mean_ = float(np.mean(y_tr))
            std = float(np.std(y_tr))
            self.y_std_ = std if std > 1e-8 else 1.0
            y_tr_scaled = (y_tr - self.y_mean_) / self.y_std_
        else:
            self.y_mean_ = 0.0
            self.y_std_ = 1.0
            y_tr_scaled = (y_tr > 0.5).astype(np.float32)

        has_val = X_val is not None and y_val is not None and len(y_val) > 0
        if has_val:
            X_va_num, X_va_cats = prep.transform(X_val)
            y_va = np.asarray(y_val, dtype=np.float32).ravel()
            y_va_scaled = (
                ((y_va - self.y_mean_) / self.y_std_) if self.task == "regression" else (y_va > 0.5).astype(np.float32)
            )
        else:
            X_va_num, X_va_cats, y_va_scaled = np.empty((0, 0), dtype=np.float32), [], np.empty(0, dtype=np.float32)

        n_tr = len(y_tr)
        if self.batch_size is not None:
            bs = max(16, min(self.batch_size, n_tr))
        else:
            # Adaptive power-of-2 batch size: ~64..1024 targeting ~40-150 steps/epoch for fast GPU saturation.
            bs = int(2 ** round(math.log2(max(64.0, min(1024.0, n_tr / 60.0)))))
            bs = max(32, min(bs, n_tr))

        model = _build_tabm_module(
            torch,
            n_num=prep.n_num_,
            cat_cardinalities=prep.cat_cardinalities_,
            k=self.k,
            d_block=self.d_block,
            n_blocks=self.n_blocks,
            dropout=self.dropout,
        ).to(dev)

        t_x_tr_num = torch.from_numpy(X_tr_num).to(dev)
        t_x_tr_cats = [torch.from_numpy(c).to(dev) for c in X_tr_cats]
        t_y_tr = torch.from_numpy(y_tr_scaled).to(dev)

        if has_val:
            t_x_va_num = torch.from_numpy(X_va_num).to(dev)
            t_x_va_cats = [torch.from_numpy(c).to(dev) for c in X_va_cats]
            t_y_va = torch.from_numpy(y_va_scaled).to(dev)

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.max_epochs), eta_min=1e-5)

        best_loss = float("inf")
        best_state: Optional[Dict[str, Any]] = None
        best_epoch = 0
        no_improve = 0
        eval_bs = 4096

        for epoch in range(1, self.max_epochs + 1):
            model.train()
            perm = torch.from_numpy(rng.permutation(n_tr)).to(dev)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                bx_num = t_x_tr_num[idx]
                bx_cats = [c[idx] for c in t_x_tr_cats]
                by = t_y_tr[idx]

                optimizer.zero_grad(set_to_none=True)
                out = model(bx_num, bx_cats)  # (B, K)
                target_k = by.unsqueeze(1).expand_as(out)
                if self.task == "binary":
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, target_k)
                else:
                    loss = torch.nn.functional.mse_loss(out, target_k)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            if has_val:
                model.eval()
                val_loss_sum = 0.0
                n_va = len(y_va_scaled)
                with torch.no_grad():
                    for start in range(0, n_va, eval_bs):
                        end = min(start + eval_bs, n_va)
                        v_out = model(t_x_va_num[start:end], [c[start:end] for c in t_x_va_cats])
                        if self.task == "binary":
                            # Evaluate ensemble mean probability logloss (exact TabM inference objective).
                            v_probs = torch.sigmoid(v_out).mean(dim=1).clamp(1e-7, 1.0 - 1e-7)
                            v_logits = torch.log(v_probs / (1.0 - v_probs))
                            bl = torch.nn.functional.binary_cross_entropy_with_logits(
                                v_logits, t_y_va[start:end], reduction="sum"
                            )
                        else:
                            v_pred = v_out.mean(dim=1)
                            bl = torch.nn.functional.mse_loss(v_pred, t_y_va[start:end], reduction="sum")
                        val_loss_sum += float(bl.item())
                val_loss = val_loss_sum / float(n_va)
                if math.isfinite(val_loss) and val_loss < best_loss - 1e-6:
                    best_loss = val_loss
                    best_epoch = epoch
                    best_state = copy.deepcopy({kk: vv.detach().cpu() for kk, vv in model.state_dict().items()})
                    no_improve = 0
                else:
                    no_improve += 1
                    if self.patience > 0 and no_improve >= self.patience:
                        break
            else:
                best_epoch = epoch

        if best_state is not None:
            model.load_state_dict({kk: vv.to(dev) for kk, vv in best_state.items()})
        model.eval()
        self.model_ = model
        self.best_epoch_ = best_epoch
        self.best_val_loss_ = best_loss
        return self

    def predict_raw(self, X: Any, *, batch_size: int = 8192) -> np.ndarray:
        """Predict raw log-odds margins (binary) or target-scale predictions (regression)."""
        if self.model_ is None or self.preprocessor_ is None:
            raise RuntimeError("TabularTabM must be fitted before calling predict_raw().")
        torch = _require_torch()
        dev = self.resolved_device_
        X_num, X_cats = self.preprocessor_.transform(X)
        n = X_num.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64)

        self.model_.eval()
        out_chunks: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                bx_num = torch.from_numpy(X_num[start:end]).to(dev)
                bx_cats = [torch.from_numpy(c[start:end]).to(dev) for c in X_cats]
                raw_k = self.model_(bx_num, bx_cats)  # (B, K)
                if self.task == "binary":
                    # Ensemble probability average converted back to calibrated log-odds margin.
                    p_mean = torch.sigmoid(raw_k).mean(dim=1).clamp(1e-7, 1.0 - 1e-7)
                    margin = torch.log(p_mean / (1.0 - p_mean))
                    out_chunks.append(margin.detach().cpu().numpy().astype(np.float64))
                else:
                    pred = raw_k.mean(dim=1).detach().cpu().numpy().astype(np.float64) * self.y_std_ + self.y_mean_
                    out_chunks.append(pred)
        return np.concatenate(out_chunks, axis=0)

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        model = state.pop("model_", None)
        if model is not None:
            state["_model_state_dict_"] = {kk: vv.detach().cpu() for kk, vv in model.state_dict().items()}
        else:
            state["_model_state_dict_"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        sd = state.pop("_model_state_dict_", None)
        self.__dict__.update(state)
        self.model_ = None
        if sd is not None and self.preprocessor_ is not None:
            torch = _require_torch()
            dev = self._resolve_device(torch)
            self.resolved_device_ = dev
            model = _build_tabm_module(
                torch,
                n_num=self.preprocessor_.n_num_,
                cat_cardinalities=self.preprocessor_.cat_cardinalities_,
                k=self.k,
                d_block=self.d_block,
                n_blocks=self.n_blocks,
                dropout=self.dropout,
            ).to(dev)
            model.load_state_dict({kk: vv.to(dev) for kk, vv in sd.items()})
            model.eval()
            self.model_ = model
