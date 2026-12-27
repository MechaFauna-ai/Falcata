"""Run exactly one benchmark cell: (library, dataset, regime, kind).

Appends one JSON line to ``<workspace>/results/runs.jsonl`` and exits. Meant
to be launched by orchestrate.py in a fresh subprocess using the venv python
that owns the requested library, so GPU state and library versions are
isolated per run.

Timing semantics (reported separately, because they differ per library):

- ``construct_s``: building the library's training data structure —
  ``lgb.Dataset`` (binning happens here), ``xgb.QuantileDMatrix`` (quantile
  sketch), ``catboost.Pool`` (thin wrapper; CatBoost quantizes inside fit).
- ``train_s``: model setup and the boosting loop, including any remaining
  device transfer. For LightGBM-family curve runs it also includes validation
  Dataset creation and registration; for CatBoost curve runs it includes
  test Pool conversion and creation (quantization occurs inside fit).
- ``curve`` runs additionally evaluate the held-out set every
  ``eval_every`` iterations; their timings are NOT comparable to plain runs
  (CatBoost's curve time axis is linearly approximated — no per-iteration
  wall clock is exposed — and is flagged with ``curve_time_approx``).
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
from common import ALL_LIBRARIES, CACHE_DIR, DATASETS, REGIMES, RUNS_JSONL, SEED, valid_run_record

NUM_THREADS = int(os.environ.get("FALCATA_BENCH_THREADS", "0")) or os.cpu_count()

# Anonymous-memory cap: competitors that materialize full float copies
# (catboost/xgboost peaked >100GB anonymous on numerai) die with a clean
# MemoryError instead of inviting the host OOM killer. RLIMIT_DATA leaves
# file-backed memmaps (the cache reads) uncounted. Override with
# FALCATA_BENCH_MEM_GB; the default suits a 128GB host with swap. The guard's
# job is stopping UNBOUNDED growth, not excluding known-hungry-but-finite
# competitors, so it is set well above their measured peak.
try:
    import resource

    _cap = int(float(os.environ.get("FALCATA_BENCH_MEM_GB", "120")) * 1024**3)
    resource.setrlimit(resource.RLIMIT_DATA, (_cap, _cap))
except Exception:
    pass


class ResourceMonitor:
    """Poll peak GPU memory and host RSS.

    Multi-GPU hosts require FALCATA_BENCH_GPU_ID (nvidia-smi index or UUID),
    or a GPU UUID in CUDA_VISIBLE_DEVICES, to avoid ambiguous ordinal maps.
    """

    def __init__(self, interval=0.25):
        self.interval = interval
        self._gpu_id = os.environ.get("FALCATA_BENCH_GPU_ID") or None
        self._gpu_uuid_resolved = False
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if (visible or "").split(",")[0].strip().startswith("MIG-") or (self._gpu_id or "").startswith("MIG-"):
            raise ValueError("MIG per-instance GPU memory telemetry is unsupported by this benchmark")
        if self._gpu_id is None and visible is not None:
            first = visible.split(",")[0].strip()
            if first.startswith("GPU-"):
                self._gpu_id = first
            elif not first or first == "-1":
                self._gpu_id = ""  # CUDA is disabled: monitor only host RSS.
            elif first != "0":
                raise ValueError("Select a GPU UUID or set FALCATA_BENCH_GPU_ID to its nvidia-smi ID")
        self.gpu_peak_mb = 0
        self.rss_peak_mb = 0
        self.host_mem_avail_min_mb = None
        self.gpu_mem_source = None
        self._nvidia_smi_mem_na = False
        self._cudart = None
        self._cudart_checked = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _is_unavailable_smi_value(text):
        upper = text.strip().upper()
        return upper in ("[N/A]", "N/A", "NOT SUPPORTED", "[NOT SUPPORTED]")

    def _cuda_mem_info_mb(self):
        """Query single integrated GPU memory via cudaMemGetInfo on the monitor thread."""
        import ctypes

        # cudaDevAttrIntegrated = 18 in the CUDA runtime ABI.
        cuda_dev_attr_integrated = 18
        if not self._cudart_checked:
            self._cudart_checked = True
            for libname in (
                "libcudart.so",
                "libcudart.so.13",
                "libcudart.so.12",
                "libcudart.so.11.0",
                "libcudart.so.11",
            ):
                try:
                    lib = ctypes.CDLL(libname)
                    lib.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
                    lib.cudaGetDeviceCount.restype = ctypes.c_int
                    lib.cudaDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
                    lib.cudaDeviceGetAttribute.restype = ctypes.c_int
                    lib.cudaSetDevice.argtypes = [ctypes.c_int]
                    lib.cudaSetDevice.restype = ctypes.c_int
                    lib.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
                    lib.cudaMemGetInfo.restype = ctypes.c_int
                except (OSError, AttributeError):
                    continue
                count = ctypes.c_int(0)
                if lib.cudaGetDeviceCount(ctypes.byref(count)) != 0 or count.value != 1:
                    continue
                integrated = ctypes.c_int(0)
                if (
                    lib.cudaDeviceGetAttribute(ctypes.byref(integrated), cuda_dev_attr_integrated, 0) != 0
                    or integrated.value != 1
                ):
                    continue
                if lib.cudaSetDevice(0) != 0:
                    continue
                self._cudart = lib
                break
        if self._cudart is None:
            return None
        free_b = ctypes.c_size_t(0)
        total_b = ctypes.c_size_t(0)
        if (
            self._cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)) != 0
            or total_b.value == 0
            or free_b.value > total_b.value
        ):
            return None
        return int((total_b.value - free_b.value) // (1024 * 1024))

    def _host_mem_avail_mb(self):
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            val_kb = int(parts[1])
                            return val_kb // 1024 if val_kb >= 0 else None
        except (OSError, ValueError):
            return None
        return None

    def _poll_cuda_fallback_mb(self, allow_cuda_fallback):
        if not allow_cuda_fallback:
            return None, None
        mem = self._cuda_mem_info_mb()
        if mem is None:
            return None, None
        return mem, "cudaMemGetInfo"

    def _resolve_gpu_uuid(self):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return False
        matches = [row.strip() for row in result.stdout.splitlines() if row.strip().startswith(self._gpu_id)]
        if len(matches) != 1:
            raise ValueError("GPU UUID must match exactly one device")
        self._gpu_id = matches[0]
        self._gpu_uuid_resolved = True
        return True

    def _query_nvidia_smi_memory_rows(self):
        if self._gpu_id and self._gpu_id.startswith("GPU-") and not self._gpu_uuid_resolved:
            if not self._resolve_gpu_uuid():
                return None
        command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        if self._gpu_id is not None:
            command.append(f"--id={self._gpu_id}")
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            return None
        rows = result.stdout.strip().splitlines()
        if len(rows) > 1:
            raise ValueError("Multiple GPUs: select a GPU UUID or set FALCATA_BENCH_GPU_ID")
        return rows

    def _gpu_memory_sample(self, allow_cuda_fallback=False):
        if self._gpu_id == "":
            return 0, None
        if self._nvidia_smi_mem_na:
            return self._poll_cuda_fallback_mb(allow_cuda_fallback)
        rows = self._query_nvidia_smi_memory_rows()
        if not rows:
            return None, None
        try:
            return int(rows[0]), "nvidia-smi"
        except ValueError:
            # Latch fallback only on explicit unavailable/unsupported telemetry (e.g. Jetson/Tegra [N/A]),
            # never on transient nvidia-smi errors.
            if self._is_unavailable_smi_value(rows[0]):
                self._nvidia_smi_mem_na = True
                return self._poll_cuda_fallback_mb(allow_cuda_fallback)
            return None, None

    def _gpu_memory_mb(self, allow_cuda_fallback=False):
        memory, _ = self._gpu_memory_sample(allow_cuda_fallback=allow_cuda_fallback)
        return memory

    def _run(self):
        import psutil

        proc = psutil.Process()
        while not self._stop.is_set():
            try:
                memory, source = self._gpu_memory_sample(allow_cuda_fallback=True)
                if memory is not None and (memory > self.gpu_peak_mb or self.gpu_mem_source is None):
                    self.gpu_peak_mb = max(self.gpu_peak_mb, memory)
                    if source is not None:
                        self.gpu_mem_source = source
            except Exception:
                pass
            try:
                avail = self._host_mem_avail_mb()
                if avail is not None:
                    self.host_mem_avail_min_mb = (
                        avail if self.host_mem_avail_min_mb is None else min(self.host_mem_avail_min_mb, avail)
                    )
            except Exception:
                pass
            try:
                rss = proc.memory_info().rss
                for c in proc.children(recursive=True):
                    try:
                        rss += c.memory_info().rss
                    except Exception:
                        pass
                self.rss_peak_mb = max(self.rss_peak_mb, rss // (1024 * 1024))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        # Validate ambiguous multi-GPU selection before any timed work starts.
        try:
            memory, source = self._gpu_memory_sample(allow_cuda_fallback=False)
        except (FileNotFoundError, subprocess.SubprocessError):
            memory, source = None, None
        if memory is not None:
            self.gpu_peak_mb = max(self.gpu_peak_mb, memory)
            if source is not None:
                self.gpu_mem_source = source
        self._thread.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._thread.join(timeout=5)


def load_data(name, input_dtype="f32"):
    """Memory-map the preprocessed cache of ``name``.

    ``input_dtype`` picks the numerai matrix: ``f32`` is the float32 twin every
    engine reads, ``i8`` the int8 twin (same rows and values, a quarter of the
    bytes) that Falcata bins natively. Other datasets have one dtype only.
    """
    d = os.path.join(CACHE_DIR, name)
    if name == "numerai":
        with open(os.path.join(d, "meta.json")) as fh:
            meta = json.load(fh)
        fname, dtype = {"f32": ("X.f32.mem", np.float32), "i8": ("X.i8.mem", np.int8)}[input_dtype]
        x = np.memmap(
            os.path.join(d, fname),
            dtype=dtype,
            mode="r",
            shape=(meta["n_rows"], meta["n_features"]),
        )
        y = np.load(os.path.join(d, "y.npy"))
        era = np.load(os.path.join(d, "era_codes.npy"))
        tr_end, te_start = meta["train_end"], meta["test_start"]
        return (
            x[:tr_end],
            y[:tr_end],
            x[te_start:],
            y[te_start:],
            {"era_test": era[te_start:]},
        )
    x_tr = np.load(os.path.join(d, "X_train.npy"), mmap_mode="r")
    y_tr = np.load(os.path.join(d, "y_train.npy"))
    x_te = np.load(os.path.join(d, "X_test.npy"), mmap_mode="r")
    y_te = np.load(os.path.join(d, "y_test.npy"))
    return x_tr, y_tr, x_te, y_te, {}


def numerai_corr_np(preds, targets):
    """Official Numerai correlation (rank -> gaussianize -> pow 1.5 -> Pearson)."""
    from scipy.stats import norm, rankdata

    n = len(preds)
    ranked = (rankdata(preds, method="average") - 0.5) / n
    gauss = norm.ppf(ranked)
    preds_p15 = np.sign(gauss) * np.abs(gauss) ** 1.5
    centered = targets - targets.mean()
    targets_p15 = np.sign(centered) * np.abs(centered) ** 1.5
    return float(np.corrcoef(preds_p15, targets_p15)[0, 1])


def numerai_metrics(preds, y, era):
    corrs = np.array([numerai_corr_np(preds[era == e], y[era == e]) for e in np.unique(era)])
    mean, std = corrs.mean(), corrs.std(ddof=0)
    cumulative = np.cumprod(1 + corrs)
    rolling_max = np.maximum.accumulate(cumulative)
    drawdown = ((rolling_max - cumulative) / rolling_max).max()
    return {
        "corr_mean": float(mean),
        "corr_std": float(std),
        "corr_sharpe": float(mean / std) if std > 0 else None,
        "max_drawdown": float(-drawdown),
        "n_eras": len(corrs),
    }


def quality_metrics(task, preds, y, extra):
    from sklearn.metrics import accuracy_score, average_precision_score, log_loss, roc_auc_score, roc_curve

    if task == "binary":
        auc = float(roc_auc_score(y, preds))
        pr_auc = float(average_precision_score(y, preds))
        fpr, tpr, _ = roc_curve(y, preds)
        idx = np.searchsorted(fpr, 0.05, side="right") - 1
        tpr_at_5fpr = float(tpr[max(0, idx)]) if len(tpr) else 0.0
        return {
            "auc": auc,
            "pr_auc": pr_auc,
            "tpr_at_5fpr": tpr_at_5fpr,
            "sane": bool(auc > 0.55),
        }
    if task == "multiclass":
        acc = accuracy_score(y, preds.argmax(axis=1))
        ll = log_loss(y, preds, labels=list(range(preds.shape[1])))
        return {"accuracy": float(acc), "mlogloss": float(ll), "sane": bool(acc > 0.5)}
    if task == "regression":
        rmse = float(np.sqrt(np.mean((preds - y) ** 2)))
        return {"rmse": rmse, "sane": bool(rmse < float(np.std(y)))}
    if task == "numerai":
        m = numerai_metrics(preds, y, extra["era_test"])
        m["rmse"] = float(np.sqrt(np.mean((preds - y) ** 2)))
        m["sane"] = bool(m["corr_mean"] > 0)
        return m
    raise ValueError(task)


def curve_metric_ok(task, curve_pts, metrics, curve_auc_raw=None):
    """Cross-check a binary curve against AUC on the same score representation.

    The curve's last evaluation and the end-of-run quality are computed on the
    same model and test set, so they must agree closely. A large gap means the
    curve recorded the WRONG SERIES -- exactly what happened when catboost's
    evals_result was read by position and yielded Logloss on an AUC axis.
    LightGBM-family native AUC ranks raw margins. Sigmoid probabilities can
    round to exact zero/one and lose that ordering, so those curves are checked
    against separately scored CPU raw margins. Probability quality and sanity
    remain unchanged. Other engines retain their probability-based comparison;
    elsewhere the curve metric legitimately differs from the recorded one
    (lightgbm regression curves carry l2 = MSE, metrics carry RMSE).
    """
    if task != "binary" or not curve_pts:
        return True
    final = curve_pts[-1][2]
    auc = curve_auc_raw if curve_auc_raw is not None else (metrics or {}).get("auc")
    if final is None or auc is None:
        return True
    return abs(final - auc) < 0.02


#: rows per predict() call on wide test sets: 200k rows x 3555 features is a
#: 2.8 GB float32 slab, so the host->device staging stays small
PREDICT_CHUNK_ROWS = 200_000


def predict_in_chunks(bst, x_te, chunk_rows=PREDICT_CHUNK_ROWS):
    """``bst.predict`` over contiguous float32 row slabs; returns ``(preds, backend)``.

    The slabs keep each float32 copy of a wide test split small (200k rows x 3555 features is 2.8 GB). Falcata's
    ``predict`` picks the predictor itself: a CUDA-configured model is scored by its CUDA predictor (which copies a
    host slab to the device in its own row chunks), anything else by the CPU predictor. ``backend`` is "cuda" when
    the CUDA predictor served the slabs (``Booster.cuda_predict_stats`` is set by every CUDA prediction) and "cpu"
    otherwise, so overhead comparisons are not misread.
    """
    n = x_te.shape[0]
    backend = "cpu"
    out = []
    for start in range(0, max(n, 1), chunk_rows):
        slab = np.ascontiguousarray(x_te[start : start + chunk_rows], dtype=np.float32)
        if hasattr(bst, "cuda_predict_stats"):
            bst.cuda_predict_stats = None
        out.append(bst.predict(slab))
        if getattr(bst, "cuda_predict_stats", None) is not None:
            backend = "cuda"
    return (out[0] if len(out) == 1 else np.concatenate(out), backend)


def binary_curve_auc_raw(bst, x_te, y_te, library):
    """Score native LightGBM-family AUC using CPU margins, outside train timing."""
    from sklearn.metrics import roc_auc_score

    t0 = time.perf_counter()
    kwargs = {"raw_score": True}
    if library.startswith("falcata"):
        kwargs["device"] = "cpu"
    raw = np.concatenate(
        [
            bst.predict(np.ascontiguousarray(x_te[start : start + PREDICT_CHUNK_ROWS]), **kwargs)
            for start in range(0, x_te.shape[0], PREDICT_CHUNK_ROWS)
        ]
    )
    auc = float(roc_auc_score(y_te, raw))
    return auc, time.perf_counter() - t0


def run_lightgbm(task, x_tr, y_tr, x_te, y_te, reg, library, curve, cat_cols=None, shared=None):
    """One LightGBM-API cell.

    ``shared`` is a per-regime dict the caller keeps across the kinds of one
    regime: the constructed ``lgb.Dataset`` (binning + the CUDA column store)
    is built once, timed once, and reused by every kind, so the five kinds of
    a regime cost one construct instead of five. Training never mutates a
    constructed Dataset, so the reuse leaves ``train_s`` untouched.
    """
    # falcata* variants import falcata, lightgbm* import upstream lightgbm --
    # the two install under different venvs (both own the ``lgb`` API surface).
    if library.startswith("falcata"):
        import falcata as lgb
    else:
        import lightgbm as lgb

    opencl = library == "lightgbm-ocl"
    params = {
        "objective": {
            "binary": "binary",
            "multiclass": "multiclass",
            "regression": "regression",
            "numerai": "regression",
        }[task],
        "learning_rate": reg["lr"],
        "num_leaves": reg["leaves"],
        "max_depth": reg["depth"],
        "max_bin": 255,
        # upstream's legacy OpenCL backend is the working GPU path on hardware
        # where its CUDA backend fails; max_bin stays at the suite-wide 255 for
        # config parity (OpenCL's recommended 63 would favor it)
        "device_type": "gpu" if opencl else "cuda",
        "num_threads": NUM_THREADS,
        "seed": SEED,
        "verbose": -1,
        # speed cells never evaluate; curve runs set a real metric below
        "metric": "None",
    }
    if task == "multiclass":
        params["num_class"] = DATASETS["covtype"]["num_class"]
    if "colsample" in reg:
        params["feature_fraction"] = reg["colsample"]
    if "l2" in reg:
        params["lambda_l2"] = reg["l2"]
    if "min_data" in reg:
        params["min_data_in_leaf"] = reg["min_data"]
    if "max_delta_step" in reg:
        params["max_delta_step"] = reg["max_delta_step"]
    if library == "falcata-stoch":
        params["quant_mode"] = "stochastic"
    elif library == "falcata-stoch64":
        # fixedpoint's bin budget with stochastic's rounding scheme: isolates
        # the rounding scheme from the bin count in the mode comparison
        params["quant_mode"] = "stochastic"
        params["quant_bins"] = 64
    elif library == "falcata-fixed":
        params["quant_mode"] = "fixedpoint"
    elif library == "falcata-noquant":
        params["quant_mode"] = "none"
    elif library == "lightgbm-quant":
        params["use_quantized_grad"] = True

    shared = {} if shared is None else shared
    construct_shared = "dtrain" in shared
    if construct_shared:
        dtrain, construct_s = shared["dtrain"], shared["construct_s"]
    else:
        t0 = time.perf_counter()
        # the Dataset must be built with the final params (incl. device_type);
        # non-memmap inputs are made contiguous so binning does not pay for strides
        dtrain = lgb.Dataset(
            x_tr if isinstance(x_tr, np.memmap) else np.ascontiguousarray(x_tr),
            label=y_tr,
            params=params,
            categorical_feature=cat_cols if cat_cols else "auto",
        )
        dtrain.construct()
        construct_s = time.perf_counter() - t0
        shared["dtrain"], shared["construct_s"] = dtrain, construct_s

    curve_pts = []
    update_calls = None
    stop_reason = "requested_rounds"
    t0 = time.perf_counter()
    if curve:
        # without a real metric eval_valid() returns nothing and the curve
        # records null quality
        params["metric"] = {
            "binary": "auc",
            "multiclass": "multi_logloss",
            "regression": "l2",
            "numerai": "l2",
        }[task]
        dvalid = lgb.Dataset(x_te, label=y_te, reference=dtrain)
        bst = lgb.Booster(params=params, train_set=dtrain)
        bst.add_valid(dvalid, "test")
        update_calls = 0
        for i in range(reg["rounds"]):
            produced_empty_tree = bst.update()
            update_calls = i + 1
            if produced_empty_tree or update_calls % reg["eval_every"] == 0 or update_calls == reg["rounds"]:
                t_now = time.perf_counter() - t0
                res = bst.eval_valid()
                point = [bst.current_iteration(), t_now, res[0][2] if res else None]
                if curve_pts and curve_pts[-1][0] == point[0]:
                    curve_pts[-1] = point
                else:
                    curve_pts.append(point)
            if produced_empty_tree:
                stop_reason = "empty_tree"
                break
    else:
        bst = lgb.train(params, dtrain, num_boost_round=reg["rounds"])
    train_s = time.perf_counter() - t0
    current_iteration = bst.current_iteration()
    num_trees = bst.num_trees()
    if not curve and current_iteration < reg["rounds"]:
        # lgb.train does not expose how many update calls it made.
        stop_reason = "fewer_iterations_than_requested"

    t0 = time.perf_counter()
    # falcata predicts a CUDA-configured model with its CUDA predictor; on the
    # CPU the 30k-tree numerai cells cost 10 minutes per predict. The record
    # says which one ran so overhead comparisons are not misread.
    preds, predict_backend = predict_in_chunks(bst, x_te)
    predict_s = time.perf_counter() - t0
    result = {
        "construct_s": construct_s,
        "construct_shared": construct_shared,
        "train_s": train_s,
        "predict_s": predict_s,
        "predict_backend": predict_backend,
        "preds": preds,
        "version": lgb.__version__,
        "curve": curve_pts,
        "requested_rounds": reg["rounds"],
        "update_calls": update_calls,
        "current_iteration": current_iteration,
        "num_trees": num_trees,
        "stop_reason": stop_reason,
    }
    if curve and task == "binary":
        result["curve_auc_raw"], result["score_s"] = binary_curve_auc_raw(bst, x_te, y_te, library)
        result["curve_metric_representation"] = "raw_margin"
        result["curve_metric_axis_label"] = "AUC on raw margins"
    return result


def run_xgboost(task, x_tr, y_tr, x_te, y_te, reg, library, curve, cat_cols=None):
    import xgboost as xgb

    params = {
        "objective": {
            "binary": "binary:logistic",
            "multiclass": "multi:softprob",
            "regression": "reg:squarederror",
            "numerai": "reg:squarederror",
        }[task],
        "eta": reg["lr"],
        "max_depth": reg["depth"],
        "max_bin": 255,
        "device": "cuda",
        "tree_method": "hist",
        "nthread": NUM_THREADS,
        "seed": SEED,
    }
    if reg["depth"] == -1:
        # unbounded-depth leaf-limited regime -> xgboost's leaf-wise mode
        params.update(grow_policy="lossguide", max_leaves=reg["leaves"], max_depth=0)
    elif library == "xgboost-lossguide":
        # leaf-wise apples-to-apples: the same (num_leaves, max_depth) pair the
        # LightGBM-family libraries get, instead of depth-wise max_depth alone
        params.update(grow_policy="lossguide", max_leaves=reg["leaves"])
    if task == "multiclass":
        params["num_class"] = DATASETS["covtype"]["num_class"]
    if "colsample" in reg:
        params["colsample_bytree"] = reg["colsample"]
    if "l2" in reg:
        params["lambda"] = reg["l2"]  # xgboost default is already 1
    if "min_data" in reg:
        # hessian-weighted, but the hessian is 1 per row for squared error, so
        # this is exactly a row count -- equivalent to min_data_in_leaf
        params["min_child_weight"] = reg["min_data"]
    eval_metric = {
        "binary": "auc",
        "multiclass": "mlogloss",
        "regression": "rmse",
        "numerai": "rmse",
    }[task]

    ft = None
    if cat_cols:
        ft = ["c" if i in set(cat_cols) else "q" for i in range(x_tr.shape[1])]
    t0 = time.perf_counter()
    dtrain = xgb.QuantileDMatrix(
        np.asarray(x_tr),
        label=y_tr,
        max_bin=255,
        feature_types=ft,
        enable_categorical=bool(cat_cols),
    )
    construct_s = time.perf_counter() - t0

    curve_pts = []
    t0 = time.perf_counter()
    if curve:
        dtest = xgb.DMatrix(
            np.asarray(x_te),
            label=y_te,
            feature_types=ft,
            enable_categorical=bool(cat_cols),
        )
        params["eval_metric"] = eval_metric
        bst = xgb.Booster(params, [dtrain])
        for i in range(reg["rounds"]):
            bst.update(dtrain, i)
            if (i + 1) % reg["eval_every"] == 0 or i + 1 == reg["rounds"]:
                t_now = time.perf_counter() - t0
                res = bst.eval_set([(dtest, "test")], i)
                curve_pts.append([i + 1, t_now, float(res.split(":")[-1])])
    else:
        bst = xgb.train(params, dtrain, num_boost_round=reg["rounds"])
    train_s = time.perf_counter() - t0

    # chunked GPU predict: a single DMatrix over the full test set asks for
    # more VRAM than the card has on numerai-scale data (observed 34GB ask)
    bst.set_param({"device": "cuda"})
    step = 200_000
    preds = np.concatenate(
        [
            bst.predict(
                xgb.DMatrix(
                    np.asarray(x_te[i : i + step]),
                    feature_types=ft,
                    enable_categorical=bool(cat_cols),
                )
            )
            for i in range(0, x_te.shape[0], step)
        ]
    )
    return {
        "construct_s": construct_s,
        "train_s": train_s,
        "preds": preds,
        "version": xgb.__version__,
        "curve": curve_pts,
    }


def run_catboost(task, x_tr, y_tr, x_te, y_te, reg, curve, cat_cols=None):
    import catboost as cb

    loss = {
        "binary": "Logloss",
        "multiclass": "MultiClass",
        "regression": "RMSE",
        "numerai": "RMSE",
    }[task]
    kw = {
        "iterations": reg["rounds"],
        "learning_rate": reg["lr"],
        "depth": reg["depth"],
        "border_count": 254,
        "task_type": "GPU",
        "devices": "0",
        "random_seed": SEED,
        "verbose": False,
        "allow_writing_files": False,
        "loss_function": loss,
    }
    if reg["depth"] == -1:
        # leaf-limited regime -> catboost's leaf-wise mode; 16 is its hard
        # maximum depth (it has no unlimited setting), noted in the report
        kw.update(grow_policy="Lossguide", max_leaves=reg["leaves"], depth=16)
    rsm_dropped = False
    if "colsample" in reg:
        kw["rsm"] = reg["colsample"]
    if "l2" in reg:
        kw["l2_leaf_reg"] = reg["l2"]  # catboost default is 3
    if "min_data" in reg:
        # ignored by the default SymmetricTree grow policy; noted in the report
        kw["min_data_in_leaf"] = reg["min_data"]

    def to_pool_matrix(x):
        # catboost requires integer/string categorical values; the airline
        # columns are all integral, so an int32 cast is lossless
        return np.asarray(x).astype(np.int32) if cat_cols else np.asarray(x)

    t0 = time.perf_counter()
    train_pool = cb.Pool(to_pool_matrix(x_tr), label=y_tr, cat_features=cat_cols)
    construct_s = time.perf_counter() - t0

    cls = cb.CatBoostClassifier if task in ("binary", "multiclass") else cb.CatBoostRegressor

    def fit(kw):
        model = cls(**kw)
        t0 = time.perf_counter()
        if curve:
            if task == "binary":
                kw["eval_metric"] = "AUC"
                model = cls(**kw)
            test_pool = cb.Pool(to_pool_matrix(x_te), label=y_te, cat_features=cat_cols)
            model.fit(train_pool, eval_set=test_pool, metric_period=reg["eval_every"])
        else:
            model.fit(train_pool)
        return model, time.perf_counter() - t0

    try:
        model, train_s = fit(kw)
    except Exception as e:
        # rsm is not supported for every GPU loss; retry without and flag it
        if "rsm" in kw and "rsm" in str(e).lower():
            kw.pop("rsm")
            rsm_dropped = True
            model, train_s = fit(kw)
        else:
            raise

    curve_pts = []
    if curve:
        vals = model.get_evals_result().get("validation", {})
        if vals:
            # catboost records the LOSS first and any extra eval_metric after
            # it, so taking the first key yields Logloss on binary tasks --
            # where every other engine here records AUC. That silently puts a
            # loss curve on an AUC axis, so pick the series by name.
            want = {
                "binary": "AUC",
                "multiclass": "MultiClass",
                "regression": "RMSE",
                "numerai": "RMSE",
            }[task]
            series = vals[want]
            n = len(series)
            # metric_period=eval_every already makes catboost record ONLY every
            # eval_every-th iteration, so `series` IS the subsampled curve --
            # 20 entries for 500 rounds at eval_every 25. Striding by eval_every
            # again is a second subsample: range(0, 20, 25) yields one point,
            # which is what silently dropped catboost from the time-to-quality
            # plot. Walk every recorded entry and map index i back to its real
            # iteration. catboost exposes no per-iteration wall clock, so the
            # time axis is approximated linearly (flagged in the record).
            for i in range(n):
                iteration = reg["rounds"] if i == n - 1 else min(i * reg["eval_every"] + 1, reg["rounds"])
                curve_pts.append([iteration, train_s * iteration / reg["rounds"], series[i]])

    if task == "binary":
        preds = model.predict_proba(to_pool_matrix(x_te))[:, 1]
    elif task == "multiclass":
        preds = model.predict_proba(to_pool_matrix(x_te))
    else:
        preds = model.predict(to_pool_matrix(x_te))
    return {
        "construct_s": construct_s,
        "train_s": train_s,
        "preds": preds,
        "version": cb.__version__,
        "curve": curve_pts,
        "rsm_dropped": rsm_dropped,
        "curve_time_approx": bool(curve),
    }


def parse_cells(args):
    """Return the (regime, kind) cells this process runs, in matrix order."""
    if args.cells:
        cells = []
        for item in args.cells.split(","):
            reg, kind = item.split(":")
            if reg not in REGIMES:
                raise SystemExit(f"unknown regime {reg!r}; known: {list(REGIMES)}")
            cells.append((reg, kind))
        return cells
    if not (args.regime and args.kind):
        raise SystemExit("pass --cells REGIME:KIND,... or both --regime and --kind")
    return [(args.regime, args.kind)]


def recorded_cells(path, library, dataset):
    """(regime, kind) -> status of every cell of this library/dataset already in ``path``."""
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if valid_run_record(r) and r["library"] == library and r["dataset"] == dataset:
                    done[(r["regime"], r["kind"])] = r["status"]
    return done


def write_record(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    shown = {k: v for k, v in rec.items() if k not in ("curve", "error")}
    print(json.dumps(shown)[:2000], flush=True)


def run_cell(args, task, reg_name, kind, data, shared):
    """Run one (regime, kind) cell on already-loaded ``data``; returns its record."""
    x_tr, y_tr, x_te, y_te, extra = data
    reg = dict(REGIMES[reg_name])
    if args.align_l2:
        reg["l2"] = 1.0
    overrides = {}
    for kv in args.overrides:
        k, v = kv.split("=", 1)
        x = float(v)
        overrides[k] = int(x) if x.is_integer() else x
    reg.update(overrides)
    curve = kind == "curve"

    rec = {
        "library": args.library,
        "dataset": args.dataset,
        "regime": reg_name,
        "kind": kind,
        "status": "ok",
        "input_dtype": str(np.asarray(x_tr[:1]).dtype) if hasattr(x_tr, "dtype") else None,
        "n_train": int(x_tr.shape[0]),
        "n_features": int(x_tr.shape[1]),
    }
    if overrides:
        rec["overrides"] = overrides
    try:
        if "max_delta_step" in overrides and not args.library.startswith(("falcata", "lightgbm")):
            raise ValueError("--set max_delta_step is supported only for LightGBM-family libraries")
        cat_cols = DATASETS[args.dataset].get("cat_cols")
        with ResourceMonitor() as mon:
            t_total = time.perf_counter()
            if args.library.startswith(("falcata", "lightgbm")):
                r = run_lightgbm(
                    task,
                    x_tr,
                    y_tr,
                    x_te,
                    y_te,
                    reg,
                    args.library,
                    curve,
                    cat_cols=cat_cols,
                    shared=shared,
                )
            elif args.library.startswith("xgboost"):
                r = run_xgboost(
                    task,
                    x_tr,
                    y_tr,
                    x_te,
                    y_te,
                    reg,
                    args.library,
                    curve,
                    cat_cols=cat_cols,
                )
            else:
                r = run_catboost(task, x_tr, y_tr, x_te, y_te, reg, curve, cat_cols=cat_cols)
            total_s = time.perf_counter() - t_total
        preds = r.pop("preds")
        rec.update(r)
        rec["total_s"] = total_s
        # Keep trees_per_s compatible with the suite's historical convention:
        # one multiclass boosting iteration is one unit, though it emits one
        # physical tree per class. Report physical-tree throughput separately.
        rec["trees_per_s"] = r.get("current_iteration", reg["rounds"]) / r["train_s"]
        if "current_iteration" in r:
            rec["iterations_per_s"] = r["current_iteration"] / r["train_s"]
        if "num_trees" in r:
            rec["physical_trees_per_s"] = r["num_trees"] / r["train_s"]
        rec["gpu_mem_peak_mb"] = mon.gpu_peak_mb
        rec["rss_peak_mb"] = mon.rss_peak_mb
        gpu_mem_source = getattr(mon, "gpu_mem_source", None)
        if gpu_mem_source is not None:
            rec["gpu_mem_source"] = gpu_mem_source
        host_mem_avail_min_mb = getattr(mon, "host_mem_avail_min_mb", None)
        if host_mem_avail_min_mb is not None:
            rec["host_mem_avail_min_mb"] = host_mem_avail_min_mb
        t0 = time.perf_counter()
        rec["metrics"] = quality_metrics(task, np.asarray(preds), y_te, extra)
        rec["eval_s"] = time.perf_counter() - t0
        # a run that trains but produces a garbage model is a FAILURE, not a
        # fast run -- its timings must never enter the report tables
        if not rec["metrics"].get("sane", True):
            rec["status"] = "insane"
            rec["error"] = f"quality sanity check failed: {rec['metrics']}"
        elif curve and not curve_metric_ok(task, rec.get("curve"), rec["metrics"], rec.get("curve_auc_raw")):
            # wrong-series curves must never reach the time-to-quality plot
            rec["status"] = "bad_curve"
            rec["error"] = (
                f"curve final point {rec['curve'][-1][2]} disagrees with "
                f"recomputed auc {rec.get('curve_auc_raw', rec['metrics']['auc'])} "
                f"on {rec.get('curve_metric_representation', 'probability')} scores -- the curve recorded "
                "a different metric than the one it claims"
            )
    except Exception:
        rec["status"] = "failed"
        rec["error"] = traceback.format_exc()[-3000:]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True, choices=ALL_LIBRARIES)
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--regime", choices=list(REGIMES), help="one cell: its regime (with --kind)")
    ap.add_argument("--kind", help="one cell: warmup | timed1..3 | curve (with --regime)")
    ap.add_argument(
        "--cells",
        default=None,
        metavar="REGIME:KIND,...",
        help="several cells of this library/dataset in one process: the data is "
        "loaded once and each regime's Dataset is constructed once; cells already "
        "recorded in --out are skipped",
    )
    ap.add_argument(
        "--input-dtype",
        choices=["auto", "f32", "i8"],
        default="auto",
        help="numerai matrix twin to read; auto = i8 for the falcata arms (native "
        "int8 binning, a quarter of the bytes), f32 for every other engine",
    )
    ap.add_argument(
        "--align-l2",
        action="store_true",
        help="set lambda_l2/lambda/l2_leaf_reg to 1.0 on every engine. Off by "
        "default because the engines' own defaults differ (0/1/3) and the "
        "published numbers were measured that way; on, the comparison is "
        "stricter but will NOT match docs/performance.md.",
    )
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="override a regime knob (l2, min_data, colsample, rounds, ...; "
        "max_delta_step for LightGBM-family libraries only) for "
        "one-off experiments; repeatable. Overridden runs are stamped with an "
        "'overrides' field so they can never be mistaken for published cells.",
    )
    ap.add_argument("--out", default=RUNS_JSONL)
    args = ap.parse_args()

    task = DATASETS[args.dataset]["task"]
    cells = parse_cells(args)
    done = recorded_cells(args.out, args.library, args.dataset) if args.cells else {}
    todo = [c for c in cells if c not in done]
    if not todo:
        print("nothing to run: every requested cell is recorded", flush=True)
        return

    input_dtype = args.input_dtype
    if input_dtype == "auto":
        input_dtype = "i8" if args.library.startswith("falcata") else "f32"
    if args.dataset != "numerai":
        input_dtype = "f32"
    t0 = time.perf_counter()
    data = load_data(args.dataset, input_dtype)
    load_s = time.perf_counter() - t0

    all_ok = True
    shared_by_regime = {}
    for reg_name, kind in todo:
        # a regime whose warmup failed in this process is not worth its timed kinds
        if kind != "warmup" and done.get((reg_name, "warmup")) == "failed":
            rec = {
                "library": args.library,
                "dataset": args.dataset,
                "regime": reg_name,
                "kind": kind,
                "status": "skipped_warmup_failed",
            }
        else:
            t0 = time.perf_counter()
            shared = shared_by_regime.setdefault(reg_name, {})
            rec = run_cell(args, task, reg_name, kind, data, shared)
            rec["load_s"] = load_s
            rec["cell_s"] = time.perf_counter() - t0
        done[(reg_name, kind)] = rec["status"]
        all_ok = all_ok and rec["status"] == "ok"
        write_record(args.out, rec)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
