#!/usr/bin/env python3
"""Falcata and its competitors on an Apple Silicon Mac (part B of the 1.5 protocol, issue #1533).

``bench.py`` only knows CUDA; this is its small Mac counterpart. Everything lives under ``$FALCATA_MAC_BENCH_ROOT``
(default ``~/Development/falcata-mac-bench``)::

    envs/<name>/        one virtual environment per library (xgboost and xgboost-metal must never share one)
    cache/<dataset>/    X_train.npy, y_train.npy, X_test.npy, y_test.npy, copied from the shared store
    results/runs.jsonl  one record per run ($FALCATA_MAC_BENCH_RUNS names another file, for a separate session)

Commands (only ``cell`` runs inside a library's environment)::

    python3 benchmarks/mac_bench.py setup                            # create the pinned environments
    python3 benchmarks/mac_bench.py verify --catalog CATALOG.md      # check the arrays against the store's SHA-256
    python3 benchmarks/mac_bench.py prepare                          # make the datasets xgboost-metal reports on
    python3 benchmarks/mac_bench.py suite --datasets fraud,covtype   # resumable; one run at a time
    python3 benchmarks/mac_bench.py report                           # markdown tables
    python3 benchmarks/mac_bench.py export FILE                      # the raw records (.jsonl.gz), for benchmarks/mac/

Each run is its own process: 10 warm-up trees, then one timed fit from host arrays.

- ``fit_s`` (the headline) = ``construct_s`` + ``train_s``.
- ``construct_s``: ``QuantileDMatrix`` / ``Dataset`` / ``Pool``. CatBoost bins inside ``fit``, so its binning is in
  ``train_s``; scikit-learn has no construction step.
- ``warmup_s``: the warm-up. macOS caches compiled Metal code, so a library's first run ever on a Mac takes longer.
- The ``xm-*`` settings take a fraction of a second, so each process times three fits and reports the median one.
- ``predict_s``: host test array to host predictions.
- ``peak_gb``: lifetime peak physical footprint of the process, which includes Metal buffers and the host arrays.

The suite interleaves the libraries, waits for a quiet machine, pauses after every run, and refuses to run on battery or
in Low Power Mode. A crash or a timeout is recorded as a result and is not retried.
"""

import argparse
import contextlib
import ctypes
import fcntl
import gzip
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

ROOT = Path(os.environ.get("FALCATA_MAC_BENCH_ROOT", "~/Development/falcata-mac-bench")).expanduser()
CACHE = ROOT / "cache"
RUNS = ROOT / "results" / os.environ.get("FALCATA_MAC_BENCH_RUNS", "runs.jsonl")

DATASETS = {
    "fraud": "binary",
    "covtype": "multiclass",
    "year": "regression",
    "higgs": "binary",
    "epsilon": "binary",
    "airline": "binary",
    # the datasets of xgboost-metal's own benchmarks (its README and benchmarks/paired_metal.py)
    "mnist": "multiclass",
    "fashion-mnist": "multiclass",
    "xm-dense": "regression",
    "xm-missing": "regression",
    "xm-large": "regression",
    "xm-wide": "regression",
    "xm-binary": "binary",
    "xm-multi": "multiclass",
}
CORE = ("fraud", "covtype", "year", "higgs", "epsilon", "airline")
NUM_CLASS = {"covtype": 7, "mnist": 10, "fashion-mnist": 10, "xm-multi": 5}
SETTINGS = {
    "shallow": {"rounds": 500, "lr": 0.1, "depth": 6, "leaves": 64},
    "deep": {"rounds": 500, "lr": 0.1, "depth": 10, "leaves": 1023},
    "rf-deep": {"rounds": 500, "depth": 10, "leaves": 1023},
    # xgboost-metal's own settings: 100 rounds, 256 bins, and complete trees
    "xm-image": {"rounds": 100, "lr": 0.3, "depth": 6, "leaves": 64, "bins": 256, "fits": 3},
    "xm-d6": {"rounds": 100, "lr": 0.1, "depth": 6, "leaves": 64, "bins": 256, "fits": 3},
    "xm-d8": {"rounds": 100, "lr": 0.1, "depth": 8, "leaves": 256, "bins": 256, "fits": 3},
    "xm-d10": {"rounds": 100, "lr": 0.1, "depth": 10, "leaves": 1024, "bins": 256, "fits": 3},
    "xm-d12": {"rounds": 100, "lr": 0.1, "depth": 12, "leaves": 4096, "bins": 256, "fits": 3},
}
#: datasets outside CORE only run the settings that xgboost-metal reports for them
XM_SETTINGS = {
    "mnist": ("xm-image",),
    "fashion-mnist": ("xm-image",),
    "xm-dense": ("xm-d6", "xm-d8", "xm-d10", "xm-d12"),
    "xm-missing": ("xm-d6", "xm-d8", "xm-d10", "xm-d12"),
    "xm-large": ("xm-d8", "xm-d10"),
    "xm-wide": ("xm-d8",),
    "xm-binary": ("xm-d6",),
    "xm-multi": ("xm-d6",),
}
BINS = 255
WARMUP_TREES = 10
SEEDS = (1, 2, 3)
LONG_RUN_S = 600  # seed 1 only above this

ENVS = {
    "xgboost-metal": ["xgboost-metal==0.1.0"],
    # newer than the protocol's pin, and published on GitHub only
    "xgboost-metal-0.1.5": [
        "https://github.com/tabulai/xgboost-metal/releases/download/v0.1.5/xgboost_metal-0.1.5-py3-none-macosx_14_0_arm64.whl"
    ],
    "xgboost-metal-0.1.8": ["xgboost-metal==0.1.8"],
    # no macOS wheel on PyPI, so this compiles the released source package, with Metal on by default
    "falcata": ["--no-binary", "falcata", "falcata==1.5.0"],
    "xgboost": ["xgboost==3.5.0"],
    "lightgbm": ["lightgbm==4.7.0"],
    "catboost": ["catboost==1.2.10"],
    "sklearn": [],
}
SKLEARN_PIN = "scikit-learn==1.10.0"

#: arm -> environment
ARMS = {
    "falcata-metal": "falcata",  # the default, which resolves to quant_mode=none
    "falcata-metal-stochastic": "falcata",
    "falcata-metal-fixedpoint": "falcata",
    "falcata-cpu": "falcata",
    "xgboost-metal-0.1.8": "xgboost-metal-0.1.8",
    "xgboost-metal": "xgboost-metal",
    "xgboost-metal-0.1.5": "xgboost-metal-0.1.5",
    "xgboost-depthwise": "xgboost",
    "xgboost-lossguide": "xgboost",
    "lightgbm": "lightgbm",
    "catboost-lossguide": "catboost",
    "catboost-symmetric": "catboost",
    "sklearn-rf": "sklearn",
}
RF_ARMS = ("sklearn-rf", "falcata-metal", "falcata-cpu")
RF_DATASETS = ("fraud", "covtype", "year")


def _on_gpu(arm):
    return "-metal" in arm


def _out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()


# --------------------------------------------------------------------------- one run


def _peak_footprint_gb():
    """Lifetime peak physical footprint from ``proc_pid_rusage`` (RUSAGE_INFO_V4)."""
    buf = (ctypes.c_uint64 * 128)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) != 0:
        return None
    return buf[2 + 28] / 1e9  # 16-byte uuid, then ri_lifetime_max_phys_footprint is the 29th counter


def _tree_shape(leaves, depths):
    return {
        "trees": len(leaves),
        "leaves_mean": round(float(statistics.fmean(leaves)), 1),
        "leaves_max": int(max(leaves)),
        "depth_max": int(max(depths)),
    }


def _depth_from_children(left, right):
    """Depth of a tree whose internal nodes have children >= 0 and whose leaves are negative or absent."""
    depth, level = 0, [0]
    while level:
        level = [c for n in level for c in (left[n], right[n]) if c >= 0]
        depth += bool(level)
    return depth


class _XGBoost:
    def __init__(self, arm, task, cfg, seed, threads):
        import xgboost

        self.lib = xgboost
        metal = arm.startswith("xgboost-metal")
        self.params = {
            "device": "metal" if metal else "cpu",
            "tree_method": "hist",
            "grow_policy": "lossguide" if arm == "xgboost-lossguide" else "depthwise",
            "max_depth": cfg["depth"],
            "eta": cfg["lr"],
            "lambda": 1.0,
            "alpha": 0.0,
            "min_child_weight": 1.0,
            "max_bin": cfg["bins"],
            "seed": seed,
            "objective": {
                "binary": "binary:logistic",
                "multiclass": "multi:softprob",
                "regression": "reg:squarederror",
            }[task],
        }
        self.metrics = {
            "binary": ["auc", "aucpr", "logloss"],
            "multiclass": ["mlogloss", "merror"],
            "regression": ["rmse"],
        }[task]
        if arm == "xgboost-lossguide":
            self.params["max_leaves"] = cfg["leaves"]
        if task == "multiclass":
            self.params["num_class"] = cfg["num_class"]
        if not metal:
            self.params["nthread"] = threads
        self.threads = {} if metal else {"nthread": threads}
        # from 0.1.1 on, xgboost-metal's __version__ is that of the XGBoost it follows
        self.version = metadata.version("xgboost-metal") if metal else xgboost.__version__
        self.extra = {"build_info": xgboost.build_info()}

    def construct(self, x, y):
        return self.lib.QuantileDMatrix(x, label=y, max_bin=self.params["max_bin"], **self.threads)

    def train(self, data, rounds):
        return self.lib.train(self.params, data, num_boost_round=rounds)

    def predict(self, model, x):
        return model.predict(self.lib.DMatrix(x, **self.threads))

    def own_metrics(self, model, x, y):
        """Score with the library's own (for xgboost-metal: GPU) metrics, to cross-check them with scikit-learn."""
        model.set_param([("eval_metric", m) for m in self.metrics])
        text = model.eval_set([(self.lib.DMatrix(x, label=y, **self.threads), "test")])
        return {k: float(v) for k, v in re.findall(r"test-(\w+):(\S+)", text)}

    def resolved(self, model):
        return json.loads(model.save_config())

    def shape(self, model):
        trees = json.loads(model.save_raw("json"))["learner"]["gradient_booster"]["model"]["trees"]
        left = [t["left_children"] for t in trees]
        depths = [_depth_from_children(t["left_children"], t["right_children"]) for t in trees]
        return _tree_shape([(len(c) + 1) // 2 for c in left], depths)


class _LightGBM:
    def __init__(self, arm, task, cfg, seed, threads):
        import lightgbm

        self.lib = lightgbm
        self.params = {
            "device_type": "cpu",
            "objective": task,
            "learning_rate": cfg["lr"],
            "num_leaves": cfg["leaves"],
            "max_depth": cfg["depth"],
            "min_data_in_leaf": 1,
            "min_sum_hessian_in_leaf": 1.0,
            "lambda_l2": 1.0,
            "lambda_l1": 0.0,
            "max_bin": cfg["bins"],
            "num_threads": threads,
            "seed": seed,
            "verbose": -1,
        }
        if task == "multiclass":
            self.params["num_class"] = cfg["num_class"]
        self.version = lightgbm.__version__
        self.extra = {}

    def construct(self, x, y):
        return self.lib.Dataset(x, label=y, params=self.params).construct()

    def train(self, data, rounds):
        return self.lib.train(self.params, data, num_boost_round=rounds)

    def predict(self, model, x):
        return model.predict(x, num_threads=self.params["num_threads"])

    def resolved(self, model):
        return model.model_to_string(num_iteration=1).partition("\nparameters:")[2].partition("end of parameters")[0]

    def shape(self, model):
        leaves, depths, left = [], [], None
        for line in model.model_to_string().splitlines():
            key, _, value = line.partition("=")
            if key == "num_leaves":
                leaves.append(int(value))
                if leaves[-1] == 1:
                    depths.append(0)
            elif key == "left_child":
                left = [int(v) for v in value.split()]
            elif key == "right_child" and left:
                depths.append(_depth_from_children(left, [int(v) for v in value.split()]) + 1)
        return _tree_shape(leaves, depths)


class _Falcata(_LightGBM):
    """Falcata keeps LightGBM's Python API and text model format."""

    def __init__(self, arm, task, cfg, seed, threads):
        import falcata

        self.lib = falcata
        device, _, quant_mode = arm.removeprefix("falcata-").partition("-")
        self.params = {
            "device_type": device,
            "objective": task,
            "num_leaves": cfg["leaves"],
            "max_depth": cfg["depth"],
            "min_data_in_leaf": 1,
            "max_bin": cfg["bins"],
            "num_threads": threads,
            "seed": seed,
            "verbose": 0,  # warnings, so that a fallback to the CPU is recorded
        }
        if "lr" in cfg:
            self.params.update(
                learning_rate=cfg["lr"], min_sum_hessian_in_leaf=1.0, lambda_l2=1.0, lambda_l1=0.0, metric="None"
            )
        else:
            self.params.update(
                boosting="rf", bagging_fraction=0.632, bagging_freq=1, feature_fraction_bynode=cfg["sqrt_fraction"]
            )
        if quant_mode:
            self.params["quant_mode"] = quant_mode
        if task == "multiclass":
            self.params["num_class"] = cfg["num_class"]
        self.version = falcata.__version__
        self.extra = {"falcata": falcata.get_version_info()}


class _CatBoost:
    def __init__(self, arm, task, cfg, seed, threads):
        import catboost

        self.lib = catboost
        self.params = {
            "task_type": "CPU",
            "loss_function": {"binary": "Logloss", "multiclass": "MultiClass", "regression": "RMSE"}[task],
            "learning_rate": cfg["lr"],
            "depth": cfg["depth"],
            "l2_leaf_reg": 1.0,
            "border_count": cfg["bins"] - 1,  # borders
            "bootstrap_type": "No",
            "boosting_type": "Plain",
            "grow_policy": "SymmetricTree",
            "thread_count": threads,
            "random_seed": seed,
            "allow_writing_files": False,
            "verbose": False,
        }
        if arm == "catboost-lossguide":
            self.params.update(grow_policy="Lossguide", max_leaves=cfg["leaves"], min_data_in_leaf=1)
        self.task = task
        self.version = catboost.__version__
        self.extra = {"unsupported": ["minimum Hessian per leaf"]}

    def construct(self, x, y):
        return self.lib.Pool(x, label=y, thread_count=self.params["thread_count"])

    def train(self, data, rounds):
        return self.lib.CatBoost({**self.params, "iterations": rounds}).fit(data)

    def predict(self, model, x):
        kind = "RawFormulaVal" if self.task == "regression" else "Probability"
        out = model.predict(x, prediction_type=kind, thread_count=self.params["thread_count"])
        return out[:, 1] if self.task == "binary" else out

    def resolved(self, model):
        return model.get_all_params()

    def shape(self, model):
        leaves = [int(v) for v in model.get_tree_leaf_counts()]
        path = RUNS.parent / f"tmp-{os.getpid()}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            model.save_model(str(path), format="json")
            dump = json.loads(path.read_text())
        finally:
            path.unlink(missing_ok=True)

        def depth(node):
            return 1 + max(depth(node["left"]), depth(node["right"])) if "split" in node else 0

        if "oblivious_trees" in dump:
            depths = [len(t["splits"] or []) for t in dump["oblivious_trees"]]
        else:
            depths = [depth(t) for t in dump["trees"]]
        return _tree_shape(leaves, depths)


class _SklearnForest:
    def __init__(self, arm, task, cfg, seed, threads):
        import sklearn
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        self.cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
        self.params = {
            "max_depth": cfg["depth"],
            "max_leaf_nodes": cfg["leaves"],
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "bootstrap": True,
            "n_jobs": threads,
            "random_state": seed,
        }
        self.task = task
        self.version = sklearn.__version__
        self.extra = {"unsupported": ["255 bins (exact splits)"]}

    def construct(self, x, y):
        return x, y

    def train(self, data, rounds):
        return self.cls(n_estimators=rounds, **self.params).fit(*data)

    def predict(self, model, x):
        if self.task == "regression":
            return model.predict(x)
        out = model.predict_proba(x)
        return out[:, 1] if self.task == "binary" else out

    def resolved(self, model):
        return model.get_params()

    def shape(self, model):
        trees = [e.tree_ for e in model.estimators_]
        return _tree_shape([t.n_leaves for t in trees], [t.max_depth for t in trees])


ADAPTERS = {
    "falcata": _Falcata,
    "xgboost": _XGBoost,
    "lightgbm": _LightGBM,
    "catboost": _CatBoost,
    "sklearn": _SklearnForest,
}


def _quality(task, y, p, num_class):
    import numpy as np
    from sklearn import metrics

    if not np.isfinite(p).all():
        raise ValueError("predictions are not finite")
    if task == "binary":
        return {
            "auc": metrics.roc_auc_score(y, p),
            "pr_auc": metrics.average_precision_score(y, p),
            "logloss": metrics.log_loss(y, p.astype(np.float64)),
        }
    if task == "multiclass":
        p = p.astype(np.float64)
        p /= p.sum(axis=1, keepdims=True)
        return {
            "logloss": metrics.log_loss(y, p, labels=range(num_class)),
            "accuracy": metrics.accuracy_score(y, p.argmax(axis=1)),
        }
    return {"rmse": float(np.sqrt(metrics.mean_squared_error(y, p)))}


def run_cell(args):
    """Run one cell in this process and print its record as the last line."""
    import numpy as np

    task, cfg = DATASETS[args.dataset], {"bins": BINS, "fits": 1, **SETTINGS[args.setting]}
    cfg["num_class"] = NUM_CLASS.get(args.dataset)
    rec = {
        "python": f"{platform.python_version()} ({platform.python_compiler()})",
        "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
    }
    try:
        data_dir = CACHE / args.dataset
        x, y, x_te, y_te = (np.load(data_dir / f"{n}.npy") for n in ("X_train", "y_train", "X_test", "y_test"))
        rec["train_shape"], rec["test_shape"] = x.shape, x_te.shape
        cfg["sqrt_fraction"] = x.shape[1] ** -0.5
        lib = ADAPTERS[args.arm.split("-")[0]](args.arm, task, cfg, args.seed, args.threads)
        rec.update(version=lib.version, params=lib.params, **lib.extra)

        t0 = time.perf_counter()
        lib.train(lib.construct(x, y), WARMUP_TREES)
        rec["warmup_s"] = time.perf_counter() - t0

        fits = []
        for _ in range(cfg["fits"]):
            data = model = None  # free the last fit before the next one
            wall, cpu = time.time(), time.process_time()
            t0 = time.perf_counter()
            data = lib.construct(x, y)
            t1 = time.perf_counter()
            model = lib.train(data, cfg["rounds"])
            t2 = time.perf_counter()
            # perf_counter stops while the Mac sleeps and time() does not, so a gap means the machine slept
            fits.append(
                {
                    "fit_s": t2 - t0,
                    "construct_s": t1 - t0,
                    "train_s": t2 - t1,
                    "slept_s": round(time.time() - wall - (t2 - t0), 2),
                    "cpu_cores_used": round((time.process_time() - cpu) / (t2 - t0), 2),
                }
            )
        rec.update(sorted(fits, key=lambda f: f["fit_s"])[len(fits) // 2])
        rec["slept_s"] = max(f["slept_s"] for f in fits)
        if len(fits) > 1:
            rec["fits"] = fits

        t0 = time.perf_counter()
        pred = np.asarray(lib.predict(model, x_te))
        rec["predict_s"] = time.perf_counter() - t0
        rec["peak_gb"] = _peak_footprint_gb()
        rec["quality"] = _quality(task, y_te, pred, cfg["num_class"])
        rec["resolved"] = lib.resolved(model)
        rec["shape"] = lib.shape(model)
        if hasattr(lib, "own_metrics"):
            try:
                rec["own_metrics"] = lib.own_metrics(model, x_te, y_te)
            except Exception as exc:  # noqa: BLE001 - must not spoil a good timing
                rec["own_metrics_error"] = str(exc)[:1000]
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - a failure is a result
        rec.update(
            status="error", error=f"{type(exc).__name__}: {exc}"[:2000], traceback=traceback.format_exc()[-4000:]
        )
    print("\n@@RECORD " + json.dumps(rec, default=str), flush=True)


# --------------------------------------------------------------------------- suite


def machine():
    """Describe the machine the runs are made on."""
    gpu = json.loads(_out("system_profiler", "SPDisplaysDataType", "-json") or "{}").get("SPDisplaysDataType", [{}])
    return {
        "chip": _out("sysctl", "-n", "machdep.cpu.brand_string"),
        "cpu_cores": {
            _out("sysctl", "-n", f"hw.perflevel{i}.name"): int(_out("sysctl", "-n", f"hw.perflevel{i}.physicalcpu"))
            for i in range(int(_out("sysctl", "-n", "hw.nperflevels")))
        },
        "gpu_cores": gpu[0].get("sppci_cores"),
        "memory_gb": int(_out("sysctl", "-n", "hw.memsize")) // 2**30,
        "kernel": platform.release(),
        "runner_commit": _out("git", "-C", str(Path(__file__).resolve().parent), "describe", "--always", "--dirty"),
        "macos": f"{_out('sw_vers', '-productVersion')} ({_out('sw_vers', '-buildVersion')})",
    }


def conditions():
    """Power, thermal and background-load state right now."""
    batt, custom = _out("pmset", "-g", "batt"), _out("pmset", "-g")
    mode = re.search(r"powermode\s+(\d+)", custom)
    limit = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", _out("pmset", "-g", "therm"))
    busy = []
    # the second sample of top is a real one-second reading; ps reports a decayed average
    for line in reversed(
        _out("top", "-l", "2", "-s", "1", "-n", "8", "-o", "cpu", "-stats", "cpu,command").splitlines()
    ):
        m = re.match(r"\s*([\d.]+)\s+(.+?)\s*$", line)
        if not m:
            break
        busy.append((float(m[1]), m[2]))
    busy = [b for b in reversed(busy) if not b[1].startswith("top")]
    return {
        "ac": "AC Power" in batt,
        "battery": batt.splitlines()[-1].split("\t")[-1] if batt else None,
        "powermode": int(mode[1]) if mode else None,
        "cpu_speed_limit": int(limit[1]) if limit else None,
        "background_cpu_pct": round(sum(b[0] for b in busy), 1),
        "busiest": busy[:3],
    }


def _good_power(c):
    return c["ac"] and c["powermode"] == 0


def _wait_until_quiet(max_pct, max_wait):
    start = time.time()
    while True:
        c = conditions()
        if not _good_power(c):
            sys.exit(f"stopping: plug the Mac in and turn Low Power Mode off ({c})")
        c["waited_s"] = round(time.time() - start)
        c["quiet"] = c["background_cpu_pct"] <= max_pct
        if c["quiet"] or c["waited_s"] >= max_wait:
            return c
        print(f"  waiting for a quiet machine: {c['busiest']}", flush=True)
        time.sleep(20)


def load_runs():
    """All records written so far."""
    return [json.loads(s) for s in RUNS.read_text().splitlines()] if RUNS.exists() else []


def _key(r):
    return r["dataset"], r["setting"], r["arm"], r["threads"], r["seed"]


def _runs(ds, setting, arm):
    if ds not in CORE:
        return setting in XM_SETTINGS[ds]
    if setting == "rf-deep":
        return arm in RF_ARMS and ds in RF_DATASETS
    return not setting.startswith("xm-") and arm != "sklearn-rf"


def plan(datasets, settings, arms, threads, seeds):
    """Cells in run order: libraries alternate, and every seed starts at a different library."""
    cells = []
    for ds in datasets:
        for seed in seeds:
            for setting in settings:
                group = [
                    (ds, setting, arm, t, seed)
                    for arm in arms
                    if _runs(ds, setting, arm)
                    for t in ([0] if _on_gpu(arm) else threads)
                ]
                shift = (seed - 1) * len(group) // len(SEEDS) if group else 0
                cells += group[shift:] + group[:shift]
    return cells


def _slower_thread_count(done, cell):
    """Whether seed 1 ran this cell faster with another thread count; only the faster one is published."""
    ds, setting, arm, threads, _ = cell
    first = {k[3]: r for k, r in done.items() if k[:3] == (ds, setting, arm) and k[4] == SEEDS[0]}
    times = {t: r["fit_s"] for t, r in first.items() if r["status"] == "ok"}
    return threads in times and times[threads] > min(times.values())


def _sha_manifest():
    path = ROOT / "cache" / "SHA256.json"
    return json.loads(path.read_text()) if path.exists() else {}


def suite(args):
    """Run every missing cell, one at a time."""
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    lock = open(ROOT / "suite.lock", "w")  # noqa: SIM115 - held until exit
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another suite is running; benchmarks must not overlap")
    done = {_key(r): r for r in load_runs()}
    info, shas = machine(), _sha_manifest()
    cells = plan(args.datasets, args.settings, args.arms, args.threads, args.seeds)
    for i, cell in enumerate(cells, 1):
        ds, setting, arm, threads, seed = cell
        if cell in done:
            continue
        first = done.get((ds, setting, arm, threads, SEEDS[0]))
        if seed != SEEDS[0] and first and (first["status"] != "ok" or first["fit_s"] > LONG_RUN_S):
            continue
        if seed != SEEDS[0] and _slower_thread_count(done, cell):
            continue
        before = _wait_until_quiet(args.max_background, args.max_wait)
        print(
            f"[{i}/{len(cells)}] {time.strftime('%H:%M:%S')} {ds} {setting} {arm} t={threads} seed={seed}", flush=True
        )
        env = {**os.environ, "PYTHONNOUSERSITE": "1"}
        if threads:
            env["OMP_NUM_THREADS"] = str(threads)
        cmd = ["caffeinate", "-dimsu", str(ROOT / "envs" / ARMS[arm] / "bin" / "python"), os.path.abspath(__file__)]
        cmd += ["cell", "--dataset", ds, "--setting", setting, "--arm", arm]
        cmd += ["--threads", str(threads), "--seed", str(seed)]
        rec = {"dataset": ds, "setting": setting, "arm": arm, "threads": threads, "seed": seed}
        rec["started"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        t0 = time.time()
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout, check=False)
            tail = p.stdout.rpartition("\n@@RECORD ")[2] if "\n@@RECORD " in p.stdout else None
            if tail:
                rec.update(json.loads(tail))
            else:
                rec.update(status="crash", returncode=p.returncode, error=(p.stderr or p.stdout)[-2000:])
            warnings = re.findall(r"^\[Falcata\] \[Warning\] (.*)", p.stdout, re.MULTILINE)
            if warnings:
                rec["warnings"] = dict(Counter(warnings).most_common(20))
            if p.stderr.strip():
                rec["stderr"] = p.stderr[-1000:]
        except subprocess.TimeoutExpired:
            rec.update(status="timeout", error=f"no result after {args.timeout} s")
        process_s = time.time() - t0
        rec.update(process_s=process_s, before=before, after=conditions(), machine=info, data_sha256=shas.get(ds))
        if not _good_power(rec["after"]):
            sys.exit(f"power changed during the run, so it was discarded: {rec['after']}")
        if rec.get("slept_s", 0) > 1:
            sys.exit("the Mac slept during the run, so it was discarded")
        with RUNS.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        done[cell] = rec
        fit = (
            f"{rec['fit_s']:.2f} s, {rec['cpu_cores_used']} cores, {rec['quality']}"
            if rec["status"] == "ok"
            else rec["error"][-300:]
        )
        print(f"    {rec['status']}: {fit}", flush=True)
        time.sleep(min(args.max_pause, max(args.min_pause, process_s)))
    print("suite finished", flush=True)


# --------------------------------------------------------------------------- setup, verify, report


def setup(_args):
    """Create one pinned environment per library."""
    for name, packages in ENVS.items():
        env = ROOT / "envs" / name
        if not env.exists():
            subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(env)], check=True)
        cmd = ["uv", "pip", "install", "-q", "--python", str(env / "bin" / "python"), "numpy", SKLEARN_PIN, *packages]
        subprocess.run(cmd, check=True)
        print(f"{name}: ready")


def _xm_arrays(name):
    """One dataset of xgboost-metal's ``benchmarks/paired_metal.py``, made with the same generator and seed."""
    import numpy as np

    rows, cols, queries = {
        "xm-dense": (65536, 32, 8192),
        "xm-missing": (65536, 32, 8192),
        "xm-large": (262144, 64, 100000),
        "xm-wide": (65536, 256, 65536),
        "xm-binary": (100000, 32, 100000),
        "xm-multi": (100000, 32, 100000),
    }[name]
    rng = np.random.default_rng(271828)

    def features(n):
        if name in ("xm-dense", "xm-missing"):
            return rng.integers(-128, 128, (n, cols)).astype(np.float32) / 16
        return rng.standard_normal((n, cols), dtype=np.float32)

    def target(x):
        if name == "xm-multi":
            return x[:, :5].argmax(axis=1).astype(np.float32)
        y = (x[:, 0] - 0.5 * x[:, 1] + x[:, 2] * x[:, 3] * 0.125).astype(np.float32)
        return (y > 0).astype(np.float32) if name == "xm-binary" else y

    x, x_te = features(rows), features(queries)
    y, y_te = target(x), target(x_te)
    if name == "xm-missing":
        for a in (x, x_te):
            a[rng.random(a.shape) < 0.15] = np.nan
    return x, y, x_te, y_te


def prepare(_args):
    """Make the datasets outside the shared store: the images come from OpenML, the others are synthetic."""
    import numpy as np
    from sklearn.datasets import fetch_openml

    for name in XM_SETTINGS:
        out = CACHE / name
        if (out / "y_test.npy").exists():
            continue
        if name.startswith("xm-"):
            arrays = _xm_arrays(name)
        else:
            x, y = fetch_openml(
                {"mnist": "mnist_784", "fashion-mnist": "Fashion-MNIST"}[name],
                version=1,
                as_frame=False,
                parser="liac-arff",  # the other parser needs pandas
                return_X_y=True,
                data_home=ROOT / "cache" / "openml",
            )
            x, y = x.astype(np.float32) / np.float32(255), y.astype(np.float32)
            arrays = x[:60000], y[:60000], x[60000:], y[60000:]
        out.mkdir(parents=True, exist_ok=True)
        for part, a in zip(("X_train", "y_train", "X_test", "y_test"), arrays, strict=True):
            np.save(out / f"{part}.npy", a)
        print(name, [a.shape for a in arrays], flush=True)


def verify(args):
    """Hash the cached arrays, and compare them with the store's catalog."""
    catalog = None
    if args.catalog:
        rows = re.findall(r"`gbm-bench/cache/([^`]+)`.*`([0-9a-f]{64})`", Path(args.catalog).read_text())
        catalog = dict(rows)
    result, bad = _sha_manifest(), False
    files = [(ds, f"{n}.npy") for ds in args.datasets for n in ("X_train", "y_train", "X_test", "y_test")]

    def digest(item):
        with (CACHE / item[0] / item[1]).open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()

    with ThreadPoolExecutor(4) as pool:
        for (ds, name), sha in zip(files, pool.map(digest, files), strict=True):
            result.setdefault(ds, {})[name] = sha
            state = "not compared" if catalog is None else "ok" if catalog.get(f"{ds}/{name}") == sha else "MISMATCH"
            bad |= state == "MISMATCH"
            print(f"{ds}/{name} {sha} {state}", flush=True)
    (CACHE / "SHA256.json").write_text(json.dumps(result, indent=1))
    sys.exit(1 if bad else 0)


METRICS = {
    "binary": [("auc", "AUC"), ("pr_auc", "PR-AUC")],
    "multiclass": [("logloss", "log loss"), ("accuracy", "accuracy")],
    "regression": [("rmse", "RMSE")],
}


def report(args):
    """Print one markdown table per dataset and setting: medians over seeds, both thread counts."""
    groups = {}
    for r in load_runs():
        groups.setdefault((r["dataset"], r["setting"]), {}).setdefault((r["arm"], r["threads"]), []).append(r)
    for ds in args.datasets:
        for setting in SETTINGS:
            rows = groups.get((ds, setting))
            if not rows:
                continue
            metrics = METRICS[DATASETS[ds]]
            print(f"\n### {ds}, {setting}\n")
            print(
                "| Library | Threads | Full fit (s) | Range (s) | Construct (s) | Train (s) | Predict (s) | Peak (GB) | "
                + " | ".join(m[1] for m in metrics)
                + " | Leaves (mean / max) | Depth | Runs |"
            )
            print("|---|" + "---:|" * (10 + len(metrics)))

            def med(rs, field):
                return statistics.median(r[field] for r in rs)

            def order(item):
                ok = [r for r in item[1] if r["status"] == "ok"]
                return med(ok, "fit_s") if ok else float("inf")

            for (arm, threads), rs in sorted(rows.items(), key=order):
                ok = [r for r in rs if r["status"] == "ok"]
                label = "GPU" if threads == 0 else threads
                if not ok:
                    print(f"| {arm} | {label} | **{rs[0]['status']}** |" + " |" * (8 + len(metrics)) + f" {len(rs)} |")
                    continue
                fits, s = [r["fit_s"] for r in ok], ok[0]["shape"]
                quality = " | ".join(f"{statistics.median(r['quality'][m[0]] for r in ok):.5f}" for m in metrics)
                print(
                    f"| {arm} | {label} | **{med(ok, 'fit_s'):.2f}** | {min(fits):.2f}–{max(fits):.2f} | "
                    f"{med(ok, 'construct_s'):.2f} | {med(ok, 'train_s'):.2f} | {med(ok, 'predict_s'):.3f} | "
                    f"{med(ok, 'peak_gb'):.1f} | {quality} | {s['leaves_mean']} / {s['leaves_max']} | "
                    f"{s['depth_max']} | {len(ok)} |"
                )


def export(args):
    """Copy the raw records for the repository, without the home folder and the names of the running programs."""
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(out, "wb", mtime=0) as fh:  # the same records always give the same file
        for r in load_runs():
            for c in (r["before"], r["after"]):
                c["busiest"] = [b[0] for b in c["busiest"]]
            fh.write((json.dumps(r).replace(str(Path.home()), "~") + "\n").encode())


def main():
    """Parse the command line and dispatch."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def names(allowed):
        def parse(text):
            out = text.split(",")
            if set(out) - set(allowed):
                raise argparse.ArgumentTypeError(f"choose from {', '.join(allowed)}")
            return out

        return parse

    def ints(text):
        return [int(v) for v in text.split(",")]

    sub.add_parser("setup").set_defaults(func=setup)
    sub.add_parser("prepare").set_defaults(func=prepare)
    p = sub.add_parser("export")
    p.set_defaults(func=export)
    p.add_argument("output")
    for name, func in (("verify", verify), ("suite", suite), ("report", report)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--datasets", type=names(DATASETS), default=list(CORE if name == "verify" else DATASETS))
        if name == "verify":
            p.add_argument("--catalog", help="the shared store's CATALOG.md")
        if name == "suite":
            p.add_argument("--settings", type=names(SETTINGS), default=list(SETTINGS))
            p.add_argument("--arms", type=names(ARMS), default=list(ARMS))
            p.add_argument(
                "--threads",
                type=ints,
                default=[os.cpu_count(), 6],
                help="default: all cores and 6; after seed 1 only the faster",
            )
            p.add_argument("--seeds", type=ints, default=list(SEEDS))
            p.add_argument("--timeout", type=float, default=3 * 3600)
            p.add_argument("--min-pause", type=float, default=20)
            p.add_argument("--max-pause", type=float, default=180)
            p.add_argument("--max-background", type=float, default=60, help="percent of one core")
            p.add_argument("--max-wait", type=float, default=1800)
    p = sub.add_parser("cell")
    p.set_defaults(func=run_cell)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--setting", choices=SETTINGS, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    with contextlib.suppress(KeyboardInterrupt):
        args.func(args)


if __name__ == "__main__":
    main()
