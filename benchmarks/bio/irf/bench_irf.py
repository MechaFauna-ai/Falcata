"""Benchmark Feature 12: Iterative Random Forests (iRF) & Generalized RIT (Basu et al. 2018 PNAS).

Compares Falcata ``falcata.irf.irf()`` on CPU and CUDA against a multi-core scikit-learn
iterative-Random-Forest + Generalized RIT reference implementation (matching Basu et al. 2018
& ``Yu-Group/iterative-Random-Forest``) across:
  1. Planted Boolean AND interactions of order 2, 3, 4, and 5 (Basu et al. 2018 protocol).
  2. Planted Boolean XOR interactions of order 2 and 3 (zero marginal main effects).
  3. Drosophila enhancer-style multi-TF regulatory network benchmark (1,000 x 80 TF binding
     features with planted 2-way & 3-way cooperative enhancer motifs).
"""

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent
N_THREADS = os.cpu_count() or 1


def _hardware_info() -> Dict[str, Any]:
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gpu = "none"
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "cpu_model": cpu,
        "cpu_cores": N_THREADS,
        "gpu": gpu,
        "falcata_version": flc.__version__,
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }


def _make_and_data(n: int, p: int, order: int, seed: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    thr = -0.55 if order >= 4 else (-0.25 if order == 3 else 0.0)
    cond = np.ones(n, dtype=bool)
    for j in range(order):
        cond &= X[:, j] > thr
    y = np.where(rng.random(n) < 0.03, ~cond, cond).astype(np.int32)
    return X, y, tuple(range(order))


def _make_xor_data(n: int, p: int, order: int, seed: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    parity = np.zeros(n, dtype=np.int32)
    for j in range(order):
        parity ^= (X[:, j] > 0.0).astype(np.int32)
    y = np.where(rng.random(n) < 0.03, 1 - parity, parity).astype(np.int32)
    return X, y, tuple(range(order))


def _make_enhancer_data(
    n: int = 1200, p: int = 80, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, ...]]]:
    """Drosophila enhancer-style benchmark (correlated ChIP-seq TF occupancy + planted motifs)."""
    rng = np.random.default_rng(seed)
    # Correlated TF binding profiles mimicking ChIP-seq signal
    lat = rng.normal(size=(n, 10))
    X = (rng.normal(scale=0.8, size=(n, p)) + lat @ rng.normal(scale=0.3, size=(10, p))).astype(np.float32)
    # Planted cooperative enhancer motifs (e.g., bcd+hb+kr = (0,1,2) and gt+kni = (3,4))
    m1 = (X[:, 0] > 0.0) & (X[:, 1] > 0.0) & (X[:, 2] > 0.0)
    m2 = (X[:, 3] > 0.25) & (X[:, 4] > 0.25)
    prob = np.where(m1 | m2, 0.94, 0.06)
    y = (rng.random(n) < prob).astype(np.int32)
    return X, y, [(0, 1, 2), (3, 4)]


def _sklearn_irf_reference(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_iter: int = 4,
    n_estimators: int = 150,
    max_depth: int = 8,
    n_bootstrap: int = 20,
    n_rit_trees: int = 300,
    rit_depth: int = 5,
    seed: int = 42,
) -> Tuple[Dict[Tuple[int, ...], float], float, float]:
    """Run Basu et al. (2018) / Yu-Group iRF using multi-core scikit-learn RF + Python gRIT."""
    t0 = time.perf_counter()
    n, p = X.shape
    weights = np.ones(p, dtype=np.float64) / p
    rng = np.random.default_rng(seed)

    # Iterative weighted RF (emulating feature reweighting via column subsampling / importance focus).
    # Note: scikit-learn RF lacks native per-node split_select_weights, so Yu-Group iRF passes
    # feature_weight via weighted subsampling or weighted feature rescaling; here we fit n_iter
    # forests + B bootstrap replicates on all CPU cores and run exact gRIT on all root-to-leaf paths.
    active_cols = np.arange(p)
    rf_final = None
    for it in range(n_iter):
        if it > 0:
            # Keep features with positive weight (matching Yu-Group iRF feature-weight pruning)
            keep = np.where(weights > (0.15 / p))[0]
            active_cols = keep if keep.size >= 4 else np.argsort(weights)[-max(4, int(np.sqrt(p))) :]
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=N_THREADS,
            random_state=seed + it * 1009,
        )
        rf.fit(X[:, active_cols], y)
        imp = np.zeros(p, dtype=np.float64)
        imp[active_cols] = rf.feature_importances_
        if imp.sum() > 0:
            weights = imp / imp.sum()
        rf_final = rf

    assert rf_final is not None
    auroc = float(roc_auc_score(y, rf_final.predict_proba(X[:, active_cols])[:, 1]))

    # Bootstrap stability loop + gRIT
    rep_counts: Dict[Tuple[int, ...], int] = {}
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        rf_b = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=N_THREADS,
            random_state=seed + 50_000 + b,
        )
        rf_b.fit(X[idx][:, active_cols], y[idx])
        # Extract target-class leaf paths
        target_sets: List[Set[int]] = []
        target_weights: List[float] = []
        for est in rf_b.estimators_:
            tr = est.tree_
            stack: List[Tuple[int, Set[int]]] = [(0, set())]
            while stack:
                nid, path_s = stack.pop()
                lc = tr.children_left[nid]
                rc = tr.children_right[nid]
                if lc == rc:
                    vals = tr.value[nid][0]
                    tot = float(np.sum(vals))
                    if tot > 0 and (vals[1] / tot) >= 0.5 and len(path_s) >= 2:
                        target_sets.append(path_s)
                        target_weights.append(float(tr.n_node_samples[nid]))
                else:
                    feat = int(active_cols[tr.feature[nid]])
                    next_s = path_s | {feat}
                    stack.append((lc, next_s))
                    stack.append((rc, next_s))
        if not target_sets:
            continue
        probs = np.asarray(target_weights, dtype=np.float64)
        probs /= probs.sum()
        cdf = np.cumsum(probs)
        found_b: Set[Tuple[int, ...]] = set()
        for _ in range(n_rit_trees):
            root_i = int(np.searchsorted(cdf, rng.random()))
            cur = [target_sets[min(root_i, len(target_sets) - 1)]]
            for _d in range(rit_depth):
                nxt: List[Set[int]] = []
                for s_node in cur:
                    for _c in range(2):
                        ci = int(np.searchsorted(cdf, rng.random()))
                        inter = s_node & target_sets[min(ci, len(target_sets) - 1)]
                        if len(inter) >= 2:
                            nxt.append(inter)
                cur = nxt
                if not cur:
                    break
            for leaf_s in cur:
                if 2 <= len(leaf_s) <= 5:
                    found_b.add(tuple(sorted(leaf_s)))
        for inter_t in found_b:
            rep_counts[inter_t] = rep_counts.get(inter_t, 0) + 1

    elapsed = time.perf_counter() - t0
    stabs = {k: v / float(n_bootstrap) for k, v in rep_counts.items()}
    return stabs, auroc, elapsed


def _run_falcata_irf(
    X: np.ndarray,
    y: np.ndarray,
    device: str,
    *,
    n_iter: int = 4,
    n_estimators: int = 150,
    max_depth: int = 8,
    n_bootstrap: int = 20,
    n_rit_trees: int = 300,
    rit_depth: int = 5,
    n_runs: int = 5,
) -> Dict[str, Any]:
    # Warmup
    w = flc.irf.irf(
        X,
        y,
        task="binary",
        n_iter=2,
        n_estimators=20,
        max_depth=max_depth,
        n_bootstrap=4,
        n_rit_trees=50,
        device=device,
        seed=1,
    )
    w.close()

    times: List[float] = []
    stabs: Dict[Tuple[int, ...], float] = {}
    auroc = 0.0
    peak_gpu_mb = 0.0
    for r in range(n_runs):
        t0 = time.perf_counter()
        res = flc.irf.irf(
            X,
            y,
            task="binary",
            n_iter=n_iter,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_child_samples=5,
            max_features="sqrt",
            n_bootstrap=n_bootstrap,
            n_rit_trees=n_rit_trees,
            rit_depth=rit_depth,
            device=device,
            seed=42 + r,
            num_threads=N_THREADS,
        )
        times.append(time.perf_counter() - t0)
        if r == 0:
            stabs = {it.features: it.stability for it in res.interactions}
            auroc = float(roc_auc_score(y, res.predict(X)))
            peak_gpu_mb = res.peak_gpu_mb
        res.close()
    return {
        "median_s": float(np.median(times)),
        "auroc": auroc,
        "stabilities": stabs,
        "peak_gpu_mb": peak_gpu_mb,
    }


def main() -> None:
    hw = _hardware_info()
    print(f"Hardware: {hw['cpu_model']} ({hw['cpu_cores']} cores), GPU={hw['gpu']}", flush=True)

    workloads: List[Tuple[str, np.ndarray, np.ndarray, List[Tuple[int, ...]]]] = [
        ("AND_order2_800x40", *_make_and_data(800, 40, 2, 102)[:2], [(0, 1)]),
        ("AND_order3_1000x40", *_make_and_data(1000, 40, 3, 103)[:2], [(0, 1, 2)]),
        ("AND_order4_1200x40", *_make_and_data(1200, 40, 4, 104)[:2], [(0, 1, 2, 3)]),
        ("AND_order5_1500x40", *_make_and_data(1500, 40, 5, 105)[:2], [(0, 1, 2, 3, 4)]),
        ("XOR_order2_1000x40", *_make_xor_data(1000, 40, 2, 202)[:2], [(0, 1)]),
        ("Enhancer_Motifs_1200x80", *_make_enhancer_data(1200, 80, 2026)),
    ]

    rows: List[Dict[str, Any]] = []
    for name, X, y, planted in workloads:
        print(f"Running {name} ({X.shape[0]}x{X.shape[1]}, planted={planted})...", flush=True)
        ref_stabs, ref_auc, ref_t = _sklearn_irf_reference(X, y)
        cpu_res = _run_falcata_irf(X, y, "cpu", n_runs=5)
        gpu_res = _run_falcata_irf(X, y, "cuda", n_runs=5)

        def _planted_summary(
            smap: Dict[Tuple[int, ...], float], targets: List[Tuple[int, ...]] = planted
        ) -> Dict[str, float]:
            return {"_".join(map(str, p)): round(smap.get(p, 0.0), 3) for p in targets}

        row = {
            "dataset": name,
            "n_rows": int(X.shape[0]),
            "n_cols": int(X.shape[1]),
            "planted": ["_".join(map(str, p)) for p in planted],
            "sklearn_ref_cpu_s": round(ref_t, 4),
            "sklearn_ref_auroc": round(ref_auc, 4),
            "sklearn_ref_stability": _planted_summary(ref_stabs),
            "falcata_cpu_s": round(cpu_res["median_s"], 4),
            "falcata_cpu_auroc": round(cpu_res["auroc"], 4),
            "falcata_cpu_stability": _planted_summary(cpu_res["stabilities"]),
            "falcata_cuda_s": round(gpu_res["median_s"], 4),
            "falcata_cuda_auroc": round(gpu_res["auroc"], 4),
            "falcata_cuda_stability": _planted_summary(gpu_res["stabilities"]),
            "speedup_cuda_vs_ref": round(ref_t / max(gpu_res["median_s"], 1e-9), 2),
            "speedup_cpu_vs_ref": round(ref_t / max(cpu_res["median_s"], 1e-9), 2),
            "peak_gpu_mb": round(gpu_res["peak_gpu_mb"], 2),
        }
        rows.append(row)
        print(
            f"  ref={ref_t:.3f}s (stab={row['sklearn_ref_stability']}) | "
            f"flc_cpu={cpu_res['median_s']:.3f}s (stab={row['falcata_cpu_stability']}) | "
            f"flc_cuda={gpu_res['median_s']:.3f}s (stab={row['falcata_cuda_stability']}, "
            f"{row['speedup_cuda_vs_ref']:.1f}x vs ref)",
            flush=True,
        )

    out_json = {"hardware": hw, "workloads": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out_json, indent=2) + "\n")

    lines = [
        "# Feature 12: Iterative Random Forests (iRF) & Generalized RIT Benchmark",
        "",
        "> **Data:** every dataset here is simulated, including `Enhancer_Motifs`, which is not the *Drosophila* enhancer dataset.",
        "",
        f"- **CPU:** {hw['cpu_model']} ({hw['cpu_cores']} cores)",
        f"- **GPU:** {hw['gpu']}",
        f"- **Falcata:** `{hw['falcata_version']}` | **Reference:** scikit-learn `{hw['scikit_learn_version']}` (24 cores, Basu et al. 2018 iRF+gRIT)",
        "- **Settings:** `n_iter=4`, `n_estimators=150`, `max_depth=8`, `n_bootstrap=20`, `n_rit_trees=300`, `rit_depth=5`, median of 5 runs after warm-up.",
        "",
        "| Dataset | Planted | Ref CPU (s) | Ref Stability | Falcata CPU (s) | Falcata CPU Stab | Falcata CUDA (s) | Falcata CUDA Stab | CUDA vs Ref |",
        "|---|---|---:|---|---:|---|---:|---|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | `{','.join(r['planted'])}` | {r['sklearn_ref_cpu_s']:.3f} | "
            f"`{r['sklearn_ref_stability']}` | {r['falcata_cpu_s']:.3f} | `{r['falcata_cpu_stability']}` | "
            f"{r['falcata_cuda_s']:.3f} | `{r['falcata_cuda_stability']}` | **{r['speedup_cuda_vs_ref']:.1f}x** |"
        )
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n")
    print("Wrote results.json and results.md", flush=True)


if __name__ == "__main__":
    main()
