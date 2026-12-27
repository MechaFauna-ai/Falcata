#!/usr/bin/env python3
# coding: utf-8
"""Benchmark for Feature 1: GENIE3 & GRNBoost2 on DREAM5 networks 1, 3, 4 vs aertslab/arboreto."""

import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("GRN_DATA", "/mnt/drive2/datasets/grn"))
ARBORETO_PY = "/mnt/drive2/falcata-bio-envs/pyscenic-sk102/bin/python"
N_THREADS = os.cpu_count() or 24
DREAM5_MAP = {
    "net1": "in_silico",
    "net3": "e_coli",
    "net4": "s_cerevisiae",
}


def _gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=5
        ).strip()
        return out.splitlines()[0] if out else "none"
    except Exception:
        return "none"


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _load_dream5(net: str):
    base = DATA_ROOT / "dream5" / "arboreto" / "resources" / "dream5" / net
    expr_path = base / f"{net}_expression_data.tsv"
    tf_path = base / f"{net}_transcription_factors.tsv"
    gs_name = DREAM5_MAP[net]
    gs_path = DATA_ROOT / "dream5" / "jbris" / gs_name / f"{gs_name}_gold_standard.csv"

    with open(expr_path, encoding="utf-8") as f:
        gene_names = f.readline().strip().split()
    X = np.loadtxt(expr_path, skiprows=1, dtype=np.float32)
    tf_names = tf_path.read_text(encoding="utf-8").split()
    gs_df = pd.read_csv(gs_path, sep=None, engine="python", header=None)
    # Gold standard format: (TF, target, label in {0,1}) or headered; some DREAM5 CSVs list only positives (weight=1).
    if gs_df.iloc[0, 2] not in (0, 1, "0", "1"):
        gs_df = gs_df.iloc[1:]
    pos_pairs = set()
    neg_pairs = set()
    for row in gs_df.itertuples(index=False):
        pair = (str(row[0]), str(row[1]))
        if int(float(row[2])) > 0:
            pos_pairs.add(pair)
        else:
            neg_pairs.add(pair)
    if neg_pairs:
        gs_pairs = dict.fromkeys(pos_pairs, 1)
        gs_pairs.update(dict.fromkeys(neg_pairs, 0))
    else:
        # Official DREAM5 gold-standard universe: all (TF, target) pairs with TF in gold TFs,
        # target in gold targets, and TF != target (positives = 1, absent pairs = 0).
        gold_tfs = sorted({tf for tf, _ in pos_pairs})
        gold_targets = sorted({tgt for _, tgt in pos_pairs})
        gs_pairs = {
            (tf, tgt): (1 if (tf, tgt) in pos_pairs else 0) for tf in gold_tfs for tgt in gold_targets if tf != tgt
        }
    return X, gene_names, tf_names, gs_pairs


def _score_dream5(net_df: pd.DataFrame, gs_pairs: dict) -> tuple[float, float]:
    """Compute AUROC and AUPR over gold-standard TF->target pairs (unranked pairs get score 0)."""
    edge_map = dict(
        zip(
            zip(net_df["TF"], net_df["target"], strict=True),
            net_df["importance"].to_numpy(dtype=np.float64),
            strict=True,
        )
    )
    y_true = np.empty(len(gs_pairs), dtype=np.int32)
    y_score = np.empty(len(gs_pairs), dtype=np.float64)
    for i, (pair, lbl) in enumerate(gs_pairs.items()):
        y_true[i] = lbl
        y_score[i] = edge_map.get(pair, 0.0)
    return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))


def _edge_agreement(df_a: pd.DataFrame, df_b: pd.DataFrame, top_k: int = 100_000) -> tuple[float, float]:
    merged = pd.merge(df_a, df_b, on=["TF", "target"], suffixes=("_a", "_b"))
    rho = (
        float(spearmanr(merged["importance_a"], merged["importance_b"]).statistic) if len(merged) > 2 else float("nan")
    )
    k = min(top_k, len(df_a), len(df_b))
    set_a = set(zip(df_a["TF"].head(k), df_a["target"].head(k), strict=True))
    set_b = set(zip(df_b["TF"].head(k), df_b["target"].head(k), strict=True))
    overlap = len(set_a & set_b) / max(1, k)
    return rho, overlap


def _run_arboreto(
    X: np.ndarray, gene_names: list[str], tf_names: list[str], method: str, seed: int
) -> tuple[pd.DataFrame, float]:
    with tempfile.TemporaryDirectory() as td:
        x_npy = Path(td) / "x.npy"
        meta_json = Path(td) / "meta.json"
        out_pq = Path(td) / "out.csv"
        np.save(x_npy, X)
        meta_json.write_text(json.dumps({"genes": gene_names, "tfs": tf_names}), encoding="utf-8")
        fn = "grnboost2" if method == "grnboost2" else "genie3"
        code = f"""
import json, time
import numpy as np
import pandas as pd
from distributed import Client, LocalCluster
from arboreto.algo import {fn}

meta = json.loads(open('{meta_json}').read())
X = np.load('{x_npy}')
df = pd.DataFrame(X, columns=meta['genes'])
cluster = LocalCluster(n_workers={N_THREADS}, threads_per_worker=1, processes=True, dashboard_address=None)
client = Client(cluster)
t0 = time.perf_counter()
net = {fn}(df, tf_names=meta['tfs'], client_or_address=client, seed={seed})
elapsed = time.perf_counter() - t0
client.close()
cluster.close()
net.to_csv('{out_pq}', index=False)
print(f'ELAPSED {{elapsed:.6f}}')
"""
        proc = subprocess.run([ARBORETO_PY, "-c", code], capture_output=True, text=True, check=True)
        elapsed = float("nan")
        for line in proc.stdout.splitlines():
            if line.startswith("ELAPSED "):
                elapsed = float(line.split()[1])
        return pd.read_csv(out_pq), elapsed


def main() -> None:
    print(f"Hardware: CPU={_cpu_name()} ({N_THREADS} threads), GPU={_gpu_name()}")
    records = []

    for net_name in ("net1", "net3", "net4"):
        X, gene_names, tf_names, gs_pairs = _load_dream5(net_name)
        print(f"\n=== DREAM5 {net_name} ({DREAM5_MAP[net_name]}): {X.shape[0]}x{X.shape[1]}, {len(tf_names)} TFs ===")

        # 1. GRNBoost2: Falcata CUDA vs Falcata CPU vs arboreto (24 cores)
        # Warm-up CUDA once on net1
        if net_name == "net1":
            flc.grn.grnboost2(
                X[:, :60], gene_names=gene_names[:60], tf_names=tf_names[:20], n_estimators=50, seed=1, device="cuda"
            )

        t0 = time.perf_counter()
        df_gpu = flc.grn.grnboost2(X, gene_names=gene_names, tf_names=tf_names, seed=666, device="cuda")
        t_gpu = time.perf_counter() - t0
        auroc_gpu, aupr_gpu = _score_dream5(df_gpu, gs_pairs)

        t0 = time.perf_counter()
        df_cpu = flc.grn.grnboost2(
            X, gene_names=gene_names, tf_names=tf_names, seed=666, device="cpu", num_threads=N_THREADS
        )
        t_cpu = time.perf_counter() - t0
        auroc_cpu, aupr_cpu = _score_dream5(df_cpu, gs_pairs)

        rec = {
            "dataset": f"DREAM5_{net_name}_{DREAM5_MAP[net_name]}",
            "method": "grnboost2",
            "shape": [int(X.shape[0]), int(X.shape[1])],
            "n_tfs": len(tf_names),
            "falcata_cuda_auroc": auroc_gpu,
            "falcata_cuda_aupr": aupr_gpu,
            "falcata_cuda_time_s": t_gpu,
            "falcata_cpu_auroc": auroc_cpu,
            "falcata_cpu_aupr": aupr_cpu,
            "falcata_cpu_time_s": t_cpu,
        }

        if os.path.exists(ARBORETO_PY):
            df_arb1, t_arb1 = _run_arboreto(X, gene_names, tf_names, "grnboost2", seed=666)
            auroc_arb, aupr_arb = _score_dream5(df_arb1, gs_pairs)
            rho_gpu_arb, ov_gpu_arb = _edge_agreement(df_gpu, df_arb1, top_k=100_000)
            rec.update(
                {
                    "arboreto_auroc": auroc_arb,
                    "arboreto_aupr": aupr_arb,
                    "arboreto_time_s": t_arb1,
                    "spearman_vs_arboreto": rho_gpu_arb,
                    "top100k_overlap_vs_arboreto": ov_gpu_arb,
                    "speedup_cuda_vs_arboreto": t_arb1 / max(t_gpu, 1e-9),
                    "speedup_cpu_vs_arboreto": t_arb1 / max(t_cpu, 1e-9),
                }
            )
            # Measure arboreto's own seed-to-seed yardstick on net1
            if net_name == "net1":
                df_arb2, _ = _run_arboreto(X, gene_names, tf_names, "grnboost2", seed=777)
                rho_s2s, ov_s2s = _edge_agreement(df_arb1, df_arb2, top_k=100_000)
                rec["arboreto_seed_to_seed_spearman"] = rho_s2s
                rec["arboreto_seed_to_seed_top100k_overlap"] = ov_s2s

        records.append(rec)
        print(json.dumps(rec, indent=2))

        # 2. GENIE3 (RF, 1000 trees) on DREAM5 net1 (in_silico)
        if net_name == "net1":
            t0 = time.perf_counter()
            df_g3_gpu = flc.grn.genie3(X, gene_names=gene_names, tf_names=tf_names, seed=666, device="cuda")
            t_g3_gpu = time.perf_counter() - t0
            auroc_g3g, aupr_g3g = _score_dream5(df_g3_gpu, gs_pairs)

            t0 = time.perf_counter()
            df_g3_cpu = flc.grn.genie3(
                X, gene_names=gene_names, tf_names=tf_names, seed=666, device="cpu", num_threads=N_THREADS
            )
            t_g3_cpu = time.perf_counter() - t0
            auroc_g3c, aupr_g3c = _score_dream5(df_g3_cpu, gs_pairs)

            rec_g3 = {
                "dataset": "DREAM5_net1_in_silico",
                "method": "genie3_rf",
                "shape": [int(X.shape[0]), int(X.shape[1])],
                "n_tfs": len(tf_names),
                "falcata_cuda_auroc": auroc_g3g,
                "falcata_cuda_aupr": aupr_g3g,
                "falcata_cuda_time_s": t_g3_gpu,
                "falcata_cpu_auroc": auroc_g3c,
                "falcata_cpu_aupr": aupr_g3c,
                "falcata_cpu_time_s": t_g3_cpu,
            }
            if os.path.exists(ARBORETO_PY):
                df_arb_g3, t_arb_g3 = _run_arboreto(X, gene_names, tf_names, "genie3", seed=666)
                auroc_ag3, aupr_ag3 = _score_dream5(df_arb_g3, gs_pairs)
                rho_g3, ov_g3 = _edge_agreement(df_g3_gpu, df_arb_g3, top_k=100_000)
                rec_g3.update(
                    {
                        "arboreto_auroc": auroc_ag3,
                        "arboreto_aupr": aupr_ag3,
                        "arboreto_time_s": t_arb_g3,
                        "spearman_vs_arboreto": rho_g3,
                        "top100k_overlap_vs_arboreto": ov_g3,
                        "speedup_cuda_vs_arboreto": t_arb_g3 / max(t_g3_gpu, 1e-9),
                        "speedup_cpu_vs_arboreto": t_arb_g3 / max(t_g3_cpu, 1e-9),
                    }
                )
            records.append(rec_g3)
            print(json.dumps(rec_g3, indent=2))

    payload = {
        "feature": "grn_inference",
        "hardware": {"cpu": _cpu_name(), "cpu_threads": N_THREADS, "gpu": _gpu_name()},
        "reference": {"package": "arboreto", "env": ARBORETO_PY},
        "records": records,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Feature 1 Benchmark: GRN Inference (`grnboost2` & `genie3`) on DREAM5",
        "",
        f"- **CPU**: `{_cpu_name()}` ({N_THREADS} threads)",
        f"- **GPU**: `{_gpu_name()}`",
        f"- **Reference**: `aertslab/arboreto` (`LocalCluster(n_workers={N_THREADS})`)",
        "",
        "| Dataset | Method | `arboreto` AUROC / AUPR | Falcata CPU AUROC / AUPR | Falcata CUDA AUROC / AUPR | Top-100k Overlap | `arboreto` (s) | Falcata CPU (s) | Falcata CUDA (s) | CUDA Speedup |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        arb_s = f"{r['arboreto_auroc']:.4f} / {r['arboreto_aupr']:.4f}" if "arboreto_auroc" in r else "—"
        ov_s = f"{r['top100k_overlap_vs_arboreto']:.3f}" if "top100k_overlap_vs_arboreto" in r else "—"
        at_s = f"{r['arboreto_time_s']:.2f}" if "arboreto_time_s" in r else "—"
        sp_s = f"**{r['speedup_cuda_vs_arboreto']:.2f}x**" if "speedup_cuda_vs_arboreto" in r else "—"
        lines.append(
            f"| `{r['dataset']}` | `{r['method']}` | {arb_s} | "
            f"{r['falcata_cpu_auroc']:.4f} / {r['falcata_cpu_aupr']:.4f} | "
            f"{r['falcata_cuda_auroc']:.4f} / {r['falcata_cuda_aupr']:.4f} | "
            f"{ov_s} | {at_s} | {r['falcata_cpu_time_s']:.2f} | {r['falcata_cuda_time_s']:.2f} | {sp_s} |"
        )
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
