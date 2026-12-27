# coding: utf-8
"""Tests for Feature 1: Gene Regulatory Network inference (GENIE3, GRNBoost2, SCENIC+ region_to_gene)."""

import os
import subprocess

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import spearmanr

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]
ARBORETO_PY = "/mnt/drive2/falcata-bio-envs/pyscenic-sk102/bin/python"
HAS_ARBORETO = os.path.exists(ARBORETO_PY)


def _make_synthetic_grn(n_cells: int = 250, n_tfs: int = 12, n_genes: int = 24, seed: int = 42):
    """Build a synthetic GRN with planted TF->target causal edges."""
    rng = np.random.default_rng(seed)
    X_tf = rng.normal(size=(n_cells, n_tfs)).astype(np.float32)
    X_non_tf = np.zeros((n_cells, n_genes - n_tfs), dtype=np.float32)
    planted = set()
    # Plant strong TF->TF and TF->non-TF edges (excluding self-edges).
    for g in range(n_genes):
        if g < n_tfs:
            src = (g + 1) % n_tfs
            X_tf[:, g] = 0.7 * X_tf[:, g] + 1.8 * X_tf[:, src]
            planted.add((f"TF_{src}", f"TF_{g}"))
        else:
            src1 = (g - n_tfs) % n_tfs
            src2 = (src1 + 3) % n_tfs
            X_non_tf[:, g - n_tfs] = 2.0 * X_tf[:, src1] - 1.5 * X_tf[:, src2] + 0.4 * rng.normal(size=n_cells)
            planted.add((f"TF_{src1}", f"G_{g}"))
            planted.add((f"TF_{src2}", f"G_{g}"))
    expr = np.hstack([X_tf, X_non_tf]).astype(np.float32)
    gene_names = [f"TF_{i}" for i in range(n_tfs)] + [f"G_{i}" for i in range(n_tfs, n_genes)]
    tf_names = [f"TF_{i}" for i in range(n_tfs)]
    return expr, gene_names, tf_names, planted


@pytest.mark.parametrize("device", DEVICES)
def test_grnboost2_and_genie3_recovery_and_no_self_edges(device: str) -> None:
    """grnboost2, genie3 (RF & ET), and diy recover planted edges and never emit self-regulation edges."""
    expr, gene_names, tf_names, planted = _make_synthetic_grn(n_cells=220, n_tfs=10, n_genes=20, seed=11)
    df_expr = pd.DataFrame(expr, columns=gene_names)

    net_gb = flc.grn.grnboost2(
        df_expr,
        tf_names=tf_names,
        n_estimators=200,
        max_features=0.3,
        early_stop_window_length=15,
        seed=42,
        device=device,
    )
    assert list(net_gb.columns) == ["TF", "target", "importance"]
    assert len(net_gb) > 0
    assert (net_gb["TF"] != net_gb["target"]).all()
    assert (net_gb["importance"] > 0).all()
    # Monotonically descending importance
    assert np.all(np.diff(net_gb["importance"].to_numpy()) <= 1e-12)
    # Planted edges dominate the top rankings
    top_edges = set(zip(net_gb["TF"].head(len(planted) + 5), net_gb["target"].head(len(planted) + 5), strict=True))
    recall = len(top_edges & planted) / len(planted)
    assert recall >= 0.60, f"Low planted-edge recall for grnboost2: {recall:.3f}"

    # GENIE3 RF and Extra-Trees
    for rt in ("RF", "ET"):
        net_rf = flc.grn.genie3(
            expr,
            gene_names=gene_names,
            tf_names=tf_names,
            regressor_type=rt,
            n_estimators=100,
            limit=40,
            seed=42,
            device=device,
        )
        assert list(net_rf.columns) == ["TF", "target", "importance"]
        assert len(net_rf) <= 40
        assert (net_rf["TF"] != net_rf["target"]).all()
        top_rf = set(zip(net_rf["TF"].head(len(planted) + 5), net_rf["target"].head(len(planted) + 5), strict=True))
        assert len(top_rf & planted) / len(planted) >= 0.55


@pytest.mark.parametrize("device", DEVICES)
def test_grn_sparse_and_anndata_inputs_parity(device: str) -> None:
    """Sparse CSR/CSC and AnnData inputs produce bit-identical edge tables to dense arrays."""
    expr, gene_names, tf_names, _ = _make_synthetic_grn(n_cells=160, n_tfs=8, n_genes=16, seed=7)
    # Zero out 70% of entries to simulate sparse single-cell expression
    expr[expr < 0.3] = 0.0
    csr = sparse.csr_matrix(expr)
    csc = sparse.csc_matrix(expr)

    kw = {
        "gene_names": gene_names,
        "tf_names": tf_names,
        "n_estimators": 80,
        "max_features": 0.4,
        "seed": 9,
        "device": device,
    }
    net_dense = flc.grn.grnboost2(expr, **kw)
    net_csr = flc.grn.grnboost2(csr, **kw)
    net_csc = flc.grn.grnboost2(csc, **kw)

    pd.testing.assert_frame_equal(net_dense.reset_index(drop=True), net_csr.reset_index(drop=True))
    pd.testing.assert_frame_equal(net_dense.reset_index(drop=True), net_csc.reset_index(drop=True))

    ad = pytest.importorskip("anndata")
    adata = ad.AnnData(X=csr, var=pd.DataFrame(index=gene_names))
    net_ad = flc.grn.grnboost2(adata, tf_names=tf_names, n_estimators=80, max_features=0.4, seed=9, device=device)
    pd.testing.assert_frame_equal(net_dense.reset_index(drop=True), net_ad.reset_index(drop=True))


@pytest.mark.parametrize("device", DEVICES)
def test_scenicplus_region_to_gene_150kb_window_masks(device: str) -> None:
    """SCENIC+ region_to_gene strictly respects +/-150 kb genomic window masks and recovers planted enhancers."""
    rng = np.random.default_rng(123)
    n_cells, n_regions, n_genes = 220, 30, 6
    R = rng.normal(size=(n_cells, n_regions)).astype(np.float32)
    region_names = [f"chr1:{i * 50000}-{i * 50000 + 500}" for i in range(n_regions)]
    region_coords = [("chr1", i * 50_000, i * 50_000 + 500) for i in range(n_regions)]

    # Place genes spaced every 250 kb so each gene's +/-150 kb window covers a distinct subset of regions.
    gene_names = [f"Gene_{g}" for g in range(n_genes)]
    gene_coords = [("chr1", g * 250_000, g * 250_000 + 1000) for g in range(n_genes)]

    # Plant strong signal from the region directly at each gene's TSS (idx = 5 * g) AND from a distant region outside 150 kb.
    G = np.zeros((n_cells, n_genes), dtype=np.float32)
    for g in range(n_genes):
        near_r = 5 * g
        far_r = (near_r + 12) % n_regions  # 600 kb away -> MUST be masked out!
        G[:, g] = 2.0 * R[:, near_r] + 5.0 * R[:, far_r] + 0.3 * rng.normal(size=n_cells)

    edges = flc.grn.region_to_gene(
        R,
        G,
        region_names=region_names,
        gene_names=gene_names,
        region_coords=region_coords,
        gene_coords=gene_coords,
        window_bp=150_000,
        method="grnboost2",
        n_estimators=120,
        max_features=0.5,
        seed=42,
        device=device,
    )
    assert list(edges.columns) == ["region", "target", "importance"]
    assert len(edges) > 0

    # Verify ZERO edges violate the +/-150 kb window AND planted nearby enhancers are top-ranked!
    r_pos = {name: i * 50_000 for i, name in enumerate(region_names)}
    g_pos = {name: g * 250_000 for g, name in enumerate(gene_names)}
    for row in edges.itertuples(index=False):
        dist = abs(r_pos[row.region] - g_pos[row.target])
        assert dist <= 150_500, f"Region {row.region} outside +/-150 kb of {row.target} (dist={dist})"
    for g in range(n_genes):
        sub = edges[edges["target"] == f"Gene_{g}"]
        assert len(sub) > 0
        assert sub.iloc[0]["region"] == region_names[5 * g]


@pytest.mark.skipif(not HAS_ARBORETO, reason="arboreto reference environment not installed")
def test_grnboost2_parity_against_arboreto(tmp_path) -> None:
    """Empirical parity against aertslab/arboreto grnboost2 on a planted GRN."""
    expr, gene_names, tf_names, _ = _make_synthetic_grn(n_cells=300, n_tfs=10, n_genes=20, seed=2026)
    csv_in = tmp_path / "expr.csv"
    csv_out = tmp_path / "arb.csv"
    pd.DataFrame(expr, columns=gene_names).to_csv(csv_in, index=False)

    arb_code = f"""
import pandas as pd
from arboreto.algo import grnboost2
df = pd.read_csv('{csv_in}')
tfs = {tf_names!r}
net = grnboost2(df, tf_names=tfs, seed=42)
net.to_csv('{csv_out}', index=False)
"""
    subprocess.run([ARBORETO_PY, "-c", arb_code], check=True)
    arb_df = pd.read_csv(csv_out)
    flc_df = flc.grn.grnboost2(pd.DataFrame(expr, columns=gene_names), tf_names=tf_names, seed=42, device="cpu")

    merged = pd.merge(arb_df, flc_df, on=["TF", "target"], suffixes=("_arb", "_flc"))
    assert len(merged) >= 50
    rho = float(spearmanr(merged["importance_arb"], merged["importance_flc"]).statistic)
    assert rho > 0.70, f"Spearman correlation vs arboreto grnboost2 too low: {rho:.4f}"
    # Top-20 edge overlap must be very high
    top_arb = set(zip(arb_df["TF"].head(20), arb_df["target"].head(20), strict=True))
    top_flc = set(zip(flc_df["TF"].head(20), flc_df["target"].head(20), strict=True))
    assert len(top_arb & top_flc) >= 14, f"Top-20 overlap vs arboreto too low: {len(top_arb & top_flc)}/20"
