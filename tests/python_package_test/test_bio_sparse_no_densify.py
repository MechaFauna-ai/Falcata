# coding: utf-8
"""Tests for Feature 6: Sparse input without densifying (CSR/CSC/sparray/AnnData, CPU & CUDA)."""

import os

import numpy as np
import pytest
from scipy import sparse

import falcata as flc

try:
    import anndata as ad

    HAS_ANNDATA = True
except ImportError:
    HAS_ANNDATA = False


HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


class _NoDensifyCSR(sparse.csr_matrix):
    """CSR subclass that raises AssertionError if anything tries to densify it."""

    def toarray(self, *args, **kwargs):
        raise AssertionError("Densification via .toarray() is forbidden on sparse input!")

    def todense(self, *args, **kwargs):
        raise AssertionError("Densification via .todense() is forbidden on sparse input!")

    def __array__(self, *args, **kwargs):
        raise AssertionError("Densification via np.asarray() is forbidden on sparse input!")


class _NoDensifyCSC(sparse.csc_matrix):
    """CSC subclass that raises AssertionError if anything tries to densify it."""

    def toarray(self, *args, **kwargs):
        raise AssertionError("Densification via .toarray() is forbidden on sparse input!")

    def todense(self, *args, **kwargs):
        raise AssertionError("Densification via .todense() is forbidden on sparse input!")

    def __array__(self, *args, **kwargs):
        raise AssertionError("Densification via np.asarray() is forbidden on sparse input!")


def _make_sparse_counts(n: int = 1200, p: int = 80, density: float = 0.06, seed: int = 42):
    rng = np.random.default_rng(seed)
    X_csr = sparse.random(n, p, density=density, format="csr", random_state=seed, dtype=np.float32)
    # Positive single-cell-like counts (log1p-transformed).
    X_csr.data = np.log1p(rng.poisson(lam=4.0, size=X_csr.nnz) + 1.0).astype(np.float32)
    X_dense = X_csr.toarray()
    w = np.zeros(p, dtype=np.float32)
    w[:10] = rng.normal(scale=1.5, size=10)
    y = (X_dense @ w + rng.normal(scale=0.3, size=n)).astype(np.float32)
    return X_csr, X_dense, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("enable_bundle", [True, False])
def test_sparse_csr_csc_sparray_identical_to_dense_and_no_densify(device, enable_bundle):
    """CSR, CSC, csr_array, csc_array must match dense exactly and never trigger densification."""
    X_csr, X_dense, y = _make_sparse_counts(n=1000, p=60, density=0.05, seed=101)
    X_csc = X_csr.tocsc()
    X_csr_nodense = _NoDensifyCSR(X_csr)
    X_csc_nodense = _NoDensifyCSC(X_csc)

    params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "enable_bundle": enable_bundle,
        "device_type": device,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
        "seed": 42,
    }
    if device == "cuda":
        params.update({"gpu_use_dp": True, "quant_mode": "none", "use_quantized_grad": False})

    def _fit_pred(mat):
        d = flc.Dataset(mat, label=y, params=params)
        bst = flc.train(params, d, num_boost_round=15)
        return bst.predict(mat, device="cpu"), bst.dump_model()["tree_info"]

    pred_dense, _ = _fit_pred(X_dense)
    pred_csr, _ = _fit_pred(X_csr_nodense)
    pred_csc, _ = _fit_pred(X_csc_nodense)

    np.testing.assert_allclose(pred_csr, pred_dense, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_csc, pred_dense, rtol=1e-12, atol=1e-12)

    # Also verify scipy.sparse.csr_array and csc_array (newer sparray API).
    if hasattr(sparse, "csr_array"):
        pred_csra, _ = _fit_pred(sparse.csr_array(X_csr))
        pred_csca, _ = _fit_pred(sparse.csc_array(X_csc))
        np.testing.assert_allclose(pred_csra, pred_dense, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pred_csca, pred_dense, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_stored_zero_equals_absent_zero_never_missing(device):
    """Explicit stored zeros and absent sparse entries must both behave identically as numeric 0.0."""
    X_csr, X_dense, y = _make_sparse_counts(n=800, p=40, density=0.08, seed=7)
    # Inject explicit stored 0.0 entries into the CSR matrix (without calling eliminate_zeros).
    rng = np.random.default_rng(7)
    extra_r = rng.integers(0, 800, size=1500)
    extra_c = rng.integers(0, 40, size=1500)
    # Build CSR explicitly retaining zero entries alongside existing non-zeros.
    coo = X_csr.tocoo()
    mask_zero = X_dense[extra_r, extra_c] == 0.0
    r_all = np.concatenate([coo.row, extra_r[mask_zero]])
    c_all = np.concatenate([coo.col, extra_c[mask_zero]])
    v_all = np.concatenate([coo.data, np.zeros(int(mask_zero.sum()), dtype=np.float32)])
    X_explicit_zero = sparse.csr_matrix((v_all, (r_all, c_all)), shape=X_csr.shape)
    X_explicit_zero.sum_duplicates()
    assert X_explicit_zero.nnz > X_csr.nnz

    params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "enable_bundle": False,
        "device_type": device,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
        "seed": 42,
    }
    if device == "cuda":
        params.update({"gpu_use_dp": True, "quant_mode": "none", "use_quantized_grad": False})

    b1 = flc.train(params, flc.Dataset(X_csr, label=y, params=params), num_boost_round=12)
    b2 = flc.train(params, flc.Dataset(X_explicit_zero, label=y, params=params), num_boost_round=12)
    p1 = b1.predict(X_csr, device="cpu")
    p2 = b2.predict(X_explicit_zero, device="cpu")
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not HAS_ANNDATA, reason="anndata not installed")
@pytest.mark.parametrize("device", DEVICES)
def test_anndata_x_and_layers_without_densifying(device):
    """AnnData .X and .layers[...] must train and predict identically to CSR without densifying."""
    X_csr, X_dense, y = _make_sparse_counts(n=900, p=50, density=0.05, seed=55)
    gene_names = [f"GENE_{i:04d}" for i in range(50)]
    adata = ad.AnnData(X=X_csr.copy())
    adata.var_names = gene_names
    adata.layers["logcounts"] = (X_csr * 2.0).tocsr()

    params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "enable_bundle": False,
        "device_type": device,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
        "seed": 42,
    }
    if device == "cuda":
        params.update({"gpu_use_dp": True, "quant_mode": "none", "use_quantized_grad": False})

    bst_ad = flc.train(params, flc.Dataset(adata, label=y, params=params), num_boost_round=12)
    bst_csr = flc.train(params, flc.Dataset(X_csr, label=y, params=params), num_boost_round=12)

    assert bst_ad.feature_name() == gene_names
    np.testing.assert_allclose(
        bst_ad.predict(adata, device="cpu"),
        bst_csr.predict(X_csr, device="cpu"),
        rtol=0.0,
        atol=0.0,
    )

    # Layer path
    bst_layer = flc.train(params, flc.Dataset(adata, label=y, layer="logcounts", params=params), num_boost_round=12)
    bst_csr2 = flc.train(params, flc.Dataset(adata.layers["logcounts"], label=y, params=params), num_boost_round=12)
    np.testing.assert_allclose(
        bst_layer.predict(adata, layer="logcounts", device="cpu"),
        bst_csr2.predict(adata.layers["logcounts"], device="cpu"),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_compressed_sparse_columns_exact_cpu_parity_and_subset():
    """Unbundled sparse columns on CUDA (compressed format) must match CPU exactly and support CV/subsets."""
    X_csr, _, y = _make_sparse_counts(n=1500, p=80, density=0.03, seed=2026)

    cpu_params = {
        "objective": "regression",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "enable_bundle": False,
        "device_type": "cpu",
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
        "seed": 42,
    }
    gpu_params = dict(
        cpu_params,
        device_type="cuda",
        gpu_use_dp=True,
        quant_mode="none",
        use_quantized_grad=False,
        cuda_compressed_sparse_columns=True,
    )

    d_cpu = flc.Dataset(X_csr, label=y, params=cpu_params)
    d_gpu = flc.Dataset(X_csr, label=y, params=gpu_params)
    b_cpu = flc.train(cpu_params, d_cpu, num_boost_round=20)
    b_gpu = flc.train(gpu_params, d_gpu, num_boost_round=20)

    np.testing.assert_allclose(
        b_cpu.predict(X_csr, device="cpu"),
        b_gpu.predict(X_csr, device="cpu"),
        rtol=1e-10,
        atol=1e-10,
    )

    # The option changes only how the columns are stored, not the model.
    dense_params = dict(gpu_params, cuda_compressed_sparse_columns=False)
    b_dense = flc.train(dense_params, flc.Dataset(X_csr, label=y, params=dense_params), num_boost_round=20)
    np.testing.assert_array_equal(b_dense.predict(X_csr, device="cpu"), b_gpu.predict(X_csr, device="cpu"))

    # Also test Dataset.subset() + validation set (exercises OOB/validation CUDA tree scoring on sparse cols).
    sub_tr = d_gpu.subset(np.arange(0, 1000))
    sub_va = d_gpu.subset(np.arange(1000, 1500))
    b_sub = flc.train(
        gpu_params,
        sub_tr,
        num_boost_round=10,
        valid_sets=[sub_va],
    )
    preds_va = b_sub.predict(X_csr[1000:], device="cpu")
    assert preds_va.shape == (500,)
    assert np.all(np.isfinite(preds_va))
