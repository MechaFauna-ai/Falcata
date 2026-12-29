"""Tests for Feature 7: sub-byte 1-bit/2-bit/4-bit bins, PLINK .bed/.pgen, and packed bit arrays (CPU & CUDA)."""

import os
import struct
import time
from pathlib import Path

import numpy as np
import pytest

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _write_plink_bed_set(prefix: Path, G: np.ndarray, *, snp_major: bool = True, a1_dosage: bool = False) -> None:
    """Write PLINK 1 .bed/.bim/.fam from float array G with values in {0, 1, 2, NaN}."""
    n, m = G.shape
    # Mapping from dosage to PLINK 2-bit code:
    # a1_dosage=False: 0->00, 1->10, 2->11, NaN->01
    # a1_dosage=True:  2->00, 1->10, 0->11, NaN->01
    codes = np.empty((n, m), dtype=np.uint8)
    is_na = np.isnan(G)
    if a1_dosage:
        codes[G == 2] = 0
        codes[G == 1] = 2
        codes[G == 0] = 3
    else:
        codes[G == 0] = 0
        codes[G == 1] = 2
        codes[G == 2] = 3
    codes[is_na] = 1

    with open(prefix.with_suffix(".bed"), "wb") as f:
        f.write(bytes([0x6C, 0x1B, 0x01 if snp_major else 0x00]))
        if snp_major:
            b_per_snp = (n + 3) // 4
            for v in range(m):
                buf = np.zeros(b_per_snp, dtype=np.uint8)
                for r in range(n):
                    buf[r >> 2] |= codes[r, v] << ((r & 3) << 1)
                f.write(buf.tobytes())
        else:
            b_per_ind = (m + 3) // 4
            for r in range(n):
                buf = np.zeros(b_per_ind, dtype=np.uint8)
                for v in range(m):
                    buf[v >> 2] |= codes[r, v] << ((v & 3) << 1)
                f.write(buf.tobytes())

    with open(prefix.with_suffix(".bim"), "w", encoding="utf-8") as f:
        for v in range(m):
            f.write(f"22\trs{1000 + v}\t0\t{10000 + v * 100}\tA\tG\n")

    with open(prefix.with_suffix(".fam"), "w", encoding="utf-8") as f:
        for r in range(n):
            f.write(f"FAM{r}\tIID{r}\t0\t0\t1\t{float(r % 2) + 1.0}\n")


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _encode_pgen_difflist(n_samples: int, diff_rows: list[int], diff_vals: list[int]) -> bytes:
    L = len(diff_rows)
    out = bytearray(_encode_varint(L))
    if L == 0:
        return bytes(out)
    sid_bytes = 1 if n_samples <= 256 else (2 if n_samples <= 65536 else 4)
    group_ct = (L + 63) // 64
    for g in range(group_ct):
        out.extend(int(diff_rows[g * 64]).to_bytes(sid_bytes, "little"))
    # group byte lengths (group_ct - 1 bytes) — only needed when group_ct > 1
    deltas_per_group = []
    for g in range(group_ct):
        g_start = g * 64
        g_end = min(L, g_start + 64)
        gb = bytearray()
        prev = diff_rows[g_start]
        for idx in range(g_start + 1, g_end):
            gb.extend(_encode_varint(diff_rows[idx] - prev))
            prev = diff_rows[idx]
        deltas_per_group.append(bytes(gb))
    for g in range(group_ct - 1):
        out.append(len(deltas_per_group[g]))
    # packed 2-bit values
    vbytes = bytearray((L + 3) // 4)
    for i, v in enumerate(diff_vals):
        vbytes[i >> 2] |= (v & 3) << ((i & 3) << 1)
    out.extend(vbytes)
    for gb in deltas_per_group:
        out.extend(gb)
    return bytes(out)


def _write_plink_pgen_mode10(prefix: Path, G: np.ndarray) -> None:
    """Write a PLINK 2 mode-0x10 .pgen mixing vtype=0 (2-bit), vtype=1 (1-bit), vtype=2 (LD), vtype=4 (sparse)."""
    n, m = G.shape
    codes = np.where(np.isnan(G), 3, G).astype(np.uint8)

    vtypes = []
    records = []
    prev_ref = None
    for v in range(m):
        col = codes[:, v]
        if v % 4 == 1 and np.all(col <= 1):
            # vtype 1: 1-bit biallelic
            vtypes.append(1)
            buf = np.zeros((n + 7) // 8, dtype=np.uint8)
            for r in range(n):
                if col[r]:
                    buf[r >> 3] |= 1 << (r & 7)
            records.append(buf.tobytes())
            prev_ref = col.copy()
        elif v % 4 == 2 and prev_ref is not None:
            # vtype 2: LD-compressed difflist vs prev_ref
            vtypes.append(2)
            diffs = np.flatnonzero(col != prev_ref)
            records.append(_encode_pgen_difflist(n, diffs.tolist(), col[diffs].tolist()))
        elif v % 4 == 3:
            # vtype 4: sparse difflist with majority genotype 0
            vtypes.append(4)
            diffs = np.flatnonzero(col != 0)
            records.append(_encode_pgen_difflist(n, diffs.tolist(), col[diffs].tolist()))
            prev_ref = col.copy()
        else:
            # vtype 0: raw 2-bit hardcall
            vtypes.append(0)
            buf = np.zeros((n + 3) // 4, dtype=np.uint8)
            for r in range(n):
                buf[r >> 2] |= (col[r] & 3) << ((r & 3) << 1)
            records.append(buf.tobytes())
            prev_ref = col.copy()

    # Header: magic 0x6C 0x1B 0x10, M (u32), N (u32), ctrl=0x06 (8-bit vtype + 2-byte vlen)
    with open(prefix.with_suffix(".pgen"), "wb") as f:
        f.write(bytes([0x6C, 0x1B, 0x10]))
        f.write(struct.pack("<IIB", m, n, 0x06))
        num_blocks = (m + 65535) // 65536
        # block offset table (8 bytes * num_blocks)
        meta_end = 12 + num_blocks * 8 + m + m * 2
        f.write(struct.pack("<Q", meta_end) * num_blocks)
        f.write(bytes(vtypes))
        f.writelines(struct.pack("<H", len(rec)) for rec in records)
        f.writelines(records)


def _train_tree_dump_and_preds(X_or_ds, y, X_te, device: str, min_bits: int | None = None, **extra):
    old = os.environ.get("FALCATA_MIN_DENSE_BIN_BITS")
    try:
        if min_bits is not None:
            os.environ["FALCATA_MIN_DENSE_BIN_BITS"] = str(min_bits)
        params = {
            "objective": "regression",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "max_depth": 4,
            "min_data_in_leaf": 10,
            "enable_bundle": False,
            "device_type": device,
            "deterministic": True,
            "num_threads": 4,
            "verbose": -1,
            "seed": 42,
            **extra,
        }
        if isinstance(X_or_ds, flc.Dataset):
            ds = X_or_ds
        else:
            ds = flc.Dataset(X_or_ds, label=y, params={"enable_bundle": False, "device_type": device})
        bst = flc.train(params, ds, num_boost_round=15)
        preds = bst.predict(X_te, device="cpu")
        return bst.dump_model()["tree_info"], preds, ds
    finally:
        if old is None:
            os.environ.pop("FALCATA_MIN_DENSE_BIN_BITS", None)
        else:
            os.environ["FALCATA_MIN_DENSE_BIN_BITS"] = old


@pytest.mark.parametrize("device", DEVICES)
def test_auto_subbyte_bit_widths_and_mixed_matrix(device: str) -> None:
    """Automatic 1/2/4/8-bit selection works per feature even in a mixed-width dataset."""
    rng = np.random.default_rng(7)
    n = 400
    x1 = rng.integers(0, 2, size=(n, 6)).astype(np.float32)  # 1-bit
    x2 = rng.integers(0, 3, size=(n, 6)).astype(np.float32)  # 2-bit
    x2[rng.random(x2.shape) < 0.05] = np.nan  # 4 bins (0,1,2,NaN) -> still 2-bit!
    x4 = rng.integers(0, 10, size=(n, 4)).astype(np.float32)  # 4-bit
    x8 = rng.normal(size=(n, 4)).astype(np.float32)  # 8-bit
    X = np.hstack([x1, x2, x4, x8]).astype(np.float32)
    y = (2.0 * x1[:, 0] - 1.5 * np.nan_to_num(x2[:, 0]) + 0.5 * x4[:, 0] + x8[:, 0] + 0.2 * rng.normal(size=n)).astype(
        np.float32
    )

    trees_auto, preds_auto, ds_auto = _train_tree_dump_and_preds(X, y, X, device, min_bits=1)
    trees_8bit, preds_8bit, ds_8bit = _train_tree_dump_and_preds(X, y, X, device, min_bits=8)

    bw_auto, bytes_auto = flc.dataset_bit_widths(ds_auto)
    bw_8bit, bytes_8bit = flc.dataset_bit_widths(ds_8bit)
    assert np.all(bw_auto[:6] == 1)
    assert np.all(bw_auto[6:12] == 2)
    assert np.all(bw_auto[12:16] == 4)
    assert np.all(bw_auto[16:20] == 8)
    assert np.all(bw_8bit == 8)
    assert bytes_auto < bytes_8bit * 0.55

    # Bit-identical trees and predictions between mixed 1/2/4/8-bit and pure 8-bit!
    np.testing.assert_array_equal(preds_auto, preds_8bit)
    assert len(trees_auto) == len(trees_8bit)
    for t1, t2 in zip(trees_auto, trees_8bit, strict=True):
        assert t1["tree_structure"] == t2["tree_structure"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [1, 2])
def test_subbyte_bit_identical_to_8bit_and_bagging(device: str, bits: int) -> None:
    """1-bit and 2-bit datasets produce bit-identical trees to 8-bit on CPU & CUDA (with bagging)."""
    rng = np.random.default_rng(100 + bits)
    n, p = 512, 32
    if bits == 1:
        X = (rng.random((n, p)) < 0.25).astype(np.float32)
    else:
        X = rng.integers(0, 3, size=(n, p)).astype(np.float32)
        X[rng.random((n, p)) < 0.04] = np.nan
    y = (
        1.5 * np.nan_to_num(X[:, 0]) - 2.0 * np.nan_to_num(X[:, 1]) + np.nan_to_num(X[:, 2]) + 0.3 * rng.normal(size=n)
    ).astype(np.float32)

    trees_sb, preds_sb, ds_sb = _train_tree_dump_and_preds(
        X, y, X, device, min_bits=bits, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.7
    )
    trees_8, preds_8, ds_8 = _train_tree_dump_and_preds(
        X, y, X, device, min_bits=8, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.7
    )
    bw_sb, bytes_sb = flc.dataset_bit_widths(ds_sb)
    _, bytes_8 = flc.dataset_bit_widths(ds_8)
    assert np.all(bw_sb == bits)
    # Exact memory reduction: 8x for 1-bit, 4x for 2-bit (up to alignment padding).
    assert bytes_sb <= bytes_8 / (8 // bits) + p * 64
    np.testing.assert_array_equal(preds_sb, preds_8)
    for t1, t2 in zip(trees_sb, trees_8, strict=True):
        assert t1["tree_structure"] == t2["tree_structure"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("row_major", [True, False])
@pytest.mark.parametrize("bitorder", ["big", "little"])
def test_dataset_from_packed_bits_1bit_zero_expansion(device: str, row_major: bool, bitorder: str) -> None:
    """dataset_from_packed_bits matches expanded float32 trees bit-identically with 0.125 B/val."""
    rng = np.random.default_rng(2026)
    n, p = 333, 25
    X_u8 = (rng.random((n, p)) < 0.3).astype(np.uint8)
    X_f32 = X_u8.astype(np.float32)
    y = (2.0 * X_f32[:, 0] - 1.5 * X_f32[:, 3] + X_f32[:, 7] + 0.2 * rng.normal(size=n)).astype(np.float32)

    if row_major:
        packed = np.packbits(X_u8, axis=1, bitorder=bitorder)
    else:
        packed = np.ascontiguousarray(np.packbits(X_u8, axis=0, bitorder=bitorder).T)

    ds_packed = flc.dataset_from_packed_bits(
        packed,
        n_rows=n,
        n_cols=p,
        bits_per_value=1,
        row_major=row_major,
        bitorder=bitorder,
        label=y,
        params={"device_type": device},
    )
    bw, host_bytes = flc.dataset_bit_widths(ds_packed)
    assert np.all(bw == 1)
    assert host_bytes <= p * (((n + 7) // 8) + 64)

    trees_p, preds_p, _ = _train_tree_dump_and_preds(ds_packed, y, X_f32, device)
    trees_r, preds_r, _ = _train_tree_dump_and_preds(X_f32, y, X_f32, device, min_bits=8)
    np.testing.assert_array_equal(preds_p, preds_r)
    for t1, t2 in zip(trees_p, trees_r, strict=True):
        assert t1["tree_structure"] == t2["tree_structure"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("snp_major", [True, False])
def test_read_plink_bed_zero_expansion_parity(tmp_path: Path, device: str, snp_major: bool) -> None:
    """PLINK 1 .bed/.bim/.fam reader reproduces expanded float32 trees bit-identically at 0.25 B/val."""
    rng = np.random.default_rng(55)
    n, m = 311, 40
    G = rng.choice([0.0, 1.0, 2.0], size=(n, m), p=[0.5, 0.35, 0.15]).astype(np.float32)
    G[rng.random((n, m)) < 0.04] = np.nan
    y = (
        1.8 * np.nan_to_num(G[:, 0])
        - 1.4 * np.nan_to_num(G[:, 5])
        + 0.9 * np.nan_to_num(G[:, 12])
        + 0.3 * rng.normal(size=n)
    ).astype(np.float32)

    prefix = tmp_path / "toy_geno"
    _write_plink_bed_set(prefix, G, snp_major=snp_major, a1_dosage=False)

    ds_bed = flc.read_plink_bed(prefix, label=y, params={"device_type": device})
    bw, host_bytes = flc.dataset_bit_widths(ds_bed)
    assert np.all((bw == 1) | (bw == 2))
    assert host_bytes <= m * (((n + 3) // 4) + 64)
    assert ds_bed.get_feature_name()[0] == "rs1000"

    trees_bed, preds_bed, _ = _train_tree_dump_and_preds(ds_bed, y, G, device)
    trees_ref, preds_ref, _ = _train_tree_dump_and_preds(G, y, G, device, min_bits=8)
    np.testing.assert_array_equal(preds_bed, preds_ref)
    for t1, t2 in zip(trees_bed, trees_ref, strict=True):
        assert t1["tree_structure"] == t2["tree_structure"]


@pytest.mark.parametrize("device", DEVICES)
def test_read_plink_pgen_mode10_zero_expansion_parity(tmp_path: Path, device: str) -> None:
    """PLINK 2 .pgen mode-0x10 reader (2-bit, 1-bit, LD, sparse difflist) matches expanded float32 bit-identically."""
    rng = np.random.default_rng(88)
    n, m = 290, 36
    G = rng.choice([0.0, 1.0, 2.0], size=(n, m), p=[0.6, 0.3, 0.1]).astype(np.float32)
    # Make v % 4 == 1 strictly binary {0, 1} so vtype=1 (1-bit) is exercised.
    for v in range(1, m, 4):
        G[:, v] = (rng.random(n) < 0.25).astype(np.float32)
    # Add missing values to 2-bit / LD / sparse variants.
    for v in range(0, m, 4):
        G[rng.random(n) < 0.05, v] = np.nan
    y = (
        2.0 * np.nan_to_num(G[:, 0]) + 1.5 * G[:, 1] - 1.2 * np.nan_to_num(G[:, 2]) + 0.25 * rng.normal(size=n)
    ).astype(np.float32)

    prefix = tmp_path / "toy_pgen"
    _write_plink_pgen_mode10(prefix, G)

    ds_pgen = flc.read_plink_pgen(prefix, label=y, params={"device_type": device})
    bw, _ = flc.dataset_bit_widths(ds_pgen)
    assert np.all(bw[1::4] == 1)
    assert np.all(bw[0::4] == 2)

    trees_pg, preds_pg, _ = _train_tree_dump_and_preds(ds_pgen, y, G, device)
    trees_ref, preds_ref, _ = _train_tree_dump_and_preds(G, y, G, device, min_bits=8)
    np.testing.assert_array_equal(preds_pg, preds_ref)
    for t1, t2 in zip(trees_pg, trees_ref, strict=True):
        assert t1["tree_structure"] == t2["tree_structure"]


def test_read_plink_pgen_damaged_headers_and_varints_reject_fast(tmp_path: Path) -> None:
    """Damaged 12-byte .pgen headers and malformed difflist varints fail fast without huge allocations (#1511)."""
    # 1. All three reproducer headers from issue #1511 must fail immediately (< 0.5 s) without allocating GiBs.
    for idx, (variants, samples) in enumerate(((2**31 - 1, 100), (100, 2**31 - 1), (2**30, 2**30))):
        prefix = tmp_path / f"damaged_hdr_{idx}"
        prefix.with_suffix(".pgen").write_bytes(
            bytes([0x6C, 0x1B, 0x10]) + struct.pack("<IIB", variants, samples, 0x06)
        )
        t0 = time.perf_counter()
        with pytest.raises(flc.basic.FalcataError, match="truncated mode-0x10"):
            flc.read_plink_pgen(prefix, label=np.zeros(100), params={"verbose": -1})
        assert time.perf_counter() - t0 < 0.5

    # 2. Mode 0x03 truncated 11-byte file with huge header counts.
    prefix_03 = tmp_path / "damaged_mode03"
    prefix_03.with_suffix(".pgen").write_bytes(bytes([0x6C, 0x1B, 0x03]) + struct.pack("<II", 2**31 - 1, 100))
    t0 = time.perf_counter()
    with pytest.raises(flc.basic.FalcataError, match="truncated mode-0x03"):
        flc.read_plink_pgen(prefix_03, label=np.zeros(100), params={"verbose": -1})
    assert time.perf_counter() - t0 < 0.5

    # 3. Malformed difflist varint with >5 continuation bytes (would shift uint32 by >=32).
    bad_rec = bytes([0x80, 0x80, 0x80, 0x80, 0x80, 0x00])
    prefix_vi = tmp_path / "damaged_varint"
    prefix_vi.with_suffix(".pgen").write_bytes(
        bytes([0x6C, 0x1B, 0x10])
        + struct.pack("<IIB", 1, 32, 0x06)
        + struct.pack("<Q", 23)
        + bytes([4])
        + struct.pack("<H", len(bad_rec))
        + bad_rec
    )
    with pytest.raises(flc.basic.FalcataError, match="malformed varint"):
        flc.read_plink_pgen(prefix_vi, label=np.zeros(32), params={"verbose": -1})

    # 4. Tiny 24-byte file with N=2^31-1, vt=4, and truncated varint must fail fast without allocating 512 MiB.
    prefix_huge_n = tmp_path / "damaged_huge_n_difflist"
    prefix_huge_n.with_suffix(".pgen").write_bytes(
        bytes([0x6C, 0x1B, 0x10])
        + struct.pack("<IIB", 1, 2**31 - 1, 0x06)
        + struct.pack("<Q", 23)
        + bytes([4])
        + struct.pack("<H", 1)
        + bytes([0x80])
    )
    t0 = time.perf_counter()
    with pytest.raises(flc.basic.FalcataError, match="truncated varint"):
        flc.read_plink_pgen(prefix_huge_n, params={"verbose": -1})
    assert time.perf_counter() - t0 < 0.5

    # 5. Individual-major truncated .bed file with huge dimensions.
    prefix_bed = tmp_path / "damaged_bed"
    prefix_bed.with_suffix(".bed").write_bytes(bytes([0x6C, 0x1B, 0x00]))
    with pytest.raises(flc.basic.FalcataError, match="truncated individual-major bed"):
        flc.read_plink_bed(prefix_bed, n_samples=1_000_000, n_variants=1_000_000, params={"verbose": -1})


def test_ordinary_datasets_keep_4bit_storage(monkeypatch) -> None:
    """Only packed input is stored in 1 or 2 bits by default."""
    monkeypatch.delenv("FALCATA_MIN_DENSE_BIN_BITS", raising=False)
    rng = np.random.default_rng(3)
    X = np.hstack([rng.integers(0, 2, size=(200, 3)), rng.integers(0, 4, size=(200, 3))]).astype(np.float32)
    ds = flc.Dataset(X, label=X[:, 0], params={"enable_bundle": False, "verbose": -1}).construct()
    bit_widths, _ = flc.dataset_bit_widths(ds)
    assert np.all(bit_widths == 4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [1, 2])
def test_packed_dataset_subset_and_binary_file(tmp_path: Path, device: str, bits: int, monkeypatch) -> None:
    """Subsets of a packed dataset stay packed; a saved one loads as an ordinary dataset with the same bins."""
    monkeypatch.delenv("FALCATA_MIN_DENSE_BIN_BITS", raising=False)
    rng = np.random.default_rng(11 + bits)
    n, p = 301, 12  # an odd row count leaves the last byte partly filled
    X = rng.integers(0, 1 << bits, size=(n, p)).astype(np.uint8)
    if bits == 1:
        packed = np.packbits(X, axis=1, bitorder="little")
    else:
        packed = np.zeros((n, (p + 3) // 4), dtype=np.uint8)
        for c in range(p):
            packed[:, c >> 2] |= X[:, c] << ((c & 3) << 1)
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    params = {"objective": "regression", "num_leaves": 7, "device_type": device, "num_threads": 2, "verbose": -1}

    def packed_dataset() -> flc.Dataset:
        return flc.dataset_from_packed_bits(
            packed, n_rows=n, n_cols=p, bits_per_value=bits, row_major=True, bitorder="little", label=y, params=params
        )

    full = flc.train(params, packed_dataset(), num_boost_round=5)
    path = tmp_path / "packed.bin"
    packed_dataset().save_binary(path)
    loaded = flc.Dataset(path, params=params).construct()
    assert np.all(flc.dataset_bit_widths(loaded)[0] == 4)
    from_file = flc.train(params, loaded, num_boost_round=5)
    np.testing.assert_array_equal(from_file.predict(X, device="cpu"), full.predict(X, device="cpu"))

    rows = np.arange(0, n, 2)
    subset = packed_dataset().subset(rows, params=params).construct()
    assert np.all(flc.dataset_bit_widths(subset)[0] == bits)
    on_subset = flc.train(params, subset, num_boost_round=5)
    loaded_subset = flc.Dataset(path, params=params).subset(rows, params=params)
    on_loaded_subset = flc.train(params, loaded_subset, num_boost_round=5)
    np.testing.assert_array_equal(on_subset.predict(X, device="cpu"), on_loaded_subset.predict(X, device="cpu"))


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA-only determinism regression")
def test_cuda_subbyte_per_leaf_nonquant_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-leaf subbyte histogram path with deterministic=True and quant_mode=none is bit-identical."""
    monkeypatch.setenv("FALCATA_MIN_DENSE_BIN_BITS", "1")
    rng = np.random.default_rng(12345)
    n = 60000
    x1 = (rng.random((n, 6)) < 0.3).astype(np.float32)
    x2 = rng.integers(0, 4, size=(n, 5)).astype(np.float32)
    x4 = rng.integers(0, 12, size=(n, 5)).astype(np.float32)
    X = np.hstack([x1, x2, x4]).astype(np.float32)
    y = (2.0 * x1[:, 0] - 1.5 * x2[:, 0] + 0.5 * x4[:, 0] + rng.normal(0, 0.5, size=n)).astype(np.float32)
    w = (10.0 ** rng.uniform(-3.0, 5.0, size=n)).astype(np.float32)
    params = {
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,hybrid:off",
        "objective": "regression",
        "deterministic": True,
        "enable_bundle": False,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    models = set()
    last_bst = None
    for _ in range(5):
        dtr = flc.Dataset(X, label=y, weight=w, params={"device_type": "cuda", "enable_bundle": False})
        last_bst = flc.train(params, dtr, num_boost_round=25)
        models.add(last_bst.model_to_string())
    assert len(models) == 1, f"Expected 1 distinct model across 5 runs, got {len(models)}"
    preds = last_bst.predict(X)
    assert float(np.mean((preds - y) ** 2)) < 0.5 * float(np.var(y))
    # Also verify bit-identity under the 64 KiB shared-memory fallback hook.
    monkeypatch.setenv("FALCATA_TEST_FORCE_NONQUANT_64K", "1")
    models_64k = set()
    for _ in range(3):
        dtr = flc.Dataset(X, label=y, weight=w, params={"device_type": "cuda", "enable_bundle": False})
        bst = flc.train(params, dtr, num_boost_round=15)
        models_64k.add(bst.model_to_string())
    assert len(models_64k) == 1, f"Expected 1 distinct model under 64K fallback, got {len(models_64k)}"
