"""Tests for parallel binary dataset loading (LoadFromBinFile and LoadFromSerializedReference).

Verifies 100% bit-for-bit identical re-saved .bin bytes and trained models
between serial (num_threads=1) and parallel (num_threads=8) loading across
4-bit, 8-bit, 16-bit, sparse, multi-val EFB (inner FeatureGroup parallelism),
categorical, weighted/query/init_score, linear_tree (raw data), large (>16 MB)
binary files, and serialized references, as well as clean error propagation on
corrupt/truncated inputs.
"""

import ctypes
import hashlib
import struct
import subprocess
import sys
import textwrap

import numpy as np
from scipy import sparse

import falcata as flc
from falcata.basic import _LIB, _c_str, _safe_call


def _md5_file(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def _load_resave_and_train(bin_path, tmp_path, tag, load_params, train_params, num_threads):
    lp = dict(load_params)
    lp.update({"device_type": "cpu", "verbose": -1, "num_threads": num_threads})
    ds = flc.Dataset(str(bin_path), params=lp).construct()
    resave = tmp_path / f"resave_{tag}_t{num_threads}.bin"
    if resave.exists():
        resave.unlink()
    ds.save_binary(str(resave))
    bin_md5 = _md5_file(resave)
    resave.unlink()

    tp = dict(train_params)
    tp.update(
        {
            "device_type": "cpu",
            "verbose": -1,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": 4,
            "num_leaves": 15,
            "learning_rate": 0.1,
        }
    )
    bst = flc.train(tp, ds, num_boost_round=3)
    model_str = bst.model_to_string()
    model_md5 = hashlib.md5(model_str.encode("utf-8")).hexdigest()
    return bin_md5, model_md5


def _assert_serial_parallel_parity(bin_path, tmp_path, tag, load_params, train_params):
    md5_bin_1, md5_model_1 = _load_resave_and_train(bin_path, tmp_path, tag, load_params, train_params, num_threads=1)
    md5_bin_8, md5_model_8 = _load_resave_and_train(bin_path, tmp_path, tag, load_params, train_params, num_threads=8)
    assert md5_bin_1 == md5_bin_8, f"{tag}: re-saved .bin MD5 mismatch between 1 and 8 threads"
    assert md5_model_1 == md5_model_8, f"{tag}: trained model MD5 mismatch between 1 and 8 threads"


def test_parallel_bin_load_dense_4bit(tmp_path):
    rng = np.random.default_rng(101)
    rows, cols = 20_000, 40  # ~400 KB packed 4-bit (> 256 KB parallel threshold)
    x = rng.integers(0, 15, size=(rows, cols), dtype=np.uint8).astype(np.float32)
    y = rng.standard_normal(rows).astype(np.float32)
    bin_path = tmp_path / "dense4.bin"
    flc.Dataset(
        x, label=y, params={"device_type": "cpu", "verbose": -1, "max_bin": 15, "enable_bundle": False}
    ).save_binary(str(bin_path))
    _assert_serial_parallel_parity(
        bin_path, tmp_path, "dense4", {"max_bin": 15}, {"objective": "regression", "max_bin": 15}
    )


def test_parallel_bin_load_dense_8bit_large(tmp_path):
    rng = np.random.default_rng(102)
    # 70,000 x 300 = ~21 MB (> 16 MB chunk threshold on fallback, > 256 KB on pread path)
    rows, cols = 70_000, 300
    x = rng.integers(0, 255, size=(rows, cols), dtype=np.uint8).astype(np.float32)
    y = rng.standard_normal(rows).astype(np.float32)
    bin_path = tmp_path / "dense8_large.bin"
    flc.Dataset(
        x, label=y, params={"device_type": "cpu", "verbose": -1, "max_bin": 255, "enable_bundle": False}
    ).save_binary(str(bin_path))
    assert bin_path.stat().st_size > 16 * 1024 * 1024
    _assert_serial_parallel_parity(
        bin_path, tmp_path, "dense8_large", {"max_bin": 255}, {"objective": "regression", "max_bin": 255}
    )


def test_parallel_bin_load_dense_16bit(tmp_path):
    rng = np.random.default_rng(103)
    rows, cols = 10_000, 32  # 10k * 32 * 2 bytes = ~640 KB (> 256 KB parallel threshold)
    x = rng.integers(0, 510, size=(rows, cols), dtype=np.int32).astype(np.float32)
    y = rng.standard_normal(rows).astype(np.float32)
    bin_path = tmp_path / "dense16.bin"
    flc.Dataset(
        x, label=y, params={"device_type": "cpu", "verbose": -1, "max_bin": 512, "enable_bundle": False}
    ).save_binary(str(bin_path))
    _assert_serial_parallel_parity(
        bin_path, tmp_path, "dense16", {"max_bin": 512}, {"objective": "regression", "max_bin": 512}
    )


def test_parallel_bin_load_sparse_and_multival_efb(tmp_path):
    rng = np.random.default_rng(104)
    rows, cols = 40_000, 120
    nnz_per_col = int(rows * 0.05)  # 95% sparse -> genuine SparseBin inside multi-val group
    stride = rows // nnz_per_col
    base = np.arange(nnz_per_col, dtype=np.int32) * stride
    jitter = rng.integers(0, stride, size=(cols, nnz_per_col), dtype=np.int32)
    indices = (base[None, :] + jitter).ravel()
    indptr = np.arange(cols + 1, dtype=np.int64) * nnz_per_col
    data = rng.uniform(1.0, 50.0, size=cols * nnz_per_col).astype(np.float32)
    csc = sparse.csc_matrix((data, indices, indptr), shape=(rows, cols))
    y = rng.standard_normal(rows).astype(np.float32)

    bin_path = tmp_path / "sparse95.bin"
    flc.Dataset(
        csc, label=y, params={"device_type": "cpu", "verbose": -1, "max_bin": 255, "enable_bundle": True}
    ).save_binary(str(bin_path))
    # Verify this layout actually packs all sparse features into 1 multi-value group
    # (so it explicitly exercises FeatureGroup's inner sub-feature parallel loader).
    blob = bin_path.read_bytes()
    header_off = 48  # 40-byte aligned token + 8-byte header size
    num_total_features = struct.unpack_from("<i", blob, header_off + 16)[0]
    per_feat = ((4 * num_total_features + 7) // 8) * 8
    num_groups = struct.unpack_from("<i", blob, header_off + 80 + per_feat)[0]
    assert num_groups == 1, f"expected 1 multi-value sparse group, got {num_groups}"
    assert bin_path.stat().st_size > 256 * 1024
    _assert_serial_parallel_parity(
        bin_path, tmp_path, "sparse95", {"max_bin": 255}, {"objective": "regression", "max_bin": 255}
    )

    # Also verify corrupt bin data inside the single multi-value sparse group fails cleanly under num_threads=8.
    corrupt_sparse = bytearray(blob)
    corrupt_sparse[-64:] = b"\xff" * 64
    bad_path = tmp_path / "sparse95_corrupt.bin"
    bad_path.write_bytes(bytes(corrupt_sparse))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _CORRUPT_CHILD.replace('"max_bin": 63', '"max_bin": 255'),
            str(bad_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    bad_path.unlink()
    assert proc.returncode == 0, f"corrupt sparse child died with {proc.returncode}: {proc.stderr[-1500:]}"
    assert "REFUSED" in proc.stdout, f"corrupt sparse expected REFUSED, got {proc.stdout}"


def test_parallel_bin_load_categorical_weights_queries_init_score(tmp_path):
    rng = np.random.default_rng(105)
    rows, cols = 12_000, 40
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    cat_cols = [0, 5, 10, 15, 20]
    for c in cat_cols:
        x[:, c] = rng.integers(0, 12, size=rows)
    y = rng.integers(0, 5, size=rows).astype(np.float32)
    weights = rng.uniform(0.5, 2.0, size=rows).astype(np.float32)
    init_score = rng.uniform(-0.5, 0.5, size=rows).astype(np.float64)
    groups = np.full(rows // 20, 20, dtype=np.int32)

    bin_path = tmp_path / "rank_cat.bin"
    ds = flc.Dataset(
        x,
        label=y,
        weight=weights,
        init_score=init_score,
        group=groups,
        categorical_feature=cat_cols,
        params={"device_type": "cpu", "verbose": -1, "max_bin": 255},
    )
    ds.save_binary(str(bin_path))
    # Also write .bin.init sidecar so init_score reloads on binary load
    (tmp_path / "rank_cat.bin.init").write_text("\n".join(f"{v:.17g}" for v in init_score) + "\n")

    _assert_serial_parallel_parity(
        bin_path, tmp_path, "rank_cat", {"max_bin": 255}, {"objective": "lambdarank", "max_bin": 255}
    )


def test_parallel_bin_load_linear_tree_raw_data(tmp_path):
    rng = np.random.default_rng(106)
    rows, cols = 12_000, 32
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    y = rng.standard_normal(rows).astype(np.float32)
    bin_path = tmp_path / "linear_raw.bin"
    flc.Dataset(
        x,
        label=y,
        params={"device_type": "cpu", "verbose": -1, "max_bin": 255, "linear_tree": True, "enable_bundle": False},
    ).save_binary(str(bin_path))
    _assert_serial_parallel_parity(
        bin_path,
        tmp_path,
        "linear_raw",
        {"max_bin": 255, "linear_tree": True},
        {"objective": "regression", "max_bin": 255, "linear_tree": True},
    )


def test_parallel_serialized_reference_parity(tmp_path):
    rng = np.random.default_rng(107)
    rows, cols = 8_000, 32  # 256,000 cells -> exercises parallel LoadFromSerializedReference
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    x[:, 0] = rng.integers(0, 6, size=rows)
    y = rng.standard_normal(rows).astype(np.float32)
    src = flc.Dataset(
        x,
        label=y,
        categorical_feature=[0],
        params={"device_type": "cpu", "verbose": -1, "max_bin": 255, "enable_bundle": False},
    ).construct()

    buf_handle = ctypes.c_void_p()
    buf_len = ctypes.c_int32()
    _safe_call(_LIB.FLC_DatasetSerializeReferenceToBinary(src._handle, ctypes.byref(buf_handle), ctypes.byref(buf_len)))
    raw = bytearray(buf_len.value)
    byte_val = ctypes.c_uint8()
    for i in range(buf_len.value):
        _safe_call(_LIB.FLC_ByteBufferGetAt(buf_handle, i, ctypes.byref(byte_val)))
        raw[i] = byte_val.value
    _safe_call(_LIB.FLC_ByteBufferFree(buf_handle))

    c_buf = (ctypes.c_char * len(raw)).from_buffer(raw)
    md5s = []
    for nt in (1, 8):
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_DatasetCreateFromSerializedReference(
                c_buf,
                ctypes.c_int32(len(raw)),
                ctypes.c_int32(rows),
                ctypes.c_int32(0),
                _c_str(f"device_type=cpu verbose=-1 max_bin=255 num_threads={nt}"),
                ctypes.byref(out_handle),
            )
        )
        _safe_call(_LIB.FLC_DatasetSetWaitForManualFinish(out_handle, ctypes.c_int(1)))
        _safe_call(_LIB.FLC_DatasetMarkFinished(out_handle))
        p = tmp_path / f"ref_t{nt}.bin"
        if p.exists():
            p.unlink()
        _safe_call(_LIB.FLC_DatasetSaveBinary(out_handle, _c_str(str(p))))
        md5s.append(_md5_file(p))
        p.unlink()
        _safe_call(_LIB.FLC_DatasetFree(out_handle))
    assert md5s[0] == md5s[1]


_CORRUPT_CHILD = textwrap.dedent(
    """
    import sys
    import falcata as flc

    try:
        ds = flc.Dataset(
            sys.argv[1],
            params={"device_type": "cpu", "verbose": -1, "max_bin": 63, "num_threads": 8},
        ).construct()
        flc.train({"device_type": "cpu", "verbose": -1, "max_bin": 63, "num_threads": 4}, ds, num_boost_round=1)
    except flc.basic.FalcataError as err:
        print("REFUSED", err)
        sys.exit(0)
    print("LOADED")
    """
)


def test_parallel_bin_load_corrupt_and_truncated_large(tmp_path):
    rng = np.random.default_rng(108)
    # 70,000 x 300 (~21 MB) so corruption/truncation exercises the parallel loader on wide multi-MB inputs
    rows, cols = 70_000, 300
    x = rng.integers(0, 60, size=(rows, cols), dtype=np.uint8).astype(np.float32)
    y = rng.standard_normal(rows).astype(np.float32)
    src_path = tmp_path / "valid_mc.bin"
    flc.Dataset(
        x, label=y, params={"device_type": "cpu", "verbose": -1, "max_bin": 63, "enable_bundle": False}
    ).save_binary(str(src_path))
    blob = src_path.read_bytes()
    assert len(blob) > 16 * 1024 * 1024

    cases = []
    # 1. Corrupt bin values in the last chunk (> 16 MB offset)
    c1 = bytearray(blob)
    c1[-128:] = b"\xff" * 128
    cases.append(("corrupt_tail_chunk", bytes(c1)))

    # 2. Corrupt bin values in both first chunk and second chunk simultaneously
    c2 = bytearray(blob)
    c2[2 * 1024 * 1024 : 2 * 1024 * 1024 + 64] = b"\xff" * 64
    c2[-64:] = b"\xff" * 64
    cases.append(("corrupt_two_chunks", bytes(c2)))

    # 3. Truncated mid-second-chunk (~18 MB)
    cases.append(("truncated_second_chunk", blob[: 18 * 1024 * 1024]))

    # 4. Truncated mid-first-chunk (~4 MB)
    cases.append(("truncated_first_chunk", blob[: 4 * 1024 * 1024]))

    for label, payload in cases:
        p = tmp_path / f"{label}.bin"
        p.write_bytes(payload)
        proc = subprocess.run(
            [sys.executable, "-c", _CORRUPT_CHILD, str(p)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        p.unlink()
        assert proc.returncode == 0, f"{label}: child died with {proc.returncode}: {proc.stderr[-1500:]}"
        assert "REFUSED" in proc.stdout, f"{label}: expected REFUSED, got {proc.stdout}"
