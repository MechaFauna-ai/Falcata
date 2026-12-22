"""Security & malformed-artifact deserialization regression tests (#982, #983, #984, #985)."""

import struct
import zlib

import numpy as np
import pytest

import falcata as flc


def _write_varuint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _read_varuint(buf: bytes, pos: int):
    v = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        v |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return v, pos
        shift += 7


def _rewrite_fenc_metadata(
    payload: bytes, *, obj_override=None, num_class=None, num_tpi=None, drop_fnames=False
) -> bytes:
    assert payload[:4] == b"FENC"
    pos = 8  # magic + version
    raw_sz, pos = _read_varuint(payload, pos)
    z_sz, pos = _read_varuint(payload, pos)
    meta_raw = zlib.decompress(payload[pos : pos + z_sz])
    assert len(meta_raw) == raw_sz
    rest = payload[pos + z_sz :]

    mpos = 0
    num_trees, mpos = _read_varuint(meta_raw, mpos)
    num_features, mpos = _read_varuint(meta_raw, mpos)
    orig_nc, mpos = _read_varuint(meta_raw, mpos)
    orig_tpi, mpos = _read_varuint(meta_raw, mpos)
    flags4 = meta_raw[mpos : mpos + 4]
    mpos += 4
    total_leaves, mpos = _read_varuint(meta_raw, mpos)
    obj_len, mpos = _read_varuint(meta_raw, mpos)
    orig_obj = meta_raw[mpos : mpos + obj_len]
    mpos += obj_len
    nfnames, mpos = _read_varuint(meta_raw, mpos)
    fnames = []
    for _ in range(nfnames):
        fl, mpos = _read_varuint(meta_raw, mpos)
        fnames.append(meta_raw[mpos : mpos + fl])
        mpos += fl

    new_obj = orig_obj if obj_override is None else obj_override.encode("utf-8")
    new_nc = orig_nc if num_class is None else num_class
    new_tpi = orig_tpi if num_tpi is None else num_tpi
    new_fnames = [] if drop_fnames else fnames

    new_meta = bytearray()
    new_meta += _write_varuint(num_trees)
    new_meta += _write_varuint(num_features)
    new_meta += _write_varuint(new_nc)
    new_meta += _write_varuint(new_tpi)
    new_meta += flags4
    new_meta += _write_varuint(total_leaves)
    new_meta += _write_varuint(len(new_obj))
    new_meta += new_obj
    new_meta += _write_varuint(len(new_fnames))
    for fn in new_fnames:
        new_meta += _write_varuint(len(fn))
        new_meta += fn
    new_meta_z = zlib.compress(bytes(new_meta))
    return payload[:8] + _write_varuint(len(new_meta)) + _write_varuint(len(new_meta_z)) + new_meta_z + rest


def test_add_rejects_multiclass_objective_and_cycles_982_983():
    """Malicious ADD payloads with multi-output objectives (#982) or cycles (#983) are rejected."""
    # Minimal FADD v2 header + 1 terminal node + 1 leaf, with multiclass num_class:64 objective.
    obj = b"multiclass num_class:64"
    term_node = struct.pack("<dIii4x", 0.0, 0xFFFFFFFF, 0, 0)
    bad_obj_payload = (
        struct.pack("<IIidI", 0x44444146, 2, 4, 1.0, len(obj))
        + obj
        + struct.pack("<QQQ", 1, 1, 1)
        + struct.pack("<i", 0)
        + term_node
        + struct.pack("<d", 0.5)
    )
    with pytest.raises(flc.basic.FalcataError, match="produces 64 outputs"):
        flc.AddModel.from_bytes(bad_obj_payload)

    # Self-loop cycle: node 0 points back to node 0.
    obj_reg = b"regression"
    loop_node = struct.pack("<dIii4x", 0.0, 0, 0, 1)
    bad_cycle_payload = (
        struct.pack("<IIidI", 0x44444146, 2, 4, 1.0, len(obj_reg))
        + obj_reg
        + struct.pack("<QQQ", 1, 2, 1)
        + struct.pack("<i", 0)
        + loop_node
        + term_node
        + struct.pack("<d", 0.5)
    )
    with pytest.raises(flc.basic.FalcataError, match="cycle"):
        flc.AddModel.from_bytes(bad_cycle_payload)


def test_lossless_and_auto_compressor_reject_corrupt_metadata_984():
    """LosslessEncodedModel and AutoCompressedModel reject mismatched objective, num_tpi, and missing feature names (#984)."""
    rng = np.random.default_rng(984)
    X = rng.standard_normal((120, 4)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1]).astype(np.float32)
    bst = flc.train({"objective": "regression", "num_leaves": 5, "verbosity": -1}, flc.Dataset(X, label=y), 6)
    enc = flc.compress(bst, method="lossless-encoding")
    raw_fenc = enc.to_bytes()

    # 1. Multi-output objective mismatch (multiclass num_class:4096 with num_class=1).
    bad_obj = _rewrite_fenc_metadata(raw_fenc, obj_override="multiclass num_class:4096")
    with pytest.raises(flc.basic.FalcataError, match="inconsistent"):
        flc.LosslessEncodedModel.from_bytes(bad_obj).to_booster()

    # 2. num_tpi > num_class mismatch.
    bad_tpi = _rewrite_fenc_metadata(raw_fenc, num_class=1, num_tpi=6)
    with pytest.raises(flc.basic.FalcataError, match="inconsistent"):
        flc.LosslessEncodedModel.from_bytes(bad_tpi).to_booster()

    # 3. Missing feature names (0 names for 4-feature model).
    bad_fnames = _rewrite_fenc_metadata(raw_fenc, drop_fnames=True)
    with pytest.raises(flc.basic.FalcataError, match="feature_names"):
        flc.LosslessEncodedModel.from_bytes(bad_fnames).to_booster()

    # 4. Same corrupted FENC inside AutoCompressedModel (FLCAUTO1) must also fail cleanly on deserialize.
    ac = flc.compress(bst, method="auto")
    ac_bytes = ac.to_bytes()
    fenc_off = ac_bytes.find(b"FENC")
    assert fenc_off > 0
    bad_ac = ac_bytes[:fenc_off] + bad_obj
    with pytest.raises(flc.basic.FalcataError, match="inconsistent"):
        flc.AutoCompressedModel.from_bytes(bad_ac)


def test_oblique_bit_with_zero_num_oblique_rejected_985():
    """Text models setting kObliqueMask (16) in decision_type with num_oblique=0 are rejected on load (#985)."""
    rng = np.random.default_rng(985)
    X = rng.standard_normal((120, 4)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1]).astype(np.float32)
    bst = flc.train({"objective": "regression", "num_leaves": 5, "verbosity": -1}, flc.Dataset(X, label=y), 3)
    lines = []
    for line in bst.model_to_string().splitlines():
        if line.startswith("tree_sizes="):
            continue
        if line.startswith("decision_type="):
            vals = [str(int(v) | 16) for v in line.split("=", 1)[1].split()]
            line = "decision_type=" + " ".join(vals)
        lines.append(line)
    corrupt_txt = "\n".join(lines) + "\n"
    with pytest.raises(flc.basic.FalcataError, match="oblique decision bit"):
        flc.Booster(model_str=corrupt_txt)


def test_security_review_regressions():
    """Regressions for dual-review findings: FENC 64-bit varint wrap-around, feature_infos round-trip, empty vector-leaf, ADD v1/missing_type."""
    rng = np.random.default_rng(9851)
    X = rng.standard_normal((120, 4)).astype(np.float32)
    y = (X[:, 0] - 0.4 * X[:, 1]).astype(np.float32)
    bst = flc.train({"objective": "regression", "num_leaves": 5, "verbosity": -1}, flc.Dataset(X, label=y), 4)

    # 1. FENC 64-bit varint wrap-around (comp_sz = 2^64 - 1) must fail the length check cleanly.
    wrap_varint = b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01"
    wrap_fenc = b"FENC" + struct.pack("<I", 1) + _write_varuint(16) + wrap_varint + b"\x00" * 32
    with pytest.raises(flc.basic.FalcataError, match="truncated zlib section"):
        flc.LosslessEncodedModel.from_bytes(wrap_fenc).to_booster()

    # 2. Decompressed FENC & AutoCompressedModel to_booster() can save and reload as text and FALB.
    enc_bst = flc.compress(bst, method="lossless-encoding").to_booster()
    rt_txt = flc.Booster(model_str=enc_bst.model_to_string())
    rt_bin = flc.Booster(model_bin=enc_bst.model_to_binary())
    np.testing.assert_allclose(rt_txt.predict(X[:10]), bst.predict(X[:10]), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rt_bin.predict(X[:10]), bst.predict(X[:10]), rtol=1e-10, atol=1e-10)

    # 3. Empty vector-leaf multi-output model initializes all outputs to 0.0 and is rejected by CompressAdd.
    #    Built as a header-only text model so this test runs on both CPU-only and CUDA builds.
    empty_vl_str = (
        "tree\n"
        "version=v4\n"
        "num_class=2\n"
        "num_tree_per_iteration=1\n"
        "label_index=0\n"
        "max_feature_idx=3\n"
        "objective=multi_regression num_class:2\n"
        "feature_names=Column_0 Column_1 Column_2 Column_3\n"
        "feature_infos=none none none none\n"
        "tree_mode=vector_leaf\n"
        "leaf_value_dim=2\n"
        "tree_sizes=\n"
        "\n"
        "end of trees\n"
    )
    empty_vl = flc.Booster(model_str=empty_vl_str)
    p_empty = empty_vl.predict(X[:8])
    assert p_empty.shape == (8, 2)
    np.testing.assert_array_equal(p_empty, np.zeros((8, 2), dtype=np.float64))
    with pytest.raises(flc.basic.FalcataError, match="single-output"):
        flc.compress(empty_vl, method="add")

    # 4. ADD rejects invalid missing_type == 3 and legacy v1 feature overflow.
    obj_reg = b"regression"
    term_node = struct.pack("<dIii4x", 0.0, 0xFFFFFFFF, 0, 0)
    bad_mt_node = struct.pack("<dIii4x", 0.0, (0 << 3) | (3 << 1), 1, 1)
    bad_mt = (
        struct.pack("<IIidI", 0x44444146, 2, 4, 1.0, len(obj_reg))
        + obj_reg
        + struct.pack("<QQQ", 1, 2, 1)
        + struct.pack("<i", 0)
        + bad_mt_node
        + term_node
        + struct.pack("<d", 0.5)
    )
    with pytest.raises(flc.basic.FalcataError, match="missing type"):
        flc.AddModel.from_bytes(bad_mt)

    bad_v1_node = struct.pack("<dIii4x", 0.0, (0x30000000 << 1) | 0, 1, 1)
    bad_v1 = (
        struct.pack("<IIidI", 0x44444146, 1, 4, 1.0, len(obj_reg))
        + obj_reg
        + struct.pack("<QQQ", 1, 2, 1)
        + struct.pack("<i", 0)
        + bad_v1_node
        + term_node
        + struct.pack("<d", 0.5)
    )
    with pytest.raises(flc.basic.FalcataError, match="29-bit limit"):
        flc.AddModel.from_bytes(bad_v1)
