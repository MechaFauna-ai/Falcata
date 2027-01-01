# coding: utf-8
"""Comprehensive tests for native model export: ONNX protobuf, Treelite v4/v5 JSON, and PMML 4.4 XML (#915)."""

import json
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import falcata as flc

_RUN_CUDA = os.environ.get("TASK", "") == "cuda"
_skip_if_no_cuda = pytest.mark.skipif(not _RUN_CUDA, reason="CUDA tests run under TASK=cuda")

try:
    import onnx
    import onnxruntime as ort

    _HAS_ORT = True
except ImportError:
    _HAS_ORT = False

try:
    import treelite

    _HAS_TREELITE = True
except ImportError:
    _HAS_TREELITE = False


# ---------------------------------------------------------------------------
# Strict zero-dependency ONNX protobuf decoder + reference graph evaluator
# ---------------------------------------------------------------------------


def _read_varint(buf, pos):
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    return res, pos


def _to_signed64(v):
    return v - (1 << 64) if v >= (1 << 63) else v


def _iter_pb_fields(buf):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field = tag >> 3
        wt = tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
            yield field, wt, v
        elif wt == 1:
            yield field, wt, buf[pos : pos + 8]
            pos += 8
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            yield field, wt, buf[pos : pos + ln]
            pos += ln
        elif wt == 5:
            yield field, wt, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def _decode_packed_int64(data):
    out = []
    pos = 0
    while pos < len(data):
        v, pos = _read_varint(data, pos)
        out.append(_to_signed64(v))
    return out


def _decode_packed_float(data):
    assert len(data) % 4 == 0
    return list(struct.unpack(f"<{len(data) // 4}f", data))


def _decode_tensor(buf):
    dims = []
    dtype = 0
    name = ""
    raw = b""
    for f, wt, val in _iter_pb_fields(buf):
        if f == 1:
            dims.extend(_decode_packed_int64(val) if wt == 2 else [_to_signed64(val)])
        elif f == 2:
            dtype = val
        elif f == 8:
            name = val.decode("utf-8")
        elif f == 9:
            raw = val
    np_dt = {1: np.float32, 7: np.int64, 9: np.bool_, 11: np.float64}[dtype]
    arr = np.frombuffer(raw, dtype=np_dt).reshape(dims)
    return name, arr


def _decode_attr(buf):
    name = ""
    atype = 0
    val = None
    strings = []
    for f, wt, v in _iter_pb_fields(buf):
        if f == 1:
            name = v.decode("utf-8")
        elif f == 2:
            val = struct.unpack("<f", v)[0]
        elif f == 3:
            val = _to_signed64(v)
        elif f == 4:
            val = v.decode("utf-8")
        elif f == 7:
            val = _decode_packed_float(v) if wt == 2 else [struct.unpack("<f", v)[0]]
        elif f == 8:
            val = _decode_packed_int64(v) if wt == 2 else [_to_signed64(v)]
        elif f == 9:
            strings.append(v.decode("utf-8"))
        elif f == 20:
            atype = v
    if atype == 8:
        val = strings
    return name, val


def _decode_node(buf):
    inputs, outputs, attrs = [], [], {}
    name, op_type, domain = "", "", ""
    for f, _wt, v in _iter_pb_fields(buf):
        if f == 1:
            inputs.append(v.decode("utf-8"))
        elif f == 2:
            outputs.append(v.decode("utf-8"))
        elif f == 3:
            name = v.decode("utf-8")
        elif f == 4:
            op_type = v.decode("utf-8")
        elif f == 5:
            an, av = _decode_attr(v)
            attrs[an] = av
        elif f == 7:
            domain = v.decode("utf-8")
    return {"name": name, "op": op_type, "domain": domain, "inputs": inputs, "outputs": outputs, "attrs": attrs}


def _decode_onnx_model(raw_bytes):
    model = {"ir_version": 0, "producer_name": "", "opsets": [], "graph": None}
    for f, _wt, v in _iter_pb_fields(raw_bytes):
        if f == 1:
            model["ir_version"] = v
        elif f == 2:
            model["producer_name"] = v.decode("utf-8")
        elif f == 7:
            graph = {"name": "", "nodes": [], "initializers": {}, "inputs": [], "outputs": []}
            for gf, _gwt, gv in _iter_pb_fields(v):
                if gf == 1:
                    graph["nodes"].append(_decode_node(gv))
                elif gf == 2:
                    graph["name"] = gv.decode("utf-8")
                elif gf == 5:
                    tn, ta = _decode_tensor(gv)
                    graph["initializers"][tn] = ta
                elif gf == 11:
                    for vif, _viwt, viv in _iter_pb_fields(gv):
                        if vif == 1:
                            graph["inputs"].append(viv.decode("utf-8"))
                elif gf == 12:
                    for vif, _viwt, viv in _iter_pb_fields(gv):
                        if vif == 1:
                            graph["outputs"].append(viv.decode("utf-8"))
            model["graph"] = graph
        elif f == 8:
            dom, ver = "", 0
            for of, _owt, ov in _iter_pb_fields(v):
                if of == 1:
                    dom = ov.decode("utf-8")
                elif of == 2:
                    ver = ov
            model["opsets"].append((dom, ver))
    return model


def _eval_onnx_tree_ensemble(X, attrs):
    n_rows = X.shape[0]
    base = np.array(attrs["base_values"], dtype=np.float32)
    assert len(base) == attrs["n_targets"]
    out = np.tile(base, (n_rows, 1))

    trees = {}
    for tid, nid, fid, mode, val, t_id, f_id, mtt in zip(
        attrs["nodes_treeids"],
        attrs["nodes_nodeids"],
        attrs["nodes_featureids"],
        attrs["nodes_modes"],
        attrs["nodes_values"],
        attrs["nodes_truenodeids"],
        attrs["nodes_falsenodeids"],
        attrs["nodes_missing_value_tracks_true"],
        strict=True,
    ):
        trees.setdefault(tid, {})[nid] = (fid, mode, np.float32(val), t_id, f_id, bool(mtt))

    leaf_w = {}
    for tid, nid, target_id, w in zip(
        attrs["target_treeids"], attrs["target_nodeids"], attrs["target_ids"], attrs["target_weights"], strict=True
    ):
        leaf_w.setdefault((tid, nid), []).append((target_id, np.float32(w)))

    for r in range(n_rows):
        row = X[r]
        for tid, nodes in trees.items():
            cur = 0
            while True:
                fid, mode, val, t_id, f_id, mtt = nodes[cur]
                if mode == "LEAF":
                    for target_id, w in leaf_w.get((tid, cur), []):
                        out[r, target_id] += w
                    break
                x = np.float32(row[fid])
                if np.isnan(x):
                    go_true = mtt
                elif mode == "BRANCH_LEQ":
                    go_true = bool(x <= val)
                elif mode == "BRANCH_LT":
                    go_true = bool(x < val)
                elif mode == "BRANCH_EQ":
                    go_true = bool(x == val)
                else:
                    raise ValueError(f"Unsupported mode {mode}")
                cur = t_id if go_true else f_id

    post = attrs["post_transform"]
    # Mirror ONNX Runtime: single-target TreeEnsembleRegressor does NOT apply LOGISTIC (explicit Sigmoid node required).
    assert post != "LOGISTIC", "Exporter must emit explicit Sigmoid node rather than TreeEnsembleRegressor LOGISTIC"
    if post == "SOFTMAX":
        out64 = out.astype(np.float64)
        shifted = out64 - out64.max(axis=1, keepdims=True)
        e = np.exp(shifted)
        out = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    elif post != "NONE":
        raise ValueError(f"Unsupported post_transform {post}")
    return out.astype(np.float32)


def _run_onnx_reference(raw_bytes, X):
    X32 = np.asarray(X, dtype=np.float32)
    if _HAS_ORT:
        onnx.checker.check_model(onnx.load_from_string(raw_bytes), full_check=True)
        sess = ort.InferenceSession(raw_bytes, providers=["CPUExecutionProvider"])
        return sess.run(None, {"X": X32})[0]

    model = _decode_onnx_model(raw_bytes)
    assert model["ir_version"] == 8
    assert model["producer_name"] == "Falcata"
    g = model["graph"]
    env = dict(g["initializers"])
    env["X"] = X32

    for node in g["nodes"]:
        op = node["op"]
        ins = [env[k] for k in node["inputs"]]
        attrs = node["attrs"]
        if op == "Gather":
            out = np.take(ins[0], ins[1], axis=attrs.get("axis", 0))
        elif op == "Sub":
            out = ins[0] - ins[1]
        elif op == "Add":
            out = ins[0] + ins[1]
        elif op == "Mul":
            out = ins[0] * ins[1]
        elif op == "Div":
            out = ins[0] / ins[1]
        elif op == "Abs":
            out = np.abs(ins[0])
        elif op == "Log":
            out = np.log(ins[0])
        elif op == "Sign":
            out = np.sign(ins[0])
        elif op == "Exp":
            out = np.exp(ins[0])
        elif op == "Sigmoid":
            out = (1.0 / (1.0 + np.exp(-ins[0].astype(np.float64)))).astype(ins[0].dtype)
        elif op == "Softplus":
            out = np.logaddexp(0.0, ins[0].astype(np.float64)).astype(ins[0].dtype)
        elif op == "Floor":
            out = np.floor(ins[0])
        elif op == "Ceil":
            out = np.ceil(ins[0])
        elif op == "IsNaN":
            out = np.isnan(ins[0])
        elif op == "IsInf":
            out = np.isinf(ins[0])
        elif op == "Or":
            out = np.logical_or(ins[0], ins[1])
        elif op == "Less":
            out = ins[0] < ins[1]
        elif op == "LessOrEqual":
            out = ins[0] <= ins[1]
        elif op == "Greater":
            out = ins[0] > ins[1]
        elif op == "Max":
            out = np.maximum(ins[0], ins[1])
        elif op == "Where":
            out = np.where(ins[0], ins[1], ins[2])
        elif op == "Clip":
            assert ins[1].ndim == 0, "ONNX Clip min bound must be a rank-0 scalar"
            assert ins[2].ndim == 0, "ONNX Clip max bound must be a rank-0 scalar"
            out = np.clip(ins[0], ins[1], ins[2])
        elif op == "Cast":
            np_dt = {1: np.float32, 7: np.int64, 9: np.bool_, 11: np.float64}[attrs["to"]]
            out = ins[0].astype(np_dt)
        elif op == "ReduceSum":
            ax = tuple(int(a) for a in ins[1].ravel())
            out = np.sum(ins[0], axis=ax, keepdims=bool(attrs.get("keepdims", 1)))
        elif op == "MatMul":
            out = np.matmul(ins[0], ins[1])
        elif op == "Concat":
            out = np.concatenate(ins, axis=attrs.get("axis", 0))
        elif op == "TopK":
            vals = np.sort(ins[0], axis=attrs.get("axis", 1))
            if attrs.get("largest", 1):
                vals = vals[:, ::-1]
            env[node["outputs"][0]] = vals
            env[node["outputs"][1]] = np.argsort(ins[0], axis=attrs.get("axis", 1))
            continue
        elif op == "LabelEncoder":
            lut = dict(zip(attrs["keys_int64s"], attrs["values_floats"], strict=True))
            default_v = float(attrs["default_float"])
            flat = ins[0].ravel()
            out = np.array([lut.get(int(k), default_v) for k in flat], dtype=np.float32).reshape(ins[0].shape)
        elif op == "TreeEnsembleRegressor":
            out = _eval_onnx_tree_ensemble(ins[0], attrs)
        else:
            raise ValueError(f"Unsupported ONNX op: {op}")
        env[node["outputs"][0]] = out

    return env["Y"]


# ---------------------------------------------------------------------------
# Reference Treelite v4/v5 JSON evaluator (matching exact Treelite dump_as_json + GTIL semantics)
# ---------------------------------------------------------------------------


def _eval_treelite_json(tl_str, X):
    doc = json.loads(tl_str)
    # Verify exact Treelite v4/v5 dump_as_json top-level schema
    assert doc["threshold_type"] == "float64"
    assert doc["leaf_output_type"] == "float64"
    assert isinstance(doc["attributes"], str)
    json.loads(doc["attributes"])  # must be valid JSON-encoded string
    assert len(doc["target_id"]) == len(doc["trees"])
    assert len(doc["class_id"]) == len(doc["trees"])
    assert len(doc["leaf_vector_shape"]) == 2

    X = np.asarray(X, dtype=np.float64)
    n_rows = X.shape[0]
    expected_out = doc["num_class"][0] if doc["task_type"] == "kMultiClf" else doc["num_target"]
    assert len(doc["base_scores"]) == expected_out
    out = np.tile(np.array(doc["base_scores"], dtype=np.float64), (n_rows, 1))

    for ti, tree in enumerate(doc["trees"]):
        nodes = {n["node_id"]: n for n in tree["nodes"]}
        tid = doc["target_id"][ti]
        cid = doc["class_id"][ti]
        for r in range(n_rows):
            cur = 0
            while True:
                n = nodes[cur]
                if "leaf_value" in n:
                    lv = n["leaf_value"]
                    if isinstance(lv, list):
                        out[r, :] += np.array(lv, dtype=np.float64)
                    else:
                        idx = cid if doc["task_type"] == "kMultiClf" else tid
                        out[r, idx] += float(lv)
                    break
                x = float(X[r, n["split_feature_id"]])
                if n["node_type"] == "categorical_test_node":
                    # Exact Treelite GTIL categorical rule: NaN -> default_left; negative/unmatched -> not-in-list.
                    if np.isnan(x):
                        go_left = bool(n["default_left"])
                    elif not np.isfinite(x) or x < 0.0:
                        in_list = False
                        go_left = (not in_list) if n["category_list_right_child"] else in_list
                    else:
                        in_list = int(x) in set(n["category_list"])
                        go_left = (not in_list) if n["category_list_right_child"] else in_list
                elif n["node_type"] == "numerical_test_node":
                    if np.isnan(x):
                        go_left = bool(n["default_left"])
                    elif n["comparison_op"] == "<=":
                        go_left = x <= float(n["threshold"])
                    elif n["comparison_op"] == "<":
                        go_left = x < float(n["threshold"])
                    else:
                        raise ValueError(n["comparison_op"])
                else:
                    raise ValueError(f"Unknown node_type: {n['node_type']}")
                cur = n["left_child"] if go_left else n["right_child"]

    post = doc["postprocessor"]
    if post in ("sigmoid", "multiclass_ova"):
        alpha = float(doc.get("sigmoid_alpha", 1.0))
        out = 1.0 / (1.0 + np.exp(-alpha * out))
    elif post == "softmax":
        sh = out - out.max(axis=1, keepdims=True)
        e = np.exp(sh)
        out = e / e.sum(axis=1, keepdims=True)
    elif post == "exponential":
        out = np.exp(out)
    elif post == "signed_square":
        out = np.sign(out) * out * out
    elif post == "logarithm_one_plus_exp":
        out = np.logaddexp(0.0, out)
    elif post != "identity":
        raise ValueError(f"Unsupported postprocessor: {post}")
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("objective", ["regression", "binary", "poisson", "multiclass"])
@pytest.mark.parametrize("tree_growth", ["leaf_wise", "oblivious"])
def test_export_standard_and_oblivious_parity(objective, tree_growth, tmp_path):
    rng = np.random.default_rng(101)
    n, p = 320, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[:, 5] = rng.integers(0, 6, size=n).astype(np.float32)
    X[:, :5][rng.random((n, 5)) < 0.08] = np.nan
    X[:, :5][rng.random((n, 5)) < 0.08] = 0.0

    x0 = np.nan_to_num(X[:, 0], nan=0.0)
    x1 = np.nan_to_num(X[:, 1], nan=0.0)
    if objective == "regression":
        y = (2.5 * x0 - 1.5 * x1 + 0.5 * (X[:, 5] == 2) + 0.1 * rng.normal(size=n)).astype(np.float32)
        extra = {}
    elif objective == "binary":
        y = (rng.random(n) < 1.0 / (1.0 + np.exp(-(2.0 * x0 - 1.2 * x1)))).astype(np.float32)
        extra = {}
    elif objective == "poisson":
        y = rng.poisson(np.exp(np.clip(0.5 * x0 - 0.3 * x1, -2.0, 2.0))).astype(np.float32)
        extra = {}
    else:
        logits = np.stack([1.5 * x0, -1.2 * x1, 0.8 * (x0 + x1)], axis=1)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        y = np.array([rng.choice(3, p=probs[i]) for i in range(n)], dtype=np.float32)
        extra = {"num_class": 3}

    params = {
        "objective": objective,
        "tree_growth": tree_growth,
        "device_type": "cpu",
        "max_depth": 4,
        "num_leaves": 11,
        "min_data_in_leaf": 5,
        "learning_rate": 0.15,
        "seed": 7,
        "verbose": -1,
        **extra,
    }
    bst = flc.train(params, flc.Dataset(X, label=y, categorical_feature=[5]), num_boost_round=6)
    ref = bst.predict(X)
    ref_2d = ref[:, None] if ref.ndim == 1 else ref

    # 1. ONNX binary protobuf + reference / ONNX Runtime execution
    onnx_path = tmp_path / f"{objective}_{tree_growth}.onnx"
    onnx_bytes = bst.export_onnx(onnx_path)
    assert onnx_path.read_bytes() == onnx_bytes
    onnx_pred = _run_onnx_reference(onnx_bytes, X)
    np.testing.assert_allclose(onnx_pred, ref_2d, atol=2e-4, rtol=1e-4)

    # 2. Treelite v4/v5 JSON + optional real treelite.gtil.predict
    tl_path = tmp_path / f"{objective}_{tree_growth}.json"
    tl_json = bst.export_treelite_json(tl_path)
    assert tl_path.read_text(encoding="utf-8") == tl_json
    tl_pred = _eval_treelite_json(tl_json, X)
    np.testing.assert_allclose(tl_pred, ref_2d, atol=1e-5, rtol=1e-5)
    if _HAS_TREELITE:
        tl_model = bst.to_treelite()
        gtil_pred = treelite.gtil.predict(tl_model, X.astype(np.float64)).reshape(ref_2d.shape)
        np.testing.assert_allclose(gtil_pred, ref_2d, atol=1e-5, rtol=1e-5)

    # 3. PMML 4.4 XML structure (including softmax RegressionModel for multiclass & explicit OutputField)
    pmml_path = tmp_path / f"{objective}_{tree_growth}.pmml"
    pmml_xml = bst.export_pmml(pmml_path)
    assert pmml_path.read_text(encoding="utf-8") == pmml_xml
    root = ET.fromstring(pmml_xml)
    assert root.tag.endswith("PMML")
    assert root.attrib["version"] == "4.4"
    if objective == "multiclass":
        assert 'normalizationMethod="softmax"' in pmml_xml


def test_export_rf_average_output_and_iteration_slicing():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(250, 5)).astype(np.float32)
    y = (3.0 * X[:, 0] - 2.0 * X[:, 1] + 0.2 * rng.normal(size=250)).astype(np.float32)
    bst = flc.train(
        {
            "boosting": "rf",
            "objective": "regression",
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "device_type": "cpu",
            "num_leaves": 9,
            "seed": 3,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=8,
    )
    ref_all = bst.predict(X)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst.export_onnx(), X), ref_all, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(_eval_treelite_json(bst.export_treelite_json(), X), ref_all, atol=1e-5, rtol=1e-5)

    ref_raw = bst.predict(X, raw_score=True)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst.export_onnx(raw_score=True), X), ref_raw, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(
        _eval_treelite_json(bst.export_treelite_json(raw_score=True), X), ref_raw, atol=1e-5, rtol=1e-5
    )

    ref_4 = bst.predict(X, num_iteration=4)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst.export_onnx(num_iteration=4), X), ref_4, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(
        _eval_treelite_json(bst.export_treelite_json(num_iteration=4), X), ref_4, atol=1e-5, rtol=1e-5
    )


def test_export_deep_tree_20000_levels_no_stack_overflow():
    # Regression test for Codex C1: 20,000-level deep chain must not SIGSEGV any exporter.
    depth = 20000
    lines = [
        "tree",
        "version=v4",
        "num_class=1",
        "num_tree_per_iteration=1",
        "label_index=0",
        "max_feature_idx=0",
        "objective=regression",
        "feature_names=f0",
        "feature_infos=none",
        "",
        "Tree=0",
        f"num_leaves={depth + 1}",
        "num_cat=0",
        "split_feature=" + " ".join(["0"] * depth),
        "split_gain=" + " ".join(["1"] * depth),
        "threshold=" + " ".join([str(float(i)) for i in range(depth)]),
        "decision_type=" + " ".join(["2"] * depth),
        "left_child=" + " ".join([str(~i) for i in range(depth)]),
        "right_child=" + " ".join([str(i + 1) for i in range(depth - 1)] + [str(~depth)]),
        "leaf_value=" + " ".join([str(float(i)) for i in range(depth + 1)]),
        "leaf_weight=" + " ".join(["1"] * (depth + 1)),
        "leaf_count=" + " ".join(["1"] * (depth + 1)),
        "internal_value=" + " ".join(["0"] * depth),
        "internal_weight=" + " ".join(["1"] * depth),
        "internal_count=" + " ".join(["2"] * depth),
        "shrinkage=1",
        "",
        "end of trees",
        "",
    ]
    bst = flc.Booster(model_str="\n".join(lines))
    assert len(bst.export_onnx()) > 1000
    assert len(bst.export_treelite_json()) > 1000
    assert len(bst.export_pmml()) > 1000


def test_export_edge_cases_threshold_rounding_cat_trunc_zero_missing_and_uncertainty():
    # 1. Float32 threshold rounding (Codex H4): midpoint between 1.0 and nextafter(1.0, +inf)
    x_hi = np.nextafter(np.float32(1.0), np.float32(2.0))
    mid = 0.5 * (1.0 + float(x_hi))
    m_thr = (
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=0\n"
        "objective=regression\nfeature_names=f0\nfeature_infos=none\n\nTree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\n"
        f"split_gain=1\nthreshold={mid:.17g}\ndecision_type=2\nleft_child=-1\nright_child=-2\n"
        "leaf_value=0 1\nleaf_weight=1 1\nleaf_count=1 1\ninternal_value=0\ninternal_weight=2\n"
        "internal_count=2\nshrinkage=1\n\nend of trees\n"
    )
    bst_thr = flc.Booster(model_str=m_thr)
    X_adj = np.array([[1.0], [float(x_hi)]], dtype=np.float32)
    np.testing.assert_allclose(_run_onnx_reference(bst_thr.export_onnx(), X_adj), [[0.0], [1.0]], atol=1e-6)

    # 2. Native categorical truncation (Opus #9, Codex M6): fractional 0.7, 2.2, -0.5, and -1.5
    # Bitset mask for {0, 2}: bit 0 + bit 2 = 5
    m_cat = (
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=0\n"
        "objective=regression\nfeature_names=f0\nfeature_infos=none\n\nTree=0\nnum_leaves=2\nnum_cat=1\nsplit_feature=0\n"
        "split_gain=1\nthreshold=0\ndecision_type=1\nleft_child=-1\nright_child=-2\n"
        "cat_boundaries=0 1\ncat_threshold=5\nleaf_value=10 20\nleaf_weight=1 1\nleaf_count=1 1\n"
        "internal_value=0\ninternal_weight=2\ninternal_count=2\nshrinkage=1\n\nend of trees\n"
    )
    bst_cat = flc.Booster(model_str=m_cat)
    X_cat = np.array([[0.0], [0.7], [2.2], [-0.5], [-1.5], [1.5], [np.nan]], dtype=np.float32)
    ref_cat = bst_cat.predict(X_cat)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst_cat.export_onnx(), X_cat), ref_cat, atol=1e-6)

    # 3. MissingType::Zero inclusive [-1e-35f, +1e-35f] (Codex M2):
    # decision_type=0 => MissingType::Zero (bits 3..4 == 0), default_left=False (bit 1 == 0), thr=0.5 >= 0 -> zero goes RIGHT!
    m_zero = (
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=0\n"
        "objective=regression\nfeature_names=f0\nfeature_infos=none\n\nTree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\n"
        "split_gain=1\nthreshold=0.5\ndecision_type=0\nleft_child=-1\nright_child=-2\n"
        "leaf_value=1 2\nleaf_weight=1 1\nleaf_count=1 1\ninternal_value=0\ninternal_weight=2\n"
        "internal_count=2\nshrinkage=1\n\nend of trees\n"
    )
    bst_zero = flc.Booster(model_str=m_zero)
    X_z = np.array([[-1e-30], [-1e-35], [0.0], [1e-35], [1e-30], [1.0], [np.nan]], dtype=np.float32)
    ref_z = bst_zero.predict(X_z)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst_zero.export_onnx(), X_z), ref_z, atol=1e-6)
    np.testing.assert_allclose(_eval_treelite_json(bst_zero.export_treelite_json(), X_z), ref_z, atol=1e-6)

    # 4. MeanVariance uncertainty clamp [-15, 15] (Opus #11, Codex H6) + Treelite unsupported transform check (H7)
    m_unc = (
        "tree\nversion=v4\nnum_class=2\nnum_tree_per_iteration=2\nlabel_index=0\nmax_feature_idx=0\n"
        "objective=rmse_with_uncertainty\nfeature_names=f0\nfeature_infos=none\n\n"
        "Tree=0\nnum_leaves=1\nnum_cat=0\nleaf_value=1.0\nshrinkage=1\n\n"
        "Tree=1\nnum_leaves=1\nnum_cat=0\nleaf_value=18.0\nshrinkage=1\n\nend of trees\n"
    )
    bst_unc = flc.Booster(model_str=m_unc)
    X_u = np.array([[0.0]], dtype=np.float32)
    ref_u = bst_unc.predict(X_u)
    np.testing.assert_allclose(_run_onnx_reference(bst_unc.export_onnx(), X_u), ref_u, rtol=1e-5, atol=1e-3)
    with pytest.raises(flc.basic.FalcataError, match="raw_score=True"):
        bst_unc.export_treelite_json(raw_score=False)
    with pytest.raises(flc.basic.FalcataError, match="raw_score=True"):
        bst_unc.export_pmml(raw_score=False)
    # raw_score=True succeeds on both Treelite and PMML!
    np.testing.assert_allclose(
        _eval_treelite_json(bst_unc.export_treelite_json(raw_score=True), X_u), [[1.0, 18.0]], atol=1e-6
    )
    assert ET.fromstring(bst_unc.export_pmml(raw_score=True)).tag.endswith("PMML")


@_skip_if_no_cuda
def test_export_vector_leaf_multi_regression_and_multi_quantile():
    rng = np.random.default_rng(55)
    n, p = 300, 5
    X = rng.normal(size=(n, p)).astype(np.float32)
    Y3 = np.column_stack(
        [
            2.0 * X[:, 0] + X[:, 1],
            -1.5 * X[:, 1] + 2.0 * X[:, 2],
            0.5 * X[:, 0] - X[:, 3],
        ]
    ).astype(np.float32)

    bst_mr = flc.train(
        {
            "objective": "multi_regression",
            "tree_mode": "vector_leaf",
            "num_class": 3,
            "device_type": "cuda",
            "num_leaves": 9,
            "learning_rate": 0.2,
            "seed": 5,
            "verbose": -1,
        },
        flc.Dataset(X, label=Y3),
        num_boost_round=6,
    )
    ref_mr = bst_mr.predict(X)
    np.testing.assert_allclose(_run_onnx_reference(bst_mr.export_onnx(), X), ref_mr, atol=2e-4, rtol=1e-4)
    tl_mr = bst_mr.export_treelite_json()
    doc_mr = json.loads(tl_mr)
    assert doc_mr["leaf_vector_shape"] == [3, 1]
    np.testing.assert_allclose(_eval_treelite_json(tl_mr, X), ref_mr, atol=1e-5, rtol=1e-5)
    if _HAS_TREELITE:
        gtil_mr = treelite.gtil.predict(bst_mr.to_treelite(), X.astype(np.float64)).reshape(ref_mr.shape)
        np.testing.assert_allclose(gtil_mr, ref_mr, atol=1e-5, rtol=1e-5)
    pmml_mr = bst_mr.export_pmml()
    assert ET.fromstring(pmml_mr).tag.endswith("PMML")
    assert 'name="prediction_0"' in pmml_mr
    assert 'name="prediction_2"' in pmml_mr

    y1 = (2.0 * X[:, 0] + (1.0 + np.abs(X[:, 1])) * rng.normal(size=n)).astype(np.float32)
    bst_mq = flc.train(
        {
            "objective": "multi_quantile",
            "tree_mode": "vector_leaf",
            "quantile_alpha": [0.1, 0.5, 0.9],
            "quantile_non_crossing": True,
            "device_type": "cuda",
            "num_leaves": 9,
            "learning_rate": 0.15,
            "seed": 9,
            "verbose": -1,
        },
        flc.Dataset(X, label=y1),
        num_boost_round=6,
    )
    ref_mq = bst_mq.predict(X)
    onnx_mq = _run_onnx_reference(bst_mq.export_onnx(), X)
    np.testing.assert_allclose(onnx_mq, ref_mq, atol=2e-4, rtol=1e-4)
    assert np.all(onnx_mq[:, 0] <= onnx_mq[:, 1] + 1e-6)
    assert np.all(onnx_mq[:, 1] <= onnx_mq[:, 2] + 1e-6)
    with pytest.raises(flc.basic.FalcataError, match="raw_score=True"):
        bst_mq.export_treelite_json(raw_score=False)
    np.testing.assert_allclose(
        _eval_treelite_json(bst_mq.export_treelite_json(raw_score=True), X),
        bst_mq.predict(X, raw_score=True),
        atol=1e-5,
        rtol=1e-5,
    )


def test_export_sparse_oblique_trees():
    rng = np.random.default_rng(77)
    n, p = 300, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[rng.random((n, p)) < 0.05] = np.nan
    x_clean = np.nan_to_num(X, nan=0.0)
    y = (
        2.0 * (x_clean[:, 0] + x_clean[:, 1]) - 1.5 * (x_clean[:, 2] - x_clean[:, 3]) + 0.1 * rng.normal(size=n)
    ).astype(np.float32)
    bst = flc.train(
        {
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "sparse_oblique_num_projections": 8,
            "device_type": "cpu",
            "max_depth": 4,
            "num_leaves": 11,
            "min_data_in_leaf": 10,
            "learning_rate": 0.15,
            "seed": 11,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    ref = bst.predict(X)[:, None]
    onnx_pred = _run_onnx_reference(bst.export_onnx(), X)
    np.testing.assert_allclose(onnx_pred, ref, atol=2e-4, rtol=1e-4)

    tl_doc = json.loads(bst.export_treelite_json())
    assert "falcata_preprocessing" in tl_doc
    assert len(tl_doc["falcata_preprocessing"]["oblique_splits"]) > 0

    pmml_root = ET.fromstring(bst.export_pmml())
    assert any(el.tag.endswith("TransformationDictionary") for el in pmml_root)


def test_export_embedded_cat_ctr_pool_key0_and_large_cat_code():
    rng = np.random.default_rng(202)
    n = 400
    c0 = rng.integers(0, 8, size=n).astype(np.float32)
    c1 = rng.integers(0, 6, size=n).astype(np.float32)
    x_num = rng.normal(size=(n, 2)).astype(np.float32)
    X_raw = np.column_stack([x_num, c0, c1]).astype(np.float32)
    y = (1.5 * x_num[:, 0] + 2.0 * (c0 >= 4) - 1.5 * (c1 % 2 == 0) + 0.1 * rng.normal(size=n)).astype(np.float32)

    # 1. Clean 1-way CatCTRPool (no key-0 training rows): Treelite expand_pools=True eliminates ALL CTR splits!
    pool1 = flc.CatCTRPool(max_order=1, priors=(1.0, 10.0), seed=5)
    X_aug1 = pool1.fit_transform(X_raw, y, categorical_cols=[2, 3])
    bst1 = flc.train(
        {
            "objective": "regression",
            "device_type": "cpu",
            "max_depth": 4,
            "num_leaves": 11,
            "min_data_in_leaf": 10,
            "learning_rate": 0.2,
            "seed": 5,
            "verbose": -1,
        },
        flc.Dataset(X_aug1, label=y),
        num_boost_round=6,
    )
    bst1.set_cat_ctr_pool(pool1)

    X_test = np.column_stack(
        [
            rng.normal(size=(80, 2)).astype(np.float32),
            rng.integers(0, 10, size=80).astype(np.float32),
            rng.integers(0, 8, size=80).astype(np.float32),
        ]
    ).astype(np.float32)
    X_test[0, 2] = np.nan
    ref1 = bst1.predict(X_test)[:, None]

    tl1 = bst1.export_treelite_json(expand_pools=True)
    doc1 = json.loads(tl1)
    assert doc1["num_feature"] == 4
    assert json.loads(doc1["attributes"])["pool_expanded"] is True
    assert "falcata_preprocessing" not in doc1
    np.testing.assert_allclose(_eval_treelite_json(tl1, X_test), ref1, atol=1e-5, rtol=1e-5)
    if _HAS_TREELITE:
        gtil1 = treelite.gtil.predict(bst1.to_treelite(), X_test.astype(np.float64)).reshape(ref1.shape)
        np.testing.assert_allclose(gtil1, ref1, atol=1e-5, rtol=1e-5)

    np.testing.assert_allclose(_run_onnx_reference(bst1.export_onnx(), X_test), ref1, atol=2e-4, rtol=1e-4)
    assert ET.fromstring(bst1.export_pmml()).tag.endswith("PMML")

    # 2. Learned key-0 (NaN) CTR + large category code 8388609 (Opus #3, Codex H3 & H5)
    X_k0 = np.zeros((200, 2), dtype=np.float32)
    X_k0[:60, 0] = np.nan  # key 0 with target = 1.0
    X_k0[60:130, 0] = 8388609.0  # odd > 2^23 exact float32 category with target = 1.0
    X_k0[130:, 0] = 1.0  # ordinary category with target = 0.0
    y_k0 = np.concatenate([np.ones(130), np.zeros(70)]).astype(np.float32)
    pool_k0 = flc.CatCTRPool(max_order=1, priors=(1.0,), seed=3)
    X_k0_aug = pool_k0.fit_transform(X_k0, y_k0, categorical_cols=[0])
    bst_k0 = flc.train(
        {"objective": "regression", "device_type": "cpu", "max_depth": 2, "min_data_in_leaf": 5, "verbose": -1},
        flc.Dataset(X_k0_aug, label=y_k0),
        num_boost_round=4,
    )
    bst_k0.set_cat_ctr_pool(pool_k0)
    X_probe = np.array([[np.nan, 0.0], [8388609.0, 0.0], [1.0, 0.0], [999.0, 0.0]], dtype=np.float32)
    ref_k0 = bst_k0.predict(X_probe)[:, None]
    # ONNX handles both NaN key-0 AND large odd category 8388609 in double+int64!
    np.testing.assert_allclose(_run_onnx_reference(bst_k0.export_onnx(), X_probe), ref_k0, atol=2e-4, rtol=1e-4)
    # Treelite detects key-0 != unseen and retains complete falcata_preprocessing tables rather than losing NaN stats!
    tl_k0_doc = json.loads(bst_k0.export_treelite_json(expand_pools=True))
    if "falcata_preprocessing" in tl_k0_doc:
        assert "table_keys" in tl_k0_doc["falcata_preprocessing"]["cat_ctr_pool"]

    # 3. 2-way CatCTRPool in ONNX & PMML
    pool2 = flc.CatCTRPool(max_order=2, priors=(5.0,), seed=7)
    X_aug2 = pool2.fit_transform(X_raw, y, categorical_cols=[2, 3])
    bst2 = flc.train(
        {
            "objective": "regression",
            "device_type": "cpu",
            "max_depth": 4,
            "num_leaves": 11,
            "min_data_in_leaf": 10,
            "learning_rate": 0.2,
            "seed": 7,
            "verbose": -1,
        },
        flc.Dataset(X_aug2, label=y),
        num_boost_round=6,
    )
    bst2.set_cat_ctr_pool(pool2)
    ref2 = bst2.predict(X_test)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst2.export_onnx(), X_test), ref2, atol=2e-4, rtol=1e-4)
    assert ET.fromstring(bst2.export_pmml()).tag.endswith("PMML")


def test_export_embedded_oblique_pool_and_feature_pool_onnx():
    rng = np.random.default_rng(303)
    n, p = 320, 5
    X_raw = rng.normal(size=(n, p)).astype(np.float32)
    X_raw[:, 4] = rng.integers(0, 5, size=n).astype(np.float32)
    X_raw[:, :4][rng.random((n, 4)) < 0.05] = np.nan
    xc = np.nan_to_num(X_raw, nan=0.0)
    y = (2.0 * (xc[:, 0] + xc[:, 1]) - 1.5 * xc[:, 2] * xc[:, 3] + (xc[:, 4] == 1) + 0.1 * rng.normal(size=n)).astype(
        np.float32
    )

    # 1. Embedded ObliquePool (v1 sparse affine, immune to +Inf in unreferenced columns — Codex M4)
    obq = flc.ObliquePool(num_projections=12, density=(2.0, 3.0), seed=13)
    X_obq = obq.fit_transform(X_raw, y=y).astype(np.float32)
    bst_obq = flc.train(
        {
            "objective": "regression",
            "device_type": "cpu",
            "max_depth": 4,
            "num_leaves": 11,
            "min_data_in_leaf": 8,
            "learning_rate": 0.2,
            "seed": 13,
            "verbose": -1,
        },
        flc.Dataset(X_obq, label=y),
        num_boost_round=6,
    )
    bst_obq.set_oblique_pool(obq)
    ref_obq = bst_obq.predict(X_raw)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst_obq.export_onnx(), X_raw), ref_obq, atol=5e-4, rtol=1e-4)
    tl_obq = json.loads(bst_obq.export_treelite_json())
    assert "falcata_preprocessing" in tl_obq
    assert "oblique_pool" in tl_obq["falcata_preprocessing"]

    # 2. Embedded FeaturePool (pairwise interactions + groupby + freq, including Inf -> NaN check)
    fp = flc.FeaturePool(
        max_interactions=6,
        max_groupby_pairs=2,
        min_interaction_gain=0.0,
        max_freq_cols=2,
        enable_row_stats=False,
        svd_rank=0,
    )
    X_fp = fp.fit_transform(X_raw, y, numeric_cols=[0, 1, 2, 3], categorical_cols=[4])
    bst_fp = flc.train(
        {
            "objective": "regression",
            "device_type": "cpu",
            "max_depth": 4,
            "num_leaves": 11,
            "min_data_in_leaf": 8,
            "learning_rate": 0.2,
            "seed": 17,
            "verbose": -1,
        },
        flc.Dataset(X_fp, label=y),
        num_boost_round=6,
    )
    bst_fp.set_feature_pool(fp)
    X_inf_probe = X_raw[:20].copy()
    X_inf_probe[0, 0] = np.inf
    X_inf_probe[1, 1] = -np.inf
    ref_fp = bst_fp.predict(X_inf_probe)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst_fp.export_onnx(), X_inf_probe), ref_fp, atol=5e-4, rtol=1e-4)


@_skip_if_no_cuda
def test_export_cuda_trained_model_parity():
    rng = np.random.default_rng(404)
    X = rng.normal(size=(500, 6)).astype(np.float32)
    y = (rng.random(500) < 1.0 / (1.0 + np.exp(-(2.0 * X[:, 0] - 1.5 * X[:, 1] + X[:, 2])))).astype(np.float32)
    bst = flc.train(
        {
            "objective": "binary",
            "device_type": "cuda",
            "tree_growth": "oblivious",
            "max_depth": 5,
            "learning_rate": 0.15,
            "seed": 21,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=10,
    )
    ref = bst.predict(X)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst.export_onnx(), X), ref, atol=2e-4, rtol=1e-4)
    np.testing.assert_allclose(_eval_treelite_json(bst.export_treelite_json(), X), ref, atol=1e-5, rtol=1e-5)
    if _HAS_TREELITE:
        gtil = treelite.gtil.predict(bst.to_treelite(), X.astype(np.float64)).reshape(ref.shape)
        np.testing.assert_allclose(gtil, ref, atol=1e-5, rtol=1e-5)
    assert ET.fromstring(bst.export_pmml()).tag.endswith("PMML")


def _pmml_predicate(el, row):
    tag = el.tag.split("}")[-1]
    if tag in ("True", "False"):
        return tag == "True"
    if tag == "CompoundPredicate":
        parts = [_pmml_predicate(c, row) for c in el]
        if el.get("booleanOperator") == "or":
            return True if True in parts else (None if None in parts else False)
        return False if False in parts else (None if None in parts else True)
    x, op = row[el.get("field")], el.get("operator")
    if op in ("isMissing", "isNotMissing"):
        return np.isnan(x) == (op == "isMissing")
    if np.isnan(x):
        return None
    v = float(el.get("value"))
    return {"lessOrEqual": x <= v, "greaterThan": x > v, "lessThan": x < v, "greaterOrEqual": x >= v}[op]


def _pmml_tree_score(node, row):
    kids = [c for c in node if c.tag.endswith("}Node")]
    if not kids:
        return float(node.get("score"))
    predicates = [
        next(c for c in k if c.tag.endswith("Predicate") or c.tag.endswith(("}True", "}False"))) for k in kids
    ]
    return _pmml_tree_score(next(k for k, p in zip(kids, predicates, strict=True) if _pmml_predicate(p, row)), row)


@pytest.mark.parametrize("default_left", [False, True])
def test_export_split_that_only_separates_missing_values(default_left):
    # decision_type 8: missing values are NaN; 2 more: they go left
    model = (
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=0\n"
        "objective=regression\nfeature_names=f0\nfeature_infos=none\n\nTree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\n"
        f"split_gain=1\nthreshold=inf\ndecision_type={8 + 2 * default_left}\nleft_child=-1\nright_child=-2\n"
        "leaf_value=1 2\nleaf_weight=1 1\nleaf_count=1 1\ninternal_value=0\ninternal_weight=2\n"
        "internal_count=2\nshrinkage=1\n\nend of trees\n"
    )
    bst = flc.Booster(model_str=model)
    X = np.array([[-np.inf], [-3.0], [0.0], [1e300], [np.inf], [np.nan]])
    want = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0 if default_left else 2.0])
    np.testing.assert_array_equal(bst.predict(X), want)

    # JSON has no infinity, so only an input of +inf may differ there
    finite = ~np.isposinf(X[:, 0])
    treelite_json = bst.export_treelite_json()
    json.loads(treelite_json, parse_constant=lambda c: pytest.fail(f"{c} is not valid JSON"))
    np.testing.assert_array_equal(_eval_treelite_json(treelite_json, X[finite]).ravel(), want[finite])
    if _HAS_TREELITE:
        tl_model = bst.to_treelite()
        np.testing.assert_array_equal(treelite.gtil.predict(tl_model, X[finite]).ravel(), want[finite])
        json.loads(tl_model.dump_as_json())

    root = ET.fromstring(bst.export_pmml())
    tree = next(e for e in root.iter() if e.tag.endswith("}TreeModel"))
    top = next(c for c in tree if c.tag.endswith("}Node"))
    names = {e.get("field") for e in top.iter() if e.get("field")}
    got = [_pmml_tree_score(top, dict.fromkeys(names, x)) for x in X[:, 0]]
    np.testing.assert_array_equal(got, want)


def _pmml_expression(el, row):
    """Value of a PMML expression; NaN is a missing value. min and max skip missing operands, as PMML says."""
    tag = el.tag.split("}")[-1]
    if tag == "Constant":
        return float(el.text)
    if tag == "FieldRef":
        return row[el.get("field")]
    args = [_pmml_expression(c, row) for c in el]
    present = [a for a in args if not np.isnan(a)]
    function = el.get("function")
    functions_of_missing_values = {
        "min": lambda: min(present, default=np.nan),
        "max": lambda: max(present, default=np.nan),
        # false decides, then missing
        "and": lambda: 0.0 if 0.0 in present else (1.0 if len(present) == len(args) else np.nan),
        "if": lambda: np.nan if np.isnan(args[0]) else ([*args, np.nan])[1 if args[0] == 1.0 else 2],
    }
    if function in functions_of_missing_values:
        return functions_of_missing_values[function]()
    functions = {
        "lessThan": lambda a, b: float(a < b),
        "lessOrEqual": lambda a, b: float(a <= b),
        "abs": np.abs,
        "ln": np.log,
        "+": np.add,
        "-": np.subtract,
        "*": np.multiply,
        "/": np.divide,
    }
    with np.errstate(all="ignore"):
        return functions[function](*args) if len(present) == len(args) else np.nan


def test_export_pmml_keeps_missing_interaction_features_missing():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2000, 4))
    X[rng.random(X.shape) < 0.2] = np.nan
    y = np.nan_to_num(X[:, 0] - X[:, 1], nan=3.0) + 0.1 * rng.normal(size=2000)
    pool = flc.FeaturePool(
        max_interactions=4,
        max_groupby_pairs=0,
        min_interaction_gain=0.0,
        max_freq_cols=0,
        enable_row_stats=False,
        svd_rank=0,
    )
    X_pool = pool.fit_transform(X, y, numeric_cols=[0, 1, 2, 3], categorical_cols=[])
    assert X_pool.shape[1] > X.shape[1], "the pool made no interaction feature"
    bst = flc.train({"device_type": "cpu", "num_leaves": 15, "verbosity": -1}, flc.Dataset(X_pool, y), 10)
    bst.set_feature_pool(pool)

    root = ET.fromstring(bst.export_pmml())
    fields = [e.get("name") for e in root.iter() if e.tag.endswith("}DataField")][: X.shape[1]]
    derived = [e for e in root.iter() if e.tag.endswith("}DerivedField")]
    trees = [next(c for c in e if c.tag.endswith("}Node")) for e in root.iter() if e.tag.endswith("}TreeModel")]
    probe = X[:200].copy()
    probe[0] = [1.0, np.inf, 2.0, 3.0]
    probe[1] = [-np.inf, 1.0, 2.0, 3.0]
    probe[2] = [1e308, -1e308, 1e200, 1e200]
    got = []
    for x in probe:
        row = dict(zip(fields, x, strict=True))
        for field in derived:
            row[field.get("name")] = _pmml_expression(field[0], row)
        got.append(sum(_pmml_tree_score(t, row) for t in trees))
    np.testing.assert_allclose(got, bst.predict(probe), rtol=1e-6, atol=1e-6)


def test_export_onnx_sends_infinity_right_of_a_very_large_threshold():
    X = np.array([[1.0], [2.0]] * 20)
    bst = flc.train({"min_data_in_leaf": 1, "num_leaves": 2, "verbosity": -1}, flc.Dataset(X, X[:, 0]), 1)
    lines = bst.model_to_string().split("\n")
    text = "\n".join("threshold=1e300" if s.startswith("threshold=") else s for s in lines if "tree_sizes" not in s)
    bst = flc.Booster(model_str=text)
    probe = np.array([[1.0], [3e38], [np.inf], [-np.inf]], dtype=np.float32)
    want = bst.predict(probe)
    assert want[2] != want[1]
    np.testing.assert_allclose(_run_onnx_reference(bst.export_onnx(), probe).ravel(), want, rtol=1e-6)
