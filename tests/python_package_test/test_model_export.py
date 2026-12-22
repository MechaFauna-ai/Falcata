# coding: utf-8
"""Comprehensive tests for native model export: ONNX protobuf, Treelite v4 JSON, and PMML 4.4 XML (#915)."""

import json
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import falcata as flc

_RUN_CUDA = os.environ.get("TASK", "") == "cuda"
_skip_if_no_cuda = pytest.mark.skipif(not _RUN_CUDA, reason="CUDA tests run under TASK=cuda")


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
    np_dt = {1: np.float32, 7: np.int64, 9: np.bool_}[dtype]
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
    base = np.array(attrs["base_values"], dtype=np.float64)
    assert len(base) == attrs["n_targets"]
    out = np.tile(base, (n_rows, 1))

    # Group nodes and target weights by tree_id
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
        trees.setdefault(tid, {})[nid] = (fid, mode, float(val), t_id, f_id, bool(mtt))

    leaf_w = {}
    for tid, nid, target_id, w in zip(
        attrs["target_treeids"], attrs["target_nodeids"], attrs["target_ids"], attrs["target_weights"], strict=True
    ):
        leaf_w.setdefault((tid, nid), []).append((target_id, float(w)))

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
                x = float(row[fid])
                if np.isnan(x):
                    go_true = mtt
                elif mode == "BRANCH_LEQ":
                    go_true = x <= val
                elif mode == "BRANCH_EQ":
                    go_true = x == val
                else:
                    raise ValueError(f"Unsupported mode {mode}")
                cur = t_id if go_true else f_id

    post = attrs["post_transform"]
    if post == "LOGISTIC":
        out = 1.0 / (1.0 + np.exp(-out))
    elif post == "SOFTMAX":
        shifted = out - out.max(axis=1, keepdims=True)
        e = np.exp(shifted)
        out = e / e.sum(axis=1, keepdims=True)
    elif post != "NONE":
        raise ValueError(f"Unsupported post_transform {post}")
    return out.astype(np.float32)


def _run_onnx_reference(raw_bytes, X):
    model = _decode_onnx_model(raw_bytes)
    assert model["ir_version"] == 8
    assert model["producer_name"] == "Falcata"
    g = model["graph"]
    env = dict(g["initializers"])
    env["X"] = np.asarray(X, dtype=np.float32)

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
            out = 1.0 / (1.0 + np.exp(-ins[0]))
        elif op == "Softplus":
            out = np.logaddexp(0.0, ins[0])
        elif op == "Floor":
            out = np.floor(ins[0])
        elif op == "IsNaN":
            out = np.isnan(ins[0])
        elif op == "IsInf":
            out = np.isinf(ins[0])
        elif op == "Or":
            out = np.logical_or(ins[0], ins[1])
        elif op == "Less":
            out = ins[0] < ins[1]
        elif op == "Greater":
            out = ins[0] > ins[1]
        elif op == "Max":
            out = np.maximum(ins[0], ins[1])
        elif op == "Where":
            out = np.where(ins[0], ins[1], ins[2])
        elif op == "Clip":
            out = np.clip(ins[0], ins[1], ins[2])
        elif op == "Cast":
            np_dt = {1: np.float32, 7: np.int64, 9: np.bool_}[attrs["to"]]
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
# Reference Treelite v4 JSON evaluator
# ---------------------------------------------------------------------------


def _eval_treelite_json(tl_str, X):
    doc = json.loads(tl_str)
    X = np.asarray(X, dtype=np.float64)
    n_rows = X.shape[0]
    expected_out = doc["num_class"][0] if doc["task_type"] == "kMultiClf" else doc["num_target"]
    assert len(doc["base_scores"]) == expected_out
    out = np.tile(np.array(doc["base_scores"], dtype=np.float64), (n_rows, 1))

    for tree in doc["trees"]:
        nodes = {n["node_id"]: n for n in tree["nodes"]}
        for r in range(n_rows):
            cur = 0
            while True:
                n = nodes[cur]
                if "leaf_value" in n:
                    idx = tree["class_id"] if doc["task_type"] == "kMultiClf" else tree["target_id"]
                    out[r, idx] += float(n["leaf_value"])
                    break
                if "leaf_vector" in n:
                    out[r, :] += np.array(n["leaf_vector"], dtype=np.float64)
                    break
                x = float(X[r, n["split_feature_id"]])
                if n["split_type"] == "categorical":
                    if not np.isfinite(x) or x < 0:
                        go_left = n["default_left"]
                    else:
                        in_list = int(x) in set(n["categories_list"])
                        go_left = (not in_list) if n["categories_list_right_child"] else in_list
                else:
                    if np.isnan(x):
                        go_left = n["default_left"]
                    elif n["comparison_op"] == "<=":
                        go_left = x <= float(n["threshold"])
                    elif n["comparison_op"] == "<":
                        go_left = x < float(n["threshold"])
                    else:
                        raise ValueError(n["comparison_op"])
                cur = n["left_child"] if go_left else n["right_child"]

    post = doc["postprocessor"]
    if post == "sigmoid":
        alpha = float(doc.get("postprocessor_params", {}).get("sigmoid_alpha", 1.0))
        out = 1.0 / (1.0 + np.exp(-alpha * out))
    elif post == "softmax":
        sh = out - out.max(axis=1, keepdims=True)
        e = np.exp(sh)
        out = e / e.sum(axis=1, keepdims=True)
    elif post == "exponential":
        out = np.exp(out)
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
    X[:, 5] = rng.integers(0, 6, size=n).astype(np.float32)  # categorical
    # Inject NaNs and exact zeros to stress MissingType routing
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

    # 1. ONNX binary protobuf + reference graph execution
    onnx_path = tmp_path / f"{objective}_{tree_growth}.onnx"
    onnx_bytes = bst.export_onnx(onnx_path)
    assert onnx_path.read_bytes() == onnx_bytes
    onnx_pred = _run_onnx_reference(onnx_bytes, X)
    np.testing.assert_allclose(onnx_pred, ref_2d, atol=2e-4, rtol=1e-4)

    # 2. Treelite v4 JSON + reference evaluator
    tl_path = tmp_path / f"{objective}_{tree_growth}.json"
    tl_json = bst.export_treelite_json(tl_path)
    assert tl_path.read_text(encoding="utf-8") == tl_json
    tl_pred = _eval_treelite_json(tl_json, X)
    np.testing.assert_allclose(tl_pred, ref_2d, atol=1e-5, rtol=1e-5)

    # 3. PMML 4.4 XML parses cleanly via ElementTree
    pmml_path = tmp_path / f"{objective}_{tree_growth}.pmml"
    pmml_xml = bst.export_pmml(pmml_path)
    assert pmml_path.read_text(encoding="utf-8") == pmml_xml
    root = ET.fromstring(pmml_xml)
    assert root.tag.endswith("PMML")
    assert root.attrib["version"] == "4.4"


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

    # Partial iteration slice [0, 4)
    ref_4 = bst.predict(X, num_iteration=4)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst.export_onnx(num_iteration=4), X), ref_4, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(
        _eval_treelite_json(bst.export_treelite_json(num_iteration=4), X), ref_4, atol=1e-5, rtol=1e-5
    )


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

    # 1. Vector-leaf multi_regression (CUDA multi-target)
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
    assert doc_mr["leaf_vector_dim"] == 3
    np.testing.assert_allclose(_eval_treelite_json(tl_mr, X), ref_mr, atol=1e-5, rtol=1e-5)
    assert ET.fromstring(bst_mr.export_pmml()).tag.endswith("PMML")

    # 2. Vector-leaf multi_quantile with non-crossing TopK sort
    y1 = (2.0 * X[:, 0] + (1.0 + np.abs(X[:, 1])) * rng.normal(size=n)).astype(np.float32)
    bst_mq = flc.train(
        {
            "objective": "multi_quantile",
            "tree_mode": "vector_leaf",
            "quantile_alpha": [0.1, 0.5, 0.9],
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
    # Non-crossing property preserved
    assert np.all(onnx_mq[:, 0] <= onnx_mq[:, 1] + 1e-6)
    assert np.all(onnx_mq[:, 1] <= onnx_mq[:, 2] + 1e-6)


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
    # ONNX compiles oblique hyperplanes directly into the graph on raw X!
    onnx_pred = _run_onnx_reference(bst.export_onnx(), X)
    np.testing.assert_allclose(onnx_pred, ref, atol=3e-4, rtol=1e-4)

    # Treelite JSON records oblique_splits in falcata_preprocessing
    tl_doc = json.loads(bst.export_treelite_json())
    assert "falcata_preprocessing" in tl_doc
    assert len(tl_doc["falcata_preprocessing"]["oblique_splits"]) > 0

    # PMML emits TransformationDictionary with derived oblique fields
    pmml_root = ET.fromstring(bst.export_pmml())
    assert any(el.tag.endswith("TransformationDictionary") for el in pmml_root)


def test_export_embedded_cat_ctr_pool_elimination_and_onnx():
    rng = np.random.default_rng(202)
    n = 400
    c0 = rng.integers(0, 8, size=n).astype(np.float32)
    c1 = rng.integers(0, 6, size=n).astype(np.float32)
    x_num = rng.normal(size=(n, 2)).astype(np.float32)
    X_raw = np.column_stack([x_num, c0, c1]).astype(np.float32)
    y = (1.5 * x_num[:, 0] + 2.0 * (c0 >= 4) - 1.5 * (c1 % 2 == 0) + 0.1 * rng.normal(size=n)).astype(np.float32)

    # 1. 1-way CatCTRPool: Treelite expand_pools=True losslessly eliminates ALL CTR splits into raw categorical splits!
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
            rng.integers(0, 10, size=80).astype(np.float32),  # includes unseen categories 8, 9!
            rng.integers(0, 8, size=80).astype(np.float32),
        ]
    ).astype(np.float32)
    X_test[0, 2] = np.nan
    ref1 = bst1.predict(X_test)[:, None]

    # Treelite JSON with expand_pools=True -> pure raw 4-feature model with NO falcata_preprocessing!
    tl1 = bst1.export_treelite_json(expand_pools=True)
    doc1 = json.loads(tl1)
    assert doc1["num_feature"] == 4
    assert doc1["attributes"]["pool_expanded"] is True
    assert "falcata_preprocessing" not in doc1
    np.testing.assert_allclose(_eval_treelite_json(tl1, X_test), ref1, atol=1e-5, rtol=1e-5)

    # ONNX takes raw X_test (4 columns) directly!
    np.testing.assert_allclose(_run_onnx_reference(bst1.export_onnx(), X_test), ref1, atol=2e-4, rtol=1e-4)
    assert ET.fromstring(bst1.export_pmml()).tag.endswith("PMML")

    # 2. 2-way CatCTRPool: ONNX compiles 2-way packed-key LabelEncoder cleanly!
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

    # 1. Embedded ObliquePool (v1 affine)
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

    # 2. Embedded FeaturePool (pairwise interactions + groupby + freq)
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
    ref_fp = bst_fp.predict(X_raw)[:, None]
    np.testing.assert_allclose(_run_onnx_reference(bst_fp.export_onnx(), X_raw), ref_fp, atol=5e-4, rtol=1e-4)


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
    assert ET.fromstring(bst.export_pmml()).tag.endswith("PMML")
