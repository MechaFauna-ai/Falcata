# coding: utf-8
"""Route pins: which controller grows each golden route cell, and why it is not the complete device tree.

Under FALCATA_DEBUG=diag the CUDA learner reports every tree the complete device tree did not grow as
`device_tree: fallback (<reason>) route=<route>[ prefix=<reason>]` (once per route change), and every tree it grew as
`device_tree: complete ...`. The reasons and routes form a fixed vocabulary, FALCATA_DEVICE_TREE_REASONS and
FALCATA_GROWTH_ROUTES in include/Falcata/cuda/cuda_device_tree_reason.hpp; this test reads it from there.

The cells are the lattice's `route/*` golden cells (tests/gates/lattice.py build_cells, md5s in md5_lattice.json),
trained through the lattice's own worker, so the pin and the golden describe the same training. ROUTES_EXPECTED holds,
per cell, the sequence of distinct (reason, route[, prefix]) tuples the run must report, in first-seen order;
`("complete", "device_tree")` is a complete device tree, `("selective_handoff", "binding" | "complete")` a selective
tree the device levels grew up to its first binding level (`device_tree: selective hand-off at level k (binding)`) or
to the end (no valid leaf left), `("selective_r3_device", "complete")` a selective tree the device's own selective
loop grew from its first binding level to its leaf budget (`selective_r3_device: complete ...`, from 16 leaves). A
change that moves a cell to another controller (a port to the device, a deleted fallback) updates its row here, in the
same change. ROUTES_EXPECTED_KEY_OFF holds the cells that a cuda_plan key moved between routes: the route with that key
off, which must train the same model.

sparse_layout is reached only non-quantized (r14a; quantized sparse data trains on the dense row bin). The 16-bit
compact view has no token (a compact view exists for 8-bit rows only). nonquant_gt_256_bins is reported for a large-bin
partition (one column over a shared partition's bin budget) or a categorical feature of more than 256 stored histogram
bins; no route cell has either. The device tree has no
root tail (test_cuda_device_tree_root_tail.py); a tree without a searchable feature never reaches the learner
(tests/cpp_tests/test_cuda_device_tree.cpp, empty task list).
"""

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

_ROOT = Path(__file__).resolve().parents[2]
_HEADER = _ROOT / "include" / "Falcata" / "cuda" / "cuda_device_tree_reason.hpp"
_GATES = _ROOT / "tests" / "gates"


def _vocabulary():
    text = _HEADER.read_text()
    reasons = re.findall(r'X\(k\w+, "(\w+)", "[\w-]+"\)', text)
    routes = re.findall(r'X\(k\w+, "(\w+)"\)', text)
    return reasons, routes


def _lattice():
    sys.path.insert(0, str(_GATES))
    try:
        return importlib.import_module("lattice")
    finally:
        sys.path.pop(0)


REASONS, ROUTES = _vocabulary()
LATTICE = _lattice()
CELLS = {c["id"]: c for c in LATTICE.build_cells() if c["id"].startswith("route/")}

_COMPLETE = ("complete", "device_tree")
_HANDOFF = "selective_handoff"
_BINDING = (_HANDOFF, "binding")
_R3_KEY = "selective_r3_device"
_DEVICE_R3 = (_R3_KEY, "complete")
_CLASSIC = "classic"

ROUTES_EXPECTED = {
    # any depth: a level wider than the shared select sorts in global scratch (P4)
    "route/r01-depth13": [_COMPLETE],
    # vramfree=1: the per-pair search scratch runs in pair chunks instead of the former memory gate (P4)
    "route/r02-memgate": [_COMPLETE],
    # selective trees on the device levels up to their first binding level (dynamic R1, P7), then on the device's
    # selective loop to their leaf budget (cuda_plan key selective_r3_device, from 16 leaves); depth 10 lets some
    # trees finish on the device levels (no valid leaf left: complete)
    "route/r03a-budget": [_DEVICE_R3, (_HANDOFF, "complete")],
    "route/r03b-unbounded": [_DEVICE_R3],
    # non-quantized depth-limited shapes take the complete device tree at any depth (depth-11 / 2047-leaf cap lifted)
    "route/r04a-nq-l15": [_COMPLETE],
    "route/r04b-nq-onesync": [_COMPLETE],
    "route/r05-nq-selective": [("nonquant_selective", "selective_one_sync")],
    # quantized categorical datasets take the complete device tree (P5) or selective device tree + R3 (same md5)
    "route/r06a-cat": [_COMPLETE],
    "route/r06b-cat-mc": [_COMPLETE],
    "route/r06c-cat-unbounded": [_DEVICE_R3],
    "route/r07a-bynode-sel": [_DEVICE_R3],
    # in the depth bound now that it has no depth limit (P4): the device draws the keyed masks
    "route/r07b-bynode-d13": [_COMPLETE],
    "route/r08a-ic": [("interaction_constraints", _CLASSIC)],
    "route/r08b-ic-bynode": [("interaction_constraints", _CLASSIC)],
    # 25 rounds in groups of 4: the last group's only tree runs alone (forest_single_job_device)
    "route/r09a-rf-g4": [("forest_slots", "forest_slots"), _COMPLETE],
    "route/r09b-rf-mc": [("forest_slots", "forest_slots")],
    "route/r09c-rf-g4-breiman": [("forest_slots", "forest_slots"), _COMPLETE],
    "route/r12-vector": [("vector_leaves", "selective_two_sync")],
    # lambda_l1, path_smooth, extra_trees, and cat_random_search take the level finders (P6 / #834 / PR 5)
    "route/r13a-l1": [_COMPLETE],
    "route/r13b-smooth": [_COMPLETE],
    "route/r13c-extra": [_COMPLETE],
    "route/r13d-catrand": [_COMPLETE],
    # non-quantized sparse-mc keeps CSR row data and uses the sparse batched fixed-point construct
    "route/r14a-sparse": [_COMPLETE],
    # max_bin 511 without quantization: multi-chunk 16-bit SMEM split finders (#929) keep
    # >256-bin numerical features on the complete graph-captured device tree (level-wise node
    # numbering; rebaselined in md5_lattice.json with identical holdout RMSE).
    "route/r14b-gt256-nonquant": [_COMPLETE],
    "route/r15-widebin": [_COMPLETE],
    "route/r17-monotone": [("monotone", _CLASSIC)],
    "route/r17b-monotone-sel": [("monotone", _CLASSIC)],
    "route/r18-cegb": [("cegb", _CLASSIC)],
    "route/r19-forced": [("forced_splits", _CLASSIC)],
    "route/r20-linear-sel": [("linear_budget", _CLASSIC)],
    "route/r20b-linear-dt": [_COMPLETE],
    "route/r20c-linear-cat": [("linear_budget", _CLASSIC)],
    "route/r20d-linear-bag": [_COMPLETE],
    "route/r20e-linear-l1": [_COMPLETE],
    "route/r20f-linear-smooth": [_COMPLETE],
    "route/r20g-linear-stump": [_COMPLETE],
    "route/r20h-linear-goss": [_COMPLETE],
    # a two-leaf tree is the complete device tree at depth 1 (P6; same md5)
    "route/r21-stump": [_COMPLETE],
    # r22 pins complete device trees (the device tree has no root tail since P6, see the lattice comment); split-less
    # device roots are compared with the host flows in test_cuda_device_tree_root_tail.py
    "route/r22-roottail": [_COMPLETE],
    # every tree samples another layout; the captured device-level kernels read it from the per-tree graph params
    # (cuda_plan key device_graph_indirect), so the graphs stay on and every tree keeps its device levels, then the
    # device's selective loop (31 leaves; test_route_pin_r24_exact_graph_key_churns_cuda pins the route with the key
    # off)
    "route/r24-churn": [_DEVICE_R3],
    "route/r27a-goss": [_COMPLETE],
    "route/r27b-renew": [_COMPLETE],
}

# cell -> (cuda_plan key, the sequence with that key off)
ROUTES_EXPECTED_KEY_OFF = {
    # the host's selective loop grows the trees from their first binding level
    "route/r03a-budget": (_R3_KEY, [_BINDING, (_HANDOFF, "complete")]),
    "route/r03b-unbounded": (_R3_KEY, [_BINDING]),
    "route/r06c-cat-unbounded": (_R3_KEY, [_BINDING]),
    "route/r07a-bynode-sel": (_R3_KEY, [_BINDING]),
    "route/r24-churn": (_R3_KEY, [_BINDING]),
}

_LINE = re.compile(
    r"\[hybrid-diag\] (?:device_tree: (?:complete |fallback \((\w+)\) route=(\w+)(?: prefix=(\w+))?|"
    r"selective hand-off at level \d+ \((\w+)\))|(selective_r3_device: complete ))"
)


def test_route_pins_cover_the_lattice_route_cells():
    assert sorted(CELLS) == sorted(ROUTES_EXPECTED)
    assert set(ROUTES_EXPECTED_KEY_OFF) <= set(ROUTES_EXPECTED)


def test_route_vocabulary_is_unique_and_pins_use_it():
    assert len(REASONS) == len(set(REASONS))
    assert {"none", "unclassified"} <= set(REASONS)
    assert len(ROUTES) == len(set(ROUTES))
    assert "device_tree" in ROUTES
    pins = [*ROUTES_EXPECTED.items(), *((cid, off) for cid, (_, off) in ROUTES_EXPECTED_KEY_OFF.items())]
    for cid, expected in pins:
        for reason, route, *prefix in expected:
            if (reason, route) == _DEVICE_R3:
                assert not prefix, (cid, prefix)
                continue
            if reason == _HANDOFF:
                assert route in ("binding", "complete"), (cid, route)
                assert not prefix, (cid, prefix)
                continue
            assert reason == "complete" or reason in REASONS, (cid, reason)
            assert route in ROUTES, (cid, route)
            assert all(token in REASONS for token in prefix), (cid, prefix)


def _reported(cell, tmp_path):
    debug = ",".join(["diag", *(cell.get("debug") or [])])
    proc = subprocess.run(
        [sys.executable, "-c", LATTICE._WORKER_SOURCE, json.dumps([cell])],
        capture_output=True,
        text=True,
        env={**os.environ, "FALCATA_DEBUG": debug},
        check=False,
        cwd=tmp_path,
    )
    records = [json.loads(line[5:]) for line in proc.stdout.splitlines() if line.startswith("CELL ")]
    assert records, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert records[0]["ok"], proc.stdout[-2000:] + proc.stderr[-2000:]
    seen = []
    for reason, route, prefix, handoff, device_r3 in _LINE.findall(proc.stderr):
        if device_r3:
            pair = _DEVICE_R3
        elif handoff:
            pair = (_HANDOFF, handoff)
        else:
            pair = ((reason, route, prefix) if prefix else (reason, route)) if reason else _COMPLETE
        if pair not in seen:
            seen.append(pair)
    return seen, records[0]["md5"], proc.stderr


@_REQUIRES_CUDA
def test_route_pin_r24_exact_graph_key_churns_cuda(tmp_path):
    # cuda_plan key device_graph_indirect off: the graph key holds every tree's exact layout, so the selective device
    # levels turn their graphs off after 9 misses and the host's selective loop grows the rest (the trees before
    # that: the device levels, then the device's selective loop). The same model.
    cell = CELLS["route/r24-churn"]
    assert "cuda_plan" not in cell["params"]
    _, md5, _ = _reported(cell, tmp_path)
    exact = {**cell, "params": {**cell["params"], "cuda_plan": "auto,device_graph_indirect:off"}}
    seen, md5_exact, diag = _reported(exact, tmp_path)
    assert seen == [_DEVICE_R3, ("selective_unbounded", "selective_two_sync", "prefix_graph_churn")], diag[-3000:]
    assert "graphs off" in diag
    assert "unclassified" not in diag
    assert md5_exact == md5


@_REQUIRES_CUDA
@pytest.mark.parametrize("cell_id", sorted(ROUTES_EXPECTED))
def test_route_pin_cuda(cell_id, tmp_path):
    seen, md5, diag = _reported(CELLS[cell_id], tmp_path)
    assert seen == ROUTES_EXPECTED[cell_id], diag[-3000:]
    assert "unclassified" not in diag
    # the same training as the lattice's golden
    golden = json.loads(LATTICE.FINGERPRINT_FILE.read_text())["cells"].get(cell_id)
    if golden is not None:
        assert md5 == golden["md5"]
    if cell_id in ROUTES_EXPECTED_KEY_OFF:
        # the route the key replaces: the same model
        key, expected = ROUTES_EXPECTED_KEY_OFF[cell_id]
        cell = CELLS[cell_id]
        assert "cuda_plan" not in cell["params"]
        cell = {**cell, "params": {**cell["params"], "cuda_plan": f"auto,{key}:off"}}
        seen, md5_off, diag = _reported(cell, tmp_path)
        assert seen == expected, diag[-3000:]
        assert "unclassified" not in diag
        assert md5_off == md5
