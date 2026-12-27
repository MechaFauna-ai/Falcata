# coding: utf-8
"""The judge of the ensemble parity records, on synthetic records without any training."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[2] / "benchmarks" / "ensemble_parity"))

import compare

N_ROWS, N_CLASSES = 6, 3


def cell(specs=("a", "b", "c"), **meta):
    """Return the arrays and fields of a diverse cell with one tree model per member."""
    arrays = {
        "fold_ids": np.arange(N_ROWS, dtype=np.uint8),
        "oof": np.arange(N_ROWS * len(specs) * N_CLASSES, dtype=np.float64).reshape(N_ROWS, len(specs), N_CLASSES),
        "weights": np.full(len(specs), 1.0 / len(specs)),
        "pred_raw": np.ones(N_ROWS),
        "pred": np.ones(N_ROWS),
    }
    fields = {
        "kind": "diverse",
        "paths": [],
        "expected_refusals": [],
        "specs": list(specs),
        "members": {str(i): [f"tree-{name}"] for i, name in enumerate(specs)},
        "losses": {"oof_metric": [0.5] * len(specs)},
        "flags": {"small_n_applied_": False, "l2_applied_": False},
        "blend_loss": 0.4,
        "l2_oof_metric": None,
    }
    fields.update(meta)
    return arrays, fields


def write(run, cells, *, device="cpu", setting="deterministic", build="base", meant=None, **record):
    """Write a run directory the way ``record.py`` lays it out."""
    run.mkdir()
    for name, (arrays, meta) in cells.items():
        np.savez(run / f"{name}.npz", **arrays)
        (run / f"{name}.json").write_text(json.dumps(meta))
    (run / "record.json").write_text(
        json.dumps(
            {
                "commit": build,
                "library_sha256": build,
                "driver": None,
                "device": device,
                "setting": setting,
                "scripts_sha256": {"cells.py": "c", "record.py": "r"},
                "scope": "all",
                "only": "",
                "cells": list(cells) if meant is None else meant,
                **record,
            }
        )
    )
    return run


def run_judge(monkeypatch, capsys, bases, heads, rule="exact"):
    argv = ["compare.py", "--base", *map(str, bases), "--head", *map(str, heads), "--rule", rule]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stop:
        compare.main()
    text = capsys.readouterr().out
    return (stop.value.code if isinstance(stop.value.code, int) else 1), text


@pytest.fixture
def judge(monkeypatch, capsys, tmp_path):
    """Judge the head cell ``x`` against the base cells ``x``; return exit code and report."""

    def run(bases, heads, rule="exact", **kw):
        if rule == "stored":
            kw.setdefault("device", "cuda")
        if rule == "default":
            kw.setdefault("setting", "default")
        base_dirs = [write(tmp_path / f"b{i}", {"x": c}, **kw) for i, c in enumerate(bases)]
        head_dirs = [write(tmp_path / f"h{i}", {"x": c}, build="head", **kw) for i, c in enumerate(heads)]
        return run_judge(monkeypatch, capsys, base_dirs, head_dirs, rule)

    return run


def test_equal_records_pass(judge):
    code, text = judge([cell()], [cell()])
    assert code == 0, text
    assert "1 of 1 cells pass" in text


@pytest.mark.parametrize("rule", ["exact", "stored"])
@pytest.mark.parametrize(
    "broken",
    [
        ({}, {"kind": "diverse", "error": "the process ended with -6"}),
        ({}, {"kind": "diverse", "error": "FalcataError: it failed"}),
        ({}, {"kind": "diverse"}),
        ({}, {}),
    ],
)
def test_two_equal_failures_do_not_pass(judge, rule, broken):
    code, text = judge([broken] * (2 if rule == "stored" else 1), [broken], rule)
    assert code == 1, text


def test_out_of_memory_on_the_processor_is_counted_apart(judge):
    out = ({}, {"kind": "diverse", "excluded": "memory"})
    code, text = judge([out], [out])
    assert code == 0, text
    assert "0 of 1 cells pass" in text
    assert "1 not comparable: memory" in text


def test_out_of_memory_only_in_the_head_fails(judge):
    code, text = judge([cell()], [({}, {"kind": "diverse", "excluded": "memory"})])
    assert code == 1, text


def test_only_a_declared_refusal_is_expected(judge, tmp_path):
    refused = {"mean/refused": "ValueError: no"}
    code, text = judge([cell(**refused)], [cell(**refused)])
    assert code == 1, text
    assert "unexpected refusal" in text


def test_a_declared_refusal_is_counted(judge):
    refused = {"mean/refused": "ValueError: no", "expected_refusals": ["mean"]}
    code, text = judge([cell(**refused)], [cell(**refused)])
    assert code == 0, text
    assert "1 expected selector refusals" in text


def test_a_time_limit_cell_needs_its_outcomes(judge):
    good = ({}, {"kind": "time_limit_check", "one_second": "no time", "time_limit_reached": True, "predicts": True})
    bad = ({}, {**good[1], "one_second": "returned"})
    code, text = judge([bad], [bad])
    assert code == 1, text
    assert good != bad


def test_an_unused_path_fails_although_both_sides_agree(judge):
    unused = cell(paths=["small_n"])
    code, text = judge([unused], [unused])
    assert code == 1, text
    assert "the path small_n was not used" in text


def varying(tag, **meta):
    """Return a cell whose first member differs from run to run."""
    arrays, fields = cell(**meta)
    fields["members"]["0"] = [f"tree-{tag}"]
    arrays["oof"][:, 0] += len(tag)
    return arrays, fields


def stored(judge, head):
    return judge([varying("p"), varying("qq"), varying("rrr")], [head], "stored")


def test_a_varying_member_is_left_out_by_name(judge):
    code, text = stored(judge, varying("ssss"))
    assert code == 0, text
    assert "left out: ['a']" in text
    assert "not compared because of them" in text


@pytest.mark.parametrize("specs", [("a", "renamed", "c"), ("a", "b"), ("a", "b", "c", "d")])
def test_a_varying_member_does_not_hide_a_changed_list(judge, specs):
    code, text = stored(judge, varying("p", specs=specs))
    assert code == 1, text


@pytest.mark.parametrize("klass", range(N_CLASSES))
def test_a_varying_member_does_not_hide_a_class_of_a_stable_one(judge, klass):
    arrays, fields = varying("p")
    arrays["oof"][3, 2, klass] += 1.0
    code, text = stored(judge, (arrays, fields))
    assert code == 1, text
    assert "oof of c" in text


@pytest.mark.parametrize(
    "change",
    [{"flags": {"small_n_applied_": True, "l2_applied_": False}}, {"losses": {"other": [0.5] * 3}}, {"new": None}],
)
def test_a_varying_member_does_not_hide_a_field(judge, change):
    code, text = stored(judge, varying("p", **change))
    assert code == 1, text


def folds(tag, count, member="0"):
    """Return a cell whose ``member`` has ``count`` fold models that are its own."""
    arrays, fields = varying(tag)
    fields["members"] = {k: [f"tree{k}-{i}" for i in range(4)] for k in fields["members"]}
    fields["members"][member] = [f"{tag}-{i}" for i in range(count)]
    return arrays, fields


@pytest.mark.parametrize(("count", "code"), [(4, 0), (0, 1), (3, 1), (5, 1)])
def test_a_varying_member_keeps_its_fold_models(judge, count, code):
    got, text = judge([folds("p", 4), folds("qq", 4), folds("rrr", 4)], [folds("ssss", count)], "stored")
    assert got == code, text


def test_a_member_without_models_passes_only_if_it_never_has_one(judge):
    def run(tag, count):
        arrays, fields = folds(tag, 4)
        fields["members"]["1"] = ["x"] * count
        return arrays, fields

    bases = [run("p", 0), run("qq", 0), run("rrr", 0)]
    code, text = judge(bases, [run("ssss", 0)], "stored")
    assert code == 0, text


@pytest.mark.parametrize("alias", ["same", "dotted", "link"])
def test_a_directory_counts_only_once(tmp_path, monkeypatch, capsys, alias):
    bases = [write(tmp_path / f"b{i}", {"x": varying(tag)}, device="cuda") for i, tag in enumerate(("p", "qq"))]
    head = write(tmp_path / "h", {"x": varying("ssss")}, device="cuda", build="head")
    again = {"same": bases[0], "dotted": tmp_path / "b1" / ".." / "b0", "link": tmp_path / "link"}[alias]
    if alias == "link":
        again.symlink_to(bases[0], target_is_directory=True)
    code, text = run_judge(monkeypatch, capsys, [*bases, again], [head], "stored")
    assert code == 1, text
    assert "more than once" in text


@pytest.mark.parametrize("group", ["base", "head"])
def test_default_takes_no_directory_twice(tmp_path, monkeypatch, capsys, group):
    bases = [write(tmp_path / f"b{i}", {"x": cell()}, setting="default") for i in range(5)]
    heads = [write(tmp_path / "h", {"x": cell()}, setting="default", build="head")]
    if group == "base":
        bases[4] = bases[0]
    else:
        heads *= 2
    code, text = run_judge(monkeypatch, capsys, bases, heads, "default")
    assert code == 1, text
    assert "more than once" in text


def test_the_weak_second_level_cell_compares_its_members(tmp_path, monkeypatch, capsys):
    def run(name, tag, pred, **meta):
        arrays, fields = cell(**meta)
        arrays["pred"] = arrays["pred"] + pred
        return write(tmp_path / name, {"x-weak_second_level": (arrays, fields)}, device="cuda", build=tag)

    bases = [run(f"b{i}", "base", i) for i in range(3)]
    code, text = run_judge(monkeypatch, capsys, bases, [run("h", "head", 9)], "stored")
    assert code == 0, text
    code, text = run_judge(monkeypatch, capsys, bases, [run("h2", "head", 9, specs=("a", "z", "c"))], "stored")
    assert code == 1, text


@pytest.mark.parametrize(
    "record",
    [
        {"meant": ["x", "y"]},
        {"meant": []},
        {"scripts_sha256": {"cells.py": "other", "record.py": "r"}},
        {"device": "cuda"},
        {"setting": "default"},
        {"driver": "1"},
        {"commit": ""},
    ],
)
def test_runs_that_do_not_belong_together_are_refused(tmp_path, monkeypatch, capsys, record):
    base = write(tmp_path / "b", {"x": cell()})
    head = write(tmp_path / "h", {"x": cell()}, **{"build": "head", **record})
    code, text = run_judge(monkeypatch, capsys, [base], [head])
    assert code == 1, text
    assert "cells pass" not in text


def test_two_runs_broken_off_after_the_same_cell_are_refused(tmp_path, monkeypatch, capsys):
    base = write(tmp_path / "b", {"x": cell()}, meant=["x", "y"])
    head = write(tmp_path / "h", {"x": cell()}, meant=["x", "y"])
    code, text = run_judge(monkeypatch, capsys, [base], [head])
    assert code == 1, text
    assert "incomplete" in text


def test_a_stale_cell_is_refused(tmp_path, monkeypatch, capsys):
    base = write(tmp_path / "b", {"x": cell(), "old": cell()}, meant=["x"])
    head = write(tmp_path / "h", {"x": cell()})
    code, text = run_judge(monkeypatch, capsys, [base], [head])
    assert code == 1, text


def test_base_runs_of_two_builds_are_refused(tmp_path, monkeypatch, capsys):
    bases = [write(tmp_path / b, {"x": cell()}, device="cuda", build=b) for b in ("one", "two")]
    head = write(tmp_path / "h", {"x": cell()}, device="cuda", build="head")
    code, text = run_judge(monkeypatch, capsys, bases, [head], "stored")
    assert code == 1, text


@pytest.mark.parametrize(
    "change",
    [
        {"oof": np.float32},
        {"weights": np.float32},
    ],
)
def test_a_data_type_counts(judge, change):
    arrays, fields = cell()
    for key, dtype in change.items():
        arrays[key] = arrays[key].astype(dtype)
    code, text = judge([cell()], [(arrays, fields)])
    assert code == 1, text


@pytest.mark.parametrize(
    "change",
    [{"extra": None}, {"losses": {"renamed": [0.5] * 3}}, {"losses": {"oof_metric": [1, 1, 1]}}],
)
def test_fields_count_with_their_names_and_types(judge, change):
    code, text = judge([cell()], [cell(**change)])
    assert code == 1, text


@pytest.mark.parametrize(
    ("change", "code"),
    [({"blend_loss": 0.4 + 1e-12}, 0), ({"threshold": 0.5 + 1e-12}, 1), ({"l2_trees": "other"}, 1)],
)
def test_tolerance_covers_only_the_blend(judge, change, code):
    got, text = judge(
        [cell(threshold=0.5, l2_trees="t")], [cell(**{"threshold": 0.5, "l2_trees": "t", **change})], "tolerance"
    )
    assert got == code, text


def five(**meta):
    return [cell(**meta) for _ in range(5)]


def test_default_checks_each_decision_by_itself(judge):
    bases = five(flags={"small_n_applied_": False, "rff_applied_": False})
    bases[1][1]["flags"]["rff_applied_"] = True
    head = cell(flags={"small_n_applied_": True, "rff_applied_": False})
    code, text = judge(bases, [head], "default")
    assert code == 1, text
    assert "flags/small_n_applied_" in text


def test_default_allows_one_retry_and_keeps_the_first_failure(judge):
    bad = cell(flags={"small_n_applied_": True, "l2_applied_": False})
    code, text = judge(five(), [bad, cell()], "default")
    assert code == 0, text
    assert "first run failed: flags/small_n_applied_" in text


def test_default_takes_no_second_retry(judge):
    code, text = judge(five(), [cell(), cell(), cell()], "default")
    assert code == 1, text


def test_default_lists_differing_arrays(judge):
    arrays, fields = cell()
    arrays["pred"] = arrays["pred"] + 1.0
    code, text = judge(five(), [(arrays, fields)], "default")
    assert code == 0, text
    assert "arrays ['pred']" in text
