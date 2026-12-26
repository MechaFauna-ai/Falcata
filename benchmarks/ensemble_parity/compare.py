"""Judge a head run of ``record.py`` against stored base runs.

    python compare.py --base B1 [B2 ...] --head H [H2] --rule exact|tolerance|stored|default
    python compare.py speed --base B1.json B2.json ... --head H1.json H2.json ...

Before anything is compared, every directory must hold exactly the cells its
``record.json`` names, and all directories must be made by the same scripts,
device, setting and driver, the base runs by one build and the head runs by one
build; no directory counts twice. A cell with an error, an incomplete record or an unused special path never
passes. A cell that ran out of memory on the processor in every base run is
counted as "not comparable: memory"; a selector refusal counts only where the
cell declares it.

``exact``: every array and field is equal, types included (processor, fixed
settings).
``tolerance``: as ``exact``, but the arrays in ``BLEND_ARRAYS`` and the fields in
``BLEND_FIELDS`` may differ by 1e-10 x max(1, largest absolute raw margin of the
base).
``stored``: the card with fixed settings, against 2 full base runs, plus a third
for the cells on which the 2 differ. A cell on which the stored runs agree is
``exact``. The list of members and the number of fold models of each are equal in
every run. Where tree models differ
between base runs, those members are named and left out; the other members, their
out-of-fold columns (every class) and losses, and every field that does not
depend on the members' values are equal, and the rest is named as not compared.
A cell with neural members or the second level that differs otherwise: the arrays
and fields that hold numbers may differ by 10 x the largest difference among the
base runs, at most 1e-4; everything else is equal. Of the cell with weak members
and an applied second level members, folds, flags and out-of-fold columns are
compared.
``default``: the card with default settings, against 5 base runs. The final
blended loss lies within 5 standard deviations of the mean of the 5, and every
single decision on which all 5 agree holds. A cell that fails may be run once
more (a second ``--head``); the first failure stays in the report. Every other
difference, arrays included, is listed and blocks nothing.
"""

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional

import numpy as np

# Blended results. Under ``tolerance`` these, and only these, may differ.
BLEND_ARRAYS = ("weights", "pred", "pred_raw", "pred_margin_mean", "pred_prob_mean")
BLEND_FIELDS = ("losses", "l2_oof_metric", "blend_loss", "intercept")
# What may differ in a neural or second-level cell on the card.
UNSTEADY_ARRAYS = (*BLEND_ARRAYS, "oof")
UNSTEADY_FIELDS = (*BLEND_FIELDS, "threshold")
# Fields that follow from the members' values: not compared when a member varies.
FROM_MEMBERS = (
    "members",
    "total_trees",
    "selected",
    "threshold",
    "intercept",
    "blend_loss",
    "losses",
    "l2_oof_metric",
    "l2_trees",
)
IGNORED_FIELDS = ("seconds", "traceback")
# Files of a run that are not the record of a fit.
NOT_CELLS = ("speed", "record")


def flag(name: str) -> Callable[[dict], bool]:
    return lambda m: bool(m["flags"][name])


# Whether a record shows that the fit went the way its cell is for.
PATHS: "Dict[str, Callable[[dict], bool]]" = {
    "small_n": flag("small_n_applied_"),
    "imbalance": flag("imbalance_applied_"),
    "skewed_target": flag("skewed_target_applied_"),
    "tomek": lambda m: any(call["rows"] > 0 for call in m["tomek_removed"]),
    "tomek_skipped": flag("tomek_skipped_"),
    "sparse_pruning": lambda m: bool(m["flags"]["sparse_pruning_applied_"]) and any(m["pruned_columns"]),
    "successive_halving": lambda m: bool(m["flags"]["successive_halving_applied_"]) and bool(m["promoted"]),
    "rff": flag("rff_applied_"),
    "neural": flag("neural_applied_"),
    "nested_ctr": flag("cat_ctr_nested_applied_"),
    "datetimes": flag("datetime_cols_parsed_"),
    "by_family": lambda m: m["batch_mode"] == "by_family",
    "user_specs": lambda m: len(m["specs"]) == 6,
    "repeats": lambda m: m["flags"]["n_repeats_"] == 2,
    "sigmoid2": lambda m: m["sigmoid"] == ["2"],
    "compressed": lambda m: m["compressed"] is not None,
    "second_level": lambda m: m["l2_oof_metric"] is not None,
    "second_level_applied": lambda m: bool(m["flags"]["l2_applied_"]) and m["l2_trees"] is not None,
    "time_limit_set": lambda m: m["time_limit"] == 3600,
    "time_limit_reached": lambda m: m["time_limit_reached"] is True,
}


class Run(NamedTuple):
    """The record of one cell in one run."""

    arrays: "Dict[str, np.ndarray]"
    meta: dict


Limit = Callable[[str], float]


def last(key: str) -> str:
    return key.rsplit("/", 1)[-1]


def max_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Largest difference of two arrays; other shapes, types or NaNs are infinitely far."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return math.inf
    if np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
        return 0.0
    nan = np.isnan(a)
    if not np.array_equal(nan, np.isnan(b)):
        return math.inf
    return float(np.abs(a[~nan].astype(np.float64) - b[~nan].astype(np.float64)).max())


def json_diff(a: Any, b: Any) -> float:  # noqa: PLR0911
    """Largest difference of two JSON values; other types, keys or lengths are infinitely far."""
    if type(a) is not type(b):
        return math.inf
    if isinstance(a, dict):
        if set(a) != set(b):
            return math.inf
        return max((json_diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list):
        if len(a) != len(b):
            return math.inf
        return max(map(json_diff, a, b), default=0.0)
    if a == b:
        return 0.0
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return 0.0
        diff = abs(a - b)
        return math.inf if math.isnan(diff) else diff
    return math.inf


def load(run: Path, name: str) -> Run:
    meta = json.loads((run / f"{name}.json").read_text())
    with np.load(run / f"{name}.npz") as z:
        return Run({k: z[k] for k in z.files}, meta)


def incomplete(run: Run) -> List[str]:
    """Say what a record without an error still lacks to count as one."""
    arrays, meta = run
    kind = meta.get("kind")
    if kind == "time_limit_check":
        problems = []
        if meta.get("one_second") in (None, "returned"):
            problems.append("a fit limited to 1 s did not end with an error")
        problems += [f"{k} is not true" for k in ("time_limit_reached", "predicts") if meta.get(k) is not True]
        return problems
    wanted = {
        "diverse": (("fold_ids", "oof", "weights", "pred_raw", "pred"), ("specs", "members", "flags", "blend_loss")),
        "ensemble": (("oof", "pred_margin_mean", "pred_prob_mean", "pred_rank_mean"), ("members", "best_iterations")),
    }.get(kind)
    if wanted is None:
        return [f"unknown kind of record: {kind}"]
    problems = [f"lacks the array {k}" for k in wanted[0] if k not in arrays]
    problems += [f"lacks the field {k}" for k in wanted[1] if k not in meta]
    problems += [
        f"lacks the result of the selector {s}"
        for s in meta.get("selectors", [])
        if f"{s}/weights" not in arrays and f"{s}/refused" not in meta
    ]
    problems += [
        f"{k} is not finite" for k, v in arrays.items() if last(k) in BLEND_ARRAYS and not np.isfinite(v).all()
    ]
    problems += [
        f"unexpected refusal: {k}: {str(v)[:200]}"
        for k, v in meta.items()
        if k.endswith("/refused") and k.split("/")[0] not in meta.get("expected_refusals", [])
    ]
    return problems


def unused_paths(run: Run) -> List[str]:
    problems = []
    for path in run.meta.get("paths", []):
        try:
            used = PATHS[path](run.meta)
        except (KeyError, TypeError):
            used = False
        if not used:
            problems.append(f"the path {path} was not used")
    return problems


def differences(base: Run, head: Run, array_limit: Limit, field_limit: Limit) -> List[str]:
    failures = []
    for key in sorted(set(base.arrays) ^ set(head.arrays)):
        failures.append(f"array {key} is only in the {'base' if key in base.arrays else 'head'}")
    for key in sorted(set(base.arrays) & set(head.arrays)):
        a, b = base.arrays[key], head.arrays[key]
        diff, allowed = max_diff(a, b), array_limit(key)
        if diff > allowed:
            what = f"{a.dtype}{a.shape} != {b.dtype}{b.shape}, " if (a.dtype, a.shape) != (b.dtype, b.shape) else ""
            failures.append(f"{key}: {what}differs by {diff:.3g}, allowed {allowed:.3g}")
    for key in sorted((set(base.meta) | set(head.meta)) - set(IGNORED_FIELDS)):
        if key not in base.meta or key not in head.meta:
            failures.append(f"field {key} is only in the {'base' if key in base.meta else 'head'}")
            continue
        a, b = base.meta[key], head.meta[key]
        diff, allowed = json_diff(a, b), field_limit(key)
        if diff > allowed:
            failures.append(f"{key}: base {str(a)[:200]} != head {str(b)[:200]} (allowed {allowed:.3g})")
    return failures


def nothing(key: str) -> float:
    return 0.0


def compare_exact(bases: List[Run], head: Run) -> "tuple[List[str], List[str]]":
    return differences(bases[0], head, nothing, nothing), []


def compare_tolerance(bases: List[Run], head: Run) -> "tuple[List[str], List[str]]":
    margins = [float(np.nanmax(np.abs(v))) for k, v in bases[0].arrays.items() if k.endswith("pred_raw")]
    scale = 1e-10 * max([1.0, *margins])
    return (
        differences(
            bases[0],
            head,
            lambda k: scale if last(k) in BLEND_ARRAYS else 0.0,
            lambda k: scale if last(k) in BLEND_FIELDS else 0.0,
        ),
        [],
    )


def spread(values: list, diff: Callable[[Any, Any], float]) -> float:
    """10 x the largest difference among the base runs, at most 1e-4."""
    largest = max((diff(a, b) for a, b in combinations(values, 2)), default=0.0)
    return min(10.0 * largest, 1e-4)


def compare_stored(name: str, bases: List[Run], head: Run) -> "tuple[List[str], List[str]]":  # noqa: PLR0911
    """Judge one cell by the ``stored`` rule; return failures and notes."""
    first = bases[0]
    if not any(differences(first, other, nothing, nothing) for other in bases[1:]):
        return differences(first, head, nothing, nothing), []
    if len(bases) < 3:
        return ["the stored runs differ: this cell needs a third one"], []
    runs = [*bases, head]
    # The ordered list of members comes first, with the number of fold models of each:
    # a member whose trees vary is left out below, but none of its models may be lost.
    for what, read in (
        ("specs", lambda r: r.meta.get("specs")),
        ("members", lambda r: sorted(r.meta["members"])),
        ("fold models per member", lambda r: {k: len(v) for k, v in r.meta["members"].items()}),
    ):
        if any(read(r) != read(first) for r in runs[1:]):
            return [f"the list of {what} is not the same in every run"], []
    specs = first.meta.get("specs") or []
    if name.endswith("weak_second_level"):
        # The card does not repeat this cell's second level; the processor record of every step checks it.
        failures = [
            f"{key} differs" for key in ("fold_ids", "oof") if max_diff(first.arrays[key], head.arrays[key]) != 0.0
        ]
        failures += [
            f"{key} differs"
            for key in ("members", "flags", "paths")
            if json_diff(first.meta.get(key), head.meta.get(key)) != 0.0
        ]
        return failures, ["not compared on the card: second-level predictions, weights and losses"]
    members = [r.meta["members"] for r in bases]
    unstable = sorted((k for k in members[0] if any(m[k] != members[0][k] for m in members[1:])), key=int)
    neural = any("neural" in s for s in specs)
    if unstable:
        return compare_stable_members(bases, head, specs, unstable, neural)
    if not (neural or "second_level" in name):
        return ["the stored runs differ in a cell without neural members or second level"], []

    def array_limit(key: str) -> float:
        if last(key) not in UNSTEADY_ARRAYS or any(key not in r.arrays for r in bases):
            return 0.0
        return spread([r.arrays[key] for r in bases], max_diff)

    def field_limit(key: str) -> float:
        if last(key) not in UNSTEADY_FIELDS or any(key not in r.meta for r in bases):
            return 0.0
        return spread([r.meta[key] for r in bases], json_diff)

    return differences(first, head, array_limit, field_limit), []


def compare_stable_members(
    bases: List[Run], head: Run, specs: List[str], unstable: List[str], neural: bool
) -> "tuple[List[str], List[str]]":
    """Compare everything of a cell that does not depend on the members that vary."""
    first = bases[0]
    failures: List[str] = []
    stable = [k for k in first.meta["members"] if k not in unstable]
    failures += [
        f"member {specs[int(k)]}: model differs" for k in stable if head.meta["members"][k] != first.meta["members"][k]
    ]
    if max_diff(first.arrays["fold_ids"], head.arrays["fold_ids"]) != 0.0:
        failures.append("fold_ids differ")
    oof, h_oof = first.arrays["oof"], head.arrays["oof"]
    columns = [i for i in range(len(specs)) if str(i) not in unstable]
    if oof.shape != h_oof.shape or oof.ndim < 2 or oof.shape[1] != len(specs):
        failures.append(f"oof does not have one column per member: {oof.shape} and {h_oof.shape}")
    else:
        for i in columns:
            allowed = 0.0
            if neural and str(i) not in first.meta["members"]:
                allowed = spread([r.arrays["oof"][:, i] for r in bases], max_diff)
            diff = max_diff(oof[:, i], h_oof[:, i])
            if diff > allowed:
                failures.append(f"oof of {specs[i]}: differs by {diff:.3g}, allowed {allowed:.3g}")
    losses, h_losses = first.meta.get("losses") or {}, head.meta.get("losses") or {}
    if set(losses) != set(h_losses):
        failures.append(f"names of the losses differ: {sorted(losses)} != {sorted(h_losses)}")
    for loss in sorted(set(losses) & set(h_losses)):
        a, b = losses[loss], h_losses[loss]
        if len(a) != len(specs) or len(b) != len(specs):
            failures.append(f"losses {loss}: not one per member")
            continue
        failures += [
            f"loss {loss} of {specs[i]} differs"
            for i in columns
            if str(i) in first.meta["members"] and json_diff(a[i], b[i]) != 0.0
        ]

    def independent(meta: dict) -> dict:
        skip = (*FROM_MEMBERS, *IGNORED_FIELDS)
        return {k: v for k, v in meta.items() if last(k) not in skip and not k.endswith("/refused")}

    failures += differences(Run({}, independent(first.meta)), Run({}, independent(head.meta)), nothing, nothing)
    skipped = sorted(set(first.arrays) - {"fold_ids", "oof"}) + sorted(k for k in first.meta if last(k) in FROM_MEMBERS)
    notes = [
        f"members that differ between base runs, left out: {[specs[int(k)] for k in unstable]}",
        f"not compared because of them: {skipped}",
    ]
    return failures, notes


def final_loss(meta: dict) -> float:
    if (meta.get("flags") or {}).get("l2_applied_"):
        return float(meta["l2_oof_metric"])
    return float(meta["blend_loss"])


def leaves(meta: dict) -> dict:
    """Each decision by itself: the entries of a dict field are fields of their own."""
    out: dict = {}
    for key, value in meta.items():
        if key in IGNORED_FIELDS:
            continue
        if isinstance(value, dict):
            out.update({f"{key}/{k}": v for k, v in value.items()})
        else:
            out[key] = value
    return out


def compare_default(bases: List[Run], head: Run) -> "tuple[List[str], List[str]]":
    """Judge one cell by the ``default`` rule; return failures and notes."""
    failures: List[str] = []
    listed = []
    if "blend_loss" in bases[0].meta:
        losses = np.array([final_loss(r.meta) for r in bases])
        loss = final_loss(head.meta)
        allowed = 5.0 * float(losses.std(ddof=1)) if np.ptp(losses) else 0.0
        centre = float(losses.mean()) if np.ptp(losses) else float(losses[0])
        if not abs(loss - centre) <= allowed:
            failures.append(f"final loss {loss!r}: {abs(loss - centre):.3g} from the base mean, allowed {allowed:.3g}")
    metas = [leaves(r.meta) for r in bases]
    h_meta = leaves(head.meta)
    absent = object()
    numbers = (*UNSTEADY_FIELDS, "members", "total_trees", "l2_trees")
    for key in sorted(set(metas[0]) | set(h_meta)):
        a, b = metas[0].get(key, absent), h_meta.get(key, absent)
        if a is not absent and b is not absent and json_diff(a, b) == 0.0:
            continue
        # "losses/oof_metric" is a number through its first part, "nn_ridge/intercept" through its last.
        decision = not {key.split("/")[0], last(key)} & set(numbers)
        agreed = all(json_diff(m.get(key, absent), a) == 0.0 for m in metas[1:]) if a is not absent else False
        if decision and (agreed or all(key not in m for m in metas)):
            shown = ["absent" if v is absent else str(v)[:200] for v in (a, b)]
            failures.append(f"{key}: all base runs {shown[0]} != head {shown[1]}")
        else:
            listed.append(key)
    arrays = sorted(
        k
        for k in set(bases[0].arrays) | set(head.arrays)
        if k not in bases[0].arrays or k not in head.arrays or max_diff(bases[0].arrays[k], head.arrays[k]) != 0.0
    )
    notes = [f"differs, not blocking: fields {listed}, arrays {arrays}"] if listed or arrays else []
    return failures, notes


def judge(name: str, bases: List[Run], heads: List[Run], rule: str, device: str) -> "tuple[str, List[str], List[str]]":
    """Judge one cell; the outcome is "pass", "fail" or "memory"."""
    failures: List[str] = []
    notes: List[str] = []
    for i, run in enumerate(bases):
        if "error" in run.meta:
            failures.append(f"error in base run {i + 1}: {run.meta['error'][:300]}")
    excluded = [run.meta.get("excluded") == "memory" for run in bases]
    if any(excluded):
        if not all(excluded) or device != "cpu":
            failures.append("out of memory in some base runs or on the card")
        elif not failures and "error" not in heads[0].meta:
            return "memory", [], []
        failures += [f"error in the head: {h.meta['error'][:300]}" for h in heads[:1] if "error" in h.meta]
        return "fail", failures, notes
    for i, run in enumerate(bases):
        if "error" not in run.meta:
            failures += [f"base run {i + 1}: {p}" for p in incomplete(run) + unused_paths(run)]
    if failures:
        return "fail", failures, notes

    def head_problems(head: Run) -> List[str]:
        if "error" in head.meta:
            return [f"error in the head: {head.meta['error'][:300]}"]
        if "excluded" in head.meta:
            return [f"the head ran out of {head.meta['excluded']}, the base did not"]
        return [f"head: {p}" for p in incomplete(head) + unused_paths(head)]

    def attempt(head: Run) -> "tuple[List[str], List[str]]":
        problems = head_problems(head)
        if problems:
            return problems, []
        if rule == "stored":
            return compare_stored(name, bases, head)
        if rule == "default":
            return compare_default(bases, head)
        return (compare_exact if rule == "exact" else compare_tolerance)(bases, head)

    failures, notes = attempt(heads[0])
    if failures and rule == "default" and len(heads) == 2:
        notes += [f"first run failed: {line}" for line in failures]
        failures, again = attempt(heads[1])
        notes += again
    return ("fail" if failures else "pass"), failures, notes


def read_record(run: Path) -> "tuple[Optional[dict], List[str]]":
    """Return what ``record.json`` says, and where the directory does not match it."""
    path = run / "record.json"
    if not path.exists():
        return None, [f"{run}: no record.json"]
    record = json.loads(path.read_text())
    found = {p.stem for p in run.glob("*.json") if p.stem not in NOT_CELLS}
    wanted = set(record.get("cells") or [])
    problems = []
    if not record.get("commit") or not record.get("library_sha256"):
        problems.append(f"{run}: the record does not name its build")
    if not wanted:
        problems.append(f"{run}: the record does not name its cells")
    if wanted - found:
        problems.append(f"{run}: incomplete, lacks {sorted(wanted - found)}")
    if found - wanted:
        problems.append(f"{run}: holds cells its record does not name: {sorted(found - wanted)}")
    problems += [f"{run}: {n}.npz is missing" for n in sorted(found & wanted) if not (run / f"{n}.npz").exists()]
    return record, problems


def check_runs(bases: List[Path], heads: List[Path], rule: str) -> "tuple[List[dict], List[str], List[str]]":
    """Check that the directories belong together; return their records, problems and notes."""
    problems: List[str] = []
    notes: List[str] = []
    records = []
    # One directory is one measurement, under whatever path it is given.
    for what, runs in (("base", bases), ("head", heads)):
        found = [run.stat() for run in runs if run.is_dir()]
        if len({(s.st_dev, s.st_ino) for s in found}) != len(found):
            problems.append(f"a {what} directory is given more than once")
    for run in [*bases, *heads]:
        record, wrong = read_record(run)
        problems += wrong
        records.append(record)
    if problems:
        return records, problems, notes
    first = records[0]
    base_records, head_records = records[: len(bases)], records[len(bases) :]
    for key in ("device", "setting", "driver"):
        if len({r.get(key) for r in records}) != 1:
            problems.append(f"the runs differ in {key}: {sorted({str(r.get(key)) for r in records})}")
    if len({r["scripts_sha256"].get("cells.py") for r in records}) != 1:
        problems.append("the runs were made with different cells.py")
    for what, group in (("base", base_records), ("head", head_records)):
        for key in ("commit", "library_sha256"):
            if len({r[key] for r in group}) != 1:
                problems.append(f"the {what} runs differ in {key}")
        if len({r["scripts_sha256"].get("record.py") for r in group}) != 1:
            problems.append(f"the {what} runs were made with different record.py")
    if first["scripts_sha256"].get("record.py") != head_records[0]["scripts_sha256"].get("record.py"):
        notes.append("base and head were recorded with different record.py")
    # The third base run of ``stored`` and the retry of ``default`` hold only the cells that need them.
    whole = {"stored": (0, 1, len(bases)), "default": (*range(len(bases)), len(bases))}
    full = whole.get(rule, range(len(records)))
    for i, record in enumerate(records):
        cells, wanted = set(record["cells"]), set(first["cells"])
        directory = [*bases, *heads][i]
        if i in full and cells != wanted:
            problems.append(f"{directory}: meant to hold other cells than the first base run: {sorted(cells ^ wanted)}")
        elif not cells <= wanted:
            problems.append(f"{directory}: holds cells the first base run does not: {sorted(cells - wanted)}")
    device, setting = first.get("device"), first.get("setting")
    if rule == "stored" and (device, setting) != ("cuda", "deterministic"):
        problems.append("the stored rule is for the card with fixed settings")
    if rule == "default" and setting != "default":
        problems.append("the default rule is for default settings")
    if rule in ("exact", "tolerance") and setting != "deterministic":
        problems.append(f"the {rule} rule is for fixed settings")
    return records, problems, notes


def t_975(dof: int) -> float:
    return {4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}[dof]


def compare_speed(bases: List[Path], heads: List[Path]) -> int:
    if len(bases) != len(heads) or not 5 <= len(bases) <= 10:
        sys.exit("speed needs 5 to 10 pairs")
    base = [json.loads(p.read_text()) for p in bases]
    head = [json.loads(p.read_text()) for p in heads]
    failed = 0
    for i, row in enumerate(base[0]):
        for key in ("fit_s", "predict_s"):
            b = np.array([run[i][key] for run in base])
            h = np.array([run[i][key] for run in head])
            ratio = np.log(h / b)
            half = t_975(len(ratio) - 1) * ratio.std(ddof=1) / math.sqrt(len(ratio))
            upper = math.exp(ratio.mean() + half)
            diff = h - b
            upper_s = diff.mean() + t_975(len(diff) - 1) * diff.std(ddof=1) / math.sqrt(len(diff))
            # The smallest fit also passes on an absolute allowance of 50 ms.
            ok = upper <= 1.02 or (key == "fit_s" and row["rows"] == 5000 and upper_s <= 0.05)
            failed += not ok
            print(f"rows={row['rows']} {key}: head/base upper {upper:.4f} {'ok' if ok else 'NOT PASSED'}")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=["speed"])
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--head", type=Path, nargs="+", required=True)
    parser.add_argument("--rule", choices=["exact", "tolerance", "stored", "default"], default="exact")
    args = parser.parse_args()
    if args.mode == "speed":
        sys.exit(compare_speed(args.base, args.head))
    wanted, heads_allowed = {"stored": ((2, 3), 1), "default": ((5,), 2)}.get(args.rule, ((1,), 1))
    if len(args.base) not in wanted:
        sys.exit(f"the {args.rule} rule needs {' or '.join(map(str, wanted))} base runs")
    if len(args.head) > heads_allowed:
        sys.exit(f"the {args.rule} rule takes at most {heads_allowed} head runs")
    records, problems, run_notes = check_runs(args.base, args.head, args.rule)
    if problems:
        print("\n".join(problems))
        sys.exit("the runs cannot be compared")
    for line in run_notes:
        print(f"note: {line}")
    names = records[0]["cells"]
    base_records, head_records = records[: len(args.base)], records[len(args.base) :]
    outcomes: "Dict[str, List[str]]" = {"pass": [], "fail": [], "memory": []}
    refusals = 0
    for name in sorted(names):
        bases = [load(b, name) for i, b in enumerate(args.base) if name in base_records[i]["cells"]]
        heads = [load(h, name) for i, h in enumerate(args.head) if name in head_records[i]["cells"]]
        outcome, failures, notes = judge(name, bases, heads, args.rule, records[0]["device"])
        outcomes[outcome].append(name)
        if outcome == "pass":
            refusals += sum(k.endswith("/refused") for k in bases[0].meta)
        for line in failures:
            print(f"{name}: {line}")
        for line in notes:
            print(f"{name}: note: {line}")
    for name in outcomes["memory"]:
        print(f"{name}: not comparable: memory")
    print(
        f"{len(outcomes['pass'])} of {len(names)} cells pass, {len(outcomes['fail'])} fail, "
        f"{len(outcomes['memory'])} not comparable: memory; {refusals} expected selector refusals. "
        f"Recorded: scope {records[0]['scope']}, only {records[0]['only']!r}."
    )
    sys.exit(1 if outcomes["fail"] else 0)


if __name__ == "__main__":
    main()
