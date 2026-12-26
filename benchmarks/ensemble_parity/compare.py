"""Judge a head run of ``record.py`` against stored base runs.

    python compare.py --base B1 [B2 ...] --head H [H2] --rule exact|tolerance|stored|default
    python compare.py speed --base B1.json B2.json ... --head H1.json H2.json ...

``exact``: every array and field is equal (processor with fixed settings).
``tolerance``: member models, out-of-fold columns, folds and decisions are equal;
blended predictions, weights and losses may differ by 1e-10 x max(1, largest
absolute raw margin of the base).
``stored``: the card with fixed settings, against 2 or 3 stored runs. A cell on
which the stored runs agree is ``exact``. A cell with neural members or the
second level that differs needs 3 runs: member models, folds and decisions stay
equal; out-of-fold values, weights, blended predictions and losses may differ by
10 x the largest difference among the runs, at most 1e-4. Where tree models
differ between stored runs, only the member families that agree in all 3 are
compared and the others are listed by name. Of the cell with weak members and an
applied second level only members, folds and out-of-fold columns are compared.
``default``: the card with default settings, against 5 stored runs. The final
blended loss lies within 5 standard deviations of the mean of the 5, and a
decision on which all 5 agree holds. A cell that fails is run once more and
given as a second ``--head``; it fails only if it fails both times. Every other
difference is listed and blocks nothing.
"""

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, List

import numpy as np

EXACT_ARRAYS = ("fold_ids", "oof")
# Fields that are numbers computed from blended values; everything else is a decision.
NUMERIC_FIELDS = ("losses", "l2_oof_metric", "blend_loss", "intercept", "threshold")
IGNORED_FIELDS = ("seconds", "traceback")
# Files of a run that are not the record of a fit.
NOT_CELLS = ("speed", "record")


def max_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return math.inf
    if np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
        return 0.0
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    d = d[~(np.isnan(a) & np.isnan(b))]
    return float(d.max()) if d.size and not np.isnan(d).any() else math.inf


def numbers(value: Any) -> np.ndarray:
    """Flatten a JSON number, list or dict of lists; ``None`` becomes NaN."""
    if isinstance(value, dict):
        value = [value[k] for k in sorted(value)]
    if isinstance(value, list):
        return np.concatenate([numbers(v) for v in value]) if value else np.empty(0)
    return np.array([np.nan if value is None else float(value)])


def is_numeric_field(key: str) -> bool:
    return key.rsplit("/", 1)[-1] in NUMERIC_FIELDS


def load(run: Path, name: str) -> "tuple[dict, dict]":
    meta = json.loads((run / f"{name}.json").read_text())
    with np.load(run / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}, meta


def compare_cell(name: str, bases: List[Path], head: Path, rule: str) -> List[str]:
    arrays, meta = load(bases[0], name)
    h_arrays, h_meta = load(head, name)
    failures = []
    if set(arrays) != set(h_arrays):
        failures.append(f"arrays differ: {sorted(set(arrays) ^ set(h_arrays))}")
    margin = max((float(np.nanmax(np.abs(v))) for k, v in arrays.items() if k.endswith("pred_raw")), default=1.0)
    scale = 1e-10 * max(1.0, margin)

    def allowed(exact_under_tolerance: bool) -> float:
        if rule == "tolerance" and not exact_under_tolerance:
            return scale
        return 0.0

    for key in sorted(set(arrays) & set(h_arrays)):
        diff = max_diff(arrays[key], h_arrays[key])
        limit = allowed(key in EXACT_ARRAYS)
        if diff > limit:
            failures.append(f"{key}: differs by {diff:.3g}, allowed {limit:.3g}")
    for key in sorted((set(meta) | set(h_meta)) - set(IGNORED_FIELDS)):
        a, b = meta.get(key), h_meta.get(key)
        if a == b:
            continue
        if is_numeric_field(key):
            diff = max_diff(numbers(a), numbers(b))
            limit = allowed(exact_under_tolerance=False)
            if diff > limit:
                failures.append(f"{key}: differs by {diff:.3g}, allowed {limit:.3g}")
        else:
            failures.append(f"{key}: base {str(a)[:200]} != head {str(b)[:200]}")
    return failures


def pairwise(values: List[np.ndarray]) -> float:
    return max((max_diff(a, b) for a, b in combinations(values, 2)), default=0.0)


def same_runs(runs: "List[tuple[dict, dict]]") -> bool:
    arrays, meta = runs[0]

    def fields(m: dict) -> "set[str]":
        # A first record made before the blend loss was written lacks it.
        return {k for k in m if k not in IGNORED_FIELDS and not k.endswith("blend_loss")}

    return all(
        set(a) == set(arrays)
        and all(max_diff(a[k], arrays[k]) == 0.0 for k in arrays)
        and fields(m) == fields(meta)
        and all(m[k] == meta[k] for k in fields(meta))
        and all(m[k] == meta[k] for k in m if k.endswith("blend_loss") and k in meta)
        for a, m in runs[1:]
    )


def compare_stored(name: str, bases: List[Path], head: Path) -> "tuple[List[str], List[str]]":
    """Judge one cell by the ``stored`` rule; return failures and notes."""
    runs = [load(b, name) for b in bases]
    if same_runs(runs):
        return compare_cell(name, bases, head, "exact"), []
    arrays, meta = runs[0]
    if len(runs) < 3:
        return ["the stored runs differ: this cell needs a third one"], []
    h_arrays, h_meta = load(head, name)
    if name.endswith("weak_second_level"):
        # The card does not repeat this cell's second level; the processor record of every step checks it.
        failures = [f"{key} differs" for key in ("fold_ids", "oof") if max_diff(arrays[key], h_arrays[key])]
        failures += [f"{key} differs" for key in ("members", "flags") if h_meta.get(key) != meta.get(key)]
        return failures, ["not comparable on the card: second-level predictions and losses"]
    failures: List[str] = []
    notes: List[str] = []
    members = [r[1].get("members", {}) for r in runs]
    if any(m != members[0] for m in members[1:]):
        stable = [k for k in members[0] if all(m.get(k) == members[0][k] for m in members[1:])]
        unstable = sorted(set(members[0]) - set(stable), key=int)
        specs = meta.get("specs") or []
        notes.append(f"not comparable, members differ between base runs: {[specs[int(k)] for k in unstable]}")
        for k in stable:
            if h_meta.get("members", {}).get(k) != members[0][k]:
                failures.append(f"member {specs[int(k)]}: model differs")
        oof, h_oof = arrays.get("oof"), h_arrays.get("oof")
        if oof is not None and oof.ndim == 2 and oof.shape[1] == len(specs):
            columns = [int(k) for k in stable]
            if h_oof is None or h_oof.shape != oof.shape or max_diff(oof[:, columns], h_oof[:, columns]):
                failures.append("oof of the comparable members differs")
        if max_diff(arrays["fold_ids"], h_arrays["fold_ids"]):
            failures.append("fold_ids differ")
        return failures, notes
    if not (any("neural" in s for s in meta.get("specs", [])) or "second_level" in name):
        return ["the stored runs differ in a cell without neural members or second level"], []

    def limit(values: List[np.ndarray]) -> float:
        return min(10.0 * pairwise(values), 1e-4)

    if set(arrays) != set(h_arrays):
        failures.append(f"arrays differ: {sorted(set(arrays) ^ set(h_arrays))}")
    for key in sorted(set(arrays) & set(h_arrays)):
        allowed = 0.0 if key == "fold_ids" else limit([r[0][key] for r in runs])
        diff = max_diff(arrays[key], h_arrays[key])
        if diff > allowed:
            failures.append(f"{key}: differs by {diff:.3g}, allowed {allowed:.3g}")
    for key in sorted((set(meta) | set(h_meta)) - set(IGNORED_FIELDS)):
        a, b = meta.get(key), h_meta.get(key)
        if a == b:
            continue
        if is_numeric_field(key):
            allowed = limit([numbers(r[1][key]) for r in runs if key in r[1]])
            diff = max_diff(numbers(a), numbers(b))
            if diff > allowed:
                failures.append(f"{key}: differs by {diff:.3g}, allowed {allowed:.3g}")
        else:
            failures.append(f"{key}: base {str(a)[:200]} != head {str(b)[:200]}")
    return failures, notes


def final_loss(meta: dict) -> float:
    if (meta.get("flags") or {}).get("l2_applied_"):
        return float(meta["l2_oof_metric"])
    return float(meta["blend_loss"])


def compare_default(name: str, bases: List[Path], head: Path) -> "tuple[List[str], List[str]]":
    """Judge one cell by the ``default`` rule; return failures and notes."""
    metas = [load(b, name)[1] for b in bases]
    h_meta = load(head, name)[1]
    if "error" in h_meta or any("error" in m for m in metas):
        return [f"error: {h_meta.get('error') or 'in a base run'}"], []
    failures: List[str] = []
    losses = np.array([final_loss(m) for m in metas])
    loss = final_loss(h_meta)
    allowed = 5.0 * float(losses.std(ddof=1)) if np.ptp(losses) else 0.0
    centre = float(losses.mean()) if np.ptp(losses) else float(losses[0])
    if not abs(loss - centre) <= allowed:
        failures.append(f"final loss {loss!r}: {abs(loss - centre):.3g} from the base mean, allowed {allowed:.3g}")
    listed = []
    for key in sorted(set(metas[0]) - set(IGNORED_FIELDS)):
        a = metas[0].get(key)
        if h_meta.get(key) == a:
            continue
        decision = not is_numeric_field(key) and key not in ("members", "total_trees")
        if decision and all(m.get(key) == a for m in metas):
            failures.append(f"{key}: all base runs {str(a)[:200]} != head {str(h_meta.get(key))[:200]}")
        else:
            listed.append(key)
    return failures, [f"differs, not blocking: {listed}"] if listed else []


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
    wanted = {"stored": (2, 3), "default": (5,)}.get(args.rule)
    if wanted and len(args.base) not in wanted:
        sys.exit(f"the {args.rule} rule needs {' or '.join(map(str, wanted))} base runs")

    def cells(run: Path) -> "set[str]":
        return {p.stem for p in run.glob("*.json") if p.stem not in NOT_CELLS}

    names = cells(args.base[0])
    # A second head of the default rule holds only the cells that are run again.
    missing = names ^ cells(args.head[0])
    if not names or missing:
        sys.exit(f"base and head ran different cells: {sorted(missing)}")
    failed = 0
    for name in sorted(names):
        heads = [h for h in args.head if (h / f"{name}.json").exists()]
        notes: List[str] = []
        if args.rule == "stored":
            failures, notes = compare_stored(name, args.base, heads[0])
        elif args.rule == "default":
            results = [compare_default(name, args.base, h) for h in heads]
            failures, notes = min(results, key=lambda r: bool(r[0]))
        else:
            failures = compare_cell(name, args.base, heads[0], args.rule)
        failed += bool(failures)
        for line in failures:
            print(f"{name}: {line}")
        for line in notes:
            print(f"{name}: note: {line}")
    print(f"{len(names) - failed} of {len(names)} cells pass")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
