"""Judge a head run of ``record.py`` against base runs.

    python compare.py --base B1 [B2 B3] --head H --rule exact|tolerance|base-spread
    python compare.py speed --base B1.json B2.json ... --head H1.json H2.json ...

``exact``: every array and field is equal (processor with fixed settings, and the
deterministic card setting without linear-tree or neural members).
``tolerance``: member models, out-of-fold columns, folds and decisions are equal;
blended predictions, weights and losses may differ by 1e-10 x max(1, largest
absolute raw margin of the base).
``base-spread``: needs three base runs; equal when they agree, else head may
differ from the first base run by at most twice the largest base-to-base
difference.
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
    runs = [load(b, name) for b in bases]
    arrays, meta = runs[0]
    h_arrays, h_meta = load(head, name)
    failures = []
    if set(arrays) != set(h_arrays):
        failures.append(f"arrays differ: {sorted(set(arrays) ^ set(h_arrays))}")
    margin = max((float(np.nanmax(np.abs(v))) for k, v in arrays.items() if k.endswith("pred_raw")), default=1.0)
    scale = 1e-10 * max(1.0, margin)

    def allowed(key: str, values: List[np.ndarray], exact_under_tolerance: bool) -> float:
        if rule == "base-spread":
            return 2.0 * max((max_diff(a, b) for a, b in combinations(values, 2)), default=0.0)
        if rule == "tolerance" and not exact_under_tolerance:
            return scale
        return 0.0

    for key in sorted(set(arrays) & set(h_arrays)):
        diff = max_diff(arrays[key], h_arrays[key])
        limit = allowed(key, [r[0][key] for r in runs if key in r[0]], key in EXACT_ARRAYS)
        if diff > limit:
            failures.append(f"{key}: differs by {diff:.3g}, allowed {limit:.3g}")
    for key in sorted((set(meta) | set(h_meta)) - set(IGNORED_FIELDS)):
        a, b = meta.get(key), h_meta.get(key)
        if a == b:
            continue
        if is_numeric_field(key):
            diff = max_diff(numbers(a), numbers(b))
            limit = allowed(key, [numbers(r[1].get(key)) for r in runs], exact_under_tolerance=False)
            if diff > limit:
                failures.append(f"{key}: differs by {diff:.3g}, allowed {limit:.3g}")
        elif rule != "base-spread" or all(r[1].get(key) == a for r in runs):
            # A decision or a member model may differ only where the base runs differ too.
            failures.append(f"{key}: base {str(a)[:200]} != head {str(b)[:200]}")
    return failures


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
    parser.add_argument("--rule", choices=["exact", "tolerance", "base-spread"], default="exact")
    args = parser.parse_args()
    if args.mode == "speed":
        sys.exit(compare_speed(args.base, args.head))
    if args.rule == "base-spread" and len(args.base) != 3:
        sys.exit("base-spread needs three base runs")
    head = args.head[0]
    names = sorted(p.stem for p in args.base[0].glob("*.json") if p.stem not in NOT_CELLS)
    missing = set(names) ^ {p.stem for p in head.glob("*.json") if p.stem not in NOT_CELLS}
    if not names or missing:
        sys.exit(f"base and head ran different cells: {sorted(missing)}")
    failed = 0
    for name in names:
        failures = compare_cell(name, args.base, head, args.rule)
        failed += bool(failures)
        for line in failures:
            print(f"{name}: {line}")
    print(f"{len(names) - failed} of {len(names)} cells pass")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
