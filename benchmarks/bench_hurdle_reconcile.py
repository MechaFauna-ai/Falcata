"""Does reconciling independent sign models help? (https://github.com/MechaFauna-ai/Falcata/issues/1069).

Trains a signed hurdle model on real data (binary models for y > 0 and y < 0, L2 models for the two magnitudes, several
seeds) and compares, on held-out groups, the raw heads, both reconciliation policies and a joint three-class model that
uses the same magnitude models. Reports the three-class Brier score, sign calibration, R^2 and run times, with paired
bootstrap intervals over groups (days or eras).

    python benchmarks/bench_hurdle_reconcile.py airline --data <store>/gbm-bench/airline.data.bz2 --cache <dir>
    python benchmarks/bench_hurdle_reconcile.py numerai --data <store>/gbm-bench/cache/numerai

airline: arrival delay in minutes, clipped to [-60, 180]; every 40th flight; features known before departure. 4.3% of
the delays are exactly zero, so the two sign probabilities nearly exhaust the mass.
numerai: the main target minus 0.5, half of it exactly zero, with a weak signal.
"""

import argparse
import bz2
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import falcata as flc

AIRLINE_COLUMNS = [
    "Year", "Month", "DayofMonth", "DayofWeek", "CRSDepTime", "CRSArrTime", "UniqueCarrier", "FlightNum",
    "ActualElapsedTime", "Origin", "Dest", "Distance", "Diverted", "ArrDelay",
]  # fmt: skip


def load_airline(path, cache):
    """Return features, signed target, day id and a train/valid/test label per row, split by day."""
    sample = Path(cache) / "airline_every40.csv"
    if not sample.exists():
        partial = sample.with_suffix(".partial")
        with bz2.open(path, "rb") as src, open(partial, "wb") as dst:
            dst.writelines(line for i, line in enumerate(src, start=1) if i % 40 == 7)
        partial.rename(sample)
    df = pd.read_csv(sample, header=None, names=AIRLINE_COLUMNS)
    day = df.Year * 10000 + df.Month * 100 + df.DayofMonth
    y = df.ArrDelay.clip(-60, 180).to_numpy(np.float64)
    X = df.drop(columns=["ActualElapsedTime", "Diverted", "ArrDelay"])
    for col in ("UniqueCarrier", "Origin", "Dest"):
        X[col] = X[col].astype("category").cat.codes
    days, group = np.unique(day.to_numpy(), return_inverse=True)
    part = np.random.default_rng(0).choice(3, size=len(days), p=[0.6, 0.15, 0.25])[group]
    params = {"learning_rate": 0.1, "num_leaves": 127, "feature_fraction": 0.8, "min_data_in_leaf": 100}
    return X.to_numpy(np.float32), y, group, part, params


def load_numerai(path):
    """Return the same for 80 training, 20 validation and 40 test eras."""
    meta = json.loads((Path(path) / "meta.json").read_text())
    shape = (meta["n_rows"], meta["n_features"])
    X = np.memmap(Path(path) / "X.f32.mem", dtype=np.float32, mode="r", shape=shape)
    y, era = np.load(Path(path) / "y.npy"), np.load(Path(path) / "era_codes.npy")
    rng = np.random.default_rng(0)
    fit_eras = rng.choice(np.unique(era[: meta["train_end"] - 200_000]), size=100, replace=False)
    test_eras = rng.choice(np.unique(era[meta["test_start"] :]), size=40, replace=False)
    label = np.full(int(era.max()) + 1, -1)
    label[fit_eras[:80]], label[fit_eras[80:]], label[test_eras] = 0, 1, 2
    part = label[era]
    part[meta["train_end"] :][part[meta["train_end"] :] != 2] = -1
    rows = np.flatnonzero((part >= 0) & np.isfinite(y))
    params = {"learning_rate": 0.03, "num_leaves": 31, "feature_fraction": 0.1, "min_data_in_leaf": 1000}
    return X[rows], y[rows].astype(np.float64) - 0.5, era[rows], part[rows], params


def fit_heads(X, y, part, extra, params, seeds, rounds):
    """Train one head per seed with early stopping; return test predictions (rows, seeds[, classes]) and seconds."""
    use = ~np.isnan(y)
    train = flc.Dataset(X[use & (part == 0)], y[use & (part == 0)], params={"device_type": "cuda", "verbose": -1})
    valid = flc.Dataset(X[use & (part == 1)], y[use & (part == 1)], reference=train)
    X_test, preds, trees = X[part == 2], [], []
    start = time.perf_counter()
    for seed in range(seeds):
        p = {**params, **extra, "seed": seed, "device_type": "cuda", "bagging_fraction": 0.8, "bagging_freq": 1}
        p["verbose"] = -1
        stop = flc.early_stopping(50, verbose=False)
        model = flc.train(p, train, num_boost_round=rounds, valid_sets=[valid], callbacks=[stop])
        trees.append(model.best_iteration)
        preds.append(model.predict(X_test))
    print(f"  {extra['objective']}: {time.perf_counter() - start:.1f} s, best iterations {trees}", flush=True)
    return np.stack(preds, axis=1), time.perf_counter() - start


def calibration_error(prob, event, bins=20):
    """Return the expected calibration error over equal-count bins."""
    parts = np.array_split(np.argsort(prob, kind="stable"), bins)
    return sum(len(i) * abs(prob[i].mean() - event[i].mean()) for i in parts) / len(prob)


def fit(args, path):
    """Train every head and store its test predictions."""
    X, y, group, part, params = (
        load_airline(args.data, args.cache) if args.dataset == "airline" else load_numerai(args.data)
    )
    print(args.dataset, X.shape, "rows per split", np.bincount(part), "negative/zero/positive",
          np.round([(y < 0).mean(), (y == 0).mean(), (y > 0).mean()], 4))  # fmt: skip

    def heads(target, **extra):
        return fit_heads(X, target, part, extra, params, args.seeds, args.rounds)

    seconds = {}
    p_pos, seconds["binary y > 0"] = heads((y > 0).astype(float), objective="binary")
    p_neg, seconds["binary y < 0"] = heads((y < 0).astype(float), objective="binary")
    mag_pos, seconds["magnitude y > 0"] = heads(np.where(y > 0, y, np.nan), objective="regression")
    mag_neg, seconds["magnitude y < 0"] = heads(np.where(y < 0, -y, np.nan), objective="regression")
    joint, seconds["joint three-class"] = heads(np.sign(y) + 1, objective="multiclass", num_class=3)
    direct, seconds["direct L2"] = heads(y, objective="regression")
    np.savez(path, p_pos=p_pos, p_neg=p_neg, mag_pos=np.maximum(mag_pos, 0), mag_neg=np.maximum(mag_neg, 0),
             joint=joint, direct=direct, y=y[part == 2], group=group[part == 2], seconds=json.dumps(seconds))  # fmt: skip
    print("training and prediction seconds:", {k: round(v, 1) for k, v in seconds.items()}, "load", os.getloadavg())


def score(data):
    """Reconcile the stored heads under every policy; print a table and JSON."""
    p_pos, p_neg, mag_pos, mag_neg, joint, direct = (
        data[k] for k in ("p_pos", "p_neg", "mag_pos", "mag_neg", "joint", "direct")
    )
    yt, gt = data["y"], data["group"]
    onehot = np.stack([yt < 0, yt == 0, yt > 0], axis=1).astype(float)
    results = {
        "independent": flc.reconcile_hurdle(p_pos, p_neg, mag_pos, mag_neg, policy="report"),
        "mean preserving": flc.reconcile_hurdle(p_pos, p_neg, mag_pos, mag_neg, policy="mean_preserving"),
        "proportional": flc.reconcile_hurdle(p_pos, p_neg, mag_pos, mag_neg, policy="proportional"),
        "joint three-class": flc.reconcile_hurdle(joint[:, :, 2], joint[:, :, 0], mag_pos, mag_neg, policy="report"),
    }
    base = results["independent"]
    affected = base.masses[:, 1] < 0
    totals = base.masses[:, 0] + base.masses[:, 2]
    print(f"excess: {base.excess_count} of {len(yt)} rows ({affected.mean():.4%}), max {base.max_excess:.6f}, "
          f"mean on those rows {(totals[affected] - 1).mean() if affected.any() else 0:.6f}")  # fmt: skip

    _, day = np.unique(gt, return_inverse=True)
    sst = (yt - yt.mean()) ** 2
    weights = np.random.default_rng(1).multinomial(
        day.max() + 1, np.full(day.max() + 1, 1 / (day.max() + 1)), size=2000
    )

    def resampled(values):
        return weights @ np.bincount(day, weights=values)

    rows = resampled(np.ones_like(yt))
    resampled_sst = resampled(yt**2) - resampled(yt) ** 2 / rows

    table = []
    for name, res in results.items():
        brier = ((res.masses - onehot) ** 2).sum(axis=1)
        sse = (res.signed_mean - yt) ** 2
        base_brier = ((base.masses - onehot) ** 2).sum(axis=1)
        base_sse = (base.signed_mean - yt) ** 2
        table.append({
            "method": name,
            "brier": brier.mean(),
            "brier_affected": brier[affected].mean() if affected.any() else None,
            "brier_diff": (brier - base_brier).mean(),
            "brier_diff_ci": np.percentile(resampled(brier - base_brier) / rows, [2.5, 97.5]).tolist(),
            "ece_pos": calibration_error(res.masses[:, 2], onehot[:, 2]),
            "ece_neg": calibration_error(res.masses[:, 0], onehot[:, 0]),
            "ece_zero": calibration_error(res.masses[:, 1], onehot[:, 1]),
            "r2": 1 - sse.sum() / sst.sum(),
            "r2_diff": (base_sse - sse).sum() / sst.sum(),
            "r2_diff_ci": np.percentile(resampled(base_sse - sse) / resampled_sst, [2.5, 97.5]).tolist(),
        })  # fmt: skip
    print(pd.DataFrame(table).to_string(index=False, float_format="{:.6f}".format))
    direct_r2 = 1 - ((direct.mean(axis=1) - yt) ** 2).sum() / sst.sum()
    print(f"direct L2 regression, for context: R^2 {direct_r2:.6f}")
    out = {
        "table": table,
        "seconds": json.loads(str(data["seconds"])),
        "excess": [base.excess_count, base.max_excess],
        "direct_r2": direct_r2,
    }
    print(json.dumps(out))
    time_reconcile([p_pos, p_neg, mag_pos, mag_neg])


def time_reconcile(heads, repeats=9):
    """Print the median and range of one call per policy, on the CPU and, when CuPy is installed, on CUDA."""
    places = {"cpu": heads}
    try:
        import cupy  # noqa: PLC0415

        places["cuda"] = [cupy.asarray(h) for h in heads]
    except ImportError:
        print("no CuPy: CUDA not timed")
    for place, arrays in places.items():
        for policy in ("report", "mean_preserving", "proportional"):
            flc.reconcile_hurdle(*arrays, policy=policy)
            ms = []
            for _ in range(repeats):
                start = time.perf_counter()
                flc.reconcile_hurdle(*arrays, policy=policy)
                ms.append(1000 * (time.perf_counter() - start))
            print(f"reconcile {arrays[0].shape} {place} {policy}: median {np.median(ms):.2f} ms, "
                  f"range {min(ms):.2f}-{max(ms):.2f}")  # fmt: skip
    print("load", os.getloadavg())


def main():
    """Train the heads (or reuse the stored ones), then score every method."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["airline", "numerai"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default=".", help="reused between runs; use one directory per data source")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--fit-only", action="store_true", help="train and store the heads in --cache, do not score")
    args = ap.parse_args()
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    heads = Path(args.cache) / f"heads_{args.dataset}_seeds{args.seeds}_rounds{args.rounds}.npz"
    if args.fit_only or not heads.exists():
        fit(args, heads)
    if not args.fit_only:
        score(np.load(heads))


if __name__ == "__main__":
    main()
