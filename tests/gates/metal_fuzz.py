"""Fuzzer for training on Metal: random data, settings and changes in the middle of training.

Every case trains the same Booster four times: on Metal (twice, with different thread counts), on Metal with
gradients from the host (FALCATA_METAL_GPU_ROUNDS=0) and on the CPU, and checks that

  1. training works and predictions are finite;
  2. the two Metal runs give the same model, bit for bit (GOSS on the CPU depends on the number of threads, so there
     both runs use the same);
  3. the scores that training kept (for the training and a validation set) are those of the model's trees;
  4. GPU rounds fit as well as gradients from the host, and for L2, whose gradients are the same numbers on both
     sides, grow the same trees on the same rows until two splits tie;
  5. Metal's training loss is not far behind the CPU's. Not checked for extra_trees, whose random thresholds differ
     between the two, and for "fair", where Metal is behind on large labels with or without GPU rounds.

Checks 4 and 5 compare a second and a third data seed before they fail, as single models differ by luck.

Usage:
  python tests/gates/metal_fuzz.py --minutes 30 [--seed N]
  python tests/gates/metal_fuzz.py --case SEED      # one case, as printed by a failure
"""

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CASES_PER_WORKER = 40
WORKER_TIMEOUT_S = 900


def sample_case(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    def pick(*options: Any) -> Any:
        return options[int(rng.integers(len(options)))]

    objective = pick(
        "regression", "regression", "regression", "binary", "binary", "multiclass", "multiclassova", "huber", "fair",
        "poisson", "gamma", "tweedie", "cross_entropy", "l1", "quantile",
    )  # fmt: skip
    rounds = int(pick(5, 12, 25, 40))
    log_link = objective in ("poisson", "gamma", "tweedie")  # large steps make these diverge on every device
    p: Dict[str, Any] = {
        "objective": objective,
        "learning_rate": float(pick(0.05, 0.1, 0.1, 0.1) if log_link else pick(0.05, 0.1, 0.3, 0.5)),
        "min_data_in_leaf": int(pick(1, 1, 5, 20, 100)),
        "min_sum_hessian_in_leaf": float(pick(1e-3, 1e-3, 1.0)),
        "max_bin": int(pick(3, 15, 63, 255, 255, 255, 511)),
        "lambda_l2": float(pick(0.0, 1.0, 10.0)),
        "seed": int(rng.integers(1000)),
    }
    if objective in ("multiclass", "multiclassova"):
        p["num_class"] = int(pick(2, 3, 7, 25))
    if rng.random() < 0.6:
        p["max_depth"] = int(pick(1, 2, 4, 6, 8, 10, 12, 13))
        p["num_leaves"] = min(4096, 2 ** p["max_depth"])
        if rng.random() < 0.3:
            p["num_leaves"] = max(2, p["num_leaves"] * 2 // 3)
    else:
        p["max_depth"] = int(pick(-1, -1, 7))
        p["num_leaves"] = int(pick(2, 7, 31, 90, 255))
    extras: List[Tuple[float, Dict[str, Any]]] = [
        (0.35, {"bagging_fraction": float(pick(0.1, 0.5, 0.632, 0.9)), "bagging_freq": int(pick(1, 1, 2, 5))}),
        (0.2, {"feature_fraction": float(pick(0.3, 0.7))}),
        (0.2, {"feature_fraction_bynode": float(pick(0.3, 0.7))}),
        (0.05, {"feature_fraction_bylevel": 0.6}),
        (0.1, {"lambda_l1": 0.5}),
        (0.1, {"min_gain_to_split": 0.1}),
        (0.07, {"max_delta_step": 0.5}),
        (0.07, {"path_smooth": 5.0}),
        (0.07, {"extra_trees": True}),
        (0.05, {"use_missing": False}),
        (0.05, {"zero_as_missing": True}),
        (0.07, {"quant_mode": str(pick("stochastic", "fixedpoint"))}),
        (0.05, {"boosting": "dart"}),
    ]
    for chance, extra in extras:
        if rng.random() < chance:
            p.update(extra)
    if p.get("quant_mode") and p["max_bin"] > 255:
        p["max_bin"] = 255
    if objective == "binary" and rng.random() < 0.3:
        p.update(pick({"is_unbalance": True}, {"scale_pos_weight": 7.0}, {"sigmoid": 0.6}))
    if objective == "binary" and "bagging_freq" in p and rng.random() < 0.4:
        p.update({"pos_bagging_fraction": 0.9, "neg_bagging_fraction": 0.25})
    if "bagging_freq" not in p and p.get("boosting") != "dart" and rng.random() < 0.25:
        p.update(
            {
                "data_sample_strategy": "goss",
                "top_rate": float(pick(0.1, 0.3)),
                "other_rate": float(pick(0.0, 0.1, 0.3)),
            }
        )
    ops: Dict[int, List[Any]] = {}
    if rounds > 5 and p.get("boosting") != "dart" and rng.random() < 0.45:
        for _ in range(int(rng.integers(1, 5))):
            at = int(rng.integers(1, rounds))
            ops.setdefault(at, []).append(
                pick(
                    ["rollback"], ["rollback"], ["host"], ["host"], ["eval"], ["add_valid"], ["model"],
                    ["reset", {"learning_rate": 0.07}], ["reset", {"lambda_l2": 3.0}], ["reset", {"num_leaves": 20}],
                    ["reset", {"bagging_fraction": 0.4, "bagging_freq": 3}], ["reset", {"bagging_freq": 0}],
                )
            )  # fmt: skip
    return {
        "seed": seed,
        "n": int(pick(1, 2, 60, 700, 1023, 1025, 4096, 5000, 20000, 65537, 130000)) if rng.random() < 0.9 else 1100000,
        "m": int(pick(1, 3, 10, 10, 40, 400)),
        "num_cat": int(pick(0, 0, 0, 1, 3)),
        "nan": float(pick(0.0, 0.0, 0.1, 0.6)),
        "zeros": float(pick(0.0, 0.0, 0.5, 0.97)),
        "integers": bool(rng.random() < 0.25),
        "weighted": bool(rng.random() < 0.3),
        "zero_weights": bool(rng.random() < 0.2),
        "init_score": bool(rng.random() < 0.1),
        "imbalance": bool(rng.random() < 0.25),
        "rounds": rounds,
        "params": p,
        "ops": {str(k): v for k, v in sorted(ops.items())},
    }


def shrink_cost(case: Dict[str, Any]) -> Dict[str, Any]:
    """Keep every case to a few seconds on the CPU."""
    p = case["params"]
    if case["n"] * case["m"] > 5_000_000:
        case["m"] = max(1, 5_000_000 // case["n"])
    classes = p.get("num_class", 1)
    if case["n"] * classes * case["rounds"] > 12_000_000:
        case["rounds"] = max(4, 12_000_000 // (case["n"] * classes))
        case["ops"] = {k: v for k, v in case["ops"].items() if int(k) < case["rounds"]}
    return case


def make_data(case: Dict[str, Any], data_seed: int) -> Tuple[Any, ...]:
    rng = np.random.default_rng([case["seed"], data_seed])
    n, m = case["n"], case["m"]
    X = rng.standard_normal((n, m)).astype(np.float32)
    if case["integers"]:
        X = np.round(X * 3)
    X[rng.random((n, m), dtype=np.float32) < case["zeros"]] = 0
    beta = rng.standard_normal(m) / np.sqrt(min(m, 10)) * (np.arange(m) < 10)
    signal = X @ beta + 0.3 * rng.standard_normal(n)
    if m > 2:
        signal += X[:, 0] * X[:, 1]
    cats = list(range(min(case["num_cat"], m)))
    for c in cats:
        codes = rng.integers(0, [3, 40, 200][c % 3], n)
        signal = signal + np.sin(codes * 1.7)
        X[:, c] = codes
    X[rng.random((n, m), dtype=np.float32) < case["nan"]] = np.nan
    objective = case["params"]["objective"]
    if objective in ("multiclass", "multiclassova"):
        k = case["params"]["num_class"]
        cut = np.linspace(0.8 if case["imbalance"] else 0.0, 1.0, k + 1)[1:-1] if k > 2 else [0.5]
        y = np.digitize(signal, np.quantile(signal, cut))
    elif objective == "binary":
        y = signal > np.quantile(signal, 0.99 if case["imbalance"] else 0.5)
    elif objective in ("poisson", "tweedie"):
        y = rng.poisson(np.exp(np.clip(signal, -3, 3)))
    elif objective == "gamma":
        y = np.exp(np.clip(signal, -3, 3))
    elif objective == "cross_entropy":
        y = 1 / (1 + np.exp(-signal))
    else:
        y = signal * (1000.0 if case["imbalance"] else 1.0)
    y = np.asarray(y, dtype=np.float32)
    w = rng.uniform(0.1, 4.0, n).astype(np.float32) if case["weighted"] else None
    if w is not None and case["zero_weights"] and n > 10:
        w[rng.random(n) < 0.2] = 0
    init = None
    if case["init_score"]:
        init = rng.standard_normal(n * case["params"].get("num_class", 1)) * 0.1
    return X, y, w, init, cats


def metric_of(objective: str) -> str:
    return {
        "regression": "l2", "binary": "binary_logloss", "multiclass": "multi_logloss", "multiclassova": "multi_logloss",
        "l1": "l1",
    }.get(objective, objective)  # fmt: skip


class Unsupported(Exception):
    """The case asks for something that training refuses."""


def train(
    case: Dict[str, Any], data: Tuple[Any, ...], device: str, host_gradients: bool = False, threads: int = 6
) -> Dict[str, Any]:
    import falcata as flc

    X, y, w, init, cats = data
    metric = metric_of(case["params"]["objective"])
    params = {**case["params"], "device_type": device, "num_threads": threads, "verbosity": -1, "metric": metric}
    env = "FALCATA_METAL_GPU_ROUNDS"

    def dataset(rows: slice, reference: Any = None) -> Any:
        k = params.get("num_class", 1)
        start = None if init is None else init.reshape(k, -1)[:, rows].reshape(-1)
        return flc.Dataset(
            X[rows], y[rows], weight=None if w is None else w[rows], init_score=start, categorical_feature=cats,
            reference=reference, free_raw_data=False,
        )  # fmt: skip

    valid_rows = slice(0, max(1, len(y) // 3))
    os.environ[env] = "0" if host_gradients else "1"
    train_set = dataset(slice(None))
    booster = flc.Booster(params, train_set)
    booster.add_valid(dataset(valid_rows, train_set), "v0")
    num_valid = 1
    for i in range(case["rounds"]):
        for op in case["ops"].get(str(i), []):
            if op[0] == "rollback":
                if booster.current_iteration() > 1:
                    booster.rollback_one_iter()
            elif op[0] == "host":
                os.environ[env] = "0"
            elif op[0] == "eval":
                booster.eval_train()
            elif op[0] == "add_valid":
                booster.add_valid(dataset(valid_rows, train_set), f"v{num_valid}")
                num_valid += 1
            elif op[0] == "model":
                booster.model_to_string()
            elif op[0] == "reset":
                booster.reset_parameter(op[1])
        booster.update()
        os.environ[env] = "0" if host_gradients else "1"
    raw = booster.predict(X, raw_score=True, device="cpu")
    evals = {name: value for name, _, value, _ in booster.eval_train() + booster.eval_valid()}
    return {
        "raw": raw, "evals": evals, "trees": booster.num_trees(), "booster": booster, "loss": evals["training"],
        "text": booster.model_to_string().split("\nparameters:")[0],
    }  # fmt: skip


def own_loss(case: Dict[str, Any], data: Tuple[Any, ...], raw: np.ndarray, rows: slice) -> Optional[float]:
    """The metric from predictions, for the objectives with a simple one."""
    _, y, w, init, _ = data
    objective, p = case["params"]["objective"], case["params"]
    raw = raw.reshape(len(y), -1)
    if init is not None:
        raw = raw + init.reshape(raw.shape[1], -1).T
    raw, y, w = raw[rows], y[rows].astype(np.float64), None if w is None else w[rows]
    if w is not None and w.sum() <= 0:
        return None
    if objective == "regression":
        row = (raw[:, 0] - y) ** 2
    elif objective == "l1":
        row = np.abs(raw[:, 0] - y)
    elif objective == "binary":
        row = np.logaddexp(0, -np.where(y > 0, 1.0, -1.0) * p.get("sigmoid", 1.0) * raw[:, 0])
        row = np.minimum(row, -np.log(1e-15))  # as the metric does
    elif objective == "multiclass":
        row = np.logaddexp.reduce(raw, axis=1) - raw[np.arange(len(y)), y.astype(int)]
    else:
        return None
    return float(np.average(row, weights=w))


def splits_of(result: Dict[str, Any]) -> List[List[Tuple[Any, ...]]]:
    """Per tree: path, feature, rows, threshold and gain of every split, parents first."""
    trees = []
    for info in result["booster"].dump_model()["tree_info"]:
        splits, todo = [], [("", info["tree_structure"])]
        while todo:
            path, node = todo.pop()
            if "split_index" in node:
                where = (path, node["split_feature"], node["internal_count"], node["threshold"], node["default_left"])
                splits.append((where, node["split_gain"]))
                todo += [(path + "R", node["right_child"]), (path + "L", node["left_child"])]
        trees.append(splits)
    return trees


def first_real_difference(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[str]:
    """Where two models part ways, unless it is at two splits with the same gain."""
    for i, (s, t) in enumerate(zip(splits_of(a), splits_of(b))):
        for (x, gain_x), (y, gain_y) in zip(s, t):
            if x != y:
                tie = x[0] == y[0] and x[2] == y[2] and abs(gain_x - gain_y) <= 1e-4 * abs(gain_y) + 1e-9
                return None if tie else f"tree {i}: {x} gains {gain_x:.9g}, with host gradients {y} {gain_y:.9g}"
        if len(s) != len(t):
            return f"tree {i}: {len(s)} splits, with host gradients {len(t)}"
    return None


def one_data_seed(case: Dict[str, Any], data_seed: int) -> Tuple[List[str], List[str]]:
    """Failures that count at once, and those that luck can explain."""
    import falcata as flc

    data = make_data(case, data_seed)
    try:
        cpu = train(case, data, "cpu")
    except flc.basic.FalcataError as exc:
        raise Unsupported(str(exc)) from exc
    hard, soft = [], []
    gpu = train(case, data, "metal")
    goss = case["params"].get("data_sample_strategy") == "goss"
    again = train(case, data, "metal", threads=6 if goss else 2)
    host = train(case, data, "metal", host_gradients=True)
    if not np.isfinite(gpu["raw"]).all():
        hard.append("predictions are not finite")
    if not np.isfinite(list(gpu["evals"].values())).all():
        hard.append(f"metrics are not finite: {gpu['evals']}")
    if gpu["text"] != again["text"]:
        hard.append("two runs differ")
    for name, rows in (("training", slice(None)), ("v0", slice(0, max(1, case["n"] // 3)))):
        mine = own_loss(case, data, gpu["raw"], rows)
        if mine is not None and abs(mine - gpu["evals"][name]) > 1e-5 * abs(mine) + 1e-7:
            hard.append(f"{name}: kept scores give {gpu['evals'][name]:.9g}, the model's trees {mine:.9g}")
    if gpu["trees"] != host["trees"] and not goss:
        soft.append(f"{gpu['trees']} trees, with host gradients {host['trees']}")
    scale = max(own_start_loss(case, data), abs(cpu["loss"]))
    # On the host, trees of a few rows grow on the CPU, which draws the features of a node in another way.
    few_rows = case["n"] * case["params"].get("bagging_fraction", 1.0) < 200
    if (
        case["params"]["objective"] == "regression"
        and not goss
        and not (few_rows and "feature_fraction_bynode" in case["params"])
    ):
        difference = first_real_difference(gpu, host)
        if difference:
            hard.append(difference)
    fair = case["params"]["objective"] == "fair"  # its tiny hessians on large labels make models differ a lot
    compare = [("host gradients", host, 0.5 if fair else 0.02 + 0.05 * goss)]
    # Gradients of a few levels (quant_mode) and large steps make models differ a lot as well.
    if not case["params"].get("extra_trees") and not fair and case["params"].get("quant_mode", "none") == "none":
        compare.append(("the CPU", cpu, 0.05))
    for name, other, tolerance in compare:
        if gpu["loss"] > other["loss"] + tolerance * scale + 1e-9:
            soft.append(f"loss {gpu['loss']:.6g}, with {name} {other['loss']:.6g} (scale {scale:.4g})")
    return hard, soft


def own_start_loss(case: Dict[str, Any], data: Tuple[Any, ...]) -> float:
    """A yardstick for losses: about that of a constant model."""
    y = data[1].astype(np.float64)
    objective = case["params"]["objective"]
    if objective in ("regression", "l1", "quantile"):
        return float(np.var(y)) if objective == "regression" else float(np.std(y))
    return float(np.log(case["params"].get("num_class", 2)))


def check_case(case: Dict[str, Any]) -> List[str]:
    try:
        hard, soft = one_data_seed(case, 0)
    except Unsupported as exc:
        return [f"SKIP {str(exc)[:150]}"]
    if hard or not soft:
        return hard + soft
    # Other draws of features and rows, too: with the same ones, luck repeats itself.
    repeats = [one_data_seed({**case, "params": {**case["params"], "seed": 7 + s}}, s) for s in (1, 2)]
    if any(h for h, _ in repeats):
        return soft + [x for h, _ in repeats for x in h]
    return soft if all(s for _, s in repeats) else []


def worker(first: int, count: int) -> None:
    for seed in range(first, first + count):
        case = shrink_cost(sample_case(seed))
        print("CASE", json.dumps(case), flush=True)
        try:
            result = check_case(case)
        except Exception as exc:
            result = [f"{type(exc).__name__}: {exc}"]
        print("RESULT", json.dumps(result), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=int(time.strftime("%Y%m%d")))
    ap.add_argument("--case", type=int)
    ap.add_argument("--worker", type=int, nargs=2, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        worker(*args.worker)
        return 0
    if args.case is not None:
        worker(args.case, 1)
        return 0
    deadline = time.time() + 60 * args.minutes
    seed, cases, skipped, failures = args.seed * 100000, 0, 0, 0
    while time.time() < deadline:
        command = [sys.executable, os.path.abspath(__file__), "--worker", str(seed), str(CASES_PER_WORKER)]
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, timeout=WORKER_TIMEOUT_S, check=False
            )  # fmt: skip
            out, end = done.stdout, f"exit code {done.returncode}: {done.stderr[-500:]}"
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            end = "timeout"
        case, finished = "", 0
        for line in out.splitlines():
            if line.startswith("CASE "):
                case = line[5:]
            elif line.startswith("RESULT "):
                finished += 1
                result = json.loads(line[7:])
                if result and result[0].startswith("SKIP"):
                    skipped += 1
                elif result:
                    failures += 1
                    print(f"FAIL {result}\n  {case}", flush=True)
                case = ""
        if finished < CASES_PER_WORKER:
            failures += 1
            finished += 1
            print(f"FAIL worker ended early ({end})\n  {case}", flush=True)
        cases += finished
        seed += finished
        print(f"{cases} cases, {skipped} refused by training, {failures} failures", flush=True)
    if cases == skipped:
        print("no case was trained")
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
