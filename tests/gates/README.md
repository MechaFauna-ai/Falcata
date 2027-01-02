# Falcata regression gates

Per-commit and nightly GPU regression testing for the three failure classes
this project keeps hitting: silently invalid trees, quality regressions, and
perf regressions -- each surfacing only for specific (config x dataset-shape)
combinations.

These gates need a CUDA GPU, so they do NOT run in GitHub Actions: this is a
public repository, and a self-hosted runner would let a fork's pull request
execute code on the GPU host. They run locally instead -- the machine pulls the
repo and tests it, so nothing inbound can trigger execution.

## Per-commit (~10 min, run locally)

    bash tests/gates/ci_build.sh                       # CUDA wheel into .gates-venv
    .gates-venv/bin/python tests/gates/lattice.py --check

| Detector | Mechanism |
|---|---|
| invalid trees / silent behavior change | **md5 lattice**: 148 fingerprinted deterministic cells across 34 path-engineered dataset profiles (of 496 cells: 148 md5, 345 plan-flip equality, 3 metric; `lattice.py --list`); baselines in `md5_lattice.json` |
| plan decision changes the model | **equality cells**: every `cuda_plan` key flipped vs its base cell must be bit-identical |
| broken models | validity asserts in every cell: round-trip, finite preds, tree count |
| quality regression | metric recorded per cell; nondeterministic (non-quant / fp32) cells gate on metric floor with 2% tolerance |
| perf regression | `perf_gate.py`: perf-tracked cell times vs machine-local rolling median (warn +10%, fail +25%), recorded only on green runs |

**Re-baselining:** an intended behavior change (e.g. a tie-break fix) fails the
lattice by design. Re-baseline explicitly -- `lattice.py --update <cell-id> ...`
(or `--baseline` for everything) -- and commit the `md5_lattice.json` diff; the
diff review shows exactly which cells moved and is itself the review artifact.

**Route goldens (`route/*`).** 41 fingerprinted cells: 34 one per configuration
the complete CUDA device tree refused (the inventory rows of the
full-device-controller program, recorded on master 5bec2574), and seven more
linear-tree cells (device tree, categorical, bagging, GOSS, L1, path
smoothing, stump; linear leaf coefficients repeat bit for bit since the fixed-order gram
reduction). The inventory rows: deep and
memory-gated trees, binding leaf budgets, non-quantized, categorical, per-node
masks, interaction and monotone constraints, forests, vector leaves, the
unbatched finders and layouts, CEGB, forced splits, budget-limited linear
trees, stumps, graph churn, GOSS and leaf renewal. A PR that moves one of these
configurations onto the device controller, or deletes the host path that
serves it, must keep its md5. A PR that changes a model on purpose (CEGB
becomes level-wise: `route/r18-cegb`) re-baselines only its own cells and
names its PR number in the commit. A move that only renumbers nodes and leaves may re-record its cell the same way
if the trees match after renumbering (split feature, threshold, default direction, gain, counts, leaf values and
weights; internal values may differ by rounding) and predictions are bit-identical, both shown in the pull request.
#926 (`route/r14a-sparse`) is a precedent for such a re-recording:

    .gates-venv/bin/python tests/gates/lattice.py --update route/r18-cegb --only route/r18-cegb
    .gates-venv/bin/python tests/gates/lattice.py --check --only 'route/*'   # every route golden

Cell ids for `--update` and `--only` are fnmatch patterns. Two cell fields
serve these cells: `debug` (extra `FALCATA_DEBUG` tokens such as
`vramfree=1`; the cell runs alone in a worker) and `forced_splits` (a JSON
object written to a temporary `forcedsplits_filename`).

## Pre-merge speed gate (`speed_gate.py`, `pr_speed_watch.py`)

The perf gate below compares one nightly master run with a rolling median of earlier nights: it fires after a
regression has merged, and cells drift 4-8% from night to night, so a 3% regression never shows. The speed gate
measures each pull request before it merges, against the commit it branches from, in one quiet job:

| Step | What |
|---|---|
| shapes | `speed_cells.py`: the bench tier's covtype / year / Numerai (first 1M rows) cells, the production h60 sparse shape, six v6-like tree fits (3-16 classes, fixed-point, 63-6,000 columns with 7% NaN, feature fraction down to 0.033, bagging; generated once per machine) |
| timing | base and head builds alternate pair by pair, each run a fresh process; construct, booster create, trees and predict seconds, steady ms per iteration, host and device memory peaks, model md5 |
| statistics | per cell and stage the paired log ratio head/base: geometric-mean ratio, 95% t interval, one-sided p for "slower", Holm-adjusted over all tests; 5 pairs, up to 12 while an interval straddles the threshold |
| verdict | FAIL: at least 3% slower with adjusted p < 0.05, a memory peak 5% and 0.1 GB higher, or a failed run; INCONCLUSIVE, SLOWER (below 3%), SAME, FASTER otherwise; a changed model md5 is reported, never failed |
| record | results JSON (written before any statistics), markdown summary, one history line per gate run (`--history`): master commits are measured against their first parent, so the history holds one line per merged commit |

`pr_speed_watch.py poll`, run from a timer on the GPU host, lists open pull requests into master, builds base and
head (`ci_build.sh`, cached per commit) for those whose head branch is in this repository (forks are never built),
queues one strict `--exclusive` gpuq job per head commit and posts the verdict as the commit status
`falcata/speed` and one pull-request comment it keeps current. The gate scripts always run from master's checkout.
A pull request that changes no library input (src/, include/, python-package/, cmake/, CMakeLists.txt,
external_libs/) gets `success` without a run. Making `falcata/speed` a required status of master (branch
protection) is what makes "nothing merges without a speed verdict" hold; a maintainer can still merge past a
deliberate, explained trade-off.

    .gates-venv/bin/python tests/gates/speed_gate.py list           # cells and whether their data is here
    python tests/gates/speed_gate.py run --base A/bin/python --head B/bin/python --out r.json
    python tests/gates/speed_gate.py compare r.json --markdown r.md --history ~/.cache/falcata-gates/speed_history.jsonl
    python tests/gates/pr_speed_watch.py poll --dry-run             # what one timer pass would queue

## Nightly (`nightly_local.sh`, cron)

    crontab -l 2>/dev/null | grep -v nightly_local.sh > /tmp/ct
    echo "0 3 * * * "$(git rev-parse --show-toplevel)"/tests/gates/nightly_local.sh" >> /tmp/ct
    crontab /tmp/ct

Waits for a free GPU, fast-forwards to `origin/master` (skips entirely if the
tree is dirty), runs every tier below, and writes
`~/.cache/falcata-gates/nightly-<date>.log` plus a one-line `last-status`.

`FALCATA_NIGHTLY_PART` splits the run, so that only the timing needs a quiet
machine. `checks` builds and runs every gate that compares results, in any job
that has the whole card. `timed` runs the gates that compare speeds (the ratio
of the sparse column view, the bench tier and the speed gate) in a strict job, on
the build `checks` left in the checkout: it neither fetches nor builds. Unset runs
both in one strict job.

For one part the caller names the night's run in `FALCATA_NIGHTLY_RUN`; `timed`
refuses unless the checks of that run built the commit that is checked out. Each
part writes `last-status-<part>`. Every run first sets `last-status` to `RUNNING`;
it says `PASSED <commit>` only if one unsplit run, or both parts of one run,
passed that commit.

Each step has its own time limit (`step` in the script); a step that exceeds it
is recorded as failed and the next one runs. In the Python suite, a test that
passes its `--timeout` under `--forked` has its Python and native stacks printed
to the log and is killed, which counts as one failure (`tests/conftest.py`).

The Python suite runs in several pytest processes side by side
(`python_suite.py`), because one process leaves the card mostly idle. The test
files are split by the seconds in `python_suite_times.json`; a new file without a
record lands in the lightest group by itself. Files that measure wall time or card
memory are listed in `ALONE` there and run afterwards, one process with nothing
beside it. A test can skip itself because the others left too little card memory,
so every test skipped in a group runs again in that last process and its result
there counts. Each group is a session of its own, and what is left of it is killed
before anything else starts. The step fails unless every collected test ran
exactly once. A group's output is printed when all have ended.

The nightly speed gate checks construction, training, prediction where raw rows
are available, and the combined construction-plus-training time for each bench
cell. It compares the primary timing with the median of up to 20 earlier
published clean windows in the same timing context. After six such nights it
also reports a per-series 95% Student-t prediction interval on log timings,
converted to a relative shift band. The history is unpaired. A warning requires
the point estimate and lower bound to exceed 4%. Failure requires both to
exceed 8% on two eligible nights in succession, with all three confirmations
on the second night above the same threshold. One batch of up to three retries
serves all regressed series of a cell. The log shows the primary timing and
each confirmation separately.

A nightly date counts once. Recovery repetitions and undated legacy values do
not increase the reference count. During warm-up the gate records eligible
primaries without a performance verdict. The strict-job parent publishes
history only after the job finishes cleanly. Start a new performance epoch
when sustained host drift makes earlier timings incomparable.

- `FALCATA_VERIFY=1` lattice sweep: ingestion fast paths self-verify
  byte-for-byte against their reference implementations.
- `fuzz.py`: seeded random (shape, dtype, NaN/sparsity) x (tree shape, quant
  mode, plan flips, objective) specs; checks validity, quant-mode determinism
  (train twice -> identical md5), and tolerant CPU-vs-CUDA metric parity.
  Failures print a `--spec` repro; promote real bugs into `fuzz_corpus.json`
  so they rerun first, forever.

## Convention: every fast-path escape gets a mechanism gate

When a fast path grows an escape hatch or fallback condition, the same commit
adds an assertion that the fast path still engages on the workload it was
built for -- as an on/off throughput RATIO (fast path vs `cuda_plan`-disabled)
on a real dataset, not an absolute time. Ratios of two arms in the same run
cancel clock/thermal drift, and they catch the failure absolute baselines are
worst at: the optimization silently un-shipping itself while everything stays
green. Precedent: 21358be8's per-tree sparse-column fallback fired on ~99% of
trees at `feature_fraction` 0.15 (-27% trees/s on the production numerai
shape) and no gate noticed; `sparse_column_view.py`'s packed-vs-gather ratio
plus the `bench/numerai-h60-sparse` trend cell are the pair that now covers
it -- mechanism ratio for the sharp edge, absolute trend for everything else.

## Shared GPU

The runner box's GPU is shared with training jobs. Every GPU step starts with
`gpu_guard.py`, which waits for a sustained idle window (default: >=8 GB free,
<=20% util for 15 s) and exits distinctly ("GPU busy", exit 3) on timeout --
rerun the workflow later; nothing runs on a busy GPU.

## Local usage

```bash
bash tests/gates/ci_build.sh          # venv + CUDA wheel (ccache if present)
.gates-venv/bin/python tests/gates/lattice.py --list     # show the matrix
python3 tests/gates/gpu_guard.py && \
  .gates-venv/bin/python tests/gates/lattice.py --check  # run the gates
```
