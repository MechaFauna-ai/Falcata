#!/bin/bash
# Nightly GPU gate suite, run by cron on the developer's own machine.
#
# This replaces the "GPU Gates Nightly" GitHub workflow. A self-hosted runner
# LISTENS for jobs GitHub sends it, which is why GitHub advises against pairing
# one with a public repository: a fork's pull request can try to execute on the
# host. Cron inverts the direction -- this machine pulls the repo and runs the
# gates itself, so there is no inbound execution path at all.
#
# Must run inside a strict gpuq job (submit --exclusive, bounded timeout).
# The scheduler is the sole idle/contention authority; no per-step idle guard.
# Direct execution without daemon-provided job/context is rejected.
# FALCATA_PERF_BASELINE may select staged history, published by the parent only
# after daemon completion confirms the strict job stayed clean.
# FALCATA_PERF_SEED_RUNS=1(default)..3 explicitly repeats bench+perf only.
#
# Logs: ~/.cache/falcata-gates/nightly-YYYY-MM-DD.log (30 kept)
# Exit: 0 all gates passed, 125 unresolved CUDA timeout (stop), other non-zero
# for ordinary failures (the log names the failed step).
set -u -o pipefail

REPO="${FALCATA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOGDIR="$HOME/.cache/falcata-gates"
NIGHTLY_WINDOW="$(date +%F)"
LOG="$LOGDIR/nightly-$NIGHTLY_WINDOW.log"
VENV="$REPO/.gates-venv/bin/python"
mkdir -p "$LOGDIR"

# Machine-local data locations. The gate scripts default to repo-relative paths
# so they stay runnable on any checkout; this box keeps the real caches outside
# the repo, so point them at the actual copies here rather than in tracked code.
export FALCATA_BENCH_CACHE="${FALCATA_BENCH_CACHE:-$HOME/Documents/exaboost-bench/data/cache}"
export FALCATA_NUMERAI_V53="${FALCATA_NUMERAI_V53:-$HOME/Documents/numerai/data/1226_int8nan.dataset}"

log() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
# A failed build is a hard stop: every later gate tests its artifact.
# Reserved gate status 125 also stops the suite on unresolved CUDA timeout.
abort() { log "ABORT: $*"; echo "ABORTED: $*" > "$LOGDIR/last-status"; exit 1; }
# Ordinary gate failures are recorded and the suite carries on. Stopping at the first one
# meant a single known-failing fuzz spec hid the canonical md5 locks, the bench
# tier and the perf gate every single night -- the gates most likely to catch a
# real regression were the ones never reached.
FAILED_STEPS=""
fail() { log "FAIL: $*"; FAILED_STEPS="$FAILED_STEPS
  - $*"; }

exec 2>>"$LOG"
log "=== nightly gates start ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null))"

# A readable daemon log is required even when empty. Never create it here or
# infer cleanliness from timing, desktop processes, or a missing file.
if [[ ! "${GPUQ_JOB_ID:-}" =~ ^[1-9][0-9]*$ ]] || [ -z "${GPUQ_CONTENTION_LOG:-}" ]; then
  abort "strict gpuq context required: GPUQ_JOB_ID and GPUQ_CONTENTION_LOG"
fi
if [ ! -f "$GPUQ_CONTENTION_LOG" ] || [ ! -r "$GPUQ_CONTENTION_LOG" ] || ! cat "$GPUQ_CONTENTION_LOG" >/dev/null; then
  abort "strict gpuq contention log is missing or unreadable: $GPUQ_CONTENTION_LOG"
fi
PERF_SEED_RUNS="${FALCATA_PERF_SEED_RUNS:-1}"
case "$PERF_SEED_RUNS" in
  1|2|3) ;;
  *) abort "FALCATA_PERF_SEED_RUNS must be 1, 2 or 3" ;;
esac
PERF_BASELINE="${FALCATA_PERF_BASELINE:-$LOGDIR/bench_baseline.json}"
log "policy=strict-gpuq job=$GPUQ_JOB_ID contention_log=$GPUQ_CONTENTION_LOG baseline=$PERF_BASELINE seed_runs=$PERF_SEED_RUNS perf_gate_schema=1 warn=4% fail=8% repeat=2"

cd "$REPO" || abort "repo not found at $REPO"

# Only test what is pushed: a dirty tree means a human is mid-edit, and a
# nightly verdict on uncommitted work is not reproducible.
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  log "SKIP: working tree dirty (uncommitted changes) -- nothing to verify"
  echo "SKIPPED: dirty tree" > "$LOGDIR/last-status"
  # Exit 0 (this is not a failure) but poison the token: nothing was verified,
  # so the next submit must not be suppressed as "already covered".
  if [ -n "${GPUQ_JOB_ID:-}" ] && command -v gpuq >/dev/null 2>&1; then
    gpuq token "skipped-dirty-$(date +%s)" || true
  fi
  exit 0
fi
if git fetch --quiet origin; then
  git merge --ff-only --quiet origin/master 2>>"$LOG" || log "WARN: no fast-forward to origin/master; testing local HEAD"
else
  log "WARN: git fetch failed; testing local HEAD"
fi
log "testing $(git rev-parse --short HEAD)"
# The queue recorded a token at dispatch; this is the exact commit we ended up
# on after the fast-forward above, so it supersedes it.
if [ -n "${GPUQ_JOB_ID:-}" ] && command -v gpuq >/dev/null 2>&1; then
  gpuq token "$(git rev-parse HEAD)" || true
fi

# Every step has its own time limit, so that a hung one cannot use up the job's
# budget and leave the later steps unrun. TERM first, KILL 30s later. The limit
# of a gate with its own CUDA deadline (lattice, perf gate: 1800s) lies above
# that deadline, so the gate cleans up and returns 125, which stops the night.
bounded() { local limit="$1"; shift; timeout --kill-after=30 "$limit" "$@"; }

step() {  # step <name> <limit seconds> <command...>
  local name="$1" limit="$2" rc started=$SECONDS; shift 2
  log "-> $name"
  bounded "$limit" "$@" >>"$LOG" 2>&1
  rc=$?
  # 124 is timeout's TERM; 137 after the limit is its KILL.
  if [ "$rc" -eq 124 ] || { [ "$rc" -eq 137 ] && ((SECONDS - started >= limit)); }; then
    fail "$name: exceeded its ${limit}s time limit"
    return 1
  fi
  if [ "$rc" -eq 125 ]; then
    fail "$name: UNRESOLVED_CUDA_TIMEOUT (exit 125)"
    log "ABORT: unresolved CUDA timeout; remaining nightly gates not run"
    { echo "UNRESOLVED_CUDA_TIMEOUT (exit 125)"; echo "$FAILED_STEPS"; } > "$LOGDIR/last-status"
    exit 125
  fi
  if [ "$rc" -ne 0 ]; then
    fail "$name"
    return 1
  fi
  return 0
}

log "-> build CUDA wheel"
bounded 1800 bash tests/gates/ci_build.sh >>"$LOG" 2>&1 || abort "build CUDA wheel"
step "lattice (FALCATA_VERIFY=1)" 2400 env FALCATA_VERIFY=1 "$VENV" tests/gates/lattice.py --check
step "selective equivalence" 600 "$VENV" tests/gates/selective_equivalence.py --seeds 32 --rounds 30
step "fuzz (45 min, corpus first)" 3600 "$VENV" tests/gates/fuzz.py --minutes 45
step "validation scoring" 600 "$VENV" tests/gates/valid_metric.py
step "FALB python plumbing" 600 "$VENV" tests/gates/falb_python.py
# No FALCATA_LIB here: the gate resolves the shared object the venv's freshly
# installed falcata loads, which is the artifact ci_build.sh above produced.
step "FALB binary roundtrip" 600 "$VENV" tests/gates/falb_roundtrip.py
step "FALB frozen-fixture compat" 600 "$VENV" tests/gates/falb_compat.py
step "FALB writer-byte golden" 600 "$VENV" tests/gates/falb_golden.py
step "FALB parser fuzz" 600 "$VENV" tests/gates/falb_fuzz.py --seconds 120
# The Python suite on CUDA. GH CI runs the same tests on CPU; hosted runners
# have no GPU, so this is the only place the CUDA half executes. --forked keeps
# failures independent: a CUDA context error is sticky, and in one process a
# single bug turns into a cascade that hides everything after it.
step "python suite (CUDA)" 5000 env TASK=cuda "$VENV" -m pytest tests/python_package_test tests/c_api_test \
  -q --forked --timeout=900 -p no:cacheprovider
# The C++ (GoogleTest) suite and the distributed CLI tests, against a CUDA
# build. GH CI runs both on a CPU build; this is the shipped configuration, and
# the only place the test binary's CUDA device link is exercised at all.
step "cpp + distributed (CUDA)" 1200 env FALCATA_GATES_PYTHON="$VENV" bash tests/gates/cpp_suite.sh
step "import parity: xgboost" 600 "$VENV" tests/gates/import_xgboost.py
step "import parity: catboost" 600 "$VENV" tests/gates/import_catboost.py
step "fixedpoint tree-emission" 600 "$VENV" tests/gates/canonical.py numerai-treecount
step "canonical md5 locks" 900 "$VENV" tests/gates/canonical.py all
# Runs against every binary dataset this machine has, because the defect it
# guards (a sampled column served from the wrong bin encoding) only appears on
# data carrying sparse-encoded columns -- no synthetic shape reproduces it.
# --require-sparse-dataset: this box always has a numerai round on disk; if
# none is found the throughput assertion silently degrades to synthetic-only,
# which is exactly the blind spot that let the 21358be8 regression ship.
step "sparse column view" 600 "$VENV" tests/gates/sparse_column_view.py --require-sparse-dataset
# Nibble-packed device columns: a broken nibble read collapses signal rather
# than moving a digit, so the contracts are prediction-level (see the gate's
# docstring on why an md5 assertion would be noise here).
step "nibble packed columns" 600 "$VENV" tests/gates/nibble_validate.py
# Stale-candidate resurrection class (best-split sync reductions): trains in
# the budget-limited tiny-gain regime and asserts leaf_weight == leaf_count,
# no sub-floor leaves, bit-exact text AND falb-binary round trips, and exact
# per-leaf occupancy when the training matrix is routed through the
# serialized model. This is the CUDA fixedpoint production path.
step "leaf integrity + round trip" 900 "$VENV" tests/gates/leaf_integrity.py
# Extra recovery passes check the bench again but share the same nightly window.
# A failed bench must not let stale results seed history. The parent owns staged
# history publication after the whole strict job finishes without contention.
for ((perf_pass=1; perf_pass<=PERF_SEED_RUNS; perf_pass++)); do
  log "perf history pass $perf_pass/$PERF_SEED_RUNS"
  repeat_option=()
  if ((perf_pass > 1)); then
    repeat_option=(--recovery-repeat)
  fi
  if step "bench tier" 900 "$VENV" tests/gates/bench_tier.py --out tests/gates/bench_results.json; then
    step "perf gate" 2400 "$VENV" tests/gates/perf_gate.py --gpuq-strict \
      --results tests/gates/bench_results.json \
      --baseline-file "$PERF_BASELINE" --nightly-window "$NIGHTLY_WINDOW" "${repeat_option[@]}" --warn-pct 4 --fail-pct 8 --record
  fi
done

if [ -n "$FAILED_STEPS" ]; then
  log "=== GATES FAILED:$FAILED_STEPS"
  { echo "FAILED $(git rev-parse --short HEAD)"; echo "$FAILED_STEPS"; } > "$LOGDIR/last-status"
  find "$LOGDIR" -name 'nightly-*.log' -mtime +30 -delete 2>/dev/null
  exit 1
fi
log "=== ALL GATES PASSED"
echo "PASSED $(git rev-parse --short HEAD)" > "$LOGDIR/last-status"
find "$LOGDIR" -name 'nightly-*.log' -mtime +30 -delete 2>/dev/null
exit 0
