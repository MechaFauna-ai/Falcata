# Notes for coding agents

## Architecture: the C++/CUDA core is the product

Falcata is a C++ and CUDA library with a C ABI. Every other language is a
second-class citizen: a thin convenience layer over that ABI.

- **Implement features in the core.** Algorithms, training and prediction
  logic, orchestration (ensembles, cross-validation, resampling, selection,
  compression), numeric loops and data transforms belong in `src/` (C++, with
  CUDA kernels under `src/**/cuda/`) and are declared in `include/Falcata/`.
- **Expose them through the C API.** Every capability a user can reach must be
  reachable from `include/Falcata/c_api.h` (`FLC_*` functions, documented with a
  Doxygen block like their neighbours). Extend an existing entry point when that
  fits; add an `...Ex` variant rather than changing a published signature.
- **Bindings only bind.** The Python package (`python-package/`), the R package,
  SWIG/Java and the CLI may convert and validate arguments, choose defaults,
  provide scikit-learn-style ergonomics, and turn results into native objects
  of their language. They must not contain algorithmic logic that another
  binding would have to re-implement. A useful test: could an R or C user get
  the same result without copying code out of the Python package? If not, the
  logic is in the wrong layer.
- **CUDA first, with CPU parity.** Falcata is a GPU library first. Build every
  feature (objectives, metrics, sampling, training, prediction) as a
  GPU-optimized CUDA path, with a CPU fallback. Do not add a feature for the CPU
  only. Ship both paths in the same pull request and keep their results
  consistent (exact where the existing tests demand it).
- **Avoid copies between GPU and CPU memory at all costs.** Keep data on the
  device from the first upload to the final result. In particular, do not copy
  row-sized data (scores, gradients, row indices) per tree, per level or per
  evaluation: compute on the device and read back only the final scalars.
- **No silent CPU fallback.** If something still has to run on the CPU while
  `device_type=cuda`, log a warning and file an issue for the CUDA version.
  Existing cases, such as the CPU-only metrics (#1078) and GOSS (#1079), are
  debt, not precedent.
- **Existing Python-side logic is debt, not precedent.** Some features
  (for example the `DiverseEnsemble` orchestration in
  `python-package/falcata/diverse_ensemble.py`) still do real work in Python.
  Do not extend that pattern: put new logic in C++ and, where practical, move
  the code you touch down into the core.

Why: Falcata's value is low-latency, low-overhead training and inference. Logic
in a binding is slower, gets duplicated (or goes missing) across languages, and
cannot be used by C/C++ callers or embedded deployments.

## Comparing Falcata with other systems

Before you run, publish or repeat a comparison with AutoGluon, FLAML or any other
AutoML system, read "Comparing against other AutoML systems" in
[benchmarks/README.md](benchmarks/README.md). The rule most easily broken: **every
system must optimise the same metric it is ranked by**, with the same time limit
and hardware. Record results through `benchmarks/fair_comparison.py`, which
refuses to tabulate runs made under different rules, and do not write "beats"
unless its interval excludes zero. If an existing table breaks these rules, say so
instead of quoting it.

## Building and testing

- Lint and format with the repository's own configuration:
  `pre-commit run --all-files` (`uvx pre-commit ...` if pre-commit is not
  installed). CI's style job is the reference.
- CUDA builds default to `USE_WERROR=ON`, which passes nvcc
  `-Werror all-warnings`: any extra local warning flag fails the build unless
  you also configure with `-DUSE_WERROR=OFF`.
- CUDA tests in `tests/python_package_test/` are skipped unless `TASK=cuda` is
  set in the environment.
- Default CUDA histograms accumulate with floating-point atomics, so two CUDA
  runs can differ in the last bits (and, rarely, flip a near-tied split). Tests
  that assert exact parity between two CUDA trainings pin
  `cuda_plan="auto,nonquant_deterministic:on"`.
