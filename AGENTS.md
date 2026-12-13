# Falcata Engineering & Agent Guidelines

## Architecture: C++ / CUDA Core and C ABI

Falcata is a **C++ and CUDA** library. **Python is strictly a thin wrapper** for Python users.

- **Core lives in C++ and CUDA** (`include/Falcata/`, `src/`): all algorithms, training/inference engines, numerical solvers, OOB scoring and permutation importance, ensemble stacking/blending, sampling primitives, and canonical template/recipe registries MUST be implemented in C++ and/or CUDA.
- **The C ABI is the single boundary** (`include/Falcata/c_api.h`, `src/c_api*.cpp`): every language wrapper (Python, R, CLI, and any future bindings) calls into `lib_falcata` exclusively through exported `FLC_*` C API functions.
- **No core functionality in Python** (`python-package/falcata/`): Python modules should only handle ergonomic argument validation, NumPy/ctypes marshaling, and lightweight wrapper objects — never core numerical loops, tree/model JSON parsing, metric computation, or duplicated registries.

## Build & Verification

- Build native C++/CUDA changes with `-DUSE_CUDA=ON -DUSE_WERROR=ON`.
- When adding new `.cpp` translation units under `src/`, register them in both `CMakeLists.txt` and `R-package/src/Makevars.in` / `R-package/src/Makevars.win.in`.
- Keep all `#pragma omp parallel` directives annotated with explicit `num_threads(...)`.
- Run `pre-commit` hooks (`cpplint`, `cmakelint`, `ruff`, `mypy`, `typos`, `check-omp-pragmas`) and unit tests (including CPU vs CUDA parity tests where applicable) before pushing.
