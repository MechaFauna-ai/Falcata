# Installation

## Prebuilt Python Wheels (Linux x86_64)

For most Python users on Linux x86_64, installing Falcata requires no compiler and no local CUDA toolkit:

```bash
pip install falcata
```

### GPU & Driver Requirements

The prebuilt Linux x86_64 wheel is compiled with **CUDA 13** and embeds native GPU code for compute capabilities **`sm_75` through `sm_120`**:

| Architecture | Compute Capability | Example GPUs |
| --- | --- | --- |
| Turing | `sm_75` | T4, RTX 20xx |
| Ampere | `sm_80`, `sm_86` | A100, A10, RTX 30xx |
| Ada Lovelace | `sm_89` | L4, L40S, RTX 40xx |
| Hopper | `sm_90` | H100, H200 |
| Blackwell | `sm_100`, `sm_120` | B100, B200, RTX 50xx |

- **Driver requirement**: an NVIDIA driver supporting CUDA 13 (**R580 or newer**).
- **Older GPUs (Pascal `sm_6x`, Volta `sm_70`)**: CUDA 13 drops support for architectures below `sm_75`. The prebuilt wheel fails fast on those devices; build from source with a CUDA 12.x toolkit instead.
- **Python versions**: Python **3.10 through 3.14**. **`numpy>=1.21.3` is the sole required runtime dependency** (`scipy` is imported lazily only when sparse matrices are used; `narwhals` was removed in 1.4.0).
- **Linux ARM64 & Jetson support**: Source builds support Linux ARM64 for CPU and CUDA, including Jetson Orin (`sm_87`) and Jetson Thor (`sm_110` with `compute_110` PTX via `CMakeLists.txt` / `tools/build-release-wheel.sh` when supported by `nvcc`). On native `ubuntu-24.04-arm`, CI runs the Python, C API, C++, and distributed test suites on CPU, and runs compile-only CUDA 13 checks targeting `sm_110` (`110-real`) and `sm_120` (`120-real`); `sm_87` and `compute_110` PTX are supported by the build scripts but not compiled in CI.

---

## Optional Extras

Falcata keeps its base install lightweight (only `numpy`). Install optional integrations as needed:

```bash
pip install "falcata[multigpu]"      # nvidia-nccl-cu12 for num_gpu > 1 (Linux only)
pip install "falcata[scikit-learn]"  # FalcataRegressor / FalcataClassifier / FalcataRanker
pip install "falcata[pandas]"        # pandas DataFrame support
pip install "falcata[polars]"        # polars DataFrame support
pip install "falcata[arrow]"         # pyarrow Table zero-copy support
pip install "falcata[scipy]"         # scipy.sparse matrix support
pip install "falcata[dask]"          # DaskFalcata* distributed estimators
pip install "falcata[plotting]"      # matplotlib + graphviz plotting helpers
```

Combine multiple extras in one command, for example:

```bash
pip install "falcata[scikit-learn,pandas,arrow,multigpu]"
```

!!! note "Multi-GPU NCCL wheel (Linux only)"
    Single-node multi-GPU training (`num_gpu > 1`) is supported on **Linux only** (Windows CUDA builds are single-GPU only; Apple Silicon macOS uses single-GPU Metal). On Linux, `num_gpu > 1` dynamically loads `libnccl.so.2` via `dlopen` at runtime (it is never statically linked). Installing `falcata[multigpu]` provides `nvidia-nccl-cu12`; an NCCL 2.x wheel such as `nvidia-nccl-cu13` or a system `libnccl.so.2` on the library search path also works. If `libnccl.so.2` is missing, Falcata logs a warning and falls back to single-GPU training.

---

## Building from Source

On platforms without a prebuilt wheel (or with `pip install --no-binary falcata falcata`), `scikit-build-core` builds the native C++/CUDA library from source.

### Prerequisites

- **CUDA Toolkit** ≥ 11.0 (for CUDA builds; CUDA 12.x for Pascal/Volta, CUDA ≥ 12.8 for Blackwell `sm_120`, and for CUDA 13 builds **CUDA ≥ 13.3** recommended — CMake refuses 13.0 due to a compiler fault that crashes training on `sm_120`, and warns that 13.1 and 13.2 are not tested for this crash)
- **CMake** ≥ 3.28
- **C++17 compiler** (GCC, Clang, or MSVC; on macOS, an Apple Silicon Mac (M1 or newer) is required, and macOS 26+ for `std::to_chars`/`std::from_chars` floating-point support)
- **Python** ≥ 3.10

All third-party C++ dependencies are vendored in the source distribution. Starting in 1.4.0, vendored `nanoarrow` has been removed in favor of self-contained C++17 Arrow C Data / Stream helpers.

### Targeting Specific GPU Architectures

By default, the build queries `nvidia-smi` for the GPUs installed on the build host and compiles native SASS for each detected architecture plus PTX for the newest one. If no GPU is visible (for example inside a Docker build stage), CMake compiles for every architecture the toolkit supports, which takes significantly longer.

To target specific architectures explicitly:

```bash
# Examples: RTX 5090 = 120, RTX 4090 = 89, H100 = 90, A100 = 80, T4 = 75
pip install falcata \
  --no-binary falcata \
  --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=89
```

Multiple architectures can be semicolon-separated (e.g., `80;89;90;120`).

### Apple Silicon (macOS Metal)

On macOS, Falcata requires Apple Silicon (M1 or newer; Intel Macs are not supported). With AppleClang, CMake enables the native Metal GPU backend (`USE_METAL=ON`) by default — only macOS Command Line Tools and Homebrew `cmake`/`libomp`/`ninja` are needed (no Xcode IDE or offline `xcrun metal` toolchain):

```bash
brew install cmake libomp ninja

# Build and install the Python package with Metal enabled (default on Apple Silicon)
sh build-python.sh install --metal
# For a CPU-only macOS build instead:
# sh build-python.sh install --nometal
```

See the [Apple Silicon (Metal) Guide](../guides/apple-silicon-metal.md) for complete usage, feature coverage, `FALCATA_METAL_*` environment variables, and benchmarks.

### Windows (CUDA, Single-GPU)

CUDA builds and runs on Windows (single-GPU only; `USE_NCCL` is `OFF` on Windows because NVIDIA NCCL has no official Windows distribution). Use the Ninja generator from an *x64 Native Tools Command Prompt for VS* (so `nvcc` finds `cl.exe`), then install the Python package against the compiled DLL:

```console
cmake -B build -S . -G Ninja -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
sh ./build-python.sh install --precompile
```

Use Ninja rather than the Visual Studio generator; if `nvcc` rejects your MSVC version as unsupported, add `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler`.

### CPU-Only Build

Falcata defaults to `USE_CUDA=ON` in source builds. To compile a portable CPU-only build without a CUDA toolkit:

```bash
pip install falcata \
  --no-binary falcata \
  --config-settings=cmake.define.USE_CUDA=OFF
```

!!! note "Removed backends (1.3.0)"
    The legacy OpenCL (`USE_GPU`) and HIP/ROCm backends have been removed. Passing `device_type="gpu"` logs a deprecation warning and routes to `device_type="cuda"`.

---

## Building from a Git Checkout

### Python Package

```bash
git clone https://github.com/MechaFauna-ai/Falcata.git
cd Falcata

# Build and install the Python package using the helper script
CUDAARCHS=89 sh build-python.sh install
```

### Shared Library & CLI (`lib_falcata` + `falcata`)

```bash
cmake -B build -S . \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
```

This produces the shared library (`lib_falcata.so` / `lib_falcata.dylib` / `lib_falcata.dll`) and the `falcata` CLI executable.

### CMake Build Options

| Option | Default | Description |
| --- | --- | --- |
| `USE_CUDA` | `OFF` (CMake) / `ON` (Python `pyproject.toml`) | Enable CUDA-accelerated training and prediction. |
| `USE_METAL` | `ON` (AppleClang on macOS `arm64`) / `OFF` (other compilers/platforms) | Enable native Apple Silicon Metal GPU training and prediction. |
| `USE_OPENMP` | `ON` | Enable OpenMP CPU multithreading. |
| `USE_MPI` | `OFF` | Enable MPI-based distributed training. |
| `USE_NCCL` | `ON` (Linux) / `OFF` (Windows) | Enable multi-GPU CUDA support (`num_gpu > 1`, dynamically loads `libnccl.so.2` at runtime when `USE_CUDA=ON`). Setting `OFF` builds single-GPU only. |
| `USE_SWIG` | `OFF` | Generate Java SWIG bindings. |
| `BUILD_CLI` | `ON` | Build the `falcata` command-line executable in addition to `lib_falcata`. |
| `BUILD_STATIC_LIB` | `OFF` | Build a static library instead of a shared library. |
| `BUILD_CPP_TEST` | `OFF` | Build GoogleTest C++ unit tests. |
| `INSTALL_HEADERS` | `ON` | Install public headers under `CMAKE_INSTALL_PREFIX`. |
| `USE_DEBUG` | `OFF` | Build in Debug mode. |
| `USE_SANITIZER` | `OFF` | Enable AddressSanitizer/UBSan flags. |
| `USE_WERROR` | `ON` | Treat compiler warnings as errors. |
| `USE_TIMETAG` | `OFF` | Output internal phase timing tags. |
| `USE_CCACHE` | `ON` (CMake) / `OFF` (Python/R package builds) | Compile through `ccache` (≥ 4.8) when found; ignored on MSVC. |
| `USE_PCH` / `USE_PCH_LIB` | Auto / `OFF` | Precompiled headers for C++ tests / library objects. |
| `FALCATA_CUDA_LINEINFO` | `ON` | Embed CUDA `-lineinfo` for Nsight profiling. |
| `FALCATA_USE_FAST_LINKER` | Auto | Use `mold` or `lld` on Linux when available. |
| `FALCATA_SPLIT_DWARF` | `OFF` | Emit `-gsplit-dwarf` for faster Debug links on Linux. |

*(Developers benchmarking extra non-default `predict_ilp` CUDA predictor kernels can pass the preprocessor macro `-DFALCATA_PREDICT_DEBUG_KERNELS` via compiler flags.)*

For building release wheels across an explicit architecture list, `tools/build-release-wheel.sh` respects the `FALCATA_WHEEL_ARCHS` environment variable.

---

## Versioning & Nightly Builds

Falcata follows **Intended Effort Versioning (EffVer)** (`{major}.{minor}.{patch}`), independent of LightGBM's version numbers:

- **`major`**: upgrades requiring significant migration effort.
- **`minor`**: may include small or targeted breaking changes (such as model-changing fixes or dependency updates).
- **`patch`**: drop-in bug-fix releases.

Unreleased builds from `master` append `.99` (e.g., `1.5.0.99`) so they sort newer than the previous release and older than the next.
