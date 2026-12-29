#!/usr/bin/env bash
# Build the release wheel (CUDA 13): prebuilt CUDA binary with a cubin for each
# architecture family users train on (sm_75 upward) plus compute_120 PTX, which
# the driver JIT-compiles on a newer GPU than the list covers (once; the driver
# caches the result), and compute_110 PTX on aarch64 when nvcc supports sm_110
# for forward-compatibility on sm_11x Tegra derivatives. CheckCUDADeviceSupportsThisBuild
# warns on such a device and fails with an actionable error, pointing at the
# sdist, on one older than sm_75.
# Run inside a manylinux container for a publishable platform tag; see the
# release checklist.
#
#   --print-archs        print resolved CMAKE_CUDA_ARCHITECTURES list and exit
#   FALCATA_WHEEL_ARCHS  override the architecture list
#   FALCATA_DIST_DIR     override the output dist directory (default: dist)
set -euo pipefail
PRINT_ARCHS=0
if [ "$#" -gt 0 ]; then
  if [ "$#" -eq 1 ] && [ "$1" = "--print-archs" ]; then
    PRINT_ARCHS=1
  else
    echo "ERROR: unknown arguments: $* (supported: --print-archs)" >&2
    exit 2
  fi
fi
HERE="$(cd "$(dirname "$0")/.." && pwd)"
# CUDA 13 cannot emit pre-Turing code (sm_50..sm_72), so the list starts at 75.
# Cubins are upward-compatible within a major: 80/86/89 cover all Ampere and
# Ada, 100 covers sm_100 (B200/GB200) and sm_103 (GB300), 120 covers RTX 50xx and sm_121.
# Pascal/Volta (P100, GTX 10xx, V100) users build from source with CUDA 12.x.
# Size-mode fatbin compression keeps the cubins compressed in the library
# (about 7% of their raw size); the driver decompresses a module when it
# loads it.
NVCC_BIN=""
if [ -n "${CUDACXX:-}" ]; then
  if command -v python3 >/dev/null 2>&1; then
    NVCC_BIN="$(python3 -c 'import os, shlex; p = shlex.split(os.environ["CUDACXX"]); print(p[0] if p else "")')"
  else
    read -r -a CUDACXX_PARTS <<< "$CUDACXX"
    NVCC_BIN="${CUDACXX_PARTS[0]:-}"
  fi
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
elif [ -x /usr/local/cuda/bin/nvcc ]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
  export CUDACXX="$NVCC_BIN"
fi

MACHINE="$(uname -m)"
if [ -n "${FALCATA_WHEEL_ARCHS:-}" ]; then
  ARCHS="$FALCATA_WHEEL_ARCHS"
elif [ "$MACHINE" = "aarch64" ]; then
  # Jetson Orin (sm_87) and Thor (sm_110; neither other major-version cubins nor compute_120 PTX run on sm_11x).
  # Probe nvcc --list-gpu-code so CUDA 12.8/12.9 toolkits without sm_110 still succeed while loud-failing if nvcc
  # itself is missing or broken; emit 110-virtual PTX for forward-compatibility on sm_11x Tegra derivatives.
  if [ -z "$NVCC_BIN" ]; then
    echo "ERROR: nvcc not found (set CUDACXX or PATH) while resolving aarch64 wheel architectures" >&2
    exit 1
  fi
  if ! GPU_CODES="$("$NVCC_BIN" --list-gpu-code)"; then
    echo "ERROR: ${NVCC_BIN} --list-gpu-code failed" >&2
    exit 1
  fi
  SM110_ARCHS=""
  if printf '%s\n' "$GPU_CODES" | grep -Eq '(^|[[:space:]])sm_110([[:space:]]|$)'; then
    SM110_ARCHS="110-real;110-virtual;"
  else
    echo "WARNING: ${NVCC_BIN} does not list sm_110; wheel will not support Jetson Thor (sm_11x)" >&2
  fi
  ARCHS="75-real;80-real;86-real;87-real;89-real;90-real;100-real;${SM110_ARCHS}120-real;120-virtual"
else
  ARCHS="75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual"
fi
if [ "$PRINT_ARCHS" -eq 1 ]; then
  printf '%s\n' "$ARCHS"
  exit 0
fi
# The last step lists the device code of the finished wheel with cuobjdump. Look for it before the build. It must come
# from the CUDA 13 toolkit that builds the library: older ones cannot read compressed fatbins.
if [ -z "$NVCC_BIN" ]; then
  echo "ERROR: nvcc not found (set CUDACXX or PATH)" >&2
  exit 1
fi
NVCC_RESOLVED="$(command -v "$NVCC_BIN" 2>/dev/null || printf '%s' "$NVCC_BIN")"
CUOBJDUMP="$(dirname "$NVCC_RESOLVED")/cuobjdump"
if [ ! -x "$CUOBJDUMP" ]; then
  echo "ERROR: cuobjdump not found at ${CUOBJDUMP}; it is needed to check the wheel's device code." >&2
  echo "Install it from the same CUDA toolkit as nvcc (package cuda-cuobjdump-13-3 for CUDA 13.3)." >&2
  exit 1
fi
RAW_DIST_DIR="${FALCATA_DIST_DIR:-$HERE/dist}"
mkdir -p "$RAW_DIST_DIR"
DIST_DIR="$(cd "$RAW_DIST_DIR" && pwd)"
VERSION="$(tr -d '[:space:]' < "$HERE/VERSION.txt")"

TMP_ROOT="$(mktemp -d)"
cleanup() { rm -rf "$TMP_ROOT"; }
trap cleanup EXIT

RAW_DIR="$TMP_ROOT/raw"
UNPACK_DIR="$TMP_ROOT/unpack"
CHECK_DIR="$TMP_ROOT/check"
mkdir -p "$RAW_DIR" "$UNPACK_DIR" "$CHECK_DIR"

cd "$HERE"
FALCATA_DIST_DIR="$RAW_DIR" \
  CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=${ARCHS} -DUSE_NCCL=ON -DFALCATA_CUDA_LINEINFO=OFF -DFALCATA_CUDA_FATBIN_COMPRESSION=size" \
  sh build-python.sh bdist_wheel --cuda

# manylinux tag + graft libgomp; libcuda comes from the user's driver
RAW_MATCHES=("$RAW_DIR"/falcata-"${VERSION}"-py3-none-linux_"${MACHINE}".whl)
if [ "${#RAW_MATCHES[@]}" -ne 1 ] || [ ! -f "${RAW_MATCHES[0]}" ]; then
  echo "ERROR: expected exactly one raw wheel for version ${VERSION} in ${RAW_DIR}" >&2
  exit 1
fi
RAW="${RAW_MATCHES[0]}"

REP_DIR="$TMP_ROOT/repaired"
mkdir -p "$REP_DIR"
auditwheel repair --exclude libcuda.so.1 "$RAW" -w "$REP_DIR/"
REPAIRED_MATCHES=("$REP_DIR"/falcata-"${VERSION}"-*manylinux*.whl)
if [ "${#REPAIRED_MATCHES[@]}" -ne 1 ] || [ ! -f "${REPAIRED_MATCHES[0]}" ]; then
  echo "ERROR: expected exactly one repaired manylinux wheel for version ${VERSION} in ${REP_DIR}" >&2
  exit 1
fi
REPAIRED="${REPAIRED_MATCHES[0]}"

# let the loader find nccl inside the nvidia wheel's install location.
# The manylinux images ship pip but not the wheel module, and without it the
# rpath below is never applied -- the wheel then loads no nccl.
python -c 'import wheel' 2>/dev/null || python -m pip install --quiet --user wheel
python -m wheel unpack "$REPAIRED" -d "$UNPACK_DIR"
LIB_MATCHES=("$UNPACK_DIR"/*/falcata/lib/lib_falcata.so)
if [ "${#LIB_MATCHES[@]}" -ne 1 ] || [ ! -f "${LIB_MATCHES[0]}" ]; then
  echo "ERROR: expected exactly one lib_falcata.so inside unpacked wheel" >&2
  exit 1
fi
LIB="${LIB_MATCHES[0]}"
OLD_RPATH=$(patchelf --print-rpath "$LIB")
# nccl for the multi-GPU dlopen (falcata[multigpu])
patchelf --set-rpath "${OLD_RPATH}:\$ORIGIN/../../nvidia/nccl/lib" "$LIB"

FINAL="$DIST_DIR/$(basename "$REPAIRED")"
rm -f "$FINAL"
python -m wheel pack "$UNPACK_DIR"/* -d "$DIST_DIR/"
if [ ! -f "$FINAL" ]; then
  echo "ERROR: packed wheel missing at $FINAL" >&2
  exit 1
fi

# Verify packaged METADATA version and VERSION.txt match VERSION.txt
# (uses explicit exceptions rather than assert so PYTHONOPTIMIZE=1 cannot skip checks)
python - "$FINAL" "$VERSION" <<'PY'
import sys, zipfile
whl, expected = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(whl) as zf:
    ver_txt = zf.read("falcata/VERSION.txt").decode().strip()
    meta_names = [n for n in zf.namelist() if n.endswith(".dist-info/METADATA")]
    if len(meta_names) != 1:
        raise SystemExit(f"ERROR: expected 1 METADATA, got {meta_names}")
    meta = zf.read(meta_names[0]).decode()
    meta_ver = next((l.split(":", 1)[1].strip() for l in meta.splitlines() if l.startswith("Version:")), "")
    if ver_txt != expected:
        raise SystemExit(f"ERROR: falcata/VERSION.txt={ver_txt!r} != {expected!r}")
    if meta_ver != expected:
        raise SystemExit(f"ERROR: METADATA Version={meta_ver!r} != {expected!r}")
PY

# Refuse to hand over a wheel that lacks SASS for any listed architecture (or
# the PTX of a -virtual entry): a build that quietly fell back to the build
# host's GPU would otherwise ship sm_120 only.
python -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract("falcata/lib/lib_falcata.so", sys.argv[2])' "$FINAL" "$CHECK_DIR"
ELF=$("$CUOBJDUMP" --list-elf "$CHECK_DIR/falcata/lib/lib_falcata.so") || {
  echo "ERROR: ${CUOBJDUMP} --list-elf failed on the library of $FINAL" >&2
  exit 1
}
PTX=$("$CUOBJDUMP" --list-ptx "$CHECK_DIR/falcata/lib/lib_falcata.so") || {
  echo "ERROR: ${CUOBJDUMP} --list-ptx failed on the library of $FINAL" >&2
  exit 1
}
MISSING=""
for a in $(echo "$ARCHS" | tr ';' ' '); do
  n="${a%%-*}"
  case "$a" in
    *-virtual) grep -q "\.sm_${n}\.ptx" <<< "$PTX" || MISSING="$MISSING compute_${n}(PTX)" ;;
    *-real) grep -q "\.sm_${n}\.cubin" <<< "$ELF" || MISSING="$MISSING sm_${n}" ;;
    *) grep -q "\.sm_${n}\.cubin" <<< "$ELF" || MISSING="$MISSING sm_${n}"
       grep -q "\.sm_${n}\.ptx" <<< "$PTX" || MISSING="$MISSING compute_${n}(PTX)" ;;
  esac
done
if [ -n "$MISSING" ]; then
  echo "ERROR: $FINAL is missing device code for:$MISSING (wanted ${ARCHS})" >&2
  exit 1
fi
echo "device code OK: SASS $(grep -o 'sm_[0-9a-z]*' <<< "$ELF" | sort -uV | tr '\n' ' ')PTX $(grep -o 'sm_[0-9a-z]*' <<< "$PTX" | sort -uV | tr '\n' ' ')"
du -h "$FINAL"
