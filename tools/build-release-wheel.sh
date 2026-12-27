#!/usr/bin/env bash
# Build the release wheel (CUDA 13): prebuilt CUDA binary with a cubin for each
# architecture family users train on (sm_75 upward) plus compute_120 PTX, which
# the driver JIT-compiles on a newer GPU than the list covers (once; the driver
# caches the result). CheckCUDADeviceSupportsThisBuild warns on such a device and
# fails with an actionable error, pointing at the sdist, on one older than sm_75.
# Run inside a manylinux container for a publishable platform tag; see the
# release checklist.
#
#   FALCATA_WHEEL_ARCHS  override the architecture list
#   FALCATA_DIST_DIR     override the output dist directory (default: dist)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
# CUDA 13 cannot emit pre-Turing code (sm_50..sm_72), so the list starts at 75.
# Cubins are upward-compatible within a major: 80/86/89 cover all Ampere and
# Ada, 100 covers sm_100 (B200/GB200) and sm_103 (GB300), 120 covers RTX 50xx and sm_121.
# Pascal/Volta (P100, GTX 10xx, V100) users build from source with CUDA 12.x.
# Size-mode fatbin compression keeps the cubins compressed in the library
# (about 7% of their raw size); the driver decompresses a module when it
# loads it.
MACHINE="$(uname -m)"
DEFAULT_ARCHS="75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual"
if [ "$MACHINE" = "aarch64" ]; then
  # Jetson Orin (sm_87) and Thor (sm_110; no other entry of the list runs on it, the compute_120 PTX included)
  DEFAULT_ARCHS="75-real;80-real;86-real;87-real;89-real;90-real;100-real;110-real;120-real;120-virtual"
fi
ARCHS="${FALCATA_WHEEL_ARCHS:-$DEFAULT_ARCHS}"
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
# host's GPU would otherwise ship sm_120 only. cuobjdump must come from the
# CUDA 13 toolkit that built the library; older ones cannot read compressed
# fatbins.
CUOBJDUMP="$(dirname "$(command -v nvcc)")/cuobjdump"
python -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract("falcata/lib/lib_falcata.so", sys.argv[2])' "$FINAL" "$CHECK_DIR"
ELF=$("$CUOBJDUMP" --list-elf "$CHECK_DIR/falcata/lib/lib_falcata.so" 2>/dev/null || true)
PTX=$("$CUOBJDUMP" --list-ptx "$CHECK_DIR/falcata/lib/lib_falcata.so" 2>/dev/null || true)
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
