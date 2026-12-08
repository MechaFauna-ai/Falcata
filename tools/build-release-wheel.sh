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
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
# CUDA 13 cannot emit pre-Turing code (sm_50..sm_72), so the list starts at 75.
# Cubins are upward-compatible within a major: 80/86/89 cover all Ampere and
# Ada, 100 covers sm_100 (B200/GB200) and sm_103 (GB300), 120 covers RTX 50xx and sm_121.
# Pascal/Volta (P100, GTX 10xx, V100) users build from source with CUDA 12.x.
# Size-mode fatbin compression keeps the cubins compressed in the library
# (about 7% of their raw size); the driver decompresses a module when it
# loads it.
ARCHS="${FALCATA_WHEEL_ARCHS:-75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual}"

cd "$HERE"
CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=${ARCHS} -DUSE_NCCL=ON -DFALCATA_CUDA_LINEINFO=OFF -DFALCATA_CUDA_FATBIN_COMPRESSION=size" \
  sh build-python.sh bdist_wheel --cuda

# manylinux tag + graft libgomp; libcuda comes from the user's driver
RAW=$(find dist -name "falcata-*-py3-none-linux_x86_64.whl" | sort | tail -1)
auditwheel repair --exclude libcuda.so.1 "$RAW" -w dist/
REPAIRED=$(find dist -name "falcata-*manylinux*.whl" | sort | tail -1)

# let the loader find nccl inside the nvidia wheel's install location.
# The manylinux images ship pip but not the wheel module, and without it the
# rpath below is never applied -- the wheel then loads no nccl.
python -c 'import wheel' 2>/dev/null || python -m pip install --quiet --user wheel
python -m wheel unpack "$REPAIRED" -d /tmp/fal-wheel
LIB=$(ls /tmp/fal-wheel/*/falcata/lib/lib_falcata.so)
OLD_RPATH=$(patchelf --print-rpath "$LIB")
# nccl for the multi-GPU dlopen (falcata[multigpu])
patchelf --set-rpath "${OLD_RPATH}:\$ORIGIN/../../nvidia/nccl/lib" "$LIB"
python -m wheel pack /tmp/fal-wheel/* -d dist/
rm -rf /tmp/fal-wheel

# Refuse to hand over a wheel that lacks SASS for any listed architecture (or
# the PTX of a -virtual entry): a build that quietly fell back to the build
# host's GPU would otherwise ship sm_120 only. cuobjdump must come from the
# CUDA 13 toolkit that built the library; older ones cannot read compressed
# fatbins.
FINAL="$REPAIRED"  # wheel pack rewrote it in place
CUOBJDUMP="$(dirname "$(command -v nvcc)")/cuobjdump"
CHECK_DIR=$(mktemp -d)
python -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract("falcata/lib/lib_falcata.so", sys.argv[2])' "$FINAL" "$CHECK_DIR"
ELF=$("$CUOBJDUMP" --list-elf "$CHECK_DIR/falcata/lib/lib_falcata.so" 2>/dev/null || true)
PTX=$("$CUOBJDUMP" --list-ptx "$CHECK_DIR/falcata/lib/lib_falcata.so" 2>/dev/null || true)
rm -rf "$CHECK_DIR"
MISSING=""
for a in $(echo "$ARCHS" | tr ';' ' '); do
  n="${a%%-*}"
  case "$a" in
    *-virtual) echo "$PTX" | grep -q "\.sm_${n}\.ptx" || MISSING="$MISSING compute_${n}(PTX)" ;;
    *-real) echo "$ELF" | grep -q "\.sm_${n}\.cubin" || MISSING="$MISSING sm_${n}" ;;
    *) echo "$ELF" | grep -q "\.sm_${n}\.cubin" || MISSING="$MISSING sm_${n}"
       echo "$PTX" | grep -q "\.sm_${n}\.ptx" || MISSING="$MISSING compute_${n}(PTX)" ;;
  esac
done
if [ -n "$MISSING" ]; then
  echo "ERROR: $FINAL is missing device code for:$MISSING (wanted ${ARCHS})" >&2
  exit 1
fi
echo "device code OK: SASS $(echo "$ELF" | grep -o 'sm_[0-9a-z]*' | sort -uV | tr '\n' ' ')PTX $(echo "$PTX" | grep -o 'sm_[0-9a-z]*' | sort -uV | tr '\n' ' ')"
du -h dist/*manylinux*.whl
