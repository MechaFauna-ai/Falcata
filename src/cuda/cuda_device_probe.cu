/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/utils/log.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <string>

#include <Falcata/cuda/cuda_driver_shim.hpp>

#include "device_check_once.hpp"

namespace Falcata {

// Layout tripwire for the nvcc/host-compiler boundary.
//
// Config is held BY VALUE by Metric, ObjectiveFunction and friends, and those
// classes are touched from both .cu and .cpp translation units. If the two
// compilers ever disagree about sizeof(Config) -- as they did when a member was
// declared inside the `#ifndef __NVCC__` region, invisible to nvcc -- then every
// member of every such class silently shifts between TUs. The symptom is a wild
// pointer read in a CUDA kernel, arbitrarily far from the cause.
//
// This function is compiled by nvcc; the host side compares it against its own
// sizeof at startup. Cheap, and it turns a day of debugging into one message.
size_t CUDASideSizeOfConfig() {
  return sizeof(Config);
}

// Device support for the GPU code compiled into this binary. A cubin (SASS)
// runs on a device iff the majors match and the cubin's minor is <= the
// device's; PTX runs on any device of the same or a newer architecture, after
// the driver JIT-compiles it. (__CUDA_ARCH_LIST__ is nvcc >= 11.5; older
// toolkits skip these checks and keep the raw CUDA errors.)
//
// Lives in its own minimal translation unit (one empty kernel) so that under
// CUDA_MODULE_LOADING=LAZY the startup cudaFuncGetAttributes probe loads only
// a tiny probe cubin instead of pulling in all of cuda_algorithms.cu.
#ifdef __CUDA_ARCH_LIST__
namespace {

// The one kernel the support check asks the runtime about. Every CUDA TU in
// falcata_objs shares the same CUDA_ARCHITECTURES target property
// (CMakeLists.txt) with no per-file arch overrides, so this probe module
// carries the same cubin and PTX targets as every other kernel in the library.
__global__ void DeviceSupportProbeKernel() {}

bool CubinRunsOn(const int arch, const int major, const int minor) {
  return arch / 100 == major && (arch / 10) % 10 <= minor;
}

bool PtxRunsOn(const int arch, const int major, const int minor) {
  return arch > 0 && arch <= major * 100 + minor * 10;
}

// __CUDA_ARCH_LIST__ lists real and virtual targets alike; CMake passes the
// split (see CUDA_ARCHS in CMakeLists.txt). Without it, every entry counts as
// a possible cubin and none as PTX: the explicit check below still probes the
// runtime, it only cannot tell a JIT apart, and the auto-resolution stays
// conservative.
#define FALCATA_CUDA_ARCH(a) a,
#ifdef FALCATA_CUDA_SASS_ARCHS
constexpr int kSassArchs[] = {FALCATA_CUDA_SASS_ARCHS 0};
constexpr int kPtxArchs[] = {FALCATA_CUDA_PTX_ARCHS 0};
#else
constexpr int kSassArchs[] = {__CUDA_ARCH_LIST__};
constexpr int kPtxArchs[] = {0};
#endif
#undef FALCATA_CUDA_ARCH

bool HasCubinFor(const int major, const int minor) {
  for (const int a : kSassArchs) {
    if (a > 0 && CubinRunsOn(a, major, minor)) {
      return true;
    }
  }
  return false;
}

bool HasPtxFor(const int major, const int minor) {
  for (const int a : kPtxArchs) {
    if (PtxRunsOn(a, major, minor)) {
      return true;
    }
  }
  return false;
}

bool QueryComputeCapability(const int device, int* major, int* minor) {
  return cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
         cudaDeviceGetAttribute(minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess;
}

std::string QueryDeviceName(const int device) {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.name[0] != '\0') {
    return std::string(prop.name);
  }
  return "CUDA device " + std::to_string(device);
}

std::string CompiledArchNames() {
  static const int kCompiledArchs[] = {__CUDA_ARCH_LIST__};
  std::string archs;
  for (size_t i = 0; i < sizeof(kCompiledArchs) / sizeof(kCompiledArchs[0]); ++i) {
    const int a = kCompiledArchs[i];
    if (std::find(kCompiledArchs, kCompiledArchs + i, a) != kCompiledArchs + i) {
      continue;  // "120-real;120-virtual" lists 1200 twice
    }
    if (!archs.empty()) {
      archs += ", ";
    }
    archs += "sm_" + std::to_string(a / 10);
  }
  return archs;
}

}  // namespace
#endif  // __CUDA_ARCH_LIST__

// Whether an unset device_type may resolve to CUDA: a device must exist and,
// when the compiled arch list is known, be runnable by this binary through a
// cubin or PTX. Host-side only -- no CUDA context is created while a config is
// parsed. Never fatal itself -- auto-resolution falls back to the CPU when
// nothing could run. A device accepted on PTX alone can still fail in
// CheckCUDADeviceSupportsThisBuild (driver too old for the PTX, JIT disabled),
// whose message names device_type=cpu as the way out.
bool CUDADeviceUsableByDefault(const int device_id) {
  // Check the NVIDIA driver (and install the default CUDA_MODULE_LOADING=LAZY
  // setting) before touching the CUDA runtime so driverless hosts never call
  // into cudart and native callers leaving device_type unset still get LAZY.
  if (CudaDriverShim::MissingDriverMessage() != nullptr) {
    return false;
  }
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    return false;
  }
  // judge the GPU training will run on: gpu_device_id, or device 0 when it is negative (the tree learner's
  // resolution in CUDASingleGPUTreeLearner::Init); a device that does not exist cannot run anything
  const int device = device_id >= 0 ? device_id : 0;
  if (device >= count) {
    return false;
  }
#ifdef __CUDA_ARCH_LIST__
  int major = 0;
  int minor = 0;
  if (!QueryComputeCapability(device, &major, &minor)) {
    return false;
  }
  return HasCubinFor(major, minor) || HasPtxFor(major, minor);
#else
  return true;
#endif
}

// Verify the device can run the GPU code compiled into this binary BEFORE any
// kernel launches: without it, an uncovered architecture surfaces as a cryptic
// "no kernel image is available" somewhere inside the first launch. The
// runtime decides, not the arch list: cudaFuncGetAttributes loads this
// module's image for the current device -- a matching cubin, or the PTX after
// a JIT compile (driver-cached) -- and returns cudaErrorNoKernelImageForDevice
// when neither exists. device_id < 0 means the current device.
void CheckCUDADeviceSupportsThisBuild(const int device_id) {
#ifdef __CUDA_ARCH_LIST__
  if (CudaDriverShim::MissingDriverMessage() != nullptr) {
    return;
  }
  int current = 0;
  if (cudaGetDevice(&current) != cudaSuccess) {
    return;  // let the real launch produce its own error
  }
  const int device = device_id < 0 ? current : device_id;
  // one-shot per device: SetCUDADevice calls this on every CUDA entry path
  static DeviceCheckOnce checked;
  if (!checked.Claim(device)) {
    return;
  }
  int major = 0;
  int minor = 0;
  if (!QueryComputeCapability(device, &major, &minor)) {
    return;
  }
  if (device != current && cudaSetDevice(device) != cudaSuccess) {
    cudaGetLastError();
    return;
  }
  cudaFuncAttributes attr{};
  const cudaError_t probe = cudaFuncGetAttributes(&attr, DeviceSupportProbeKernel);
  // not a sticky error: clear it so the next CUDA call does not report it
  cudaGetLastError();
  if (device != current) {
    cudaSetDevice(current);
  }
  if (probe == cudaErrorNoKernelImageForDevice) {
    const std::string name = QueryDeviceName(device);
    Log::Fatal(
        "This falcata binary contains GPU code for [%s] but the selected device "
        "(%s) is sm_%d%d. Install from source so the build targets your GPU: "
        "pip install --no-binary falcata falcata (or train on the CPU with "
        "device_type=cpu)",
        CompiledArchNames().c_str(), name.c_str(), major, minor);
  }
  if (probe == cudaErrorUnsupportedPtxVersion) {
    const std::string name = QueryDeviceName(device);
    Log::Fatal(
        "This falcata binary has no GPU code for the selected device (%s, "
        "sm_%d%d) except PTX, and the installed NVIDIA driver is too old to "
        "compile that PTX. Update the driver, install from source so the "
        "build targets your GPU (pip install --no-binary falcata falcata), or "
        "train on the CPU with device_type=cpu",
        name.c_str(), major, minor);
  }
  if (probe != cudaSuccess) {
    return;  // let the real launch produce its own error
  }
  if (!HasCubinFor(major, minor)) {
    const std::string name = QueryDeviceName(device);
    Log::Warning(
        "This falcata binary contains GPU code for [%s] but no cubin for the "
        "selected device (%s, sm_%d%d): its kernels run through the driver's "
        "PTX JIT, which compiles them on first use (slow once, then cached by "
        "the driver). Build with a CUDA toolkit that supports sm_%d%d to avoid "
        "it: pip install --no-binary falcata falcata",
        CompiledArchNames().c_str(), name.c_str(), major, minor, major, minor);
  }
#else
  (void)device_id;
#endif
}

}  // namespace Falcata

#endif  // USE_CUDA
