/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METAL_METAL_CONTEXT_HPP_
#define FALCATA_SRC_METAL_METAL_CONTEXT_HPP_

#include <cstddef>
#include <memory>
#include <string>

namespace Falcata {
namespace metal {

/*!
 * \brief Check if a usable Apple Metal GPU device is available.
 * Safe to call from plain C++ translation units.
 */
bool HasMetalDevice();

/*!
 * \brief Return the Metal GPU device name, or empty string if unavailable.
 */
std::string MetalDeviceName();

#ifdef USE_METAL

enum class MetalMathMode {
  kSafe = 0,
  kFast = 1,
};

/*!
 * \brief Thread-safe singleton managing the shared MTLDevice, MTLCommandQueue,
 * runtime-compiled MTLLibrary cache, opt-in MTLBinaryArchive disk cache,
 * and MTLComputePipelineState cache.
 */
class MetalContext {
 public:
  static MetalContext& Instance();

  bool IsAvailable() const;
  const std::string& DeviceName() const;
  size_t RecommendedMaxWorkingSetSize() const;
  size_t MaxBufferLength() const;
  size_t CurrentAllocatedSize() const;
  bool BinaryArchiveEnabled() const;

  // Opaque Objective-C handles (bridged to id<MTLDevice> / id<MTLCommandQueue> in .mm files).
  void* device() const;
  void* command_queue() const;

  // Compiles (or retrieves cached) MTLLibrary from MSL source string.
  void* GetOrCompileLibrary(const std::string& key,
                            const char* msl_source,
                            MetalMathMode math_mode = MetalMathMode::kSafe);

  // Creates (or retrieves cached) MTLComputePipelineState for fn_name in library key.
  void* GetOrCreatePipeline(const std::string& lib_key,
                            const char* msl_source,
                            const char* fn_name,
                            MetalMathMode math_mode = MetalMathMode::kSafe);

  // Flushes any dirty opt-in binary archives to disk (also called on shutdown).
  void FlushBinaryArchives();

  MetalContext(const MetalContext&) = delete;
  MetalContext& operator=(const MetalContext&) = delete;

 private:
  MetalContext();
  ~MetalContext();

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif  // USE_METAL

}  // namespace metal
}  // namespace Falcata

#endif  // FALCATA_SRC_METAL_METAL_CONTEXT_HPP_
