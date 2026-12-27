/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_context.hpp"

#include <Falcata/utils/log.h>

#ifdef USE_METAL
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mutex>
#include <unordered_map>
#endif

namespace Falcata {
namespace metal {

#ifdef USE_METAL

struct MetalContext::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  std::string device_name;
  size_t recommended_max_working_set = 0;
  size_t max_buffer_length = 0;
  std::mutex mtx;
  std::unordered_map<std::string, id<MTLLibrary>> libraries;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

  Impl() {
    @autoreleasepool {
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (dev != nil) {
        // Metal training/prediction kernels rely on Apple Silicon's 32-wide SIMD groups
        // and unified memory (Apple7 = M1 and newer).
        bool is_apple_silicon_gpu = false;
        if (@available(macOS 11.0, *)) {
          is_apple_silicon_gpu = [dev supportsFamily:MTLGPUFamilyApple7];
        }
        if (is_apple_silicon_gpu) {
          device = dev;
          queue = [device newCommandQueue];
          if (device.name != nil) {
            device_name = [device.name UTF8String];
          }
          recommended_max_working_set = static_cast<size_t>(device.recommendedMaxWorkingSetSize);
          max_buffer_length = static_cast<size_t>(device.maxBufferLength);
        }
      }
    }
  }
};

MetalContext& MetalContext::Instance() {
  static MetalContext instance;
  return instance;
}

MetalContext::MetalContext() : impl_(new Impl()) {}
MetalContext::~MetalContext() = default;

bool MetalContext::IsAvailable() const {
  return impl_->device != nil && impl_->queue != nil;
}

const std::string& MetalContext::DeviceName() const {
  return impl_->device_name;
}

size_t MetalContext::RecommendedMaxWorkingSetSize() const {
  return impl_->recommended_max_working_set;
}

size_t MetalContext::MaxBufferLength() const {
  return impl_->max_buffer_length;
}

void* MetalContext::device() const {
  return (__bridge void*)impl_->device;
}

void* MetalContext::command_queue() const {
  return (__bridge void*)impl_->queue;
}

void* MetalContext::GetOrCompileLibrary(const std::string& key, const char* msl_source) {
  std::lock_guard<std::mutex> lock(impl_->mtx);
  auto it = impl_->libraries.find(key);
  if (it != impl_->libraries.end()) {
    return (__bridge void*)it->second;
  }
  if (!IsAvailable()) {
    Log::Fatal("Metal device is not available.");
  }
  @autoreleasepool {
    NSString* src = [NSString stringWithUTF8String:msl_source];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
#else
    opts.fastMathEnabled = NO;
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
    if (@available(macOS 14.0, *)) {
      opts.languageVersion = MTLLanguageVersion3_1;
    } else if (@available(macOS 13.0, *)) {
      opts.languageVersion = MTLLanguageVersion3_0;
    }
#elif defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 130000
    if (@available(macOS 13.0, *)) {
      opts.languageVersion = MTLLanguageVersion3_0;
    }
#endif
    NSError* err = nil;
    id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
      const char* msg = (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown Metal compile error";
      Log::Fatal("Failed to compile Metal shader library '%s': %s", key.c_str(), msg);
    }
    impl_->libraries.emplace(key, lib);
    return (__bridge void*)lib;
  }
}

void* MetalContext::GetOrCreatePipeline(const std::string& lib_key,
                                        const char* msl_source,
                                        const char* fn_name) {
  std::string cache_key = lib_key + "::" + fn_name;
  {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    auto it = impl_->pipelines.find(cache_key);
    if (it != impl_->pipelines.end()) {
      return (__bridge void*)it->second;
    }
  }
  id<MTLLibrary> lib = (__bridge id<MTLLibrary>)GetOrCompileLibrary(lib_key, msl_source);
  std::lock_guard<std::mutex> lock(impl_->mtx);
  auto it = impl_->pipelines.find(cache_key);
  if (it != impl_->pipelines.end()) {
    return (__bridge void*)it->second;
  }
  @autoreleasepool {
    NSString* name = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
      Log::Fatal("Metal kernel function '%s' not found in library '%s'.",
                 fn_name, lib_key.c_str());
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso =
        [impl_->device newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
      const char* msg = (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown PSO creation error";
      Log::Fatal("Failed to create Metal pipeline '%s': %s", fn_name, msg);
    }
    if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 256) {
      Log::Fatal("Metal pipeline '%s' requires threadExecutionWidth == 32 and "
                 "maxTotalThreadsPerThreadgroup >= 256 (got width=%lu, max_tg=%lu).",
                 fn_name,
                 static_cast<unsigned long>(pso.threadExecutionWidth),
                 static_cast<unsigned long>(pso.maxTotalThreadsPerThreadgroup));
    }
    impl_->pipelines.emplace(cache_key, pso);
    return (__bridge void*)pso;
  }
}

bool HasMetalDevice() {
  return MetalContext::Instance().IsAvailable();
}

std::string MetalDeviceName() {
  return MetalContext::Instance().DeviceName();
}

#else

bool HasMetalDevice() {
  return false;
}

std::string MetalDeviceName() {
  return "";
}

#endif  // USE_METAL

}  // namespace metal
}  // namespace Falcata
