/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_context.hpp"

#include <Falcata/utils/log.h>

#ifdef USE_METAL
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unistd.h>
#endif

namespace Falcata {
namespace metal {

#ifdef USE_METAL

namespace {

uint64_t Fnv1a64Update(uint64_t h, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t Fnv1a64Str(uint64_t h, const std::string& s) {
  h = Fnv1a64Update(h, s.data(), s.size());
  const uint8_t sep = 0xFF;
  return Fnv1a64Update(h, &sep, 1);
}

std::string SanitizeKey(const std::string& key) {
  std::string out;
  out.reserve(key.size());
  for (char c : key) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out.empty() ? std::string("lib") : out;
}

std::string ResolveBinaryArchiveDir() {
  // macOS already maintains a fast system-wide Metal shader cache; opt into an
  // explicit disk MTLBinaryArchive only when requested (e.g. air-gapped or
  // containerized runs with FALCATA_METAL_CACHE_DIR / FALCATA_METAL_BINARY_ARCHIVE=1).
  const char* enable_env = std::getenv("FALCATA_METAL_BINARY_ARCHIVE");
  if (enable_env != nullptr && enable_env[0] == '0' && enable_env[1] == '\0') {
    return "";
  }
  const char* dir_env = std::getenv("FALCATA_METAL_CACHE_DIR");
  if (dir_env != nullptr && dir_env[0] != '\0') {
    return std::string(dir_env);
  }
  if (enable_env == nullptr || enable_env[0] == '\0') {
    return "";
  }
  @autoreleasepool {
    NSArray<NSString*>* dirs =
        NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs != nil && dirs.count > 0) {
      return std::string([dirs[0] UTF8String]) + "/Falcata/metal";
    }
    NSString* tmp = NSTemporaryDirectory();
    if (tmp != nil && tmp.length > 0) {
      std::string d([tmp UTF8String]);
      if (!d.empty() && d.back() == '/') {
        d.pop_back();
      }
      return d + "/falcata_metal_cache_" + std::to_string(static_cast<unsigned long>(getuid()));
    }
  }
  return "";
}

MTLLanguageVersion SelectLanguageVersion() {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15.0, *)) {
    return MTLLanguageVersion3_2;
  }
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
  if (@available(macOS 14.0, *)) {
    return MTLLanguageVersion3_1;
  }
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 130000
  if (@available(macOS 13.0, *)) {
    return MTLLanguageVersion3_0;
  }
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 120000
  if (@available(macOS 12.0, *)) {
    return MTLLanguageVersion2_4;
  }
#endif
  return MTLLanguageVersion2_3;
}

std::string MakeLibraryCacheKey(const std::string& key, MetalMathMode math_mode) {
  return (math_mode == MetalMathMode::kFast) ? (key + "::fast") : (key + "::safe");
}

}  // namespace

struct MetalContext::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  std::string device_name;
  std::string os_version;
  std::string archive_dir;
  bool archive_enabled = false;
  size_t recommended_max_working_set = 0;
  size_t max_buffer_length = 0;
  MTLLanguageVersion lang_version = MTLLanguageVersion3_0;
  std::atomic<uint64_t> archive_tmp_seq{0};
  std::mutex mtx;
  std::unordered_map<std::string, id<MTLLibrary>> libraries;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
  struct ArchiveEntry {
    id<MTLBinaryArchive> archive = nil;
    std::string path;
    bool dirty = false;
  };
  std::unordered_map<std::string, ArchiveEntry> archives;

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
          NSString* os_ver = [[NSProcessInfo processInfo] operatingSystemVersionString];
          if (os_ver != nil) {
            os_version = [os_ver UTF8String];
          }
          recommended_max_working_set = static_cast<size_t>(device.recommendedMaxWorkingSetSize);
          max_buffer_length = static_cast<size_t>(device.maxBufferLength);
          lang_version = SelectLanguageVersion();
          archive_dir = ResolveBinaryArchiveDir();
          if (!archive_dir.empty()) {
            NSString* ns_dir = [NSString stringWithUTF8String:archive_dir.c_str()];
            NSDictionary* attrs = @{NSFilePosixPermissions : @(0700)};
            NSError* derr = nil;
            if ([[NSFileManager defaultManager] createDirectoryAtPath:ns_dir
                                          withIntermediateDirectories:YES
                                                           attributes:attrs
                                                                error:&derr]) {
              archive_enabled = true;
            }
          }
        }
      }
    }
  }

  ~Impl() {
    FlushAllArchives();
  }

  ArchiveEntry* GetOrOpenArchiveLocked(const std::string& lib_cache_key,
                                       const std::string& lib_key,
                                       const char* msl_source,
                                       MetalMathMode math_mode) {
    if (!archive_enabled || device == nil) {
      return nullptr;
    }
    auto it = archives.find(lib_cache_key);
    if (it != archives.end()) {
      return &it->second;
    }
    @autoreleasepool {
      uint64_t h = 14695981039346656037ULL;
      h = Fnv1a64Str(h, device_name);
      h = Fnv1a64Str(h, os_version);
      h = Fnv1a64Str(h, lib_key);
      const uint32_t mode_val = static_cast<uint32_t>(math_mode);
      const uint64_t lv_val = static_cast<uint64_t>(lang_version);
      h = Fnv1a64Update(h, &mode_val, sizeof(mode_val));
      h = Fnv1a64Update(h, &lv_val, sizeof(lv_val));
      h = Fnv1a64Update(h, msl_source, std::strlen(msl_source));

      char hex[17];
      std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
      std::string path = archive_dir + "/" + SanitizeKey(lib_key) + "_" +
                         (math_mode == MetalMathMode::kFast ? "fast_" : "safe_") + hex + ".metallib_archive";

      MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
      NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
      NSError* err = nil;
      id<MTLBinaryArchive> arch = nil;
      if ([[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
        bdesc.url = [NSURL fileURLWithPath:ns_path];
        arch = [device newBinaryArchiveWithDescriptor:bdesc error:&err];
      }
      if (arch == nil) {
        bdesc.url = nil;
        err = nil;
        arch = [device newBinaryArchiveWithDescriptor:bdesc error:&err];
      }
      if (arch == nil) {
        return nullptr;
      }
      auto res = archives.emplace(lib_cache_key, ArchiveEntry{arch, std::move(path), false});
      return &res.first->second;
    }
  }

  bool PersistArchive(id<MTLBinaryArchive> arch, const std::string& path) {
    if (arch == nil || path.empty()) {
      return false;
    }
    @autoreleasepool {
      const uint64_t seq = archive_tmp_seq.fetch_add(1, std::memory_order_relaxed);
      std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(getpid())) +
                             "." + std::to_string(static_cast<unsigned long long>(seq));
      NSURL* tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];
      NSError* err = nil;
      if ([arch serializeToURL:tmp_url error:&err]) {
        if (std::rename(tmp_path.c_str(), path.c_str()) == 0) {
          return true;
        }
        std::remove(tmp_path.c_str());
      } else {
        std::remove(tmp_path.c_str());
      }
    }
    return false;
  }

  void FlushAllArchives() {
    std::lock_guard<std::mutex> lock(mtx);
    for (auto& kv : archives) {
      if (kv.second.dirty && kv.second.archive != nil) {
        if (PersistArchive(kv.second.archive, kv.second.path)) {
          kv.second.dirty = false;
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

size_t MetalContext::CurrentAllocatedSize() const {
  if (impl_->device == nil) {
    return 0;
  }
  return static_cast<size_t>([impl_->device currentAllocatedSize]);
}

bool MetalContext::BinaryArchiveEnabled() const {
  return impl_->archive_enabled;
}

void* MetalContext::device() const {
  return (__bridge void*)impl_->device;
}

void* MetalContext::command_queue() const {
  return (__bridge void*)impl_->queue;
}

void MetalContext::FlushBinaryArchives() {
  impl_->FlushAllArchives();
}

void* MetalContext::GetOrCompileLibrary(const std::string& key,
                                        const char* msl_source,
                                        MetalMathMode math_mode) {
  const std::string lib_cache_key = MakeLibraryCacheKey(key, math_mode);
  std::lock_guard<std::mutex> lock(impl_->mtx);
  auto it = impl_->libraries.find(lib_cache_key);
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
      opts.mathMode = (math_mode == MetalMathMode::kFast) ? MTLMathModeFast : MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      opts.fastMathEnabled = (math_mode == MetalMathMode::kFast) ? YES : NO;
#pragma clang diagnostic pop
    }
#else
    opts.fastMathEnabled = (math_mode == MetalMathMode::kFast) ? YES : NO;
#endif
    opts.languageVersion = impl_->lang_version;
    NSError* err = nil;
    id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
      const char* msg = (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown Metal compile error";
      Log::Fatal("Failed to compile Metal shader library '%s': %s", key.c_str(), msg);
    }
    impl_->libraries.emplace(lib_cache_key, lib);
    return (__bridge void*)lib;
  }
}

void* MetalContext::GetOrCreatePipeline(const std::string& lib_key,
                                        const char* msl_source,
                                        const char* fn_name,
                                        MetalMathMode math_mode) {
  const std::string lib_cache_key = MakeLibraryCacheKey(lib_key, math_mode);
  const std::string cache_key = lib_cache_key + "::" + fn_name;
  {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    auto it = impl_->pipelines.find(cache_key);
    if (it != impl_->pipelines.end()) {
      return (__bridge void*)it->second;
    }
  }
  id<MTLLibrary> lib = (__bridge id<MTLLibrary>)GetOrCompileLibrary(lib_key, msl_source, math_mode);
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
    id<MTLComputePipelineState> pso = nil;
    Impl::ArchiveEntry* arch_entry = impl_->GetOrOpenArchiveLocked(lib_cache_key, lib_key, msl_source, math_mode);
    if (arch_entry != nil && arch_entry->archive != nil) {
      MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
      desc.computeFunction = fn;
      desc.binaryArchives = @[arch_entry->archive];
      NSError* miss_err = nil;
      pso = [impl_->device newComputePipelineStateWithDescriptor:desc
                                                         options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                      reflection:nil
                                                           error:&miss_err];
      bool cache_miss = false;
      if (pso == nil) {
        cache_miss = true;
        err = nil;
        pso = [impl_->device newComputePipelineStateWithDescriptor:desc
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:&err];
      }
      if (cache_miss && pso != nil) {
        NSError* add_err = nil;
        if ([arch_entry->archive addComputePipelineFunctionsWithDescriptor:desc error:&add_err]) {
          arch_entry->dirty = true;
        }
      }
    } else {
      err = nil;
      pso = [impl_->device newComputePipelineStateWithFunction:fn error:&err];
    }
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
