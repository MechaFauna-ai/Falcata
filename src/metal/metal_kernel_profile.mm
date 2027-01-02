/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_METAL

#include "metal_kernel_profile.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr NSUInteger kSamples = 4096;

struct Totals {
  std::mutex mutex;
  std::map<const void*, std::string> names;
  std::map<std::string, std::pair<uint64_t, double>> kernels;  // dispatches, seconds
  id<MTLCounterSet> counters = nil;
};

Totals& GetTotals() {
  static Totals* totals = new Totals;  // never destroyed: completion handlers may outlive static destruction
  return *totals;
}

void PrintTotals() {
  auto& t = GetTotals();
  std::lock_guard<std::mutex> lock(t.mutex);
  std::vector<std::pair<std::string, std::pair<uint64_t, double>>> rows(t.kernels.begin(), t.kernels.end());
  std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
  double sum = 0.0;
  for (const auto& r : rows) sum += r.second.second;
  std::fprintf(stderr, "[FALCATA_METAL_KERNEL_PROFILE] GPU total %.2f ms\n", sum * 1e3);
  for (const auto& r : rows) {
    std::fprintf(stderr, "[FALCATA_METAL_KERNEL_PROFILE] %9.2f ms %7llu  %s\n", r.second.second * 1e3,
                 static_cast<unsigned long long>(r.second.first), r.first.c_str());
  }
}

}  // namespace

/*! \brief Forwards to a real encoder, and starts a new timed one at every pipeline change. */
@interface FalcataTimingEncoder : NSObject {
  id<MTLCommandBuffer> cb_;
  id<MTLComputeCommandEncoder> real_;
  id<MTLCounterSampleBuffer> samples_;
  std::vector<std::string>* kernels_;
}
- (instancetype)initWithCommandBuffer:(id<MTLCommandBuffer>)cb;
@end

@implementation FalcataTimingEncoder

- (instancetype)initWithCommandBuffer:(id<MTLCommandBuffer>)cb {
  self = [super init];
  cb_ = cb;
  auto* kernels = new std::vector<std::string>;
  kernels_ = kernels;
  MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
  desc.counterSet = GetTotals().counters;
  desc.storageMode = MTLStorageModeShared;
  desc.sampleCount = kSamples;
  samples_ = [cb.device newCounterSampleBufferWithDescriptor:desc error:nil];
  id<MTLCounterSampleBuffer> samples = samples_;
  [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
    auto& t = GetTotals();
    std::lock_guard<std::mutex> lock(t.mutex);
    const NSUInteger n = samples == nil ? 0 : std::min<NSUInteger>(kernels->size(), kSamples / 2);
    NSData* data = n == 0 ? nil : [samples resolveCounterRange:NSMakeRange(0, n * 2)];
    const auto* stamp = data == nil ? nullptr : static_cast<const MTLCounterResultTimestamp*>(data.bytes);
    for (size_t i = 0; i < kernels->size(); ++i) {
      auto& e = t.kernels[(*kernels)[i]];
      ++e.first;
      if (stamp != nullptr && i < n && stamp[2 * i + 1].timestamp > stamp[2 * i].timestamp &&
          stamp[2 * i + 1].timestamp != MTLCounterErrorValue) {
        e.second += static_cast<double>(stamp[2 * i + 1].timestamp - stamp[2 * i].timestamp) * 1e-9;
      }
    }
    delete kernels;
  }];
  return self;
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pso {
  [real_ endEncoding];
  auto& t = GetTotals();
  std::string name = "?";
  {
    std::lock_guard<std::mutex> lock(t.mutex);
    auto it = t.names.find((__bridge const void*)pso);
    if (it != t.names.end()) name = it->second;
  }
  const NSUInteger i = kernels_->size() * 2;
  kernels_->push_back(name);
  MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
  if (samples_ != nil && i + 1 < kSamples) {
    pass.sampleBufferAttachments[0].sampleBuffer = samples_;
    pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = i;
    pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = i + 1;
  }
  real_ = [cb_ computeCommandEncoderWithDescriptor:pass];
  [real_ setComputePipelineState:pso];
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
  (void)scope;  // encoder boundaries order the dispatches already
}

- (void)endEncoding {
  [real_ endEncoding];
  real_ = nil;
}

- (id)forwardingTargetForSelector:(SEL)sel {
  (void)sel;
  return real_;
}

@end

namespace Falcata {
namespace metal {

bool KernelProfileEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("FALCATA_METAL_KERNEL_PROFILE");
    if (env == nullptr || std::strcmp(env, "1") != 0) return false;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    for (id<MTLCounterSet> set in dev.counterSets) {
      if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) GetTotals().counters = set;
    }
    if (GetTotals().counters == nil) return false;
    std::atexit(PrintTotals);
    return true;
  }();
  return enabled;
}

void KernelProfileName(id<MTLComputePipelineState> pso, const char* name) {
  if (!KernelProfileEnabled()) return;
  auto& t = GetTotals();
  std::lock_guard<std::mutex> lock(t.mutex);
  t.names[(__bridge const void*)pso] = name;
}

id<MTLComputeCommandEncoder> NewComputeEncoder(id<MTLCommandBuffer> cb, MTLDispatchType type) {
  if (KernelProfileEnabled()) {
    return (id<MTLComputeCommandEncoder>)[[FalcataTimingEncoder alloc] initWithCommandBuffer:cb];
  }
  return [cb computeCommandEncoderWithDispatchType:type];
}

}  // namespace metal
}  // namespace Falcata

#endif  // USE_METAL
