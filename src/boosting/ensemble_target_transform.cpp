/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "ensemble_target_transform.hpp"

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace Falcata {

namespace {

EnsembleTargetTransform::Kind KindFromName(const std::string& name) {
  using Kind = EnsembleTargetTransform::Kind;
  if (name.empty() || name == "none") return Kind::kNone;
  if (name == "asinh") return Kind::kAsinh;
  if (name == "clip") return Kind::kClip;
  if (name == "clip_excess") return Kind::kClipExcess;
  Log::Fatal("Unknown target transform '%s' (expected 'asinh', 'clip' or 'clip_excess')", name.c_str());
  return Kind::kNone;
}

}  // namespace

int EnsembleTargetTransform::NumParams(const char* name) {
  switch (KindFromName(name == nullptr ? "" : name)) {
    case Kind::kAsinh:
    case Kind::kClipExcess:
      return 1;
    case Kind::kClip:
      return 2;
    default:
      return 0;
  }
}

EnsembleTargetTransform EnsembleTargetTransform::Parse(const char* name, const double* params, int num_params) {
  const std::string s = (name == nullptr) ? std::string() : std::string(name);
  EnsembleTargetTransform t;
  t.kind = KindFromName(s);
  const int expected = NumParams(name);
  if (num_params != expected) {
    Log::Fatal("Target transform '%s' takes %d parameter(s), got %d", s.c_str(), expected, num_params);
  }
  if (expected > 0 && params == nullptr) {
    Log::Fatal("Target transform '%s' needs parameters, got a null pointer", s.c_str());
  }
  if (t.kind == Kind::kAsinh) {
    t.scale = params[0];
    if (!std::isfinite(t.scale) || t.scale <= 0.0) {
      Log::Fatal("Target transform 'asinh' needs a finite scale > 0, got %g", t.scale);
    }
  } else if (t.kind == Kind::kClip) {
    t.lo = params[0];
    t.hi = params[1];
    if (!std::isfinite(t.lo) || !std::isfinite(t.hi) || t.lo >= t.hi) {
      Log::Fatal("Target transform 'clip' needs finite bounds with lo < hi, got lo=%g hi=%g", t.lo, t.hi);
    }
  } else if (t.kind == Kind::kClipExcess) {
    const double threshold = params[0];
    // labels are float32: a threshold in the same precision keeps the two parts adding up to the label
    t.hi = static_cast<double>(static_cast<label_t>(
        std::min(threshold, static_cast<double>(std::numeric_limits<label_t>::max()))));
    t.lo = -t.hi;
    if (!std::isfinite(threshold) || !(t.hi > 0.0)) {
      Log::Fatal("Target transform 'clip_excess' needs a finite float32 threshold > 0, got %g", threshold);
    }
  }
  return t;
}

double EnsembleTargetTransform::Apply(double y) const {
  switch (kind) {
    case Kind::kAsinh: {
      const double r = y / scale;
      if (std::isfinite(r)) {
        return std::asinh(r);
      }
      // y / scale overflows for a tiny scale; asinh(r) = log(2|r|) there.
      return std::copysign(std::log(std::fabs(y)) - std::log(scale) + std::log(2.0), y);
    }
    case Kind::kClip:
    case Kind::kClipExcess:
      return std::min(std::max(y, lo), hi);
    case Kind::kExcess:
      return y - std::min(std::max(y, lo), hi);
    default:
      return y;
  }
}

template <typename InT, typename OutT>
void TransformEnsembleTarget(const EnsembleTargetTransform& transform, const InT* y, int64_t n, OutT* out) {
  if (n <= 0) {
    return;
  }
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out);
  int64_t num_bad = 0;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+ : num_bad) if (n >= 4096)
  for (int64_t i = 0; i < n; ++i) {
    const double v = static_cast<double>(y[i]);
    if (!std::isfinite(v)) {
      ++num_bad;
      continue;
    }
    out[i] = static_cast<OutT>(transform.Apply(v));
  }
  if (num_bad > 0) {
    int64_t bad = 0;
    while (std::isfinite(static_cast<double>(y[bad]))) ++bad;
    Log::Fatal("Target transforms need finite targets, got %g at row %" PRId64, static_cast<double>(y[bad]), bad);
  }
}

template void TransformEnsembleTarget<double, double>(const EnsembleTargetTransform&, const double*, int64_t, double*);
template void TransformEnsembleTarget<double, float>(const EnsembleTargetTransform&, const double*, int64_t, float*);

namespace {

/*! \brief Mergeable weighted first and second moments of (z, y). */
struct Moments {
  double w = 0.0, mz = 0.0, my = 0.0, szz = 0.0, szy = 0.0;

  void Merge(const Moments& o) {
    if (o.w <= 0.0) return;
    if (w <= 0.0) {
      *this = o;
      return;
    }
    // Move the mean of the heavier side by the smaller share, so that a light side is not rounded away.
    const Moments& heavy = (o.w > w) ? o : *this;
    const Moments& light = (o.w > w) ? *this : o;
    const double total = w + o.w;
    const double share = light.w / total;
    const double dz = light.mz - heavy.mz;
    const double dy = light.my - heavy.my;
    const double c = heavy.w * share;
    Moments sum;
    sum.szz = szz + o.szz + dz * dz * c;
    sum.szy = szy + o.szy + dz * dy * c;
    sum.mz = heavy.mz + dz * share;
    sum.my = heavy.my + dy * share;
    sum.w = total;
    *this = sum;
  }

  TargetCalibration Line() const {
    TargetCalibration line;
    line.intercept = my;
    // A standard deviation this far below the mean is rounding noise of a constant.
    const double noise = 1e-12 * std::fabs(mz);
    if (szz > w * noise * noise && szz > 0.0 && szy > 0.0) {
      line.slope = szy / szz;
      line.intercept = my - line.slope * mz;
    }
    if (!std::isfinite(line.slope) || !std::isfinite(line.intercept) || !std::isfinite(szz) || !std::isfinite(szy)) {
      Log::Fatal("Target calibration: the targets or predictions are too large to fit a line in double precision");
    }
    return line;
  }
};

}  // namespace

TargetCalibration CalibrateTransformedOOF(const double* y,
                                          const double* z_oof,
                                          const label_t* weights,
                                          const uint8_t* fold_ids,
                                          int64_t n_rows,
                                          int nfold,
                                          double* out_oof_calibrated) {
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(z_oof);
  CHECK_NOTNULL(fold_ids);
  CHECK_NOTNULL(out_oof_calibrated);
  if (nfold < 2 || nfold > 256 || static_cast<int64_t>(nfold) > n_rows) {
    Log::Fatal("Target calibration: nfold (%d) must be in [2, min(256, n_rows=%" PRId64 ")]", nfold, n_rows);
  }
  // Work on predictions near 1: a power of two changes no digits and keeps the squares away from underflow.
  double largest = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    if (std::isfinite(z_oof[i])) largest = std::max(largest, std::fabs(z_oof[i]));
  }
  const double unit = (largest > 0.0) ? std::ldexp(1.0, std::max(-1000, std::min(1000, -std::ilogb(largest)))) : 1.0;
  const size_t num_folds = static_cast<size_t>(nfold);
  std::vector<Moments> folds(num_folds);
  std::vector<int64_t> counts(num_folds, 0);
  for (int64_t i = 0; i < n_rows; ++i) {
    const size_t f = fold_ids[i];
    if (f >= num_folds) {
      Log::Fatal("Target calibration: fold_ids[%" PRId64 "]=%zu out of [0, %d)", i, f, nfold);
    }
    const double w = (weights == nullptr) ? 1.0 : static_cast<double>(weights[i]);
    if (!std::isfinite(y[i]) || !std::isfinite(z_oof[i]) || !std::isfinite(w) || w < 0.0) {
      Log::Fatal("Target calibration: row %" PRId64 " needs a finite target, a finite prediction and a finite "
                 "weight >= 0 (got %g, %g, %g)", i, y[i], z_oof[i], w);
    }
    ++counts[f];
    if (w <= 0.0) {
      continue;
    }
    Moments& m = folds[f];
    Moments row;
    row.w = w;
    row.mz = z_oof[i] * unit;
    row.my = y[i];
    m.Merge(row);
  }

  std::vector<TargetCalibration> held_out(num_folds);
  Moments all;
  for (size_t f = 0; f < num_folds; ++f) {
    if (counts[f] == 0) {
      Log::Fatal("Target calibration: fold %zu has no rows", f);
    }
    all.Merge(folds[f]);
    // Add up the other folds instead of subtracting this one, so nothing of fold f remains.
    Moments others;
    for (size_t g = 0; g < num_folds; ++g) {
      if (g != f) others.Merge(folds[g]);
    }
    if (others.w <= 0.0) {
      Log::Fatal("Target calibration: the rows outside fold %zu have zero total weight", f);
    }
    held_out[f] = others.Line();
  }
  TargetCalibration line = all.Line();
  int64_t num_bad = 0;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+ : num_bad) if (n_rows >= 4096)
  for (int64_t i = 0; i < n_rows; ++i) {
    const TargetCalibration& c = held_out[fold_ids[i]];
    out_oof_calibrated[i] = c.slope * (z_oof[i] * unit) + c.intercept;
    if (!std::isfinite(out_oof_calibrated[i])) ++num_bad;
  }
  line.slope *= unit;
  if (!std::isfinite(line.slope)) {
    Log::Fatal("Target calibration: the predictions are too small to fit a finite slope");
  }
  if (num_bad > 0) {
    Log::Fatal("Target calibration: %" PRId64 " calibrated predictions overflow", num_bad);
  }
  return line;
}

}  // namespace Falcata
