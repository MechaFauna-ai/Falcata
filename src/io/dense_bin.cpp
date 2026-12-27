/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "dense_bin.hpp"
#include "dense_subbyte_bin.hpp"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace Falcata {

template class DenseSubByteBin<1>;
template class DenseSubByteBin<2>;
template class DenseBin<uint8_t, true>;
template class DenseBin<uint8_t, false>;
template class DenseBin<uint16_t, false>;
template class DenseBin<uint32_t, false>;

namespace {
// The narrowest storage CreateDenseBin picks. 1-bit and 2-bit storage is for datasets built from packed input
// (Dataset::ConstructFromPreloadedSubByte); FALCATA_MIN_DENSE_BIN_BITS=1 or 2 also uses it for ordinary datasets.
int MinDenseBinBits() {
  const char* env = std::getenv("FALCATA_MIN_DENSE_BIN_BITS");
  if (env != nullptr && env[0] != '\0') {
    const int v = std::atoi(env);
    if (v == 1 || v == 2 || v == 4 || v == 8) {
      return v;
    }
  }
  return 4;
}
}  // namespace

Bin* Bin::CreateSubByteDenseBin(data_size_t num_data, int bits, bool zero_init) {
  CHECK(bits == 1 || bits == 2);
  if (bits == 1) {
    return new DenseSubByteBin<1>(num_data, zero_init);
  }
  return new DenseSubByteBin<2>(num_data, zero_init);
}

Bin* Bin::CreateDenseBin(data_size_t num_data, int num_bin, bool zero_init) {
  const int min_bits = MinDenseBinBits();
  if (num_bin <= 2 && min_bits <= 1) {
    return new DenseSubByteBin<1>(num_data, zero_init);
  } else if (num_bin <= 4 && min_bits <= 2) {
    return new DenseSubByteBin<2>(num_data, zero_init);
  } else if (num_bin <= 16 && min_bits <= 4) {
    return new DenseBin<uint8_t, true>(num_data, zero_init);
  } else if (num_bin <= 256) {
    return new DenseBin<uint8_t, false>(num_data, zero_init);
  } else if (num_bin <= 65536) {
    return new DenseBin<uint16_t, false>(num_data, zero_init);
  } else {
    return new DenseBin<uint32_t, false>(num_data, zero_init);
  }
}

template <>
const void* DenseBin<uint8_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int /*num_threads*/) const {
  *is_sparse = false;
  *bit_type = 8;
  bin_iterator->clear();
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint16_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int /*num_threads*/) const {
  *is_sparse = false;
  *bit_type = 16;
  bin_iterator->clear();
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint32_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int /*num_threads*/) const {
  *is_sparse = false;
  *bit_type = 32;
  bin_iterator->clear();
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint8_t, true>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int /*num_threads*/) const {
  *is_sparse = false;
  *bit_type = 4;
  bin_iterator->clear();
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint8_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = false;
  *bit_type = 8;
  *bin_iterator = nullptr;
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint16_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = false;
  *bit_type = 16;
  *bin_iterator = nullptr;
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint32_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = false;
  *bit_type = 32;
  *bin_iterator = nullptr;
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint8_t, true>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = false;
  *bit_type = 4;
  *bin_iterator = nullptr;
  return reinterpret_cast<const void*>(data_.data());
}

}  // namespace Falcata
