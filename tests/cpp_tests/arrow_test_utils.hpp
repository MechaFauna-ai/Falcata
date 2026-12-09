/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_TESTS_CPP_TESTS_ARROW_TEST_UTILS_HPP_
#define FALCATA_TESTS_CPP_TESTS_ARROW_TEST_UTILS_HPP_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../../src/arrow/array.hpp"

namespace Falcata {
namespace arrow_test {

inline const char* ArrowFormatString(ArrowType type) noexcept {
  switch (type) {
    case ArrowType::INT8: return "c";
    case ArrowType::INT16: return "s";
    case ArrowType::INT32: return "i";
    case ArrowType::INT64: return "l";
    case ArrowType::UINT8: return "C";
    case ArrowType::UINT16: return "S";
    case ArrowType::UINT32: return "I";
    case ArrowType::UINT64: return "L";
    case ArrowType::FLOAT: return "f";
    case ArrowType::DOUBLE: return "g";
    case ArrowType::BOOL: return "b";
    case ArrowType::STRUCT: return "+s";
  }
  return "";
}

struct OwnedSchemaData {
  std::string format;
  std::string name;
  std::vector<struct ArrowSchema> children;
  std::vector<struct ArrowSchema*> child_ptrs;
};

inline void ReleaseOwnedSchema(struct ArrowSchema* schema) {
  if (schema == nullptr || schema->release == nullptr) {
    return;
  }
  auto* priv = static_cast<OwnedSchemaData*>(schema->private_data);
  if (priv != nullptr) {
    for (auto& child : priv->children) {
      if (child.release != nullptr) {
        child.release(&child);
      }
    }
    delete priv;
  }
  schema->private_data = nullptr;
  schema->release = nullptr;
}

inline UniqueArrowSchema MakeSchemaFromFormat(const std::string& format,
                                              const std::string& name = "") {
  UniqueArrowSchema schema;
  auto priv = std::make_unique<OwnedSchemaData>();
  priv->format = format;
  priv->name = name;

  struct ArrowSchema* raw = schema.get();
  raw->format = priv->format.c_str();
  raw->name = priv->name.c_str();
  raw->flags = ARROW_FLAG_NULLABLE;
  raw->n_children = 0;
  raw->children = nullptr;
  raw->dictionary = nullptr;
  raw->private_data = priv.release();
  raw->release = &ReleaseOwnedSchema;
  return schema;
}

inline UniqueArrowSchema MakePrimitiveSchema(ArrowType type, const std::string& name = "") {
  return MakeSchemaFromFormat(ArrowFormatString(type), name);
}

inline UniqueArrowSchema MakeStructSchema(const std::vector<ArrowType>& field_types) {
  UniqueArrowSchema schema;
  auto priv = std::make_unique<OwnedSchemaData>();
  priv->format = "+s";
  priv->children.resize(field_types.size());
  priv->child_ptrs.resize(field_types.size());
  for (size_t i = 0; i < field_types.size(); ++i) {
    auto child = MakePrimitiveSchema(field_types[i], "f" + std::to_string(i));
    child.move(&priv->children[i]);
    priv->child_ptrs[i] = &priv->children[i];
  }

  struct ArrowSchema* raw = schema.get();
  raw->format = priv->format.c_str();
  raw->name = "";
  raw->flags = ARROW_FLAG_NULLABLE;
  raw->n_children = static_cast<int64_t>(field_types.size());
  raw->children = priv->child_ptrs.empty() ? nullptr : priv->child_ptrs.data();
  raw->dictionary = nullptr;
  raw->private_data = priv.release();
  raw->release = &ReleaseOwnedSchema;
  return schema;
}

inline UniqueArrowSchema DeepCopySchema(const struct ArrowSchema* src) {
  UniqueArrowSchema dst;
  if (src == nullptr || src->release == nullptr) {
    return dst;
  }
  auto priv = std::make_unique<OwnedSchemaData>();
  priv->format = src->format != nullptr ? src->format : "";
  priv->name = src->name != nullptr ? src->name : "";
  if (src->n_children > 0 && src->children != nullptr) {
    const size_t n = static_cast<size_t>(src->n_children);
    priv->children.resize(n);
    priv->child_ptrs.resize(n);
    for (size_t i = 0; i < n; ++i) {
      auto child = DeepCopySchema(src->children[i]);
      child.move(&priv->children[i]);
      priv->child_ptrs[i] = &priv->children[i];
    }
  }

  struct ArrowSchema* raw = dst.get();
  raw->format = src->format != nullptr ? priv->format.c_str() : nullptr;
  raw->name = src->name != nullptr ? priv->name.c_str() : nullptr;
  raw->metadata = nullptr;
  raw->flags = src->flags;
  raw->n_children = src->n_children;
  raw->children = priv->child_ptrs.empty() ? nullptr : priv->child_ptrs.data();
  raw->dictionary = nullptr;
  raw->private_data = priv.release();
  raw->release = &ReleaseOwnedSchema;
  return dst;
}

struct OwnedPrimitiveArrayData {
  // uint64_t storage guarantees 8-byte alignment for all Arrow fixed-width primitive types.
  std::vector<uint64_t> data_words;
  std::vector<uint8_t> validity;
  const void* buffers[2] = {nullptr, nullptr};
};

inline void ReleaseOwnedPrimitiveArray(struct ArrowArray* array) {
  if (array == nullptr || array->release == nullptr) {
    return;
  }
  delete static_cast<OwnedPrimitiveArrayData*>(array->private_data);
  array->private_data = nullptr;
  array->release = nullptr;
}

template <typename StorageT, typename InputT>
inline void WriteNumericValues(const std::vector<InputT>& values,
                               std::vector<uint64_t>* out_words) {
  const size_t n_bytes = values.size() * sizeof(StorageT);
  out_words->assign((n_bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t), 0);
  auto* dst = reinterpret_cast<StorageT*>(out_words->data());
  for (size_t i = 0; i < values.size(); ++i) {
    dst[i] = static_cast<StorageT>(values[i]);
  }
}

template <typename T>
inline UniqueArrowArray MakePrimitiveArray(ArrowType type, const std::vector<T>& values,
                                           const std::vector<int64_t>& null_indices = {},
                                           int64_t offset = 0) {
  UniqueArrowArray array;
  auto priv = std::make_unique<OwnedPrimitiveArrayData>();
  const size_t n = values.size();

  if (n > 0) {
    switch (type) {
      case ArrowType::INT8: WriteNumericValues<int8_t>(values, &priv->data_words); break;
      case ArrowType::INT16: WriteNumericValues<int16_t>(values, &priv->data_words); break;
      case ArrowType::INT32: WriteNumericValues<int32_t>(values, &priv->data_words); break;
      case ArrowType::INT64: WriteNumericValues<int64_t>(values, &priv->data_words); break;
      case ArrowType::UINT8: WriteNumericValues<uint8_t>(values, &priv->data_words); break;
      case ArrowType::UINT16: WriteNumericValues<uint16_t>(values, &priv->data_words); break;
      case ArrowType::UINT32: WriteNumericValues<uint32_t>(values, &priv->data_words); break;
      case ArrowType::UINT64: WriteNumericValues<uint64_t>(values, &priv->data_words); break;
      case ArrowType::FLOAT: WriteNumericValues<float>(values, &priv->data_words); break;
      case ArrowType::DOUBLE: WriteNumericValues<double>(values, &priv->data_words); break;
      case ArrowType::BOOL: {
        const size_t n_bytes = (n + 7) / 8;
        priv->data_words.assign((n_bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t), 0);
        auto* bits = reinterpret_cast<uint8_t*>(priv->data_words.data());
        for (size_t i = 0; i < n; ++i) {
          if (static_cast<bool>(values[i])) {
            bits[i >> 3] |= static_cast<uint8_t>(uint8_t{1} << (i & 7));
          }
        }
        break;
      }
      default: break;
    }
    priv->buffers[1] = priv->data_words.data();
  }

  int64_t null_count = 0;
  if (!null_indices.empty()) {
    priv->validity.assign((n + 7) / 8, 0xFF);
    for (int64_t idx : null_indices) {
      if (idx >= 0 && static_cast<size_t>(idx) < n) {
        const size_t u = static_cast<size_t>(idx);
        priv->validity[u >> 3] &= static_cast<uint8_t>(~(uint8_t{1} << (u & 7)));
      }
    }
    priv->buffers[0] = priv->validity.data();
    for (int64_t i = offset; i < static_cast<int64_t>(n); ++i) {
      if (!ArrowBitGet(priv->validity.data(), i)) {
        ++null_count;
      }
    }
  }

  struct ArrowArray* raw = array.get();
  raw->length = static_cast<int64_t>(n) - offset;
  raw->null_count = null_count;
  raw->offset = offset;
  raw->n_buffers = 2;
  raw->n_children = 0;
  raw->buffers = priv->buffers;
  raw->children = nullptr;
  raw->dictionary = nullptr;
  raw->private_data = priv.release();
  raw->release = &ReleaseOwnedPrimitiveArray;
  return array;
}

struct OwnedStructArrayData {
  std::vector<struct ArrowArray> children;
  std::vector<struct ArrowArray*> child_ptrs;
  const void* buffers[1] = {nullptr};
};

inline void ReleaseOwnedStructArray(struct ArrowArray* array) {
  if (array == nullptr || array->release == nullptr) {
    return;
  }
  auto* priv = static_cast<OwnedStructArrayData*>(array->private_data);
  if (priv != nullptr) {
    for (auto& child : priv->children) {
      if (child.release != nullptr) {
        child.release(&child);
      }
    }
    delete priv;
  }
  array->private_data = nullptr;
  array->release = nullptr;
}

inline UniqueArrowArray MakeStructArrayFromChildren(std::vector<UniqueArrowArray> children,
                                                    int64_t length, int64_t offset = 0) {
  UniqueArrowArray array;
  auto priv = std::make_unique<OwnedStructArrayData>();
  priv->children.resize(children.size());
  priv->child_ptrs.resize(children.size());
  for (size_t i = 0; i < children.size(); ++i) {
    children[i].move(&priv->children[i]);
    priv->child_ptrs[i] = &priv->children[i];
  }

  struct ArrowArray* raw = array.get();
  raw->length = length;
  raw->null_count = 0;
  raw->offset = offset;
  raw->n_buffers = 1;
  raw->n_children = static_cast<int64_t>(priv->children.size());
  raw->buffers = priv->buffers;
  raw->children = priv->child_ptrs.empty() ? nullptr : priv->child_ptrs.data();
  raw->dictionary = nullptr;
  raw->private_data = priv.release();
  raw->release = &ReleaseOwnedStructArray;
  return array;
}

template <typename T>
inline UniqueArrowArray MakeStructArray(const std::vector<ArrowType>& field_types,
                                        const std::vector<std::vector<T>>& columns) {
  std::vector<UniqueArrowArray> children;
  children.reserve(columns.size());
  const int64_t length = columns.empty() ? 0 : static_cast<int64_t>(columns[0].size());
  for (size_t j = 0; j < columns.size(); ++j) {
    children.emplace_back(MakePrimitiveArray<T>(field_types[j], columns[j]));
  }
  return MakeStructArrayFromChildren(std::move(children), length);
}

struct OwnedVectorStreamData {
  UniqueArrowSchema schema;
  std::vector<UniqueArrowArray> chunks;
  size_t cursor = 0;
  std::string last_error;
};

inline int VectorStreamGetSchema(struct ArrowArrayStream* stream, struct ArrowSchema* out) {
  auto* priv = static_cast<OwnedVectorStreamData*>(stream->private_data);
  auto copy = DeepCopySchema(priv->schema.get());
  copy.move(out);
  return 0;
}

inline int VectorStreamGetNext(struct ArrowArrayStream* stream, struct ArrowArray* out) {
  auto* priv = static_cast<OwnedVectorStreamData*>(stream->private_data);
  if (priv->cursor >= priv->chunks.size()) {
    *out = {};
    return 0;
  }
  priv->chunks[priv->cursor++].move(out);
  return 0;
}

inline const char* VectorStreamGetLastError(struct ArrowArrayStream* stream) {
  auto* priv = static_cast<OwnedVectorStreamData*>(stream->private_data);
  return priv->last_error.c_str();
}

inline void ReleaseOwnedVectorStream(struct ArrowArrayStream* stream) {
  if (stream == nullptr || stream->release == nullptr) {
    return;
  }
  delete static_cast<OwnedVectorStreamData*>(stream->private_data);
  stream->private_data = nullptr;
  stream->release = nullptr;
}

inline UniqueArrowArrayStream MakeStream(UniqueArrowSchema schema,
                                         std::vector<UniqueArrowArray> chunks) {
  UniqueArrowArrayStream stream;
  auto priv = std::make_unique<OwnedVectorStreamData>();
  priv->schema = std::move(schema);
  priv->chunks = std::move(chunks);

  struct ArrowArrayStream* raw = stream.get();
  raw->get_schema = &VectorStreamGetSchema;
  raw->get_next = &VectorStreamGetNext;
  raw->get_last_error = &VectorStreamGetLastError;
  raw->release = &ReleaseOwnedVectorStream;
  raw->private_data = priv.release();
  return stream;
}

}  // namespace arrow_test
}  // namespace Falcata

#endif  // FALCATA_TESTS_CPP_TESTS_ARROW_TEST_UTILS_HPP_
