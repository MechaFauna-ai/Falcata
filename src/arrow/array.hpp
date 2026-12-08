/*!
 * Copyright (c) 2026-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Author: Oliver Borchert
 */

#ifndef FALCATA_SRC_ARROW_ARRAY_HPP_
#define FALCATA_SRC_ARROW_ARRAY_HPP_

#include <Falcata/arrow.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace Falcata {

/* ------------------------------------------- TYPES ------------------------------------------- */

class ArrowException : public std::runtime_error {
 public:
  explicit ArrowException(const std::string& msg) : std::runtime_error(msg) {}
};

enum class ArrowType {
  INT8,
  INT16,
  INT32,
  INT64,
  UINT8,
  UINT16,
  UINT32,
  UINT64,
  FLOAT,
  DOUBLE,
  BOOL,
  STRUCT,
};

inline const char* ArrowTypeString(ArrowType type) noexcept {
  switch (type) {
    case ArrowType::INT8: return "int8";
    case ArrowType::INT16: return "int16";
    case ArrowType::INT32: return "int32";
    case ArrowType::INT64: return "int64";
    case ArrowType::UINT8: return "uint8";
    case ArrowType::UINT16: return "uint16";
    case ArrowType::UINT32: return "uint32";
    case ArrowType::UINT64: return "uint64";
    case ArrowType::FLOAT: return "float";
    case ArrowType::DOUBLE: return "double";
    case ArrowType::BOOL: return "bool";
    case ArrowType::STRUCT: return "struct";
  }
  return "unknown";
}

inline bool ArrowBitGet(const uint8_t* bits, int64_t i) noexcept {
  const size_t u = static_cast<size_t>(i);
  return ((bits[u >> 3] >> (u & 7u)) & 1u) != 0;
}

/* ------------------------------------------- RAII -------------------------------------------- */

/**
 * @brief Move-only RAII wrapper for Arrow C Data/Stream Interface structs
 *        (ArrowSchema, ArrowArray, ArrowArrayStream).
 */
template <typename T>
class UniqueArrow {
 public:
  UniqueArrow() noexcept : raw_{} {}

  explicit UniqueArrow(T* src) noexcept : raw_{} {
    if (src != nullptr) {
      raw_ = *src;
      src->release = nullptr;
    }
  }

  UniqueArrow(UniqueArrow&& other) noexcept : raw_(other.raw_) {
    other.raw_ = {};
  }

  UniqueArrow& operator=(UniqueArrow&& other) noexcept {
    if (this != &other) {
      reset();
      raw_ = other.raw_;
      other.raw_ = {};
    }
    return *this;
  }

  UniqueArrow(const UniqueArrow&) = delete;
  UniqueArrow& operator=(const UniqueArrow&) = delete;

  ~UniqueArrow() { reset(); }

  void reset() noexcept {
    if (raw_.release != nullptr) {
      raw_.release(&raw_);
    }
    raw_ = {};
  }

  void move(T* dst) noexcept {
    *dst = raw_;
    raw_ = {};
  }

  T* get() noexcept { return &raw_; }
  const T* get() const noexcept { return &raw_; }
  T* operator->() noexcept { return &raw_; }
  const T* operator->() const noexcept { return &raw_; }

 private:
  T raw_;
};

using UniqueArrowSchema = UniqueArrow<struct ArrowSchema>;
using UniqueArrowArray = UniqueArrow<struct ArrowArray>;
using UniqueArrowArrayStream = UniqueArrow<struct ArrowArrayStream>;

/* ----------------------------------------- VALIDATION ---------------------------------------- */

constexpr int kMaxArrowDepth = 64;

/**
 * @brief Parse an Arrow C Data Interface format string into a supported ArrowType.
 *        Zero-allocation on the valid path.
 */
inline ArrowType ParseArrowFormat(const char* format) {
  if (format == nullptr || format[0] == '\0') {
    throw ArrowException("Invalid Arrow schema: format is NULL or empty");
  }
  if (format[1] == '\0') {
    switch (format[0]) {
      case 'c': return ArrowType::INT8;
      case 's': return ArrowType::INT16;
      case 'i': return ArrowType::INT32;
      case 'l': return ArrowType::INT64;
      case 'C': return ArrowType::UINT8;
      case 'S': return ArrowType::UINT16;
      case 'I': return ArrowType::UINT32;
      case 'L': return ArrowType::UINT64;
      case 'f': return ArrowType::FLOAT;
      case 'g': return ArrowType::DOUBLE;
      case 'b': return ArrowType::BOOL;
      default: break;
    }
  } else if (format[0] == '+' && format[1] == 's' && format[2] == '\0') {
    return ArrowType::STRUCT;
  }
  throw ArrowException("Unsupported Arrow type: format '" + std::string(format) + "'");
}

/**
 * @brief Validate an ArrowSchema (and its children for structs) and return its ArrowType.
 *        Zero-allocation on the valid path.
 */
inline ArrowType ValidateArrowSchema(const struct ArrowSchema* schema, int depth = 0) {
  if (depth > kMaxArrowDepth) {
    throw ArrowException("Invalid Arrow schema: nesting depth exceeds maximum");
  }
  if (schema == nullptr) {
    throw ArrowException("Invalid Arrow schema: schema is NULL");
  }
  if (schema->release == nullptr) {
    throw ArrowException("Invalid Arrow schema: the schema was already released");
  }
  if (schema->dictionary != nullptr) {
    throw ArrowException("Unsupported Arrow type: dictionary-encoded arrays are not supported");
  }
  if (schema->n_children < 0) {
    throw ArrowException("Invalid Arrow schema: n_children is negative (" +
                         std::to_string(schema->n_children) + ")");
  }
  if (schema->n_children > 0 && schema->children == nullptr) {
    throw ArrowException("Invalid Arrow schema: n_children is " +
                         std::to_string(schema->n_children) + " but children is NULL");
  }
  const ArrowType type = ParseArrowFormat(schema->format);
  if (type == ArrowType::STRUCT) {
    for (int64_t i = 0; i < schema->n_children; ++i) {
      if (schema->children[i] == nullptr) {
        throw ArrowException("Invalid Arrow schema: child " + std::to_string(i) + " is NULL");
      }
      ValidateArrowSchema(schema->children[i], depth + 1);
    }
  } else if (schema->n_children != 0) {
    throw ArrowException("Invalid Arrow schema: primitive type must have 0 children, got " +
                         std::to_string(schema->n_children));
  }
  return type;
}

inline void ValidateArrowArrayCommon(const struct ArrowArray* array) {
  if (array == nullptr) {
    throw ArrowException("Invalid Arrow array: array is NULL");
  }
  if (array->release == nullptr) {
    throw ArrowException("Invalid Arrow array: the array was already released");
  }
  if (array->length < 0) {
    throw ArrowException("Invalid Arrow array: length is negative (" +
                         std::to_string(array->length) + ")");
  }
  if (array->offset < 0) {
    throw ArrowException("Invalid Arrow array: offset is negative (" +
                         std::to_string(array->offset) + ")");
  }
  if (array->offset > std::numeric_limits<int64_t>::max() - array->length) {
    throw ArrowException("Invalid Arrow array: offset + length overflows int64");
  }
  if (array->null_count < -1 || array->null_count > array->length) {
    throw ArrowException("Invalid Arrow array: null_count (" + std::to_string(array->null_count) +
                         ") is out of range for length " + std::to_string(array->length));
  }
  if (array->n_buffers < 0) {
    throw ArrowException("Invalid Arrow array: n_buffers is negative (" +
                         std::to_string(array->n_buffers) + ")");
  }
  if (array->n_buffers > 0 && array->buffers == nullptr) {
    throw ArrowException("Invalid Arrow array: n_buffers is " + std::to_string(array->n_buffers) +
                         " but buffers is NULL");
  }
  if (array->n_children < 0) {
    throw ArrowException("Invalid Arrow array: n_children is negative (" +
                         std::to_string(array->n_children) + ")");
  }
  if (array->n_children > 0 && array->children == nullptr) {
    throw ArrowException("Invalid Arrow array: n_children is " + std::to_string(array->n_children) +
                         " but children is NULL");
  }
  if (array->dictionary != nullptr) {
    throw ArrowException("Invalid Arrow array: unexpected non-NULL dictionary");
  }
}

inline void ValidatePrimitiveArrowArray(const struct ArrowArray* array) {
  ValidateArrowArrayCommon(array);
  if (array->n_buffers != 2) {
    throw ArrowException("Invalid Arrow array: primitive array must have 2 buffers, got " +
                         std::to_string(array->n_buffers));
  }
  if (array->n_children != 0) {
    throw ArrowException("Invalid Arrow array: primitive array must have 0 children, got " +
                         std::to_string(array->n_children));
  }
  if (array->null_count > 0 && array->buffers[0] == nullptr) {
    throw ArrowException("Invalid Arrow array: null_count > 0 but validity buffer is NULL");
  }
  if (array->length > 0 && array->buffers[1] == nullptr) {
    throw ArrowException("Invalid Arrow array: data buffer is NULL for non-empty array");
  }
}

inline void ValidateArrowArrayWithValidatedSchema(ArrowType type,
                                                  const struct ArrowSchema* schema,
                                                  const struct ArrowArray* array,
                                                  int depth = 0) {
  if (depth > kMaxArrowDepth) {
    throw ArrowException("Invalid Arrow array: nesting depth exceeds maximum");
  }
  if (type != ArrowType::STRUCT) {
    ValidatePrimitiveArrowArray(array);
    return;
  }
  ValidateArrowArrayCommon(array);
  if (array->n_buffers != 1) {
    throw ArrowException("Invalid Arrow array: struct array must have 1 buffer, got " +
                         std::to_string(array->n_buffers));
  }
  if (array->null_count > 0 && array->buffers[0] == nullptr) {
    throw ArrowException("Invalid Arrow array: null_count > 0 but validity buffer is NULL");
  }
  if (array->n_children != schema->n_children) {
    throw ArrowException("Invalid Arrow array: struct has " + std::to_string(array->n_children) +
                         " children, expected " + std::to_string(schema->n_children));
  }
  const int64_t required_child_len = array->offset + array->length;
  for (int64_t i = 0; i < array->n_children; ++i) {
    const struct ArrowArray* child = array->children[i];
    if (child == nullptr) {
      throw ArrowException("Invalid Arrow array: child " + std::to_string(i) + " is NULL");
    }
    const ArrowType child_type = ParseArrowFormat(schema->children[i]->format);
    ValidateArrowArrayWithValidatedSchema(child_type, schema->children[i], child, depth + 1);
    if (child->length < required_child_len) {
      throw ArrowException("Invalid Arrow array: struct child " + std::to_string(i) +
                           " has length " + std::to_string(child->length) +
                           ", shorter than parent offset + length (" +
                           std::to_string(required_child_len) + ")");
    }
  }
}

/**
 * @brief Validate an Arrow array against its schema before any of its values are read.
 * The values are read straight from the buffers, so a negative length or offset, a missing or
 * NULL data buffer, a buffer count or child count that does not match the type, or a struct
 * child shorter than its parent would otherwise be read out of bounds. Zero-allocation on the
 * valid path, O(1) per fixed-width array.
 */
inline void ValidateArrowArray(const struct ArrowSchema* schema, const struct ArrowArray* array) {
  const ArrowType type = ValidateArrowSchema(schema);
  ValidateArrowArrayWithValidatedSchema(type, schema, array, 0);
}

/* --------------------------------------------------------------------------------------------- */
/*                                         CHUNKED ARRAY                                         */
/* --------------------------------------------------------------------------------------------- */

class ArrowChunkedArray {
  ArrowType type_;
  UniqueArrowSchema schema_;
  std::vector<ArrowType> child_types_;
  std::vector<UniqueArrowArray> chunks_;

  void InitSchemaType() {
    type_ = ValidateArrowSchema(schema_.get());
    if (type_ == ArrowType::STRUCT) {
      const int64_t n = schema_->n_children;
      child_types_.resize(static_cast<size_t>(n));
      for (int64_t i = 0; i < n; ++i) {
        child_types_[static_cast<size_t>(i)] = ParseArrowFormat(schema_->children[i]->format);
      }
    }
  }

  void ValidateChunk(const struct ArrowArray* chunk) const {
    if (type_ != ArrowType::STRUCT) {
      ValidatePrimitiveArrowArray(chunk);
      return;
    }
    ValidateArrowArrayCommon(chunk);
    if (chunk->n_buffers != 1) {
      throw ArrowException("Invalid Arrow array: struct array must have 1 buffer, got " +
                           std::to_string(chunk->n_buffers));
    }
    if (chunk->null_count > 0 && chunk->buffers[0] == nullptr) {
      throw ArrowException("Invalid Arrow array: null_count > 0 but validity buffer is NULL");
    }
    const int64_t n_fields = static_cast<int64_t>(child_types_.size());
    if (chunk->n_children != n_fields) {
      throw ArrowException("Invalid Arrow array: struct has " + std::to_string(chunk->n_children) +
                           " children, expected " + std::to_string(n_fields));
    }
    const int64_t required_child_len = chunk->offset + chunk->length;
    for (int64_t i = 0; i < n_fields; ++i) {
      const struct ArrowArray* child = chunk->children[i];
      if (child == nullptr) {
        throw ArrowException("Invalid Arrow array: child " + std::to_string(i) + " is NULL");
      }
      const ArrowType child_type = child_types_[static_cast<size_t>(i)];
      if (child_type != ArrowType::STRUCT) {
        ValidatePrimitiveArrowArray(child);
      } else {
        ValidateArrowArrayWithValidatedSchema(child_type, schema_->children[i], child, 1);
      }
      if (child->length < required_child_len) {
        throw ArrowException("Invalid Arrow array: struct child " + std::to_string(i) +
                             " has length " + std::to_string(child->length) +
                             ", shorter than parent offset + length (" +
                             std::to_string(required_child_len) + ")");
      }
    }
  }

 public:
  class View;
  template <typename ArrowT, typename OutputT>
  class Visitor;
  template <typename ArrowT, typename OutputT>
  class Iterator;

  /**
   * @brief Construct a new chunked Arrow array from an array stream.
   * The stream is consumed and the chunked Arrow array takes ownership of the schema and all
   * chunks. Upon destruction, the release callback is called for the schema and all chunks.
   *
   * @param stream The Arrow array stream to consume.
   */
  explicit ArrowChunkedArray(ArrowArrayStream* stream) {
    if (stream == nullptr) {
      throw ArrowException("Arrow array stream is NULL");
    }
    UniqueArrowArrayStream owned_stream(stream);
    if (owned_stream->release == nullptr) {
      throw ArrowException("Invalid Arrow array stream: the stream was already released");
    }
    if (owned_stream->get_schema == nullptr || owned_stream->get_next == nullptr) {
      throw ArrowException("Invalid Arrow array stream: missing required callback");
    }

    auto last_error = [&owned_stream]() -> std::string {
      if (owned_stream->get_last_error != nullptr) {
        const char* msg = owned_stream->get_last_error(owned_stream.get());
        if (msg != nullptr) {
          return std::string(msg);
        }
      }
      return "unknown error";
    };

    // Extract the schema
    const int schema_ret = owned_stream->get_schema(owned_stream.get(), schema_.get());
    if (schema_ret != 0) {
      throw ArrowException("Failed to get schema from Arrow array stream: " + last_error());
    }

    // Parse and validate the schema once
    InitSchemaType();

    // Extract all chunks
    while (true) {
      UniqueArrowArray chunk;
      const int next_ret = owned_stream->get_next(owned_stream.get(), chunk.get());
      if (next_ret != 0) {
        throw ArrowException("Failed to get next chunk from Arrow array stream: " + last_error());
      }
      if (chunk->release == nullptr) break;
      ValidateChunk(chunk.get());
      chunks_.emplace_back(std::move(chunk));
    }
  }

  /**
   * @brief Construct a new chunked Arrow array from a list of Arrow arrays and a schema.
   * The chunked Arrow array takes ownership of the schema and all chunks. Upon destruction,
   * the release callback is called for the schema and all chunks.
   *
   * @param n_chunks The number of Arrow arrays.
   * @param chunks Pointer to the list of Arrow arrays.
   * @param schema Pointer to the schema of all Arrow arrays.
   */
  explicit ArrowChunkedArray(int64_t n_chunks, struct ArrowArray* chunks,
                             struct ArrowSchema* schema) {
    // Take ownership upfront so any validation failure still releases caller-provided resources.
    if (schema != nullptr) {
      schema_ = UniqueArrowSchema(schema);
    }
    if (n_chunks > 0 && chunks != nullptr) {
      chunks_.reserve(static_cast<size_t>(n_chunks));
      for (int64_t i = 0; i < n_chunks; ++i) {
        chunks_.emplace_back(&chunks[i]);
      }
    }
    if (schema == nullptr) {
      throw ArrowException("Arrow schema is NULL");
    }
    if (n_chunks < 0) {
      throw ArrowException("The number of Arrow chunks must be non-negative, got " +
                           std::to_string(n_chunks));
    }
    if (n_chunks > 0 && chunks == nullptr) {
      throw ArrowException("Arrow chunks is NULL but n_chunks is " + std::to_string(n_chunks));
    }

    InitSchemaType();
    for (const auto& chunk : chunks_) {
      ValidateChunk(chunk.get());
    }
  }

  /**
   * @brief Whether the chunked array is a struct and has multiple fields.
   * A struct chunked array is typically interpreted as a table.
   */
  bool is_struct() const { return type_ == ArrowType::STRUCT; }

  /**
   * @brief Get the length of the chunked array as the sum of all chunk lengths.
   *
   * @return int64_t The total number of elements.
   */
  int64_t get_length() const {
    int64_t length = 0;
    for (const auto& chunk : chunks_) {
      if (chunk->length > std::numeric_limits<int64_t>::max() - length) {
        throw ArrowException("Invalid Arrow chunked array: total length overflows int64");
      }
      length += chunk->length;
    }
    return length;
  }

  /**
   * @brief Get the number of fields in the chunked array.
   *
   * @return int64_t The number of fields.
   */
  int64_t get_num_fields() const {
    if (!is_struct()) {
      Log::Fatal("Expected struct type for array, got %s", ArrowTypeString(type_));
    }
    return schema_.get()->n_children;
  }

  /**
   * @brief Obtain a view on the chunked array to visit its values.
   *
   * @return View The view on the array.
   */
  View view() const {
    std::vector<const struct ArrowArray*> chunk_ptrs;
    chunk_ptrs.reserve(chunks_.size());
    for (const auto& chunk : chunks_) {
      // Skip empty chunks to avoid additional complexity in the iterator
      if (chunk->length == 0) continue;
      chunk_ptrs.push_back(chunk.get());
    }
    return View(type_, schema_.get(), std::move(chunk_ptrs));
  }

  /**
   * @brief Direct column-buffer descriptors for a non-empty struct chunk.
   *
   * Lets columnar consumers (such as batch prediction) iterate contiguous Arrow buffers per
   * chunk without per-cell std::function indirection or chunk binary search.
   */
  struct StructChunk {
    struct Column {
      const void* data = nullptr;
      const uint8_t* validity = nullptr;
      int64_t offset = 0;
    };
    int64_t length = 0;
    int64_t row_offset = 0;
    std::vector<Column> columns;
  };

  /**
   * @brief Validate a struct chunked array and extract direct per-chunk column descriptors.
   *        Enforces the same schema, child-count, slice-bound, and supported-type checks as
   *        View::field() + View::visit().
   */
  void ExtractStructChunks(std::vector<ArrowType>* out_types,
                           std::vector<StructChunk>* out_chunks) const {
    if (!is_struct()) {
      Log::Fatal("Expected struct type for array, got %s", ArrowTypeString(type_));
    }
    const int64_t n_fields = static_cast<int64_t>(child_types_.size());
    for (ArrowType col_type : child_types_) {
      if (col_type == ArrowType::STRUCT) {
        Log::Fatal("Unsupported Arrow type: %s", ArrowTypeString(col_type));
      }
    }
    *out_types = child_types_;

    out_chunks->clear();
    out_chunks->reserve(chunks_.size());
    int64_t running_row = 0;
    for (const auto& chunk_uptr : chunks_) {
      const struct ArrowArray* chunk = chunk_uptr.get();
      if (chunk->length == 0) continue;
      if (chunk->n_children < n_fields) {
        Log::Fatal("Arrow chunk has %s children, fewer than its schema's %s",
                   std::to_string(chunk->n_children).c_str(), std::to_string(n_fields).c_str());
      }
      StructChunk sc;
      sc.length = chunk->length;
      sc.row_offset = running_row;
      sc.columns.resize(static_cast<size_t>(n_fields));
      for (int64_t j = 0; j < n_fields; ++j) {
        const struct ArrowArray* child = chunk->children[j];
        if (chunk->offset < 0 || chunk->length < 0 ||
            chunk->offset > std::numeric_limits<int64_t>::max() - chunk->length ||
            child->length < chunk->offset + chunk->length) {
          Log::Fatal("Arrow struct child %s has length %s, shorter than its parent's offset %s plus length %s",
                     std::to_string(j).c_str(), std::to_string(child->length).c_str(),
                     std::to_string(chunk->offset).c_str(), std::to_string(chunk->length).c_str());
        }
        StructChunk::Column col;
        col.data = child->buffers[1];
        // Match Visitor::is_valid(): treat a column as non-null iff its validity bitmap is absent,
        // avoiding divergence from Dataset-from-Arrow on producers with stale null_count == 0.
        col.validity = static_cast<const uint8_t*>(child->buffers[0]);
        col.offset = child->offset + chunk->offset;
        sc.columns[static_cast<size_t>(j)] = col;
      }
      running_row += chunk->length;
      out_chunks->push_back(std::move(sc));
    }
  }

  /* ------------------------------------------------------------------------------------------- */
  /*                                             VIEW                                            */
  /* ------------------------------------------------------------------------------------------- */

  class View {
    friend class ArrowChunkedArray;

    ArrowType type_;
    const struct ArrowSchema* schema_;
    std::vector<const struct ArrowArray*> chunks_;
    // Shallow, non-owning copies of struct children re-based onto their parent's slice (see
    // field()); chunks_ may point into them, so the view keeps them alive.
    std::vector<std::shared_ptr<const struct ArrowArray>> slices_;

    View(ArrowType type, const struct ArrowSchema* schema,
         std::vector<const struct ArrowArray*> chunks,
         std::vector<std::shared_ptr<const struct ArrowArray>> slices = {})
        : type_(type), schema_(schema), chunks_(std::move(chunks)), slices_(std::move(slices)) {}

   public:
    ArrowType type() const { return type_; }
    const std::vector<const struct ArrowArray*>& chunks() const { return chunks_; }
    explicit View(std::vector<View> views) {
      if (views.empty()) {
        Log::Fatal("Cannot concatenate an empty list of Arrow views");
      }
      type_ = views[0].type_;
      schema_ = views[0].schema_;
      for (auto it = views.begin(), end = views.end(); it != end; ++it) {
        if (it->type_ != type_) {
          Log::Fatal("All views must have the same type, but got %s and %s",
                     ArrowTypeString(it->type_), ArrowTypeString(type_));
        }
        chunks_.insert(chunks_.end(), it->chunks_.begin(), it->chunks_.end());
        slices_.insert(slices_.end(), it->slices_.begin(), it->slices_.end());
      }
    }

    /**
     * @brief Obtain a view on the field at the given index.
     * This method assumes that the view has a type "struct".
     *
     * @param field_idx The index of the field to view.
     * @return View A view on the field at the given index.
     */
    View field(int64_t field_idx) const {
      if (type_ != ArrowType::STRUCT) {
        Log::Fatal("Expected struct type for array, got %s", ArrowTypeString(type_));
      }

      if (field_idx < 0 || field_idx >= schema_->n_children) {
        Log::Fatal("Field index %s is out of range for a struct with %s fields",
                   std::to_string(field_idx).c_str(), std::to_string(schema_->n_children).c_str());
      }

      std::vector<const struct ArrowArray*> chunk_ptrs;
      std::vector<std::shared_ptr<const struct ArrowArray>> slices;
      chunk_ptrs.reserve(chunks_.size());
      for (const auto& chunk : chunks_) {
        if (field_idx >= chunk->n_children) {
          Log::Fatal("Arrow chunk has %s children, fewer than its schema's %s",
                     std::to_string(chunk->n_children).c_str(), std::to_string(schema_->n_children).c_str());
        }
        const struct ArrowArray* child = chunk->children[field_idx];
        // Element i of a struct is element (parent offset + i) of each child: a sliced struct
        // keeps its offset and length on the parent and leaves the children whole.
        if (chunk->offset < 0 || chunk->length < 0 ||
            chunk->offset > std::numeric_limits<int64_t>::max() - chunk->length ||
            child->length < chunk->offset + chunk->length) {
          Log::Fatal("Arrow struct child %s has length %s, shorter than its parent's offset %s plus length %s",
                     std::to_string(field_idx).c_str(), std::to_string(child->length).c_str(),
                     std::to_string(chunk->offset).c_str(), std::to_string(chunk->length).c_str());
        }
        if (chunk->offset == 0 && child->length == chunk->length) {
          chunk_ptrs.push_back(child);
          continue;
        }
        auto slice = std::make_shared<struct ArrowArray>(*child);
        slice->offset = child->offset + chunk->offset;
        slice->length = chunk->length;
        slice->release = nullptr;  // non-owning: the parent chunk still owns the buffers
        slice->private_data = nullptr;
        chunk_ptrs.push_back(slice.get());
        slices.push_back(std::move(slice));
      }

      const ArrowType child_type = ParseArrowFormat(schema_->children[field_idx]->format);
      return View(child_type, schema_->children[field_idx], std::move(chunk_ptrs), std::move(slices));
    }

    /**
     * @brief Visit the chunked array with a visitor created from the schema type.
     * The visitor allows accessing all values from the chunked array, casting to the desired
     * output type.
     *
     * @tparam OutputT The desired output type.
     * @tparam F The type of the visitor function, which must be invocable with a
     *           `Visitor<ArrowT, OutputT>`
     * @param f The visitor function to invoke with the created visitor.
     * @return decltype(auto) The result of invoking the visitor function with the created visitor.
     */
    template <typename OutputT, typename F>
    decltype(auto) visit(F&& f) const {
      // Switch on the schema type and construct the appropriate visitor
      switch (type_) {
        case ArrowType::INT8:
          return f(Visitor<int8_t, OutputT>(chunks_, slices_));
        case ArrowType::INT16:
          return f(Visitor<int16_t, OutputT>(chunks_, slices_));
        case ArrowType::INT32:
          return f(Visitor<int32_t, OutputT>(chunks_, slices_));
        case ArrowType::INT64:
          return f(Visitor<int64_t, OutputT>(chunks_, slices_));
        case ArrowType::UINT8:
          return f(Visitor<uint8_t, OutputT>(chunks_, slices_));
        case ArrowType::UINT16:
          return f(Visitor<uint16_t, OutputT>(chunks_, slices_));
        case ArrowType::UINT32:
          return f(Visitor<uint32_t, OutputT>(chunks_, slices_));
        case ArrowType::UINT64:
          return f(Visitor<uint64_t, OutputT>(chunks_, slices_));
        case ArrowType::FLOAT:
          return f(Visitor<float, OutputT>(chunks_, slices_));
        case ArrowType::DOUBLE:
          return f(Visitor<double, OutputT>(chunks_, slices_));
        case ArrowType::BOOL:
          return f(Visitor<bool, OutputT>(chunks_, slices_));
        default:
          Log::Fatal("Unsupported Arrow type: %s", ArrowTypeString(type_));
      }
    }
  };

  /* ------------------------------------------------------------------------------------------- */
  /*                                           VISITOR                                           */
  /* ------------------------------------------------------------------------------------------- */

  template <typename ArrowT, typename OutputT>
  class Visitor {
    friend class View;
    friend class Iterator<ArrowT, OutputT>;

    std::vector<const struct ArrowArray*> chunks_;
    std::vector<int64_t> chunk_offsets_;
    // keeps the view's re-based struct children alive for a visitor that outlives its view
    std::vector<std::shared_ptr<const struct ArrowArray>> slices_;

    Visitor(std::vector<const struct ArrowArray*> chunks,
            std::vector<std::shared_ptr<const struct ArrowArray>> slices)
        : chunks_(chunks), slices_(std::move(slices)) {
      // Derive chunk offsets
      chunk_offsets_.reserve(chunks.size() + 1);
      chunk_offsets_.push_back(0);
      for (const auto& chunk : chunks) {
        chunk_offsets_.push_back(chunk_offsets_.back() + chunk->length);
      }
    }

    bool is_valid(int64_t chunk_idx, int64_t element_idx) const {
      auto arr = chunks_[chunk_idx];
      return arr->buffers[0] == nullptr ||
             ArrowBitGet(static_cast<const uint8_t*>(arr->buffers[0]), arr->offset + element_idx);
    }

    ArrowT get(int64_t chunk_idx, int64_t element_idx) const {
      auto arr = chunks_[chunk_idx];
      auto idx = arr->offset + element_idx;
      if constexpr (std::is_same_v<ArrowT, bool>) {
        return ArrowBitGet(static_cast<const uint8_t*>(arr->buffers[1]), idx);
      } else {
        return static_cast<const ArrowT*>(arr->buffers[1])[idx];
      }
    }

   public:
    using arrow_type = ArrowT;
    const std::vector<const struct ArrowArray*>& chunks() const { return chunks_; }
    const std::vector<int64_t>& chunk_offsets() const { return chunk_offsets_; }
    Iterator<ArrowT, OutputT> begin() const { return Iterator<ArrowT, OutputT>(*this, 0, 0); }
    Iterator<ArrowT, OutputT> end() const {
      return Iterator<ArrowT, OutputT>(*this, chunks_.size(), 0);
    }
  };

  /* ------------------------------------------------------------------------------------------- */
  /*                                           ITERATOR                                          */
  /* ------------------------------------------------------------------------------------------- */

  template <typename ArrowT, typename OutputT>
  class Iterator {
    friend class Visitor<ArrowT, OutputT>;

    const Visitor<ArrowT, OutputT>& visitor_;
    int64_t chunk_idx_;
    int64_t element_idx_;

    Iterator(const Visitor<ArrowT, OutputT>& visitor, int64_t chunk_idx, int64_t element_idx)
        : visitor_(visitor), chunk_idx_(chunk_idx), element_idx_(element_idx) {}

    int64_t full_offset() const { return visitor_.chunk_offsets_[chunk_idx_] + element_idx_; }

   public:
    using iterator_category = std::random_access_iterator_tag;
    using difference_type = int64_t;
    using value_type = OutputT;
    using pointer = value_type*;
    using reference = value_type&;

    /* --------------------------------------- OPERATORS --------------------------------------- */

   public:
    Iterator<ArrowT, OutputT>& operator++() {
      if (element_idx_ + 1 >= visitor_.chunks_[chunk_idx_]->length) {
        element_idx_ = 0;
        chunk_idx_++;
      } else {
        element_idx_++;
      }
      return *this;
    }

    Iterator<ArrowT, OutputT>& operator+=(int64_t c) {
      while (element_idx_ + c >= visitor_.chunks_[chunk_idx_]->length) {
        c -= visitor_.chunks_[chunk_idx_]->length - element_idx_;
        element_idx_ = 0;
        chunk_idx_++;
      }
      element_idx_ += c;
      return *this;
    }

    Iterator<ArrowT, OutputT>& operator--() {
      if (element_idx_ == 0) {
        chunk_idx_--;
        element_idx_ = visitor_.chunks_[chunk_idx_]->length - 1;
      } else {
        element_idx_--;
      }
      return *this;
    }

    Iterator<ArrowT, OutputT>& operator-=(int64_t c) {
      while (c > element_idx_) {
        c -= element_idx_ + 1;
        chunk_idx_--;
        element_idx_ = visitor_.chunks_[chunk_idx_]->length - 1;
      }
      element_idx_ -= c;
      return *this;
    }

    friend int64_t operator-(const Iterator<ArrowT, OutputT>& a,
                             const Iterator<ArrowT, OutputT>& b) {
      auto full_offset_a = a.full_offset();
      auto full_offset_b = b.full_offset();
      return full_offset_a - full_offset_b;
    }

    friend bool operator==(const Iterator<ArrowT, OutputT>& a,
                           const Iterator<ArrowT, OutputT>& b) {
      return a.chunk_idx_ == b.chunk_idx_ && a.element_idx_ == b.element_idx_;
    }

    friend bool operator!=(const Iterator<ArrowT, OutputT>& a,
                           const Iterator<ArrowT, OutputT>& b) {
      return !(a == b);
    }

    /* ----------------------------------------- VALUE ----------------------------------------- */

   private:
    static constexpr OutputT null_default() {
      if constexpr (std::is_floating_point_v<OutputT>) {
        return std::numeric_limits<OutputT>::quiet_NaN();
      } else {
        return OutputT{0};
      }
    }

    OutputT get(int64_t chunk_idx, int64_t element_idx) const {
      if (visitor_.is_valid(chunk_idx, element_idx)) {
        return static_cast<OutputT>(visitor_.get(chunk_idx, element_idx));
      } else {
        return null_default();
      }
    }

   public:
    OutputT operator*() const { return this->get(chunk_idx_, element_idx_); }

    OutputT operator[](int64_t c) const {
      if (visitor_.chunks_.size() == 1) {
        return this->get(0, c);
      }
      auto it =
          std::upper_bound(visitor_.chunk_offsets_.begin(), visitor_.chunk_offsets_.end(), c);
      auto chunk_idx = std::distance(visitor_.chunk_offsets_.begin(), it) - 1;
      auto element_idx = c - visitor_.chunk_offsets_[chunk_idx];
      return this->get(chunk_idx, element_idx);
    }
  };
};

}  // namespace Falcata

#endif  // FALCATA_SRC_ARROW_ARRAY_HPP_
