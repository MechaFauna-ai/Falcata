/*!
 * Copyright (c) 2023-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2023-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Author: Oliver Borchert
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../../src/arrow/array.hpp"
#include "arrow_test_utils.hpp"

using Falcata::ArrowBitGet;
using Falcata::ArrowChunkedArray;
using Falcata::ArrowException;
using Falcata::ArrowType;
using Falcata::ParseArrowFormat;
using Falcata::UniqueArrowArray;
using Falcata::UniqueArrowArrayStream;
using Falcata::UniqueArrowSchema;
using Falcata::ValidateArrowArray;
using Falcata::ValidateArrowSchema;
using Falcata::arrow_test::DeepCopySchema;
using Falcata::arrow_test::MakePrimitiveArray;
using Falcata::arrow_test::MakePrimitiveSchema;
using Falcata::arrow_test::MakeSchemaFromFormat;
using Falcata::arrow_test::MakeStream;
using Falcata::arrow_test::MakeStructArray;
using Falcata::arrow_test::MakeStructSchema;

namespace {

void NoopRelease(struct ArrowArray* array) { array->release = nullptr; }

// Hand a corrupted shallow copy of `chunk` (whose release does nothing, so `chunk` still frees the
// real buffers) to the constructor taking an array of chunks, and expect it to be rejected.
void ExpectRejected(const UniqueArrowSchema& schema, const UniqueArrowArray& chunk,
                    const std::function<void(struct ArrowArray*)>& corrupt) {
  struct ArrowArray shallow = *chunk.get();
  shallow.release = &NoopRelease;
  corrupt(&shallow);
  auto schema_copy = DeepCopySchema(schema.get());
  struct ArrowSchema raw_schema;
  schema_copy.move(&raw_schema);
  EXPECT_THROW(ArrowChunkedArray chunked_array(1, &shallow, &raw_schema), std::exception);
}

std::vector<double> ReadField(const ArrowChunkedArray& chunked_array, int64_t field_idx) {
  std::vector<double> out;
  chunked_array.view().field(field_idx).visit<double>([&](auto v) {
    for (auto it = v.begin(); it != v.end(); ++it) out.push_back(*it);
    EXPECT_EQ(v.end() - v.begin(), static_cast<int64_t>(out.size()));
  });
  return out;
}

}  // namespace

TEST(ArrowChunkedArrayTest, GetLength) {
  // Single chunk
  {
    auto schema = MakePrimitiveSchema(ArrowType::FLOAT);
    std::vector<UniqueArrowArray> chunks;
    chunks.emplace_back(MakePrimitiveArray<float>(ArrowType::FLOAT, {1, 2}));
    ArrowChunkedArray chunked_array(MakeStream(std::move(schema), std::move(chunks)).get());
    ASSERT_EQ(chunked_array.get_length(), 2);
  }

  // Multiple chunks
  {
    auto schema = MakePrimitiveSchema(ArrowType::FLOAT);
    std::vector<UniqueArrowArray> chunks;
    chunks.emplace_back(MakePrimitiveArray<float>(ArrowType::FLOAT, {1, 2}));
    chunks.emplace_back(MakePrimitiveArray<float>(ArrowType::FLOAT, {3, 4, 5, 6}));
    ArrowChunkedArray chunked_array(MakeStream(std::move(schema), std::move(chunks)).get());
    ASSERT_EQ(chunked_array.get_length(), 6);
  }

  // Sliced chunk via offset
  {
    auto schema = MakePrimitiveSchema(ArrowType::BOOL);
    std::vector<UniqueArrowArray> chunks;
    chunks.emplace_back(
        MakePrimitiveArray<bool>(ArrowType::BOOL, {true, false, true, true}, {}, 1));
    ArrowChunkedArray chunked_array(MakeStream(std::move(schema), std::move(chunks)).get());
    ASSERT_EQ(chunked_array.get_length(), 3);
  }
}

TEST(ArrowChunkedArrayTest, GetFields) {
  const std::vector<ArrowType> field_types = {ArrowType::FLOAT, ArrowType::FLOAT};
  auto schema = MakeStructSchema(field_types);
  auto array = MakeStructArray<float>(field_types, {{1, 2, 3}, {4, 5, 6}});

  std::vector<UniqueArrowArray> chunks;
  chunks.emplace_back(std::move(array));
  ArrowChunkedArray chunked_array(MakeStream(std::move(schema), std::move(chunks)).get());

  ASSERT_EQ(chunked_array.get_length(), 3);
  ASSERT_EQ(chunked_array.get_num_fields(), 2);

  int32_t first0 = 0, first1 = 0;
  chunked_array.view().field(0).visit<int32_t>([&](auto v) { first0 = *v.begin(); });
  chunked_array.view().field(1).visit<int32_t>([&](auto v) { first1 = *v.begin(); });
  ASSERT_EQ(first0, 1);
  ASSERT_EQ(first1, 4);
}

TEST(ArrowChunkedArrayTest, IteratorArithmetic) {
  auto schema = MakePrimitiveSchema(ArrowType::FLOAT);
  std::vector<UniqueArrowArray> chunks;
  chunks.emplace_back(MakePrimitiveArray<float>(ArrowType::FLOAT, {1, 2}));
  chunks.emplace_back(MakePrimitiveArray<float>(ArrowType::FLOAT, {3, 4, 5, 6}));
  chunks.emplace_back(MakePrimitiveArray<float>(ArrowType::FLOAT, {7}));
  ArrowChunkedArray chunked_array(MakeStream(std::move(schema), std::move(chunks)).get());

  chunked_array.view().visit<int32_t>([](auto v) {
    auto it = v.begin();
    EXPECT_EQ(*it, 1);
    ++it;
    EXPECT_EQ(*it, 2);
    ++it;
    EXPECT_EQ(*it, 3);
    it += 2;
    EXPECT_EQ(*it, 5);
    it += 2;
    EXPECT_EQ(*it, 7);

    auto begin = v.begin();
    EXPECT_EQ(begin[0], 1);
    EXPECT_EQ(begin[1], 2);
    EXPECT_EQ(begin[2], 3);
    EXPECT_EQ(begin[6], 7);

    auto end = v.end();
    EXPECT_EQ(end - it, 1);
    EXPECT_EQ(end - v.begin(), 7);
  });
}

TEST(ArrowChunkedArrayTest, BooleanIterator) {
  auto schema = MakePrimitiveSchema(ArrowType::BOOL);
  std::vector<UniqueArrowArray> chunks;
  chunks.emplace_back(MakePrimitiveArray<bool>(ArrowType::BOOL, {false, true, false}, {2}));
  chunks.emplace_back(MakePrimitiveArray<bool>(
      ArrowType::BOOL, {false, false, false, false, true, true, true, true, false, true}, {},
      1));
  ArrowChunkedArray chunked_array(MakeStream(std::move(schema), std::move(chunks)).get());

  chunked_array.view().visit<float>([](auto v) {
    auto it = v.begin();
    // First chunk
    EXPECT_EQ(*it, 0);
    EXPECT_EQ(*(++it), 1);
    EXPECT_TRUE(std::isnan(*(++it)));

    // Second chunk
    EXPECT_EQ(*(++it), 0);
    it += 3;
    EXPECT_EQ(*it, 1);
    it += 4;
    EXPECT_EQ(*it, 0);
    EXPECT_EQ(*(++it), 1);

    EXPECT_EQ(++it, v.end());
  });
}

TEST(ArrowChunkedArrayTest, OffsetAndValidity) {
  auto schema = MakePrimitiveSchema(ArrowType::FLOAT);
  std::vector<UniqueArrowArray> chunks;
  chunks.emplace_back(
      MakePrimitiveArray<float>(ArrowType::FLOAT, {0, 1, 2, 3, 4, 5, 6}, {2, 3}, 2));
  ArrowChunkedArray chunked_array(MakeStream(std::move(schema), std::move(chunks)).get());

  chunked_array.view().visit<double>([](auto v) {
    auto it = v.begin();
    EXPECT_TRUE(std::isnan(*it));
    EXPECT_TRUE(std::isnan(*(++it)));
    EXPECT_EQ(it[2], 4);
    EXPECT_EQ(it[4], 6);
  });
}

// Chunks are validated against the schema before their buffers are read: each of these used to be
// read out of bounds (or through a NULL pointer) by the dataset, set_field and predict paths.
TEST(ArrowChunkedArrayTest, MalformedChunksAreRejected) {
  for (auto type : {ArrowType::DOUBLE, ArrowType::FLOAT, ArrowType::BOOL}) {
    auto schema = MakePrimitiveSchema(type);
    auto chunk = MakePrimitiveArray<double>(type, {1, 2, 3, 4});
    ExpectRejected(schema, chunk, [](struct ArrowArray* a) { a->length = -1; });
    ExpectRejected(schema, chunk, [](struct ArrowArray* a) { a->offset = -3; });
    ExpectRejected(schema, chunk, [](struct ArrowArray* a) { a->n_buffers = 1; });
    ExpectRejected(schema, chunk, [](struct ArrowArray* a) { a->buffers = nullptr; });
    const void* null_buffers[2] = {nullptr, nullptr};
    ExpectRejected(schema, chunk, [&](struct ArrowArray* a) { a->buffers = null_buffers; });
  }
}

TEST(ArrowChunkedArrayTest, MalformedStructChunksAreRejected) {
  const std::vector<ArrowType> field_types = {ArrowType::DOUBLE, ArrowType::DOUBLE};
  auto schema = MakeStructSchema(field_types);
  auto chunk = MakeStructArray<double>(field_types, {{1, 2, 3}, {4, 5, 6}});
  // fewer children than the schema has fields, a NULL children array and a NULL child
  ExpectRejected(schema, chunk, [](struct ArrowArray* a) { a->n_children = 1; });
  ExpectRejected(schema, chunk, [](struct ArrowArray* a) { a->children = nullptr; });
  struct ArrowArray* children[2] = {chunk->children[0], nullptr};
  ExpectRejected(schema, chunk, [&](struct ArrowArray* a) { a->children = children; });
  // a child shorter than its struct parent
  struct ArrowArray short_child = *chunk->children[1];
  short_child.length = 1;
  struct ArrowArray* short_children[2] = {chunk->children[0], &short_child};
  ExpectRejected(schema, chunk, [&](struct ArrowArray* a) { a->children = short_children; });

  // the stream constructor validates too
  chunk->children[1]->length = 1;
  std::vector<UniqueArrowArray> chunks;
  chunks.emplace_back(std::move(chunk));
  auto stream = MakeStream(std::move(schema), std::move(chunks));
  EXPECT_THROW(ArrowChunkedArray chunked_array(stream.get()), std::exception);
}

TEST(ArrowChunkedArrayTest, NegativeChunkCountIsRejected) {
  auto schema = MakePrimitiveSchema(ArrowType::DOUBLE);
  struct ArrowSchema raw_schema;
  schema.move(&raw_schema);
  EXPECT_THROW(ArrowChunkedArray chunked_array(-1, nullptr, &raw_schema), std::exception);
}

TEST(ArrowChunkedArrayTest, SlicedStructFields) {
  // A sliced struct keeps its offset and length on the parent and leaves its children whole, so
  // element i of a field is element (parent offset + i) of the child. The fields used to be read
  // with the child's own offset and length: the wrong rows, and more of them than the struct has.
  const std::vector<ArrowType> field_types = {ArrowType::DOUBLE, ArrowType::DOUBLE};
  auto schema = MakeStructSchema(field_types);
  std::vector<UniqueArrowArray> chunks;
  chunks.emplace_back(MakeStructArray<double>(field_types, {{0, 1, 2, 3, 4, 5}, {10, 11, 12, 13, 14, 15}}));
  chunks.back()->offset = 2;  // rows 2, 3, 4
  chunks.back()->length = 3;
  chunks.emplace_back(MakeStructArray<double>(field_types, {{6, 7, 8}, {16, 17, 18}}));
  chunks.back()->children[1]->offset = 1;  // the child's own slice adds to the parent's
  chunks.back()->children[1]->length = 2;
  chunks.back()->offset = 1;  // row 1 only: element 1 of child 0, element 2 of child 1's buffer
  chunks.back()->length = 1;
  ArrowChunkedArray chunked_array(MakeStream(std::move(schema), std::move(chunks)).get());

  ASSERT_EQ(chunked_array.get_length(), 4);
  EXPECT_EQ(ReadField(chunked_array, 0), (std::vector<double>{2, 3, 4, 7}));
  EXPECT_EQ(ReadField(chunked_array, 1), (std::vector<double>{12, 13, 14, 18}));

  // random access through a concatenated view of both fields (the init_score path)
  std::vector<ArrowChunkedArray::View> fields = {chunked_array.view().field(0),
                                                 chunked_array.view().field(1)};
  ArrowChunkedArray::View(fields).visit<double>([](auto v) {
    ASSERT_EQ(v.end() - v.begin(), 8);
    EXPECT_EQ(v.begin()[3], 7);
    EXPECT_EQ(v.begin()[7], 18);
  });

  // a visitor copied out of visit() outlives the field view (the Arrow predict accessors)
  std::function<double(int64_t)> accessor;
  chunked_array.view().field(1).visit<double>([&](auto v) {
    accessor = [v](int64_t i) { return v.begin()[i]; };
  });
  EXPECT_EQ(accessor(3), 18);
}

TEST(ArrowChunkedArrayTest, StructChildShorterThanParentSlice) {
  // the parent's rows 1 and 2 need three elements of each child; child 0 has two. The chunk is
  // rejected when it is validated against the schema, before any field is read.
  const std::vector<ArrowType> field_types = {ArrowType::FLOAT, ArrowType::DOUBLE};
  auto schema = MakeStructSchema(field_types);
  auto array = MakeStructArray<double>(field_types, {{0, 1, 2}, {10, 11, 12}});
  array->children[0]->length = 2;
  array->offset = 1;
  array->length = 2;
  ExpectRejected(schema, array, [](struct ArrowArray*) {});
}

TEST(ArrowValidationTest, ParseArrowFormatAllTypesAndErrors) {
  EXPECT_EQ(ParseArrowFormat("c"), ArrowType::INT8);
  EXPECT_EQ(ParseArrowFormat("s"), ArrowType::INT16);
  EXPECT_EQ(ParseArrowFormat("i"), ArrowType::INT32);
  EXPECT_EQ(ParseArrowFormat("l"), ArrowType::INT64);
  EXPECT_EQ(ParseArrowFormat("C"), ArrowType::UINT8);
  EXPECT_EQ(ParseArrowFormat("S"), ArrowType::UINT16);
  EXPECT_EQ(ParseArrowFormat("I"), ArrowType::UINT32);
  EXPECT_EQ(ParseArrowFormat("L"), ArrowType::UINT64);
  EXPECT_EQ(ParseArrowFormat("f"), ArrowType::FLOAT);
  EXPECT_EQ(ParseArrowFormat("g"), ArrowType::DOUBLE);
  EXPECT_EQ(ParseArrowFormat("b"), ArrowType::BOOL);
  EXPECT_EQ(ParseArrowFormat("+s"), ArrowType::STRUCT);

  EXPECT_THROW(ParseArrowFormat(nullptr), ArrowException);
  EXPECT_THROW(ParseArrowFormat(""), ArrowException);
  EXPECT_THROW(ParseArrowFormat("u"), ArrowException);
  EXPECT_THROW(ParseArrowFormat("e"), ArrowException);
  EXPECT_THROW(ParseArrowFormat("+l"), ArrowException);
  EXPECT_THROW(ParseArrowFormat("cc"), ArrowException);
  EXPECT_THROW(ParseArrowFormat("+sx"), ArrowException);
  try {
    ParseArrowFormat("u");
    FAIL() << "Expected ArrowException for string format";
  } catch (const ArrowException& ex) {
    EXPECT_NE(std::string(ex.what()).find("Unsupported Arrow type"), std::string::npos);
  }
}

TEST(ArrowValidationTest, SchemaEdgeCases) {
  EXPECT_THROW(ValidateArrowSchema(nullptr), ArrowException);

  // Already released schema
  {
    struct ArrowSchema released{};
    EXPECT_THROW(ValidateArrowSchema(&released), ArrowException);
  }

  // NULL or empty format
  {
    auto schema = MakePrimitiveSchema(ArrowType::DOUBLE);
    schema->format = nullptr;
    EXPECT_THROW(ValidateArrowSchema(schema.get()), ArrowException);
    schema->format = "";
    EXPECT_THROW(ValidateArrowSchema(schema.get()), ArrowException);
  }

  // Negative n_children / NULL children with positive n_children
  {
    auto schema = MakeStructSchema({ArrowType::DOUBLE});
    struct ArrowSchema copy = *schema.get();
    copy.n_children = -1;
    EXPECT_THROW(ValidateArrowSchema(&copy), ArrowException);
    copy.n_children = 1;
    copy.children = nullptr;
    EXPECT_THROW(ValidateArrowSchema(&copy), ArrowException);
    struct ArrowSchema* null_child[1] = {nullptr};
    copy.children = null_child;
    EXPECT_THROW(ValidateArrowSchema(&copy), ArrowException);
  }

  // Primitive schema with children is rejected
  {
    auto child = MakePrimitiveSchema(ArrowType::INT32);
    auto prim = MakePrimitiveSchema(ArrowType::DOUBLE);
    struct ArrowSchema copy = *prim.get();
    struct ArrowSchema* children[1] = {child.get()};
    copy.n_children = 1;
    copy.children = children;
    EXPECT_THROW(ValidateArrowSchema(&copy), ArrowException);
  }

  // Dictionary-encoded schema is rejected with Unsupported Arrow type
  {
    auto dict = MakeSchemaFromFormat("u");
    auto indices = MakePrimitiveSchema(ArrowType::INT32);
    struct ArrowSchema copy = *indices.get();
    copy.dictionary = dict.get();
    try {
      ValidateArrowSchema(&copy);
      FAIL() << "Expected ArrowException for dictionary schema";
    } catch (const ArrowException& ex) {
      EXPECT_NE(std::string(ex.what()).find("Unsupported Arrow type"), std::string::npos);
    }
  }
}

TEST(ArrowValidationTest, ArrayEdgeCases) {
  auto prim_schema = MakePrimitiveSchema(ArrowType::DOUBLE);
  auto prim_chunk = MakePrimitiveArray<double>(ArrowType::DOUBLE, {1.0, 2.0, 3.0});

  // NULL / released array
  EXPECT_THROW(ValidateArrowArray(prim_schema.get(), nullptr), ArrowException);
  ExpectRejected(prim_schema, prim_chunk, [](struct ArrowArray* a) { a->release = nullptr; });

  // offset + length overflow
  ExpectRejected(prim_schema, prim_chunk, [](struct ArrowArray* a) {
    a->offset = std::numeric_limits<int64_t>::max();
    a->length = 1;
  });

  // invalid null_count (< -1, > length, or > 0 with NULL validity bitmap)
  ExpectRejected(prim_schema, prim_chunk, [](struct ArrowArray* a) { a->null_count = -2; });
  ExpectRejected(prim_schema, prim_chunk, [](struct ArrowArray* a) { a->null_count = 4; });
  ExpectRejected(prim_schema, prim_chunk, [](struct ArrowArray* a) { a->null_count = 1; });

  // null_count == -1 with NULL validity bitmap is valid per Arrow spec
  {
    struct ArrowArray valid_unknown_nulls = *prim_chunk.get();
    valid_unknown_nulls.null_count = -1;
    EXPECT_NO_THROW(ValidateArrowArray(prim_schema.get(), &valid_unknown_nulls));
  }

  // Wrong buffer count / negative buffer count / non-zero children on primitive / unexpected dictionary
  ExpectRejected(prim_schema, prim_chunk, [](struct ArrowArray* a) { a->n_buffers = -1; });
  ExpectRejected(prim_schema, prim_chunk, [](struct ArrowArray* a) { a->n_buffers = 3; });
  ExpectRejected(prim_schema, prim_chunk, [](struct ArrowArray* a) { a->n_children = -1; });
  struct ArrowArray* dummy_child[1] = {prim_chunk.get()};
  ExpectRejected(prim_schema, prim_chunk, [&](struct ArrowArray* a) {
    a->n_children = 1;
    a->children = dummy_child;
  });
  ExpectRejected(prim_schema, prim_chunk, [&](struct ArrowArray* a) {
    a->dictionary = prim_chunk.get();
  });

  // Empty primitive array with NULL data buffer is valid per Arrow spec
  {
    auto empty_chunk = MakePrimitiveArray<double>(ArrowType::DOUBLE, {});
    EXPECT_EQ(empty_chunk->buffers[1], nullptr);
    EXPECT_NO_THROW(ValidateArrowArray(prim_schema.get(), empty_chunk.get()));
  }

  // Struct with wrong buffer count, extra children, or null_count > 0 without validity buffer
  const std::vector<ArrowType> struct_types = {ArrowType::DOUBLE};
  auto struct_schema = MakeStructSchema(struct_types);
  auto struct_chunk = MakeStructArray<double>(struct_types, {{1.0, 2.0}});
  ExpectRejected(struct_schema, struct_chunk, [](struct ArrowArray* a) { a->n_buffers = 0; });
  ExpectRejected(struct_schema, struct_chunk, [](struct ArrowArray* a) { a->n_buffers = 2; });
  ExpectRejected(struct_schema, struct_chunk, [](struct ArrowArray* a) { a->null_count = 1; });
  struct ArrowArray* two_children[2] = {struct_chunk->children[0], struct_chunk->children[0]};
  ExpectRejected(struct_schema, struct_chunk, [&](struct ArrowArray* a) {
    a->n_children = 2;
    a->children = two_children;
  });
}

TEST(ArrowValidationTest, StreamAndRAIIEdgeCases) {
  // NULL stream and already-released stream
  EXPECT_THROW(ArrowChunkedArray arr(static_cast<struct ArrowArrayStream*>(nullptr)), ArrowException);
  {
    struct ArrowArrayStream released{};
    EXPECT_THROW(ArrowChunkedArray arr(&released), ArrowException);
  }

  // Stream returning error from get_schema with NULL get_last_error result
  {
    static int release_calls = 0;
    release_calls = 0;
    struct ArrowArrayStream failing{};
    failing.get_schema = [](struct ArrowArrayStream*, struct ArrowSchema*) { return 22; };
    failing.get_next = [](struct ArrowArrayStream*, struct ArrowArray*) { return 0; };
    failing.get_last_error = [](struct ArrowArrayStream*) -> const char* { return nullptr; };
    failing.release = [](struct ArrowArrayStream* s) {
      ++release_calls;
      s->release = nullptr;
    };
    EXPECT_THROW(ArrowChunkedArray arr(&failing), ArrowException);
    EXPECT_EQ(release_calls, 1);
    EXPECT_EQ(failing.release, nullptr);
  }

  // UniqueArrow move-construct / move-assign invokes release exactly once
  {
    static int schema_releases = 0;
    schema_releases = 0;
    struct ArrowSchema raw{};
    raw.release = [](struct ArrowSchema* s) {
      ++schema_releases;
      s->release = nullptr;
    };
    {
      UniqueArrowSchema a(&raw);
      EXPECT_EQ(raw.release, nullptr);
      UniqueArrowSchema b(std::move(a));
      EXPECT_EQ(a->release, nullptr);
      UniqueArrowSchema c;
      c = std::move(b);
      EXPECT_EQ(b->release, nullptr);
      EXPECT_EQ(schema_releases, 0);
    }
    EXPECT_EQ(schema_releases, 1);
  }

  // ArrowBitGet across byte boundaries
  {
    const uint8_t bits[2] = {0b10100101u, 0b01011010u};
    const bool expected[16] = {
        true, false, true, false, false, true, false, true,
        false, true, false, true, true, false, true, false,
    };
    for (int64_t i = 0; i < 16; ++i) {
      EXPECT_EQ(ArrowBitGet(bits, i), expected[i]);
    }
  }
}
