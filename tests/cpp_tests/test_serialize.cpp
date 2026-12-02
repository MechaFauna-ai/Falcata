/*!
 * Copyright (c) 2022-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2022-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <testutils.h>
#include <Falcata/utils/byte_buffer.h>
#include <Falcata/utils/log.h>
#include <Falcata/c_api.h>
#include <Falcata/dataset.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using Falcata::ByteBuffer;
using Falcata::Dataset;
using Falcata::Log;
using Falcata::TestUtils;

TEST(Serialization, JustWorks) {
  // Load some test data
  DatasetHandle dataset_handle;
  const char* params = "max_bin=15";
  int result = TestUtils::LoadDatasetFromExamples("binary_classification/binary.test", params, &dataset_handle);
  EXPECT_EQ(0, result) << "LoadDatasetFromExamples result code: " << result;

  Dataset* dataset;
  bool succeeded = true;
  std::string exceptionText("");
  try {
    dataset = static_cast<Dataset*>(dataset_handle);

    // Serialize the reference
    ByteBufferHandle buffer_handle;
    int32_t buffer_len;
    result = FLC_DatasetSerializeReferenceToBinary(dataset_handle, &buffer_handle, &buffer_len);
    EXPECT_EQ(0, result) << "FLC_DatasetSerializeReferenceToBinary result code: " << result;

    ByteBuffer* buffer = nullptr;
    Dataset* deserialized_dataset = nullptr;
    try {
      buffer = static_cast<ByteBuffer*>(buffer_handle);

      // Deserialize the reference
      DatasetHandle deserialized_dataset_handle = nullptr;
      result = FLC_DatasetCreateFromSerializedReference(buffer->Data(),
                                                         static_cast<int32_t>(buffer->GetSize()),
                                                         dataset->num_data(),
                                                         0,  // num_classes
                                                         params,
                                                         &deserialized_dataset_handle);
      EXPECT_EQ(0, result) << "FLC_DatasetCreateFromSerializedReference result code: " << result;

      // Confirm 1 successful API call; on failure the handle was never set
      if (result == 0) {
        deserialized_dataset = static_cast<Dataset*>(deserialized_dataset_handle);
        EXPECT_EQ(dataset->num_data(), deserialized_dataset->num_data());
      }
    } catch (std::exception& ex) {
      succeeded = false;
      exceptionText = std::string(ex.what());
    }

    // Free memory
    if (buffer) {
      result = FLC_ByteBufferFree(buffer);
      EXPECT_EQ(0, result) << "FLC_ByteBufferFree result code: " << result;
    }
    if (deserialized_dataset) {
      result = FLC_DatasetFree(deserialized_dataset);
      EXPECT_EQ(0, result) << "FLC_DatasetFree result code: " << result;
    }
  } catch (std::exception& ex) {
    succeeded = false;
    exceptionText = std::string(ex.what());
  }

  if (dataset) {
    result = FLC_DatasetFree(dataset);
    EXPECT_EQ(0, result) << "FLC_DatasetFree result code: " << result;
  }

  if (!succeeded) {
    FAIL() << "Test Serialization failed with exception: " << exceptionText;
  }
}

// LoadFromSerializedReference only length-checked the token: the version,
// the header and feature-group sizes and the sections themselves were read
// without checking buffer_size, so a truncated reference was read past its
// end (and usually "loaded"). Every truncation must now fail cleanly.
TEST(Serialization, TruncatedReferenceFails) {
  DatasetHandle dataset_handle = nullptr;
  int result = TestUtils::LoadDatasetFromExamples("binary_classification/binary.test", "max_bin=15", &dataset_handle);
  ASSERT_EQ(0, result);
  ByteBufferHandle buffer_handle = nullptr;
  int32_t buffer_len = 0;
  ASSERT_EQ(0, FLC_DatasetSerializeReferenceToBinary(dataset_handle, &buffer_handle, &buffer_len));
  ByteBuffer* buffer = static_cast<ByteBuffer*>(buffer_handle);
  const int32_t num_data = static_cast<Dataset*>(dataset_handle)->num_data();
  for (int32_t keep : {buffer_len - 1, buffer_len / 2, 48, 40, 33}) {
    // an exact-size copy, so an over-read leaves the allocation
    std::vector<char> truncated(buffer->Data(), buffer->Data() + keep);
    DatasetHandle out = nullptr;
    result = FLC_DatasetCreateFromSerializedReference(truncated.data(), keep, num_data, 0, "max_bin=15", &out);
    EXPECT_NE(0, result) << "accepted a reference truncated to " << keep << " of " << buffer_len << " bytes";
    if (result == 0) {
      FLC_DatasetFree(out);
    }
  }
  FLC_ByteBufferFree(buffer_handle);
  FLC_DatasetFree(dataset_handle);
}

namespace {

std::vector<char> ReadAllBytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  EXPECT_TRUE(static_cast<bool>(in)) << "Failed to open " << path;
  const std::streamsize sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::vector<char> out(static_cast<size_t>(sz));
  if (sz > 0) {
    in.read(out.data(), sz);
  }
  return out;
}

void WriteAllBytes(const std::string& path, const char* data, size_t size) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(static_cast<bool>(out)) << "Failed to write " << path;
  if (size > 0) {
    out.write(data, static_cast<std::streamsize>(size));
  }
}

}  // namespace

TEST(Serialization, ParallelLoadFromSerializedReferenceParityAndErrorHandling) {
  constexpr int32_t kRows = 4096;
  constexpr int32_t kCols = 32;  // 131,072 cells -> exercises parallel LoadFromSerializedReference
  std::vector<double> data(static_cast<size_t>(kRows) * kCols);
  std::vector<float> label(static_cast<size_t>(kRows));
  for (int32_t r = 0; r < kRows; ++r) {
    label[r] = static_cast<float>((r * 37) % 101) * 0.01f;
    for (int32_t c = 0; c < kCols; ++c) {
      if (c % 8 == 0) {
        data[static_cast<size_t>(r) * kCols + c] = static_cast<double>((r + c * 3) % 7);
      } else {
        data[static_cast<size_t>(r) * kCols + c] =
            static_cast<double>(((r * 131 + c * 17) % 1000) - 500) * 0.1;
      }
    }
  }

  DatasetHandle src_ds = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(
                   data.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1,
                   "device_type=cpu verbose=-1 max_bin=255 categorical_feature=0,8,16,24 enable_bundle=false",
                   nullptr, &src_ds));
  ASSERT_EQ(0, FLC_DatasetSetField(src_ds, "label", label.data(), kRows, C_API_DTYPE_FLOAT32));

  ByteBufferHandle ref_buf_handle = nullptr;
  int32_t ref_len = 0;
  ASSERT_EQ(0, FLC_DatasetSerializeReferenceToBinary(src_ds, &ref_buf_handle, &ref_len));
  ByteBuffer* ref_buf = static_cast<ByteBuffer*>(ref_buf_handle);

  DatasetHandle serial_ds = nullptr;
  DatasetHandle parallel_ds = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromSerializedReference(
                   ref_buf->Data(), ref_len, kRows, 0,
                   "device_type=cpu verbose=-1 max_bin=255 num_threads=1", &serial_ds));
  ASSERT_EQ(0, FLC_DatasetCreateFromSerializedReference(
                   ref_buf->Data(), ref_len, kRows, 0,
                   "device_type=cpu verbose=-1 max_bin=255 num_threads=4", &parallel_ds));

  ASSERT_EQ(0, FLC_DatasetSetWaitForManualFinish(serial_ds, 1));
  ASSERT_EQ(0, FLC_DatasetMarkFinished(serial_ds));
  ASSERT_EQ(0, FLC_DatasetSetWaitForManualFinish(parallel_ds, 1));
  ASSERT_EQ(0, FLC_DatasetMarkFinished(parallel_ds));

  const std::string p_serial = ::testing::TempDir() + "par_ref_serial.bin";
  const std::string p_parallel = ::testing::TempDir() + "par_ref_parallel.bin";
  std::remove(p_serial.c_str());
  std::remove(p_parallel.c_str());
  ASSERT_EQ(0, FLC_DatasetSaveBinary(serial_ds, p_serial.c_str()));
  ASSERT_EQ(0, FLC_DatasetSaveBinary(parallel_ds, p_parallel.c_str()));
  EXPECT_EQ(ReadAllBytes(p_serial), ReadAllBytes(p_parallel));
  std::remove(p_serial.c_str());
  std::remove(p_parallel.c_str());

  // Corrupt two feature groups (group 3 and group 10) inside the serialized reference
  // and verify parallel loading fails deterministically with the exact same error as serial.
  std::vector<char> corrupt_ref(ref_buf->Data(), ref_buf->Data() + ref_len);
  const size_t token_len = Falcata::VirtualFileWriter::AlignedSize(
      std::strlen("______LightGBM_Binary_Serialized_Token______\n"));
  const size_t ver_len = Falcata::VirtualFileWriter::AlignedSize(2);  // "v1"
  size_t off = token_len + ver_len;
  size_t header_sz = 0;
  std::memcpy(&header_sz, corrupt_ref.data() + off, sizeof(header_sz));
  off += sizeof(size_t) + header_sz;
  for (int g = 0; g < kCols; ++g) {
    size_t fg_sz = 0;
    std::memcpy(&fg_sz, corrupt_ref.data() + off, sizeof(fg_sz));
    off += sizeof(size_t);
    if (g == 3 || g == 10) {
      // num_feature_ sits after 3 aligned bools (24 bytes) in FeatureGroup definition
      const int bad_num_feature = 0;
      std::memcpy(corrupt_ref.data() + off + 24, &bad_num_feature, sizeof(bad_num_feature));
    }
    off += fg_sz;
  }

  DatasetHandle bad_serial = nullptr;
  DatasetHandle bad_parallel = nullptr;
  EXPECT_NE(0, FLC_DatasetCreateFromSerializedReference(
                   corrupt_ref.data(), static_cast<int32_t>(corrupt_ref.size()), kRows, 0,
                   "device_type=cpu verbose=-1 max_bin=255 num_threads=1", &bad_serial));
  const std::string serial_err = FLC_GetLastError();
  EXPECT_NE(0, FLC_DatasetCreateFromSerializedReference(
                   corrupt_ref.data(), static_cast<int32_t>(corrupt_ref.size()), kRows, 0,
                   "device_type=cpu verbose=-1 max_bin=255 num_threads=4", &bad_parallel));
  const std::string parallel_err = FLC_GetLastError();
  EXPECT_EQ(serial_err, parallel_err);
  EXPECT_EQ(bad_serial, nullptr);
  EXPECT_EQ(bad_parallel, nullptr);

  // Truncated serialized reference under num_threads=4 must fail cleanly.
  for (int32_t cut : {ref_len - 1, ref_len / 2}) {
    std::vector<char> truncated(ref_buf->Data(), ref_buf->Data() + cut);
    DatasetHandle out = nullptr;
    EXPECT_NE(0, FLC_DatasetCreateFromSerializedReference(
                     truncated.data(), cut, kRows, 0,
                     "device_type=cpu verbose=-1 max_bin=255 num_threads=4", &out));
    EXPECT_EQ(out, nullptr);
  }

  FLC_DatasetFree(parallel_ds);
  FLC_DatasetFree(serial_ds);
  FLC_ByteBufferFree(ref_buf_handle);
  FLC_DatasetFree(src_ds);
}

TEST(Serialization, ParallelLoadFromBinFileParityAndErrorHandling) {
  constexpr int32_t kRows = 16384;
  constexpr int32_t kCols = 32;  // > 512 KB -> exercises parallel LoadFromBinFile
  std::vector<double> data(static_cast<size_t>(kRows) * kCols);
  std::vector<float> label(static_cast<size_t>(kRows));
  for (int32_t r = 0; r < kRows; ++r) {
    label[r] = static_cast<float>((r * 29) % 97) * 0.01f;
    for (int32_t c = 0; c < kCols; ++c) {
      data[static_cast<size_t>(r) * kCols + c] =
          static_cast<double>(((r * 53 + c * 19) % 250) - 125);
    }
  }

  DatasetHandle src_ds = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(
                   data.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1,
                   "device_type=cpu verbose=-1 max_bin=63 enable_bundle=false",
                   nullptr, &src_ds));
  ASSERT_EQ(0, FLC_DatasetSetField(src_ds, "label", label.data(), kRows, C_API_DTYPE_FLOAT32));

  const std::string p_src = ::testing::TempDir() + "par_bin_src.bin";
  const std::string p_serial = ::testing::TempDir() + "par_bin_serial.bin";
  const std::string p_parallel = ::testing::TempDir() + "par_bin_parallel.bin";
  const std::string p_corrupt = ::testing::TempDir() + "par_bin_corrupt.bin";
  const std::string p_trunc = ::testing::TempDir() + "par_bin_trunc.bin";
  for (const auto& p : {p_src, p_serial, p_parallel, p_corrupt, p_trunc}) {
    std::remove(p.c_str());
  }

  ASSERT_EQ(0, FLC_DatasetSaveBinary(src_ds, p_src.c_str()));

  DatasetHandle serial_ds = nullptr;
  DatasetHandle parallel_ds = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromFile(
                   p_src.c_str(), "device_type=cpu verbose=-1 max_bin=63 num_threads=1",
                   nullptr, &serial_ds));
  ASSERT_EQ(0, FLC_DatasetCreateFromFile(
                   p_src.c_str(), "device_type=cpu verbose=-1 max_bin=63 num_threads=4",
                   nullptr, &parallel_ds));

  ASSERT_EQ(0, FLC_DatasetSaveBinary(serial_ds, p_serial.c_str()));
  ASSERT_EQ(0, FLC_DatasetSaveBinary(parallel_ds, p_parallel.c_str()));
  const auto serial_bytes = ReadAllBytes(p_serial);
  const auto parallel_bytes = ReadAllBytes(p_parallel);
  EXPECT_EQ(serial_bytes, parallel_bytes);

  // Corrupt bin values in the last group -> must fail cleanly under num_threads=4
  // with the exact same error message as num_threads=1.
  std::vector<char> corrupt_bytes = serial_bytes;
  ASSERT_GT(corrupt_bytes.size(), 128u);
  std::memset(corrupt_bytes.data() + corrupt_bytes.size() - 64, 0xff, 64);
  WriteAllBytes(p_corrupt, corrupt_bytes.data(), corrupt_bytes.size());

  DatasetHandle bad_serial = nullptr;
  DatasetHandle bad_parallel = nullptr;
  EXPECT_NE(0, FLC_DatasetCreateFromFile(
                   p_corrupt.c_str(), "device_type=cpu verbose=-1 max_bin=63 num_threads=1",
                   nullptr, &bad_serial));
  const std::string serial_err = FLC_GetLastError();
  EXPECT_NE(0, FLC_DatasetCreateFromFile(
                   p_corrupt.c_str(), "device_type=cpu verbose=-1 max_bin=63 num_threads=4",
                   nullptr, &bad_parallel));
  const std::string parallel_err = FLC_GetLastError();
  EXPECT_EQ(serial_err, parallel_err);
  EXPECT_EQ(bad_serial, nullptr);
  EXPECT_EQ(bad_parallel, nullptr);

  // Truncated binary file under num_threads=4 -> must fail cleanly.
  WriteAllBytes(p_trunc, serial_bytes.data(), serial_bytes.size() / 2);
  DatasetHandle bad_trunc = nullptr;
  EXPECT_NE(0, FLC_DatasetCreateFromFile(
                   p_trunc.c_str(), "device_type=cpu verbose=-1 max_bin=63 num_threads=4",
                   nullptr, &bad_trunc));
  EXPECT_EQ(bad_trunc, nullptr);

  FLC_DatasetFree(parallel_ds);
  FLC_DatasetFree(serial_ds);
  FLC_DatasetFree(src_ds);
  for (const auto& p : {p_src, p_serial, p_parallel, p_corrupt, p_trunc}) {
    std::remove(p.c_str());
  }
}
