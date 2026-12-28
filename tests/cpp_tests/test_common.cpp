/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/bin.h>
#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/meta.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/json11.h>
#include <Falcata/utils/pipeline_reader.h>
#include <Falcata/utils/text_reader.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <vector>


// This is a basic test for floating number parsing.
// Most of the test cases come from:
// https://github.com/dmlc/xgboost/blob/master/tests/cpp/common/test_charconv.cc
// https://github.com/Alexhuszagh/rust-lexical/blob/master/data/test-parse-unittests/strtod_tests.toml
class AtofPreciseTest : public testing::Test {
 public:
  struct AtofTestCase {
    const char* data;
    double expected;
  };

  static double TestAtofPrecise(
      const char* data, double expected, bool test_eq = true) {
    double got = 0;
    const char* end = Falcata::Common::AtofPrecise(data, &got);
    EXPECT_TRUE(end != data) << "fail to parse: " << data;
    EXPECT_EQ(*end, '\0') << "not parsing to end: " << data;
    if (test_eq) {
      EXPECT_EQ(expected, got) << "parse string: " << data;
    }
    return got;
  }

  static double Int64Bits2Double(uint64_t v) {
    union {
      uint64_t i;
      double d;
    } conv;
    conv.i = v;
    return conv.d;
  }
};

// CHECK used to expand to a bare `if (...) Fatal(...);`, so with the
// caller's semicolon `if (a) CHECK(b); else ...` did not compile (or, without
// that semicolon, bound the else to the macro's if). It is a single
// statement now.
namespace Falcata {
static int CheckInIfElse(bool take_if, bool check_ok) {
  if (take_if)
    CHECK(check_ok);
  else
    return 2;
  return 1;
}
}  // namespace Falcata

TEST(CheckMacro, IsASingleStatement) {
  EXPECT_EQ(Falcata::CheckInIfElse(true, true), 1);
  EXPECT_EQ(Falcata::CheckInIfElse(false, false), 2);
  EXPECT_THROW(Falcata::CheckInIfElse(true, false), std::exception);
}

TEST_F(AtofPreciseTest, Basic) {
  AtofTestCase test_cases[] = {
      { "0", 0.0 },
      { "0E0", 0.0 },
      { "-0E0", 0.0 },
      { "-0", -0.0 },
      { "1", 1.0 },
      { "1E0", 1.0 },
      { "-1", -1.0 },
      { "-1E0", -1.0 },
      { "123456.0", 123456.0 },
      { "432E1", 432E1 },
      { "1.2345678", 1.2345678 },
      { "2.4414062E-4", 2.4414062E-4 },
      { "3.0540412E5", 3.0540412E5 },
      { "3.355445E7", 3.355445E7 },
      { "1.1754944E-38", 1.1754944E-38 },
  };

  for (auto const& test : test_cases) {
    TestAtofPrecise(test.data, test.expected);
  }
}

// Join(strs, start, end) tested `end - start <= 0` on size_t, which wraps
// for end < start, so an empty range still joined one element.
TEST(CommonJoin, EmptyOrInvertedRangeIsEmpty) {
  const std::vector<int> v = {1, 2, 3};
  EXPECT_EQ(Falcata::Common::Join(v, 1, 3, ","), "2,3");
  EXPECT_EQ(Falcata::Common::Join(v, 2, 2, ","), "");
  EXPECT_EQ(Falcata::Common::Join(v, 2, 1, ","), "");
  EXPECT_EQ(Falcata::Common::Join(std::vector<int>(), 0, 1, ","), "");
}

// SIZE_ALIGNED was not parenthesized as a whole, so inside an expression
// the trailing "* kAlignedSize" bound to the surrounding operator.
TEST(SizeAligned, IsASingleOperand) {
  using Falcata::kAlignedSize;
  EXPECT_EQ(SIZE_ALIGNED(1), 32);
  EXPECT_EQ(64 / SIZE_ALIGNED(1), 2);
  EXPECT_EQ(SIZE_ALIGNED(33) % 32, 0);
}

TEST_F(AtofPreciseTest, CornerCases) {
  AtofTestCase test_cases[] = {
      { "1e-400", 0.0 },
      { "2.4703282292062326e-324", 0.0 },
      { "4.9406564584124654e-324", Int64Bits2Double(0x0000000000000001LU) },
      { "8.44291197326099e-309", Int64Bits2Double(0x0006123400000001LU) },
      // FLT_MAX
      { "3.40282346638528859811704183484516925440e38",
        static_cast<double>(std::numeric_limits<float>::max()) },
      // FLT_MIN
      { "1.1754943508222875079687365372222456778186655567720875215087517062784172594547271728515625e-38",
        static_cast<double>(std::numeric_limits<float>::min()) },
      // DBL_MAX (1 + (1 - 2^-52)) * 2^1023 = (2^53 - 1) * 2^971
      { "17976931348623157081452742373170435679807056752584499659891747680315"
        "72607800285387605895586327668781715404589535143824642343213268894641"
        "82768467546703537516986049910576551282076245490090389328944075868508"
        "45513394230458323690322294816580855933212334827479782620414472316873"
        "8177180919299881250404026184124858368", std::numeric_limits<double>::max() },
      { "1.7976931348623158e+308", std::numeric_limits<double>::max() },
      // 2^971 * (2^53 - 1 + 1/2) : the smallest number resolving to inf
      {"179769313486231580793728971405303415079934132710037826936173778980444"
       "968292764750946649017977587207096330286416692887910946555547851940402"
       "630657488671505820681908902000708383676273854845817711531764475730270"
       "069855571366959622842914819860834936475292719074168444365510704342711"
       "559699508093042880177904174497792", std::numeric_limits<double>::infinity() },
      // Near DBL_MIN
      { "2.2250738585072009e-308", Int64Bits2Double(0x000fffffffffffffLU) },
      // DBL_MIN 2^-1022
      { "2.2250738585072012e-308", std::numeric_limits<double>::min() },
      { "2.2250738585072014e-308", std::numeric_limits<double>::min() },
  };

  for (auto const& test : test_cases) {
    TestAtofPrecise(test.data, test.expected);
  }
}

// The bitset helpers computed word indices in int, so a size_t position
// past 2^36 wrapped onto a low word (the CEGB lazy-feature bitset indexes
// num_data * feature + row, which can exceed INT_MAX on large data).
TEST(Bitset, SizeTPositions) {
  std::vector<uint32_t> bits = Falcata::Common::EmptyBitset(static_cast<size_t>(64));
  ASSERT_EQ(bits.size(), 2u);
  Falcata::Common::InsertBitset(&bits, static_cast<size_t>(37));
  EXPECT_TRUE(Falcata::Common::FindInBitset(bits.data(), bits.size(), static_cast<size_t>(37)));
  EXPECT_FALSE(Falcata::Common::FindInBitset(bits.data(), bits.size(), static_cast<size_t>(36)));
  // (2^37 + 37) / 32 == 2^32 + 1 used to be truncated to int word 1
  const size_t far = (static_cast<size_t>(1) << 37) + 37;
  EXPECT_FALSE(Falcata::Common::FindInBitset(bits.data(), bits.size(), far));
  // negative positions (categorical callers pass int) are absent
  EXPECT_FALSE(Falcata::Common::FindInBitset(bits.data(), bits.size(), -1));
}

TEST_F(AtofPreciseTest, ErrorInput) {
  double got = 0;
  ASSERT_THROW(Falcata::Common::AtofPrecise("x1", &got),  std::runtime_error);
}

TEST_F(AtofPreciseTest, NaN) {
  AtofTestCase test_cases[] = {
      { "nan", std::numeric_limits<double>::quiet_NaN() },
      { "NaN", std::numeric_limits<double>::quiet_NaN() },
      { "NAN", std::numeric_limits<double>::quiet_NaN() },
      // The behavior for parsing -nan depends on implementation.
      // Thus we skip binary check for negative nan.
      { "-nan", -std::numeric_limits<double>::quiet_NaN() },
      { "-NaN", -std::numeric_limits<double>::quiet_NaN() },
      { "-NAN", -std::numeric_limits<double>::quiet_NaN() },
  };

  for (auto const& test : test_cases) {
    double got = TestAtofPrecise(test.data, test.expected, false);

    EXPECT_TRUE(std::isnan(got)) << "not parsed as NaN: " << test.data;
    if (!std::signbit(test.expected)) {
      // See comment in test_cases. The payload is implementation-defined too.
      uint64_t bits;
      memcpy(&bits, &got, sizeof(got));
      EXPECT_FALSE(std::signbit(got)) << "parsed NaN is negative: " << test.data;
      EXPECT_NE(bits & (uint64_t{1} << 51), 0u) << "parsed NaN is not quiet: " << test.data;
    }
  }
}

// CommonC::StringToArrayFast (used to parse tree arrays from model text)
// had no end-of-string check: a short string silently produced 0 for the
// missing integers and NaN for the missing floats.
TEST(CommonAtoi, SaturatesInsteadOfOverflowing) {
  // a long digit string used to overflow the accumulator (UB) and wrap
  int v = 0;
  Falcata::Common::Atoi("2147483647", &v);
  EXPECT_EQ(v, std::numeric_limits<int>::max());
  Falcata::Common::Atoi("2147483648", &v);
  EXPECT_EQ(v, std::numeric_limits<int>::max());
  Falcata::Common::Atoi("99999999999999999999999", &v);
  EXPECT_EQ(v, std::numeric_limits<int>::max());
  Falcata::Common::Atoi("-2147483648", &v);
  EXPECT_EQ(v, std::numeric_limits<int>::min());
  Falcata::Common::Atoi("-99999999999999999999999", &v);
  EXPECT_EQ(v, std::numeric_limits<int>::min());
  Falcata::Common::Atoi("  -42  ", &v);
  EXPECT_EQ(v, -42);
  Falcata::Common::Atoi("+7x", &v);
  EXPECT_EQ(v, 7);
  int64_t w = 0;
  Falcata::Common::Atoi("-9223372036854775808", &w);
  EXPECT_EQ(w, std::numeric_limits<int64_t>::min());
  Falcata::Common::Atoi("18446744073709551616", &w);
  EXPECT_EQ(w, std::numeric_limits<int64_t>::max());
}

// Common::Atof (the default text-data parser) read a literal with more than
// 308 fraction digits as NaN (inf / inf), i.e. as a missing value, and let a
// long exponent wrap around uint32 back below its 308 clamp.
TEST(CommonAtof, LongFractionAndExponentStayFinite) {
  double v = 0.0;
  const std::string ones = "0." + std::string(400, '1');
  const char* end = Falcata::Common::Atof(ones.c_str(), &v);
  EXPECT_EQ(end, ones.c_str() + ones.size());
  EXPECT_NEAR(v, 1.0 / 9.0, 1e-15);
  const std::string nines = "-0." + std::string(400, '9');
  Falcata::Common::Atof(nines.c_str(), &v);
  EXPECT_NEAR(v, -1.0, 1e-15);
  const std::string tiny = "0." + std::string(300, '0') + "12345678901";
  Falcata::Common::Atof(tiny.c_str(), &v);
  EXPECT_GT(v, 1.2e-301);
  EXPECT_LT(v, 1.3e-301);
  // short literals are unchanged
  Falcata::Common::Atof("0.125", &v);
  EXPECT_EQ(v, 0.125);
  Falcata::Common::Atof("2.5e3", &v);
  EXPECT_EQ(v, 2500.0);
  // a huge exponent saturates like any exponent beyond 308
  double clamped = 0.0;
  Falcata::Common::Atof("1e309", &clamped);
  Falcata::Common::Atof("1e4294967296", &v);  // 2^32: used to wrap to 1e0
  EXPECT_EQ(v, clamped);
  Falcata::Common::Atof("1e4294967297", &v);  // used to wrap to 1e1
  EXPECT_EQ(v, clamped);
  Falcata::Common::Atof("1e-4294967296", &v);
  EXPECT_LT(v, 1e-300);
}

TEST(CommonCStringToArrayFast, ShortStringFails) {
  EXPECT_EQ(Falcata::CommonC::StringToArrayFast<int>("1 2 3", 3), (std::vector<int>{1, 2, 3}));
  EXPECT_THROW(Falcata::CommonC::StringToArrayFast<int>("1 2", 3), std::exception);
  EXPECT_THROW(Falcata::CommonC::StringToArrayFast<double>("0.5 ", 2), std::exception);
  EXPECT_THROW(Falcata::CommonC::StringToArrayFast<int>("", 1), std::exception);
}

TEST_F(AtofPreciseTest, Inf) {
  AtofTestCase test_cases[] = {
      { "inf", std::numeric_limits<double>::infinity() },
      { "Inf", std::numeric_limits<double>::infinity() },
      { "INF", std::numeric_limits<double>::infinity() },
      { "-inf", -std::numeric_limits<double>::infinity() },
      { "-Inf", -std::numeric_limits<double>::infinity() },
      { "-INF", -std::numeric_limits<double>::infinity() },
  };

  for (auto const& test : test_cases) {
    double got = TestAtofPrecise(test.data, test.expected, false);

    EXPECT_EQ(Falcata::Common::Sign(test.expected), Falcata::Common::Sign(got)) << "sign differs parsing: " << test.data;
    EXPECT_TRUE(std::isinf(got)) << "not parsed as infinite: " << test.data;
    EXPECT_EQ(memcmp(&got, &test.expected, sizeof(test.expected)), 0)
              << "parsed infinite is not the same for every bit: " << test.data;
  }
}

// Inputs that end inside a \u escape or a literal used to be read 4 (or
// len("false")) bytes past the end of the buffer before the length check;
// under AddressSanitizer that was a heap-buffer-overflow.
TEST(Json11, TruncatedInputFailsWithoutOverread) {
  using json11_internal_lightgbm::Json;
  // padded past the small-string buffer, so each text sits in an exact-size
  // heap block and an overread is visible to sanitizers
  const std::string pad(32, ' ');
  for (const char* text : {"\"\\u12", "\"\\u", "t", "fa", "nul"}) {
    const std::string padded = pad + text;
    const std::string in(padded.data(), padded.size());
    std::string err;
    Json::parse(in, &err);
    EXPECT_FALSE(err.empty()) << "accepted truncated input: " << text;
  }
}

// int_value() of a number outside int's range was an undefined
// double-to-int cast (x86 gives INT_MIN for both signs); it saturates now.
TEST(Json11, IntValueSaturates) {
  using json11_internal_lightgbm::Json;
  std::string err;
  EXPECT_EQ(Json::parse("1e30", &err).int_value(), std::numeric_limits<int>::max());
  EXPECT_EQ(Json::parse("-1e30", &err).int_value(), std::numeric_limits<int>::min());
  EXPECT_EQ(Json::parse("-7.9", &err).int_value(), -7);
  EXPECT_EQ(Json(std::nan("")).int_value(), 0);
}

TEST(SortForPair, SortsOnlyTheSuffixFromStart) {
  std::vector<int> keys = {9, 8, 3, 1, 2};
  std::vector<int> values = {90, 80, 30, 10, 20};
  Falcata::Common::SortForPair<int, int>(&keys, &values, 2);
  EXPECT_EQ(keys, (std::vector<int>{9, 8, 1, 2, 3}));
  EXPECT_EQ(values, (std::vector<int>{90, 80, 10, 20, 30}));

  Falcata::Common::SortForPair<int, int>(&keys, &values, 1, true);
  EXPECT_EQ(keys, (std::vector<int>{9, 8, 3, 2, 1}));
  EXPECT_EQ(values, (std::vector<int>{90, 80, 30, 20, 10}));
}

// RoundInt added 0.5 and truncated toward zero, so negative values rounded
// toward zero (-2.7 gave -2), and a value beyond the int range was an
// undefined double-to-int conversion.
TEST(RoundInt, RoundsHalfAwayFromZeroAndSaturates) {
  using Falcata::Common::RoundInt;
  EXPECT_EQ(RoundInt(0.0), 0);
  EXPECT_EQ(RoundInt(0.49), 0);
  EXPECT_EQ(RoundInt(0.5), 1);
  EXPECT_EQ(RoundInt(2.5), 3);
  EXPECT_EQ(RoundInt(2.7), 3);
  EXPECT_EQ(RoundInt(1e6 + 0.4), 1000000);
  EXPECT_EQ(RoundInt(-0.49), 0);
  EXPECT_EQ(RoundInt(-0.5), -1);
  EXPECT_EQ(RoundInt(-2.2), -2);
  EXPECT_EQ(RoundInt(-2.5), -3);
  EXPECT_EQ(RoundInt(-2.7), -3);
  EXPECT_EQ(RoundInt(2147483647.0), 2147483647);
  EXPECT_EQ(RoundInt(-2147483648.0), -2147483647 - 1);
  EXPECT_EQ(RoundInt(1e20), std::numeric_limits<int>::max());
  EXPECT_EQ(RoundInt(-1e20), std::numeric_limits<int>::min());
  EXPECT_EQ(RoundInt(std::numeric_limits<double>::infinity()), std::numeric_limits<int>::max());
  EXPECT_EQ(RoundInt(std::numeric_limits<double>::quiet_NaN()), 0);
  // non-negative values round exactly as before: static_cast<int>(x + 0.5f)
  for (double x = 0.0; x < 1000.0; x += 0.0625) {
    EXPECT_EQ(RoundInt(x), static_cast<int>(x + 0.5f)) << x;
  }
}

// A numerical bin's upper bound is just above the midpoint of the values on either side. For +inf, and for finite
// values whose sum overflows, the midpoint overflowed and the two values shared a bin (with +inf the final +inf bin
// stayed empty): a model could not split np.inf -- or the largest finite values -- off from the value next to them.
TEST(BinMapper, InfAndHugeValuesGetTheirOwnBins) {
  const double inf = std::numeric_limits<double>::infinity();
  const double big = std::numeric_limits<double>::max();
  for (const std::vector<double>& distinct : {std::vector<double>{1.0, 2.0, 3.0, inf},
                                               std::vector<double>{1.0, 1e308, 1.7e308, big},
                                               std::vector<double>{-big, -1.7e308, -1e308, -1.0},
                                               std::vector<double>{-inf, -1.0, 1.0, inf}}) {
    std::vector<double> values;
    for (int i = 0; i < 40; ++i) {
      values.insert(values.end(), distinct.begin(), distinct.end());
    }
    for (const int max_bin : {8, 255}) {
      std::vector<double> work = values;
      Falcata::BinMapper mapper;
      mapper.FindBin(work.data(), static_cast<int>(work.size()), work.size(), max_bin, 1, 1, false,
                     Falcata::BinType::NumericalBin, false, false, {});
      ASSERT_LE(mapper.num_bin(), max_bin);
      const auto& ub = mapper.bin_upper_bound();
      for (size_t i = 1; i < ub.size(); ++i) {
        EXPECT_LT(ub[i - 1], ub[i]) << distinct[1] << " " << i;
      }
      for (size_t i = 1; i < distinct.size(); ++i) {
        EXPECT_LT(mapper.ValueToBin(distinct[i - 1]), mapper.ValueToBin(distinct[i])) << distinct[i - 1] << " "
                                                                                     << distinct[i];
      }
    }
  }
}

// Softmax read rec[0] / input[0] and ObtainMinMaxSum read w[0] and w[1] (the
// even-count branch) without checking for an empty input.
TEST(Softmax, EmptyInputIsANoOp) {
  std::vector<double> empty;
  Falcata::Common::Softmax(&empty);
  EXPECT_TRUE(empty.empty());
  Falcata::Common::Softmax(empty.data(), empty.data(), 0);

  std::vector<double> rec = {1.0, 2.0, 3.0};
  Falcata::Common::Softmax(&rec);
  double out[3];
  const double in[3] = {1.0, 2.0, 3.0};
  Falcata::Common::Softmax(in, out, 3);
  double sum = 0.0;
  for (int i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(rec[i], out[i]);
    sum += rec[i];
  }
  EXPECT_DOUBLE_EQ(sum, 1.0);
  EXPECT_LT(rec[0], rec[1]);
}

TEST(ObtainMinMaxSum, EmptyInputGivesZeros) {
  std::vector<float> empty;
  float mi = -1.0f, ma = -2.0f;
  double su = -3.0;
  Falcata::Common::ObtainMinMaxSum(empty.data(), 0, &mi, &ma, &su);
  EXPECT_EQ(mi, 0.0f);
  EXPECT_EQ(ma, 0.0f);
  EXPECT_EQ(su, 0.0);

  for (int n = 1; n <= 5; ++n) {
    std::vector<float> w;
    for (int i = 0; i < n; ++i) {
      w.push_back(static_cast<float>((i * 7) % 5) - 1.0f);
    }
    Falcata::Common::ObtainMinMaxSum(w.data(), n, &mi, &ma, &su);
    float emi = w[0], ema = w[0];
    double esu = 0.0;
    for (float v : w) {
      emi = std::min(emi, v);
      ema = std::max(ema, v);
      esu += v;
    }
    EXPECT_EQ(mi, emi) << n;
    EXPECT_EQ(ma, ema) << n;
    EXPECT_EQ(su, esu) << n;
  }
}

// GreedyFindBin opened a bin before checking the bin count, so asked for one bin (here: the zero bin's share of a
// forced-bins split rounds to one sub-bin) over a range where one value holds the whole count and the rest are
// empty -- FindBin inserts a zero-count 0.0 between negative and positive samples -- it wrote one double past its
// bounds vector (ASan: heap-buffer-overflow) and returned two bounds, so the next range asked for zero bins and
// FindBin failed "Check failed: (max_bin) > (0)". Samples given through FLC_DatasetCreateFromSampledColumn are not
// filtered for |v| <= kZeroThreshold, so -1e-40 reaches FindBin there.
TEST(BinMapper, ForcedBinsZeroRangeWithOneSubBin) {
  for (const int max_bin : {3, 4, 255}) {
    std::vector<double> values = {-3.0, -1e-40, 1e-34};
    Falcata::BinMapper mapper;
    mapper.FindBin(values.data(), static_cast<int>(values.size()), values.size(), max_bin, 1, 1, false,
                   Falcata::BinType::NumericalBin, false, false, {2.0});
    const auto& ub = mapper.bin_upper_bound();
    ASSERT_GE(mapper.num_bin(), 2) << max_bin;
    ASSERT_LE(mapper.num_bin(), max_bin);
    EXPECT_EQ(ub.back(), std::numeric_limits<double>::infinity());
    for (size_t i = 1; i < ub.size(); ++i) {
      EXPECT_LT(ub[i - 1], ub[i]) << max_bin << " " << i;
    }
    EXPECT_LT(mapper.ValueToBin(-3.0), mapper.ValueToBin(0.0));
    EXPECT_LT(mapper.ValueToBin(0.0), mapper.ValueToBin(3.0));
  }
}

// TextReader's end-of-line skip read buffer_process[i] before checking
// i < read_cnt, so a line terminator in the last byte of a full 16 MiB block
// read one byte past the block (visible under AddressSanitizer).
TEST(TextReader, LineEndAtBlockEndDoesNotOverread) {
  const std::string path = ::testing::TempDir() + "falcata_text_reader_block_end.txt";
  const size_t block = 16 * 1024 * 1024;
  const size_t line_len = 1024;  // 1023 'x' + '\n'; block / line_len lines fill the block exactly
  {
    std::ofstream out(path, std::ios::binary);
    const std::string line = std::string(line_len - 1, 'x') + "\n";
    for (size_t i = 0; i < block / line_len; ++i) out << line;
    out << "tail\n";
  }
  Falcata::TextReader<int> reader(path.c_str(), false);
  std::vector<size_t> lengths;
  const int n = reader.ReadAllAndProcess([&lengths](int, const char*, size_t len) { lengths.push_back(len); });
  std::remove(path.c_str());
  ASSERT_EQ(n, static_cast<int>(block / line_len + 1));
  EXPECT_EQ(lengths.front(), line_len - 1);
  EXPECT_EQ(lengths.back(), 4u);
}

// PipelineReader::Read read skip_bytes bytes into its 16 MiB scratch buffer in
// one call, so skipping more than a block wrote past it (visible under
// AddressSanitizer).
TEST(PipelineReader, SkipsMoreThanOneBlock) {
  const std::string path = ::testing::TempDir() + "falcata_pipeline_reader_skip.bin";
  const size_t skip = 20 * 1024 * 1024;
  {
    std::ofstream out(path, std::ios::binary);
    const std::string zeros(1024 * 1024, '\0');
    for (size_t i = 0; i < skip / zeros.size(); ++i) out << zeros;
    out << "hello";
  }
  std::string seen;
  const size_t cnt = Falcata::PipelineReader::Read(path.c_str(), static_cast<int>(skip),
                                                   [&seen](const char* buf, size_t len) {
                                                     seen.append(buf, len);
                                                     return len;
                                                   });
  std::remove(path.c_str());
  EXPECT_EQ(cnt, 5u);
  EXPECT_EQ(seen, "hello");
}

// Categorical FindBin cast every sampled value to int before any range check, which is undefined for +-inf and
// values outside int's range (UBSan: "3e+09 is outside the range of representable values of type 'int'"; x86
// happens to give INT_MIN, a CPU that saturates gives INT_MAX, a category ValueToBin can never return). Such
// values are not categories: they go to the NaN bin, like the negative ones.
TEST(BinMapper, CategoricalFindBinOutOfRangeValues) {
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> values;
  for (int i = 0; i < 300; ++i) {
    values.push_back(i % 3);
  }
  // the out-of-range values are the most frequent ones, so a bogus category would be kept
  for (double v : {3e9, -3e9, 2147483648.0, 1e300, inf, -inf}) {
    values.insert(values.end(), 200, v);
  }
  values.insert(values.end(), 50, -0.5);  // still category 0, as before
  for (const bool use_missing : {true, false}) {
    std::vector<double> work = values;
    Falcata::BinMapper mapper;
    mapper.FindBin(work.data(), static_cast<int>(work.size()), work.size(), 255, 3, 1, false,
                   Falcata::BinType::CategoricalBin, use_missing, false, {});
    ASSERT_EQ(mapper.num_bin(), 4) << use_missing;
    std::vector<int> categories;
    for (int bin = 1; bin < mapper.num_bin(); ++bin) {
      categories.push_back(static_cast<int>(mapper.BinToValue(bin)));
    }
    std::sort(categories.begin(), categories.end());
    EXPECT_EQ(categories, (std::vector<int>{0, 1, 2})) << use_missing;
    EXPECT_EQ(mapper.missing_type(), Falcata::MissingType::NaN) << use_missing;
    for (double v : {3e9, -3e9, 2147483648.0, 1e300, inf, -inf}) {
      EXPECT_EQ(mapper.ValueToBin(v), 0u) << v;
    }
    EXPECT_EQ(mapper.ValueToBin(-0.5), mapper.ValueToBin(0.0));
  }
}

// Categorical ValueToBin used to cast the double to int before any range
// check, which is undefined for +-inf and values outside int's range (UBSan:
// "1e+20 is outside the range of representable values of type 'int'").
// Values must still truncate as before: (-1, 0) is category 0, <= -1 and
// out-of-range values go to bin 0.
TEST(BinMapper, CategoricalValueToBinOutOfRange) {
  std::vector<double> values;
  for (int i = 0; i < 300; ++i) {
    values.push_back(i % 3);
  }
  Falcata::BinMapper mapper;
  mapper.FindBin(values.data(), static_cast<int>(values.size()), values.size(), 255, 3, 1, false,
                 Falcata::BinType::CategoricalBin, true, false, {});
  const uint32_t bin_of_zero = mapper.ValueToBin(0.0);
  EXPECT_EQ(mapper.ValueToBin(-0.5), bin_of_zero);
  EXPECT_EQ(mapper.ValueToBin(2.7), mapper.ValueToBin(2.0));
  for (double v : {-1.0, -1e20, 1e20, 2147483648.0, std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity()}) {
    EXPECT_EQ(mapper.ValueToBin(v), 0u) << v;
  }
}

// A row that lists the same feature twice (a repeated index in a LibSVM line, duplicate column indices in a CSR
// row) gives FindBin more sampled values than sampled rows. The zero count went negative and the sparse rate above
// 1; with every row duplicated (one row: -9 and NaN for the same feature, from a fuzzed 8-byte LibSVM file),
// FindBinWithZeroAsOneBin divided by a zero non-zero count and cast the infinity to int (UBSan
// float-cast-overflow). Each duplicate now counts as a row.
TEST(BinMapper, MoreSampledValuesThanRows) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const auto& sample : std::vector<std::vector<double>>{{-9.0, nan}, {-9.0, 3.0, 4.0}, {-9.0, -9.0},
                                                             {2.0, 2.0, 5.0}}) {
    for (auto bin_type : {Falcata::BinType::NumericalBin, Falcata::BinType::CategoricalBin}) {
      Falcata::BinMapper mapper;
      std::vector<double> values = sample;
      // one sampled row
      mapper.FindBin(values.data(), static_cast<int>(values.size()), 1, 255, 1, 1, false, bin_type, true, false, {});
      EXPECT_GE(mapper.sparse_rate(), 0.0) << sample.size() << " values, bin type " << static_cast<int>(bin_type);
      EXPECT_LE(mapper.sparse_rate(), 1.0) << sample.size() << " values, bin type " << static_cast<int>(bin_type);
      EXPECT_GE(mapper.num_bin(), 1);
    }
  }
}

// Common::StringToArray (list-valued parameters, linear-tree model fields): every token must be a whole number
TEST(CommonStringToArray, RejectsTokensThatAreNotNumbers) {
  using Falcata::Common::StringToArray;
  EXPECT_EQ(StringToArray<int>("+1,-1, 3 ", ','), (std::vector<int>{1, -1, 3}));
  EXPECT_THROW(StringToArray<int>("1,x", ','), std::exception);
  EXPECT_THROW(StringToArray<int>("10,20x", ','), std::exception);
  EXPECT_THROW(StringToArray<int>("1,-", ','), std::exception);
  EXPECT_THROW(StringToArray<int>("1,  ", ','), std::exception);
  EXPECT_EQ(StringToArray<double>("1.5,-2e-310,inf", ','), (std::vector<double>{1.5, -2e-310, INFINITY}));
  EXPECT_THROW(StringToArray<double>("1,abc", ','), std::exception);
  EXPECT_THROW(StringToArray<double>("1,2junk", ','), std::exception);
  EXPECT_THROW(StringToArray<double>("1e999", ','), std::exception);
  EXPECT_THROW(StringToArray<double>("1,  ", ','), std::exception);
  EXPECT_EQ(StringToArray<double>("4.9406564584124654e-324 0.25", 2), (std::vector<double>{4.9406564584124654e-324, 0.25}));
  // Fast-path + fallback edge cases for CommonC::StringToDoubleArray
  EXPECT_EQ(Falcata::CommonC::StringToDoubleArray("0 -0 00 01.5 1. 1.e2 -1.E+2 .5 +2.5 0x1p3 1e-400 -1e-400", 12),
            (std::vector<double>{0.0, -0.0, 0.0, 1.5, 1.0, 100.0, -100.0, 0.5, 2.5, 0.0, 0.0, -0.0}));
  const std::vector<double> signed_zeros = Falcata::CommonC::StringToDoubleArray("-0 -1e-400", 2);
  EXPECT_TRUE(std::signbit(signed_zeros[0]));
  EXPECT_TRUE(std::signbit(signed_zeros[1]));
  EXPECT_EQ(Falcata::CommonC::StringToDoubleArray(std::string("1.5 2.5\0 3.5", 12), 2),
            (std::vector<double>{1.5, 2.5}));
  EXPECT_EQ(Falcata::CommonC::StringToDoubleArray("1.5,2.5,-inf", ','),
            (std::vector<double>{1.5, 2.5, -INFINITY}));
  EXPECT_EQ(Falcata::CommonC::StringToDoubleArray("1-2-3", '-'),
            (std::vector<double>{1.0, 2.0, 3.0}));
  EXPECT_THROW(Falcata::CommonC::StringToDoubleArray("1.5 abc", 2), std::exception);
}

// scalar parameters: a token without digits is not a number, and is reported as such (not as a data-file token)
TEST(CommonAtoxAndCheck, RejectsTokensWithoutDigits) {
  int i = 7;
  EXPECT_TRUE(Falcata::Common::AtoiAndCheck("-3", &i));
  EXPECT_EQ(i, -3);
  EXPECT_FALSE(Falcata::Common::AtoiAndCheck("-", &i));
  EXPECT_FALSE(Falcata::Common::AtoiAndCheck("+", &i));
  EXPECT_FALSE(Falcata::Common::AtoiAndCheck("", &i));
  double d = 7;
  EXPECT_TRUE(Falcata::Common::AtofAndCheck("0.25", &d));
  EXPECT_EQ(d, 0.25);
  EXPECT_TRUE(Falcata::Common::AtofAndCheck("-inf", &d));
  EXPECT_TRUE(Falcata::Common::AtofAndCheck("NA", &d));
  EXPECT_TRUE(std::isnan(d));
  EXPECT_FALSE(Falcata::Common::AtofAndCheck("abc", &d));  // used to throw "Unknown token abc in data file"
  EXPECT_FALSE(Falcata::Common::AtofAndCheck("0.1abc", &d));
  EXPECT_TRUE(Falcata::Common::AtofAndCheck("-.25", &d));  // no strtod: independent of LC_NUMERIC
  EXPECT_EQ(d, -0.25);
  EXPECT_FALSE(Falcata::Common::AtofAndCheck("e5", &d));
}

namespace {

template <typename T>
std::string FormatToString(const char* format, T value) {
  char buffer[64];
  Falcata::CommonC::format_to_buf(buffer, sizeof(buffer), format, value);
  return buffer;
}

}  // namespace

// The model text format is written with these three formats; its bytes must not depend on the standard library.
TEST(CommonFormatToBuf, WritesIntegersAndPrintfStyleFloats) {
  EXPECT_EQ(FormatToString("{}", 0), "0");
  EXPECT_EQ(FormatToString("{}", -42), "-42");
  EXPECT_EQ(FormatToString("{}", std::numeric_limits<int64_t>::min()), "-9223372036854775808");
  EXPECT_EQ(FormatToString("{}", std::numeric_limits<uint64_t>::max()), "18446744073709551615");
  EXPECT_EQ(FormatToString("{}", static_cast<int8_t>(-128)), "-128");

  EXPECT_EQ(FormatToString("{:g}", 0.0), "0");
  EXPECT_EQ(FormatToString("{:g}", -0.0), "-0");
  EXPECT_EQ(FormatToString("{:g}", 0.1), "0.1");
  EXPECT_EQ(FormatToString("{:g}", 0.1f), "0.1");
  EXPECT_EQ(FormatToString("{:g}", 123456.0), "123456");
  EXPECT_EQ(FormatToString("{:g}", 999999.0), "999999");
  EXPECT_EQ(FormatToString("{:g}", -999999.0), "-999999");
  EXPECT_EQ(FormatToString("{:g}", 1000000.0), "1e+06");
  EXPECT_EQ(FormatToString("{:g}", -1000000.0), "-1e+06");
  EXPECT_EQ(FormatToString("{:g}", 1234567.0), "1.23457e+06");
  EXPECT_EQ(FormatToString("{:g}", 0.0001), "0.0001");
  EXPECT_EQ(FormatToString("{:g}", 0.00001), "1e-05");
  EXPECT_EQ(FormatToString("{:g}", 1e100), "1e+100");
  EXPECT_EQ(FormatToString("{:g}", 2.5f), "2.5");
  EXPECT_EQ(FormatToString("{:g}", 0.0f), "0");
  EXPECT_EQ(FormatToString("{:g}", -0.0f), "-0");

  EXPECT_EQ(FormatToString("{:.17g}", 0.0), "0");
  EXPECT_EQ(FormatToString("{:.17g}", -0.0), "-0");
  EXPECT_EQ(FormatToString("{:.17g}", 0.1), "0.10000000000000001");
  EXPECT_EQ(FormatToString("{:.17g}", 0.1f), "0.10000000149011612");
  EXPECT_EQ(FormatToString("{:.17g}", 1.0), "1");
  EXPECT_EQ(FormatToString("{:.17g}", 1e15), "1000000000000000");
  EXPECT_EQ(FormatToString("{:.17g}", -1e15), "-1000000000000000");
  EXPECT_EQ(FormatToString("{:.17g}", 1e15f), "999999986991104");
  EXPECT_EQ(FormatToString("{:.17g}", 1e16), "10000000000000000");
  EXPECT_EQ(FormatToString("{:.17g}", -1.5e-300), "-1.5000000000000001e-300");
  EXPECT_EQ(FormatToString("{:.17g}", std::numeric_limits<double>::max()), "1.7976931348623157e+308");
  EXPECT_EQ(FormatToString("{:.17g}", 4.9406564584124654e-324), "4.9406564584124654e-324");

  for (const char* format : {"{:g}", "{:.17g}"}) {
    EXPECT_EQ(FormatToString(format, std::numeric_limits<double>::infinity()), "inf");
    EXPECT_EQ(FormatToString(format, -std::numeric_limits<double>::infinity()), "-inf");
    EXPECT_EQ(FormatToString(format, std::numeric_limits<double>::quiet_NaN()), "nan");
    EXPECT_EQ(FormatToString(format, -std::numeric_limits<float>::quiet_NaN()), "-nan");
  }
}

TEST(CommonFormatToBuf, RefusesABufferThatIsTooSmall) {
  char buffer[4];
  Falcata::CommonC::format_to_buf(buffer, sizeof(buffer), "{}", 123);
  EXPECT_STREQ(buffer, "123");
  EXPECT_THROW(Falcata::CommonC::format_to_buf(buffer, sizeof(buffer), "{}", 1234), std::exception);
  EXPECT_THROW(Falcata::CommonC::format_to_buf(buffer, sizeof(buffer), "{:g}", 1234.0), std::exception);
  EXPECT_THROW(Falcata::CommonC::format_to_buf(buffer, sizeof(buffer), "{:g}", 0.125), std::exception);
  EXPECT_THROW(Falcata::CommonC::format_to_buf(buffer, sizeof(buffer), "{:g}", -INFINITY), std::exception);
}

// ParseDoubleToken reads strict decimal numbers only; everything else is left to the callers' fallbacks.
TEST(CommonParseDoubleToken, TakesStrictDecimalNumbersOnly) {
  double value = 7.0;
  for (const char* rejected : {"", "-", "+1", " 1", "01", "-01", ".5", "1.", "1.e5", "1e", "1e+", "inf", "nan", "x",
                               "1e400", "-1e400"}) {
    EXPECT_EQ(Falcata::CommonC::ParseDoubleToken(rejected, &value), nullptr) << rejected;
  }
  struct Case {
    const char* text;
    double expected;
    size_t length;
  };
  const Case cases[] = {
      {"0", 0.0, 1},        {"-0", -0.0, 2},      {"12", 12.0, 2},   {"0.5", 0.5, 3},     {"1e3", 1000.0, 3},
      {"1E+3", 1000.0, 4},  {"25e-2", 0.25, 5},   {"1.5,2", 1.5, 3}, {"3 4", 3.0, 1},     {"2.5abc", 2.5, 3},
      {"1e-400", 0.0, 6},   {"-1e-400", -0.0, 7}, {"0.0e0", 0.0, 5}, {"0e999999", 0.0, 8}, {"0.1", 0.1, 3},
      {"9007199254740993", 9007199254740992.0, 16},
  };
  for (const Case& c : cases) {
    const char* end = Falcata::CommonC::ParseDoubleToken(c.text, &value);
    ASSERT_NE(end, nullptr) << c.text;
    EXPECT_EQ(static_cast<size_t>(end - c.text), c.length) << c.text;
    EXPECT_EQ(value, c.expected) << c.text;
    EXPECT_EQ(std::signbit(value), std::signbit(c.expected)) << c.text;
  }
}

TEST(CommonBitset, HandlesHighBitAndIgnoresNegativeValues) {
  const int vals[] = {-5, -1, 0, 31, 63};
  auto bits = Falcata::Common::ConstructBitset(vals, 5);
  ASSERT_EQ(bits.size(), 2u);
  EXPECT_EQ(bits[0], (1u << 0) | (1u << 31));
  EXPECT_EQ(bits[1], (1u << 31));
  EXPECT_TRUE(Falcata::Common::FindInBitset(bits.data(), bits.size(), 0));
  EXPECT_TRUE(Falcata::Common::FindInBitset(bits.data(), bits.size(), 31));
  EXPECT_TRUE(Falcata::Common::FindInBitset(bits.data(), bits.size(), 63));
  EXPECT_FALSE(Falcata::Common::FindInBitset(bits.data(), bits.size(), -1));

  std::vector<uint32_t> inserted;
  Falcata::Common::InsertBitset(&inserted, -3);
  EXPECT_TRUE(inserted.empty());
  Falcata::Common::InsertBitset(&inserted, 31);
  ASSERT_EQ(inserted.size(), 1u);
  EXPECT_EQ(inserted[0], 1u << 31);
}

TEST(CommonAlignedMalloc, RespectsPowerOfTwoAlignmentsUpTo2MiB) {
  for (const size_t align : {size_t{16}, size_t{32}, size_t{64}, size_t{4096}, size_t{2} << 20}) {
    void* ptr = _mm_malloc(align, align);
    ASSERT_NE(ptr, nullptr) << "align=" << align;
    EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % align, 0u) << "align=" << align;
    _mm_free(ptr);
  }
}

TEST(AlignmentAllocator, ChecksZeroOverflowAndAlignment) {
  Falcata::Common::AlignmentAllocator<double, 32> alloc;
  EXPECT_EQ(alloc.allocate(0), nullptr);
  EXPECT_THROW((void)alloc.allocate(alloc.max_size() + 1), std::bad_alloc);
  EXPECT_THROW((void)alloc.allocate(std::numeric_limits<size_t>::max()), std::bad_alloc);
  double* ptr = alloc.allocate(4);
  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % 32u, 0u);
  alloc.deallocate(ptr, 4);
}

TEST(CHAllocator, ChecksZeroAndOverflow) {
  Falcata::CHAllocator<double> alloc;
  EXPECT_EQ(alloc.allocate(0), nullptr);
  const size_t max_sz = std::numeric_limits<size_t>::max();
  EXPECT_THROW((void)alloc.allocate(max_sz), std::bad_alloc);
  EXPECT_THROW((void)alloc.allocate(max_sz / sizeof(double) + 1), std::bad_alloc);
  double* ptr = alloc.allocate(4);
  ASSERT_NE(ptr, nullptr);
  alloc.deallocate(ptr, 4);
}
