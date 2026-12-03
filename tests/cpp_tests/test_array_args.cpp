/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/meta.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

using Falcata::data_size_t;
using Falcata::score_t;
using Falcata::ArrayArgs;


TEST(Partition, JustWorks) {
  std::vector<score_t> gradients({0.5f, 5.0f, 1.0f, 2.0f, 2.0f});
  data_size_t middle_begin, middle_end;

  ArrayArgs<score_t>::Partition(&gradients, 0, static_cast<int>(gradients.size()), &middle_begin, &middle_end);

  EXPECT_EQ(gradients[middle_begin + 1], gradients[middle_end - 1]);
  EXPECT_GT(gradients[0], gradients[middle_begin + 1]);
  EXPECT_GT(gradients[middle_begin + 1], gradients.back());
}

TEST(Partition, PartitionOneElement) {
  std::vector<score_t> gradients({0.5f});
  data_size_t middle_begin, middle_end;
  ArrayArgs<score_t>::Partition(&gradients, 0, static_cast<int>(gradients.size()), &middle_begin, &middle_end);
  EXPECT_EQ(gradients[middle_begin + 1], gradients[middle_end - 1]);
}

TEST(Partition, Empty) {
  std::vector<score_t> gradients;
  data_size_t middle_begin, middle_end;
  ArrayArgs<score_t>::Partition(&gradients, 0, static_cast<int>(gradients.size()), &middle_begin, &middle_end);

  EXPECT_EQ(middle_begin, -1);
  EXPECT_EQ(middle_end, 0);
}

TEST(Partition, AllEqual) {
  std::vector<score_t> gradients({0.5f, 0.5f, 0.5f});
  data_size_t middle_begin, middle_end;
  ArrayArgs<score_t>::Partition(&gradients, 0, static_cast<int>(gradients.size()), &middle_begin, &middle_end);

  EXPECT_EQ(gradients[middle_begin + 1], gradients[middle_end - 1]);
  EXPECT_EQ(middle_begin, -1);
  EXPECT_EQ(middle_end, 3);
}

// ArgMaxAtK leaves the k-th largest value at k, larger-or-equal values before
// it and smaller-or-equal after (PercentileFun and GOSS rely on both sides),
// on any input order. The quickselect it used took the last element as pivot,
// so sorted input (a label column of a sorted file) was quadratic: 1.6 s for
// 100,000 values.
TEST(ArgMaxAtK, SelectsAndPartitionsOnAnyOrder) {
  const int n = 200000;
  std::mt19937 gen(5);
  std::vector<score_t> base(n);
  for (int i = 0; i < n; ++i) {
    base[i] = static_cast<score_t>(gen() % 50000) / 8.0f;
  }
  std::vector<score_t> descending = base;
  std::sort(descending.begin(), descending.end(), [](score_t a, score_t b) { return a > b; });
  std::vector<std::vector<score_t>> inputs = {base, descending, std::vector<score_t>(descending.rbegin(), descending.rend()),
                                              std::vector<score_t>(n, 1.5f)};
  for (size_t t = 0; t < inputs.size(); ++t) {
    for (int k : {0, 1, n / 3, n / 2, n - 2, n - 1}) {
      std::vector<score_t> a = inputs[t];
      const std::vector<score_t> sorted_desc = t == 3 ? a : descending;
      ASSERT_EQ(ArrayArgs<score_t>::ArgMaxAtK(&a, 0, n, k), k);
      EXPECT_EQ(a[k], sorted_desc[k]) << t << " " << k;
      for (int i = 0; i < k; ++i) {
        ASSERT_GE(a[i], a[k]) << t << " " << k << " " << i;
      }
      for (int i = k + 1; i < n; ++i) {
        ASSERT_LE(a[i], a[k]) << t << " " << k << " " << i;
      }
    }
  }
}

// An empty range made BlockInfo return zero blocks, and Run then read
// left_write_pos_[-1] / left_cnts_[-1] (heap-buffer-overflow under ASan).
TEST(ParallelPartitionRunner, EmptyInputReturnsZero) {
  using Falcata::data_size_t;
  Falcata::ParallelPartitionRunner<data_size_t, false> runner(16, 1);
  int calls = 0;
  std::vector<data_size_t> out(1, -7);
  const data_size_t left = runner.Run<false>(
      0,
      [&calls](int, data_size_t, data_size_t, data_size_t*, data_size_t*) -> data_size_t {
        ++calls;
        return 0;
      },
      out.data());
  EXPECT_EQ(left, 0);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(out[0], -7);
}

TEST(ParallelPartitionRunner, SingleAndMultiBlockParity) {
  using Falcata::data_size_t;
  const std::vector<data_size_t> counts = {1, 2, 17, 511, 512, 513, 1024, 1025, 4099};

  // TWO_BUFFER = true (in-place on nblock == 1, single-barrier parallel on nblock > 1)
  {
    Falcata::ParallelPartitionRunner<data_size_t, true> runner(5000, 512);
    for (int mode = 0; mode < 3; ++mode) {  // 0: mixed, 1: all-left, 2: all-right
      for (const data_size_t cnt : counts) {
        std::vector<data_size_t> data(cnt);
        std::vector<data_size_t> ref_left, ref_right;
        for (data_size_t i = 0; i < cnt; ++i) {
          data[i] = i * 3 + 7;
          const bool go_left = (mode == 1) ? true : (mode == 2 ? false : ((data[i] % 5) < 2));
          if (go_left) {
            ref_left.push_back(data[i]);
          } else {
            ref_right.push_back(data[i]);
          }
        }
        data_size_t* base = data.data();
        const data_size_t left_cnt = runner.Run<false>(
            cnt,
            [base, mode](int, data_size_t cur_start, data_size_t cur_cnt,
                         data_size_t* left, data_size_t* right) -> data_size_t {
              const data_size_t* in = base + cur_start;
              data_size_t l = 0;
              data_size_t r = 0;
              for (data_size_t i = 0; i < cur_cnt; ++i) {
                const data_size_t v = in[i];
                const bool go_left = (mode == 1) ? true : (mode == 2 ? false : ((v % 5) < 2));
                left[l] = v;
                right[r] = v;
                l += static_cast<data_size_t>(go_left);
                r += static_cast<data_size_t>(!go_left);
              }
              return l;
            },
            base);
        ASSERT_EQ(left_cnt, static_cast<data_size_t>(ref_left.size()))
            << "mode=" << mode << " cnt=" << cnt;
        for (size_t i = 0; i < ref_left.size(); ++i) {
          EXPECT_EQ(data[i], ref_left[i]) << "mode=" << mode << " cnt=" << cnt << " l=" << i;
        }
        for (size_t i = 0; i < ref_right.size(); ++i) {
          EXPECT_EQ(data[ref_left.size() + i], ref_right[i])
              << "mode=" << mode << " cnt=" << cnt << " r=" << i;
        }
      }
    }
  }

  // TWO_BUFFER = false, FORCE_SIZE = true (bagging/GOSS layout)
  {
    Falcata::ParallelPartitionRunner<data_size_t, false> runner(5000, 512);
    for (const data_size_t cnt : counts) {
      std::vector<data_size_t> out(cnt, -1);
      std::vector<data_size_t> ref_left, ref_right;
      for (data_size_t i = 0; i < cnt; ++i) {
        if ((i % 3) == 0) {
          ref_left.push_back(i);
        } else {
          ref_right.push_back(i);
        }
      }
      const data_size_t left_cnt = runner.Run<true>(
          cnt,
          [](int, data_size_t cur_start, data_size_t cur_cnt,
             data_size_t* buf, data_size_t*) -> data_size_t {
            data_size_t l = 0;
            data_size_t r = cur_cnt;
            for (data_size_t i = 0; i < cur_cnt; ++i) {
              const data_size_t idx = cur_start + i;
              if ((idx % 3) == 0) {
                buf[l++] = idx;
              } else {
                buf[--r] = idx;
              }
            }
            return l;
          },
          out.data());
      ASSERT_EQ(left_cnt, static_cast<data_size_t>(ref_left.size())) << "cnt=" << cnt;
      for (size_t i = 0; i < ref_left.size(); ++i) {
        EXPECT_EQ(out[i], ref_left[i]) << "cnt=" << cnt << " l=" << i;
      }
      for (size_t i = 0; i < ref_right.size(); ++i) {
        EXPECT_EQ(out[ref_left.size() + i], ref_right[i]) << "cnt=" << cnt << " r=" << i;
      }
    }
  }
}

TEST(ParallelPartitionRunner, PropagatesExceptionsOnSingleAndMultiBlock) {
  using Falcata::data_size_t;
  Falcata::ParallelPartitionRunner<data_size_t, true> runner(4096, 64);
  for (const data_size_t cnt : {32, 2048}) {
    std::vector<data_size_t> out(cnt, 99);
    EXPECT_THROW(
        runner.Run<false>(
            cnt,
            [](int blk, data_size_t, data_size_t, data_size_t*, data_size_t*) -> data_size_t {
              if (blk == 0) {
                throw std::runtime_error("partition failure");
              }
              return 0;
            },
            out.data()),
        std::runtime_error);
    if (cnt == 2048) {
      // Phase 2 scatter must be skipped on exception, leaving out untouched.
      for (data_size_t v : out) {
        EXPECT_EQ(v, 99);
      }
    }
  }
}

TEST(ThreadingFor, EmptySingleAndMultiBlock) {
  using Falcata::data_size_t;
  int calls = 0;
  EXPECT_EQ(Falcata::Threading::For<data_size_t>(
                10, 10, 16, [&calls](int, data_size_t, data_size_t) { ++calls; }),
            0);
  EXPECT_EQ(calls, 0);

  std::vector<int> seen(20, 0);
  const int single_blocks = Falcata::Threading::For<data_size_t>(
      5, 20, 64, [&seen, &calls](int tid, data_size_t s, data_size_t e) {
        ++calls;
        EXPECT_EQ(tid, 0);
        EXPECT_EQ(s, 5);
        EXPECT_EQ(e, 20);
        for (data_size_t i = s; i < e; ++i) seen[i] += 1;
      });
  EXPECT_EQ(single_blocks, 1);
  EXPECT_EQ(calls, 1);
  for (int i = 0; i < 5; ++i) EXPECT_EQ(seen[i], 0);
  for (int i = 5; i < 20; ++i) EXPECT_EQ(seen[i], 1);

  std::vector<int> multi(2048, 0);
  const int multi_blocks = Falcata::Threading::For<data_size_t>(
      0, 2048, 64, [&multi](int, data_size_t s, data_size_t e) {
        for (data_size_t i = s; i < e; ++i) multi[i] += 1;
      });
  EXPECT_GE(multi_blocks, 1);
  for (int i = 0; i < 2048; ++i) EXPECT_EQ(multi[i], 1);
}
