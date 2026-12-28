/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

// the socket transport (not MPI) over POSIX sockets: Linux only
#if defined(__linux__) && defined(USE_SOCKET)

#include <gtest/gtest.h>

#include <Falcata/config.h>
#include <Falcata/network.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../src/network/linkers.h"

namespace {

struct PortRange {
  int begin;  // inclusive
  int end;    // inclusive
};

struct ScopedFds {
  std::vector<int> fds;
  ~ScopedFds() {
    for (const int fd : fds) {
      if (fd >= 0) {
        close(fd);
      }
    }
  }
};

int ReadUnprivilegedPortStart() {
  std::ifstream file("/proc/sys/net/ipv4/ip_unprivileged_port_start");
  int start = 1024;
  if (file >> start) {
    return std::max(1024, std::min(start, 65535));
  }
  return 1024;
}

std::vector<PortRange> NonEphemeralPortRanges() {
  const int min_port = ReadUnprivilegedPortStart();
  constexpr int kMaxPort = 65535;
  std::ifstream file("/proc/sys/net/ipv4/ip_local_port_range");
  int ephem_lo = 0;
  int ephem_hi = 0;
  if (!(file >> ephem_lo >> ephem_hi) || ephem_lo < 1 || ephem_hi > kMaxPort || ephem_lo > ephem_hi) {
    return {};
  }
  std::vector<PortRange> ranges;
  if (min_port < ephem_lo) {
    ranges.push_back({min_port, ephem_lo - 1});
  }
  const int high_begin = std::max(min_port, ephem_hi + 1);
  if (high_begin <= kMaxPort) {
    ranges.push_back({high_begin, kMaxPort});
  }
  return ranges;
}

size_t TotalPorts(const std::vector<PortRange>& ranges) {
  size_t total = 0;
  for (const auto& r : ranges) {
    total += static_cast<size_t>(r.end - r.begin + 1);
  }
  return total;
}

int PortAtIndex(const std::vector<PortRange>& ranges, size_t index) {
  for (const auto& r : ranges) {
    const size_t span = static_cast<size_t>(r.end - r.begin + 1);
    if (index < span) {
      return r.begin + static_cast<int>(index);
    }
    index -= span;
  }
  throw std::logic_error("Port index out of range");
}

size_t InitialCursor(size_t total) {
  if (total == 0) {
    return 0;
  }
  std::random_device rd;
  const uint64_t seed = (static_cast<uint64_t>(rd()) << 32) ^
                        static_cast<uint64_t>(getpid()) ^
                        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  return static_cast<size_t>(seed % total);
}

int BindFreePort(const std::vector<PortRange>& ranges, size_t total, size_t* cursor, int* out_port) {
  if (total == 0) {
    // No ports lie outside ip_local_port_range; ask the kernel on INADDR_ANY to match TcpSocket::Bind.
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      throw std::runtime_error("socket() failed while choosing a test port: " + std::string(std::strerror(errno)));
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = 0;
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      const int err = errno;
      close(fd);
      throw std::runtime_error("bind(0) failed while choosing a test port: " + std::string(std::strerror(err)));
    }
    socklen_t len = sizeof(addr);
    if (getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
      const int err = errno;
      close(fd);
      throw std::runtime_error("getsockname() failed while choosing a test port: " + std::string(std::strerror(err)));
    }
    *out_port = ntohs(addr.sin_port);
    return fd;
  }
  for (size_t tried = 0; tried < total; ++tried) {
    const int port = PortAtIndex(ranges, *cursor);
    *cursor = (*cursor + 1) % total;
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      throw std::runtime_error("socket() failed while choosing a test port: " + std::string(std::strerror(errno)));
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      *out_port = port;
      return fd;
    }
    const int err = errno;
    close(fd);
    if (err != EADDRINUSE && err != EACCES) {
      throw std::runtime_error("bind(" + std::to_string(port) + ") failed while choosing a test port: " +
                               std::string(std::strerror(err)));
    }
  }
  throw std::runtime_error("No free TCP port found outside ip_local_port_range");
}

// Unprivileged ports outside the kernel's ephemeral range that are all free on
// 0.0.0.0 at once (matching TcpSocket::Bind, without SO_REUSEADDR). Holding
// every probe socket until all ports are chosen keeps them distinct, and the
// randomized monotonic cursor avoids stepping back into TIME_WAIT ports.
std::vector<int> FreePorts(int count) {
  static const std::vector<PortRange> kRanges = NonEphemeralPortRanges();
  static const size_t kTotal = TotalPorts(kRanges);
  static std::mutex kMutex;
  static size_t kCursor = InitialCursor(kTotal);

  std::lock_guard<std::mutex> lock(kMutex);
  ScopedFds held;
  std::vector<int> ports;
  held.fds.reserve(count);
  ports.reserve(count);
  for (int i = 0; i < count; ++i) {
    int port = 0;
    held.fds.push_back(BindFreePort(kRanges, kTotal, &kCursor, &port));
    ports.push_back(port);
  }
  return ports;
}

// n ranks of one job in this process, connected over loopback
std::vector<std::unique_ptr<Falcata::Linkers>> MakeRanks(int n) {
  const std::vector<int> ports = FreePorts(n);
  std::string machines;
  for (int i = 0; i < n; ++i) {
    machines += (i ? ",127.0.0.1 " : "127.0.0.1 ") + std::to_string(ports[i]);
  }
  auto make = [&machines, n](int port) {
    Falcata::Config config;
    config.num_machines = n;
    config.machines = machines;
    config.local_listen_port = port;
    config.time_out = 1;
    return std::unique_ptr<Falcata::Linkers>(new Falcata::Linkers(config));
  };
  std::vector<std::future<std::unique_ptr<Falcata::Linkers>>> pending;
  for (int i = 1; i < n; ++i) {
    pending.push_back(std::async(std::launch::async, make, ports[i]));
  }
  std::vector<std::unique_ptr<Falcata::Linkers>> ranks;
  ranks.push_back(make(ports[0]));
  for (auto& f : pending) {
    ranks.push_back(f.get());
  }
  return ranks;
}

void MakePair(std::unique_ptr<Falcata::Linkers>* rank0, std::unique_ptr<Falcata::Linkers>* rank1) {
  auto ranks = MakeRanks(2);
  *rank0 = std::move(ranks[0]);
  *rank1 = std::move(ranks[1]);
}

// Runs f on a detached thread and returns its result, or "timeout" if it has not finished after the given time.
// f must own everything it touches (capture shared_ptrs by value): on a timeout the thread is left running, so a
// hang fails the test instead of hanging the test binary.
template <typename F>
std::string RunWithTimeout(F f, int seconds) {
  auto promise = std::make_shared<std::promise<std::string>>();
  std::future<std::string> result = promise->get_future();
  std::thread([promise, f]() mutable { promise->set_value(f()); }).detach();
  if (result.wait_for(std::chrono::seconds(seconds)) != std::future_status::ready) {
    return "timeout";
  }
  return result.get();
}

}  // namespace

// A failure while SendRecv waited for its receive left the std::thread that
// sends still joinable, and a failure inside that thread escaped it: either
// way std::terminate. A receive from a peer that closed its socket looped on
// recv() returning 0 forever. A dead peer now surfaces as an exception.
TEST(LinkersSendRecv, PeerGoneIsAnErrorNotAnAbortOrAHang) {
  signal(SIGPIPE, SIG_IGN);  // as the Python interpreter does
  for (const int send_len : {1000, 4 << 20}) {  // below and above the size SendRecv sends from a thread
    SCOPED_TRACE(send_len);
    std::unique_ptr<Falcata::Linkers> rank0_owner, rank1;
    MakePair(&rank0_owner, &rank1);
    rank1.reset();  // the peer dies
    std::shared_ptr<Falcata::Linkers> rank0(std::move(rank0_owner));
    auto send = std::make_shared<std::vector<char>>(send_len, 1);
    auto recv = std::make_shared<std::vector<char>>(send_len);
    const std::string result = RunWithTimeout([rank0, send, recv, send_len]() {
      try {
        rank0->SendRecv(1, send->data(), send_len, 1, recv->data(), send_len);
        return std::string("returned");
      } catch (const std::runtime_error&) {
        return std::string("threw");
      }
    }, 30);
    EXPECT_EQ(result, "threw") << "(\"timeout\": SendRecv hangs)";
  }
}

// A send to a dead rank while receiving from another, live but silent rank:
// the failed send also aborts the receive, so the error comes back at once
// rather than after the receive timeout.
TEST(LinkersSendRecv, FailedSendAbortsAReceiveFromAnotherRank) {
  signal(SIGPIPE, SIG_IGN);
  auto ranks = MakeRanks(3);
  ranks[1].reset();  // the send peer dies; rank 2 stays up and sends nothing
  std::shared_ptr<Falcata::Linkers> rank0(std::move(ranks[0]));
  // constexpr, read in the lambda without a capture (capturing it is clang's -Wunused-lambda-capture)
  constexpr int len = 4 << 20;
  auto send = std::make_shared<std::vector<char>>(len, 1);
  auto recv = std::make_shared<std::vector<char>>(len);
  const std::string result = RunWithTimeout([rank0, send, recv]() {
    try {
      rank0->SendRecv(1, send->data(), len, 2, recv->data(), len);
      return std::string("returned");
    } catch (const std::runtime_error& e) {
      return std::string(e.what()).find("send") != std::string::npos ? std::string("threw the send error")
                                                                      : std::string("threw ") + e.what();
    }
  }, 30);
  EXPECT_EQ(result, "threw the send error");
}

// The other way round: the receive peer dies while the send to a live rank
// that does not read is blocked. The receive failure is what is reported, not
// the send the abort interrupted.
TEST(LinkersSendRecv, FailedReceiveIsReportedNotTheSendItAborted) {
  signal(SIGPIPE, SIG_IGN);
  auto ranks = MakeRanks(3);
  ranks[1].reset();  // the receive peer dies; rank 2 stays up and reads nothing
  std::shared_ptr<Falcata::Linkers> rank0(std::move(ranks[0]));
  constexpr int len = 16 << 20;  // more than the socket buffers hold, so the send blocks
  auto send = std::make_shared<std::vector<char>>(len, 1);
  auto recv = std::make_shared<std::vector<char>>(len);
  const std::string result = RunWithTimeout([rank0, send, recv]() {
    try {
      rank0->SendRecv(2, send->data(), len, 1, recv->data(), len);
      return std::string("returned");
    } catch (const std::runtime_error& e) {
      return std::string(e.what());
    }
  }, 30);
  EXPECT_NE(result.find("rank 1 closed the connection"), std::string::npos) << result;
}

// A healthy exchange still works, from the thread and the direct path.
TEST(LinkersSendRecv, ExchangesBothWays) {
  std::unique_ptr<Falcata::Linkers> rank0, rank1;
  MakePair(&rank0, &rank1);
  for (const int len : {1000, 4 << 20}) {
    std::vector<char> s0(len, 'a'), s1(len, 'b'), r0(len), r1(len);
    auto other = std::async(std::launch::async, [&]() { rank1->SendRecv(0, s1.data(), len, 0, r1.data(), len); });
    rank0->SendRecv(1, s0.data(), len, 1, r0.data(), len);
    other.get();
    EXPECT_EQ(r0, s1);
    EXPECT_EQ(r1, s0);
  }
}

// The listening thread Construct starts threw from inside the std::thread on a
// bad handshake (here: a connection announcing rank 99), so std::terminate
// ended the process; the failure now reaches the Linkers constructor.
TEST(LinkersSendRecv, BadHandshakeFailsTheSetup) {
  const std::vector<int> ports = FreePorts(2);
  const int p0 = ports[0], p1 = ports[1];
  Falcata::Config config;
  config.num_machines = 2;
  config.machines = "127.0.0.1 " + std::to_string(p0) + ",127.0.0.1 " + std::to_string(p1);
  config.local_listen_port = p1;  // rank 1 waits for rank 0 to connect
  config.time_out = 1;
  auto setup_promise = std::make_shared<std::promise<std::string>>();
  std::future<std::string> setup = setup_promise->get_future();
  std::thread([setup_promise, config]() {
    try {
      Falcata::Linkers linkers(config);
      setup_promise->set_value("constructed");
    } catch (const std::runtime_error&) {
      setup_promise->set_value("threw");
    }
  }).detach();  // see RunWithTimeout: a hang fails the test, it does not block it
  // play rank 0, badly
  int fd = -1;
  for (int attempt = 0; attempt < 100; ++attempt) {
    fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(p1));
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      break;
    }
    close(fd);
    fd = -1;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_GE(fd, 0);
  const int bad_rank = 99;
  ASSERT_EQ(send(fd, &bad_rank, sizeof(bad_rank), 0), static_cast<ssize_t>(sizeof(bad_rank)));
  ASSERT_EQ(setup.wait_for(std::chrono::seconds(30)), std::future_status::ready);
  EXPECT_EQ(setup.get(), "threw");
  close(fd);
  // the failed setup closed its listener: nothing accepts connections on the port any more
  const int again = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(p1));
  EXPECT_NE(connect(again, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  close(again);
}

// A rank whose higher-ranked peer never comes up used to run out of connect retries silently and
// keep a NULL linker, which the first collective dereferenced. It is now an error naming the peer.
// DISABLED_ because the hard-coded retry schedule (20 attempts, 0.2 s growing 1.3x) takes about
// 125 s; run it with --gtest_also_run_disabled_tests --gtest_filter='*UnreachableHigherRank*'.
TEST(LinkersSendRecv, DISABLED_UnreachableHigherRankIsAnError) {
  Falcata::Config config;
  const std::vector<int> ports = FreePorts(2);
  const int port = ports[0];
  const int peer_port = ports[1];  // nothing listens there
  config.num_machines = 2;
  config.machines = "127.0.0.1 " + std::to_string(port) + ",127.0.0.1 " + std::to_string(peer_port);
  config.local_listen_port = port;
  config.time_out = 1;
  try {
    Falcata::Linkers linkers(config);
    FAIL() << "the network came up without rank 1";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("Could not connect to rank 1"), std::string::npos) << e.what();
  }
}

// In distributed bin finding a machine can have no features to bin: it joins the Allgather with
// an empty block whose buffer is NULL. Copying that block was memcpy(dst, nullptr, 0), undefined
// behaviour that UBSan stops on. Every machine must get the other blocks, and the empty one.
TEST(NetworkAllgather, EmptyBlockWithNullBuffer) {
  for (const int n : {2, 3, 4}) {  // recursive doubling (2, 4) and Bruck (3)
    SCOPED_TRACE(n);
    const std::vector<int> ports = FreePorts(n);
    std::string machines;
    for (int i = 0; i < n; ++i) {
      machines += (i ? ",127.0.0.1 " : "127.0.0.1 ") + std::to_string(ports[i]);
    }
    // rank r sends r + 1 bytes of value r, except the last rank, which sends nothing from NULL
    std::vector<Falcata::comm_size_t> block_len(n), block_start(n, 0);
    for (int r = 0; r < n; ++r) {
      block_len[r] = r == n - 1 ? 0 : r + 1;
      if (r > 0) block_start[r] = block_start[r - 1] + block_len[r - 1];
    }
    const Falcata::comm_size_t all_size = block_start[n - 1] + block_len[n - 1];
    std::vector<std::future<std::vector<char>>> ranks;
    for (int r = 0; r < n; ++r) {
      ranks.push_back(std::async(std::launch::async, [&, r]() {
        Falcata::Config config;
        config.num_machines = n;
        config.machines = machines;
        config.local_listen_port = ports[r];
        config.time_out = 1;
        Falcata::Network::Init(config);
        std::vector<char> input(block_len[r], static_cast<char>(r));
        std::vector<char> output(all_size, -1);
        Falcata::Network::Allgather(input.empty() ? nullptr : input.data(), block_start.data(), block_len.data(),
                                    output.data(), all_size);
        Falcata::Network::Dispose();
        return output;
      }));
    }
    std::vector<char> expected;
    for (int r = 0; r < n - 1; ++r) expected.insert(expected.end(), r + 1, static_cast<char>(r));
    for (auto& rank : ranks) {
      EXPECT_EQ(rank.get(), expected);
    }
  }
}

TEST(LinkersSendRecv, FreePortsAvoidEphemeralRangeAndBusyPorts) {
  const std::vector<PortRange> ranges = NonEphemeralPortRanges();
  const std::vector<int> ports = FreePorts(4);
  ASSERT_EQ(ports.size(), 4u);
  const std::unordered_set<int> seen(ports.begin(), ports.end());
  EXPECT_EQ(seen.size(), 4u);
  const int min_port = ReadUnprivilegedPortStart();
  for (const int port : ports) {
    EXPECT_GE(port, min_port);
    EXPECT_LE(port, 65535);
    if (!ranges.empty()) {
      const bool outside_ephemeral = std::any_of(ranges.begin(), ranges.end(), [port](const PortRange& r) {
        return port >= r.begin && port <= r.end;
      });
      EXPECT_TRUE(outside_ephemeral) << "port " << port << " is inside ip_local_port_range";
    }
  }
  if (!ranges.empty()) {
    const size_t total = TotalPorts(ranges);
    size_t cursor = 0;
    int busy_port = 0;
    ScopedFds busy;
    busy.fds.push_back(BindFreePort(ranges, total, &cursor, &busy_port));
    // Point a fresh cursor back at busy_port's slot: BindFreePort must skip it.
    size_t retry_cursor = (cursor + total - 1) % total;
    int next_port = 0;
    ScopedFds next;
    next.fds.push_back(BindFreePort(ranges, total, &retry_cursor, &next_port));
    EXPECT_NE(next_port, busy_port);
  }
}

#endif  // defined(__linux__) && defined(USE_SOCKET)
