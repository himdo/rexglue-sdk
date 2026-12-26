#include <cstdint>
#include <deque>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "graphics/vulkan/completed_queries.h"

namespace {
struct Pending {
  uint32_t end_address;
  uint32_t host_index;
  uint64_t submission;
};

struct FakeDevice {
  std::deque<Pending> pending;
  std::vector<std::pair<uint32_t, uint32_t>> calls;
  std::vector<std::tuple<uint32_t, bool, uint64_t>> output;
  uint32_t failed_slot = UINT32_MAX;
  void drain(uint64_t fence) {
    rex::graphics::vulkan::DrainCompletedQueries(
        pending, fence,
        [this](uint32_t first, uint32_t count, uint64_t* values) {
          calls.emplace_back(first, count);
          if (failed_slot >= first && failed_slot - first < count) {
            values[0] = 123;
            return false;
          }
          for (uint32_t i = 0; i < count; ++i) {
            values[i] = uint64_t(first + i) << 34;
          }
          return true;
        },
        [this](uint32_t address, bool valid, uint64_t samples) {
          output.emplace_back(address, valid, valid ? samples : 0);
        });
  }
};
}  // namespace

TEST_CASE("Occlusion reads stop at gaps, repeats and incomplete fences", "[completed_queries]") {
  FakeDevice device;
  device.pending = {{10, 0, 5}, {11, 1, 5}, {12, 4, 5}, {13, 4, 5}, {14, 5, 6}, {15, 6, 9}};
  device.drain(4);
  REQUIRE(device.calls.empty());
  device.drain(6);
  REQUIRE(device.calls == decltype(device.calls){{0, 2}, {4, 1}, {4, 1}, {5, 1}});
  REQUIRE(device.pending.size() == 1);
  REQUIRE(device.output.size() == 5);
  CHECK(std::get<2>(device.output.front()) == 0);
  CHECK(std::get<2>(device.output.back()) == (uint64_t(5) << 34));
  device.drain(9);
  CHECK(device.pending.empty());
  CHECK(std::get<0>(device.output.back()) == 15);
}

TEST_CASE("A failed batch cannot hide successful neighbors", "[completed_queries]") {
  FakeDevice device;
  device.failed_slot = 8;
  device.pending = {{3, 7, 1}, {1, 8, 1}, {2, 9, 1}};
  device.drain(1);
  REQUIRE(device.calls == decltype(device.calls){{7, 3}, {7, 1}, {8, 1}, {9, 1}});
  REQUIRE(device.output == decltype(device.output){{3, true, uint64_t(7) << 34},
                                                   {1, false, 0},
                                                   {2, true, uint64_t(9) << 34}});
  device.pending.push_back({1, 8, 1});
  device.drain(1);
  CHECK(device.calls.size() == 5);
  CHECK_FALSE(std::get<1>(device.output.back()));
}

TEST_CASE("Bounded batches handle pool reuse and empty queues", "[completed_queries]") {
  FakeDevice device;
  device.drain(0);
  CHECK(device.calls.empty());
  for (uint32_t i = 0; i < 131; ++i) {
    device.pending.push_back({i, 1024 + i, 8});
  }
  device.pending.push_back({131, 0, 8});
  device.drain(8);
  REQUIRE(device.calls == decltype(device.calls){{1024, 64}, {1088, 64}, {1152, 3}, {0, 1}});
  REQUIRE(device.output.size() == 132);
  for (uint32_t i = 0; i < 132; ++i) {
    CHECK(std::get<0>(device.output[i]) == i);
  }
}

TEST_CASE("A guest query completes once across pass and fence boundaries", "[completed_queries]") {
  using rex::graphics::vulkan::SegmentedOcclusion;
  for (uint32_t cut = 0; cut <= 3; ++cut) {
    SegmentedOcclusion q;
    size_t reports = 0;
    auto receive = [&](auto value) {
      if (!value)
        return;
      CHECK(value->available);
      CHECK(value->address == 0x1040);
      CHECK(value->samples == 5);
      ++reports;
    };
    for (uint32_t i = 0; i < 3; ++i)
      q.Issue();
    for (uint32_t i = 0; i < cut; ++i)
      receive(q.Complete(true, i ? 2 : 1));
    CHECK(reports == 0);
    receive(q.Finish(0x1040));
    for (uint32_t i = cut; i < 3; ++i)
      receive(q.Complete(true, i ? 2 : 1));
    CHECK(reports == 1);
    CHECK_FALSE(q.Finish(0x1040));
    CHECK_FALSE(q.Complete(true, 99));
  }
}

TEST_CASE("Hidden, failed and abandoned segments remain distinct", "[completed_queries]") {
  using rex::graphics::vulkan::SegmentedOcclusion;
  SegmentedOcclusion hidden, failed, abandoned, large;
  for (auto* q : {&hidden, &failed, &abandoned, &large}) {
    q->Issue();
    CHECK_FALSE(q->Complete(true, 0));
    q->Issue();
  }
  CHECK_FALSE(hidden.Finish(0));
  auto zero = hidden.Complete(true, 0);
  REQUIRE(zero);
  CHECK(zero->available);
  CHECK(zero->samples == 0);
  CHECK_FALSE(failed.Complete(false, 32));
  auto unavailable = failed.Finish(4);
  REQUIRE(unavailable);
  CHECK_FALSE(unavailable->available);
  CHECK_FALSE(abandoned.Complete(true, 2));
  large.Issue();
  CHECK_FALSE(large.Complete(true, UINT64_MAX - 5));
  CHECK_FALSE(large.Complete(true, 42));
  auto saturated = large.Finish(8);
  REQUIRE(saturated);
  CHECK(saturated->samples == UINT64_MAX);
}
