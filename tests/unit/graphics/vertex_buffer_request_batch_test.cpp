/**
 * @file        tests/unit/graphics/vertex_buffer_request_batch_test.cpp
 * @brief       Unit tests for requesting a draw's vertex buffers together
 *              (src/graphics/vulkan/vertex_buffer_request_batch.h)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "graphics/vulkan/vertex_buffer_request_batch.h"

using rex::graphics::vulkan::VertexBufferRequestBatch;

namespace {

using Ranges = std::vector<std::pair<uint32_t, uint32_t>>;
using Published = std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>;

// Records the requests and the slots published, and answers every request
// with succeed.
struct Recorder {
  bool succeed = true;
  std::vector<Ranges> requests;
  Published published;

  bool Flush(VertexBufferRequestBatch& batch) {
    return batch.Flush(
        [&](const std::pair<uint32_t, uint32_t>* ranges, uint32_t count) {
          requests.emplace_back(ranges, ranges + count);
          return succeed;
        },
        [&](uint32_t slot, uint32_t address, uint32_t size) {
          published.emplace_back(slot, address, size);
        });
  }
};

}  // namespace

TEST_CASE("VertexBufferRequestBatch without batching requests each buffer by itself",
          "[graphics][vulkan][vertex_buffers]") {
  VertexBufferRequestBatch batch(false);
  Recorder recorder;

  CHECK(batch.Add(3, 0x100, 0x40));
  CHECK(recorder.Flush(batch));
  CHECK(batch.Add(7, 0x400, 0x10));
  CHECK(recorder.Flush(batch));

  CHECK(recorder.requests == std::vector<Ranges>{{{0x400, 0x100}}, {{0x1000, 0x40}}});
  CHECK(recorder.published == Published{{3, 0x100, 0x40}, {7, 0x400, 0x10}});
}

TEST_CASE("VertexBufferRequestBatch requests a draw's buffers with one call",
          "[graphics][vulkan][vertex_buffers]") {
  VertexBufferRequestBatch batch(true);
  Recorder recorder;

  SECTION("buffers are only requested on Flush, as byte ranges") {
    CHECK_FALSE(batch.Add(3, 0x100, 0x40));
    CHECK_FALSE(batch.Add(7, 0x400, 0x10));
    CHECK(recorder.requests.empty());
    CHECK(recorder.published.empty());

    CHECK(recorder.Flush(batch));
    CHECK(recorder.requests == std::vector<Ranges>{{{0x400, 0x100}, {0x1000, 0x40}}});
    CHECK(recorder.published == Published{{3, 0x100, 0x40}, {7, 0x400, 0x10}});
    CHECK(batch.count() == 0);
  }

  SECTION("a full batch asks for a flush") {
    for (uint32_t slot = 0; slot + 1 < VertexBufferRequestBatch::kMaxRanges; ++slot) {
      CHECK_FALSE(batch.Add(slot, 0x100 * (slot + 1), 0x10));
    }
    CHECK(batch.Add(40, 0x9000, 0x10));
    CHECK(recorder.Flush(batch));
    REQUIRE(recorder.requests.size() == 1);
    CHECK(recorder.requests[0].size() == VertexBufferRequestBatch::kMaxRanges);
  }

  SECTION("an empty batch requests nothing") {
    CHECK(recorder.Flush(batch));
    CHECK(recorder.requests.empty());
  }

  SECTION("the first range is the first buffer added") {
    batch.Add(5, 0x200, 0x8);
    batch.Add(6, 0x300, 0x8);
    CHECK(batch.first_range() == std::pair<uint32_t, uint32_t>(0x800, 0x20));
  }
}

TEST_CASE("VertexBufferRequestBatch publishes nothing when the request fails",
          "[graphics][vulkan][vertex_buffers]") {
  VertexBufferRequestBatch batch(true);
  Recorder recorder;
  recorder.succeed = false;
  batch.Add(3, 0x100, 0x40);
  batch.Add(7, 0x400, 0x10);

  CHECK_FALSE(recorder.Flush(batch));
  CHECK(recorder.published.empty());
  // Emptied: the next draw starts a new batch.
  CHECK(batch.count() == 0);
}

TEST_CASE("VertexBufferRequestBatch keeps the largest guest addresses and sizes",
          "[graphics][vulkan][vertex_buffers]") {
  // The fetch constant has 30 bits of address and 24 bits of size in dwords.
  VertexBufferRequestBatch batch(true);
  Recorder recorder;
  batch.Add(0, 0x3FFFFFFF, 0xFFFFFF);

  CHECK(recorder.Flush(batch));
  CHECK(recorder.requests == std::vector<Ranges>{{{0xFFFFFFFC, 0x3FFFFFC}}});
  CHECK(recorder.published == Published{{0, 0x3FFFFFFF, 0xFFFFFF}});
}
