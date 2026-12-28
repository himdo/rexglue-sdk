/**
 * @file        tests/unit/graphics/index_buffer_binding_test.cpp
 * @brief       Unit tests for reusing the guest memory index buffer binding
 *              (src/graphics/vulkan/index_buffer_binding.h)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "graphics/vulkan/index_buffer_binding.h"

using rex::graphics::vulkan::IndexBufferBindingState;
using rex::graphics::vulkan::IndexBufferBindPlan;
using rex::graphics::vulkan::PlanIndexBufferBind;

namespace {

// Stands in for VkBuffer: 0 is the null handle.
using Buffer = uint64_t;
using State = IndexBufferBindingState<Buffer>;

constexpr Buffer kSharedMemory = 0x10;
constexpr Buffer kConverted = 0x20;
constexpr uint64_t kSharedMemorySize = uint64_t(1) << 29;

// A draw of 300 indices from guest memory.
IndexBufferBindPlan GuestDraw(State& state, uint32_t index_size, uint64_t address,
                              bool reuse = true) {
  return PlanIndexBufferBind(state, reuse, true, kSharedMemory, index_size, address, 300,
                             kSharedMemorySize);
}

}  // namespace

TEST_CASE("PlanIndexBufferBind binds guest memory once", "[graphics][vulkan][index_buffer]") {
  State state;

  SECTION("the first draw binds at offset 0 and starts at its address") {
    const IndexBufferBindPlan plan = GuestDraw(state, 2, 0x1000);
    CHECK(plan.bind);
    CHECK(plan.offset == 0);
    CHECK(plan.first_index == 0x800);
  }

  SECTION("a later draw with the same index size doesn't bind") {
    GuestDraw(state, 2, 0x1000);
    const IndexBufferBindPlan plan = GuestDraw(state, 2, 0x8000);
    CHECK_FALSE(plan.bind);
    CHECK(plan.first_index == 0x4000);
  }

  SECTION("32-bit indices count four bytes per index") {
    const IndexBufferBindPlan plan = GuestDraw(state, 4, 0x1000);
    CHECK(plan.first_index == 0x400);
  }

  SECTION("a change of index size binds again") {
    GuestDraw(state, 2, 0x1000);
    const IndexBufferBindPlan plan = GuestDraw(state, 4, 0x1000);
    CHECK(plan.bind);
    CHECK(plan.offset == 0);
  }

  SECTION("a reset state (a new command buffer) binds again") {
    GuestDraw(state, 2, 0x1000);
    state = {};
    CHECK(GuestDraw(state, 2, 0x1000).bind);
  }
}

TEST_CASE("PlanIndexBufferBind keeps the own binding where it can't share",
          "[graphics][vulkan][index_buffer]") {
  State state;
  GuestDraw(state, 2, 0x1000);

  SECTION("with reuse off") {
    const IndexBufferBindPlan plan = GuestDraw(state, 2, 0x2000, false);
    CHECK(plan.bind);
    CHECK(plan.offset == 0x2000);
    CHECK(plan.first_index == 0);
  }

  SECTION("for a converted or scratch buffer, which also ends the shared binding") {
    const IndexBufferBindPlan plan =
        PlanIndexBufferBind(state, true, false, kConverted, 2, 0x40, 300, kSharedMemorySize);
    CHECK(plan.bind);
    CHECK(plan.offset == 0x40);
    CHECK(plan.first_index == 0);
    CHECK(GuestDraw(state, 2, 0x1000).bind);
  }

  SECTION("for an address that isn't a multiple of the index size") {
    const IndexBufferBindPlan plan = GuestDraw(state, 4, 0x1002);
    CHECK(plan.bind);
    CHECK(plan.offset == 0x1002);
    CHECK(plan.first_index == 0);
  }

  SECTION("for indices past the end of the buffer") {
    const IndexBufferBindPlan plan = PlanIndexBufferBind(
        state, true, true, kSharedMemory, 2, kSharedMemorySize - 256, 300, kSharedMemorySize);
    CHECK(plan.bind);
    CHECK(plan.offset == kSharedMemorySize - 256);
    CHECK(plan.first_index == 0);
  }

  SECTION("for a draw without indices") {
    const IndexBufferBindPlan plan =
        PlanIndexBufferBind(state, true, true, kSharedMemory, 2, 0x1000, 0, kSharedMemorySize);
    CHECK(plan.bind);
    CHECK(plan.offset == 0x1000);
  }

  SECTION("for an unknown index size") {
    const IndexBufferBindPlan plan =
        PlanIndexBufferBind(state, true, true, kSharedMemory, 1, 0x1000, 300, kSharedMemorySize);
    CHECK(plan.bind);
    CHECK(plan.offset == 0x1000);
  }
}

TEST_CASE("PlanIndexBufferBind keeps firstIndex in 32 bits", "[graphics][vulkan][index_buffer]") {
  State state;
  // A buffer bigger than guest memory, so the element index is what overflows.
  const uint64_t huge = uint64_t(1) << 40;
  const uint64_t address = uint64_t(UINT32_MAX) * 2;

  const IndexBufferBindPlan plan =
      PlanIndexBufferBind(state, true, true, kSharedMemory, 2, address, 300, huge);
  CHECK(plan.bind);
  CHECK(plan.offset == address);
  CHECK(plan.first_index == 0);
}
