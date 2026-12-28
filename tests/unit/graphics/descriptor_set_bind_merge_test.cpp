/**
 * @file        tests/unit/graphics/descriptor_set_bind_merge_test.cpp
 * @brief       Unit tests for joining a draw's descriptor set binds
 *              (src/graphics/vulkan/descriptor_set_bind_merge.h)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "graphics/vulkan/descriptor_set_bind_merge.h"

using rex::graphics::vulkan::MergedDescriptorSetBind;
using rex::graphics::vulkan::PlanMergedDescriptorSetBind;

namespace {

// Stands in for VkDescriptorSet: 0 is the null handle.
using Set = uint64_t;

constexpr Set kSharedMemory = 0x10;
constexpr Set kConstants = 0x11;
constexpr Set kVertexTextures = 0x12;
constexpr Set kPixelTextures = 0x13;
constexpr Set kEmpty = 0x20;

constexpr uint32_t kAllSets = 0b1111;
constexpr uint32_t kNoVertexTextures = 0b1011;

}  // namespace

TEST_CASE("PlanMergedDescriptorSetBind", "[graphics][vulkan][descriptor_sets]") {
  const Set sets[4] = {kSharedMemory, kConstants, kVertexTextures, kPixelTextures};
  Set merged[4] = {};
  MergedDescriptorSetBind plan;

  SECTION("joins constants and pixel textures across a bound vertex texture set") {
    REQUIRE(
        PlanMergedDescriptorSetBind(kAllSets, 0b1010, kAllSets, false, sets, kEmpty, merged, plan));
    CHECK(plan.first_set == 1);
    CHECK(plan.set_count == 3);
    CHECK(merged[1] == kConstants);
    CHECK(merged[2] == kVertexTextures);
    CHECK(merged[3] == kPixelTextures);
  }

  SECTION("starts at set 0 when shared memory needs binding too") {
    REQUIRE(
        PlanMergedDescriptorSetBind(kAllSets, 0b1011, kAllSets, false, sets, kEmpty, merged, plan));
    CHECK(plan.first_set == 0);
    CHECK(plan.set_count == 4);
    CHECK(merged[0] == kSharedMemory);
  }

  SECTION("puts the empty set in place of absent vertex textures") {
    // The handle in sets[2] may be stale: it must not be read.
    const Set stale_sets[4] = {kSharedMemory, kConstants, 0xBAD, kPixelTextures};
    REQUIRE(PlanMergedDescriptorSetBind(kNoVertexTextures, 0b1010, kNoVertexTextures, true,
                                        stale_sets, kEmpty, merged, plan));
    CHECK(merged[2] == kEmpty);
  }

  SECTION("does not merge without an empty set when the vertex shader has no textures") {
    CHECK_FALSE(PlanMergedDescriptorSetBind(kNoVertexTextures, 0b1010, kNoVertexTextures, true,
                                            sets, Set{}, merged, plan));
  }

  SECTION("leaves other bind shapes to the per-run loop") {
    for (uint32_t pending :
         {0b0000u, 0b0001u, 0b0010u, 0b1000u, 0b0011u, 0b0110u, 0b1100u, 0b1110u, 0b1111u}) {
      CHECK_FALSE(PlanMergedDescriptorSetBind(kAllSets, pending, kAllSets, false, sets, kEmpty,
                                              merged, plan));
    }
  }

  SECTION("does not merge when the layout uses other sets than expected") {
    // No pixel textures.
    CHECK_FALSE(
        PlanMergedDescriptorSetBind(0b0111, 0b1010, kAllSets, false, sets, kEmpty, merged, plan));
    // The vertex texture set is said to be empty, but the layout uses set 2.
    CHECK_FALSE(
        PlanMergedDescriptorSetBind(kAllSets, 0b1010, kAllSets, true, sets, kEmpty, merged, plan));
  }

  SECTION("does not merge when a set it would bind is out of date") {
    CHECK_FALSE(
        PlanMergedDescriptorSetBind(kAllSets, 0b1010, 0b1011, false, sets, kEmpty, merged, plan));
    CHECK_FALSE(
        PlanMergedDescriptorSetBind(kAllSets, 0b1010, 0b1101, false, sets, kEmpty, merged, plan));
  }

  SECTION("does not merge a null handle") {
    const Set null_pixel[4] = {kSharedMemory, kConstants, kVertexTextures, Set{}};
    CHECK_FALSE(PlanMergedDescriptorSetBind(kAllSets, 0b1010, kAllSets, false, null_pixel, kEmpty,
                                            merged, plan));
    const Set null_shared[4] = {Set{}, kConstants, kVertexTextures, kPixelTextures};
    CHECK_FALSE(PlanMergedDescriptorSetBind(kAllSets, 0b1011, kAllSets, false, null_shared, kEmpty,
                                            merged, plan));
    // Set 0 isn't bound in this shape, so its handle doesn't matter.
    CHECK(PlanMergedDescriptorSetBind(kAllSets, 0b1010, kAllSets, false, null_shared, kEmpty,
                                      merged, plan));
  }
}
