/**
 * @file        tests/unit/graphics/edram_dump_dispatch_test.cpp
 * @brief       Unit tests for joining EDRAM dump dispatches
 *              (src/graphics/vulkan/edram_dump_dispatch.h)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <cstdint>
#include <set>

#include <catch2/catch_test_macros.hpp>

#include "graphics/vulkan/edram_dump_dispatch.h"

using rex::graphics::vulkan::JoinEdramDumpDispatches;

namespace {

// The fields of RenderTargetCache::ResolveCopyDumpRectangle::Dispatch.
struct Dispatch {
  uint32_t offset;
  uint32_t width_tiles;
  uint32_t height_tiles;
};

constexpr uint32_t kPitch = 16;
constexpr uint32_t kGroupsXPerTile = 10;
constexpr uint32_t kTileCount = 2048;

// The tile indices (y * pitch + x from the first tile) a set of dispatches
// touches, as the dump shader computes them.
std::multiset<uint32_t> Tiles(const Dispatch* dispatches, uint32_t count, uint32_t pitch) {
  std::multiset<uint32_t> tiles;
  for (uint32_t i = 0; i < count; ++i) {
    for (uint32_t y = 0; y < dispatches[i].height_tiles; ++y) {
      for (uint32_t x = 0; x < dispatches[i].width_tiles; ++x) {
        tiles.insert(dispatches[i].offset + y * pitch + x);
      }
    }
  }
  return tiles;
}

}  // namespace

TEST_CASE("JoinEdramDumpDispatches joins full rows into one row", "[graphics][vulkan][edram]") {
  SECTION("a partial first row, full rows and a partial last row") {
    // Rows 2 to 6 of pitch 16, starting at tile 5 of row 2, ending before 7.
    Dispatch dispatches[] = {
        {2 * kPitch + 5, kPitch - 5, 1}, {3 * kPitch, kPitch, 3}, {6 * kPitch, 7, 1}};
    const auto tiles_before = Tiles(dispatches, 3, kPitch);

    REQUIRE(JoinEdramDumpDispatches(dispatches, 3, kPitch, kGroupsXPerTile, kTileCount) == 1);
    CHECK(dispatches[0].offset == 2 * kPitch + 5);
    CHECK(dispatches[0].width_tiles == (kPitch - 5) + 3 * kPitch + 7);
    CHECK(dispatches[0].height_tiles == 1);
    CHECK(Tiles(dispatches, 1, kPitch) == tiles_before);
  }

  SECTION("a partial first row and a partial last row") {
    Dispatch dispatches[] = {{kPitch + 10, kPitch - 10, 1}, {2 * kPitch, 4, 1}};
    const auto tiles_before = Tiles(dispatches, 2, kPitch);

    REQUIRE(JoinEdramDumpDispatches(dispatches, 2, kPitch, kGroupsXPerTile, kTileCount) == 1);
    CHECK(Tiles(dispatches, 1, kPitch) == tiles_before);
  }
}

TEST_CASE("JoinEdramDumpDispatches leaves what it can't join", "[graphics][vulkan][edram]") {
  SECTION("a single dispatch") {
    Dispatch dispatches[] = {{0, kPitch, 4}};
    CHECK(JoinEdramDumpDispatches(dispatches, 1, kPitch, kGroupsXPerTile, kTileCount) == 1);
    CHECK(dispatches[0].height_tiles == 4);
  }

  SECTION("rows shorter than the pitch, with gaps between them") {
    // Row length used 10 of pitch 16.
    Dispatch dispatches[] = {{kPitch + 3, 7, 1}, {2 * kPitch, 10, 2}, {4 * kPitch, 5, 1}};
    CHECK(JoinEdramDumpDispatches(dispatches, 3, kPitch, kGroupsXPerTile, kTileCount) == 3);
    CHECK(dispatches[0].width_tiles == 7);
    CHECK(dispatches[1].height_tiles == 2);
  }

  SECTION("several rows narrower than the pitch, even if the tile counts add up") {
    // Rows of 10 of pitch 16: tiles 0-9 and 16-25, then 20 tiles further.
    Dispatch dispatches[] = {{0, 10, 2}, {20, 4, 1}};
    CHECK(JoinEdramDumpDispatches(dispatches, 2, kPitch, kGroupsXPerTile, kTileCount) == 2);
    CHECK(dispatches[0].height_tiles == 2);
  }

  SECTION("a dispatch that doesn't start where the previous one ends") {
    Dispatch dispatches[] = {{kPitch + 10, kPitch - 10, 1}, {3 * kPitch, 4, 1}};
    CHECK(JoinEdramDumpDispatches(dispatches, 2, kPitch, kGroupsXPerTile, kTileCount) == 2);
  }

  SECTION("a run past the end of the EDRAM") {
    Dispatch dispatches[] = {{kTileCount - 4, 4, 1}, {kTileCount, 4, 1}};
    CHECK(JoinEdramDumpDispatches(dispatches, 2, kPitch, kGroupsXPerTile, kTileCount) == 2);
  }

  SECTION("more groups along X than one dispatch may have") {
    Dispatch dispatches[] = {{8, 8, 1}, {kPitch, kPitch, 2}};
    CHECK(JoinEdramDumpDispatches(dispatches, 2, kPitch, kGroupsXPerTile, kTileCount, 399) == 2);
    CHECK(JoinEdramDumpDispatches(dispatches, 2, kPitch, kGroupsXPerTile, kTileCount, 400) == 1);
  }

  SECTION("an empty dispatch") {
    Dispatch dispatches[] = {{8, 0, 1}, {kPitch, kPitch, 2}};
    CHECK(JoinEdramDumpDispatches(dispatches, 2, kPitch, kGroupsXPerTile, kTileCount) == 2);
  }

  SECTION("a zero pitch or group count") {
    Dispatch dispatches[] = {{8, 8, 1}, {kPitch, kPitch, 2}};
    CHECK(JoinEdramDumpDispatches(dispatches, 2, 0, kGroupsXPerTile, kTileCount) == 2);
    CHECK(JoinEdramDumpDispatches(dispatches, 2, kPitch, 0, kTileCount) == 2);
  }
}
