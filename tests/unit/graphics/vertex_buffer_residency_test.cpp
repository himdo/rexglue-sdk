/**
 * @file        tests/unit/graphics/vertex_buffer_residency_test.cpp
 * @brief       Unit tests for the vertex buffer residency bit masks
 *              (src/graphics/vulkan/vertex_buffer_residency.h)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "graphics/vulkan/vertex_buffer_residency.h"

using rex::graphics::vulkan::VertexFetchRangeWordMask;
using rex::graphics::vulkan::VertexFetchSlotsOutOfSync;

namespace {

// What the slot-by-slot loop the mask replaces clears in word.
uint64_t SlotBySlot(uint32_t word, uint32_t first, uint32_t last) {
  uint64_t bits = 0;
  for (uint32_t slot = first; slot <= last; ++slot) {
    if (slot >> 6 == word) {
      bits |= uint64_t(1) << (slot & 63);
    }
  }
  return bits;
}

}  // namespace

TEST_CASE("VertexFetchRangeWordMask covers the range in each word", "[graphics][vulkan]") {
  SECTION("a single slot") {
    CHECK(VertexFetchRangeWordMask(0, 5, 5) == uint64_t(1) << 5);
    CHECK(VertexFetchRangeWordMask(1, 5, 5) == 0);
  }

  SECTION("a range inside one word") {
    CHECK(VertexFetchRangeWordMask(0, 2, 4) == 0b11100);
  }

  SECTION("the whole first word") {
    CHECK(VertexFetchRangeWordMask(0, 0, 63) == UINT64_MAX);
    CHECK(VertexFetchRangeWordMask(1, 0, 63) == 0);
  }

  SECTION("a range across the word boundary") {
    CHECK(VertexFetchRangeWordMask(0, 62, 65) == (uint64_t(3) << 62));
    CHECK(VertexFetchRangeWordMask(1, 62, 65) == 0b11);
  }

  SECTION("the last slot") {
    CHECK(VertexFetchRangeWordMask(1, 95, 95) == uint64_t(1) << 31);
  }
}

TEST_CASE("VertexFetchRangeWordMask matches clearing slot by slot", "[graphics][vulkan]") {
  for (uint32_t first = 0; first < 96; ++first) {
    for (uint32_t last = first; last < 96; ++last) {
      for (uint32_t word = 0; word < 2; ++word) {
        if (VertexFetchRangeWordMask(word, first, last) != SlotBySlot(word, first, last)) {
          FAIL("word " << word << " first " << first << " last " << last);
        }
      }
    }
  }
  SUCCEED();
}

TEST_CASE("VertexFetchSlotsOutOfSync picks the 32 slots of a bitmap word", "[graphics][vulkan]") {
  // Slots 0..63 in word 0, 64..95 in word 1.
  const uint64_t in_sync[2] = {0x0000'00F0'0000'000Full, 0x0000'0000'0000'0003ull};

  SECTION("bitmap word 0 is the low half of word 0") {
    CHECK(VertexFetchSlotsOutOfSync(in_sync, 0, 0b1111) == 0);
    CHECK(VertexFetchSlotsOutOfSync(in_sync, 0, 0b11111) == 0b10000);
  }

  SECTION("bitmap word 1 is the high half of word 0") {
    CHECK(VertexFetchSlotsOutOfSync(in_sync, 1, 0xF0) == 0);
    CHECK(VertexFetchSlotsOutOfSync(in_sync, 1, 0x1F0) == 0x100);
  }

  SECTION("bitmap word 2 is the low half of word 1") {
    CHECK(VertexFetchSlotsOutOfSync(in_sync, 2, 0b11) == 0);
    CHECK(VertexFetchSlotsOutOfSync(in_sync, 2, 0b111) == 0b100);
  }

  SECTION("no used slots need nothing") {
    CHECK(VertexFetchSlotsOutOfSync(in_sync, 0, 0) == 0);
  }
}
