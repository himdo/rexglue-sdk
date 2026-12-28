/**
 * @file        tests/unit/graphics/constant_register_copy_test.cpp
 * @brief       Unit tests for copying constant register writes with change detection
 *              (src/graphics/vulkan/constant_register_copy.h)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "graphics/vulkan/constant_register_copy.h"

using rex::graphics::vulkan::CopyAndSwapRegistersReportingChange;

namespace {

// The guest words of values, as they are in the command ring.
std::vector<uint32_t> Guest(const std::vector<uint32_t>& values) {
  std::vector<uint32_t> guest;
  for (uint32_t value : values) {
    guest.push_back(std::byteswap(value));
  }
  return guest;
}

uint32_t Bits(float value) {
  return std::bit_cast<uint32_t>(value);
}

}  // namespace

TEST_CASE("CopyAndSwapRegistersReportingChange stores the host values",
          "[graphics][vulkan][constants]") {
  std::vector<uint32_t> registers = {0, 0, 0};
  const std::vector<uint32_t> guest = Guest({0x3F800000, 0x12345678, 0xFFFFFFFF});

  CHECK(CopyAndSwapRegistersReportingChange(registers.data(), guest.data(), 3));
  CHECK(registers == std::vector<uint32_t>{0x3F800000, 0x12345678, 0xFFFFFFFF});
}

TEST_CASE("CopyAndSwapRegistersReportingChange reports whether a value changed",
          "[graphics][vulkan][constants]") {
  std::vector<uint32_t> registers = {Bits(1.0f), Bits(2.0f), Bits(3.0f), Bits(4.0f)};

  SECTION("a write of the same values is no change") {
    const std::vector<uint32_t> guest = Guest(registers);
    CHECK_FALSE(CopyAndSwapRegistersReportingChange(registers.data(), guest.data(), 4));
  }

  SECTION("one changed value in the middle is a change") {
    const std::vector<uint32_t> guest = Guest({Bits(1.0f), Bits(2.5f), Bits(3.0f), Bits(4.0f)});
    CHECK(CopyAndSwapRegistersReportingChange(registers.data(), guest.data(), 4));
    CHECK(registers[1] == Bits(2.5f));
  }

  SECTION("a changed last value is a change") {
    const std::vector<uint32_t> guest = Guest({Bits(1.0f), Bits(2.0f), Bits(3.0f), Bits(5.0f)});
    CHECK(CopyAndSwapRegistersReportingChange(registers.data(), guest.data(), 4));
  }

  SECTION("only count registers are written and compared") {
    const std::vector<uint32_t> guest = Guest({Bits(1.0f), Bits(2.0f), Bits(9.0f), Bits(9.0f)});
    CHECK_FALSE(CopyAndSwapRegistersReportingChange(registers.data(), guest.data(), 2));
    CHECK(registers[2] == Bits(3.0f));
  }

  SECTION("an empty write is no change") {
    CHECK_FALSE(CopyAndSwapRegistersReportingChange(registers.data(), nullptr, 0));
  }
}

TEST_CASE("CopyAndSwapRegistersReportingChange compares bits, not float values",
          "[graphics][vulkan][constants]") {
  SECTION("+0 and -0 differ") {
    std::vector<uint32_t> registers = {Bits(0.0f)};
    const std::vector<uint32_t> guest = Guest({Bits(-0.0f)});
    CHECK(CopyAndSwapRegistersReportingChange(registers.data(), guest.data(), 1));
    CHECK(registers[0] == 0x80000000);
  }

  SECTION("the same NaN is no change and keeps its payload") {
    std::vector<uint32_t> registers = {0x7FC12345};
    const std::vector<uint32_t> guest = Guest({0x7FC12345});
    CHECK_FALSE(CopyAndSwapRegistersReportingChange(registers.data(), guest.data(), 1));
    CHECK(registers[0] == 0x7FC12345);
  }

  SECTION("NaNs with other payloads differ") {
    std::vector<uint32_t> registers = {0x7FC12345};
    const std::vector<uint32_t> guest = Guest({0x7FC00001});
    CHECK(CopyAndSwapRegistersReportingChange(registers.data(), guest.data(), 1));
  }
}

TEST_CASE("CopyAndSwapRegistersReportingChange reads an unaligned source",
          "[graphics][vulkan][constants]") {
  const std::vector<uint32_t> guest = Guest({0x11223344, 0x55667788});
  alignas(4) unsigned char ring[12] = {};
  std::memcpy(ring + 1, guest.data(), 8);
  std::vector<uint32_t> registers = {0, 0};

  CHECK(CopyAndSwapRegistersReportingChange(registers.data(),
                                            reinterpret_cast<const uint32_t*>(ring + 1), 2));
  CHECK(registers == std::vector<uint32_t>{0x11223344, 0x55667788});
}
