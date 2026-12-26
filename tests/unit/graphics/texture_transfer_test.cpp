#include <array>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "graphics/vulkan/texture_transfer.h"

namespace transfer = rex::graphics::vulkan::texture_transfer;

TEST_CASE("Texture uploads and resolves order overlapping mip writes", "[texture_transfer]") {
  uint32_t pending = 0;
  CHECK(transfer::RecordWrite(pending, false, 0, 0));
  CHECK_FALSE(transfer::RecordWrite(pending, true, 1, 3));
  CHECK_FALSE(transfer::RecordWrite(pending, true, 4, 4));
  CHECK(transfer::RecordWrite(pending, true, 2, 2));
  CHECK(pending == (1u << 2));
  CHECK_FALSE(transfer::RecordWrite(pending, true, 4, 4));
  CHECK(transfer::RecordWrite(pending, true, 3, 5));
  CHECK(transfer::RecordWrite(pending, false, 1, 1));
  CHECK(pending == 2);
}

TEST_CASE("Texture transfer barriers agree with per-level history", "[texture_transfer]") {
  // A full-image barrier orders every outstanding write, even if a single
  // level caused the hazard. Include read-to-transfer transitions.
  std::array<bool, 16> busy{};
  uint32_t pending = 0;
  for (uint32_t k = 0; k < 4096; ++k) {
    const uint32_t first = (k * 7) % busy.size();
    const uint32_t last = first + (k / 16) % (busy.size() - first);
    const bool continuing = k % 17 != 0;
    bool expected = !continuing;
    for (uint32_t i = first; i <= last; ++i) {
      expected |= busy[i];
    }
    if (expected) {
      busy.fill(false);
    }
    for (uint32_t i = first; i <= last; ++i) {
      busy[i] = true;
    }
    REQUIRE(transfer::RecordWrite(pending, continuing, first, last) == expected);
    uint32_t expected_mask = 0;
    for (uint32_t i = 0; i < busy.size(); ++i) {
      expected_mask |= uint32_t(busy[i]) << i;
    }
    REQUIRE(pending == expected_mask);
  }
}

TEST_CASE("A physical resolve averages exactly the requested guest samples", "[texture_transfer]") {
  using rex::graphics::xenos::CopySampleSelect;
  using rex::graphics::xenos::MsaaSamples;
  for (bool native : {false, true}) {
    for (auto count : {MsaaSamples::k1X, MsaaSamples::k2X, MsaaSamples::k4X}) {
      for (auto select :
           {CopySampleSelect::k0, CopySampleSelect::k1, CopySampleSelect::k2, CopySampleSelect::k3,
            CopySampleSelect::k01, CopySampleSelect::k23, CopySampleSelect::k0123}) {
        // Only samples 0 and 3 of a 4x surface contain guest data in 2x
        // emulation. A full fixed-function average would include two holes.
        unsigned physical_count = count == MsaaSamples::k2X && !native ? 4 : 1u << uint32_t(count);
        unsigned selected = select == CopySampleSelect::k0123 ? 4
                            : select == CopySampleSelect::k01 ? 2
                                                              : 1;
        CHECK(transfer::CanAverageSamples(count, select, native) ==
              (selected > 1 && selected == physical_count && selected == (1u << uint32_t(count))));
      }
    }
  }
}
