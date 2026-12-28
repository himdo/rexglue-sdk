#include <bit>
#include <cmath>
#include <limits>
#include <cstdint>
#include <catch2/catch_test_macros.hpp>
#include "graphics/fable2/skinning_normals.h"

using rex::graphics::fable2::skinning::PackNormal;

TEST_CASE("Skinning normals agree around all signed half-unit boundaries") {
  for (int n = -514; n <= 513; ++n) {
    const float h = float(n) + 0.5f;
    for (float x : {std::nextafter(h, h - 1), h, std::nextafter(h, h + 1)}) {
      CHECK(PackNormal(x, -x, x * 0.25f, true) == PackNormal(x, -x, x * 0.25f, false));
    }
  }
  CHECK(PackNormal(-1.5f, 0.5f, 511.9f, true) == (1022u | (1u << 10) | (511u << 20) | (2u << 30)));
}

TEST_CASE("Packing preserves the scalar result for non-finite and independent lanes") {
  const auto inf = std::numeric_limits<float>::infinity();
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  for (float x : {0.0f, -0.0f, inf, -inf, nan, -nan}) {
    CHECK(PackNormal(x, inf, nan, true) == PackNormal(x, inf, nan, false));
  }
  uint32_t bits = 12345;
  auto next = [&]() {
    bits = bits * 1664525u + 1013904223u;
    return std::bit_cast<float>(bits);
  };
  for (int i = 0; i < 8192; ++i) {
    const float x = next(), y = next(), z = next();
    CHECK(PackNormal(x, y, z, true) == PackNormal(x, y, z, false));
  }
}
