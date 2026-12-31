// Released under the BSD 3-Clause License. See LICENSE in the SDK root.
#include <array>
#include <cmath>

#include <catch2/catch_test_macros.hpp>
#include <rex/audio/stereo_boost.h>

namespace rex::audio {

TEST_CASE("Stereo boost preserves defaults and raises quiet signals", "[audio]") {
  std::array<float, 6> data{0.25f, -0.125f, 0.0f, 0.0f, -1.0f, 0.9f};
  const auto original = data;
  BoostStereo(data.data(), 3, 100);
  CHECK(data == original);
  BoostStereo(data.data(), 3, 160);
  CHECK(data[0] == 0.4f);
  CHECK(data[1] == -0.2f);
  CHECK(data[2] == 0.0f);
  CHECK(data[3] == 0.0f);
  CHECK(data[4] > -1.0f);
  CHECK(data[4] < -0.9f);
  CHECK(std::abs(data[5] + 0.9f * data[4]) < 0.000001f);
}

TEST_CASE("Stereo peaks stay bounded and ordered with stable balance", "[audio]") {
  float previous = 0;
  for (int i = 1; i <= 1000; ++i) {
    float pair[]{-i / 2000.0f, i / 1000.0f};
    BoostStereo(pair, 1, 200);
    REQUIRE(pair[1] > previous);
    REQUIRE(pair[1] < 1.0f);
    REQUIRE(pair[0] == -pair[1] * 0.5f);
    previous = pair[1];
  }
}

}  // namespace rex::audio
