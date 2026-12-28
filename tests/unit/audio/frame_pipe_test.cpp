/**
 * @file        tests/unit/audio/frame_pipe_test.cpp
 * @brief       Unit tests for the SDL audio driver's frame pipe and gap ramp
 *              (rex/audio/sdl/frame_pipe.h, rex/audio/sdl/gap_ramp.h)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <array>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <rex/audio/sdl/frame_pipe.h>
#include <rex/audio/sdl/gap_ramp.h>

using rex::audio::sdl::FramePipe;
using rex::audio::sdl::GapRamp;

namespace {

constexpr uint32_t kFrameFloats = FramePipe::kChannelSamples * FramePipe::kChannels;

// A frame whose every sample is `tag`, so a test can tell frames apart.
FramePipe::Frame MakeFrame(float tag) {
  FramePipe::Frame frame;
  frame.fill(tag);
  return frame;
}

}  // namespace

TEST_CASE("FramePipe hands frames back in the order they were pushed", "[audio][frame_pipe]") {
  auto pipe = std::make_unique<FramePipe>();
  REQUIRE(pipe->Front() == nullptr);

  for (int i = 0; i < 3; ++i) {
    const auto frame = MakeFrame(static_cast<float>(i));
    REQUIRE(pipe->Push(frame.data()));
  }
  REQUIRE(pipe->Depth() == 3);

  for (int i = 0; i < 3; ++i) {
    const float* front = pipe->Front();
    REQUIRE(front != nullptr);
    CHECK(front[0] == static_cast<float>(i));
    CHECK(front[kFrameFloats - 1] == static_cast<float>(i));
    pipe->Pop();
  }
  CHECK(pipe->Front() == nullptr);
  CHECK(pipe->Depth() == 0);
}

TEST_CASE("FramePipe refuses a push when every slot is queued", "[audio][frame_pipe]") {
  auto pipe = std::make_unique<FramePipe>();
  const auto frame = MakeFrame(1.0f);
  for (uint32_t i = 0; i < FramePipe::kCapacity; ++i) {
    REQUIRE(pipe->Push(frame.data()));
  }
  CHECK_FALSE(pipe->Push(frame.data()));
  CHECK(pipe->Depth() == FramePipe::kCapacity);

  pipe->Pop();
  CHECK(pipe->Push(frame.data()));
}

TEST_CASE("FramePipe keeps its order across the index wrap", "[audio][frame_pipe]") {
  auto pipe = std::make_unique<FramePipe>();
  // Several trips round the ring, two frames in flight at a time.
  for (uint32_t i = 0; i < FramePipe::kCapacity * 3; ++i) {
    const auto frame = MakeFrame(static_cast<float>(i));
    REQUIRE(pipe->Push(frame.data()));
    if (i > 0) {
      REQUIRE(pipe->Front()[0] == static_cast<float>(i - 1));
      pipe->Pop();
    }
  }
}

TEST_CASE("FramePipe passes every frame intact from one thread to another",
          "[audio][frame_pipe]") {
  auto pipe = std::make_unique<FramePipe>();
  constexpr uint32_t kFrames = 20000;

  std::thread producer([&] {
    for (uint32_t i = 0; i < kFrames;) {
      const auto frame = MakeFrame(static_cast<float>(i));
      if (pipe->Push(frame.data())) {
        ++i;
      } else {
        std::this_thread::yield();
      }
    }
  });

  uint32_t received = 0;
  uint32_t torn = 0;
  uint32_t out_of_order = 0;
  while (received < kFrames) {
    const float* front = pipe->Front();
    if (!front) {
      std::this_thread::yield();
      continue;
    }
    const float expected = static_cast<float>(received);
    if (front[0] != expected) {
      ++out_of_order;
    }
    for (uint32_t s = 0; s < kFrameFloats; ++s) {
      if (front[s] != front[0]) {
        ++torn;
        break;
      }
    }
    pipe->Pop();
    ++received;
  }
  producer.join();

  CHECK(out_of_order == 0);
  CHECK(torn == 0);
  CHECK(pipe->Front() == nullptr);
}

TEST_CASE("GapRamp leaves uninterrupted audio unchanged", "[audio][gap_ramp]") {
  GapRamp ramp;
  constexpr unsigned kChannels = 2;
  std::vector<float> data(FramePipe::kChannelSamples * kChannels);
  for (int pass = 0; pass < 3; ++pass) {
    for (size_t i = 0; i < data.size(); ++i) {
      data[i] = 0.5f + 0.001f * static_cast<float>(i % 97) - 0.1f * pass;
    }
    const auto before = data;
    ramp.Output(data.data(), FramePipe::kChannelSamples, kChannels, false);
    CHECK(data == before);
  }
  CHECK(ramp.playing());
}

TEST_CASE("GapRamp fades out to silence over 1 ms when frames stop", "[audio][gap_ramp]") {
  GapRamp ramp;
  constexpr unsigned kChannels = 2;
  std::vector<float> data(FramePipe::kChannelSamples * kChannels, 0.8f);
  ramp.Output(data.data(), FramePipe::kChannelSamples, kChannels, false);

  std::vector<float> gap(100 * kChannels, -1.0f);
  CHECK(ramp.Missing(gap.data(), 100, kChannels, false));
  CHECK_FALSE(ramp.playing());
  // Falling, never above the last real sample, and silent once the fade ends.
  CHECK(gap[0] < 0.8f);
  CHECK(gap[0] > 0.7f);
  for (unsigned i = 1; i < GapRamp::kFadeSamples; ++i) {
    CHECK(gap[i * kChannels] <= gap[(i - 1) * kChannels]);
  }
  for (unsigned i = GapRamp::kFadeSamples - 1; i < 100; ++i) {
    CHECK(gap[i * kChannels] == 0.0f);
    CHECK(gap[i * kChannels + 1] == 0.0f);
  }

  // Only the first gap call after audio counts as the start of an underrun.
  CHECK_FALSE(ramp.Missing(gap.data(), 100, kChannels, false));
}

TEST_CASE("GapRamp carries the fade across short gap callbacks", "[audio][gap_ramp]") {
  GapRamp ramp;
  constexpr unsigned kChannels = 1;
  std::vector<float> data(FramePipe::kChannelSamples, 1.0f);
  ramp.Output(data.data(), FramePipe::kChannelSamples, kChannels, false);

  std::vector<float> fade;
  for (int call = 0; call < 6; ++call) {
    std::array<float, 10> part{};
    ramp.Missing(part.data(), 10, kChannels, false);
    fade.insert(fade.end(), part.begin(), part.end());
  }
  for (size_t i = 1; i < fade.size(); ++i) {
    CHECK(fade[i] <= fade[i - 1]);
  }
  CHECK(fade[GapRamp::kFadeSamples - 2] > 0.0f);
  CHECK(fade[GapRamp::kFadeSamples - 1] == 0.0f);
}

TEST_CASE("GapRamp fades the next frame in from the last output after a gap",
          "[audio][gap_ramp]") {
  GapRamp ramp;
  constexpr unsigned kChannels = 1;
  std::vector<float> data(FramePipe::kChannelSamples, 1.0f);
  ramp.Output(data.data(), FramePipe::kChannelSamples, kChannels, false);
  std::vector<float> gap(FramePipe::kChannelSamples);
  ramp.Missing(gap.data(), FramePipe::kChannelSamples, kChannels, false);

  std::fill(data.begin(), data.end(), 1.0f);
  ramp.Output(data.data(), FramePipe::kChannelSamples, kChannels, false);
  CHECK(data[0] > 0.0f);
  CHECK(data[0] < 0.1f);
  for (unsigned i = 1; i < GapRamp::kFadeSamples; ++i) {
    CHECK(data[i] >= data[i - 1]);
  }
  // From the end of the fade on, the frame is untouched.
  for (unsigned i = GapRamp::kFadeSamples - 1; i < FramePipe::kChannelSamples; ++i) {
    CHECK(data[i] == 1.0f);
  }
  CHECK(ramp.playing());
}

TEST_CASE("GapRamp writes silence for a muted frame or gap", "[audio][gap_ramp]") {
  GapRamp ramp;
  constexpr unsigned kChannels = 6;
  std::vector<float> data(FramePipe::kChannelSamples * kChannels, 0.9f);
  ramp.Output(data.data(), FramePipe::kChannelSamples, kChannels, true);
  for (float sample : data) {
    CHECK(sample == 0.0f);
  }

  std::fill(data.begin(), data.end(), 0.9f);
  ramp.Output(data.data(), FramePipe::kChannelSamples, kChannels, false);
  std::vector<float> gap(64 * kChannels, -1.0f);
  ramp.Missing(gap.data(), 64, kChannels, true);
  for (float sample : gap) {
    CHECK(sample == 0.0f);
  }
}
