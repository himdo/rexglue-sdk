/**
 * @file        tests/unit/audio/frame_pipe_test.cpp
 * @brief       Unit tests for the SDL audio driver's frame pipe
 *              (rex/audio/sdl/frame_pipe.h)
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

using rex::audio::sdl::FramePipe;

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
