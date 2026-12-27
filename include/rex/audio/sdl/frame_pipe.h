// Copyright 2026 Fable II Recomp contributors.
// Released under the BSD license; see LICENSE in the SDK root.
//
// Based on the frame pipe from NSA88's performance branch
// (https://github.com/himdo/Fable-2-Recomp/pull/301).
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace rex::audio::sdl {

// Fixed-size ring of guest audio frames between exactly one producer
// (SDLAudioDriver::SubmitFrame, which AudioSystem::SubmitFrame already
// serializes under its global lock) and exactly one consumer (the SDL device
// callback). It replaces a mutex-guarded queue whose callback held the lock
// through conversion and whose producer allocated a frame whenever the free
// list ran dry: the device thread must never block on, or wait for, the guest.
//
// A slot stays owned by the consumer from Front() until Pop(), so the
// consumer can convert straight out of it. The capacity is the most frames
// the AudioSystem semaphore can ever have outstanding (kMaximumQueuedFrames),
// so a guest that waits for its permit can never find the pipe full.
class FramePipe {
 public:
  static constexpr uint32_t kChannelSamples = 256;
  static constexpr uint32_t kChannels = 6;
  static constexpr uint32_t kCapacity = 64;
  using Frame = std::array<float, kChannelSamples * kChannels>;
  static_assert(std::atomic<uint32_t>::is_always_lock_free);

  // Producer: copies one frame in. False when every slot is still queued.
  bool Push(const float* src) {
    const uint32_t w = write_.load(std::memory_order_relaxed);
    if (w - read_.load(std::memory_order_acquire) >= kCapacity) {
      return false;
    }
    std::memcpy(frames_[w % kCapacity].data(), src, sizeof(Frame));
    write_.store(w + 1, std::memory_order_release);
    return true;
  }

  // Consumer: the oldest queued frame, or nullptr when the pipe is empty.
  const float* Front() const {
    const uint32_t r = read_.load(std::memory_order_relaxed);
    if (write_.load(std::memory_order_acquire) == r) {
      return nullptr;
    }
    return frames_[r % kCapacity].data();
  }

  // Consumer: gives the Front() slot back. Only after the last read from it.
  void Pop() {
    read_.store(read_.load(std::memory_order_relaxed) + 1, std::memory_order_release);
  }

  // Producer side only. The consumer can shrink it while it is being read.
  uint32_t Depth() const {
    return write_.load(std::memory_order_relaxed) - read_.load(std::memory_order_acquire);
  }

 private:
  std::array<Frame, kCapacity> frames_;
  // Separate cache lines, so the two threads do not bounce one line.
  alignas(64) std::atomic<uint32_t> write_{0};
  alignas(64) std::atomic<uint32_t> read_{0};
};

}  // namespace rex::audio::sdl
