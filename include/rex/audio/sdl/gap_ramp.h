// Copyright 2026 Fable II Recomp contributors.
// Released under the BSD license; see LICENSE in the SDK root.
//
// Based on the gap ramp from NSA88's performance branch
// (https://github.com/himdo/Fable-2-Recomp/pull/301).
#pragma once

#include <algorithm>
#include <array>
#include <cstring>

namespace rex::audio::sdl {

// De-clicks underruns. When the device asks for audio and no guest frame is
// queued, the output used to jump straight from the last sample to zero, and
// back from zero to full level when the next frame came: two steps a listener
// hears as clicks. This ramps the last output value down to silence over 1 ms,
// and crossfades from the last output value into the next real frame over
// another 1 ms. Uninterrupted playback is left bit-identical.
//
// Only the device callback uses it, so it needs no synchronization. It never
// creates or releases a frame permit: a gap is silence, not a consumed frame.
class GapRamp {
 public:
  static constexpr unsigned kMaxChannels = 6;
  static constexpr unsigned kFadeSamples = 48;  // 1 ms at 48 kHz

  // Fills `frames` sample frames of `channels` channels for a gap. Returns
  // true on the first gap call after real audio (the start of an underrun).
  bool Missing(float* dest, unsigned frames, unsigned channels, bool mute) {
    const bool onset = playing_;
    if (onset) {
      resume_ = true;
      fade_pos_ = 0;
      start_ = tail_;
    }
    playing_ = false;
    std::memset(dest, 0, sizeof(float) * frames * channels);
    if (mute) {
      start_.fill(0.0f);
      fade_pos_ = kFadeSamples;
    }
    // The fade can span several short callbacks, so its position persists.
    for (unsigned i = 0; i < frames && fade_pos_ < kFadeSamples; ++i) {
      const float weight = static_cast<float>(kFadeSamples - ++fade_pos_) / kFadeSamples;
      for (unsigned c = 0; c < channels; ++c) {
        dest[i * channels + c] = weight * start_[c];
      }
    }
    if (frames) {
      std::copy_n(dest + (frames - 1) * channels, channels, tail_.begin());
    }
    return onset;
  }

  // Post-processes one converted real frame of `frames` sample frames in
  // place. With `mute` it writes silence, so the caller may skip converting.
  void Output(float* dest, unsigned frames, unsigned channels, bool mute) {
    if (mute) {
      std::memset(dest, 0, sizeof(float) * frames * channels);
    } else if (resume_) {
      const unsigned fade = std::min(frames, kFadeSamples);
      for (unsigned i = 0; i < fade; ++i) {
        const float weight = static_cast<float>(i + 1) / fade;
        for (unsigned c = 0; c < channels; ++c) {
          float& sample = dest[i * channels + c];
          sample = tail_[c] * (1.0f - weight) + sample * weight;
        }
      }
    }
    if (frames) {
      std::copy_n(dest + (frames - 1) * channels, channels, tail_.begin());
    }
    playing_ = true;
    resume_ = false;
  }

  bool playing() const { return playing_; }

 private:
  bool playing_ = false;
  bool resume_ = false;
  unsigned fade_pos_ = kFadeSamples;
  std::array<float, kMaxChannels> tail_{};
  std::array<float, kMaxChannels> start_{};
};

}  // namespace rex::audio::sdl
