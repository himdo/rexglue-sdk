// Released under the BSD 3-Clause License. See LICENSE in the SDK root.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace rex::audio {

// Apply after the stereo fold. Leave the
// original mix bit-identical when no extra gain is requested.
inline void BoostStereo(float* stereo, size_t frames, int percent) {
  if (percent <= 100) return;
  const float gain = std::min(percent, 200) / 100.0f;
  constexpr float knee = 0.9f;
  constexpr float headroom = 1.0f - knee;
  for (size_t i = 0; i < frames; ++i) {
    float& left = stereo[2 * i];
    float& right = stereo[2 * i + 1];
    const float peak = std::max(std::abs(left), std::abs(right)) * gain;
    float scale = gain;
    if (peak > knee) {
      // Continuous slope at the knee. Link the channels to preserve panning.
      const float excess = peak - knee;
      const float limited = knee + headroom * excess / (headroom + excess);
      scale *= limited / peak;
    }
    left *= scale;
    right *= scale;
  }
}

}  // namespace rex::audio
