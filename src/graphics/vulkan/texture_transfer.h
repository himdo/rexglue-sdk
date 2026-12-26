#pragma once

#include <cstdint>

#include <rex/graphics/xenos.h>

namespace rex::graphics::vulkan::texture_transfer {

// Xenos has at most 14 mip levels. The image layout covers the whole image,
// so any transfer barrier also orders all levels written since the last one.
constexpr bool RecordWrite(uint32_t& pending_levels, bool continuing, uint32_t first_level,
                           uint32_t last_level) {
  const uint32_t levels = (UINT32_MAX << first_level) & (UINT32_MAX >> (31 - last_level));
  const bool barrier = !continuing || (pending_levels & levels) != 0;
  pending_levels = (barrier ? 0u : pending_levels) | levels;
  return barrier;
}

// vkCmdResolveImage averages all physical samples. A 2x guest render target
// backed by a 4x surface only uses samples 0 and 3.
constexpr bool CanAverageSamples(xenos::MsaaSamples samples, xenos::CopySampleSelect selection,
                                 bool native_2x) {
  return (samples == xenos::MsaaSamples::k2X && native_2x &&
          selection == xenos::CopySampleSelect::k01) ||
         (samples == xenos::MsaaSamples::k4X && selection == xenos::CopySampleSelect::k0123);
}

}  // namespace rex::graphics::vulkan::texture_transfer
