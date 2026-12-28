/**
 * @file        src/graphics/vulkan/constant_register_copy.h
 * @brief       Copies guest constant register writes into the register file
 *              and reports whether they changed it (vulkan_skip_unchanged_constants)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * Adapted from darokk's Fable II Vulkan work (darokk/rexglue-sdk@853644b), as
 * carried in NSA88's himdo/Fable-2-Recomp#301.
 */

#pragma once

#include <bit>
#include <cstdint>
#include <cstring>

namespace rex::graphics::vulkan {

// Stores count big-endian guest words from src into dest (host order) and
// returns whether any stored word differs from what dest held. The comparison
// is of the bits, so a NaN payload or the sign of a zero counts as a change and
// equal bits never do. src may be unaligned (it points into the command ring).
inline bool CopyAndSwapRegistersReportingChange(uint32_t* dest, const uint32_t* src,
                                                uint32_t count) {
  uint32_t differences = 0;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t value;
    std::memcpy(&value, src + i, sizeof(value));
    value = std::byteswap(value);
    differences |= dest[i] ^ value;
    dest[i] = value;
  }
  return differences != 0;
}

}  // namespace rex::graphics::vulkan
