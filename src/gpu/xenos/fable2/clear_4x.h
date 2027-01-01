/**
 * @file        gpu/xenos/fable2/clear_4x.h
 * @brief       Clears that Fable II draws through a 4x multisampled view of a surface
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <optional>

#include <rex/guest.h>
#include <rex/types.h>
#include <rex/xenos/format.h>
#include <rex/xenos/register.h>
#include "gpu/xenos/pipeline/shader/shader.h"
#include "gpu/xenos/xenos_export.h"

namespace rex::gpu::fable2 {

/**
 * The vertex and pixel shaders of the Direct3D 9 clear in Fable II: position
 * and color straight from the vertex buffer (three floats, then four).
 */
inline constexpr u64 kClearVertexShader = 0x1E6883FCCDE1F688;
inline constexpr u64 kClearPixelShader = 0xA4A965C189287B99;

/**
 * What a Direct3D 9 clear writes, which Xbox 360 games draw through a 4x
 * multisampled view of the surface's EDRAM memory: one depth and one color for
 * the whole rectangle.
 */
struct ClearThrough4xView {
  /** The rectangle in pixels of the view, right and bottom are exclusive. */
  u32 left;
  u32 top;
  u32 right;
  u32 bottom;
  u32 pitch_tiles;
  struct Depth {
    u32 base_tiles;
    xenos::DepthRenderTargetFormat format;
    /**
     * The guest depth and stencil bits: as they are in a depth render target
     * of the same format, or seen as a 32-bit color (Direct3D 9 clears color
     * surfaces to some values this way).
     */
    u32 value;
    /** Only the stencil is replaced, and the depth is kept. Without a color then. */
    bool is_stencil_only;
  };
  struct Color {
    u32 base_tiles;
    xenos::ColorRenderTargetFormat format;
    u32 value; /**< In the guest format. */
  };
  std::optional<Depth> depth;
  std::optional<Color> color;
};

/**
 * If the draw is a Direct3D 9 clear through a 4x multisampled view of EDRAM
 * (edram_forward_4x_clears), returns what it writes, to apply straight to the
 * host render targets holding that memory. Returns nullopt otherwise: the draw
 * must run.
 */
REX_GPU_XENOS_API std::optional<ClearThrough4xView> GetClearThrough4xView(
    const xenos::RegisterFile& regs, IPhysicalMemory& memory, const Shader& vertex_shader,
    const Shader* pixel_shader, xenos::reg::RB_DEPTHCONTROL normalized_depth_control,
    u32 normalized_color_mask);

}  // namespace rex::gpu::fable2
