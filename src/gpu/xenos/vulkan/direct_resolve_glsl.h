/**
 * @file        gpu/xenos/vulkan/direct_resolve_glsl.h
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/types.h>

namespace rex::gpu::vulkan {

/** The push constants of the shader. */
struct DirectConvertConstants {
  i32 source_offset[2]; /**< In pixels. */
  u32 size[2];          /**< In pixels. */
  i32 sample_0;         /**< Host sample index. */
  i32 sample_1;         /**< Averaged with sample_0, or -1. */
  u32 round_depth;      /**< Whether float24 depth rounds to the nearest, ties up. */
};

/**
 * resolve_direct_hdr_depth: a compute shader converts the render target the way the path through
 * EDRAM and memory would (2:10:10:10 float samples quantized to 7e3 and averaged; depth encoded as
 * 20e4 and decoded again) into a scratch image, which the texture cache copies into the textures.
 *
 * Set 0 binding 0 is the render target, set 1 binding 0 the storage image it writes.
 */
std::string BuildDirectConvertGLSL(bool is_depth, bool is_multisampled);

}  // namespace rex::gpu::vulkan
