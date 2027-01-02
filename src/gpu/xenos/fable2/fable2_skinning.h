/**
 * @file        gpu/xenos/fable2/fable2_skinning.h
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

// Fable II skins some vertices in a vertex shader that memexports them to guest
// memory. Reading them back from the GPU costs a full GPU wait every frame, but
// the shader only depends on data the game writes from the CPU, so its output can
// be computed here instead.

#pragma once

#include <vector>

#include <rex/guest.h>
#include <rex/types.h>
#include <rex/xenos/register.h>
#include "xenos/shader/shader.h"
#include "gpu/xenos/xenos_export.h"

namespace rex::gpu::fable2 {

inline constexpr u64 kFable2SkinningShader = 0xF6C546D6C2645541;

/**
 * Computes the draw's memexport output, into guest memory or, if capture is not
 * null, into capture. On writing guest memory, written_start and written_length give
 * the physical range. Returns false, having written nothing, if the draw is not
 * one this understands, so the GPU must run it.
 */
REX_GPU_XENOS_API bool ComputeFable2Skinning(const xenos::RegisterFile& regs,
                                             IPhysicalMemory& memory, const Shader& vertex_shader,
                                             std::vector<u8>* capture, u32& written_start,
                                             u32& written_length);

}  // namespace rex::gpu::fable2
