/**
 * @file        gpu/xenos/fable2/fable2_terrain_tess.h
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

// Fable II runs its terrain tessellation in a vertex shader that memexports edge
// factors, which the game then needs in guest memory. Reading them back from the
// GPU costs a full GPU wait every frame, but the shader only depends on data the
// game writes from the CPU, so its output can be computed here instead.

#pragma once

#include <rex/guest.h>
#include <rex/types.h>
#include <rex/xenos/register.h>
#include "xenos/shader/shader.h"
#include "gpu/xenos/xenos_export.h"

namespace rex::gpu::fable2 {

inline constexpr u64 kFable2TerrainTessShader = 0x695413A9831D88DA;

/**
 * Writes the draw's memexport stream to guest memory. Returns false, having
 * written nothing, if the draw is not one this understands, so the GPU must run it.
 * On success, written_start and written_length give the physical range written.
 * simd_mode is gpu.xenos.terrain_tess_simd.
 */
REX_GPU_XENOS_API bool ComputeFable2TerrainTess(const xenos::RegisterFile& regs,
                                                IPhysicalMemory& memory,
                                                const Shader& vertex_shader, i32 simd_mode,
                                                u32& written_start, u32& written_length);

}  // namespace rex::gpu::fable2
