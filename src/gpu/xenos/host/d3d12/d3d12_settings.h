/**
 * @file        gpu/xenos/host/d3d12/d3d12_settings.h
 * @brief       Settings of the Direct3D 12 driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/setting.h>
#include <rex/types.h>

namespace rex::gpu::d3d12 {

/** The gpu.d3d12 settings. The D3D12 graphics driver owns one. */
class D3D12Settings : public SettingOwner {
 public:
  D3D12Settings() : SettingOwner("gpu.d3d12") {}

  REX_SETTING(i32, adapter, -1, "Adapter index, -1 picks the first hardware adapter, -2 picks WARP",
              Range{-2, 15}, kInitOnly);
  REX_SETTING(bool, debug_markers, false,
              "Insert debug markers into GPU command streams for tools like PIX and RenderDoc. "
              "Turns on when RenderDoc is detected");
  REX_SETTING(bool, bindless, true, "Use bindless resources where available", kRequiresRestart);
  REX_SETTING(bool, readback_memexport, false,
              "Read data written by memory export in shaders on the CPU");
  REX_SETTING(bool, readback_resolve, false, "Read render to texture results on the CPU");
  REX_SETTING(bool, submit_on_primary_buffer_end, true,
              "Submit command list when PM4 primary buffer ends");
  REX_SETTING(bool, dxbc_disasm, false, "Dump DXBC disassembly");
  REX_SETTING(bool, dxbc_disasm_dxilconv, false, "Dump DXIL conversion disassembly");
  REX_SETTING(i32, pipeline_creation_threads, -1,
              "Number of pipeline creation threads, -1 for auto", Range{-1, 32}, kRequiresRestart);
  REX_SETTING(bool, tessellation_wireframe, false, "Render tessellation as wireframe");
  REX_SETTING(bool, native_stencil_value_output, true, "Enable native stencil value output");
  REX_SETTING(bool, use_fuzzy_alpha_epsilon, false,
              "Use approximate compare for alpha test values to prevent flickering on NVIDIA "
              "graphics cards");
  REX_SETTING(bool, dxbc_switch, true, "Use switch statements in DXBC");
  REX_SETTING(bool, dxbc_clamp_relative_float_constants, true,
              "Clamp relatively addressed float constant indices (c[a0+N], c[aL+N]) to 0..255 so "
              "an out-of-range index can't read outside the constant buffer (prevents AMD GPU "
              "hangs). Applied at translation, needs a restart",
              kRequiresRestart);
  REX_SETTING(bool, dxbc_source_map, false, "Generate source maps for DXBC");
  REX_SETTING(bool, draw_resolution_scaled_texture_offsets, true,
              "Scale texture offsets with draw resolution");
  REX_SETTING(bool, native_stencil_value_output_intel, false,
              "Native stencil value output for Intel");
  REX_SETTING(std::string, render_target_path, "",
              "Render target implementation path. When empty, the driver chooses by the adapter",
              Allowed("", "rtv", "rov"), kInitOnly);
  REX_SETTING(bool, rt_pipeline_prewarm, false,
              "Record the render targets and the internal pipelines (EDRAM ownership transfers, "
              "render target dumps) that the render target cache creates in the shader storage, "
              "and create the recorded ones when the game starts instead of on first use, where "
              "creating them causes a hitch",
              kInitOnly);
  REX_SETTING(
      bool, fit_render_target_height, true,
      "Give each host render target only the height that the title uses, and make it taller, "
      "keeping its contents, when more is needed, instead of always reaching around the "
      "whole EDRAM. Saves video memory, most with resolution scaling",
      kInitOnly);
  REX_SETTING(
      bool, skip_unused_stencil_bits, true,
      "When a depth and stencil buffer is copied between host render targets on a GPU where "
      "a pixel shader can't write the stencil, draw only the stencil bits that the title "
      "may have set instead of all eight");
  REX_SETTING(
      bool, resolve_direct_in_place, true,
      "With gpu.xenos.resolve_direct_to_texture, write resolves that convert the picture to "
      "the textures themselves where possible, instead of to a scratch texture that is then "
      "copied to them",
      kRequiresRestart);
  REX_SETTING(bool, tiled_shared_memory, true, "Use tiled shared memory", kRequiresRestart);
  REX_SETTING(bool, allow_tearing, true, "Allow variable refresh rate and tearing");
  REX_SETTING(bool, debug, false, "Enable Direct3D 12 and DXGI debug layer", kInitOnly);
  REX_SETTING(bool, break_on_error, false, "Break on Direct3D 12 validation errors");
  REX_SETTING(bool, break_on_warning, false, "Break on Direct3D 12 validation warnings");
  REX_SETTING(i32, queue_priority, 1,
              "Graphics command queue priority, 0 for normal, 1 for high, 2 for realtime",
              Range{0, 2});
};

}  // namespace rex::gpu::d3d12
