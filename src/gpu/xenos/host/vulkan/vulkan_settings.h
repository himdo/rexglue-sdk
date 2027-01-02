/**
 * @file        gpu/xenos/host/vulkan/vulkan_settings.h
 * @brief       Settings of the Vulkan driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/platform.h>
#include <rex/setting.h>
#include <rex/types.h>

namespace rex::gpu::vulkan {

/** The Vulkan graphics driver owns one. */
class VulkanSettings : public SettingOwner {
 public:
  VulkanSettings() : SettingOwner("gpu.vulkan") {}

  REX_SETTING(i32, device, -1, "Physical device index, -1 selects automatically", Range{-1, 15},
              kInitOnly);
  REX_SETTING(bool, readback_resolve, false, "Read render to texture results on the CPU");
  REX_SETTING(bool, readback_memexport, false,
              "Read data written by memory export in shaders on the CPU");
  REX_SETTING(
      bool, readback_memexport_per_occurrence, false,
      "With gpu.xenos.readback_memexport_fast, give every memexport draw to the same "
      "address range within a frame its own readback slot, so the Nth export of a frame "
      "reads back the Nth export of the previous frame. Without this, the second and later "
      "exports to a range in one frame find the previous copy still unsubmitted and fall "
      "back to a full synchronous readback, which stalls the GPU thread for the whole frame "
      "so far");
  REX_SETTING(bool, async_skip_incomplete_frames, true,
              "Skip presenting frames that skipped draws whose pipelines were still being "
              "created");
  REX_SETTING(bool, submit_on_primary_buffer_end, true,
              "Submit command buffer when PM4 primary buffer ends");
  REX_SETTING(bool, async_submit, false,
              "Replay recorded GPU commands into Vulkan and submit them on a separate thread, so "
              "the driver's command recording cost leaves the GPU command processor thread",
              kRequiresRestart);
  REX_SETTING(bool, dynamic_rendering, true,
              "Use VK_KHR_dynamic_rendering when the device supports it, render passes otherwise");
  REX_SETTING(i32, pipeline_creation_threads, -1,
              "Number of pipeline creation threads for async pipeline creation, -1 for auto",
              Range{-1, 32}, kRequiresRestart);
  REX_SETTING(bool, pipeline_driver_cache, false,
              "Give the driver an in-memory pipeline cache when creating graphics pipelines, so it "
              "can reuse compilation work between pipelines that share shaders. Kept for the "
              "session only, never written to disk",
              kRequiresRestart);
  REX_SETTING(bool, tessellation_wireframe, false, "Render tessellation as wireframe");
  REX_SETTING(bool, force_expand_point_sprites_in_vs, false,
              "Force point sprite expansion in the vertex shader, even when geometry shaders are "
              "available",
              kInitOnly);
  REX_SETTING(bool, force_expand_rectangle_lists_in_vs, false,
              "Force rectangle list expansion in the vertex shader, even when geometry shaders "
              "are available",
              kInitOnly);
  REX_SETTING(bool, force_convert_quad_lists_to_triangle_lists, false,
              "Force quad list conversion to triangle lists in primitive processing, even when "
              "geometry shaders are available",
              kInitOnly);
  REX_SETTING(
      bool, fit_render_target_height, true,
      "With resolution scaling, give each host render target only the height that the title "
      "uses, and make it taller, keeping its contents, when more is needed, instead of "
      "always reaching around the whole EDRAM. Saves video memory",
      kInitOnly);
  REX_SETTING(std::string, render_target_path, "",
              "Render target implementation path. When empty, the driver uses host framebuffers",
              Allowed("", "fbo", "fsi"), kInitOnly);
  REX_SETTING(bool, sparse_shared_memory, true, "Use sparse shared memory", kRequiresRestart);
  REX_SETTING(bool, shared_memory_upload_first, false,
              "Upload shared memory pages not yet accessed by the GPU in the current submission at "
              "its beginning instead of interrupting the render pass",
              kRequiresRestart);
  REX_SETTING(bool, reuse_texture_descriptor_sets, true,
              "Reuse a texture descriptor set written earlier in the submission when a draw needs "
              "identical contents");
  REX_SETTING(
      bool, merge_descriptor_set_binds, false,
      "When a draw needs new constants and pixel shader textures but the same vertex shader "
      "textures, bind its descriptor sets with one call instead of two (an empty set stands "
      "in for absent vertex shader textures)");
  REX_SETTING(bool, log_perf_gpu_passes, false,
              "With gpu.xenos.log_guest_fps, also split the GPU time of plain draws by the render "
              "targets they draw to");
  REX_SETTING(bool, skip_unchanged_constants, false,
              "Keep the float and bool/loop constant buffers when a bulk write of constant "
              "registers only repeats the values they already hold, instead of uploading the "
              "buffers again for the next draw");
  REX_SETTING(bool, reuse_index_buffer_binding, false,
              "Bind guest memory as the index buffer once, at offset 0, and select the indices of "
              "each draw with firstIndex, instead of binding it again at their address for every "
              "indexed draw");
  REX_SETTING(bool, batch_edram_dumps, false,
              "When render targets are written to the EDRAM buffer for a resolve, dump whole rows "
              "of tiles with one compute dispatch instead of up to three, and set the EDRAM and "
              "source descriptor sets and the first push constants with one call each");
  REX_SETTING(bool, skip_unused_index_address, true,
              "Don't upload the system constants again when only the index buffer address changed "
              "and the vertex shader doesn't read it");
  REX_SETTING(bool, cube_map_edge_filtering_off, false,
              "Sample cube maps without edge filtering across faces");
  REX_SETTING(bool, require_geometry_shader, !REX_PLATFORM_MAC,
              "Require geometryShader support, disable to allow the fallback primitive emulation "
              "paths",
              kInitOnly);
  REX_SETTING(bool, require_fill_mode_non_solid, !REX_PLATFORM_MAC,
              "Require fillModeNonSolid support, disable to allow the fallback to solid fill for "
              "line and point polygon modes",
              kInitOnly);
  REX_SETTING(bool, log_debug_messages, true, "Log Vulkan debug messages");
  REX_SETTING(bool, render_pass_clear, true, "Clear render pass during presentation");
  REX_SETTING(bool, allow_present_mode_immediate, true,
              "Allow immediate present mode (may tear). Also used with gpu.vsync when mailbox is "
              "unavailable. Disable it and mailbox to get blocking FIFO presentation");
  REX_SETTING(bool, allow_present_mode_mailbox, true,
              "Allow mailbox present mode (triple buffering)");
  REX_SETTING(bool, allow_present_mode_fifo_relaxed, true, "Allow FIFO relaxed present mode");
  REX_SETTING(bool, validation, false, "Enable Vulkan validation layers", kInitOnly);
  REX_SETTING(bool, prefer_geometry_shader, true,
              "Prefer physical devices supporting geometryShader when selecting automatically",
              kInitOnly);
  REX_SETTING(bool, prefer_fragment_stores_and_atomics, true,
              "Prefer physical devices supporting fragmentStoresAndAtomics when selecting "
              "automatically",
              kInitOnly);
  REX_SETTING(bool, prefer_vertex_pipeline_stores_and_atomics, true,
              "Prefer physical devices supporting vertexPipelineStoresAndAtomics when selecting "
              "automatically",
              kInitOnly);
  REX_SETTING(bool, prefer_fill_mode_non_solid, true,
              "Prefer physical devices supporting fillModeNonSolid when selecting automatically",
              kInitOnly);
};

}  // namespace rex::gpu::vulkan
