/**
 * @file        gpu/xenos/xenos_settings.h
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

namespace rex::gpu {

/** The gpu.xenos settings. The Xenos graphics driver derives from it. */
class XenosSettings : public SettingOwner {
 public:
  REX_SETTING(bool, present_letterbox, true, "Keep the title's aspect ratio when presenting");
  REX_SETTING(std::string, present_aspect, "",
              "Aspect ratio to present at as W:H, such as 16:9. When empty, the image has the "
              "ratio of the video mode. "
              "Title code can set it while content of another ratio shows",
              kNoSave);
  REX_SETTING(i32, present_safe_area_x, 90, "Horizontal title safe area percent", Range{50, 100});
  REX_SETTING(i32, present_safe_area_y, 90, "Vertical title safe area percent", Range{50, 100});
  REX_SETTING(bool, present_dither, false, "Dither when presenting to an 8 bit swap chain");
  REX_SETTING(bool, present_allow_overscan_cutoff, false, "Allow cutting off overscan");
  REX_SETTING(f64, guest_frame_limit, 0.0,
              "Most frames per second the title may finish, 0 for no limit. A value above 0 and "
              "below 1 counts as 1",
              Range{0.0, 1000.0});
  REX_SETTING(bool, frame_limit_vblank_sync, false,
              "Pace guest_frame_limit swaps to the display's real vertical blank instead of a "
              "software clock, so they stay phase-locked to the monitor refresh (no "
              "periodic doubled or skipped frames from clock drift). Windows only; use "
              "with guest_frame_limit = the monitor refresh rate (or half of it)");
  REX_SETTING(i32, frame_limit_vblank_offset_ms, 0,
              "With frame_limit_vblank_sync: release each swap this many milliseconds "
              "after the vblank instead of right on it",
              Range{0, 16});
  REX_SETTING(bool, frame_limit_at_vdswap, false,
              "Apply guest_frame_limit (and frame_limit_vblank_sync) on the game thread in "
              "VdSwap instead of on the GPU command thread, so the game doesn't run "
              "frames ahead of the emulated GPU: less input latency");
  REX_SETTING(std::string, readback_resolve, "none",
              "Controls CPU readback of render to texture resolve results",
              Allowed("none", "fast", "some", "full"));
  REX_SETTING(std::string, readback_resolve_force_addresses, "",
              "Comma-separated guest base addresses whose render-to-texture resolve is "
              "force-read back to guest memory even when readback_resolve is none. Each entry "
              "(hex) matches [addr, addr + 64 KiB). E.g. Fable II's hero/dog face texture at "
              "0x12704000 (approach from just-harry's unofficial Xenia femtofork for Fable II)");
  REX_SETTING(bool, readback_resolve_force_delayed, true,
              "Read back resolves forced by readback_resolve_force_addresses one resolve late "
              "(double-buffered, like readback_resolve = fast) instead of waiting for the GPU to "
              "go idle at every one. Saves a full CPU/GPU sync per resolve when the game "
              "regenerates such a texture every frame; wrong if the game expects each resolve's "
              "own result immediately (Vulkan only)");
  REX_SETTING(bool, readback_memexport, true,
              "Enable CPU readback of shader memexport writes. Keeps guest memory coherent and "
              "adds GPU and CPU sync cost");
  REX_SETTING(i32, query_occlusion_fake_sample_count, 1000,
              "Fake sample count for occlusion queries", Range{1, 100000});
  REX_SETTING(std::string, pixel_shader_constant_overrides, "",
              "Per-shader float constant overrides, applied when the pixel shader's constant "
              "buffer is built (the guest registers and the translated shader are unchanged). "
              "Format: HASH:c47.z*rsx,c77.x*0.5;HASH2:c3.w=1 - HASH = guest pixel shader ucode "
              "hash (hex), '*' multiplies, '=' sets, factor is a number or rsx/rsy (draw "
              "resolution scale)");
  REX_SETTING(std::string, dump_shaders, "", "Path to dump shaders to");
  REX_SETTING(std::string, swap_post_effect, "none", "Swap post effect",
              Allowed("none", "fxaa", "fxaa_extreme"), kRequiresRestart);
  REX_SETTING(bool, store_shaders, true,
              "Keep compiled shaders on disk and load them on later runs to avoid stutter");
  REX_SETTING(bool, mrt_edram_used_range_clamp_to_min, true,
              "Clamp MRT EDRAM used range to minimum");
  REX_SETTING(bool, execute_unclipped_draw_vs_on_cpu_for_psi_render_backend, true,
              "Execute the unclipped draw vertex shader on the CPU for the pixel shader interlock "
              "render backend");
  REX_SETTING(i32, texture_cache_memory_limit_render_to_texture, 24,
              "Texture cache memory limit for render to texture (MB)", Range{1, 256},
              kRequiresRestart);
  REX_SETTING(i32, texture_cache_memory_limit_soft, 384, "Soft texture cache memory limit (MB)",
              Range{64, 4096}, kRequiresRestart);
  REX_SETTING(i32, texture_cache_memory_limit_hard, 768, "Hard texture cache memory limit (MB)",
              Range{128, 8192}, kRequiresRestart);
  REX_SETTING(i32, texture_cache_memory_limit_soft_lifetime, 30,
              "Soft texture cache memory limit lifetime (seconds)", Range{1, 3600});
  REX_SETTING(bool, pre_mask_resolve_l2_block, true,
              "Mask scaled resolve L2 blocks to the write range before iterating");
  REX_SETTING(bool, force_convert_line_loops_to_strips, false,
              "Force convert line loops to strips");
  REX_SETTING(bool, force_convert_quad_lists_to_triangle_lists, false,
              "Force convert quad lists to triangle lists");
  REX_SETTING(bool, force_convert_triangle_fans_to_lists, false,
              "Force convert triangle fans to lists");
  REX_SETTING(i32, primitive_processor_cache_min_indices, 0,
              "Minimum indices for primitive processor cache", Range{0, 1000000});
  REX_SETTING(bool, half_pixel_offset, true, "Enable half pixel offset");
  REX_SETTING(bool, resolve_resolution_scale_fill_half_pixel_offset, true,
              "Fill half pixel offset during resolution scale resolve");
  REX_SETTING(bool, execute_unclipped_draw_vs_on_cpu, true,
              "Execute the unclipped draw vertex shader on the CPU");
  REX_SETTING(bool, execute_unclipped_draw_vs_on_cpu_with_scissor, false,
              "Execute the unclipped draw vertex shader on the CPU with scissor");
  REX_SETTING(bool, skip_overwritten_depth_transfers, false,
              "Do not copy old depth into a render target for a rectangle that overwrites all "
              "depth and stencil across its width, like a Direct3D 9 depth clear. Up to 80 "
              "pixels at the right edge and one EDRAM tile at the bottom may keep other contents");
  REX_SETTING(bool, skip_color_overwrite_transfers, false,
              "Don't copy the previous EDRAM contents into a color render target when the draw "
              "that needs it is a single rectangle writing every pixel of the copied area "
              "unconditionally (no blending, alpha test, discard, depth or stencil test, all "
              "components written)");
  REX_SETTING(bool, skip_layout_mismatch_transfers, false,
              "Don't copy EDRAM contents between two host render targets that lay the same EDRAM "
              "memory out differently (different pitch, sample count or bytes per pixel): the "
              "pixels would arrive scrambled, so a game can only be reusing the memory, not the "
              "picture. Each render target then keeps its own previous contents instead. Copies "
              "to and from 4x multisampled views, which Direct3D 9 uses for clearing, are kept");
  REX_SETTING(bool, edram_forward_4x_clears, false,
              "Apply Direct3D 9 clears, which Fable II draws through a 4x multisampled view of "
              "the surface's EDRAM memory, straight to the host render target that holds that "
              "memory, instead of drawing them to a render target for the view and copying the "
              "result back (about 75 copies per frame). Not used with resolution scaling");
  REX_SETTING(bool, edram_merge_tiles, false,
              "When the game renders the frame in two tiles (the same draws twice, the second "
              "time with a window offset, because the frame doesn't fit EDRAM), rasterize the "
              "first tile's draws over the whole frame and drop the second tile's (Fable II: "
              "about 850 of 5,000 draws per frame). Not used with resolution scaling. Vulkan "
              "only");
  REX_SETTING(bool, edram_merge_tiles_early, true,
              "Decide on dropping a draw of the second tile (edram_merge_tiles) before setting the "
              "draw up instead of just before its render targets are updated. Vulkan only");
  REX_SETTING(bool, clear_memory_page_state, true,
              "Refresh the page valid state from GPU written memory at frame end. Turning it off "
              "lowers CPU cost but may break memory coherency");
  REX_SETTING(
      bool, exact_write_invalidation, false,
      "Invalidate only the pages a CPU write touches, which gives fewer texture reloads and "
      "uploads but more write faults. When off, a write also invalidates "
      "pages around it, within a block of 64 pages, up to the nearest page the GPU wrote or "
      "the nearest loaded texture of 16 pages or more",
      kRequiresRestart);
  REX_SETTING(bool, shared_memory_skip_unchanged_uploads, false,
              "When guest memory is uploaded to the GPU again, compare each page with a hash of "
              "what was last uploaded and skip the copy for unchanged pages (and the reload of "
              "textures whose pages are all unchanged)",
              kRequiresRestart);
  REX_SETTING(bool, shared_memory_spare_textures, false,
              "When a CPU write invalidates the memory around it, also stop at textures of less "
              "than 16 pages that the write doesn't touch instead of reloading them too "
              "(experimental: misses texture changes that nothing else catches)",
              kRequiresRestart);
  REX_SETTING(bool, shared_memory_protect_ahead, true,
              "After a CPU write made a run of pages writable again, protect the whole run when "
              "the first part of it is uploaded, instead of one piece per upload (several times "
              "fewer mprotect calls per frame). Blocks the game keeps writing while the GPU "
              "thread reads them fall back to piecewise protection by themselves",
              kRequiresRestart);
  REX_SETTING(u32, wait_reg_mem_poll_us, 1000,
              "Longest sleep, in microseconds, between polls while a WAIT_REG_MEM packet waits. A "
              "long sleep makes the GPU command thread oversleep the counter it waits for (the "
              "vblank counter ticks every 1 ms when the guest frame rate is unlocked). On "
              "Windows the last 250 are a busy wait, so 250 or less never lets the CPU rest",
              Range{1, 1000});
  REX_SETTING(bool, log_guest_fps, false,
              "Log a guest frame rate summary every 5 seconds: average fps, the slowest frame and "
              "how many frames took longer than 33 ms (stutters). Measured at the guest's frame "
              "swap, so unaffected by host presentation");
  REX_SETTING(bool, log_perf_file, false,
              "With log_guest_fps, also write the 5-second summaries, with CPU time per thread and "
              "CPU/GPU clocks, to perf_log.txt next to the executable (Linux; replaced at every "
              "launch)");
  REX_SETTING(bool, log_perf_profile, false,
              "With log_guest_fps, sample the GPU command, submission and main game threads (1 "
              "sample per ms of their CPU time) and add their busiest functions to the summary "
              "every 30 s (Linux)");
  REX_SETTING(bool, log_frame_dump, false,
              "Every 20 s, append what one guest frame does with render targets (bindings, "
              "ownership transfers, resolves, texture loads of GPU-written data, draws in between) "
              "to frame_dump.txt next to the executable, up to 40 frames per launch");
  REX_SETTING(i32, frame_recorder, 0,
              "Per-frame time breakdown kept in memory (rex/perf/frame_recorder.h): 0 = off, 1 = "
              "frame sections, 2 = also the sections inside each draw, which costs more",
              Range{0, 2});
  REX_SETTING(bool, gpu_sync_at_frame_start, false,
              "At the start of each frame, wait until the GPU has finished all earlier work, so "
              "the GPU is never more than one frame behind");
  REX_SETTING(bool, occlusion_query_enable, true, "Enable host occlusion query handling");
  REX_SETTING(bool, readback_resolve_half_pixel_offset, false,
              "When draw resolution scaling is active, sample from the center of each scaled block "
              "during resolve readback downscale");
  REX_SETTING(bool, readback_memexport_fast, true,
              "Use fast double buffered memexport readback when possible, with automatic fallback "
              "to full synchronous readback");
  REX_SETTING(bool, readback_memexport_fast_wait, false,
              "With readback_memexport_fast, wait for the previous memexport copy when the GPU "
              "has not finished it yet, instead of reading the current draw. The guest then "
              "sees the data from one memexport draw back also when the GPU is behind, rather than "
              "alternating between the previous and the current draw. A copy that was not "
              "submitted yet still takes the full readback");
  REX_SETTING(bool, terrain_tess_cpu, false,
              "Compute Fable II's terrain tessellation factors on the CPU so the memexport draw "
              "does not wait for the GPU every frame");
#if REX_ARCH_AMD64
  static constexpr i32 kTerrainTessSimdDefault = 1;
#else
  // Slower than the scalar path on arm64 with -ffp-model=strict.
  static constexpr i32 kTerrainTessSimdDefault = 0;
#endif
  REX_SETTING(i32, terrain_tess_simd, kTerrainTessSimdDefault,
              "How terrain_tess_cpu computes: 0 = one vertex at a time, 1 = four at a time with "
              "SIMD, 2 = four at a time and checked against one at a time, which repairs every "
              "difference and logs the first one",
              Range{0, 2});
  REX_SETTING(bool, skinning_cpu, false,
              "Compute Fable II's memexport skinning on the CPU so the draw does not wait for "
              "the GPU every frame");
  REX_SETTING(bool, memexport_skip_cpu_computed, false,
              "Don't run memexport-only draws whose whole output the CPU has already written to "
              "guest memory (Fable II's terrain tessellation and skinning with terrain_tess_cpu "
              "/ skinning_cpu); the draws reading that output upload it from guest memory "
              "instead");
  REX_SETTING(
      bool, async_shader_compilation, true,
      "Compile shaders and create pipelines asynchronously in background threads. This reduces "
      "stutter but may cause brief visual artifacts while pipelines are being prepared");
  REX_SETTING(bool, async_pipeline_wait, false,
              "When a draw needs a pipeline that is still being created in the background, wait "
              "for it instead of skipping the draw. Skipped draws cause missing objects and "
              "corrupted textures, at the cost of a short stall the first time a pipeline is "
              "needed. Only used with async_shader_compilation");
  REX_SETTING(i32, async_pipeline_wait_timeout_ms, 5000,
              "Longest time, in milliseconds, to wait for one pipeline with async_pipeline_wait "
              "before skipping the draw anyway",
              Range{100, 60000});
  REX_SETTING(bool, native_2x_msaa, true, "Enable native 2x MSAA");
  REX_SETTING(std::string, vertex_math, "fast",
              "How vertex shaders compute sums, products and compares. \"fast\" uses the host's "
              "float math. \"exact\" gives the console's results, with more instructions",
              Allowed("fast", "exact"), kRequiresRestart);
  REX_SETTING(std::string, texture_fetch, "fast",
              "How texture fetches place their coordinates and round their results, and how DXT1, "
              "DXT2_3, DXT4_5, DXN and DXT5A textures are decoded. \"fast\" uses the host's "
              "sampler and decoder. \"exact\" cuts, rounds and decodes as the console does, with "
              "more instructions",
              Allowed("fast", "exact"), kRequiresRestart);
  REX_SETTING(bool, depth_float24_round, false, "Round float24 depth values");
  REX_SETTING(bool, depth_float24_convert_in_pixel_shader, false,
              "Convert float24 depth in pixel shader");
  REX_SETTING(bool, depth_float24_absolute_polygon_offset, false,
              "Host render targets: apply the constant polygon offset of draws into float24 "
              "depth as an absolute value, as the ROV path does, instead of the host's constant "
              "depth bias, which for negative offsets shrinks with the depth value (too little "
              "bias near 0, such as on the far side of reversed shadow maps)");
  REX_SETTING(std::string, depth_bias_shader, "",
              "Guest pixel shader ucode hash (hex) whose draws get depth_bias_shader_units of "
              "extra host depth bias, for geometry that relies on exact ties in the guest's "
              "24-bit float depth (Z fighting on the host's 32-bit depth). Host render target "
              "path only");
  REX_SETTING(i32, depth_bias_shader_units, 0,
              "Extra depth bias units (in the host API's constant depth bias units) for "
              "depth_bias_shader");
  REX_SETTING(bool, depth_transfer_not_equal_test, true,
              "Use the not equal test for depth transfer");
  REX_SETTING(bool, gamma_render_target_as_unorm16, true,
              "Use R16G16B16A16_UNORM for gamma render targets (more accurate than sRGB)");
  REX_SETTING(bool, snorm16_render_target_full_range, true,
              "Use full range for SNORM16 render targets");
  REX_SETTING(bool, hdr_output, false,
              "HDR output path: keep the render target that the guest resolves into the "
              "frontbuffer in float16 on the host, and present from that copy, so values "
              "above 1 written by a replaced final pass (an HDR shader mod or a host HDR "
              "pass) reach the presenter. Host render targets path only; D3D12 only",
              kInitOnly);
  REX_SETTING(bool, direct_host_resolve, true,
              "Resolve from host render targets to shared memory when possible");
  REX_SETTING(i32, resolve_direct_to_texture, 0,
              "Copy resolves of 8888 and 2:10:10:10 color render targets straight into the host "
              "textures that hold the resolved picture, instead of reloading those textures from "
              "guest memory: 0 = off, 1 = single-sampled render targets only, 2 = also averaged "
              "multisampled 8888 ones (may differ from the normal path by one rounding step). "
              "Not used with resolution scaling",
              Range{0, 2}, kRequiresRestart);
  REX_SETTING(bool, resolve_direct_mip_chains, false,
              "With resolve_direct_to_texture, also write resolves directly into the mip levels "
              "of textures that have several (Fable II renders a 256x256 texture with three "
              "smaller levels for each character in view, every frame)");
  REX_SETTING(i32, resolve_direct_skip_memory, 0,
              "With resolve_direct_to_texture, whether a resolve written directly to textures is "
              "still copied to guest memory: 0 = always, 1 = not when no other texture currently "
              "holds data from that memory, 2 = never (other textures made from that memory in "
              "another format become outdated, and would reload what the memory held before)",
              Range{0, 2});
  REX_SETTING(bool, resolve_direct_hdr_depth, false,
              "With resolve_direct_to_texture, also resolve 2:10:10:10 float color (Fable II's "
              "HDR scene, both tiles) and float24 depth straight into the textures made of the "
              "destination, through a compute shader that converts them as the path through "
              "memory does");
  REX_SETTING(bool, texture_3d_to_2d, true, "Sample 3D textures as 2D textures");
  REX_SETTING(bool, draw_resolution_scaled_texture_offsets, true,
              "With draw resolution scaling, take the texture fetch offsets and getWeights of "
              "resolution scaled textures in host texels instead of guest texels",
              kRequiresRestart);

 protected:
  XenosSettings() : SettingOwner("gpu.xenos") {}
};

}  // namespace rex::gpu
