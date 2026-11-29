/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <rex/graphics/flags.h>
#include <rex/logging.h>
#include <rex/ui/renderdoc_api.h>

REXCVAR_DEFINE_BOOL(gpu_allow_invalid_fetch_constants, false, "GPU",
                    "Allow invalid fetch constants");
REXCVAR_DEFINE_BOOL(native_2x_msaa, true, "GPU", "Enable native 2x MSAA");
REXCVAR_DEFINE_BOOL(depth_float24_round, false, "GPU", "Round float24 depth values");
REXCVAR_DEFINE_BOOL(depth_float24_convert_in_pixel_shader, false, "GPU",
                    "Convert float24 depth in pixel shader");
REXCVAR_DEFINE_BOOL(depth_float24_absolute_polygon_offset, false, "GPU",
                    "Host render targets: apply the constant polygon offset of draws into float24 "
                    "depth as an absolute value, as the ROV path does, instead of the host's "
                    "constant depth bias, which shrinks with the depth value (too little bias "
                    "near 0, such as on the far side of reversed shadow maps)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(pixel_shader_constant_overrides, "", "GPU",
                      "Per-shader float constant overrides, applied when the pixel shader's "
                      "constant buffer is built (the guest registers and the translated shader "
                      "are unchanged). Format: HASH:c47.z*rsx,c77.x*0.5;HASH2:c3.w=1 - "
                      "HASH = guest pixel shader ucode hash (hex), '*' multiplies, '=' sets, "
                      "factor is a number or rsx/rsy (draw resolution scale).")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(depth_transfer_not_equal_test, true, "GPU",
                    "Use not-equal test for depth transfer");
REXCVAR_DEFINE_BOOL(gamma_render_target_as_unorm16, true, "GPU",
                    "Use R16G16B16A16_UNORM for gamma render targets (more accurate than sRGB)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(dump_shaders, "", "GPU", "Path to dump shaders to");
REXCVAR_DEFINE_BOOL(use_fuzzy_alpha_epsilon, false, "GPU",
                    "Use approximate compare for alpha test values to prevent "
                    "flickering on NVIDIA graphics cards");
// Direct resolves to textures, used by the Direct3D 12 and the Vulkan backends.
REXCVAR_DEFINE_INT32(resolve_direct_to_texture, 2, "GPU",
                     "Copy resolves of 8888 and 2:10:10:10 color render targets straight into "
                     "the host textures that hold the resolved picture, instead of reloading "
                     "those textures from guest memory: 0 = off, 1 = single-sampled render "
                     "targets only, 2 = also averaged multisampled 8888 ones (may differ from "
                     "the normal path by one rounding step)")
    .range(0, 2)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(resolve_direct_mip_chains, true, "GPU",
                    "With resolve_direct_to_texture, also write resolves directly into the "
                    "mip levels of textures that have several (Fable II renders a 256x256 "
                    "texture with three smaller levels for each character in view, every frame)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(resolve_direct_skip_memory, 2, "GPU",
                     "With resolve_direct_to_texture, whether a resolve written directly to "
                     "textures is still copied to guest memory: 0 = always, 1 = not when no "
                     "other texture currently holds data from that memory, 2 = never (other "
                     "textures made from that memory in another format become outdated, and "
                     "would reload what the memory held before)")
    .range(0, 2)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(resolve_direct_hdr_depth, true, "GPU",
                    "With resolve_direct_to_texture, also resolve 2:10:10:10 float color "
                    "(Fable II's HDR scene, both tiles) and float24 depth straight into the "
                    "textures made of the destination, through a compute shader that converts "
                    "them as the path through memory does")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_debug_markers, false, "GPU",
                    "Insert debug markers into GPU command streams for tools "
                    "like PIX and RenderDoc. Automatically enabled when "
                    "RenderDoc is detected.");

// Used by both the Direct3D 12 and the Vulkan backend.
REXCVAR_DEFINE_BOOL(memexport_skip_cpu_computed, true, "GPU",
                    "Don't run memexport-only draws whose whole output the CPU has already "
                    "written to guest memory (Fable II's terrain tessellation and skinning "
                    "with terrain_tess_cpu / skinning_cpu); the draws reading that output "
                    "upload it from guest memory instead (Direct3D 12 and Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(shared_memory_skip_unchanged_uploads, true, "GPU",
                    "When guest memory is uploaded to the GPU again, compare each page with a "
                    "hash of what was last uploaded and skip the copy for unchanged pages (and "
                    "the reload of textures whose pages are all unchanged; Direct3D 12 and "
                    "Vulkan)");
REXCVAR_DEFINE_BOOL(edram_forward_4x_clears, true, "GPU",
                    "Apply Direct3D 9 clears, which Xbox 360 games draw through a 4x "
                    "multisampled view of the surface's EDRAM memory, straight to the host "
                    "render target that holds that memory, instead of drawing them to a render "
                    "target for the view and copying the result back (Fable II: about 75 "
                    "copies per frame; Direct3D 12 and Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(edram_skip_layout_mismatch_transfers, true, "GPU",
                    "Don't copy EDRAM contents between two host render targets that lay the "
                    "same EDRAM memory out differently (different pitch, sample count or bytes "
                    "per pixel): the pixels would arrive scrambled, so a game can only be "
                    "reusing the memory, not the picture. Each render target then keeps its own "
                    "previous contents instead. Copies to and from 4x multisampled views, which "
                    "Direct3D 9 uses for clearing, are kept (Direct3D 12 and Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

bool IsGpuDebugMarkersEnabled() {
  static bool cached = false;
  static bool result = false;
  if (!cached) {
    cached = true;
    if (REXCVAR_GET(gpu_debug_markers)) {
      result = true;
      REXLOG_INFO("GPU debug markers enabled via CVar");
    } else {
      auto renderdoc_api = rex::ui::RenderDocAPI::CreateIfConnected();
      if (renderdoc_api) {
        result = true;
        REXLOG_INFO("GPU debug markers auto-enabled (RenderDoc detected)");
      }
    }
  }
  return result;
}
