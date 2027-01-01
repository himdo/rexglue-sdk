/**
 * @file        gpu/xenos/fable2/clear_4x.cpp
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/fable2/clear_4x.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <source_location>
#include <utility>

#include <rex/xenos/fetch.h>
#include <rex/xenos/state.h>
#include "gpu/xenos/draw_state.h"
#include "gpu/xenos/frame_dump.h"
#include "gpu/xenos/physical_memory.h"

namespace rex::gpu::fable2 {

namespace {

/** Notes in the frame dump which check keeps a clear a draw. */
std::nullopt_t Reject(std::source_location check = std::source_location::current()) {
  if (g_frame_dump.IsActive()) {
    g_frame_dump.AddEvent(
        std::format("  clear through a 4x view not forwarded (clear_4x.cpp:{})", check.line()));
  }
  return std::nullopt;
}

}  // namespace

std::optional<ClearThrough4xView> GetClearThrough4xView(
    const xenos::RegisterFile& regs, IPhysicalMemory& memory, const Shader& vertex_shader,
    const Shader* pixel_shader, xenos::reg::RB_DEPTHCONTROL normalized_depth_control,
    u32 normalized_color_mask) {
  if (vertex_shader.GetUcodeDataHash() != kClearVertexShader ||
      (pixel_shader && pixel_shader->GetUcodeDataHash() != kClearPixelShader)) {
    return std::nullopt;
  }
  const auto rb_surface_info = regs.Get<xenos::reg::RB_SURFACE_INFO>();
  const auto draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
  if (rb_surface_info.msaa_samples != xenos::MSAASamples::k4X ||
      draw_initiator.prim_type != xenos::PrimitiveType::kRectangleList ||
      draw_initiator.source_select != xenos::SourceSelect::kAutoIndex ||
      draw_initiator.num_indices != 3) {
    return Reject();
  }
  // (In the depth-only EDRAM mode there is no pixel shader, and so no color
  // written.)
  const xenos::EDRAMMode edram_mode = regs.Get<xenos::reg::RB_MODECONTROL>().edram_mode;
  if (edram_mode != xenos::EDRAMMode::kColorDepth && edram_mode != xenos::EDRAMMode::kDepthOnly) {
    return Reject();
  }
  // Positions must be window coordinates already, with nothing able to reject
  // a pixel or a sample.
  const auto vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
  if (vte_cntl.vport_x_scale_ena || vte_cntl.vport_x_offset_ena || vte_cntl.vport_y_scale_ena ||
      vte_cntl.vport_y_offset_ena || vte_cntl.vport_z_scale_ena || vte_cntl.vport_z_offset_ena) {
    return Reject();
  }
  const auto window_offset = regs.Get<xenos::reg::PA_SC_WINDOW_OFFSET>();
  if (window_offset.window_x_offset || window_offset.window_y_offset) {
    return Reject();
  }
  const auto mode_cntl = regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>();
  if (mode_cntl.cull_front || mode_cntl.cull_back ||
      mode_cntl.poly_mode == xenos::PolygonModeEnable::kDualMode) {
    return Reject();
  }
  if ((regs[std::to_underlying(xenos::Register::PA_SC_AA_MASK)] & 0xF) != 0xF) {
    return Reject();
  }
  // (Alpha test and alpha to coverage need a pixel shader's alpha; without
  // one - depth and stencil only - they don't apply.)
  const auto rb_colorcontrol = regs.Get<xenos::reg::RB_COLORCONTROL>();
  if (pixel_shader && ((rb_colorcontrol.alpha_test_enable &&
                        rb_colorcontrol.alpha_func != xenos::CompareFunction::kAlways) ||
                       rb_colorcontrol.alpha_to_mask_enable)) {
    return Reject();
  }

  // What the clear writes.
  const xenos::reg::RB_DEPTHCONTROL depth_control = normalized_depth_control;
  bool writes_depth = false;
  const bool is_stencil_only = !depth_control.z_enable && depth_control.stencil_enable;
  if (depth_control.z_enable || depth_control.stencil_enable) {
    // The stencil alone, or depth and stencil replaced together.
    if ((!is_stencil_only && (!depth_control.z_write_enable ||
                              depth_control.zfunc != xenos::CompareFunction::kAlways)) ||
        !depth_control.stencil_enable ||
        depth_control.stencilfunc != xenos::CompareFunction::kAlways ||
        depth_control.stencilzpass != xenos::StencilOp::kReplace ||
        regs.Get<xenos::reg::RB_STENCILREFMASK>().stencilwritemask != 0xFF) {
      return Reject();
    }
    writes_depth = true;
  }
  bool writes_color = false;
  if (pixel_shader && normalized_color_mask) {
    if (normalized_color_mask != 0xF) {
      return Reject();
    }
    const auto blend_control =
        regs.Get<xenos::reg::RB_BLENDCONTROL>(xenos::reg::RB_BLENDCONTROL::kRTRegisterIndices[0]);
    if (blend_control.color_srcblend != xenos::BlendFactor::kOne ||
        blend_control.color_destblend != xenos::BlendFactor::kZero ||
        blend_control.color_comb_fcn != xenos::BlendOp::kAdd ||
        blend_control.alpha_srcblend != xenos::BlendFactor::kOne ||
        blend_control.alpha_destblend != xenos::BlendFactor::kZero ||
        blend_control.alpha_comb_fcn != xenos::BlendOp::kAdd) {
      return Reject();
    }
    writes_color = true;
  }
  if ((!writes_depth && !writes_color) || (is_stencil_only && writes_color)) {
    return Reject();
  }

  // The rectangle, depth and color, from the three vertices.
  constexpr u32 kVertexDwords = 7;
  const auto& bindings = vertex_shader.GetVertexBindings();
  if (bindings.size() != 1 || bindings[0].stride_words != kVertexDwords) {
    return Reject();
  }
  const xenos::VertexFetch fetch = regs.GetVertexFetch(bindings[0].fetch_constant);
  const u32 first_vertex = regs.Get<xenos::reg::VGT_INDX_OFFSET>().indx_offset;
  if (fetch.endian != xenos::Endian::k8in32 ||
      (static_cast<u64>(first_vertex) + 3) * kVertexDwords > fetch.size) {
    return Reject();
  }
  const auto* vertices = GetPhysicalForRead<be_f32>(
      memory, (static_cast<u32>(fetch.address) + first_vertex * kVertexDwords) << 2,
      3 * kVertexDwords * sizeof(f32));
  if (!vertices) {
    return Reject();
  }
  f32 values[3][kVertexDwords];
  for (u32 i = 0; i < 3; ++i) {
    for (u32 j = 0; j < kVertexDwords; ++j) {
      values[i][j] = vertices[i * kVertexDwords + j];
    }
  }
  for (u32 i = 0; i < 3; ++i) {
    // One depth and one color for the whole rectangle.
    if (!std::equal(values[i] + 2, values[i] + kVertexDwords, values[0] + 2)) {
      return Reject();
    }
  }
  f32 min_x = values[0][0], max_x = values[0][0], min_y = values[0][1], max_y = values[0][1];
  for (u32 i = 1; i < 3; ++i) {
    min_x = std::min(min_x, values[i][0]);
    max_x = std::max(max_x, values[i][0]);
    min_y = std::min(min_y, values[i][1]);
    max_y = std::max(max_y, values[i][1]);
  }
  for (u32 i = 0; i < 3; ++i) {
    // Axis-aligned: every vertex in a corner.
    if ((values[i][0] != min_x && values[i][0] != max_x) ||
        (values[i][1] != min_y && values[i][1] != max_y)) {
      return Reject();
    }
  }
  // Pixels whose centers are inside (pixel centers at .0 need the half-pixel
  // offset), within the scissor. The edges must be on pixel boundaries, or
  // only some of the four samples of the edge pixels would be covered.
  const f32 pixel_offset =
      regs.Get<xenos::reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero ? 0.5f
                                                                                        : 0.0f;
  const f32 edges[4] = {min_x + pixel_offset, min_y + pixel_offset, max_x + pixel_offset,
                        max_y + pixel_offset};
  i32 rect[4];
  for (u32 i = 0; i < 4; ++i) {
    if (!(edges[i] > -16384.0f && edges[i] < 16384.0f)) {
      return Reject();
    }
    const f32 rounded = std::round(edges[i]);
    if (std::fabs(edges[i] - rounded) > 1.0f / 64.0f) {
      return Reject();
    }
    rect[i] = static_cast<i32>(rounded);
  }
  draw_state::Scissor scissor;
  draw_state::GetScissor(regs, scissor);
  rect[0] = std::max(rect[0], static_cast<i32>(scissor.offset[0]));
  rect[1] = std::max(rect[1], static_cast<i32>(scissor.offset[1]));
  rect[2] = std::min(rect[2], static_cast<i32>(scissor.offset[0] + scissor.extent[0]));
  rect[3] = std::min(rect[3], static_cast<i32>(scissor.offset[1] + scissor.extent[1]));
  if (rect[0] < 0 || rect[1] < 0 || rect[0] >= rect[2] || rect[1] >= rect[3]) {
    // Clears nothing.
    return Reject();
  }

  ClearThrough4xView clear{};
  clear.left = static_cast<u32>(rect[0]);
  clear.top = static_cast<u32>(rect[1]);
  clear.right = static_cast<u32>(rect[2]);
  clear.bottom = static_cast<u32>(rect[3]);
  clear.pitch_tiles = ((rb_surface_info.surface_pitch << 1) + (xenos::kEDRAMTileWidthSamples - 1)) /
                      xenos::kEDRAMTileWidthSamples;
  if (writes_depth) {
    const auto depth_info = regs.Get<xenos::reg::RB_DEPTH_INFO>();
    // Written depth saturates as the guest stores it (unorm24 to [0, 1], 20e4
    // to [0, 2) in Float32To20e4); NaN as 0.
    f32 depth = values[0][2];
    if (!(depth >= 0.0f)) {
      depth = 0.0f;
    }
    const u32 stencil = regs.Get<xenos::reg::RB_STENCILREFMASK>().stencilref;
    const u32 depth_bits =
        depth_info.depth_format == xenos::DepthRenderTargetFormat::kD24FS8
            ? xenos::Float32To20e4(depth, true)
            : static_cast<u32>(static_cast<f64>(std::min(depth, 1.0f)) * 0xFFFFFF + 0.5);
    clear.depth = {depth_info.depth_base, depth_info.depth_format,
                   ((depth_bits & 0xFFFFFF) << 8) | stencil, is_stencil_only};
  }
  if (writes_color) {
    const auto color_info =
        regs.Get<xenos::reg::RB_COLOR_INFO>(xenos::reg::RB_COLOR_INFO::kRTRegisterIndices[0]);
    if (color_info.color_exp_bias) {
      return Reject();
    }
    const bool is_7e3 =
        color_info.color_format == xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
    f32 color[4];
    for (u32 i = 0; i < 4; ++i) {
      color[i] = values[0][3 + i];
      if (!(color[i] >= 0.0f)) {
        color[i] = 0.0f;
      }
      color[i] = std::min(color[i], is_7e3 && i < 3 ? 31.875f : 1.0f);
    }
    u32 clear_value;
    switch (color_info.color_format) {
      case xenos::ColorRenderTargetFormat::k_8_8_8_8:
        clear_value = static_cast<u32>(color[0] * 255.0f + 0.5f) |
                      (static_cast<u32>(color[1] * 255.0f + 0.5f) << 8) |
                      (static_cast<u32>(color[2] * 255.0f + 0.5f) << 16) |
                      (static_cast<u32>(color[3] * 255.0f + 0.5f) << 24);
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10:
        clear_value = static_cast<u32>(color[0] * 1023.0f + 0.5f) |
                      (static_cast<u32>(color[1] * 1023.0f + 0.5f) << 10) |
                      (static_cast<u32>(color[2] * 1023.0f + 0.5f) << 20) |
                      (static_cast<u32>(color[3] * 3.0f + 0.5f) << 30);
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT: {
        // Only values that the format holds exactly. The host keeps others more precisely when
        // they are drawn.
        const u32 alpha = static_cast<u32>(color[3] * 3.0f + 0.5f);
        if (static_cast<f32>(alpha) * (1.0f / 3.0f) != color[3]) {
          return Reject();
        }
        clear_value = alpha << 30;
        for (u32 i = 0; i < 3; ++i) {
          u32 component = 0;
          while (component < 1024 && xenos::Float7e3To32(component) != color[i]) {
            ++component;
          }
          if (component >= 1024) {
            return Reject();
          }
          clear_value |= component << (i * 10);
        }
      } break;
      default:
        return Reject();
    }
    clear.color = {color_info.color_base, color_info.color_format, clear_value};
  }
  return clear;
}

}  // namespace rex::gpu::fable2
