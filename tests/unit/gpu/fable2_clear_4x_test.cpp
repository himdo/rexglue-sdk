/**
 * @file        tests/unit/gpu/fable2_clear_4x_test.cpp
 * @brief       Decoding of the clears that Fable II draws through a 4x view.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <bit>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <rex/string/text.h>
#include <rex/types.h>
#include <rex/xenos/fetch.h>
#include <rex/xenos/register.h>
#include <rex/xenos/state.h>

#include "fake_title_context.h"
#include "gpu/xenos/fable2/clear_4x.h"
#include "gpu/xenos/pipeline/shader/shader.h"
#include "test_memory.h"
#include "ucode_corpus.h"

namespace {

using rex::f32;
using rex::u32;
namespace fable2 = rex::gpu::fable2;
namespace xenos = rex::xenos;
namespace reg = rex::xenos::reg;

constexpr u32 kVertexBase = 0x200000;

std::vector<u32> VertexUcode() {
  namespace detail = rex::test::ucode_corpus_detail;
  detail::Instruction fetch = detail::VertexFetchPosition(1, 0);
  fetch.words[2] = 7;
  return detail::AssembleExecs(
      {fetch, detail::Export(std::to_underlying(xenos::ucode::ExportRegister::kVSPosition), 1)});
}

/** A clear of view pixels (8, 0) to (320, 64) to depth 0.5, stencil 3 and opaque red. */
struct ClearDraw {
  ClearDraw() {
    rex::string::StringBuffer disasm;
    vertex_shader.AnalyzeUcode(disasm, {});
    Set<reg::VGT_DRAW_INITIATOR>([](auto& r) {
      r.prim_type = xenos::PrimitiveType::kRectangleList;
      r.source_select = xenos::SourceSelect::kAutoIndex;
      r.num_indices = 3;
    });
    Set<reg::RB_SURFACE_INFO>([](auto& r) {
      r.surface_pitch = 320;
      r.msaa_samples = xenos::MSAASamples::k4X;
    });
    Set<reg::RB_MODECONTROL>([](auto& r) { r.edram_mode = xenos::EDRAMMode::kColorDepth; });
    Set<reg::RB_STENCILREFMASK>([](auto& r) {
      r.stencilref = 3;
      r.stencilwritemask = 0xFF;
    });
    Set<reg::RB_DEPTH_INFO>([](auto& r) { r.depth_base = 40; });
    Set<reg::PA_SC_WINDOW_SCISSOR_BR>([](auto& r) { r.br_x = r.br_y = 8192; });
    Set<reg::PA_SC_SCREEN_SCISSOR_BR>([](auto& r) { r.br_x = r.br_y = 8192; });
    Set<reg::PA_SU_VTX_CNTL>([](auto& r) { r.pix_center = xenos::PixelCenter::kOGLHalf; });
    regs[xenos::Register::PA_SC_AA_MASK] = 0xFFFF;
    reg::RB_BLENDCONTROL blend{};
    blend.color_srcblend = blend.alpha_srcblend = xenos::BlendFactor::kOne;
    regs[reg::RB_BLENDCONTROL::kRTRegisterIndices[0]] = blend.value;
    depth_control.z_enable = depth_control.z_write_enable = depth_control.stencil_enable = 1;
    depth_control.zfunc = depth_control.stencilfunc = xenos::CompareFunction::kAlways;
    depth_control.stencilzpass = xenos::StencilOp::kReplace;
    SetVertices({{8.0f, 0.0f}, {320.0f, 0.0f}, {320.0f, 64.0f}});
  }

  /** Changes fields of a register. */
  template <typename T, typename Function>
  void Set(Function function) {
    T value = regs.Get<T>();
    function(value);
    regs[T::kRegisterIndex] = value.value;
  }

  void SetVertices(const std::vector<std::pair<f32, f32>>& positions, f32 green = 0.0f,
                   f32 alpha = 1.0f) {
    auto* data = rex::test::GetTestMemory().TranslatePhysical<rex::be_f32*>(kVertexBase);
    for (const auto& [x, y] : positions) {
      for (f32 value : {x, y, 0.5f, 1.0f, green, 0.0f, alpha}) {
        *data++ = value;
      }
    }
    xenos::VertexFetch fetch{};
    fetch.type = xenos::FetchConstantType::kVertex;
    fetch.address = kVertexBase >> 2;
    fetch.endian = xenos::Endian::k8in32;
    fetch.size = 3 * 7;
    std::memcpy(
        &regs.values[std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0) + 95 * 2],
        &fetch, sizeof(fetch));
  }

  std::optional<fable2::ClearThrough4xView> Decode() {
    return fable2::GetClearThrough4xView(regs, memory, vertex_shader,
                                         has_pixel_shader ? &pixel_shader : nullptr, depth_control,
                                         has_pixel_shader ? 0xF : 0);
  }

  std::unique_ptr<xenos::RegisterFile> regs_owner = std::make_unique<xenos::RegisterFile>();
  xenos::RegisterFile& regs = *regs_owner;
  rex::test::FakeTitleContext memory{rex::test::GetTestMemory()};
  std::vector<u32> ucode = VertexUcode();
  rex::gpu::Shader vertex_shader{xenos::ShaderType::kVertex, fable2::kClearVertexShader,
                                 ucode.data(), ucode.size(), std::endian::native};
  rex::gpu::Shader pixel_shader{xenos::ShaderType::kPixel, fable2::kClearPixelShader, ucode.data(),
                                ucode.size(), std::endian::native};
  bool has_pixel_shader = true;
  reg::RB_DEPTHCONTROL depth_control{};
};

}  // namespace

TEST_CASE("fable2 clear through a 4x view is decoded", "[gpu]") {
  ClearDraw draw;
  const auto clear = draw.Decode();
  REQUIRE(clear);
  CHECK(clear->left == 8);
  CHECK(clear->top == 0);
  CHECK(clear->right == 320);
  CHECK(clear->bottom == 64);
  // 320 pixels of 2 samples, 80 samples a tile.
  CHECK(clear->pitch_tiles == 8);
  REQUIRE(clear->depth);
  CHECK(clear->depth->base_tiles == 40);
  CHECK(clear->depth->value == ((0x800000u << 8) | 3));
  REQUIRE(clear->color);
  CHECK(clear->color->value == 0xFF0000FFu);
}

TEST_CASE("fable2 clear through a 4x view without a pixel shader clears depth", "[gpu]") {
  ClearDraw draw;
  draw.has_pixel_shader = false;
  draw.Set<reg::RB_COLORCONTROL>([](auto& r) {
    r.alpha_test_enable = 1;
    r.alpha_func = xenos::CompareFunction::kNever;
  });
  draw.Set<reg::PA_SC_WINDOW_SCISSOR_BR>([](auto& r) { r.br_y = 32; });
  const auto clear = draw.Decode();
  REQUIRE(clear);
  CHECK(clear->depth);
  CHECK_FALSE(clear->color);
  CHECK(clear->bottom == 32);
}

TEST_CASE("fable2 clear of only the stencil is decoded as such", "[gpu]") {
  ClearDraw draw;
  CHECK_FALSE(draw.Decode()->depth->is_stencil_only);
  draw.depth_control.z_enable = 0;
  // Not together with a color.
  CHECK_FALSE(draw.Decode());
  draw.has_pixel_shader = false;
  const auto clear = draw.Decode();
  REQUIRE(clear);
  REQUIRE(clear->depth);
  CHECK(clear->depth->is_stencil_only);
  CHECK((clear->depth->value & 0xFF) == 3);
}

TEST_CASE("fable2 clear of float color is decoded if the format holds the value", "[gpu]") {
  ClearDraw draw;
  draw.Set<reg::RB_COLOR_INFO>(
      [](auto& r) { r.color_format = xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT; });
  const std::vector<std::pair<f32, f32>> rectangle = {
      {8.0f, 0.0f}, {320.0f, 0.0f}, {320.0f, 64.0f}};
  SECTION("exactly") {
    draw.SetVertices(rectangle, 31.875f);
    const auto clear = draw.Decode();
    REQUIRE(clear);
    REQUIRE(clear->color);
    CHECK(xenos::Float7e3To32(clear->color->value & 0x3FF) == 1.0f);
    CHECK(((clear->color->value >> 10) & 0x3FF) == 0x3FF);
    CHECK(((clear->color->value >> 20) & 0x3FF) == 0);
    CHECK(clear->color->value >> 30 == 3);
  }
  SECTION("not exactly") {
    draw.SetVertices(rectangle, 0.3f);
    CHECK_FALSE(draw.Decode());
  }
  SECTION("not the alpha") {
    draw.SetVertices(rectangle, 0.0f, 0.5f);
    CHECK_FALSE(draw.Decode());
  }
}

TEST_CASE("fable2 clears that do not replace a whole rectangle are drawn", "[gpu]") {
  ClearDraw draw;
  SECTION("fewer samples") {
    draw.Set<reg::RB_SURFACE_INFO>([](auto& r) { r.msaa_samples = xenos::MSAASamples::k1X; });
  }
  SECTION("a depth test") {
    draw.depth_control.zfunc = xenos::CompareFunction::kLess;
  }
  SECTION("depth without stencil") {
    draw.depth_control.stencil_enable = 0;
  }
  SECTION("an alpha test") {
    draw.Set<reg::RB_COLORCONTROL>([](auto& r) { r.alpha_test_enable = 1; });
  }
  SECTION("blending") {
    draw.regs[reg::RB_BLENDCONTROL::kRTRegisterIndices[0]] = 0;
  }
  SECTION("a sample mask") {
    draw.regs[xenos::Register::PA_SC_AA_MASK] = 0x7777;
  }
  SECTION("a window offset") {
    draw.Set<reg::PA_SC_WINDOW_OFFSET>([](auto& r) { r.window_y_offset = -16; });
  }
  SECTION("an edge inside a pixel") {
    draw.SetVertices({{8.25f, 0.0f}, {320.0f, 0.0f}, {320.0f, 64.0f}});
  }
  SECTION("a rotated rectangle") {
    draw.SetVertices({{8.0f, 0.0f}, {320.0f, 8.0f}, {312.0f, 64.0f}});
  }
  SECTION("nothing left by the scissor") {
    draw.Set<reg::PA_SC_WINDOW_SCISSOR_BR>([](auto& r) { r.br_x = 8; });
  }
  CHECK_FALSE(draw.Decode());
}
