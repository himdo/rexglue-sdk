/**
 * @file        tests/unit/gpu/render_target_cache_test.cpp
 * @brief       Host render target creation, memory accounting and reuse across EDRAM bases.
 *
 * @copyright   Copyright (c) 2026 Rien Gupta <rgupta9@scu.edu>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include <rex/settings_registry.h>
#include <rex/xenos/format.h>
#include <rex/xenos/register.h>
#include <rex/xenos/state.h>

#include "gpu/xenos/pipeline/render_target/cache.h"
#include "gpu/xenos/pipeline/shader/shader.h"
#include "gpu/xenos/xenos_settings.h"
#include "fake_title_context.h"
#include "test_memory.h"

namespace {

using rex::u32;
using rex::u64;
using rex::xenos::ColorRenderTargetFormat;
using rex::xenos::RegisterFile;
namespace reg = rex::xenos::reg;

class AnalyzedShader final : public rex::gpu::Shader {
 public:
  using Shader::Shader;

 protected:
  std::unique_ptr<Translation> CreateTranslationInstance(u64 modification) override {
    return std::make_unique<Translation>(*this, modification);
  }
};

struct XenosOwner : rex::gpu::XenosSettings {
  XenosOwner() { REQUIRE(REX_SETTINGS().Register(*this)); }
  ~XenosOwner() { REX_SETTINGS().Unregister(*this); }
};

template <typename T>
void Write(RegisterFile& regs, const T& value) {
  regs[T::kRegisterIndex] = value.value;
}

/** Sets color render target index to a base and format. */
void SetColor(RegisterFile& regs, u32 index, u32 base_tiles, ColorRenderTargetFormat format) {
  reg::RB_COLOR_INFO color_info{};
  color_info.color_base = base_tiles;
  color_info.color_format = format;
  regs[reg::RB_COLOR_INFO::kRTRegisterIndices[index]] = color_info.value;
}

constexpr std::array<u32, 6> kUcode{0, 0, 0, 0, 0, 0};
constexpr u64 kRenderTargetBytes = 4096;

/** Base render target cache with device-free render targets that only count themselves. */
class TestRenderTargetCache final : public rex::gpu::RenderTargetCache {
 public:
  TestRenderTargetCache(const RegisterFile& regs, const rex::gpu::XenosSettings& settings,
                        rex::IPhysicalMemory& memory)
      : RenderTargetCache(regs, settings, memory, 1, 1) {
    InitializeCommon();
  }
  ~TestRenderTargetCache() override { ShutdownCommon(); }

  using RenderTargetCache::ClearTarget;
  using RenderTargetCache::FindClearThrough4xViewTarget;
  using RenderTargetCache::FindResolveSource;
  using RenderTargetCache::GetLastUpdateAccumulatedRenderTargets;
  using RenderTargetCache::GetLastUpdateTransfers;
  using RenderTargetCache::GetRenderTargetsHostMemoryUsage;
  using RenderTargetCache::IsOwnerOfRectangle;
  using RenderTargetCache::RenderTarget;
  using RenderTargetCache::TakeOwnershipForClear;
  using RenderTargetCache::Transfer;

  Path GetPath() const override { return Path::kHostRenderTargets; }

  u32 created = 0;
  u32 live = 0;
  /** When false, the frame is left to the base class, which does not track it. */
  bool track_frames = true;
  u64 frame = 1;
  /** Rows of EDRAM tiles of the last render target created or made taller. */
  u32 tile_rows = 0;
  u32 grown = 0;
  /** Old and new EDRAM base of each reused render target. */
  std::vector<std::pair<u32, u32>> reused;

 protected:
  bool IsGammaFormatHostStorageSeparate() const override { return false; }
  u32 GetMaxRenderTargetWidth() const override { return 16384; }
  u32 GetMaxRenderTargetHeight() const override { return 16384; }
  std::unique_ptr<RenderTarget> CreateRenderTarget(RenderTargetKey key, u32 rows) override {
    auto render_target = std::make_unique<TestRenderTarget>(key, live);
    render_target->tile_rows = tile_rows = rows;
    render_target->SetHostMemoryUsage(kRenderTargetBytes);
    ++created;
    return render_target;
  }
  bool GrowRenderTarget(RenderTarget& render_target, u32 rows) override {
    auto& test_render_target = static_cast<TestRenderTarget&>(render_target);
    if (rows > test_render_target.tile_rows) {
      test_render_target.tile_rows = tile_rows = rows;
      render_target.SetHostMemoryUsage(render_target.GetHostMemoryUsage() + kRenderTargetBytes);
      ++grown;
    }
    return true;
  }
  bool IsHostDepthEncodingDifferent(rex::xenos::DepthRenderTargetFormat) const override {
    return false;
  }
  u64 GetRenderTargetUseFrame() const override {
    return track_frames ? frame : RenderTargetCache::GetRenderTargetUseFrame();
  }
  void RenderTargetReused(RenderTarget& render_target, RenderTargetKey old_key) override {
    reused.emplace_back(u32{old_key.base_tiles}, u32{render_target.GetKey().base_tiles});
  }

 private:
  class TestRenderTarget final : public RenderTarget {
   public:
    TestRenderTarget(RenderTargetKey key, u32& live) : RenderTarget(key), live_(live) { ++live_; }
    ~TestRenderTarget() override { --live_; }

    u32 tile_rows = 0;

   private:
    u32& live_;
  };
};

/** Owns the registers, settings and memory a TestRenderTargetCache reads. */
struct CacheFixture {
  XenosOwner settings;
  rex::test::FakeTitleContext memory{rex::test::GetTestMemory()};
  std::unique_ptr<RegisterFile> regs = std::make_unique<RegisterFile>();
  AnalyzedShader shader{rex::xenos::ShaderType::kVertex, 1, kUcode.data(), kUcode.size()};
  TestRenderTargetCache cache{*regs, settings, memory};
  rex::xenos::MSAASamples samples = rex::xenos::MSAASamples::k1X;

  /**
   * Draws to the color render targets in color_mask with a 1280 pixel pitch, 16 tiles. Clipping
   * is disabled so the extent of the draw is the scissor, height pixels tall.
   */
  bool Draw(u32 height, u32 color_mask) {
    reg::RB_SURFACE_INFO surface{};
    surface.surface_pitch = 1280;
    surface.msaa_samples = samples;
    Write(*regs, surface);
    reg::PA_SC_WINDOW_SCISSOR_TL window_tl{};
    window_tl.window_offset_disable = 1;
    Write(*regs, window_tl);
    reg::PA_SC_WINDOW_SCISSOR_BR window_br{};
    window_br.br_x = 1280;
    window_br.br_y = height;
    Write(*regs, window_br);
    reg::PA_SC_SCREEN_SCISSOR_BR screen_br{};
    screen_br.br_x = 8192;
    screen_br.br_y = 8192;
    Write(*regs, screen_br);
    reg::PA_CL_CLIP_CNTL clip{};
    clip.clip_disable = 1;
    Write(*regs, clip);
    return cache.Update(true, reg::RB_DEPTHCONTROL{}, color_mask, shader);
  }

  /** Draws one color render target at a base and returns it. */
  TestRenderTargetCache::RenderTarget* DrawColor(u32 base_tiles, ColorRenderTargetFormat format,
                                                 u32 height) {
    SetColor(*regs, 0, base_tiles, format);
    REQUIRE(Draw(height, 0xF));
    return cache.GetLastUpdateAccumulatedRenderTargets()[1];
  }

  /** Draws a 2_10_10_10 render target over all of EDRAM, so no other one owns tiles. */
  void DrawCovering() { REQUIRE(DrawColor(0, ColorRenderTargetFormat::k_2_10_10_10, 2048)); }

  /** Moves an 8888 surface 16 tiles further each frame for 32 frames, covering EDRAM after it. */
  void MoveSurfaceEachFrame() {
    for (u32 f = 0; f < 32; ++f) {
      cache.frame = f + 1;
      REQUIRE(DrawColor(16 * (f + 1), ColorRenderTargetFormat::k_8_8_8_8, 720));
      DrawCovering();
    }
  }
};

}  // namespace

REX_TEST_CASE("The render target memory follows creation and ClearCache", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;

  // At 16 tiles a row, 720 rows take 720 tiles, and 2048 rows take all of EDRAM.
  REQUIRE(fixture.DrawColor(0, ColorRenderTargetFormat::k_8_8_8_8, 720) != nullptr);
  REQUIRE(fixture.DrawColor(720, ColorRenderTargetFormat::k_8_8_8_8, 720) != nullptr);
  REQUIRE(fixture.DrawColor(0, ColorRenderTargetFormat::k_2_10_10_10, 2048) != nullptr);
  CHECK(cache.created == 3);
  CHECK(cache.live == 3);
  CHECK(cache.GetRenderTargetsHostMemoryUsage() == 3 * kRenderTargetBytes);

  // Only the last render target owns EDRAM tiles.
  cache.ClearCache();
  CHECK(cache.live == 1);
  CHECK(cache.GetRenderTargetsHostMemoryUsage() == kRenderTargetBytes);
}

REX_TEST_CASE("A surface moved to a new EDRAM base each frame reuses an idle render target",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  fixture.MoveSurfaceEachFrame();
  // Four 8888 render targets cover the frames in which one is too recent to reuse.
  CHECK(cache.created == 5);
  CHECK(cache.live == 5);
  CHECK(cache.reused.size() == 28);
  CHECK(cache.GetRenderTargetsHostMemoryUsage() == 5 * kRenderTargetBytes);
  cache.ClearCache();
  CHECK(cache.live == 1);
}

REX_TEST_CASE("A render target that owns EDRAM tiles is not reused", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  cache.frame = 1;
  TestRenderTargetCache::RenderTarget* owner =
      fixture.DrawColor(0, ColorRenderTargetFormat::k_8_8_8_8, 720);
  REQUIRE(owner != nullptr);
  // Replaces the last bound render targets, so only the ownership of tiles 0-719 keeps it.
  cache.frame = 6;
  REQUIRE(fixture.DrawColor(1900, ColorRenderTargetFormat::k_2_10_10_10, 16) != nullptr);
  cache.frame = 11;
  REQUIRE(fixture.DrawColor(1024, ColorRenderTargetFormat::k_8_8_8_8, 720) != owner);
  CHECK(cache.created == 3);
  CHECK(cache.reused.empty());
  cache.frame = 12;
  CHECK(fixture.DrawColor(0, ColorRenderTargetFormat::k_8_8_8_8, 720) == owner);
}

REX_TEST_CASE("Surfaces alternating between two bases keep a render target each",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  std::array<TestRenderTargetCache::RenderTarget*, 2> render_targets{};
  constexpr std::array<u32, 2> kBases{16, 1024};
  for (u32 f = 0; f < 16; ++f) {
    cache.frame = f + 1;
    TestRenderTargetCache::RenderTarget* render_target =
        fixture.DrawColor(kBases[f & 1], ColorRenderTargetFormat::k_8_8_8_8, 720);
    REQUIRE(render_target != nullptr);
    if (f < 2) {
      render_targets[f] = render_target;
    } else {
      CHECK(render_target == render_targets[f & 1]);
    }
    fixture.DrawCovering();
  }
  CHECK(render_targets[0] != render_targets[1]);
  CHECK(cache.created == 3);
  CHECK(cache.reused.empty());
}

REX_TEST_CASE("One draw never gets the same reused target twice", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  for (u32 f = 0; f < 8; ++f) {
    cache.frame = f + 1;
    u32 base = 16 * (f + 1);
    SetColor(*fixture.regs, 0, base, ColorRenderTargetFormat::k_8_8_8_8);
    SetColor(*fixture.regs, 1, base + 720, ColorRenderTargetFormat::k_8_8_8_8);
    REQUIRE(fixture.Draw(720, 0xFF));
    TestRenderTargetCache::RenderTarget* const* bound =
        cache.GetLastUpdateAccumulatedRenderTargets();
    REQUIRE(bound[1] != nullptr);
    REQUIRE(bound[2] != nullptr);
    CHECK(bound[1] != bound[2]);
    CHECK(bound[1]->GetKey().base_tiles == base);
    CHECK(bound[2]->GetKey().base_tiles == base + 720);
    fixture.DrawCovering();
  }
  // Frames 1 to 4 create two render targets each, frames 5 to 8 reuse two each.
  CHECK(cache.created == 9);
  CHECK(cache.reused.size() == 8);
}

REX_TEST_CASE("Without frame tracking no render target is reused", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  cache.track_frames = false;
  fixture.MoveSurfaceEachFrame();
  CHECK(cache.created == 33);
  CHECK(cache.reused.empty());
}

REX_TEST_CASE("A reused render target takes the key of the new EDRAM base",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  cache.frame = 1;
  TestRenderTargetCache::RenderTarget* first =
      fixture.DrawColor(16, ColorRenderTargetFormat::k_8_8_8_8, 720);
  REQUIRE(first != nullptr);
  fixture.DrawCovering();
  cache.frame = 5;
  CHECK(fixture.DrawColor(32, ColorRenderTargetFormat::k_8_8_8_8, 720) == first);
  CHECK(first->GetKey().base_tiles == 32);
  REQUIRE(cache.reused.size() == 1);
  CHECK(cache.reused[0] == std::pair<u32, u32>(16, 32));
  fixture.DrawCovering();
  cache.frame = 6;
  TestRenderTargetCache::RenderTarget* second =
      fixture.DrawColor(16, ColorRenderTargetFormat::k_8_8_8_8, 720);
  REQUIRE(second != nullptr);
  CHECK(second != first);
  CHECK(second->GetKey().base_tiles == 16);
  CHECK(cache.created == 3);
}

REX_TEST_CASE("A render target hit every frame is not reused", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  TestRenderTargetCache::RenderTarget* fixed = nullptr;
  for (u32 f = 0; f < 10; ++f) {
    cache.frame = f + 1;
    // Covering leaves the fixed target unbound and owning no tiles when the moved one misses.
    TestRenderTargetCache::RenderTarget* render_target =
        fixture.DrawColor(16, ColorRenderTargetFormat::k_8_8_8_8, 720);
    REQUIRE(render_target != nullptr);
    if (!f) {
      fixed = render_target;
    } else {
      CHECK(render_target == fixed);
    }
    fixture.DrawCovering();
    REQUIRE(fixture.DrawColor(736 + 16 * f, ColorRenderTargetFormat::k_8_8_8_8, 720) != nullptr);
    fixture.DrawCovering();
  }
  CHECK(fixed->GetKey().base_tiles == 16);
  CHECK(!cache.reused.empty());
  for (const std::pair<u32, u32>& reused : cache.reused) {
    CHECK(reused.first != 16);
  }
}

REX_TEST_CASE("The render target idle the longest is reused first", "[gpu][render_target]") {
  // Both creation orders, each with and without a later hit on the first, so neither the order of
  // the map nor the order of creation decides.
  constexpr std::array<std::array<u32, 2>, 2> kBases{{{16, 32}, {32, 16}}};
  for (const std::array<u32, 2>& bases : kBases) {
    for (bool hit_first : {false, true}) {
      CAPTURE(bases[0], hit_first);
      CacheFixture fixture;
      TestRenderTargetCache& cache = fixture.cache;
      for (u32 f = 0; f < (hit_first ? 3u : 2u); ++f) {
        cache.frame = f + 1;
        REQUIRE(fixture.DrawColor(bases[f & 1], ColorRenderTargetFormat::k_8_8_8_8, 720) !=
                nullptr);
        fixture.DrawCovering();
      }
      // Both are idle at frame 8.
      cache.frame = 8;
      REQUIRE(fixture.DrawColor(48, ColorRenderTargetFormat::k_8_8_8_8, 720) != nullptr);
      REQUIRE(cache.reused.size() == 1);
      CHECK(cache.reused[0] == std::pair<u32, u32>(bases[hit_first ? 1 : 0], 48));
      CHECK(cache.created == 3);
    }
  }
}

REX_TEST_CASE(
    "Transfers between mismatched layouts are skipped only when set, and never from 4x MSAA",
    "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  const auto draw = [&](rex::xenos::MSAASamples samples, ColorRenderTargetFormat format) {
    fixture.samples = samples;
    REQUIRE(fixture.DrawColor(0, format, 720) != nullptr);
    return cache.GetLastUpdateTransfers()[1].size();
  };
  using rex::xenos::MSAASamples;
  constexpr auto k8888 = ColorRenderTargetFormat::k_8_8_8_8;

  draw(MSAASamples::k1X, k8888);
  CHECK(draw(MSAASamples::k2X, k8888) != 0);

  REQUIRE(fixture.settings.skip_layout_mismatch_transfers.Set(true));
  CHECK(draw(MSAASamples::k1X, k8888) == 0);
  // The same layout in another format is a picture the title may read.
  CHECK(draw(MSAASamples::k1X, ColorRenderTargetFormat::k_2_10_10_10) != 0);
  CHECK(draw(MSAASamples::k4X, k8888) != 0);
  CHECK(draw(MSAASamples::k1X, k8888) != 0);
}

namespace {

/** A resolve of a 640x256 area of color render target 0 with a 1280 pixel pitch. */
rex::gpu::draw_state::ResolveRequest ColorResolve(u32 original_base, u32 tile_offset,
                                                  ColorRenderTargetFormat format) {
  rex::gpu::draw_state::ResolveRequest resolve{};
  resolve.color_original_base = original_base;
  resolve.color_edram_info.pitch_tiles = 16;
  resolve.color_edram_info.base_tiles = original_base + tile_offset;
  resolve.color_edram_info.format = static_cast<u32>(format);
  resolve.coordinate_info.edram_offset_x_div_8 = 2;
  resolve.coordinate_info.edram_offset_y_div_8 = 1;
  resolve.coordinate_info.width_div_8 = 640 / 8;
  resolve.height_div_8 = 256 / 8;
  return resolve;
}

}  // namespace

REX_TEST_CASE("A render target is as tall as the title uses, and grows when more is needed",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  constexpr auto k8888 = ColorRenderTargetFormat::k_8_8_8_8;
  // 16 pixels per row of tiles.
  TestRenderTargetCache::RenderTarget* render_target = fixture.DrawColor(100, k8888, 250);
  REQUIRE(render_target != nullptr);
  CHECK(cache.tile_rows == 16);
  CHECK(cache.grown == 0);

  // The same one, with its memory counted again.
  CHECK(fixture.DrawColor(100, k8888, 720) == render_target);
  CHECK(cache.created == 1);
  CHECK(cache.grown == 1);
  CHECK(cache.tile_rows == 45);
  CHECK(cache.GetRenderTargetsHostMemoryUsage() == 2 * kRenderTargetBytes);

  // Not made shorter.
  CHECK(fixture.DrawColor(100, k8888, 16) == render_target);
  CHECK(cache.grown == 1);

  // A clear applied to it may reach further down than the draws.
  std::vector<TestRenderTargetCache::Transfer> transfers;
  CHECK(cache.TakeOwnershipForClear({render_target, {0, 720, 1280, 20}}, transfers));
  CHECK(cache.grown == 2);
  CHECK(cache.tile_rows == 47);
}

REX_TEST_CASE("A render target that stays bound grows with draws that don't use it",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  SetColor(*fixture.regs, 0, 100, ColorRenderTargetFormat::k_8_8_8_8);
  SetColor(*fixture.regs, 1, 1000, ColorRenderTargetFormat::k_8_8_8_8);
  REQUIRE(fixture.Draw(250, 0xFF));
  CHECK(cache.created == 2);

  // Only the first one is drawn to.
  REQUIRE(fixture.Draw(720, 0xF));
  CHECK(cache.grown == 2);
  CHECK(cache.tile_rows == 45);

  // Neither is.
  REQUIRE(fixture.Draw(736, 0));
  CHECK(cache.grown == 4);
  CHECK(cache.tile_rows == 46);
}

REX_TEST_CASE("A resolve source is the one render target that owns all of it",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  constexpr auto k8888 = ColorRenderTargetFormat::k_8_8_8_8;
  TestRenderTargetCache::RenderTarget* render_target = fixture.DrawColor(100, k8888, 720);
  REQUIRE(render_target != nullptr);

  // 3 rows of 16 tiles and 2 tiles, of 80x16 pixels each.
  auto resolve = ColorResolve(100, 3 * 16 + 2, k8888);
  const auto source = cache.FindResolveSource(resolve);
  REQUIRE(source);
  CHECK(source->render_target == render_target);
  CHECK(source->x == 2 * 80 + 16);
  CHECK(source->y == 3 * 16 + 8);

  SECTION("another format") {
    CHECK_FALSE(cache.FindResolveSource(
        ColorResolve(100, 3 * 16 + 2, ColorRenderTargetFormat::k_2_10_10_10)));
  }
  SECTION("another pitch") {
    resolve.color_edram_info.pitch_tiles = 32;
    CHECK_FALSE(cache.FindResolveSource(resolve));
  }
  SECTION("another sample count") {
    resolve.color_edram_info.msaa_samples = rex::xenos::MSAASamples::k2X;
    CHECK_FALSE(cache.FindResolveSource(resolve));
  }
  SECTION("past the right edge") {
    resolve.coordinate_info.width_div_8 = 1280 / 8;
    CHECK_FALSE(cache.FindResolveSource(resolve));
  }
  SECTION("a part owned by another render target") {
    REQUIRE(fixture.DrawColor(100 + 10 * 16, ColorRenderTargetFormat::k_2_10_10_10, 16));
    CHECK_FALSE(cache.FindResolveSource(resolve));
  }
}

REX_TEST_CASE("A render target owns a rectangle if it owns every row of tiles it touches",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  // 16 tiles of 80x16 pixels a row, around the end of EDRAM.
  TestRenderTargetCache::RenderTarget* render_target =
      fixture.DrawColor(2048 - 16 * 16, ColorRenderTargetFormat::k_8_8_8_8, 720);
  REQUIRE(render_target != nullptr);
  CHECK(cache.IsOwnerOfRectangle({render_target, {0, 0, 1280, 720}}));
  CHECK_FALSE(cache.IsOwnerOfRectangle({render_target, {0, 0, 1280, 736}}));
  CHECK_FALSE(cache.IsOwnerOfRectangle({render_target, {0, 0, 0, 720}}));

  // The rows from 320 to 352.
  REQUIRE(fixture.DrawColor(4 * 16, ColorRenderTargetFormat::k_2_10_10_10, 32));
  CHECK(cache.IsOwnerOfRectangle({render_target, {0, 0, 1280, 320}}));
  CHECK_FALSE(cache.IsOwnerOfRectangle({render_target, {0, 319, 8, 2}}));
  CHECK(cache.IsOwnerOfRectangle({render_target, {0, 352, 1280, 8}}));
}

REX_TEST_CASE("A clear through a 4x view goes to the render target that holds the memory",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  constexpr auto k8888 = ColorRenderTargetFormat::k_8_8_8_8;
  constexpr auto kFormat = static_cast<u32>(k8888);
  // Pixels of the view are 2 pixels wide in a surface with fewer samples.
  const TestRenderTargetCache::Transfer::Rectangle view{40, 8, 80, 16};

  SECTION("1x, further down") {
    auto* render_target = fixture.DrawColor(100, k8888, 720);
    const auto target = cache.FindClearThrough4xViewTarget(100 + 3 * 16, 16, view, false, kFormat);
    REQUIRE(target);
    CHECK(target->render_target == render_target);
    CHECK(target->rectangle.x_pixels == 80);
    CHECK(target->rectangle.y_pixels == 3 * 16 + 16);
    CHECK(target->rectangle.width_pixels == 160);
    CHECK(target->rectangle.height_pixels == 32);
  }
  SECTION("2x") {
    fixture.samples = rex::xenos::MSAASamples::k2X;
    auto* render_target = fixture.DrawColor(100, k8888, 720);
    const auto target = cache.FindClearThrough4xViewTarget(100, 16, view, false, kFormat);
    REQUIRE(target);
    CHECK(target->render_target == render_target);
    CHECK(target->rectangle.x_pixels == 80);
    CHECK(target->rectangle.y_pixels == 8);
    CHECK(target->rectangle.height_pixels == 16);
  }
  SECTION("no render target with the rows of the view") {
    REQUIRE(fixture.DrawColor(100, k8888, 720));
    CHECK_FALSE(cache.FindClearThrough4xViewTarget(101, 16, view, false, kFormat));
    CHECK_FALSE(cache.FindClearThrough4xViewTarget(100, 32, view, false, kFormat));
    CHECK_FALSE(cache.FindClearThrough4xViewTarget(100, 2, view, false, kFormat));
  }
  SECTION("past the end of the render target") {
    REQUIRE(fixture.DrawColor(100, k8888, 720));
    CHECK_FALSE(cache.FindClearThrough4xViewTarget(100, 16, {0, 0, 640, 8192}, false, kFormat));
  }
}

REX_TEST_CASE("A clear through a 4x view returns the memory to its surface",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  constexpr auto k8888 = ColorRenderTargetFormat::k_8_8_8_8;
  auto* surface = fixture.DrawColor(100, k8888, 256);
  fixture.samples = rex::xenos::MSAASamples::k4X;
  // The same tiles with 4x MSAA: 640 pixels of 2 samples are 16 tiles.
  SetColor(*fixture.regs, 0, 100, k8888);
  REQUIRE(fixture.Draw(128, 0xF));
  std::vector<TestRenderTargetCache::Transfer> transfers;

  SECTION("whole tiles need no transfer") {
    const auto target = cache.FindClearThrough4xViewTarget(100, 16, {0, 0, 640, 64}, false,
                                                           static_cast<u32>(k8888));
    REQUIRE(target);
    CHECK(target->render_target == surface);
    cache.frame = 7;
    cache.TakeOwnershipForClear(*target, transfers);
    CHECK(transfers.empty());
    CHECK(surface->GetLastUseFrame() == 7);
    // The owner now.
    CHECK(cache.FindClearThrough4xViewTarget(100, 16, {0, 0, 640, 64}, true, 0)->render_target ==
          surface);
  }
  SECTION("the rest of a partly cleared tile is transferred") {
    const auto target =
        cache.FindClearThrough4xViewTarget(100, 16, {0, 0, 640, 4}, false, static_cast<u32>(k8888));
    REQUIRE(target);
    cache.TakeOwnershipForClear(*target, transfers);
    REQUIRE(transfers.size() == 1);
    CHECK(transfers[0].start_tiles == 100);
    CHECK(transfers[0].end_tiles == 116);
  }
}
