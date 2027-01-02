/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <cstdint>
#include <format>
#include <iterator>
#include <utility>

#include <rex/assert.h>
#include <rex/chrono.h>
#include <rex/platform/perf.h>
#include "gpu/xenos/pipeline/texture/cache.h"
#include "gpu/xenos/frame_dump.h"
#include "gpu/xenos/frame_events.h"
#include <rex/xenos/texture.h>
#include <rex/xenos/register.h>
#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include <rex/logging/log_category.h>
#include <rex/math.h>
#include <rex/bit.h>

namespace rex::gpu {

// Order matches LoadShaderIndex.
const TextureCache::LoadShaderInfo TextureCache::kLoadShaderInfo[kLoadShaderCount] = {
    {3, 4, 1, 4}, {4, 4, 2, 4}, {4, 4, 4, 3}, {4, 4, 8, 2}, {4, 4, 16, 1}, {4, 4, 2, 4},
    {4, 4, 2, 4}, {4, 4, 4, 4}, {4, 4, 2, 4}, {4, 4, 2, 4}, {4, 4, 2, 4},  {4, 4, 4, 4},
    {4, 4, 4, 3}, {4, 4, 8, 3}, {4, 4, 4, 3}, {4, 4, 8, 3}, {4, 4, 8, 3},  {4, 4, 8, 3},
    {4, 4, 8, 3}, {4, 4, 8, 3}, {4, 4, 2, 4}, {4, 4, 2, 4}, {4, 4, 4, 3},  {4, 4, 4, 3},
    {4, 4, 8, 2}, {4, 4, 8, 2}, {4, 4, 4, 2}, {4, 4, 4, 1}, {4, 4, 4, 1},  {4, 4, 2, 1},
    {4, 4, 1, 2}, {4, 4, 2, 2}, {4, 4, 2, 2}, {4, 4, 1, 2}, {4, 4, 2, 2},  {4, 4, 4, 3},
    {4, 4, 4, 3},
};

TextureCache::TextureCache(const xenos::RegisterFile& register_file, const XenosSettings& settings,
                           SharedMemory& shared_memory, u32 draw_resolution_scale_x,
                           u32 draw_resolution_scale_y)
    : register_file_(register_file),
      settings_(settings),
      shared_memory_(shared_memory),
      draw_resolution_scale_x_(draw_resolution_scale_x),
      draw_resolution_scale_y_(draw_resolution_scale_y) {
  REX_ASSERT(draw_resolution_scale_x >= 1);
  REX_ASSERT(draw_resolution_scale_x <= kMaxDrawResolutionScaleAlongAxis);
  REX_ASSERT(draw_resolution_scale_y >= 1);
  REX_ASSERT(draw_resolution_scale_y <= kMaxDrawResolutionScaleAlongAxis);

  if (draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1) {
    constexpr u32 kScaledResolvePageDwordCount = SharedMemory::kBufferSize / 4096 / 32;
    scaled_resolve_pages_ = std::make_unique<u32[]>(kScaledResolvePageDwordCount);
    std::memset(scaled_resolve_pages_l2_, 0, sizeof(scaled_resolve_pages_l2_));
    scaled_resolve_global_watch_handle_ =
        shared_memory.RegisterGlobalWatch(ScaledResolveGlobalWatchCallbackThunk, this);
  }
}

TextureCache::~TextureCache() {
  DestroyAllTextures(true);

  if (scaled_resolve_global_watch_handle_) {
    GetSharedMemory().UnregisterGlobalWatch(scaled_resolve_global_watch_handle_);
  }
}

bool TextureCache::GetConfigDrawResolutionScale(u32 requested_x, u32 requested_y, u32& x_out,
                                                u32& y_out) {
  u32 config_x = std::max(UINT32_C(1), requested_x);
  u32 config_y = std::max(UINT32_C(1), requested_y);
  u32 clamped_x = std::min(kMaxDrawResolutionScaleAlongAxis, config_x);
  u32 clamped_y = std::min(kMaxDrawResolutionScaleAlongAxis, config_y);
  x_out = clamped_x;
  y_out = clamped_y;
  return clamped_x == config_x && clamped_y == config_y;
}

void TextureCache::ClearCache() {
  DestroyAllTextures();
}

void TextureCache::CompletedSubmissionUpdated(u64 completed_submission_index) {
  u64 current_time = rex::Clock::QueryHostUptimeMillis();
  // The render to texture limit is included in the soft and hard limits at 1x.
  u32 limit_scaled_resolve_add_mb = settings_.texture_cache_memory_limit_render_to_texture.Get() *
                                    (GetDrawResolutionScaleX() * GetDrawResolutionScaleY() - 1);
  u32 limit_soft_mb = settings_.texture_cache_memory_limit_soft.Get() + limit_scaled_resolve_add_mb;
  u32 limit_hard_mb = settings_.texture_cache_memory_limit_hard.Get() + limit_scaled_resolve_add_mb;
  u32 limit_soft_lifetime = settings_.texture_cache_memory_limit_soft_lifetime.Get() * 1000;
  bool destroyed_any = false;
  while (texture_used_first_ != nullptr) {
    u64 total_host_memory_usage_mb =
        (textures_total_host_memory_usage_ + ((UINT32_C(1) << 20) - 1)) >> 20;
    bool limit_hard_exceeded = total_host_memory_usage_mb > limit_hard_mb;
    if (total_host_memory_usage_mb <= limit_soft_mb && !limit_hard_exceeded) {
      break;
    }
    Texture* texture = texture_used_first_;
    if (texture->GetLastUsageSubmissionIndex() > completed_submission_index) {
      break;
    }
    if (!limit_hard_exceeded &&
        (texture->GetLastUsageTime() + limit_soft_lifetime) > current_time) {
      break;
    }
    if (!destroyed_any) {
      destroyed_any = true;
      // Bindings may reference the destroyed texture, so reset them.
      ResetTextureBindings();
    }
    auto found_texture_it = textures_.find(texture->GetKey());
    REX_ASSERT(found_texture_it != textures_.end());
    if (found_texture_it != textures_.end()) {
      REX_ASSERT(found_texture_it->second.get() == texture);
      TextureLookupMemoEntry& memo = GetTextureLookupMemoEntry(texture->GetKey());
      if (memo.texture == texture) {
        memo.texture = nullptr;
      }
      textures_.erase(found_texture_it);
    }
  }
  if (destroyed_any) {
    REX_PROFILE_PLOT("gpu/texture_cache/textures", textures_.size());
  }
}

void TextureCache::BeginSubmission(u64 new_submission_index) {
  REX_ASSERT(new_submission_index > current_submission_index_);
  current_submission_index_ = new_submission_index;
  current_submission_time_ = rex::Clock::QueryHostUptimeMillis();
}

void TextureCache::BeginFrame() {
  ResetTextureBindings();
}

void TextureCache::MarkRangeAsResolved(u32 start_unscaled, u32 length_unscaled) {
  if (length_unscaled == 0) {
    return;
  }
  start_unscaled &= 0x1FFFFFFF;
  length_unscaled = std::min(length_unscaled, 0x20000000 - start_unscaled);

  if (IsDrawResolutionScaled()) {
    u32 page_first = start_unscaled >> 12;
    u32 page_last = (start_unscaled + length_unscaled - 1) >> 12;
    u32 block_first = page_first >> 5;
    u32 block_last = page_last >> 5;
    auto watch_lock = GetSharedMemory().AcquireLock();
    for (u32 i = block_first; i <= block_last; ++i) {
      u32 add_bits = UINT32_MAX;
      if (i == block_first) {
        add_bits &= ~((UINT32_C(1) << (page_first & 31)) - 1);
      }
      if (i == block_last && (page_last & 31) != 31) {
        add_bits &= (UINT32_C(1) << ((page_last & 31) + 1)) - 1;
      }
      scaled_resolve_pages_[i] |= add_bits;
      scaled_resolve_pages_l2_[i >> 6] |= UINT64_C(1) << (i & 63);
    }
  }

  // Toggling a texture between scaled and unscaled relies on this invalidation.
  GetSharedMemory().RangeWrittenByGPU(start_unscaled, length_unscaled);
}

u32 TextureCache::GuestToHostSwizzle(u32 guest_swizzle, u32 host_format_swizzle) {
  u32 host_swizzle = 0;
  for (u32 i = 0; i < 4; ++i) {
    u32 guest_swizzle_component = (guest_swizzle >> (3 * i)) & 0b111;
    u32 host_swizzle_component;
    if (guest_swizzle_component >= xenos::REXGPU_SWIZZLE_0) {
      // Swizzle values 6 and 7 are invalid on the host, so map them to 4 (0) and 5 (1).
      host_swizzle_component = guest_swizzle_component & 0b101;
    } else {
      host_swizzle_component = (host_format_swizzle >> (3 * guest_swizzle_component)) & 0b111;
    }
    host_swizzle |= host_swizzle_component << (3 * i);
  }
  return host_swizzle;
}

u32 TextureCache::ExchangeRedBlueInSwizzle(u32 host_swizzle) {
  u32 exchanged_swizzle = 0;
  for (u32 i = 0; i < 4; ++i) {
    u32 component = (host_swizzle >> (3 * i)) & 0b111;
    if (component == xenos::REXGPU_SWIZZLE_R) {
      component = xenos::REXGPU_SWIZZLE_B;
    } else if (component == xenos::REXGPU_SWIZZLE_B) {
      component = xenos::REXGPU_SWIZZLE_R;
    }
    exchanged_swizzle |= component << (3 * i);
  }
  return exchanged_swizzle;
}

bool TextureCache::PrepareTextureLoad(Texture& texture, PendingTextureLoad& pending_load_out,
                                      PendingSharedMemoryRange* pending_ranges_out,
                                      size_t& pending_range_count_out) {
  u32 outdated_mask = texture.GetOutdatedMask();
  if (!outdated_mask) {
    return false;
  }

  bool base_outdated = false;
  bool mips_outdated = false;
  {
    auto watch_lock = GetSharedMemory().AcquireLock();
    if (outdated_mask & Texture::kOutdatedBitBase) {
      base_outdated = texture.IsBaseOutdated(watch_lock);
    }
    if (outdated_mask & Texture::kOutdatedBitMips) {
      mips_outdated = texture.IsMipsOutdated(watch_lock);
    }
  }
  if (!base_outdated && !mips_outdated) {
    return false;
  }
  if (texture.IsRedBlueExchanged()) {
    // The views are for all levels, and a load does not exchange.
    base_outdated = texture.GetGuestBaseSize() != 0;
    mips_outdated = texture.GetGuestMipsSize() != 0;
  }

  pending_load_out.texture = &texture;
  pending_load_out.load_base = base_outdated;
  pending_load_out.load_mips = mips_outdated;
  pending_range_count_out = 0;

  TextureKey texture_key = texture.GetKey();
  if (base_outdated) {
    PendingSharedMemoryRange pending_range;
    pending_range.start = texture_key.base_page << 12;
    pending_range.length =
        static_cast<u32>(rex::RoundUpPow2(texture.GetGuestBaseSize(), UINT32_C(16)));
    pending_ranges_out[pending_range_count_out++] = pending_range;
  }
  if (mips_outdated) {
    PendingSharedMemoryRange pending_range;
    pending_range.start = texture_key.mip_page << 12;
    pending_range.length =
        static_cast<u32>(rex::RoundUpPow2(texture.GetGuestMipsSize(), UINT32_C(16)));
    pending_ranges_out[pending_range_count_out++] = pending_range;
  }

  return true;
}

bool TextureCache::CommitPreparedTextureLoad(const PendingTextureLoad& pending_load) {
  REX_PROFILE_SCOPE("gpu");
  if (!pending_load.texture || (!pending_load.load_base && !pending_load.load_mips)) {
    return true;
  }

  Texture& texture = *pending_load.texture;
  TextureKey texture_key = texture.GetKey();
  if (texture_key.scaled_resolve) {
    // Padding not yet touched by a resolve counts in the texture size, so it must be resident.
    if (pending_load.load_base &&
        !CommitScaledResolveMemory(texture_key.base_page << 12, texture.GetGuestBaseSize(), 4)) {
      return false;
    }
    if (pending_load.load_mips &&
        !CommitScaledResolveMemory(texture_key.mip_page << 12, texture.GetGuestMipsSize(), 4)) {
      return false;
    }
  }

  // Skip reloading data that is unchanged since the last load: the texture
  // was invalidated, but the guest data it was loaded from is the same (a CPU
  // write invalidates the 256 KB around it, and with it unrelated textures).
  // Known from the shared memory content fingerprints, which the upload just
  // refreshed; only available for data uploaded from guest memory, never for
  // GPU-written data or scaled resolves.
  bool load_base = pending_load.load_base;
  bool load_mips = pending_load.load_mips;
  u64 base_hash = 0, mips_hash = 0;
  if (!texture_key.scaled_resolve) {
    if (load_base &&
        GetSharedMemory().GetRangeContentHash(texture_key.base_page << 12,
                                              texture.GetGuestBaseSize(), base_hash) &&
        base_hash && base_hash == texture.base_content_hash) {
      load_base = false;
    }
    if (load_mips &&
        GetSharedMemory().GetRangeContentHash(texture_key.mip_page << 12,
                                              texture.GetGuestMipsSize(), mips_hash) &&
        mips_hash && mips_hash == texture.mips_content_hash) {
      load_mips = false;
    }
  }
  if (load_base || load_mips) {
    if (!LoadHostTextureDataFromResidentMemory(texture, load_base, load_mips)) {
      // Unknown what the texture holds now.
      texture.base_content_hash = 0;
      texture.mips_content_hash = 0;
      return false;
    }
    CountFrameEvent(g_frame_events.texture_loads);
    if ((g_frame_dump.IsActive() || g_frame_events.is_host_perf_logged) &&
        ((load_base && GetSharedMemory().IsRangeGPUWritten(texture_key.base_page << 12,
                                                           texture.GetGuestBaseSize())) ||
         (load_mips && GetSharedMemory().IsRangeGPUWritten(texture_key.mip_page << 12,
                                                           texture.GetGuestMipsSize())))) {
      CountFrameEvent(g_frame_events.texture_loads_gpu_written);
      if (g_frame_dump.IsActive()) {
        ++g_frame_dump.totals.texture_loads;
        g_frame_dump.AddEvent(std::format(
            "  texture load of GPU-written data: base {:08X} mips {:08X}, {}x{}x{} pitch {}, "
            "format {}, endian {}, {}{}{} mip levels{}{}",
            u32{texture_key.base_page} << 12, u32{texture_key.mip_page} << 12,
            texture_key.GetWidth(), texture_key.GetHeight(), texture_key.GetDepthOrArraySize(),
            texture_key.pitch << 5, static_cast<u32>(texture_key.format),
            static_cast<u32>(texture_key.endianness), texture_key.tiled ? "tiled, " : "",
            texture_key.packed_mips ? "packed mips, " : "", texture_key.mip_max_level + 1,
            texture_key.signed_separate ? ", signed" : "",
            texture_key.scaled_resolve ? ", scaled" : ""));
      }
    }
    REX_PERF_INC("textures_loaded");
    REX_PERF_ADD("texture_load_bytes", i64{load_base ? texture.GetGuestBaseSize() : 0u} +
                                           i64{load_mips ? texture.GetGuestMipsSize() : 0u});
    if (load_base) {
      texture.base_content_hash = base_hash;
    }
    if (load_mips) {
      texture.mips_content_hash = mips_hash;
    }
    // Loaded from memory again after a red/blue-exchanging direct resolve.
    texture.SetRedBlueExchanged(false);
    // Levels a resolve may be copied to directly later.
    AddDirectResolveCandidate(texture);
  } else {
    CountFrameEvent(g_frame_events.texture_loads_skipped);
  }

  // Scaled resolves are watched too, to detect CPU reuse of the memory.
  // Only what was requested: a CPU write may have invalidated the other part since.
  bool raced;
  {
    const ScopeGuard watch_lock = GetSharedMemory().AcquireLock();
    texture.UpdateAndWatch(watch_lock, pending_load.load_base, pending_load.load_mips);
    raced = (pending_load.load_base && texture.IsBaseOutdated(watch_lock)) ||
            (pending_load.load_mips && texture.IsMipsOutdated(watch_lock));
  }
  if (raced) {
    ++raced_texture_loads_;
    // Small textures race often. Large ones, such as the glyphs of a font, are always logged.
    if (texture_key.GetWidth() >= 256 || texture_key.GetHeight() >= 256 ||
        raced_texture_loads_ <= 50 || raced_texture_loads_ % 1000 == 0) {
      REXGPU_INFO(
          "Texture written by the CPU while loading ({} so far), will load it again: base {:08X}, "
          "{}x{}, {}",
          raced_texture_loads_, texture_key.base_page << 12, texture_key.GetWidth(),
          texture_key.GetHeight(), xenos::FormatInfo::Get(texture_key.format)->name);
    }
  }
  texture.LogAction("Loaded");

  return true;
}

bool TextureCache::GetTexturesWatchingRange(u32 start, u32 length,
                                            std::vector<std::pair<Texture*, bool>>& textures_out) {
  textures_out.clear();
  bool only_textures = true;
  GetSharedMemory().ForEachWatchedRange(
      start, length,
      [&](SharedMemory::WatchCallback callback, void* context, void* /*data*/, u64 argument) {
        if (callback != WatchCallback) {
          only_textures = false;
          return;
        }
        const std::pair<Texture*, bool> entry(static_cast<Texture*>(context), argument != 0);
        if (std::ranges::find(textures_out, entry) == textures_out.end()) {
          textures_out.push_back(entry);
        }
      });
  return only_textures;
}

void TextureCache::GetDirectResolveLevels(const Texture& texture,
                                          std::vector<std::pair<u32, u32>>& levels_out) const {
  levels_out.clear();
  const TextureKey& key = texture.GetKey();
  if ((key.scaled_resolve != 0) != IsDrawResolutionScaled() ||
      key.dimension != xenos::DataDimension::k2DOrStacked || key.depth_or_array_size_minus_1 ||
      key.signed_separate || !key.tiled || !IsDirectResolveFormat(key.format)) {
    return;
  }
  const xenos::GuestTextureLayout& layout = texture.GetGuestLayout();
  if (layout.packed_level == 0) {
    return;
  }
  if (key.base_page) {
    levels_out.emplace_back(key.base_page, 0);
  }
  if (key.mip_page) {
    for (u32 level = 1; level <= key.mip_max_level && level < layout.packed_level; ++level) {
      const u32 offset = layout.mip_offsets_bytes[level];
      if (!(offset & 0xFFF)) {
        levels_out.emplace_back(key.mip_page + (offset >> 12), level);
      }
    }
  }
}

void TextureCache::AddDirectResolveCandidate(Texture& texture) {
  std::vector<std::pair<u32, u32>> direct_levels;
  GetDirectResolveLevels(texture, direct_levels);
  for (const auto& [page, level] : direct_levels) {
    auto& candidates = direct_resolve_candidates_[page];
    const std::pair<Texture*, u32> candidate(&texture, level);
    if (std::ranges::find(candidates, candidate) == candidates.end()) {
      candidates.push_back(candidate);
    }
  }
}

void TextureCache::RemoveDirectResolveCandidate(const Texture& texture) {
  std::erase_if(direct_resolve_candidates_, [&texture](auto& page) {
    std::erase_if(page.second, [&](const auto& candidate) { return candidate.first == &texture; });
    return page.second.empty();
  });
  const auto is_texture = [&texture](const DirectResolveTarget& target) {
    return target.texture == &texture;
  };
  std::erase_if(direct_resolve_targets_, is_texture);
  std::erase_if(direct_resolve_last_targets_, is_texture);
}

bool TextureCache::PrepareDirectResolve(const draw_state::ResolveRequest& resolve_info, u32 width,
                                        u32 height) {
  direct_resolve_targets_.clear();
  if (!width || !height) {
    return false;
  }
  const xenos::reg::RB_COPY_DEST_INFO dest_info = resolve_info.copy_dest_info;
  // Depth resolves store their (unnamed in ColorFormat) depth format, 23.
  const auto texture_format = static_cast<xenos::TextureFormat>(dest_info.copy_dest_format);
  if (!IsDirectResolveFormat(texture_format) || dest_info.copy_dest_exp_bias ||
      dest_info.copy_dest_array || (resolve_info.copy_dest_base & 0xFFF)) {
    return false;
  }
  const bool rb_swap = dest_info.copy_dest_swap != 0;
  const u32 dest_x = static_cast<u32>(resolve_info.copy_dest_coordinate_info.offset_x_div_8)
                     << xenos::kResolveAlignmentPixelsLog2;
  const u32 dest_y = static_cast<u32>(resolve_info.copy_dest_coordinate_info.offset_y_div_8)
                     << xenos::kResolveAlignmentPixelsLog2;
  const u32 dest_pitch =
      static_cast<u32>(resolve_info.copy_dest_coordinate_info.pitch_aligned_div_32)
      << xenos::kTextureTileWidthHeightLog2;
  const u32 bytes_per_texel = xenos::FormatInfo::Get(texture_format)->GetBytesPerBlock();
  // Textures made of the destination, or, with none there, the base level of
  // the textures the previous direct resolve wrote, if the destination is a
  // row further down in them (tile rows of 32 for tiled textures).
  std::vector<std::pair<Texture*, u32>> continued;
  u32 continued_rows = 0;
  const std::vector<std::pair<Texture*, u32>>* candidates = nullptr;
  const u32 dest_address = resolve_info.copy_dest_base & 0x1FFFFFFF;
  auto candidates_it = direct_resolve_candidates_.find(dest_address >> 12);
  if (candidates_it != direct_resolve_candidates_.end()) {
    candidates = &candidates_it->second;
  } else {
    for (const DirectResolveTarget& last : direct_resolve_last_targets_) {
      if (last.level) {
        continue;
      }
      const TextureKey& key = last.texture->GetKey();
      const u32 base_address = key.base_page << 12;
      const u32 row_pitch = last.texture->GetGuestLayout().base.row_pitch_bytes;
      // Only tiled textures are candidates.
      const u32 row_group = row_pitch << xenos::kTextureTileWidthHeightLog2;
      if (!row_group || dest_address <= base_address || (dest_address - base_address) % row_group) {
        continue;
      }
      const u32 rows = (dest_address - base_address) / row_pitch;
      if (rows >= key.GetHeight() || (!continued.empty() && rows != continued_rows)) {
        continue;
      }
      continued_rows = rows;
      continued.emplace_back(last.texture, 0);
    }
    if (continued.empty()) {
      return false;
    }
    candidates = &continued;
  }
  for (const auto& [texture, level] : *candidates) {
    const TextureKey& key = texture->GetKey();
    const xenos::GuestTextureLayout& layout = texture->GetGuestLayout();
    const u32 level_width = std::max(key.GetWidth() >> level, u32{1});
    const u32 level_height = std::max(key.GetHeight() >> level, u32{1});
    const u32 target_y = dest_y + continued_rows;
    if (key.format != texture_format ||
        static_cast<u32>(key.endianness) != static_cast<u32>(dest_info.copy_dest_endian) ||
        (level ? layout.mips[level] : layout.base).row_pitch_bytes !=
            dest_pitch * bytes_per_texel ||
        dest_x >= level_width || target_y >= level_height ||
        (key.mip_max_level && !settings_.resolve_direct_mip_chains.Get())) {
      continue;
    }
    DirectResolveTarget target;
    target.texture = texture;
    target.level = level;
    target.x = dest_x;
    target.y = target_y;
    target.width = std::min(width, level_width - dest_x);
    target.height = std::min(height, level_height - target_y);
    const bool whole_level =
        !dest_x && !target_y && target.width == level_width && target.height == level_height;
    if (key.mip_max_level) {
      // One level of several: the others must hold valid data. Red and blue
      // are exchanged (or not) for the whole image; a resolve of the whole
      // base level may change that, on the assumption that the game makes
      // the smaller levels from it next (a mip chain rendered every frame).
      if (texture->GetOutdatedMask() ||
          (texture->IsRedBlueExchanged() != rb_swap && !(whole_level && !level))) {
        continue;
      }
    } else if (!whole_level &&
               (texture->GetOutdatedMask() || texture->IsRedBlueExchanged() != rb_swap)) {
      // The rest of the texture must hold valid data in the same red / blue
      // order.
      continue;
    }
    direct_resolve_targets_.push_back(target);
  }
  return !direct_resolve_targets_.empty();
}

TextureCache::DirectResolveDependents TextureCache::GetOtherDirectResolveDependents(
    const draw_state::ResolveRequest& resolve_info) {
  // Anything else holding data loaded from this memory needs the memory
  // written (which makes it reload).
  if (!GetTexturesWatchingRange(resolve_info.copy_dest_extent_start,
                                resolve_info.copy_dest_extent_length, direct_resolve_watchers_)) {
    return DirectResolveDependents::kRelated;
  }
  const u32 dest_page = (resolve_info.copy_dest_base & 0x1FFFFFFF) >> 12;
  const auto dest_format =
      static_cast<xenos::TextureFormat>(resolve_info.copy_dest_info.copy_dest_format);
  auto dependents = DirectResolveDependents::kNone;
  for (const auto& [texture, is_mip] : direct_resolve_watchers_) {
    const auto is_texture = [watcher = texture](const DirectResolveTarget& target) {
      return target.texture == watcher;
    };
    if (std::ranges::any_of(direct_resolve_targets_, is_texture)) {
      continue;
    }
    const TextureKey& key = texture->GetKey();
    if (is_mip || key.base_page == dest_page ||
        (key.format == dest_format &&
         key.pitch == resolve_info.copy_dest_coordinate_info.pitch_aligned_div_32)) {
      return DirectResolveDependents::kRelated;
    }
    dependents = DirectResolveDependents::kUnrelated;
  }
  return dependents;
}

void TextureCache::FinishDirectResolve(const draw_state::ResolveRequest& resolve_info,
                                       bool is_memory_written) {
  SharedMemory& shared_memory = GetSharedMemory();
  if (!is_memory_written) {
    if (IsDrawResolutionScaled()) {
      // Writing the memory is also what marks it as holding a scaled picture. Without that, the
      // textures would be looked up as unscaled ones.
      MarkRangeAsResolved(resolve_info.copy_dest_extent_start,
                          resolve_info.copy_dest_extent_length);
    }
    shared_memory.InvalidateWatchesInRange(resolve_info.copy_dest_extent_start,
                                           resolve_info.copy_dest_extent_length);
  }
  for (const DirectResolveTarget& target : direct_resolve_targets_) {
    Texture& texture = *target.texture;
    // Every page must be valid, or a CPU write to it goes unnoticed and the texture is loaded.
    const std::pair<u32, u32> ranges[] = {
        {texture.GetKey().base_page << 12, texture.GetGuestBaseSize()},
        {texture.GetKey().mip_page << 12, texture.GetGuestMipsSize()}};
    if (!shared_memory.RequestRanges(ranges, std::size(ranges))) {
      REXGPU_ERROR("Failed to request the memory of a texture that a resolve was copied to");
    }
    // Only the part written: a CPU write may have invalidated the other one.
    (target.level ? texture.mips_content_hash : texture.base_content_hash) = 0;
    texture.SetRedBlueExchanged(resolve_info.copy_dest_info.copy_dest_swap != 0);
    // Outdated before, or made so by the write to memory: up to date now.
    texture.UpdateAndWatch(shared_memory.AcquireLock(), !target.level, target.level != 0);
  }
  direct_resolve_last_targets_ = std::exchange(direct_resolve_targets_, {});
}

void TextureCache::RequestTextures(u32 used_texture_mask) {
  const auto& regs = GetRegisterFile();

  // Plain load first: the flag is rarely set, and the exchange is a locked instruction.
  if (texture_became_outdated_.load(std::memory_order_relaxed) &&
      texture_became_outdated_.exchange(false, std::memory_order_acquire)) {
    REX_PERF_INC("texture_binding_resets");
    texture_bindings_outdated_check_ = UINT32_MAX;
  }
  u32 outdated_check = used_texture_mask & texture_bindings_outdated_check_;
  texture_bindings_outdated_check_ &= ~used_texture_mask;

  u32 bindings_changed = 0;
  // Up to two textures per binding and two ranges per texture.
  PendingTextureLoad pending_texture_loads[2 * xenos::kTextureFetchConstantCount];
  size_t pending_texture_load_count = 0;
  PendingSharedMemoryRange pending_shared_memory_ranges[4 * xenos::kTextureFetchConstantCount];
  size_t pending_shared_memory_range_count = 0;
  auto queue_pending_texture_load = [&](Texture* texture) {
    if (texture == nullptr) {
      return;
    }
    for (size_t i = 0; i < pending_texture_load_count; ++i) {
      if (pending_texture_loads[i].texture == texture) {
        return;
      }
    }
    REX_ASSERT(pending_texture_load_count < std::size(pending_texture_loads));
    REX_ASSERT(pending_shared_memory_range_count + 2 <= std::size(pending_shared_memory_ranges));
    size_t pending_range_count = 0;
    if (!PrepareTextureLoad(*texture, pending_texture_loads[pending_texture_load_count],
                            pending_shared_memory_ranges + pending_shared_memory_range_count,
                            pending_range_count)) {
      return;
    }
    ++pending_texture_load_count;
    pending_shared_memory_range_count += pending_range_count;
  };
  {
    REX_PROFILE_SCOPE("gpu");
    u32 index = 0;
    u32 in_sync_check = outdated_check & texture_bindings_in_sync_;
    while (rex::bit_scan_forward(in_sync_check, &index)) {
      in_sync_check &= ~(UINT32_C(1) << index);
      if (IsTextureBindingOutdated(texture_bindings_[index])) {
        texture_bindings_in_sync_ &= ~(UINT32_C(1) << index);
      }
    }
    u32 textures_remaining = used_texture_mask & ~texture_bindings_in_sync_;
    while (rex::bit_scan_forward(textures_remaining, &index)) {
      u32 index_bit = UINT32_C(1) << index;
      textures_remaining &= ~index_bit;
      TextureBinding& binding = texture_bindings_[index];
      xenos::TextureFetch fetch = regs.GetTextureFetch(index);
      TextureKey old_key = binding.key;
      u32 old_integer_scale_bits = binding.integer_scale_bits;
      u8 old_swizzled_signs = binding.swizzled_signs;
      Texture* old_texture = binding.texture;
      Texture* old_texture_signed = binding.texture_signed;
      bool outdated = (outdated_check & index_bit) && IsTextureBindingOutdated(binding);
      GetTextureKeyFromFetchConstant(fetch, binding.key, &binding.swizzled_signs);
      texture_bindings_in_sync_ |= index_bit;
      if (!binding.key.is_valid) {
        if (old_key.is_valid) {
          bindings_changed |= index_bit;
        }
        binding.Reset();
        continue;
      }
      u32 old_host_swizzle = binding.host_swizzle;
      binding.host_swizzle = GuestToHostSwizzle(fetch.swizzle, GetHostFormatSwizzle(binding.key));
      binding.integer_scale_bits = GetIntegerScaleBits(
          fetch.format, fetch.num_format, binding.host_swizzle, binding.swizzled_signs);

      bool key_changed = binding.key != old_key;
      bool any_sign_was_not_signed = xenos::HasNonSignedComponent(old_swizzled_signs);
      bool any_sign_was_signed = xenos::HasSignedComponent(old_swizzled_signs);
      bool any_sign_is_not_signed = xenos::HasNonSignedComponent(binding.swizzled_signs);
      bool any_sign_is_signed = xenos::HasSignedComponent(binding.swizzled_signs);
      if (key_changed || binding.integer_scale_bits != old_integer_scale_bits ||
          binding.host_swizzle != old_host_swizzle ||
          any_sign_is_not_signed != any_sign_was_not_signed ||
          any_sign_is_signed != any_sign_was_signed) {
        bindings_changed |= index_bit;
      }
      bool find_textures = key_changed || outdated;
      bool load_unsigned_data = false, load_signed_data = false;
      if (IsSignedVersionSeparateForFormat(binding.key)) {
        // Previous signedness, not binding.texture, is checked so failed loads are not retried.
        if (any_sign_is_not_signed) {
          if (find_textures || !any_sign_was_not_signed) {
            binding.texture = FindOrCreateTexture(binding.key);
            load_unsigned_data = true;
          }
        } else {
          binding.texture = nullptr;
        }
        if (any_sign_is_signed) {
          if (find_textures || !any_sign_was_signed) {
            TextureKey signed_key = binding.key;
            signed_key.signed_separate = 1;
            binding.texture_signed = FindOrCreateTexture(signed_key);
            load_signed_data = true;
          }
        } else {
          binding.texture_signed = nullptr;
        }
      } else {
        if (find_textures) {
          binding.texture = FindOrCreateTexture(binding.key);
          load_unsigned_data = true;
        }
        binding.texture_signed = nullptr;
      }
      if (binding.texture != old_texture || binding.texture_signed != old_texture_signed) {
        bindings_changed |= index_bit;
      }
      if (load_unsigned_data) {
        queue_pending_texture_load(binding.texture);
      }
      if (load_signed_data) {
        queue_pending_texture_load(binding.texture_signed);
      }
    }
  }

  REX_PROFILE_PLOT("gpu/texture_cache/request_textures_pending_load_count",
                   static_cast<u32>(pending_texture_load_count));
  REX_PROFILE_PLOT("gpu/texture_cache/request_textures_pending_range_count",
                   static_cast<u32>(pending_shared_memory_range_count));

  {
    REX_PROFILE_SCOPE("gpu");
    bool batched_shared_memory_request_succeeded = true;
    if (pending_shared_memory_range_count) {
      std::pair<u32, u32>
          pending_shared_memory_range_pairs[std::size(pending_shared_memory_ranges)];
      for (size_t i = 0; i < pending_shared_memory_range_count; ++i) {
        pending_shared_memory_range_pairs[i] = {pending_shared_memory_ranges[i].start,
                                                pending_shared_memory_ranges[i].length};
      }
      batched_shared_memory_request_succeeded = GetSharedMemory().RequestRanges(
          pending_shared_memory_range_pairs, pending_shared_memory_range_count);
    }

    if (batched_shared_memory_request_succeeded) {
      for (size_t i = 0; i < pending_texture_load_count; ++i) {
        CommitPreparedTextureLoad(pending_texture_loads[i]);
      }
    } else {
      for (size_t i = 0; i < pending_texture_load_count; ++i) {
        if (pending_texture_loads[i].texture != nullptr) {
          LoadTextureData(*pending_texture_loads[i].texture);
        }
      }
    }
  }
  if (std::exchange(host_views_changed_, false)) {
    bindings_changed = UINT32_MAX;
  }
  if (bindings_changed) {
    UpdateHostTextureBindings(bindings_changed);
  }
  if (g_frame_dump.IsActive() || g_frame_events.is_host_perf_logged) {
    NoteMissingTextures(used_texture_mask);
  }
}

void TextureCache::NoteMissingTextures(u32 used_texture_mask) const {
  u32 index;
  while (rex::bit_scan_forward(used_texture_mask, &index)) {
    used_texture_mask &= ~(UINT32_C(1) << index);
    const TextureBinding* binding = GetValidTextureBinding(index);
    if (binding && (binding->texture || binding->texture_signed)) {
      continue;
    }
    CountFrameEvent(g_frame_events.missing_textures);
    if (!g_frame_dump.IsActive()) {
      continue;
    }
    ++g_frame_dump.totals.missing_textures;
    const xenos::TextureFetch fetch = GetRegisterFile().GetTextureFetch(index);
    g_frame_dump.AddEvent(std::format(
        "  NULL TEXTURE for tf{}: fetch type {} format {} {}x{} dimension {} base {:08X} mips "
        "{:08X} tiled {} signs {:03o} (dwords {:08X} {:08X} {:08X} {:08X} {:08X} {:08X})",
        index, static_cast<u32>(fetch.type), static_cast<u32>(fetch.format),
        fetch.size_2d.width + 1, fetch.size_2d.height + 1, static_cast<u32>(fetch.dimension),
        u32{fetch.base_address} << 12, u32{fetch.mip_address} << 12, static_cast<u32>(fetch.tiled),
        static_cast<u32>(fetch.sign_x) | (static_cast<u32>(fetch.sign_y) << 3) |
            (static_cast<u32>(fetch.sign_z) << 6),
        fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3, fetch.dword_4, fetch.dword_5));
  }
}

const char* TextureCache::TextureKey::GetLogDimensionName(xenos::DataDimension dimension) {
  switch (dimension) {
    case xenos::DataDimension::k1D:
      return "1D";
    case xenos::DataDimension::k2DOrStacked:
      return "2D";
    case xenos::DataDimension::k3D:
      return "3D";
    case xenos::DataDimension::kCube:
      return "cube";
    default:
      REX_UNHANDLED_CASE(dimension);
      return "unknown";
  }
}

void TextureCache::TextureKey::LogAction(const char* action) const {
  REXGPU_TRACE(
      "{} {} {}{}x{}x{} {} {} texture with {} {}packed mip level{}, "
      "base at 0x{:08X} (pitch {}), mips at 0x{:08X}",
      action, tiled ? "tiled" : "linear", scaled_resolve ? "scaled " : "", GetWidth(), GetHeight(),
      GetDepthOrArraySize(), GetLogDimensionName(), xenos::FormatInfo::Get(format)->name,
      mip_max_level + 1, packed_mips ? "" : "un", mip_max_level != 0 ? "s" : "", base_page << 12,
      pitch << 5, mip_page << 12);
}

void TextureCache::Texture::LogAction(const char* action) const {
  REXGPU_TRACE(
      "{} {} {}{}x{}x{} {} {} texture with {} {}packed mip level{}, "
      "base at 0x{:08X} (pitch {}, size 0x{:08X}), mips at 0x{:08X} (size "
      "0x{:08X})",
      action, key_.tiled ? "tiled" : "linear", key_.scaled_resolve ? "scaled " : "",
      key_.GetWidth(), key_.GetHeight(), key_.GetDepthOrArraySize(), key_.GetLogDimensionName(),
      xenos::FormatInfo::Get(key_.format)->name, key_.mip_max_level + 1,
      key_.packed_mips ? "" : "un", key_.mip_max_level != 0 ? "s" : "", key_.base_page << 12,
      key_.pitch << 5, GetGuestBaseSize(), key_.mip_page << 12, GetGuestMipsSize());
}

TextureCache::Texture::Texture(TextureCache& texture_cache, const TextureKey& key, bool track_usage)
    : texture_cache_(texture_cache),
      key_(key),
      guest_layout_(key.GetGuestLayout()),
      last_usage_submission_index_(texture_cache.current_submission_index_),
      last_usage_time_(texture_cache.current_submission_time_),
      used_previous_(track_usage ? texture_cache.texture_used_last_ : nullptr),
      used_next_(nullptr),
      in_usage_list_(track_usage) {
  if (track_usage) {
    if (texture_cache.texture_used_last_) {
      texture_cache.texture_used_last_->used_next_ = this;
    } else {
      texture_cache.texture_used_first_ = this;
    }
    texture_cache.texture_used_last_ = this;
  }

  base_outdated_ = GetGuestLayout().base.level_data_extent_bytes != 0;
  mips_outdated_ = GetGuestLayout().mips_total_extent_bytes != 0;
  outdated_mask_.store(
      (base_outdated_ ? kOutdatedBitBase : 0) | (mips_outdated_ ? kOutdatedBitMips : 0),
      std::memory_order_relaxed);
}

TextureCache::Texture::~Texture() {
  texture_cache_.RemoveDirectResolveCandidate(*this);
  {
    // The handles are read and unlinked under the watch lock.
    SharedMemory& shared_memory = GetTextureCache().GetSharedMemory();
    auto lock = shared_memory.AcquireLock();
    if (mips_watch_handle_) {
      shared_memory.UnwatchMemoryRange(lock, mips_watch_handle_);
    }
    if (base_watch_handle_) {
      shared_memory.UnwatchMemoryRange(lock, base_watch_handle_);
    }
  }

  if (in_usage_list_) {
    if (used_previous_) {
      used_previous_->used_next_ = used_next_;
    } else {
      texture_cache_.texture_used_first_ = used_next_;
    }
    if (used_next_) {
      used_next_->used_previous_ = used_previous_;
    } else {
      texture_cache_.texture_used_last_ = used_previous_;
    }
  }

  texture_cache_.UpdateTexturesTotalHostMemoryUsage(0, host_memory_usage_);
}

void TextureCache::Texture::UpdateAndWatch(const ScopeGuard& watch_lock, bool base_updated,
                                           bool mips_updated) {
  SharedMemory& shared_memory = GetTextureCache().GetSharedMemory();
  if (base_updated && base_outdated_) {
    REX_ASSERT(GetGuestBaseSize() != 0);
    if (shared_memory.IsRangeValid(watch_lock, GetKey().base_page << 12, GetGuestBaseSize())) {
      base_outdated_ = false;
      base_watch_handle_ =
          shared_memory.WatchMemoryRange(watch_lock, GetKey().base_page << 12, GetGuestBaseSize(),
                                         TextureCache::WatchCallback, this, nullptr, 0);
      outdated_mask_.fetch_and(~kOutdatedBitBase, std::memory_order_release);
    } else {
      GetTextureCache().texture_became_outdated_.store(true, std::memory_order_release);
    }
  }
  if (mips_updated && mips_outdated_) {
    REX_ASSERT(GetGuestMipsSize() != 0);
    if (shared_memory.IsRangeValid(watch_lock, GetKey().mip_page << 12, GetGuestMipsSize())) {
      mips_outdated_ = false;
      mips_watch_handle_ =
          shared_memory.WatchMemoryRange(watch_lock, GetKey().mip_page << 12, GetGuestMipsSize(),
                                         TextureCache::WatchCallback, this, nullptr, 1);
      outdated_mask_.fetch_and(~kOutdatedBitMips, std::memory_order_release);
    } else {
      GetTextureCache().texture_became_outdated_.store(true, std::memory_order_release);
    }
  }
}

void TextureCache::Texture::MarkAsUsed() {
  if (!in_usage_list_) {
    return;
  }
  REX_ASSERT(last_usage_submission_index_ <= texture_cache_.current_submission_index_);
  if (last_usage_submission_index_ >= texture_cache_.current_submission_index_) {
    return;
  }
  last_usage_submission_index_ = texture_cache_.current_submission_index_;
  last_usage_time_ = texture_cache_.current_submission_time_;
  if (used_next_ == nullptr) {
    return;
  }
  if (used_previous_ != nullptr) {
    used_previous_->used_next_ = used_next_;
  } else {
    texture_cache_.texture_used_first_ = used_next_;
  }
  used_next_->used_previous_ = used_previous_;
  used_previous_ = texture_cache_.texture_used_last_;
  used_next_ = nullptr;
  texture_cache_.texture_used_last_->used_next_ = this;
  texture_cache_.texture_used_last_ = this;
}

void TextureCache::Texture::WatchCallback(bool is_mip) {
  if (is_mip) {
    REX_ASSERT(GetGuestMipsSize() != 0);
    mips_outdated_ = true;
    mips_watch_handle_ = nullptr;
    outdated_mask_.fetch_or(kOutdatedBitMips, std::memory_order_release);
  } else {
    REX_ASSERT(GetGuestBaseSize() != 0);
    base_outdated_ = true;
    base_watch_handle_ = nullptr;
    outdated_mask_.fetch_or(kOutdatedBitBase, std::memory_order_release);
  }
}

void TextureCache::WatchCallback(void* context, [[maybe_unused]] void* data, u64 argument,
                                 [[maybe_unused]] bool invalidated_by_gpu) {
  Texture& texture = *static_cast<Texture*>(context);
  texture.WatchCallback(argument != 0);
  texture.GetTextureCache().texture_became_outdated_.store(true, std::memory_order_release);
}

void TextureCache::DestroyAllTextures(bool from_destructor) {
  ResetTextureBindings(from_destructor);
  texture_lookup_memo_.fill({});
  textures_.clear();
  REX_PROFILE_PLOT("gpu/texture_cache/textures", 0);
}

// Packs the integer scale the fetch shader reads from the system constants to undo the
// host sampler's normalization: the guest wants e.g. [0, 255], not [0, 1]. 5 bits per
// output component: bits 0:3 = width - 1, bit 4 = signed. The scale is applied after
// swizzling, so each output lane follows the host swizzle back to its source component;
// constant (0/1) lanes, gamma, and non-fixed formats stay 0.
// Ported from Xenia Canary d119505289 ("Texture integer scaling fetches").
u32 TextureCache::GetIntegerScaleBits(xenos::TextureFormat guest_format, u32 num_format,
                                      u32 host_swizzle, u8 swizzled_signs) {
  const xenos::FormatInfo& format_info = *xenos::FormatInfo::Get(guest_format);
  if (!num_format || !format_info.fixed) {
    return 0;
  }
  u32 scale_bits = 0;
  for (u32 i = 0; i < 4; ++i) {
    u32 source_component = (host_swizzle >> (i * 3)) & 0b111;
    if (source_component >= xenos::REXGPU_SWIZZLE_0) {
      continue;
    }
    auto sign = xenos::TextureSign((swizzled_signs >> (i * 2)) & 0b11);
    u8 width = format_info.component_bits[source_component];
    if (!width || width > 16 || sign == xenos::TextureSign::kGamma) {
      continue;
    }
    u32 component_scale = u32(width - 1);
    if (sign == xenos::TextureSign::kSigned) {
      component_scale |= UINT32_C(1) << 4;
    }
    scale_bits |= component_scale << (i * 5);
  }
  return scale_bits;
}

TextureCache::Texture* TextureCache::FindOrCreateTexture(TextureKey key) {
  REX_PROFILE_SCOPE("gpu");
  if (IsDrawResolutionScaled() && key.tiled && IsScaledResolveSupportedForFormat(key)) {
    xenos::GuestTextureLayout scaled_resolve_guest_layout = key.GetGuestLayout();
    if ((scaled_resolve_guest_layout.base.level_data_extent_bytes &&
         IsRangeScaledResolved(key.base_page << 12,
                               scaled_resolve_guest_layout.base.level_data_extent_bytes)) ||
        (scaled_resolve_guest_layout.mips_total_extent_bytes &&
         IsRangeScaledResolved(key.mip_page << 12,
                               scaled_resolve_guest_layout.mips_total_extent_bytes))) {
      key.scaled_resolve = 1;
    }
  }

  auto get_host_extent = [this, &key](u32& host_width_out, u32& host_height_out,
                                      u32& host_depth_or_array_size_out) {
    host_width_out = key.GetWidth();
    host_height_out = key.GetHeight();
    if (key.scaled_resolve) {
      host_width_out *= GetDrawResolutionScaleX();
      host_height_out *= GetDrawResolutionScaleY();
    }
    host_depth_or_array_size_out = key.GetDepthOrArraySize();
  };
  auto try_drop_top_level = [&key]() {
    if (!key.mip_page || !key.mip_max_level) {
      return false;
    }
    u32 old_width = key.GetWidth();
    u32 old_height = key.GetHeight();
    u32 old_depth_or_array_size = key.GetDepthOrArraySize();
    u32 new_width = std::max(old_width >> 1, UINT32_C(1));
    u32 new_height = std::max(old_height >> 1, UINT32_C(1));
    u32 new_depth_or_array_size = key.dimension == xenos::DataDimension::k3D
                                      ? std::max(old_depth_or_array_size >> 1, UINT32_C(1))
                                      : old_depth_or_array_size;
    if (new_width == old_width && new_height == old_height &&
        new_depth_or_array_size == old_depth_or_array_size) {
      return false;
    }
    const xenos::FormatInfo* format_info = xenos::FormatInfo::Get(key.format);
    u32 rebased_pitch_texels = std::max(rex::next_pow2(old_width) >> 1, UINT32_C(1));
    rebased_pitch_texels = rex::RoundUpPow2(rebased_pitch_texels, format_info->block_width);
    rebased_pitch_texels = rex::RoundUpPow2(rebased_pitch_texels, xenos::kTextureTileWidthHeight);
    if (!key.tiled) {
      u32 rebased_pitch_blocks = rebased_pitch_texels / format_info->block_width;
      u32 rebased_row_pitch_bytes = rebased_pitch_blocks * format_info->GetBytesPerBlock();
      rebased_row_pitch_bytes =
          rex::RoundUpPow2(rebased_row_pitch_bytes, xenos::kTextureLinearRowAlignmentBytes);
      rebased_pitch_blocks = rebased_row_pitch_bytes / format_info->GetBytesPerBlock();
      rebased_pitch_texels = rebased_pitch_blocks * format_info->block_width;
    }
    u32 rebased_pitch = std::max(rebased_pitch_texels >> 5, UINT32_C(1));
    if (rebased_pitch > ((UINT32_C(1) << 9) - 1)) {
      return false;
    }
    key.width_minus_1 = new_width - 1;
    key.height_minus_1 = new_height - 1;
    key.depth_or_array_size_minus_1 = new_depth_or_array_size - 1;
    key.base_page = key.mip_page;
    key.mip_page = 0;
    key.pitch = rebased_pitch;
    key.mip_max_level = 0;
    key.packed_mips = 0;
    return true;
  };
  u32 host_width, host_height, host_depth_or_array_size;
  get_host_extent(host_width, host_height, host_depth_or_array_size);
  u32 max_host_width_height = GetMaxHostTextureWidthHeight(key.dimension);
  u32 max_host_depth_or_array_size = GetMaxHostTextureDepthOrArraySize(key.dimension);
  while (true) {
    bool width_height_too_large =
        host_width > max_host_width_height || host_height > max_host_width_height;
    bool depth_or_array_too_large = host_depth_or_array_size > max_host_depth_or_array_size;
    if (!width_height_too_large && !depth_or_array_too_large) {
      break;
    }
    bool size_adjusted = false;
    if (key.scaled_resolve) {
      key.scaled_resolve = 0;
      size_adjusted = true;
    } else if ((width_height_too_large ||
                (depth_or_array_too_large && key.dimension == xenos::DataDimension::k3D)) &&
               try_drop_top_level()) {
      size_adjusted = true;
    }
    if (!size_adjusted) {
      return nullptr;
    }
    get_host_extent(host_width, host_height, host_depth_or_array_size);
  }

  TextureLookupMemoEntry& memo = GetTextureLookupMemoEntry(key);
  if (memo.texture && memo.key == key) {
    return memo.texture;
  }
  auto found_texture_it = textures_.find(key);
  if (found_texture_it != textures_.end()) {
    memo.key = key;
    memo.texture = found_texture_it->second.get();
    return memo.texture;
  }

  Texture* texture;
  {
    std::unique_ptr<Texture> new_texture = CreateTexture(key);
    if (!new_texture) {
      key.LogAction("Failed to create");
      return nullptr;
    }
    REX_ASSERT(new_texture->GetKey() == key);
    texture = textures_.emplace(key, std::move(new_texture)).first->second.get();
  }
  REX_PROFILE_PLOT("gpu/texture_cache/textures", textures_.size());
  texture->LogAction("Created");
  return texture;
}

bool TextureCache::LoadTextureData(Texture& texture) {
  PendingTextureLoad pending_load{};
  PendingSharedMemoryRange pending_ranges[2] = {};
  size_t pending_range_count = 0;
  if (!PrepareTextureLoad(texture, pending_load, pending_ranges, pending_range_count)) {
    return true;
  }

  std::pair<u32, u32> pending_range_pairs[2];
  for (size_t i = 0; i < pending_range_count; ++i) {
    pending_range_pairs[i] = std::make_pair(pending_ranges[i].start, pending_ranges[i].length);
  }
  if (!GetSharedMemory().RequestRanges(pending_range_pairs, pending_range_count)) {
    return false;
  }

  return CommitPreparedTextureLoad(pending_load);
}

void TextureCache::GetTextureKeyFromFetchConstant(const xenos::TextureFetch& fetch,
                                                  TextureKey& key_out,
                                                  u8* swizzled_signs_out) const {
  key_out.Invalidate();
  if (swizzled_signs_out != nullptr) {
    *swizzled_signs_out =
        static_cast<u8>(xenos::TextureSign::kUnsigned) * static_cast<u8>(0b01010101);
  }

  switch (fetch.type) {
    case xenos::FetchConstantType::kTexture:
      break;
    case xenos::FetchConstantType::kInvalidTexture: {
      if (settings_.allow_invalid_fetch_constants.Get()) {
        break;
      }
      REXGPU_WARN_FIRST(8,
                        "Texture fetch constant ({:08X} {:08X} {:08X} {:08X} {:08X} {:08X}) "
                        "has \"invalid\" type! This is incorrect behavior, but you can try "
                        "bypassing this by setting "
                        "xenos.allow_invalid_fetch_constants=true.",
                        fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3, fetch.dword_4,
                        fetch.dword_5);
      return;
    }
    default:
      REXGPU_WARN_FIRST(8,
                        "Texture fetch constant ({:08X} {:08X} {:08X} {:08X} {:08X} {:08X}) "
                        "is invalid!",
                        fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3, fetch.dword_4,
                        fetch.dword_5);
      return;
  }

  u32 width_minus_1, height_minus_1, depth_or_array_size_minus_1;
  u32 base_page, mip_page, mip_max_level;
  xenos::GetSubresourcesFromFetchConstant(fetch, &width_minus_1, &height_minus_1,
                                          &depth_or_array_size_minus_1, &base_page, &mip_page,
                                          nullptr, &mip_max_level);
  if (base_page == 0 && mip_page == 0) {
    return;
  }
  if (fetch.dimension == xenos::DataDimension::k1D) {
    bool is_invalid_1d = false;
    if (width_minus_1 >= xenos::kTexture2DCubeMaxWidthHeight) {
      REXGPU_ERROR(
          "1D texture is too wide ({}) and is ignored. Report the title to ReXGlue "
          "developers",
          width_minus_1 + 1);
      is_invalid_1d = true;
    }
    REX_ASSERT(!fetch.tiled);
    if (fetch.tiled) {
      REXGPU_ERROR(
          "1D texture has tiling enabled in the fetch constant, but this "
          "appears to be wrong and is ignored. Report the title to ReXGlue "
          "developers");
      is_invalid_1d = true;
    }
    REX_ASSERT(!fetch.packed_mips);
    if (fetch.packed_mips) {
      REXGPU_ERROR(
          "1D texture has packed mips enabled in the fetch constant, but this "
          "appears to be wrong and is ignored. Report the title to ReXGlue "
          "developers");
      is_invalid_1d = true;
    }
    if (is_invalid_1d) {
      return;
    }
  }

  xenos::TextureFormat format = GetBaseFormat(fetch.format);

  key_out.base_page = base_page;
  key_out.mip_page = mip_page;
  key_out.dimension = fetch.dimension;
  key_out.width_minus_1 = width_minus_1;
  key_out.height_minus_1 = height_minus_1;
  key_out.depth_or_array_size_minus_1 = depth_or_array_size_minus_1;
  key_out.pitch = fetch.pitch;
  key_out.mip_max_level = mip_max_level;
  key_out.tiled = fetch.tiled;
  key_out.packed_mips = fetch.packed_mips;
  key_out.format = format;
  key_out.endianness = fetch.endianness;

  key_out.is_valid = 1;

  if (swizzled_signs_out != nullptr) {
    *swizzled_signs_out = xenos::SwizzleSigns(fetch);
  }
}

void TextureCache::ResetTextureBindings(bool from_destructor) {
  u32 bindings_reset = 0;
  for (size_t i = 0; i < texture_bindings_.size(); ++i) {
    TextureBinding& binding = texture_bindings_[i];
    if (!binding.key.is_valid) {
      continue;
    }
    binding.Reset();
    bindings_reset |= UINT32_C(1) << i;
  }
  texture_bindings_in_sync_ &= ~bindings_reset;
  if (!from_destructor && bindings_reset) {
    UpdateHostTextureBindings(bindings_reset);
  }
}

bool TextureCache::IsTextureBindingOutdated(const TextureBinding& binding) const {
  if (!binding.key.is_valid) {
    return false;
  }
  bool needs_texture = true;
  bool needs_texture_signed = false;
  if (IsSignedVersionSeparateForFormat(binding.key)) {
    needs_texture = xenos::HasNonSignedComponent(binding.swizzled_signs);
    needs_texture_signed = xenos::HasSignedComponent(binding.swizzled_signs);
  }
  auto is_outdated = [](const Texture* texture) {
    return texture == nullptr || texture->GetOutdatedMask() != 0;
  };
  return (needs_texture && is_outdated(binding.texture)) ||
         (needs_texture_signed && is_outdated(binding.texture_signed));
}

void TextureCache::UpdateTexturesTotalHostMemoryUsage(u64 add, u64 subtract) {
  textures_total_host_memory_usage_ = textures_total_host_memory_usage_ - subtract + add;
  REX_PROFILE_PLOT(
      "gpu/texture_cache/total_host_memory_usage_mb",
      static_cast<u32>((textures_total_host_memory_usage_ + ((UINT32_C(1) << 20) - 1)) >> 20));
}

bool TextureCache::IsRangeScaledResolved(u32 start_unscaled, u32 length_unscaled) {
  if (!IsDrawResolutionScaled()) {
    return false;
  }

  start_unscaled = std::min(start_unscaled, SharedMemory::kBufferSize);
  length_unscaled = std::min(length_unscaled, SharedMemory::kBufferSize - start_unscaled);
  if (!length_unscaled) {
    return false;
  }

  u32 page_first = start_unscaled >> 12;
  u32 page_last = (start_unscaled + length_unscaled - 1) >> 12;
  u32 block_first = page_first >> 5;
  u32 block_last = page_last >> 5;
  u32 l2_block_first = block_first >> 6;
  u32 l2_block_last = block_last >> 6;
  auto watch_lock = GetSharedMemory().AcquireLock();
  for (u32 i = l2_block_first; i <= l2_block_last; ++i) {
    u64 l2_block = scaled_resolve_pages_l2_[i];
    if (i == l2_block_first) {
      l2_block &= ~((UINT64_C(1) << (block_first & 63)) - 1);
    }
    if (i == l2_block_last && (block_last & 63) != 63) {
      l2_block &= (UINT64_C(1) << ((block_last & 63) + 1)) - 1;
    }
    u32 block_relative_index;
    while (rex::bit_scan_forward(l2_block, &block_relative_index)) {
      l2_block &= ~(UINT64_C(1) << block_relative_index);
      u32 block_index = (i << 6) + block_relative_index;
      u32 check_bits = UINT32_MAX;
      if (block_index == block_first) {
        check_bits &= ~((UINT32_C(1) << (page_first & 31)) - 1);
      }
      if (block_index == block_last && (page_last & 31) != 31) {
        check_bits &= (UINT32_C(1) << ((page_last & 31) + 1)) - 1;
      }
      if (scaled_resolve_pages_[block_index] & check_bits) {
        return true;
      }
    }
  }
  return false;
}

void TextureCache::ScaledResolveGlobalWatchCallbackThunk(void* context, u32 address_first,
                                                         u32 address_last,
                                                         bool invalidated_by_gpu) {
  TextureCache* texture_cache = reinterpret_cast<TextureCache*>(context);
  texture_cache->ScaledResolveGlobalWatchCallback(address_first, address_last, invalidated_by_gpu);
}

void TextureCache::ScaledResolveGlobalWatchCallback(u32 address_first, u32 address_last,
                                                    bool invalidated_by_gpu) {
  REX_ASSERT(IsDrawResolutionScaled());
  if (invalidated_by_gpu) {
    // Resolves set these bits themselves, so invalidations by the GPU are ignored.
    return;
  }
  u32 resolve_page_first = address_first >> 12;
  u32 resolve_page_last = address_last >> 12;
  u32 resolve_block_first = resolve_page_first >> 5;
  u32 resolve_block_last = resolve_page_last >> 5;
  u32 resolve_l2_block_first = resolve_block_first >> 6;
  u32 resolve_l2_block_last = resolve_block_last >> 6;
  for (u32 i = resolve_l2_block_first; i <= resolve_l2_block_last; ++i) {
    u64 resolve_l2_block = scaled_resolve_pages_l2_[i];
    if (settings_.pre_mask_resolve_l2_block.Get()) {
      if (i == resolve_l2_block_first) {
        resolve_l2_block &= ~((UINT64_C(1) << (resolve_block_first & 63)) - 1);
      }
      if (i == resolve_l2_block_last && (resolve_block_last & 63) != 63) {
        resolve_l2_block &= (UINT64_C(1) << ((resolve_block_last & 63) + 1)) - 1;
      }
    }
    u32 resolve_block_relative_index;
    while (rex::bit_scan_forward(resolve_l2_block, &resolve_block_relative_index)) {
      resolve_l2_block &= ~(UINT64_C(1) << resolve_block_relative_index);
      u32 resolve_block_index = (i << 6) + resolve_block_relative_index;
      u32 resolve_keep_bits = 0;
      if (resolve_block_index == resolve_block_first) {
        resolve_keep_bits |= (UINT32_C(1) << (resolve_page_first & 31)) - 1;
      }
      if (resolve_block_index == resolve_block_last && (resolve_page_last & 31) != 31) {
        resolve_keep_bits |= ~((UINT32_C(1) << ((resolve_page_last & 31) + 1)) - 1);
      }
      scaled_resolve_pages_[resolve_block_index] &= resolve_keep_bits;
      if (scaled_resolve_pages_[resolve_block_index] == 0) {
        scaled_resolve_pages_l2_[i] &= ~(UINT64_C(1) << resolve_block_relative_index);
      }
    }
  }
}

}  // namespace rex::gpu
