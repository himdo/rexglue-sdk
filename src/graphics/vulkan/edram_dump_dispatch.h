/**
 * @file        src/graphics/vulkan/edram_dump_dispatch.h
 * @brief       Joins the compute dispatches that dump one render target
 *              rectangle to the EDRAM buffer (vulkan_batch_edram_dumps)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * Adapted from NSA88's Fable II Vulkan work (himdo/Fable-2-Recomp#301).
 */

#pragma once

#include <cstdint>

namespace rex::graphics::vulkan {

// RenderTargetCache::ResolveCopyDumpRectangle::GetDispatches splits a dump
// rectangle into up to three dispatches: a partial first row, the full rows in
// the middle and a partial last row. The dump shader only uses the tile index
// relative to the dispatch's first tile, (y * pitch + x), plus the sample
// within the tile. So when the rows are full (the row length used is the whole
// pitch), the dispatches cover one run of consecutive tiles, and one dispatch
// that is a single row of all those tiles touches exactly the same tiles with
// the same index for each.
//
// dispatches: offset (in tiles, from the dump base), width_tiles and
//   height_tiles of each dispatch, in order.
// pitch_tiles: the pitch the dispatches were made with (the destination pitch
//   the shader multiplies Y by).
// groups_x_per_tile: compute groups along X for one tile (which must be a whole
//   number, as it is for the dump pipelines).
// tile_count: the EDRAM size in tiles; a joined run longer than that from the
//   first dispatch's offset is left alone (a sanity bound: the shader wraps the
//   EDRAM address itself, as it does for a single dispatch past the end).
// max_groups_x: the limit for the X group count of one dispatch (65535 is the
//   smallest maxComputeWorkGroupCount[0] Vulkan allows).
//
// Returns the new dispatch count: 1 with dispatches[0] made the joined row, or
// the unchanged count (dispatches untouched) if they can't be joined.
template <typename Dispatch>
uint32_t JoinEdramDumpDispatches(Dispatch* dispatches, uint32_t count, uint32_t pitch_tiles,
                                 uint32_t groups_x_per_tile, uint32_t tile_count,
                                 uint32_t max_groups_x = 65535) {
  if (count < 2 || !pitch_tiles || !groups_x_per_tile) {
    return count;
  }
  const uint64_t first_offset = dispatches[0].offset;
  uint64_t total_tiles = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const Dispatch& dispatch = dispatches[i];
    // Every dispatch must continue the run: a single row, or full rows.
    if (!dispatch.width_tiles || !dispatch.height_tiles || dispatch.width_tiles > pitch_tiles ||
        (dispatch.height_tiles > 1 && dispatch.width_tiles != pitch_tiles) ||
        dispatch.offset != first_offset + total_tiles) {
      return count;
    }
    total_tiles += uint64_t(dispatch.width_tiles) * dispatch.height_tiles;
    if (first_offset + total_tiles > tile_count || total_tiles * groups_x_per_tile > max_groups_x) {
      return count;
    }
  }
  dispatches[0].width_tiles = uint32_t(total_tiles);
  dispatches[0].height_tiles = 1;
  return 1;
}

}  // namespace rex::graphics::vulkan
