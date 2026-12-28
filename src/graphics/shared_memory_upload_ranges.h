/**
 * @file        src/graphics/shared_memory_upload_ranges.h
 * @brief       Builds the list of page runs SharedMemory::RequestRanges uploads
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * Adapted from NSA88's Fable II Vulkan work (himdo/Fable-2-Recomp#301).
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace rex::graphics {

// Adds the page run [page_start, page_start + page_count) to runs, which is
// sorted by start page. page_start must not be below the start of the last run.
//
// RequestRanges merges the requested byte ranges, so they don't overlap, but
// two of them can still share a page: one ends in the middle of a page and the
// next starts later in the same page. Both then find that page invalid (it only
// becomes valid in UploadRanges), and without the join here it would be in two
// runs: copied twice, with overlapping destination regions in one copy command
// (not allowed by vkCmdCopyBuffer). Runs that touch or overlap are joined.
inline void AppendUploadPageRange(std::vector<std::pair<uint32_t, uint32_t>>& runs,
                                  uint32_t page_start, uint32_t page_count) {
  if (!page_count) {
    return;
  }
  if (!runs.empty()) {
    std::pair<uint32_t, uint32_t>& last = runs.back();
    const uint32_t last_end = last.first + last.second;
    if (page_start <= last_end) {
      last.second = std::max(last_end, page_start + page_count) - last.first;
      return;
    }
  }
  runs.emplace_back(page_start, page_count);
}

}  // namespace rex::graphics
