#pragma once

#include <cstddef>
#include <vector>

namespace rex::graphics::vulkan {

// A well-formed record can be unsupported on this GPU but usable on another.
// Return the durable prefix length *before* compacting the in-memory work list.
// Never truncate a shared cache to the number of device-compatible records.
template <typename Record, typename Valid, typename Supported>
std::size_t SelectPipelineRecords(std::vector<Record>& records, Valid valid,
                                  Supported supported) {
  std::size_t kept = 0;
  std::size_t verified = 0;
  for (; verified < records.size(); ++verified) {
    const auto& record = records[verified];
    if (!valid(record)) {
      break;
    }
    if (!supported(record)) {
      continue;
    }
    if (kept != verified) {
      records[kept] = record;
    }
    ++kept;
  }
  records.resize(kept);
  return verified;
}

}  // namespace rex::graphics::vulkan
