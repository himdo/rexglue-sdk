#pragma once

#include <cstddef>
#include <vector>

#include <rex/input/device.h>

namespace rex::input::detail {

// A synthetic source has no physical player slot. Reassign on a type
// change when using the new policy, even if a driver recycles the ID.
inline bool CanCarryOrdinal(const DeviceInfo& old_device, const DeviceInfo& device,
                            bool reuse_order) {
  return old_device.id == device.id && (!reuse_order || old_device.synthetic == device.synthetic);
}

// Enumeration still runs for every driver. Only an identical sequence can
// reuse ordinals. Swapping two synthetic devices changes capability routing.
inline bool ReuseDeviceOrder(const std::vector<DeviceInfo>& current,
                             std::vector<DeviceInfo>& seen) {
  if (current.size() != seen.size())
    return false;
  for (size_t i = 0; i < seen.size(); ++i) {
    if (!CanCarryOrdinal(current[i], seen[i], true) || seen[i].id == DeviceId::kInvalid)
      return false;
    // A duplicated ID would be ambiguous in the existing find-by-ID pass.
    for (size_t j = 0; j < i; ++j) {
      if (seen[j].id == seen[i].id)
        return false;
    }
  }
  for (size_t i = 0; i < seen.size(); ++i)
    seen[i].ordinal = current[i].ordinal;
  return true;
}

}  // namespace rex::input::detail
