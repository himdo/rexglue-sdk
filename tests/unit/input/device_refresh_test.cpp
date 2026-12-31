#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "input/device_refresh.h"

namespace {
using rex::input::DeviceId;
using rex::input::DeviceInfo;
using rex::input::detail::ReuseDeviceOrder;
DeviceInfo Device(uint64_t id, uint32_t slot, bool synthetic = false) {
  DeviceInfo d;
  d.id = static_cast<DeviceId>(id);
  d.ordinal = slot;
  d.synthetic = synthetic;
  return d;
}
}  // namespace

TEST_CASE("Stable input polling keeps sparse ordinals and new metadata") {
  const std::vector<DeviceInfo> current{Device(3, 1), Device(7, 3), Device(8, UINT32_MAX, true)};
  std::vector<DeviceInfo> seen{Device(3, 0), Device(7, 0), Device(8, 0, true)};
  seen[1].name = "pad";
  seen[1].guid = "updated";
  REQUIRE(ReuseDeviceOrder(current, seen));
  for (size_t i = 0; i < seen.size(); ++i)
    CHECK(seen[i].ordinal == current[i].ordinal);
  CHECK(seen[1].name == "pad");
  CHECK(seen[1].guid == "updated");
  seen.clear();
  CHECK(ReuseDeviceOrder({}, seen));
  CHECK_FALSE(ReuseDeviceOrder(current, seen));
}

TEST_CASE("Device changes fall through without partially assigning slots") {
  const std::vector<DeviceInfo> current{Device(1, 2), Device(2, UINT32_MAX, true),
                                        Device(3, UINT32_MAX, true)};
  for (int kind = 0; kind < 5; ++kind) {
    auto seen = current;
    seen[0].ordinal = 0;
    if (kind == 0)
      std::swap(seen[1], seen[2]);
    if (kind == 1)
      seen.pop_back();
    if (kind == 2)
      seen.back().synthetic = false;
    if (kind == 3)
      seen.back().id = static_cast<DeviceId>(15);
    if (kind == 4)
      seen.push_back(Device(15, 0));
    CHECK_FALSE(ReuseDeviceOrder(current, seen));
    CHECK(seen[0].ordinal == 0);
  }
  std::vector<DeviceInfo> repeated{Device(1, 0), Device(1, 1)};
  const auto original = repeated;
  CHECK_FALSE(ReuseDeviceOrder(original, repeated));
  std::vector<DeviceInfo> invalid{Device(0, 0)};
  CHECK_FALSE(ReuseDeviceOrder(invalid, invalid));
}

TEST_CASE("A source changing type must acquire a new slot under the reuse policy") {
  using rex::input::detail::CanCarryOrdinal;
  const auto pad = Device(9, 2);
  const auto keyboard = Device(9, UINT32_MAX, true);
  CHECK_FALSE(CanCarryOrdinal(pad, keyboard, true));
  CHECK_FALSE(CanCarryOrdinal(keyboard, pad, true));
  CHECK(CanCarryOrdinal(pad, keyboard, false));
  CHECK(CanCarryOrdinal(pad, Device(9, 0), true));
  CHECK_FALSE(CanCarryOrdinal(pad, Device(10, 2), true));
}
