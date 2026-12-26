/**
 * @file        tests/unit/graphics/pipeline_records_test.cpp
 * @brief       Validation and device filtering of shared Vulkan pipeline records.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "graphics/vulkan/pipeline_records.h"

using rex::graphics::vulkan::SelectPipelineRecords;

namespace {

// Zero stands for a bad description hash. Negative IDs require another GPU.
bool Valid(int id) {
  return id != 0;
}
bool Supported(int id) {
  return id > 0;
}

}  // namespace

TEST_CASE("Vulkan pipeline preloading preserves the shared cache across GPU changes",
          "[graphics][pipeline_records]") {
  std::vector<int> disk{-1, 2, -3, 4, -5};
  auto records = disk;
  const auto prefix = SelectPipelineRecords(records, Valid, Supported);
  REQUIRE(prefix == disk.size());
  CHECK(records == std::vector<int>{2, 4});

  // Reopen the retained prefix on a GPU with different capabilities.
  records.assign(disk.begin(), disk.begin() + prefix);
  CHECK(SelectPipelineRecords(records, Valid, [](int id) { return id < 0; }) == disk.size());
  CHECK(records == std::vector<int>{-1, -3, -5});
}

TEST_CASE("Vulkan pipeline filtering can leave the work list empty with a valid cache",
          "[graphics][pipeline_records]") {
  std::vector<int> records{-1, -2, -3};
  CHECK(SelectPipelineRecords(records, Valid, Supported) == 3);
  CHECK(records.empty());
}

TEST_CASE("Vulkan pipeline validation stops before filtering a corrupt record",
          "[graphics][pipeline_records]") {
  std::vector<int> records{-1, 2, -3, 4, 0, 5};
  std::vector<int> checked;
  const auto prefix = SelectPipelineRecords(records, Valid, [&](int id) {
    checked.push_back(id);
    return Supported(id);
  });
  CHECK(prefix == 4);
  CHECK(records == std::vector<int>{2, 4});
  CHECK(checked == std::vector<int>{-1, 2, -3, 4});
}

TEST_CASE("Vulkan pipeline prefix handles empty, corrupt-first and fully supported inputs",
          "[graphics][pipeline_records]") {
  std::vector<int> records;
  CHECK(SelectPipelineRecords(records, Valid, Supported) == 0);
  CHECK(records.empty());
  records = {0, 1};
  CHECK(SelectPipelineRecords(records, Valid, Supported) == 0);
  CHECK(records.empty());
  records = {1, 2, 2, 3};
  CHECK(SelectPipelineRecords(records, Valid, Supported) == 4);
  CHECK(records == std::vector<int>{1, 2, 2, 3});
}