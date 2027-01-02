/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#pragma once

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "gpu/xenos/shared_memory.h"
#include <rex/memory.h>
#include "gpu/xenos/host/vulkan/vulkan_upload_buffer_pool.h"
#include "gpu/xenos/vulkan/shared_memory_usage.h"

namespace rex::gpu::vulkan {

class VulkanCommandProcessor;

class VulkanSharedMemory : public SharedMemory {
 public:
  VulkanSharedMemory(VulkanCommandProcessor& command_processor, IPhysicalMemory& memory,
                     IPhysicalWriteWatch& watch, VkPipelineStageFlags guest_shader_pipeline_stages);
  ~VulkanSharedMemory() override;

  bool Initialize();
  void Shutdown(bool from_destructor = false);

  void CompletedSubmissionUpdated();
  void EndSubmission();

  using Usage = SharedMemoryUsage;
  /**
   * Inserts the barrier for a usage change.
   *
   * @param written_range Byte offset and length the usage writes.
   */
  void Use(Usage usage, std::pair<u32, u32> written_range = {});

  VkBuffer GetBuffer() const { return buffer_; }

 protected:
  bool AllocateSparseHostGPUMemoryRange(u32 offset_allocations, u32 length_allocations) override;

  bool UploadRanges(const std::vector<std::pair<u32, u32>>& upload_page_ranges) override;
  void RangeAccessedByGpu(u32 start, u32 length) override;

 private:
  /** Stages and accesses of every usage, including writes. */
  void GetAllUsagesMasks(VkPipelineStageFlags& stage_mask, VkAccessFlags& access_mask) const;

  VulkanCommandProcessor& command_processor_;
  VkPipelineStageFlags guest_shader_pipeline_stages_;

  VkBuffer buffer_ = VK_NULL_HANDLE;
  u32 buffer_memory_type_;
  /** One allocation, or every allocation so far when sparse. */
  std::vector<VkDeviceMemory> buffer_memory_;

  Usage last_usage_;
  std::pair<u32, u32> last_written_range_;

  std::unique_ptr<gpu::vulkan::VulkanUploadBufferPool> upload_buffer_pool_;
  std::vector<VkBufferCopy> upload_regions_;

  /** Whether gpu.vulkan.shared_memory_upload_first was set at initialization. */
  bool upload_first_ = false;
  /**
   * Pages requested or written by the GPU in the current submission. Pages not in it are uploaded
   * in the command processor's upload command buffer, executed before the rest of the submission,
   * without ending the render pass.
   */
  std::vector<u64> submission_accessed_pages_;
  bool upload_first_used_ = false;
};

}  // namespace rex::gpu::vulkan
