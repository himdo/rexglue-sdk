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

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

#include <rex/assert.h>
#include "gpu/xenos/vulkan/command_processor.h"
#include "gpu/xenos/vulkan/deferred_command_buffer.h"
#include "gpu/xenos/vulkan/shared_memory.h"
#include "xenos/physical_memory.h"
#include <rex/logging/log_category.h>
#include <rex/platform/perf.h>
#include <rex/math.h>
#include <rex/bit.h>
#include "gpu/xenos/host/vulkan/vulkan_objects.h"

namespace rex::gpu::vulkan {

VulkanSharedMemory::VulkanSharedMemory(VulkanCommandProcessor& command_processor,
                                       IPhysicalMemory& memory, IPhysicalWriteWatch& watch,
                                       VkPipelineStageFlags guest_shader_pipeline_stages)
    : SharedMemory(memory, watch),
      command_processor_(command_processor),
      guest_shader_pipeline_stages_(guest_shader_pipeline_stages) {}

VulkanSharedMemory::~VulkanSharedMemory() {
  Shutdown(true);
}

bool VulkanSharedMemory::Initialize() {
  SetExactWriteInvalidation(command_processor_.GetXenosSettings().exact_write_invalidation.Get());
  SetSkipUnchangedUploads(
      command_processor_.GetXenosSettings().shared_memory_skip_unchanged_uploads.Get());
  SetSpareTextures(command_processor_.GetXenosSettings().shared_memory_spare_textures.Get());
  SetProtectAhead(command_processor_.GetXenosSettings().shared_memory_protect_ahead.Get());
  InitializeCommon();

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  const VkBufferCreateFlags sparse_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;

  VkBufferCreateInfo buffer_create_info;
  buffer_create_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_create_info.pNext = nullptr;
  buffer_create_info.flags = sparse_flags;
  buffer_create_info.size = kBufferSize;
  buffer_create_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
  buffer_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  buffer_create_info.queueFamilyIndexCount = 0;
  buffer_create_info.pQueueFamilyIndices = nullptr;
  if (command_processor_.GetVulkanSettings().sparse_shared_memory.Get() &&
      vulkan_device->GetProperties().sparseResidencyBuffer) {
    if (dfn.vkCreateBuffer(device, &buffer_create_info, nullptr, &buffer_) == VK_SUCCESS) {
      VkMemoryRequirements buffer_memory_requirements;
      dfn.vkGetBufferMemoryRequirements(device, buffer_, &buffer_memory_requirements);
      if (rex::bit_scan_forward(buffer_memory_requirements.memoryTypeBits &
                                    vulkan_device->GetMemoryTypes().device_local,
                                &buffer_memory_type_)) {
        u32 allocation_size_log2;
        rex::bit_scan_forward(
            std::max(static_cast<u64>(buffer_memory_requirements.alignment), static_cast<u64>(1)),
            &allocation_size_log2);
        if (allocation_size_log2 < kBufferSizeLog2) {
          // Windows drivers cap allocations at 4096 in total, so use at most 1024 here.
          InitializeSparseHostGPUMemory(
              std::max(allocation_size_log2, std::max(kHostGPUMemoryOptimalSparseAllocationLog2,
                                                      kBufferSizeLog2 - static_cast<u32>(10))));
        } else {
          dfn.vkDestroyBuffer(device, buffer_, nullptr);
          buffer_ = VK_NULL_HANDLE;
        }
      } else {
        REXGPU_ERROR(
            "Shared memory: Failed to get a device-local Vulkan memory type "
            "for the sparse buffer");
        dfn.vkDestroyBuffer(device, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
      }
    } else {
      REXGPU_ERROR("Shared memory: Failed to create the {} MB Vulkan sparse buffer",
                   kBufferSize >> 20);
    }
  }

  if (buffer_ == VK_NULL_HANDLE) {
    REXGPU_INFO(
        "Vulkan sparse binding is not used for shared memory emulation. Video "
        "memory usage may increase significantly because a full {} MB buffer "
        "will be created",
        kBufferSize >> 20);
    buffer_create_info.flags &= ~sparse_flags;
    if (dfn.vkCreateBuffer(device, &buffer_create_info, nullptr, &buffer_) != VK_SUCCESS) {
      REXGPU_ERROR("Shared memory: Failed to create the {} MB Vulkan buffer", kBufferSize >> 20);
      Shutdown();
      return false;
    }
    VkMemoryRequirements buffer_memory_requirements;
    dfn.vkGetBufferMemoryRequirements(device, buffer_, &buffer_memory_requirements);
    if (!rex::bit_scan_forward(buffer_memory_requirements.memoryTypeBits &
                                   vulkan_device->GetMemoryTypes().device_local,
                               &buffer_memory_type_)) {
      REXGPU_ERROR(
          "Shared memory: Failed to get a device-local Vulkan memory type for "
          "the buffer");
      Shutdown();
      return false;
    }
    VkMemoryAllocateInfo buffer_memory_allocate_info;
    VkMemoryAllocateInfo* buffer_memory_allocate_info_last = &buffer_memory_allocate_info;
    buffer_memory_allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    buffer_memory_allocate_info.pNext = nullptr;
    buffer_memory_allocate_info.allocationSize = buffer_memory_requirements.size;
    buffer_memory_allocate_info.memoryTypeIndex = buffer_memory_type_;
    VkMemoryDedicatedAllocateInfo buffer_memory_dedicated_allocate_info;
    if (vulkan_device->GetExtensions().ext_1_1_KHR_dedicated_allocation) {
      buffer_memory_allocate_info_last->pNext = &buffer_memory_dedicated_allocate_info;
      buffer_memory_allocate_info_last =
          reinterpret_cast<VkMemoryAllocateInfo*>(&buffer_memory_dedicated_allocate_info);
      buffer_memory_dedicated_allocate_info.sType =
          VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
      buffer_memory_dedicated_allocate_info.pNext = nullptr;
      buffer_memory_dedicated_allocate_info.image = VK_NULL_HANDLE;
      buffer_memory_dedicated_allocate_info.buffer = buffer_;
    }
    VkDeviceMemory buffer_memory;
    if (dfn.vkAllocateMemory(device, &buffer_memory_allocate_info, nullptr, &buffer_memory) !=
        VK_SUCCESS) {
      REXGPU_ERROR(
          "Shared memory: Failed to allocate {} MB of memory for the Vulkan "
          "buffer",
          kBufferSize >> 20);
      Shutdown();
      return false;
    }
    buffer_memory_.push_back(buffer_memory);
    if (dfn.vkBindBufferMemory(device, buffer_, buffer_memory, 0) != VK_SUCCESS) {
      REXGPU_ERROR("Shared memory: Failed to bind memory to the Vulkan buffer");
      Shutdown();
      return false;
    }
  }

  last_usage_ = Usage::kTransferDestination;
  last_written_range_ = std::make_pair<u32, u32>(0, 0);

  upload_first_ = command_processor_.GetVulkanSettings().shared_memory_upload_first.Get();
  if (upload_first_) {
    submission_accessed_pages_.assign(((kBufferSize >> GetPageSizeLog2()) + 63) >> 6, 0);
  }

  upload_buffer_pool_ = std::make_unique<gpu::vulkan::VulkanUploadBufferPool>(
      vulkan_device, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      rex::RoundUpPow2(gpu::vulkan::VulkanUploadBufferPool::kDefaultPageSize,
                       static_cast<size_t>(1) << GetPageSizeLog2()));

  return true;
}

void VulkanSharedMemory::Shutdown(bool from_destructor) {
  upload_buffer_pool_.reset();

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, buffer_);
  for (VkDeviceMemory memory : buffer_memory_) {
    dfn.vkFreeMemory(device, memory, nullptr);
  }
  buffer_memory_.clear();

  if (!from_destructor) {
    ShutdownCommon();
  }
}

void VulkanSharedMemory::CompletedSubmissionUpdated() {
  upload_buffer_pool_->Reclaim(command_processor_.GetCompletedSubmission());
}

void VulkanSharedMemory::EndSubmission() {
  upload_buffer_pool_->FlushWrites();
  if (upload_first_used_) {
    // Make the uploads done before the rest of the submission visible to it.
    VkPipelineStageFlags stage_mask;
    VkAccessFlags access_mask;
    GetAllUsagesMasks(stage_mask, access_mask);
    VkBufferMemoryBarrier barrier = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                     nullptr,
                                     VK_ACCESS_TRANSFER_WRITE_BIT,
                                     access_mask,
                                     VK_QUEUE_FAMILY_IGNORED,
                                     VK_QUEUE_FAMILY_IGNORED,
                                     buffer_,
                                     0,
                                     VK_WHOLE_SIZE};
    command_processor_.GetUploadCommandBuffer().CmdVkPipelineBarrier(
        VK_PIPELINE_STAGE_TRANSFER_BIT, stage_mask, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    upload_first_used_ = false;
  }
  std::fill(submission_accessed_pages_.begin(), submission_accessed_pages_.end(), 0);
}

void VulkanSharedMemory::RangeAccessedByGpu(u32 start, u32 length) {
  if (!length || submission_accessed_pages_.empty()) {
    return;
  }
  u32 page_last = (start + length - 1) >> GetPageSizeLog2();
  for (u32 page = start >> GetPageSizeLog2(); page <= page_last; ++page) {
    submission_accessed_pages_[page >> 6] |= u64{1} << (page & 63);
  }
}

void VulkanSharedMemory::Use(Usage usage, std::pair<u32, u32> written_range) {
  written_range.first = std::min(written_range.first, kBufferSize);
  written_range.second = std::min(written_range.second, kBufferSize - written_range.first);
  REX_ASSERT(usage != Usage::kRead || !written_range.second);
  SharedMemoryUsageBarrier barrier = GetSharedMemoryUsageBarrier(
      last_usage_, last_written_range_.second, usage, written_range.second);
  if (barrier != SharedMemoryUsageBarrier::kNone) {
    SharedMemoryUsageMasks src =
        GetSharedMemoryUsageMasks(last_usage_, guest_shader_pipeline_stages_);
    SharedMemoryUsageMasks dst = GetSharedMemoryUsageMasks(usage, guest_shader_pipeline_stages_);
    VkDeviceSize offset, size;
    switch (barrier) {
      case SharedMemoryUsageBarrier::kLastWrittenRange:
        offset = static_cast<VkDeviceSize>(last_written_range_.first);
        size = static_cast<VkDeviceSize>(last_written_range_.second);
        break;
      case SharedMemoryUsageBarrier::kWrittenRange:
        offset = static_cast<VkDeviceSize>(written_range.first);
        size = static_cast<VkDeviceSize>(written_range.second);
        break;
      default:
        offset = 0;
        size = VK_WHOLE_SIZE;
        last_usage_ = usage;
        break;
    }
    command_processor_.PushBufferMemoryBarrier(
        buffer_, offset, size, src.stage_mask, dst.stage_mask, src.access_mask, dst.access_mask,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
  }
  last_written_range_ = written_range;
}

bool VulkanSharedMemory::AllocateSparseHostGPUMemoryRange(u32 offset_allocations,
                                                          u32 length_allocations) {
  if (!length_allocations) {
    return true;
  }

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  VkMemoryAllocateInfo memory_allocate_info;
  memory_allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  memory_allocate_info.pNext = nullptr;
  memory_allocate_info.allocationSize = length_allocations
                                        << GetHostGPUMemorySparseGranularityLog2();
  memory_allocate_info.memoryTypeIndex = buffer_memory_type_;
  VkDeviceMemory memory;
  if (dfn.vkAllocateMemory(device, &memory_allocate_info, nullptr, &memory) != VK_SUCCESS) {
    REXGPU_FAIL(false, "Shared memory failed to allocate sparse buffer memory");
  }
  buffer_memory_.push_back(memory);

  VkSparseMemoryBind bind;
  bind.resourceOffset = offset_allocations << GetHostGPUMemorySparseGranularityLog2();
  bind.size = memory_allocate_info.allocationSize;
  bind.memory = memory;
  bind.memoryOffset = 0;
  bind.flags = 0;
  VkPipelineStageFlags bind_wait_stage_mask =
      VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_TRANSFER_BIT;
  if (vulkan_device->GetProperties().tessellationShader) {
    bind_wait_stage_mask |= VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT;
  }
  command_processor_.SparseBindBuffer(buffer_, 1, &bind, bind_wait_stage_mask);

  return true;
}

bool VulkanSharedMemory::UploadRanges(const std::vector<std::pair<u32, u32>>& upload_page_ranges) {
  if (upload_page_ranges.empty()) {
    return true;
  }
  // The copies and their barriers count as uploads in the GPU time breakdown.
  const GPUTimeCategory previous_category = command_processor_.GetGPUTimeCategory();
  command_processor_.SetGPUTimeCategory(GPUTimeCategory::kUpload);
  // Pages that no command in the current submission has accessed yet can be uploaded before all of
  // them, in the upload command buffer, without ending the render pass. Pages already accessed
  // (rewritten by the guest between two draws, for instance) must be uploaded in order.
  bool upload_first = upload_first_;
  for (auto upload_range : upload_page_ranges) {
    for (u32 page = upload_range.first;
         upload_first && page < upload_range.first + upload_range.second; ++page) {
      upload_first = !(submission_accessed_pages_[page >> 6] & (u64{1} << (page & 63)));
    }
  }
  DeferredCommandBuffer* command_buffer_ptr;
  if (upload_first) {
    command_buffer_ptr = &command_processor_.GetUploadCommandBuffer();
    if (!upload_first_used_) {
      // Order the uploads after the accesses in the previous submissions. The usage tracking (Use)
      // is only for the main command buffer, and the barrier in EndSubmission leaves the buffer
      // readable and writable.
      upload_first_used_ = true;
      VkPipelineStageFlags stage_mask;
      VkAccessFlags access_mask;
      GetAllUsagesMasks(stage_mask, access_mask);
      VkBufferMemoryBarrier barrier = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                       nullptr,
                                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                       VK_ACCESS_TRANSFER_WRITE_BIT,
                                       VK_QUEUE_FAMILY_IGNORED,
                                       VK_QUEUE_FAMILY_IGNORED,
                                       buffer_,
                                       0,
                                       VK_WHOLE_SIZE};
      command_buffer_ptr->CmdVkPipelineBarrier(stage_mask, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                               nullptr, 1, &barrier, 0, nullptr);
    }
  } else {
    // The ranges are sorted, so front and back bound the barrier.
    Use(Usage::kTransferDestination,
        std::make_pair(upload_page_ranges.front().first << GetPageSizeLog2(),
                       (upload_page_ranges.back().first + upload_page_ranges.back().second -
                        upload_page_ranges.front().first)
                           << GetPageSizeLog2()));
    command_processor_.SubmitBarriers(true);
    command_buffer_ptr = &command_processor_.GetDeferredCommandBuffer();
  }
  DeferredCommandBuffer& command_buffer = *command_buffer_ptr;
  REX_PROFILE_SCOPE("Shared memory upload");
  REX_PROFILE_GPU_SCOPE(command_buffer.GetProfileZones(), "Shared memory upload");
  u64 submission_current = command_processor_.GetCurrentSubmission();
  bool successful = true;
  upload_regions_.clear();
  VkBuffer upload_buffer_previous = VK_NULL_HANDLE;
  for (auto upload_range : upload_page_ranges) {
    u32 upload_range_start = upload_range.first;
    u32 upload_range_length = upload_range.second;
    while (upload_range_length) {
      VkBuffer upload_buffer;
      VkDeviceSize upload_buffer_offset, upload_buffer_size;
      u8* upload_buffer_mapping = upload_buffer_pool_->RequestPartial(
          submission_current, upload_range_length << GetPageSizeLog2(),
          static_cast<size_t>(1) << GetPageSizeLog2(), upload_buffer, upload_buffer_offset,
          upload_buffer_size);
      if (upload_buffer_mapping == nullptr) {
        REXGPU_ERROR("Shared memory: Failed to get a Vulkan upload buffer");
        successful = false;
        break;
      }
      // Marking again would hide a write made since the pages were hashed.
      if (!AreUploadRangesMarkedValid()) {
        MarkRangeValid(upload_range_start << GetPageSizeLog2(),
                       static_cast<u32>(upload_buffer_size), false);
      }
      const u8* upload_source =
          GetPhysicalForRead(GetMemory(), upload_range_start << GetPageSizeLog2(),
                             static_cast<u32>(upload_buffer_size));
      if (!upload_source) {
        successful = false;
        break;
      }
      std::memcpy(upload_buffer_mapping, upload_source, upload_buffer_size);
      if (upload_buffer_previous != upload_buffer && !upload_regions_.empty()) {
        REX_ASSERT(upload_buffer_previous != VK_NULL_HANDLE);
        command_buffer.CmdVkCopyBuffer(upload_buffer_previous, buffer_,
                                       static_cast<u32>(upload_regions_.size()),
                                       upload_regions_.data());
        upload_regions_.clear();
      }
      upload_buffer_previous = upload_buffer;
      VkBufferCopy& upload_region = upload_regions_.emplace_back();
      upload_region.srcOffset = upload_buffer_offset;
      upload_region.dstOffset = static_cast<VkDeviceSize>(upload_range_start) << GetPageSizeLog2();
      upload_region.size = upload_buffer_size;
      u32 upload_buffer_pages = static_cast<u32>(upload_buffer_size >> GetPageSizeLog2());
      upload_range_start += upload_buffer_pages;
      upload_range_length -= upload_buffer_pages;
    }
    if (!successful) {
      break;
    }
  }
  if (!upload_regions_.empty()) {
    REX_ASSERT(upload_buffer_previous != VK_NULL_HANDLE);
    command_buffer.CmdVkCopyBuffer(upload_buffer_previous, buffer_,
                                   static_cast<u32>(upload_regions_.size()),
                                   upload_regions_.data());
    upload_regions_.clear();
  }
  command_processor_.SetGPUTimeCategory(previous_category);
  return successful;
}

void VulkanSharedMemory::GetAllUsagesMasks(VkPipelineStageFlags& stage_mask,
                                           VkAccessFlags& access_mask) const {
  stage_mask = 0;
  access_mask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  for (Usage usage : {Usage::kRead, Usage::kGuestDrawReadWrite, Usage::kComputeWrite,
                      Usage::kTransferDestination}) {
    const SharedMemoryUsageMasks masks =
        GetSharedMemoryUsageMasks(usage, guest_shader_pipeline_stages_);
    stage_mask |= masks.stage_mask;
    access_mask |= masks.access_mask;
  }
}

}  // namespace rex::gpu::vulkan
