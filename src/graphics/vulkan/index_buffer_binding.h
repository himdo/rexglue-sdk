/**
 * @file        src/graphics/vulkan/index_buffer_binding.h
 * @brief       Keeps the shared memory buffer bound as the index buffer across
 *              draws (vulkan_reuse_index_buffer_binding)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * Adapted from NSA88's Fable II Vulkan work (himdo/Fable-2-Recomp#301).
 */

#pragma once

#include <cstdint>

namespace rex::graphics::vulkan {

// Most indexed guest draws read their indices straight from guest memory: the
// shared memory buffer, bound at the address of the indices. Binding it at
// offset 0 instead and passing the address, in indices, as the firstIndex of
// vkCmdDrawIndexed reads the same indices, and the binding stays the same for
// every such draw with the same index size, so it's made only once.
//
// Index buffer bindings are state of the Vulkan command buffer: they last
// until another index buffer is bound, and a new command buffer has none.
// IndexBufferBindingState holds what this planner bound, and must be reset
// whenever the command buffer changes (VulkanCommandProcessor::BeginSubmission).
template <typename Buffer>
struct IndexBufferBindingState {
  // The buffer bound at offset 0 by an earlier plan, or a null handle if the
  // binding is unknown or something else.
  Buffer buffer = {};
  uint32_t index_size = 0;
};

struct IndexBufferBindPlan {
  // Whether to bind the buffer (at offset) before the draw.
  bool bind;
  uint64_t offset;
  // The firstIndex of vkCmdDrawIndexed.
  uint32_t first_index;
};

// reuse: vulkan_reuse_index_buffer_binding.
// guest_memory: buffer is the shared memory buffer, and offset is the guest
//   address of the indices in it (not a scratch, converted or built-in buffer).
// index_size: 2 or 4 bytes.
// buffer_size: the size of buffer, for the bounds of the draw.
// Draws that can't use the shared binding bind at their own offset (as without
// reuse), which also replaces any shared binding made earlier.
template <typename Buffer>
IndexBufferBindPlan PlanIndexBufferBind(IndexBufferBindingState<Buffer>& state, bool reuse,
                                        bool guest_memory, Buffer buffer, uint32_t index_size,
                                        uint64_t offset, uint32_t index_count,
                                        uint64_t buffer_size) {
  const IndexBufferBindPlan own_binding{true, offset, 0};
  if (!reuse || !guest_memory || !buffer || !index_count || (index_size != 2 && index_size != 4) ||
      (offset & (index_size - 1)) || offset >= buffer_size ||
      uint64_t(index_count) * index_size > buffer_size - offset) {
    state = {};
    return own_binding;
  }
  // firstIndex and firstIndex + indexCount must fit in 32 bits.
  const uint64_t first_index = offset / index_size;
  if (first_index > UINT32_MAX - index_count) {
    state = {};
    return own_binding;
  }
  const bool bound = state.buffer == buffer && state.index_size == index_size;
  state.buffer = buffer;
  state.index_size = index_size;
  return {!bound, 0, uint32_t(first_index)};
}

}  // namespace rex::graphics::vulkan
