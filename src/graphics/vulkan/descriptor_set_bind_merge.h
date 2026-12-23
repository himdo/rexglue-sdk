/**
 * @file        src/graphics/vulkan/descriptor_set_bind_merge.h
 * @brief       Joins the descriptor set binds of a guest draw into one call
 *              (vulkan_merge_descriptor_set_binds)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * Adapted from NSA88's Fable II Vulkan work (himdo/Fable-2-Recomp#301).
 */

#pragma once

#include <cstdint>

namespace rex::graphics::vulkan {

// The guest draw descriptor sets, as SpirvShaderTranslator numbers them:
// 0 shared memory and EDRAM, 1 constants (the only set with dynamic offsets),
// 2 vertex shader textures, 3 pixel shader textures.
//
// The common case after the first draw of a pass is that the constants and the
// pixel textures changed but the vertex textures did not, so sets 1 and 3 (and
// sometimes 0) need binding. VulkanCommandProcessor::UpdateBindings binds each
// contiguous run separately, which is two vkCmdBindDescriptorSets calls. Set 2
// between them is either a valid set that is already bound (binding it again
// changes nothing) or, when the vertex shader has no textures, a set of the
// empty layout, for which an empty set can be bound. Either way the runs can
// be joined into a single call that binds sets [0 or 1 .. 3].
//
// Only that exact shape is planned; everything else returns false and the
// caller binds the runs as before. Nothing is kept between draws: the plan is
// made from this draw's state alone.
struct MergedDescriptorSetBind {
  uint32_t first_set = 0;
  uint32_t set_count = 0;
};

// needed: the sets the current pipeline layout uses (bit per set).
// pending: the needed sets that are not bound to the command buffer yet.
// valid: the sets whose handles in sets[] hold this draw's contents.
// vertex_textures_empty: the pipeline layout has the empty layout at set 2
//   (the vertex shader uses no textures or samplers).
// sets: the current handles of sets 0 to 3; sets[2] is only read when the
//   vertex shader has textures (it may be stale otherwise).
// empty_set: a set allocated with the empty layout, or a null handle.
// merged_out: receives the four handles to bind from merged_out[first_set].
template <typename Set>
bool PlanMergedDescriptorSetBind(uint32_t needed, uint32_t pending, uint32_t valid,
                                 bool vertex_textures_empty, const Set* sets, Set empty_set,
                                 Set (&merged_out)[4], MergedDescriptorSetBind& plan_out) {
  // Sets 1 and 3 (and maybe 0) to bind, set 2 not.
  if (pending != 0b1010u && pending != 0b1011u) {
    return false;
  }
  // The pipeline layout must use exactly sets 0, 1, 3 and (unless empty) 2,
  // and every set that will be bound must hold this draw's contents.
  const uint32_t expected_needed = vertex_textures_empty ? 0b1011u : 0b1111u;
  if (needed != expected_needed || (valid & needed) != needed) {
    return false;
  }
  const Set vertex_set = vertex_textures_empty ? empty_set : sets[2];
  const bool binds_shared_memory = (pending & 0b0001u) != 0;
  if (!sets[1] || !vertex_set || !sets[3] || (binds_shared_memory && !sets[0])) {
    return false;
  }
  merged_out[0] = binds_shared_memory ? sets[0] : Set{};
  merged_out[1] = sets[1];
  merged_out[2] = vertex_set;
  merged_out[3] = sets[3];
  plan_out.first_set = binds_shared_memory ? 0 : 1;
  plan_out.set_count = 4 - plan_out.first_set;
  return true;
}

}  // namespace rex::graphics::vulkan
