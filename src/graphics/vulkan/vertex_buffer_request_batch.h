/**
 * @file        src/graphics/vulkan/vertex_buffer_request_batch.h
 * @brief       Requests the vertex buffers of a draw from shared memory together
 *              (vulkan_batch_vertex_buffer_requests)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * Adapted from NSA88's Fable II Vulkan work (himdo/Fable-2-Recomp#301).
 */

#pragma once

#include <array>
#include <cstdint>
#include <utility>

namespace rex::graphics::vulkan {

// IssueDraw makes sure the vertex buffer of every fetch slot the vertex shader
// uses is in the shared memory buffer: one SharedMemory::RequestRange per slot
// that isn't known to be resident. When several of them have pages to upload,
// each request is a separate upload (its own barrier, which ends the render
// pass, and its own copy). Collecting them and making one RequestRanges call
// uploads all of them at once. The ranges are exactly the ones that would be
// requested one by one (RequestRanges only joins ranges that touch or overlap,
// never across a gap).
//
// A slot is only recorded as resident (publish) after the request that covers
// it succeeded, so after a failure all the slots of the batch are requested
// again by the next draw, as a failed single request is.
class VertexBufferRequestBatch {
 public:
  static constexpr uint32_t kMaxRanges = 8;

  // batch false: each request is made by itself (Add always asks for a Flush).
  explicit VertexBufferRequestBatch(bool batch) : batch_(batch) {}

  // Adds the buffer of a vertex fetch slot (address and size in dwords, as in
  // the fetch constant). Returns whether Flush must be called before the next
  // Add: when not batching, or when the batch is full.
  bool Add(uint32_t slot, uint32_t address_dwords, uint32_t size_dwords) {
    slots_[count_] = {slot, address_dwords, size_dwords};
    ranges_[count_] = {address_dwords << 2, size_dwords << 2};
    ++count_;
    return !batch_ || count_ >= kMaxRanges;
  }

  uint32_t count() const { return count_; }
  // The byte range of the first buffer in the batch, for error messages.
  std::pair<uint32_t, uint32_t> first_range() const { return ranges_[0]; }

  // request(const std::pair<uint32_t, uint32_t>* ranges, uint32_t count) ->
  //   bool: requests the byte ranges (SharedMemory::RequestRanges).
  // publish(uint32_t slot, uint32_t address_dwords, uint32_t size_dwords):
  //   records a slot as resident, called for each slot after a successful
  //   request.
  // Empties the batch either way. Returns the result of the request (true if
  // the batch was empty).
  template <typename Request, typename Publish>
  bool Flush(Request&& request, Publish&& publish) {
    if (!count_) {
      return true;
    }
    const uint32_t count = count_;
    count_ = 0;
    if (!request(ranges_.data(), count)) {
      return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
      publish(slots_[i].slot, slots_[i].address_dwords, slots_[i].size_dwords);
    }
    return true;
  }

 private:
  struct Slot {
    uint32_t slot;
    uint32_t address_dwords;
    uint32_t size_dwords;
  };
  std::array<Slot, kMaxRanges> slots_;
  std::array<std::pair<uint32_t, uint32_t>, kMaxRanges> ranges_;
  uint32_t count_ = 0;
  bool batch_;
};

}  // namespace rex::graphics::vulkan
