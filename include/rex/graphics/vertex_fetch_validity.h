#pragma once

#include <atomic>
#include <cstdint>

namespace rex::graphics {

// A vertex fetch descriptor can stay unchanged while the CPU replaces its
// backing data. The command processor is the sole consumer. Guest writes
// and failed uploads may invalidate pages even during a batched request.
class VertexFetchValidity {
 public:
  void Invalidate() { pending_.store(true, std::memory_order_release); }

  // Consume before collecting ranges, never after submission. A concurrent
  // invalidation then remains pending for the next draw.
  void BeginDraw(uint64_t (&synced)[2]) {
    if (pending_.load(std::memory_order_acquire) &&
        pending_.exchange(false, std::memory_order_acquire)) {
      synced[0] = synced[1] = 0;
    }
  }

  // The range has already been checked against the shared memory bounds.
  // Read the same page flags as RequestRanges without a lock per vertex slot.
  static bool PagesValid(uint64_t* flags, uint32_t first, uint32_t last) {
    for (uint32_t block = first >> 6; block <= last >> 6; ++block) {
      uint64_t needed = UINT64_MAX;
      if (block == (first >> 6)) {
        needed &= UINT64_MAX << (first & 63);
      }
      if (block == (last >> 6)) {
        needed &= UINT64_MAX >> (63 - (last & 63));
      }
      if ((std::atomic_ref(flags[block]).load(std::memory_order_relaxed) & needed) != needed) {
        return false;
      }
    }
    return true;
  }

 private:
  std::atomic<bool> pending_{false};
};

// Fingerprints are computed from guest pages before staging. A CPU write
// between hashing A and copying B can leave the host copy tagged as A.
// If the guest returns to A, the next upload would incorrectly be skipped.
// Recheck the protection bits after the copy and retire only suspect hashes.
// Never read the upload mapping back (it may be write-combined).
template <typename Resident, typename HashAt>
inline void ValidateStagedPageHashes(uint32_t first, uint32_t count, Resident resident,
                                     HashAt hash_at) {
  // Keep the staging reads ahead of the optimistic validity check.
  std::atomic_thread_fence(std::memory_order_acq_rel);
  if (!count || resident(first, count))
    return;
  for (uint32_t page = first; page < first + count; ++page) {
    if (count == 1 || !resident(page, 1))
      hash_at(page) = 0;
  }
}

}  // namespace rex::graphics
