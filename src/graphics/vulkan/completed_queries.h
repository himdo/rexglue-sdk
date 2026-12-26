#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace rex::graphics::vulkan {

// A single guest ZPASS query may cross render passes and submissions. Keep
// its exact host counts until both the end address and all results are known.
// All transitions run on the command processor thread. Only split queries
// require extra storage. Abandoning a query never publishes a partial count.
class SegmentedOcclusion {
 public:
  struct Result {
    uint32_t address;
    bool available;
    uint64_t samples;
  };

  void Issue() { ++outstanding_; }

  std::optional<Result> Complete(bool available, uint64_t samples) {
    if (!outstanding_)
      return std::nullopt;
    available_ &= available;
    if (available) {
      samples_ = samples > UINT64_MAX - samples_ ? UINT64_MAX : samples_ + samples;
    }
    --outstanding_;
    return Take();
  }

  std::optional<Result> Finish(uint32_t address) {
    address_ = address;
    ended_ = true;
    return Take();
  }

 private:
  std::optional<Result> Take() {
    if (!ended_ || outstanding_ || delivered_)
      return std::nullopt;
    delivered_ = true;
    return Result{address_, available_, available_ ? samples_ : 0};
  }
  uint64_t samples_ = 0;
  uint64_t outstanding_ = 0;
  uint32_t address_ = 0;
  bool ended_ = false;
  bool delivered_ = false;
  bool available_ = true;
};

// Read only issued, consecutive slots covered by a completed submission.
// A gap may contain a reset slot that will never become available. Don't
// cross submissions even if their pool indices happen to be consecutive.
template <typename Queue, typename Read, typename Deliver>
void DrainCompletedQueries(Queue& pending, uint64_t completed, Read read, Deliver deliver) {
  constexpr uint32_t kMaxBatch = 64;
  uint64_t values[kMaxBatch];
  while (!pending.empty() && pending.front().submission <= completed) {
    const uint64_t submission = pending.front().submission;
    const uint32_t first = pending.front().host_index;
    uint32_t count = 1;
    while (count < kMaxBatch && count < pending.size() && pending[count].submission == submission &&
           pending[count].host_index == uint64_t(first) + count) {
      ++count;
    }
    const bool success = read(first, count, values);
    for (uint32_t i = 0; i < count; ++i) {
      // Partial output on an unsuccessful bulk read is undefined. Retain
      // the original per-slot fallback for just the failed queries.
      uint64_t sample = 0;
      bool available = success;
      if (success) {
        sample = values[i];
      } else if (count > 1) {
        available = read(first + i, 1, &sample);
      }
      deliver(pending.front().end_address, available, sample);
      pending.pop_front();
    }
  }
}

}  // namespace rex::graphics::vulkan
