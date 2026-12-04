// Copyright 2026 Fable II Recomp contributors.
// Released under the BSD license; see LICENSE in the SDK root.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>

namespace rex::graphics {

// Single-thread host swap limiter (each instance is used by one thread only).
// It neither changes the guest clock nor advertises a different video mode.
// Late frames reset the schedule, not burst.
class FrameLimiter {
 public:
  FrameLimiter();  // Out of line: VblankClock is incomplete here.
  ~FrameLimiter();
  FrameLimiter(const FrameLimiter&) = delete;
  FrameLimiter& operator=(const FrameLimiter&) = delete;
  // vblank_sync: instead of the software clock, wait for the display's next
  // real vertical blank (Windows: IDXGIOutput::WaitForVBlank on the monitor
  // showing the game window), so swaps stay phase-locked to the refresh instead
  // of drifting against it. A frame that arrives after a vblank it hasn't
  // waited for goes through at once, so there is at most one swap per refresh
  // (or per N refreshes when frames_per_second is 1/N of the refresh rate).
  // Falls back to the software clock when no output can be waited on, and
  // always on non-Windows platforms.
  // vblank_offset_ms: release the swap this long after the vblank.
  // vsync: also pace on the vblank (at most one swap per refresh when
  // frames_per_second is 0), but only where the vblank can honour the limit
  // exactly (the refresh rate or 1/N of it); otherwise the software clock keeps
  // applying frames_per_second as before.
  void Pace(int frames_per_second, bool vblank_sync = false, int vblank_offset_ms = 0,
            bool vsync = false) {
    const bool limit_on_vblank = vblank_sync && frames_per_second > 0;
    if ((limit_on_vblank && PaceToVblank(frames_per_second, vblank_offset_ms, false)) ||
        (vsync && !limit_on_vblank && PaceToVblank(frames_per_second, vblank_offset_ms, true))) {
      rate_ = 0;
      return;
    }
    if (frames_per_second <= 0 || frames_per_second > 240) {
      rate_ = 0;
      return;
    }
    auto now = Clock::now();
    if (rate_ != frames_per_second) {
      previous_ = now;
      rate_ = frames_per_second;
      return;
    }
    auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(1.0 / frames_per_second));
    auto deadline = previous_ + period;
    // Advance by the period, not to the wake time, so timer overshoot doesn't
    // add up into a lower rate. Only a whole period late resets the schedule.
    if (now < deadline) {
      WaitUntil(deadline);
      previous_ = deadline;
    } else {
      previous_ = now - deadline < period ? deadline : now;
    }
  }

 private:
  using Clock = std::chrono::steady_clock;
  void WaitUntil(Clock::time_point deadline);
  // Returns false if vblank sync isn't available (the caller then falls back).
  // exact_only: also return false, without waiting, when frames_per_second
  // isn't the refresh rate or 1/N of it. 0 frames_per_second means one swap per
  // refresh.
  bool PaceToVblank(int frames_per_second, int offset_ms, bool exact_only);
#ifdef _WIN32
  class VblankClock;
  std::unique_ptr<VblankClock> vblank_clock_;
  bool vblank_clock_failed_ = false;
  uint64_t vblank_seen_ = 0;  // Vblank count the last swap went through on.
#endif
  void* timer_ = nullptr;
  bool timer_attempted_ = false;
  Clock::time_point previous_{};
  int rate_ = 0;
};

}  // namespace rex::graphics
