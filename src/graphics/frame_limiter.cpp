// Copyright 2026 Fable II Recomp contributors.
// Released under the BSD license; see LICENSE in the SDK root.
#include <rex/graphics/frame_limiter.h>
#include <thread>

#ifdef _WIN32
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <mutex>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi.h>
#include <wrl/client.h>
#endif

namespace rex::graphics {

#ifdef _WIN32
// Counts the real vertical blanks of the monitor that shows the game window, on
// its own thread (IDXGIOutput::WaitForVBlank blocks until the next one).
class FrameLimiter::VblankClock {
 public:
  VblankClock() {
    thread_ = std::thread([this] { Run(); });
  }
  ~VblankClock() {
    running_ = false;
    cv_.notify_all();
    if (thread_.joinable())
      thread_.join();
  }
  // True once a vblank has been seen.
  bool ok() const { return ok_.load(); }
  // True if no output could be waited on for a while.
  bool failed() const { return failed_.load(); }
  uint64_t count() const { return count_.load(); }
  // Smoothed refresh rate measured from the vblanks.
  double refresh_hz() const {
    double p = period_rep_.load();
    using Period = std::chrono::steady_clock::period;
    return p > 0 ? double(Period::den) / (double(Period::num) * p) : 60.0;
  }
  // steady_clock time of the latest vblank.
  std::chrono::steady_clock::time_point last_time() const {
    return std::chrono::steady_clock::time_point(
        std::chrono::steady_clock::duration(last_time_.load()));
  }
  // Waits until the count moves past `seen`; returns the new count (or the
  // unchanged one after the timeout).
  uint64_t WaitPast(uint64_t seen, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, timeout, [&] { return count_.load() != seen || !running_; });
    return count_.load();
  }

 private:
  // The monitor showing the largest visible window of this process.
  static HMONITOR GameMonitor() {
    struct Find {
      DWORD pid;
      HWND best;
      LONG best_area;
    } find{GetCurrentProcessId(), nullptr, 0};
    EnumWindows(
        [](HWND hwnd, LPARAM param) -> BOOL {
          auto* f = reinterpret_cast<Find*>(param);
          DWORD pid = 0;
          GetWindowThreadProcessId(hwnd, &pid);
          RECT r;
          if (pid == f->pid && IsWindowVisible(hwnd) && GetWindowRect(hwnd, &r)) {
            LONG area = (r.right - r.left) * (r.bottom - r.top);
            if (area > f->best_area) {
              f->best = hwnd;
              f->best_area = area;
            }
          }
          return TRUE;
        },
        reinterpret_cast<LPARAM>(&find));
    return find.best ? MonitorFromWindow(find.best, MONITOR_DEFAULTTOPRIMARY)
                     : MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
  }
  static Microsoft::WRL::ComPtr<IDXGIOutput> FindOutput() {
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    static HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
    if (!dxgi)
      return nullptr;
    auto create = reinterpret_cast<CreateFactoryFn>(GetProcAddress(dxgi, "CreateDXGIFactory1"));
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (!create || FAILED(create(__uuidof(IDXGIFactory1), &factory)))
      return nullptr;
    HMONITOR monitor = GameMonitor();
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT a = 0; factory->EnumAdapters1(a, &adapter) != DXGI_ERROR_NOT_FOUND; ++a) {
      Microsoft::WRL::ComPtr<IDXGIOutput> output;
      for (UINT o = 0; adapter->EnumOutputs(o, &output) != DXGI_ERROR_NOT_FOUND; ++o) {
        DXGI_OUTPUT_DESC desc;
        if (SUCCEEDED(output->GetDesc(&desc)) && desc.Monitor == monitor)
          return output;
      }
    }
    return nullptr;
  }
  void Run() {
    Microsoft::WRL::ComPtr<IDXGIOutput> output;
    auto last_lookup = std::chrono::steady_clock::now() - std::chrono::hours(1);
    int failures = 0;
    while (running_) {
      auto now = std::chrono::steady_clock::now();
      // Look the output up again every few seconds: the window may move to
      // another monitor.
      if (!output || now - last_lookup > std::chrono::seconds(3)) {
        last_lookup = now;
        auto found = FindOutput();
        if (found)
          output = found;
      }
      if (!output || FAILED(output->WaitForVBlank())) {
        output.Reset();
        if (++failures > 20)
          failed_ = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        continue;
      }
      failures = 0;
      ok_ = true;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        auto now_rep = std::chrono::steady_clock::now().time_since_epoch().count();
        auto prev_rep = last_time_.load();
        if (prev_rep) {
          // Smoothed refresh period, for converting the frame limit to a
          // number of vblanks per swap.
          double d = double(now_rep - prev_rep);
          double p = period_rep_.load();
          if (d > 0 && d < 1e9)
            period_rep_ = p > 0 ? p * 0.95 + d * 0.05 : d;
        }
        last_time_ = now_rep;
        ++count_;
      }
      cv_.notify_all();
    }
  }
  std::thread thread_;
  std::atomic<bool> running_{true};
  std::atomic<bool> ok_{false};
  std::atomic<bool> failed_{false};
  std::atomic<uint64_t> count_{0};
  std::atomic<std::chrono::steady_clock::rep> last_time_{0};
  std::atomic<double> period_rep_{0.0};
  std::mutex mutex_;
  std::condition_variable cv_;
};

bool FrameLimiter::PaceToVblank(int frames_per_second, int offset_ms, bool exact_only) {
  if (vblank_clock_failed_)
    return false;
  if (!vblank_clock_)
    vblank_clock_ = std::make_unique<VblankClock>();
  if (vblank_clock_->failed()) {
    vblank_clock_.reset();
    vblank_clock_failed_ = true;
    return false;
  }
  if (!vblank_clock_->ok())
    return false;  // Still starting: software clock meanwhile.
  // Refreshes per swap: 1 for a frame limit equal to the refresh rate, 2 for
  // half of it.
  double refreshes =
      frames_per_second > 0 ? vblank_clock_->refresh_hz() / double(frames_per_second) : 1.0;
  uint64_t per_swap = uint64_t(std::max(1L, std::lround(refreshes)));
  // A limit above the refresh rate is capped to it; one between two divisors
  // (60 on a 144 Hz display) can't be paced on the vblank without changing it.
  if (exact_only && refreshes > 1.0 && std::abs(refreshes - double(per_swap)) > 0.05) {
    return false;
  }
  uint64_t target = vblank_seen_ + per_swap;
  uint64_t count = vblank_clock_->count();
  // Wait until enough vblanks have passed since the last swap; a late frame
  // (they already have) goes through at once. The timeout only guards against
  // a lost output (then the next call falls back or retries).
  for (int i = 0; count < target && i < 8; ++i) {
    count = vblank_clock_->WaitPast(count, std::chrono::milliseconds(100));
  }
  vblank_seen_ = count;
  if (offset_ms > 0) {
    auto deadline = vblank_clock_->last_time() + std::chrono::milliseconds(offset_ms);
    if (Clock::now() < deadline)
      WaitUntil(deadline);
  }
  return true;
}
#else
bool FrameLimiter::PaceToVblank(int, int, bool) {
  return false;
}
#endif

FrameLimiter::FrameLimiter() = default;

FrameLimiter::~FrameLimiter() {
#ifdef _WIN32
  if (timer_) CloseHandle(static_cast<HANDLE>(timer_));
#endif
}

void FrameLimiter::WaitUntil(Clock::time_point deadline) {
#ifdef _WIN32
  if (!timer_attempted_) {
    timer_attempted_ = true;
    timer_ = CreateWaitableTimerExW(nullptr, nullptr,
                                   CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                   TIMER_MODIFY_STATE | SYNCHRONIZE);
  }
  // No global timer-resolution change or spin loop. Older Windows can fall
  // back to the standard wait, with correspondingly coarser pacing.
  if (timer_) {
    while (Clock::now() < deadline) {
      auto remaining = std::chrono::duration_cast<std::chrono::nanoseconds>(
          deadline - Clock::now()).count();
      if (remaining <= 0) return;
      LARGE_INTEGER due;
      due.QuadPart = -((remaining + 99) / 100);  // Relative 100 ns, rounded up.
      if (!SetWaitableTimer(static_cast<HANDLE>(timer_), &due, 0, nullptr,
                            nullptr, FALSE) ||
          WaitForSingleObject(static_cast<HANDLE>(timer_), INFINITE) != WAIT_OBJECT_0) {
        break;
      }
    }
    if (Clock::now() >= deadline) return;
  }
#endif
  std::this_thread::sleep_until(deadline);
}

}  // namespace rex::graphics
