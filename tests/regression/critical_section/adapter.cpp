// Standalone correctness adapter. The Python driver inserts the checked
// upstream and candidate functions into private namespaces on stdin.
#include <rex/system/xtypes.h>
#include <rex/thread/atomic.h>
#include <atomic>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <semaphore>
#include <thread>
#include <vector>

#define REQUIRE(x)                                                 \
  do {                                                             \
    if (!(x)) {                                                    \
      std::fprintf(stderr, "failure line %d: %s\n", __LINE__, #x); \
      std::abort();                                                \
    }                                                              \
  } while (false)
#undef assert_true
#define assert_true(x) REQUIRE(x)
#define REXKRNL_IMPORT_TRACE(...) ((void)0)
using namespace rex;

// DISPATCH_HEADER
struct X_KEVENT {};
struct XThread {
  uint32_t guest = 1;
  static XThread* GetCurrentThread() {
    static thread_local XThread t;
    return &t;
  }
  uint32_t guest_object() const { return guest; }
};
static std::binary_semaphore completion(0);
static std::atomic_uint waiters{0}, signals{0};
static thread_local bool scripted = false;
static thread_local unsigned attempts = 0, exclusive = 0, releaseAt = 0, reacquireAt = 0;
static thread_local bool simulatedWait = false, changeBeforeIncrement = false;
static thread_local unsigned nextOwner = 0;
static thread_local void (*releaseOwner)(void*) = nullptr;

static void xeKeWaitForSingleObject(void* object, unsigned reason, unsigned mode,
                                    unsigned alertable, void* timeout) {
  REQUIRE(reason == 8 && !mode && !alertable && !timeout);
  if (scripted) {
    simulatedWait = true;
    releaseOwner(object);
    return;
  }
  ++waiters;
  completion.acquire();
}
static void xeKeSetEvent(X_KEVENT*, unsigned increment, unsigned wait) {
  REQUIRE(increment == 1 && !wait);
  ++signals;
  completion.release();
}

template <typename CS>
static void step(CS cs) {
  if (!scripted)
    return;
  ++attempts;
  if (attempts == releaseAt) {
    cs->owning_thread = 0;
    cs->recursion_count = 0;
    cs->lock_count = -1;
  }
  if (attempts == reacquireAt) {
    cs->owning_thread = ++nextOwner;
    cs->recursion_count = 1;
    cs->lock_count = 0;
  }
}
template <typename CS>
static void fallback(CS cs) {
  if (scripted && changeBeforeIncrement) {
    cs->owning_thread = 0;
    cs->recursion_count = 0;
    cs->lock_count = -1;
  }
}
static bool cas(int32_t old_value, int32_t new_value, volatile int32_t* value) {
  if (scripted)
    ++exclusive;
  return rex::thread::atomic_cas(old_value, new_value, value);
}

namespace legacy {
// ORIGINAL
}
namespace candidate {
// CANDIDATE
}

struct Snapshot {
  uint8_t bytes[28];
  unsigned probes, claims;
  bool waited;
};

template <typename CS, auto Initialize, auto Enter, auto Try, auto Leave>
static Snapshot serial(uint32_t spin, unsigned mode, unsigned release, unsigned reacquire) {
  alignas(8) CS cs{};
  static_assert(sizeof(CS) == 28 && offsetof(CS, lock_count) == 16 &&
                offsetof(CS, owning_thread) == 24);
  scripted = true;
  XThread::GetCurrentThread()->guest = 0x12345678;
  attempts = exclusive = 0;
  simulatedWait = false;
  nextOwner = 0x02468135;
  changeBeforeIncrement = mode == 3;
  releaseAt = release;
  reacquireAt = reacquire;
  releaseOwner = [](void* p) {
    auto* c = static_cast<CS*>(p);
    REQUIRE(c->lock_count == 1 && c->recursion_count == 1);
    c->owning_thread = 0;
    c->recursion_count = 0;
    rex::thread::atomic_dec(&c->lock_count);
  };
  auto ptr = rex::MappedPtr<CS>::from_host(&cs);
  Initialize(&cs, 0, spin);
  const uint32_t encoded = (spin + 255u) >> 8;
  const auto budget = (encoded < 255 ? encoded : 255u) * 256u;
  REQUIRE(cs.header.absolute * 256u == budget);
  if (mode == 1) {
    REQUIRE(Try(ptr));
    REQUIRE(Try(ptr));
    Leave(ptr);
    REQUIRE(cs.lock_count == 0 && cs.recursion_count == 1);
  } else if (mode >= 2) {
    cs.owning_thread = nextOwner;
    cs.recursion_count = 1;
    cs.lock_count = 0;
    REQUIRE(!Try(ptr));
  }
  Enter(ptr);
  REQUIRE(cs.owning_thread == 0x12345678u);
  REQUIRE(cs.recursion_count == int(mode == 1 ? 2 : 1));
  REQUIRE(cs.lock_count == int(mode == 1));
  REQUIRE(attempts <= budget);
  if (mode == 3)
    REQUIRE(!simulatedWait);
  Snapshot s{};
  std::memcpy(s.bytes, &cs, sizeof(cs));
  s.probes = attempts;
  s.claims = exclusive;
  s.waited = simulatedWait;
  if (mode == 1)
    Leave(ptr);
  Leave(ptr);
  REQUIRE(cs.lock_count == -1 && cs.recursion_count == 0 && cs.owning_thread == 0);
  scripted = false;
  return s;
}

#define VERSION(NS)                                                            \
  NS::X_RTL_CRITICAL_SECTION, NS::xeRtlInitializeCriticalSectionAndSpinCount,  \
      NS::RtlEnterCriticalSection_entry, NS::RtlTryEnterCriticalSection_entry, \
      NS::RtlLeaveCriticalSection_entry

static unsigned comparisons;
static void compare(uint32_t spin, unsigned mode, unsigned release = 0, unsigned reclaim = 0) {
  auto a = serial<VERSION(legacy)>(spin, mode, release, reclaim);
  auto b = serial<VERSION(candidate)>(spin, mode, release, reclaim);
  REQUIRE(!std::memcmp(a.bytes, b.bytes, sizeof(a.bytes)));
  REQUIRE(a.probes == b.probes && a.waited == b.waited);
  REQUIRE(b.claims <= a.claims);
#if REX_ARCH_AMD64 && (defined(__clang__) || defined(__GNUC__))
  if (mode == 2 && spin == 4000 && !release) {
    REQUIRE(a.claims == 4096 && b.claims == 2 && b.waited);
  }
#endif
  ++comparisons;
}

// A deterministic handoff has no concurrent owner writes before the wait.
// It is used on both versions. The contended stress test runs on the patched
// variant only, since the legacy owner field is a non-atomic guest word.
template <typename CS, auto Initialize, auto Enter, auto Try, auto Leave>
static void handoff() {
  alignas(8) CS cs{};
  auto ptr = rex::MappedPtr<CS>::from_host(&cs);
  Initialize(&cs, 0, 4000);
  XThread::GetCurrentThread()->guest = 1;
  const unsigned w = waiters, s = signals;
  unsigned payload = 0;
  Enter(ptr);
  std::thread other([&] {
    XThread::GetCurrentThread()->guest = 2;
    REQUIRE(!Try(ptr));
    Enter(ptr);
    REQUIRE(payload == 31);
    payload = 32;
    Leave(ptr);
  });
  while (waiters.load() == w)
    std::this_thread::yield();
  payload = 31;
  Leave(ptr);
  other.join();
  REQUIRE(payload == 32 && waiters == w + 1 && signals == s + 1 && cs.lock_count == -1);
}

static void concurrent(uint32_t spin) {
  using namespace candidate;
  alignas(8) X_RTL_CRITICAL_SECTION cs{};
  xeRtlInitializeCriticalSectionAndSpinCount(&cs, 0, spin);
  auto ptr = rex::MappedPtr<X_RTL_CRITICAL_SECTION>::from_host(&cs);
  REQUIRE(HasAtomicOwner(&cs));
  // The packed ABI also permits inspecting the alignment guard without
  // attempting an unaligned interlocked operation on unsupported hosts.
  alignas(8) std::byte packed[sizeof(X_RTL_CRITICAL_SECTION) + 1]{};
  auto* unaligned = ::new (packed + 1) X_RTL_CRITICAL_SECTION{};
  REQUIRE(!HasAtomicOwner(unaligned));
#if REX_ARCH_AMD64 && (defined(__clang__) || defined(__GNUC__))
  REQUIRE(!IsContended(&unaligned->lock_count));
#endif
  std::vector<std::thread> v;
  constexpr unsigned threads = 6, iterations = 1024;
  std::barrier start(threads);
  unsigned payload = 0;
  std::atomic_int inside{0};
  for (unsigned i = 1; i <= threads; ++i)
    v.emplace_back([&, i] {
      XThread::GetCurrentThread()->guest = i;
      start.arrive_and_wait();
      for (unsigned k = 0; k < iterations; ++k) {
        if (!(k % 3) || !RtlTryEnterCriticalSection_entry(ptr))
          RtlEnterCriticalSection_entry(ptr);
        REQUIRE(++inside == 1);
        REQUIRE(ReadOwner(&cs) == i && cs.recursion_count == 1);
        ++payload;
        if (!(k % 5)) {
          RtlEnterCriticalSection_entry(ptr);
          REQUIRE(RtlTryEnterCriticalSection_entry(ptr));
          REQUIRE(cs.recursion_count == 3);
          RtlLeaveCriticalSection_entry(ptr);
          RtlLeaveCriticalSection_entry(ptr);
        }
        REQUIRE(--inside == 0);
        RtlLeaveCriticalSection_entry(ptr);
      }
    });
  for (auto& t : v)
    t.join();
  REQUIRE(payload == threads * iterations && cs.lock_count == -1);
  REQUIRE(cs.recursion_count == 0 && ReadOwner(&cs) == 0 && waiters == signals);
}

int main() {
  for (uint32_t spin = 0; spin <= 255u * 256u; spin += 256u) {
    compare(spin, 0);
    compare(spin, 1);
    compare(spin, 2);
    compare(spin, 3);
  }
  for (uint32_t spin :
       {1u, 255u, 257u, 4000u, 65281u, 65535u, UINT32_MAX - 255u, UINT32_MAX - 254u, UINT32_MAX})
    for (unsigned mode = 0; mode < 4; ++mode)
      compare(spin, mode);
  for (unsigned i = 1; i <= 4096; ++i) {
    compare(4000, 2, i);
    compare(4000, 2, i, i);
  }
  handoff<VERSION(legacy)>();
  handoff<VERSION(candidate)>();
  for (uint32_t spin : {0u, 256u, 4000u, 65280u})
    concurrent(spin);
  std::printf("PASS %u state/ABI comparisons, 2 forced handoffs, 24576 contended entries\n",
              comparisons);
#if REX_ARCH_AMD64 && (defined(__clang__) || defined(__GNUC__))
  std::puts(
      "PASS fixed contention: 4096 probes, 4096 baseline CAS attempts, 2 candidate CAS attempts");
#endif
}
