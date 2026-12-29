/**
 * Unit tests for the stream read cache (src/filesystem/devices/stream_read_cache.h).
 *
 * The "disk" is an in-memory file with a read counter, so the tests can check
 * which reads reached it.
 */

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <catch2/catch_test_macros.hpp>

#include <rex/memory/mapped_memory.h>

#include "filesystem/devices/stream_read_cache.h"

using rex::filesystem::StreamReadCache;
using rex::filesystem::StreamReadCacheFile;
using rex::filesystem::StreamReadCacheMatches;

namespace {

constexpr size_t kBlock = 4096;

struct FakeFile {
  explicit FakeFile(size_t size, uint8_t seed = 1) : data(size) {
    for (size_t i = 0; i < size; ++i)
      data[i] = uint8_t(i * 31 + seed + (i >> 8));
  }

  bool Read(size_t offset, void* dst, size_t length, size_t* done) {
    reads.fetch_add(1);
    *done = 0;
    if (fail)
      return false;
    if (offset >= data.size())
      return true;
    const size_t count = std::min(length, data.size() - offset);
    std::memcpy(dst, data.data() + offset, count);
    *done = count;
    return true;
  }

  std::vector<uint8_t> data;
  std::atomic<int> reads{0};
  bool fail = false;
};

StreamReadCache::Config SmallConfig(size_t blocks) {
  StreamReadCache::Config config;
  config.block_size = kBlock;
  config.budget_bytes = blocks * kBlock;
  config.max_read = 16 * kBlock;
  config.guarded_copy = false;
  return config;
}

StreamReadCacheFile Identity(const FakeFile& file, uint64_t write_time = 1) {
  return {"/game/data/archive.bin", file.data.size(), write_time};
}

// Reads through the cache and checks the bytes against the fake file.
bool ReadAndCheck(StreamReadCache& cache, FakeFile& file, const StreamReadCacheFile& id,
                  size_t offset, size_t length) {
  std::vector<uint8_t> out(length, 0xCD);
  size_t done = 0;
  const bool ok =
      cache.Read(id, offset, std::span<uint8_t>(out), &done,
                 [&](size_t o, void* d, size_t l, size_t* n) { return file.Read(o, d, l, n); });
  if (!ok)
    return false;
  const size_t expect = offset < file.data.size() ? std::min(length, file.data.size() - offset) : 0;
  if (done != expect)
    return false;
  return std::memcmp(out.data(), file.data.data() + std::min(offset, file.data.size()), done) == 0;
}

}  // namespace

TEST_CASE("Stream read cache keeps a block on its second miss and hits after",
          "[filesystem][stream_read_cache]") {
  FakeFile file(64 * kBlock);
  StreamReadCache cache(SmallConfig(16));
  const auto id = Identity(file);

  // First miss only remembers the block, second miss fills it, third is a hit.
  REQUIRE(ReadAndCheck(cache, file, id, 100, 500));
  REQUIRE(ReadAndCheck(cache, file, id, 100, 500));
  const int reads_after_fill = file.reads.load();
  REQUIRE(ReadAndCheck(cache, file, id, 100, 500));
  REQUIRE(ReadAndCheck(cache, file, id, 700, 50));  // same block, other bytes

  CHECK(file.reads.load() == reads_after_fill);
  const auto stats = cache.GetStats();
  CHECK(stats.bypasses == 1);
  CHECK(stats.fills == 1);
  CHECK(stats.hits == 2);
  CHECK(stats.hit_bytes == 550);
  CHECK(stats.resident_blocks == 1);
  CHECK(stats.resident_bytes == kBlock);
}

TEST_CASE("Stream read cache serves an unaligned read across blocks exactly",
          "[filesystem][stream_read_cache]") {
  FakeFile file(64 * kBlock);
  StreamReadCache cache(SmallConfig(16));
  const auto id = Identity(file);

  const size_t offset = 3 * kBlock - 7;
  const size_t length = 2 * kBlock + 13;  // touches blocks 2 to 5
  REQUIRE(ReadAndCheck(cache, file, id, offset, length));
  REQUIRE(ReadAndCheck(cache, file, id, offset, length));
  const int reads = file.reads.load();
  REQUIRE(ReadAndCheck(cache, file, id, offset, length));
  REQUIRE(ReadAndCheck(cache, file, id, offset + 1, length - 2));
  CHECK(file.reads.load() == reads);
  CHECK(cache.GetStats().resident_blocks == 4);
}

TEST_CASE("Stream read cache caches the short last block of a file",
          "[filesystem][stream_read_cache]") {
  FakeFile file(5 * kBlock + 123);
  StreamReadCache cache(SmallConfig(16));
  const auto id = Identity(file);

  REQUIRE(ReadAndCheck(cache, file, id, 5 * kBlock + 10, 113));
  REQUIRE(ReadAndCheck(cache, file, id, 5 * kBlock + 10, 113));
  const int reads = file.reads.load();
  REQUIRE(ReadAndCheck(cache, file, id, 5 * kBlock, 123));
  CHECK(file.reads.load() == reads);
  CHECK(cache.GetStats().resident_bytes == 123);
}

TEST_CASE("Stream read cache sends empty, large and past-the-end reads to disk",
          "[filesystem][stream_read_cache]") {
  FakeFile file(64 * kBlock);
  StreamReadCache cache(SmallConfig(64));
  const auto id = Identity(file);

  for (int pass = 0; pass < 3; ++pass) {
    REQUIRE(ReadAndCheck(cache, file, id, 0, 0));
    REQUIRE(ReadAndCheck(cache, file, id, 0, 17 * kBlock));         // over max_read
    REQUIRE(ReadAndCheck(cache, file, id, 64 * kBlock - 10, 100));  // reaches past EOF
    REQUIRE(ReadAndCheck(cache, file, id, 64 * kBlock + 5, 100));   // starts past EOF
  }
  CHECK(file.reads.load() == 12);
  CHECK(cache.GetStats().bypasses == 12);
  CHECK(cache.GetStats().resident_blocks == 0);
}

TEST_CASE("Stream read cache stays under its budget and evicts the oldest block",
          "[filesystem][stream_read_cache]") {
  FakeFile file(64 * kBlock);
  StreamReadCache cache(SmallConfig(4));
  const auto id = Identity(file);

  for (size_t b = 0; b < 8; ++b) {
    REQUIRE(ReadAndCheck(cache, file, id, b * kBlock, 64));
    REQUIRE(ReadAndCheck(cache, file, id, b * kBlock, 64));
    CHECK(cache.GetStats().resident_bytes <= 4 * kBlock);
  }
  auto stats = cache.GetStats();
  CHECK(stats.resident_blocks == 4);
  CHECK(stats.evictions == 4);

  // Blocks 4..7 are resident; block 0 was evicted.
  int reads = file.reads.load();
  REQUIRE(ReadAndCheck(cache, file, id, 7 * kBlock, 64));
  REQUIRE(ReadAndCheck(cache, file, id, 4 * kBlock, 64));
  CHECK(file.reads.load() == reads);
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  CHECK(file.reads.load() == reads + 1);

  // Shrinking the budget evicts at once.
  cache.SetBudget(2 * kBlock);
  stats = cache.GetStats();
  CHECK(stats.resident_blocks == 2);
  CHECK(stats.resident_bytes == 2 * kBlock);
}

TEST_CASE("Stream read cache keeps reused blocks through one pass over the file",
          "[filesystem][stream_read_cache]") {
  FakeFile file(256 * kBlock);
  StreamReadCache cache(SmallConfig(8));
  const auto id = Identity(file);

  // Blocks 0 and 1 are read again and again.
  for (int i = 0; i < 2; ++i) {
    REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
    REQUIRE(ReadAndCheck(cache, file, id, kBlock, 64));
  }
  // One pass over the rest of the file, each block once.
  for (size_t b = 2; b < 256; ++b)
    REQUIRE(ReadAndCheck(cache, file, id, b * kBlock, kBlock));

  const int reads = file.reads.load();
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  REQUIRE(ReadAndCheck(cache, file, id, kBlock, 64));
  CHECK(file.reads.load() == reads);
  CHECK(cache.GetStats().evictions == 0);
}

TEST_CASE("Stream read cache drops a file that changed on disk",
          "[filesystem][stream_read_cache]") {
  FakeFile file(16 * kBlock, 1);
  StreamReadCache cache(SmallConfig(16));
  const auto before = Identity(file, 100);

  REQUIRE(ReadAndCheck(cache, file, before, 0, 256));
  REQUIRE(ReadAndCheck(cache, file, before, 0, 256));
  REQUIRE(cache.GetStats().resident_blocks == 1);

  // New contents and a new write time: the next open has a new identity.
  file.data = FakeFile(16 * kBlock, 9).data;
  const auto after = Identity(file, 200);
  REQUIRE(ReadAndCheck(cache, file, after, 0, 256));
  auto stats = cache.GetStats();
  CHECK(stats.invalidations == 1);
  CHECK(stats.resident_blocks == 0);

  // A different size alone is also a new identity.
  file.data.resize(15 * kBlock);
  const auto shorter = Identity(file, 200);
  REQUIRE(ReadAndCheck(cache, file, shorter, 0, 256));
  REQUIRE(ReadAndCheck(cache, file, shorter, 0, 256));
  REQUIRE(ReadAndCheck(cache, file, shorter, 0, 256));
  stats = cache.GetStats();
  CHECK(stats.invalidations == 2);
  CHECK(stats.hits == 1);
}

TEST_CASE("Stream read cache stops trusting a file that shrank under an open handle",
          "[filesystem][stream_read_cache]") {
  FakeFile file(16 * kBlock);
  StreamReadCache cache(SmallConfig(16));
  const auto id = Identity(file);  // taken before the truncation

  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  REQUIRE(ReadAndCheck(cache, file, id, 12 * kBlock, 64));  // ghost

  file.data.resize(12 * kBlock + 10);
  // The fill of block 12 comes back short: drop the file, answer from disk.
  REQUIRE(ReadAndCheck(cache, file, id, 12 * kBlock, 64));
  auto stats = cache.GetStats();
  CHECK(stats.invalidations == 1);
  CHECK(stats.resident_blocks == 0);

  // Until the file is opened again, every read of this identity goes to disk.
  const int reads = file.reads.load();
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  CHECK(file.reads.load() == reads + 2);

  // Reopened with its new size, it caches again.
  const auto reopened = Identity(file, 2);
  REQUIRE(ReadAndCheck(cache, file, reopened, 0, 64));
  REQUIRE(ReadAndCheck(cache, file, reopened, 0, 64));
  REQUIRE(ReadAndCheck(cache, file, reopened, 0, 64));
  CHECK(cache.GetStats().hits == 1);
}

TEST_CASE("Stream read cache passes a failed disk read through",
          "[filesystem][stream_read_cache]") {
  FakeFile file(16 * kBlock);
  StreamReadCache cache(SmallConfig(16));
  const auto id = Identity(file);

  file.fail = true;
  for (int i = 0; i < 3; ++i)
    CHECK_FALSE(ReadAndCheck(cache, file, id, 0, 64));
  CHECK(cache.GetStats().resident_blocks == 0);

  file.fail = false;
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  CHECK(cache.GetStats().hits == 1);
}

TEST_CASE("Stream read cache Invalidate drops a file", "[filesystem][stream_read_cache]") {
  FakeFile file(16 * kBlock);
  StreamReadCache cache(SmallConfig(16));
  const auto id = Identity(file);

  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  REQUIRE(cache.GetStats().resident_blocks == 1);
  cache.Invalidate(id.path);
  CHECK(cache.GetStats().resident_blocks == 0);
  CHECK(cache.GetStats().resident_bytes == 0);
  const int reads = file.reads.load();
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  CHECK(file.reads.load() == reads + 1);
}

TEST_CASE("Stream read cache with a zero budget never caches", "[filesystem][stream_read_cache]") {
  FakeFile file(16 * kBlock);
  StreamReadCache cache(SmallConfig(0));
  const auto id = Identity(file);
  for (int i = 0; i < 4; ++i)
    REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  CHECK(file.reads.load() == 4);
  CHECK(cache.GetStats().bypasses == 4);
}

TEST_CASE("Stream read cache gives concurrent readers the right bytes",
          "[filesystem][stream_read_cache]") {
  FakeFile file(128 * kBlock);
  // Small budget so readers race fills against evictions.
  StreamReadCache cache(SmallConfig(12));
  const auto id = Identity(file);

  std::atomic<int> bad{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(uint32_t(t) * 7919u + 1);
      for (int i = 0; i < 4000; ++i) {
        // Mostly a small hot set, sometimes anywhere in the file.
        const size_t span = (i % 4) ? 16 * kBlock : file.data.size();
        const size_t offset = rng() % span;
        const size_t length = 1 + rng() % (3 * kBlock);
        if (!ReadAndCheck(cache, file, id, offset, length))
          bad.fetch_add(1);
      }
    });
  }
  for (auto& thread : threads)
    thread.join();

  CHECK(bad.load() == 0);
  const auto stats = cache.GetStats();
  CHECK(stats.hits > 0);
  CHECK(stats.evictions > 0);
  CHECK(stats.resident_bytes <= 12 * kBlock);
}

TEST_CASE("Stream read cache gives concurrent readers the right bytes while a file is replaced",
          "[filesystem][stream_read_cache]") {
  FakeFile a(32 * kBlock, 1);
  FakeFile b(32 * kBlock, 9);
  StreamReadCache cache(SmallConfig(16));
  const StreamReadCacheFile id_a{"/game/data/archive.bin", a.data.size(), 1};
  const StreamReadCacheFile id_b{"/game/data/archive.bin", b.data.size(), 2};

  std::atomic<int> bad{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 6; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(uint32_t(t) + 17);
      for (int i = 0; i < 3000; ++i) {
        const bool use_a = ((i + t) & 1) != 0;
        FakeFile& file = use_a ? a : b;
        const size_t offset = rng() % (8 * kBlock);
        if (!ReadAndCheck(cache, file, use_a ? id_a : id_b, offset, 1 + rng() % kBlock)) {
          bad.fetch_add(1);
        }
      }
    });
  }
  for (auto& thread : threads)
    thread.join();
  CHECK(bad.load() == 0);
  CHECK(cache.GetStats().resident_bytes <= 16 * kBlock);
}

TEST_CASE("Stream read cache fails a read into a page it cannot write, without reading again",
          "[filesystem][stream_read_cache]") {
  FakeFile file(16 * kBlock);
  auto config = SmallConfig(16);
  config.guarded_copy = true;
  StreamReadCache cache(config);
  const auto id = Identity(file);

  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));  // block 0 is now resident
  REQUIRE(ReadAndCheck(cache, file, id, 0, 64));  // guarded copy works for a hit

#if defined(_WIN32)
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  const size_t page = size_t(info.dwPageSize);
  void* ro = VirtualAlloc(nullptr, page, MEM_RESERVE | MEM_COMMIT, PAGE_READONLY);
  REQUIRE(ro != nullptr);
#else
  const size_t page = size_t(sysconf(_SC_PAGESIZE));
  void* ro = mmap(nullptr, page, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(ro != MAP_FAILED);
#endif
  const int reads = file.reads.load();
  size_t done = 123;
  const bool ok =
      cache.Read(id, 0, std::span<uint8_t>(static_cast<uint8_t*>(ro), 64), &done,
                 [&](size_t o, void* d, size_t l, size_t* n) { return file.Read(o, d, l, n); });
  CHECK_FALSE(ok);
  CHECK(done == 0);
  CHECK(file.reads.load() == reads);
  CHECK(cache.GetStats().failed_copies == 1);
#if defined(_WIN32)
  VirtualFree(ro, 0, MEM_RELEASE);
#else
  munmap(ro, page);
#endif
}

TEST_CASE("Stream read cache GuardedCopy copies", "[filesystem][stream_read_cache]") {
  std::vector<uint8_t> src(10000), dst(10000, 0);
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = uint8_t(i * 7);
  REQUIRE(StreamReadCache::GuardedCopy(src.data(), dst.data(), src.size()));
  CHECK(src == dst);
  CHECK(StreamReadCache::GuardedCopy(src.data(), dst.data(), 0));
}

TEST_CASE("Stream read cache mapped view copies from the mapping",
          "[filesystem][stream_read_cache]") {
  FakeFile file(16 * kBlock);
  auto config = SmallConfig(16);
  config.mapped = true;
  StreamReadCache cache(config);
  const auto id = Identity(file);

  int maps = 0;
  auto map = [&](const std::string& path) {
    ++maps;
    CHECK(path == id.path);
    return std::make_unique<rex::memory::MappedMemory>(file.data.data(), file.data.size());
  };
  auto read = [&](size_t o, void* d, size_t l, size_t* n) { return file.Read(o, d, l, n); };

  for (size_t offset : {size_t(0), size_t(5000), size_t(16 * kBlock - 64)}) {
    std::vector<uint8_t> out(64);
    size_t done = 0;
    REQUIRE(cache.Read(id, offset, std::span<uint8_t>(out), &done, read, map));
    CHECK(done == 64);
    CHECK(std::memcmp(out.data(), file.data.data() + offset, 64) == 0);
  }
  CHECK(maps == 1);
  CHECK(file.reads.load() == 0);
  CHECK(cache.GetStats().mapped_reads == 3);
  CHECK(cache.GetStats().resident_bytes == 0);
}

TEST_CASE("Stream read cache mapped view falls back to disk when the mapping does not match",
          "[filesystem][stream_read_cache]") {
  FakeFile file(16 * kBlock);
  auto config = SmallConfig(16);
  config.mapped = true;
  StreamReadCache cache(config);
  const auto id = Identity(file);

  int maps = 0;
  auto map = [&](const std::string&) {
    ++maps;
    // Wrong size: the file on disk is not the one that was opened.
    return std::make_unique<rex::memory::MappedMemory>(file.data.data(), file.data.size() - 1);
  };
  auto read = [&](size_t o, void* d, size_t l, size_t* n) { return file.Read(o, d, l, n); };
  for (int i = 0; i < 3; ++i) {
    std::vector<uint8_t> out(64);
    size_t done = 0;
    REQUIRE(cache.Read(id, 128, std::span<uint8_t>(out), &done, read, map));
    CHECK(std::memcmp(out.data(), file.data.data() + 128, 64) == 0);
  }
  CHECK(maps == 1);  // a failed open is not retried for the same identity
  CHECK(file.reads.load() == 3);
}

TEST_CASE("Stream read cache file list matches guest paths", "[filesystem][stream_read_cache]") {
  CHECK(StreamReadCacheMatches("", "data\\anything.bin"));
  CHECK(StreamReadCacheMatches(" ; ", "data\\anything.bin"));
  CHECK(StreamReadCacheMatches("data\\world.pak", "data\\world.pak"));
  CHECK(StreamReadCacheMatches("data/world.pak", "\\DATA\\World.PAK"));
  CHECK(StreamReadCacheMatches("data\\*.pak", "data\\sound.pak"));
  CHECK(StreamReadCacheMatches("a.bin; data\\*.pak", "data\\sound.pak"));
  CHECK(StreamReadCacheMatches("a.bin,data\\clip?.dat", "data\\clip1.dat"));
  CHECK(StreamReadCacheMatches("*", "x"));
  CHECK_FALSE(StreamReadCacheMatches("data\\*.pak", "data\\world.pak.bak"));
  CHECK_FALSE(StreamReadCacheMatches("data\\world.pak", "data\\world"));
  CHECK_FALSE(StreamReadCacheMatches("data\\clip?.dat", "data\\clip12.dat"));
  CHECK_FALSE(StreamReadCacheMatches("music\\*", "data\\world.pak"));
}
