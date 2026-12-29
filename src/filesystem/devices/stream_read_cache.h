/**
 * @file        filesystem/devices/stream_read_cache.h
 * @brief       Optional in-memory cache for repeated reads of read-only files.
 *
 * Private to rexfilesystem (used by host_path_file.cpp). The cache itself has no
 * emulator dependencies, so it can be unit tested on its own: the caller passes
 * the file's identity and a callback that does the real read.
 *
 * Two modes:
 *  - Block cache (default): reads are served from 64 KiB blocks kept in private
 *    memory. The blocks are bounded by a byte budget and evicted least recently
 *    used first. A block is only admitted the second time it misses, so one pass
 *    over a large archive does not push out the regions that are read again.
 *  - Mapped view: reads are copied out of a read-only mapping of the whole file
 *    (MapViewOfFile / mmap). That uses address space, not private memory, and a
 *    copy from the mapping can still page in from disk, so it is not a hit in
 *    the private-cache sense.
 *
 * A file is identified by its host path, size and last write time, taken when
 * the file is opened. A new identity for the same path drops everything cached
 * for the old one. A fill that comes back short (the file shrank on disk) drops
 * the file's blocks and sends that read to disk.
 *
 * Copies into the destination go through a guarded copy (ReadProcessMemory on
 * Windows, process_vm_readv on Linux, vm_read_overwrite on macOS) so a guest
 * buffer that is not writable fails the read the way ReadFile and pread would,
 * instead of faulting the host. A failed copy is never retried with a second
 * disk read into the same pages.
 *
 * Thread safety: any number of threads may call Read at once. One mutex guards
 * the index; it is never held during disk reads or copies (blocks and mappings
 * are reference counted, so an eviction cannot free memory a reader is copying
 * from).
 *
 * Ported from NSA88's N7 stream cache (Fable-2-Recomp PR #301).
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace rex::memory {
class MappedMemory;
}

namespace rex::filesystem {

// Identity of one opened file. A different size or write time for the same path
// is a different file.
struct StreamReadCacheFile {
  std::string path;
  uint64_t size = 0;
  uint64_t write_time = 0;
};

class StreamReadCache {
 public:
  struct Config {
    // Private memory the block cache may hold, in bytes. 0 disables the block
    // cache (the mapped view does not count against it).
    size_t budget_bytes = 64 * 1024 * 1024;
    // Cache granularity. Must be a power of two.
    size_t block_size = 64 * 1024;
    // Reads larger than this go straight to disk.
    size_t max_read = 1024 * 1024;
    // Serve reads from a read-only mapping of the file instead of blocks.
    bool mapped = false;
    // Copy into the destination with the guarded copy (see above). Tests turn
    // this off to let ThreadSanitizer see the copies.
    bool guarded_copy = true;
  };

  using FileIdentity = StreamReadCacheFile;

  struct Stats {
    uint64_t hits = 0;           // reads served entirely from cached blocks
    uint64_t fills = 0;          // misses that read blocks from disk and kept them
    uint64_t bypasses = 0;       // reads sent straight to disk
    uint64_t mapped_reads = 0;   // reads copied from a mapped view
    uint64_t failed_copies = 0;  // copies into the destination that faulted
    uint64_t evictions = 0;      // blocks evicted to stay under the budget
    uint64_t invalidations = 0;  // file identities dropped (changed or shrank)
    uint64_t hit_bytes = 0;
    uint64_t disk_bytes = 0;  // bytes read from disk by this cache, fills included
    uint64_t resident_bytes = 0;
    uint64_t resident_blocks = 0;
  };

  // Reads `length` bytes at `offset` into `dst`, sets `*done` to the bytes read.
  // Must behave like FileHandle::Read.
  using ReadFn = bool (*)(void* context, size_t offset, void* dst, size_t length, size_t* done);
  // Opens a read-only mapping of the whole file at `path` (mapped mode only).
  using MapFn = std::unique_ptr<memory::MappedMemory> (*)(void* context, const std::string& path);

  explicit StreamReadCache(Config config);
  ~StreamReadCache();
  StreamReadCache(const StreamReadCache&) = delete;
  StreamReadCache& operator=(const StreamReadCache&) = delete;

  // Reads `dst.size()` bytes of the file at `offset`, from the cache where it
  // can and through `read` where it cannot. Returns what `read` would have
  // returned for the same request, except that a destination the guarded copy
  // cannot write fails the read without a second disk read.
  template <class ReadF>
  bool Read(const FileIdentity& file, size_t offset, std::span<uint8_t> dst, size_t* done,
            ReadF&& read) {
    return ReadImpl(file, offset, dst, done, &Thunk<std::remove_reference_t<ReadF>>, &read, nullptr,
                    nullptr);
  }

  template <class ReadF, class MapF>
  bool Read(const FileIdentity& file, size_t offset, std::span<uint8_t> dst, size_t* done,
            ReadF&& read, MapF&& map) {
    return ReadImpl(file, offset, dst, done, &Thunk<std::remove_reference_t<ReadF>>, &read,
                    &MapThunk<std::remove_reference_t<MapF>>, &map);
  }

  // Drops everything cached for `path` (all identities).
  void Invalidate(std::string_view path);
  // Drops everything.
  void Clear();
  // Changes the budget, evicting at once if it shrank.
  void SetBudget(size_t budget_bytes);

  Stats GetStats() const;
  const Config& config() const { return config_; }

  // Copies `count` bytes; false if the destination (or source) cannot be
  // accessed. Exposed for tests.
  static bool GuardedCopy(const uint8_t* src, uint8_t* dst, size_t count);

 private:
  struct Impl;

  template <class F>
  static bool Thunk(void* context, size_t offset, void* dst, size_t length, size_t* done) {
    return (*static_cast<F*>(context))(offset, dst, length, done);
  }
  template <class F>
  static std::unique_ptr<memory::MappedMemory> MapThunk(void* context, const std::string& path) {
    return (*static_cast<F*>(context))(path);
  }

  bool ReadImpl(const FileIdentity& file, size_t offset, std::span<uint8_t> dst, size_t* done,
                ReadFn read, void* read_context, MapFn map, void* map_context);

  Config config_;
  std::unique_ptr<Impl> impl_;
};

// Case-insensitive match of a guest path against a list of patterns separated
// by ';' or ','. Patterns may use '*' and '?'; '/' and '\' are the same and a
// leading separator is ignored. An empty list matches every path.
bool StreamReadCacheMatches(std::string_view patterns, std::string_view guest_path);

}  // namespace rex::filesystem
