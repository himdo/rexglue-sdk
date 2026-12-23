/**
 * @file        filesystem/devices/stream_read_cache.cpp
 * @brief       Optional in-memory cache for repeated reads of read-only files.
 *
 * See stream_read_cache.h. Ported from NSA88's N7 stream cache
 * (Fable-2-Recomp PR #301).
 */

#include "stream_read_cache.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include <rex/memory/mapped_memory.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#elif defined(__linux__)
#include <cerrno>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace rex::filesystem {

namespace {

struct BlockKey {
  uint64_t file = 0;  // FileState::id
  uint64_t index = 0;
  bool operator==(const BlockKey&) const = default;
};

struct BlockKeyHash {
  size_t operator()(const BlockKey& key) const {
    uint64_t h = key.file * 0x9E3779B97F4A7C15ull ^ key.index;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return size_t(h);
  }
};

struct Block {
  std::unique_ptr<uint8_t[]> data;
  size_t size = 0;
};

enum class MapState { kCold, kOpening, kReady, kFailed };

struct FileState {
  uint64_t id = 0;
  uint64_t size = 0;
  uint64_t write_time = 0;
  // Set when a fill came back short: the file changed under an open handle.
  // Reads of this identity go to disk until the file is opened again.
  bool stale = false;
  size_t blocks = 0;
  MapState map_state = MapState::kCold;
  std::shared_ptr<const memory::MappedMemory> mapping;
};

char FoldPathChar(char c) {
  if (c == '/')
    return '\\';
  if (c >= 'A' && c <= 'Z')
    return char(c + ('a' - 'A'));
  return c;
}

// Glob match with '*' and '?', case-insensitive, '/' == '\'.
bool GlobMatch(std::string_view pattern, std::string_view text) {
  size_t p = 0, t = 0, star = std::string_view::npos, retry = 0;
  while (t < text.size()) {
    if (p < pattern.size() && pattern[p] == '*') {
      star = p++;
      retry = t;
    } else if (p < pattern.size() &&
               (pattern[p] == '?' || FoldPathChar(pattern[p]) == FoldPathChar(text[t]))) {
      ++p;
      ++t;
    } else if (star != std::string_view::npos) {
      p = star + 1;
      t = ++retry;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*')
    ++p;
  return p == pattern.size();
}

std::string_view TrimPath(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
    s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
    s.remove_suffix(1);
  while (!s.empty() && (s.front() == '\\' || s.front() == '/'))
    s.remove_prefix(1);
  return s;
}

}  // namespace

struct StreamReadCache::Impl {
  mutable std::mutex mutex;
  std::unordered_map<std::string, FileState> files;
  struct Node {
    std::shared_ptr<const Block> block;
    std::list<BlockKey>::iterator lru;
  };
  std::unordered_map<BlockKey, Node, BlockKeyHash> blocks;
  std::list<BlockKey> lru;  // front is the most recently used
  // Blocks that missed once. A second miss admits them.
  std::unordered_set<BlockKey, BlockKeyHash> ghosts;
  std::deque<BlockKey> ghost_order;
  size_t ghost_capacity = 1024;
  size_t budget = 0;
  size_t resident = 0;
  uint64_t next_id = 1;
  Stats stats;

  // Returns the state for this identity, replacing (and dropping) an older one.
  FileState& Lookup(const FileIdentity& file) {
    auto [it, inserted] = files.try_emplace(file.path);
    FileState& state = it->second;
    if (inserted || state.size != file.size || state.write_time != file.write_time) {
      if (!inserted) {
        DropBlocks(state);
        ++stats.invalidations;
      }
      state = FileState{};
      state.id = next_id++;
      state.size = file.size;
      state.write_time = file.write_time;
    }
    return state;
  }

  void DropBlocks(FileState& state) {
    if (state.blocks) {
      for (auto it = blocks.begin(); it != blocks.end();) {
        if (it->first.file == state.id) {
          resident -= it->second.block->size;
          lru.erase(it->second.lru);
          it = blocks.erase(it);
        } else {
          ++it;
        }
      }
      state.blocks = 0;
    }
    // Ghost entries of a dropped id can never match again; they age out.
  }

  void Touch(Node& node) { lru.splice(lru.begin(), lru, node.lru); }

  void EvictTo(size_t limit) {
    while (resident > limit && !lru.empty()) {
      const BlockKey key = lru.back();
      auto it = blocks.find(key);
      resident -= it->second.block->size;
      for (auto& [path, state] : files) {
        if (state.id == key.file) {
          --state.blocks;
          break;
        }
      }
      blocks.erase(it);
      lru.pop_back();
      ++stats.evictions;
    }
  }

  // True if `key` already missed once (and forgets it); otherwise remembers it.
  bool SeenBefore(const BlockKey& key) {
    if (ghosts.erase(key))
      return true;
    ghosts.insert(key);
    ghost_order.push_back(key);
    while (ghost_order.size() > ghost_capacity) {
      ghosts.erase(ghost_order.front());
      ghost_order.pop_front();
    }
    return false;
  }

  void Insert(FileState& state, const BlockKey& key, std::shared_ptr<const Block> block) {
    if (block->size > budget)
      return;
    auto it = blocks.find(key);
    if (it != blocks.end()) {
      // Another reader filled it first. Keep theirs.
      Touch(it->second);
      return;
    }
    EvictTo(budget - block->size);
    resident += block->size;
    lru.push_front(key);
    blocks.emplace(key, Node{std::move(block), lru.begin()});
    ++state.blocks;
  }
};

StreamReadCache::StreamReadCache(Config config) : config_(config), impl_(new Impl) {
  if (config_.block_size == 0 || (config_.block_size & (config_.block_size - 1))) {
    config_.block_size = 64 * 1024;
  }
  impl_->budget = config_.budget_bytes;
  impl_->ghost_capacity = std::max<size_t>(1024, config_.budget_bytes / config_.block_size);
}

StreamReadCache::~StreamReadCache() = default;

namespace {

enum class CopyResult { kOk, kFault, kUnavailable };

// Set once the guarded copy turns out to be refused by the system (a Linux
// sandbox that blocks process_vm_readv). From then on reads go to disk.
std::atomic<bool> g_guarded_copy_unavailable{false};

CopyResult TryGuardedCopy(const uint8_t* src, uint8_t* dst, size_t count) {
  if (!count)
    return CopyResult::kOk;
#if defined(_WIN32)
  SIZE_T copied = 0;
  return ReadProcessMemory(GetCurrentProcess(), src, dst, count, &copied) && copied == count
             ? CopyResult::kOk
             : CopyResult::kFault;
#elif defined(__APPLE__)
  mach_vm_size_t copied = 0;
  return mach_vm_read_overwrite(mach_task_self(), mach_vm_address_t(uintptr_t(src)),
                                mach_vm_size_t(count), mach_vm_address_t(uintptr_t(dst)),
                                &copied) == KERN_SUCCESS &&
                 copied == count
             ? CopyResult::kOk
             : CopyResult::kFault;
#elif defined(__linux__)
  size_t total = 0;
  while (total < count) {
    iovec local{dst + total, count - total};
    iovec remote{const_cast<uint8_t*>(src) + total, count - total};
    ssize_t n = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
    if (n < 0 && errno == EINTR)
      continue;
    if (n < 0 && total == 0 && (errno == EPERM || errno == ENOSYS))
      return CopyResult::kUnavailable;
    if (n <= 0)
      return CopyResult::kFault;
    total += size_t(n);
  }
  return CopyResult::kOk;
#else
  std::memcpy(dst, src, count);
  return CopyResult::kOk;
#endif
}

}  // namespace

bool StreamReadCache::GuardedCopy(const uint8_t* src, uint8_t* dst, size_t count) {
  return TryGuardedCopy(src, dst, count) == CopyResult::kOk;
}

bool StreamReadCache::ReadImpl(const FileIdentity& file, size_t offset, std::span<uint8_t> dst,
                               size_t* done, ReadFn read, void* read_context, MapFn map,
                               void* map_context) {
  auto direct = [&]() {
    bool ok = read(read_context, offset, dst.data(), dst.size(), done);
    std::lock_guard lock(impl_->mutex);
    ++impl_->stats.bypasses;
    if (ok)
      impl_->stats.disk_bytes += *done;
    return ok;
  };
  auto copy = [&](const uint8_t* src, uint8_t* to, size_t count) {
    if (!config_.guarded_copy) {
      std::memcpy(to, src, count);
      return CopyResult::kOk;
    }
    const CopyResult result = TryGuardedCopy(src, to, count);
    if (result == CopyResult::kUnavailable)
      g_guarded_copy_unavailable.store(true, std::memory_order_relaxed);
    return result;
  };

  *done = 0;
  if (config_.guarded_copy && g_guarded_copy_unavailable.load(std::memory_order_relaxed))
    return direct();
  // Empty reads, reads that reach past the end (EOF handling stays with the
  // real handle) and large reads go straight through.
  if (dst.empty() || file.path.empty() || offset >= file.size || dst.size() > file.size - offset ||
      dst.size() > config_.max_read) {
    return direct();
  }

  // Mapped view.
  if (config_.mapped) {
    std::shared_ptr<const memory::MappedMemory> mapping;
    bool open = false;
    {
      std::lock_guard lock(impl_->mutex);
      FileState& state = impl_->Lookup(file);
      if (state.map_state == MapState::kReady) {
        mapping = state.mapping;
      } else if (state.map_state == MapState::kCold && map) {
        // Only one reader opens the mapping. The others go to disk meanwhile.
        state.map_state = MapState::kOpening;
        open = true;
      }
    }
    if (open) {
      std::shared_ptr<const memory::MappedMemory> opened(map(map_context, file.path));
      if (opened && (!opened->data() || opened->size() != file.size))
        opened.reset();
      std::lock_guard lock(impl_->mutex);
      auto it = impl_->files.find(file.path);
      // The identity may have changed while this thread was opening it.
      if (it != impl_->files.end() && it->second.size == file.size &&
          it->second.write_time == file.write_time && it->second.map_state == MapState::kOpening) {
        it->second.map_state = opened ? MapState::kReady : MapState::kFailed;
        it->second.mapping = opened;
        mapping = std::move(opened);
      }
    }
    if (!mapping)
      return direct();
    const CopyResult result = copy(mapping->data() + offset, dst.data(), dst.size());
    if (result == CopyResult::kUnavailable)
      return direct();
    std::lock_guard lock(impl_->mutex);
    if (result == CopyResult::kOk) {
      ++impl_->stats.mapped_reads;
      *done = dst.size();
      return true;
    }
    // The destination was not writable, or the mapping could not be paged in
    // (on POSIX, the file shrank). Fail this read without reading it again,
    // and stop using this mapping.
    ++impl_->stats.failed_copies;
    auto it = impl_->files.find(file.path);
    if (it != impl_->files.end() && it->second.mapping == mapping) {
      it->second.mapping.reset();
      it->second.map_state = MapState::kFailed;
    }
    return false;
  }

  // Block cache.
  const size_t bs = config_.block_size;
  const size_t end = offset + dst.size();
  const uint64_t first = offset / bs;
  const uint64_t last = (end - 1) / bs;
  std::vector<std::shared_ptr<const Block>> found(size_t(last - first + 1));
  uint64_t id = 0;
  {
    std::lock_guard lock(impl_->mutex);
    if (impl_->budget != 0) {
      FileState& state = impl_->Lookup(file);
      if (!state.stale) {
        id = state.id;
        bool all = true;
        for (uint64_t i = first; i <= last; ++i) {
          auto it = impl_->blocks.find({id, i});
          if (it == impl_->blocks.end()) {
            all = false;
            continue;
          }
          impl_->Touch(it->second);
          found[size_t(i - first)] = it->second.block;
        }
        if (!all) {
          // Admit only when every missing block has missed before, so one
          // pass over a file does not evict what is read again.
          bool admit = true;
          for (uint64_t i = first; i <= last; ++i) {
            if (!found[size_t(i - first)] && !impl_->SeenBefore({id, i}))
              admit = false;
          }
          if (!admit)
            id = 0;
        }
      }
    }
  }
  if (id == 0)
    return direct();

  bool filled = false;
  if (std::any_of(found.begin(), found.end(), [](const auto& b) { return !b; })) {
    // One disk read of the aligned span the request touches, clipped to the
    // end of the file, then split into blocks.
    const size_t span_begin = size_t(first * bs);
    const size_t span_end = std::min<size_t>(size_t((last + 1) * bs), size_t(file.size));
    const size_t span = span_end - span_begin;
    std::unique_ptr<uint8_t[]> buffer(new (std::nothrow) uint8_t[span]);
    if (!buffer)
      return direct();
    size_t count = 0;
    const bool ok = read(read_context, span_begin, buffer.get(), span, &count);
    if (!ok || count != span) {
      {
        std::lock_guard lock(impl_->mutex);
        auto it = impl_->files.find(file.path);
        if (ok && it != impl_->files.end() && it->second.id == id) {
          // Short: the file shrank on disk. Stop trusting this identity.
          impl_->DropBlocks(it->second);
          it->second.stale = true;
          ++impl_->stats.invalidations;
        }
      }
      return direct();
    }
    std::vector<std::shared_ptr<const Block>> fresh;
    fresh.reserve(found.size());
    for (uint64_t i = first; i <= last; ++i) {
      const size_t b = size_t(i * bs) - span_begin;
      auto block = std::make_shared<Block>();
      block->size = std::min(bs, span - b);
      block->data.reset(new (std::nothrow) uint8_t[block->size]);
      if (!block->data)
        return direct();
      std::memcpy(block->data.get(), buffer.get() + b, block->size);
      fresh.push_back(std::move(block));
    }
    {
      std::lock_guard lock(impl_->mutex);
      ++impl_->stats.fills;
      impl_->stats.disk_bytes += span;
      auto it = impl_->files.find(file.path);
      // The file may have been invalidated or replaced while this thread read.
      const bool current = it != impl_->files.end() && it->second.id == id && !it->second.stale;
      for (uint64_t i = first; i <= last; ++i) {
        auto& block = fresh[size_t(i - first)];
        if (current)
          impl_->Insert(it->second, {id, i}, block);
        found[size_t(i - first)] = std::move(block);
      }
    }
    filled = true;
  }

  // Copy out of the blocks. A destination fault fails the read; no retry.
  size_t copied = 0;
  for (uint64_t i = first; i <= last; ++i) {
    const Block& block = *found[size_t(i - first)];
    const size_t block_begin = size_t(i * bs);
    const size_t from = std::max(offset, block_begin) - block_begin;
    const size_t to = std::min(end, block_begin + block.size) - block_begin;
    const CopyResult result = copy(block.data.get() + from, dst.data() + copied, to - from);
    if (result == CopyResult::kUnavailable)
      return direct();  // nothing was written by the refused copy
    if (result != CopyResult::kOk) {
      std::lock_guard lock(impl_->mutex);
      ++impl_->stats.failed_copies;
      *done = 0;
      return false;
    }
    copied += to - from;
  }
  *done = copied;
  std::lock_guard lock(impl_->mutex);
  if (!filled) {
    ++impl_->stats.hits;
    impl_->stats.hit_bytes += copied;
  }
  return true;
}

void StreamReadCache::Invalidate(std::string_view path) {
  std::lock_guard lock(impl_->mutex);
  auto it = impl_->files.find(std::string(path));
  if (it == impl_->files.end())
    return;
  impl_->DropBlocks(it->second);
  impl_->files.erase(it);
  ++impl_->stats.invalidations;
}

void StreamReadCache::Clear() {
  std::lock_guard lock(impl_->mutex);
  impl_->blocks.clear();
  impl_->lru.clear();
  impl_->ghosts.clear();
  impl_->ghost_order.clear();
  impl_->files.clear();
  impl_->resident = 0;
}

void StreamReadCache::SetBudget(size_t budget_bytes) {
  std::lock_guard lock(impl_->mutex);
  impl_->budget = budget_bytes;
  impl_->EvictTo(budget_bytes);
}

StreamReadCache::Stats StreamReadCache::GetStats() const {
  std::lock_guard lock(impl_->mutex);
  Stats stats = impl_->stats;
  stats.resident_bytes = impl_->resident;
  stats.resident_blocks = impl_->blocks.size();
  return stats;
}

bool StreamReadCacheMatches(std::string_view patterns, std::string_view guest_path) {
  guest_path = TrimPath(guest_path);
  bool any = false;
  while (true) {
    const size_t cut = patterns.find_first_of(";,");
    const std::string_view pattern = TrimPath(patterns.substr(0, cut));
    if (!pattern.empty()) {
      any = true;
      if (GlobMatch(pattern, guest_path))
        return true;
    }
    if (cut == std::string_view::npos)
      break;
    patterns.remove_prefix(cut + 1);
  }
  return !any;
}

}  // namespace rex::filesystem
