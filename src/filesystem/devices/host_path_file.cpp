/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <rex/filesystem/devices/host_path_entry.h>
#include <rex/filesystem/devices/host_path_file.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <system_error>

#include <rex/cvar.h>
#include <rex/filesystem/device.h>
#include <rex/logging.h>
#include <rex/memory/mapped_memory.h>

#include "stream_read_cache.h"

REXCVAR_DEFINE_BOOL(stream_read_cache, false, "Filesystem",
                    "Serve repeated reads of read-only game files from memory (see "
                    "stream_read_cache_files and stream_read_cache_budget_mb)");
REXCVAR_DEFINE_STRING(stream_read_cache_files, "", "Filesystem",
                      "Files the stream read cache may hold: guest paths relative to their "
                      "device, separated by ';', with * and ? wildcards. Empty means every file "
                      "on a read-only device")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_UINT32(stream_read_cache_budget_mb, 64, "Filesystem",
                      "Private memory the stream read cache may use, in MiB")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(stream_read_cache_mapped, false, "Filesystem",
                    "Serve cached files from a read-only file mapping instead of private memory "
                    "(uses address space, not the budget)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(stream_read_cache_stats, false, "Filesystem",
                    "Log stream read cache counters every 5 seconds");

namespace rex::filesystem {

namespace {

struct StreamCacheSettings {
  std::string files;
  StreamReadCache* cache = nullptr;
};

// Read once, on the first open that could use the cache: the file list, budget
// and mode need a restart to change. The cache is never destroyed, so guest
// I/O threads still running at exit cannot touch a destroyed object.
const StreamCacheSettings& GetStreamCacheSettings() {
  static const StreamCacheSettings settings = [] {
    StreamCacheSettings s;
    s.files = REXCVAR_GET(stream_read_cache_files);
    StreamReadCache::Config config;
    config.budget_bytes = size_t(REXCVAR_GET(stream_read_cache_budget_mb)) * 1024 * 1024;
    config.mapped = REXCVAR_GET(stream_read_cache_mapped);
    s.cache = new StreamReadCache(config);
    REXLOG_INFO("Stream read cache on: {} MiB, {}, files: {}",
                REXCVAR_GET(stream_read_cache_budget_mb),
                config.mapped ? "mapped view" : "block cache",
                s.files.empty() ? std::string("all read-only") : s.files);
    return s;
  }();
  return settings;
}

void MaybeLogStreamCacheStats(const StreamReadCache& cache) {
  if (!REXCVAR_GET(stream_read_cache_stats))
    return;
  static std::atomic<int64_t> next_ms{0};
  const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  int64_t next = next_ms.load(std::memory_order_relaxed);
  if (now < next || !next_ms.compare_exchange_strong(next, now + 5000))
    return;
  const auto s = cache.GetStats();
  REXLOG_INFO(
      "[stream-cache] hits={} fills={} bypasses={} mapped={} failed_copies={} evictions={} "
      "invalidations={} hit_bytes={} disk_bytes={} resident_bytes={} blocks={}",
      s.hits, s.fills, s.bypasses, s.mapped_reads, s.failed_copies, s.evictions, s.invalidations,
      s.hit_bytes, s.disk_bytes, s.resident_bytes, s.resident_blocks);
}

constexpr uint32_t kWriteAccess = FileAccess::kGenericAll | FileAccess::kGenericWrite |
                                  FileAccess::kFileWriteData | FileAccess::kFileAppendData;

}  // namespace

HostPathFile::HostPathFile(uint32_t file_access, HostPathEntry* entry,
                           std::unique_ptr<rex::filesystem::FileHandle> file_handle)
    : File(file_access, entry), file_handle_(std::move(file_handle)) {
  // Only read-only handles on read-only devices: nothing this process does can
  // change what they read. The identity is taken now, so a file changed on disk
  // between two opens is a different file to the cache.
  if (!REXCVAR_GET(stream_read_cache) || (file_access & kWriteAccess) || !file_handle_ ||
      !entry->device()->is_read_only()) {
    return;
  }
  const auto& settings = GetStreamCacheSettings();
  if (!StreamReadCacheMatches(settings.files, entry->path()))
    return;
  const auto& host_path = file_handle_->path();
  std::error_code size_error, time_error;
  const auto size = std::filesystem::file_size(host_path, size_error);
  const auto write_time = std::filesystem::last_write_time(host_path, time_error);
  if (size_error || time_error)
    return;
  stream_cache_file_ = std::make_unique<StreamReadCacheFile>();
  stream_cache_file_->path = rex::path_to_utf8(host_path);
  stream_cache_file_->size = uint64_t(size);
  stream_cache_file_->write_time = uint64_t(write_time.time_since_epoch().count());
}

HostPathFile::~HostPathFile() = default;

void HostPathFile::Destroy() {
  delete this;
}

X_STATUS HostPathFile::ReadSync(std::span<uint8_t> buffer, size_t byte_offset,
                                size_t* out_bytes_read) {
  if (!(file_access_ & (FileAccess::kGenericRead | FileAccess::kFileReadData))) {
    return X_STATUS_ACCESS_DENIED;
  }

  if (stream_cache_file_ && REXCVAR_GET(stream_read_cache)) {
    StreamReadCache& cache = *GetStreamCacheSettings().cache;
    auto read = [this](size_t offset, void* dst, size_t length, size_t* done) {
      return file_handle_->Read(offset, dst, length, done);
    };
    auto map = [this](const std::string&) {
      return memory::MappedMemory::Open(file_handle_->path(), memory::MappedMemory::Mode::kRead);
    };
    const bool ok = cache.Read(*stream_cache_file_, byte_offset, buffer, out_bytes_read, read, map);
    MaybeLogStreamCacheStats(cache);
    return ok ? X_STATUS_SUCCESS : X_STATUS_END_OF_FILE;
  }

  if (file_handle_->Read(byte_offset, buffer.data(), buffer.size(), out_bytes_read)) {
    return X_STATUS_SUCCESS;
  } else {
    return X_STATUS_END_OF_FILE;
  }
}

X_STATUS HostPathFile::WriteSync(std::span<const uint8_t> buffer, size_t byte_offset,
                                 size_t* out_bytes_written) {
  if (!(file_access_ &
        (FileAccess::kGenericWrite | FileAccess::kFileWriteData | FileAccess::kFileAppendData))) {
    return X_STATUS_ACCESS_DENIED;
  }

  if (file_handle_->Write(byte_offset, buffer.data(), buffer.size(), out_bytes_written)) {
    return X_STATUS_SUCCESS;
  } else {
    return X_STATUS_END_OF_FILE;
  }
}

X_STATUS HostPathFile::SetLength(size_t length) {
  if (!(file_access_ & (FileAccess::kGenericWrite | FileAccess::kFileWriteData))) {
    return X_STATUS_ACCESS_DENIED;
  }

  if (file_handle_->SetLength(length)) {
    return X_STATUS_SUCCESS;
  } else {
    return X_STATUS_END_OF_FILE;
  }
}

}  // namespace rex::filesystem
