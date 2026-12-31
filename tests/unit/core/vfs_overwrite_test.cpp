#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include <rex/filesystem.h>
#include <rex/filesystem/devices/host_path_device.h>
#include <rex/filesystem/entry.h>
#include <rex/filesystem/vfs.h>

using rex::X_STATUS;
using rex::filesystem::FileAccess;
using rex::filesystem::FileAction;
using rex::filesystem::FileDisposition;
using rex::filesystem::HostPathDevice;
using rex::filesystem::VirtualFileSystem;

namespace {

constexpr std::string_view kMountPath = "\\TestStore";
constexpr std::string_view kSymlink = "test:";
constexpr std::string_view kGuestPath = "test:\\savegame.dat";
constexpr std::string_view kOriginal = "AAAA";

class ScopedStore {
 public:
  ScopedStore() {
    root_ = std::filesystem::temp_directory_path() /
            ("rexglue_vfs_overwrite_" + std::to_string(counter_++));
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
    std::filesystem::create_directories(root_, ec);

    FILE* file = rex::filesystem::OpenFile(host_path(), "wb");
    REQUIRE(file != nullptr);
    fwrite(kOriginal.data(), 1, kOriginal.size(), file);
    fclose(file);

    auto device = std::make_unique<HostPathDevice>(kMountPath, root_, false, true);
    REQUIRE(device->Initialize());
    REQUIRE(vfs_.RegisterDevice(std::move(device)));
    REQUIRE(vfs_.RegisterSymbolicLink(kSymlink, kMountPath));
  }

  ~ScopedStore() {
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  VirtualFileSystem& vfs() { return vfs_; }

  std::filesystem::path host_path() const { return root_ / "savegame.dat"; }

 private:
  static int counter_;
  std::filesystem::path root_;
  VirtualFileSystem vfs_;
};

int ScopedStore::counter_ = 0;

}  // namespace

TEST_CASE("VFS overwrite truncates in place instead of deleting", "[filesystem][vfs]") {
  ScopedStore store;

  rex::filesystem::File* reader = nullptr;
  FileAction action = FileAction::kDoesNotExist;
  REQUIRE(store.vfs().OpenFile(nullptr, kGuestPath, FileDisposition::kOpen,
                               FileAccess::kGenericRead, false, true, &reader,
                               &action) == X_STATUS_SUCCESS);
  REQUIRE(reader != nullptr);
  CHECK(action == FileAction::kOpened);

  rex::filesystem::File* writer = nullptr;
  REQUIRE(store.vfs().OpenFile(nullptr, kGuestPath, FileDisposition::kOverwriteIf,
                               FileAccess::kGenericWrite, false, true, &writer,
                               &action) == X_STATUS_SUCCESS);
  REQUIRE(writer != nullptr);
  CHECK(action == FileAction::kOverwritten);
  CHECK(std::filesystem::file_size(store.host_path()) == 0);

  const std::array<uint8_t, 1> payload{'B'};
  size_t written = 0;
  REQUIRE(writer->WriteSync(std::span<const uint8_t>(payload), 0, &written) == X_STATUS_SUCCESS);
  CHECK(written == payload.size());

  std::array<uint8_t, 8> buffer{};
  size_t read = 0;
  CHECK(reader->ReadSync(std::span<uint8_t>(buffer), 0, &read) == X_STATUS_SUCCESS);
  CHECK(read == payload.size());
  CHECK(buffer[0] == 'B');

  writer->Destroy();
  reader->Destroy();

  CHECK(std::filesystem::exists(store.host_path()));
  CHECK(std::filesystem::file_size(store.host_path()) == payload.size());
}

TEST_CASE("VFS overwrite of a file held open by a reader keeps the file", "[filesystem][vfs]") {
  ScopedStore store;

  rex::filesystem::File* reader = nullptr;
  FileAction action = FileAction::kDoesNotExist;
  REQUIRE(store.vfs().OpenFile(nullptr, kGuestPath, FileDisposition::kOpen,
                               FileAccess::kGenericRead, false, true, &reader,
                               &action) == X_STATUS_SUCCESS);

  rex::filesystem::File* writer = nullptr;
  REQUIRE(store.vfs().OpenFile(nullptr, kGuestPath, FileDisposition::kSuperscede,
                               FileAccess::kGenericWrite, false, true, &writer,
                               &action) == X_STATUS_SUCCESS);
  CHECK(action == FileAction::kSuperseded);

  writer->Destroy();
  reader->Destroy();

  CHECK(std::filesystem::exists(store.host_path()));
}

TEST_CASE("Renaming a save keeps one guest entry across a subsequent reopen", "[filesystem][vfs]") {
  ScopedStore store;
  auto* entry = store.vfs().ResolvePath(kGuestPath);
  REQUIRE(entry != nullptr);
  auto* parent = entry->parent();
  REQUIRE(parent != nullptr);
  const auto count = parent->child_count();

  REQUIRE(entry->Rename(rex::to_path(R"(test:\mainsave.bin)")) == X_STATUS_SUCCESS);
  CHECK(entry->name() == "mainsave.bin");
  CHECK(entry->path() == "mainsave.bin");
  CHECK_FALSE(std::filesystem::exists(store.host_path()));
  CHECK(store.vfs().ResolvePath(kGuestPath) == nullptr);
  CHECK(store.vfs().ResolvePath(R"(test:\MAINSAVE.BIN)") == entry);
  CHECK(parent->child_count() == count);

  rex::filesystem::File* reader = nullptr;
  FileAction action = FileAction::kDoesNotExist;
  REQUIRE(store.vfs().OpenFile(nullptr, R"(test:\mainsave.bin)", FileDisposition::kOpen,
                               FileAccess::kGenericRead, false, true, &reader,
                               &action) == X_STATUS_SUCCESS);
  REQUIRE(reader != nullptr);
  std::array<uint8_t, 8> buffer{};
  size_t bytes = 0;
  CHECK(reader->ReadSync(buffer, 0, &bytes) == X_STATUS_SUCCESS);
  reader->Destroy();
  CHECK(bytes == kOriginal.size());
  CHECK(std::string_view(reinterpret_cast<char*>(buffer.data()), bytes) == kOriginal);
  REQUIRE(entry->Rename(rex::to_path("test:/savegame.dat")) == X_STATUS_SUCCESS);
  CHECK(store.vfs().ResolvePath(kGuestPath) == entry);
  CHECK(store.vfs().ResolvePath(R"(test:\mainsave.bin)") == nullptr);
  CHECK(parent->child_count() == count);
}

TEST_CASE("A rename without a guest leaf leaves the save intact", "[filesystem][vfs]") {
  ScopedStore store;
  auto* entry = store.vfs().ResolvePath(kGuestPath);
  REQUIRE(entry != nullptr);
  for (auto target : {"test:", "test:\\", "test:\\missing\\", "test:/missing/"}) {
    CHECK(entry->Rename(rex::to_path(target)) == X_STATUS_INVALID_PARAMETER);
    CHECK(store.vfs().ResolvePath(kGuestPath) == entry);
    CHECK(std::filesystem::exists(store.host_path()));
  }
}
