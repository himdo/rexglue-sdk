/**
 * @file        tests/unit/gpu/texture_cache_test.cpp
 * @brief       Texture cache requests through the device-free test double.
 *
 * @copyright   Copyright (c) 2026 Rien Gupta <rgupta9@scu.edu>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <vector>

#include <rex/settings_registry.h>
#include <rex/types.h>
#include <rex/xenos/fetch.h>
#include <rex/xenos/register.h>

#include "fake_title_context.h"
#include "gpu_test_double.h"
#include "gpu/xenos/xenos_settings.h"
#include "test_memory.h"

namespace {

using rex::test::FakeTitleContext;
using rex::test::MakeTextureFetch2D;
using rex::test::SetTextureFetch;
using rex::test::TestSharedMemory;
using rex::test::TestTextureCache;

struct XenosOwner : rex::gpu::XenosSettings {
  XenosOwner() { REQUIRE(REX_SETTINGS().Register(*this)); }
  ~XenosOwner() { REX_SETTINGS().Unregister(*this); }
};

struct Fixture {
  Fixture() { rex::test::ReleaseTestMemory(); }
  ~Fixture() { rex::test::ReleaseTestMemory(); }
};

constexpr rex::u32 kFirstAddress = 0x01000000;
constexpr rex::u32 kAddressStride = 0x10000;

rex::u32 TextureAddress(rex::u32 index) {
  return kFirstAddress + index * kAddressStride;
}

/** Sets fetch constants 0 to count - 1 to 64x64 textures kAddressStride apart. */
void SetTextureFetches(rex::xenos::RegisterFile& registers, rex::u32 count) {
  for (rex::u32 i = 0; i < count; ++i) {
    SetTextureFetch(registers, i, MakeTextureFetch2D(TextureAddress(i), 64, 64));
  }
}

rex::u32 TextureBytes(TestTextureCache& cache, const rex::xenos::RegisterFile& registers) {
  TestTextureCache::TextureKey key;
  cache.GetTextureKeyFromFetchConstant(registers.GetTextureFetch(0), key, nullptr);
  REQUIRE(key.is_valid);
  return key.GetGuestLayout().base.level_data_extent_bytes;
}

/** A CPU write of exactly the range, as from a write fault. */
void WriteFromCpu(TestSharedMemory& shared, rex::u32 address, rex::u32 length) {
  auto lock = shared.AcquireLock();
  shared.OnPhysicalWrite({address, length}, true);
}

}  // namespace

REX_TEST_CASE_METHOD(Fixture, "A bound texture loads once and a second request loads nothing",
                     "[gpu]") {
  XenosOwner settings;
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile registers;
  const rex::xenos::TextureFetch fetch = MakeTextureFetch2D(0x00100000, 64, 64);
  SetTextureFetch(registers, 0, fetch);
  TestTextureCache cache(registers, settings, shared);

  TestTextureCache::TextureKey key;
  cache.GetTextureKeyFromFetchConstant(fetch, key, nullptr);
  REQUIRE(key.is_valid);

  cache.RequestTextures(1);
  CHECK(cache.loads == 1);
  CHECK(cache.load_bytes == key.GetGuestLayout().base.level_data_extent_bytes);
  CHECK(cache.load_bytes != 0);
  REQUIRE(cache.binding_masks.size() == 1);
  CHECK((cache.binding_masks[0] & 1) != 0);
  CHECK(shared.uploads == 1);

  cache.RequestTextures(1);
  CHECK(cache.loads == 1);
  CHECK(cache.binding_masks.size() == 1);
  CHECK(shared.uploads == 1);
}

REX_TEST_CASE_METHOD(Fixture, "A write to one of 8 bound textures reloads only it",
                     "[gpu][texture_cache]") {
  XenosOwner settings;
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile registers;
  SetTextureFetches(registers, 8);
  TestTextureCache cache(registers, settings, shared);

  cache.RequestTextures(0xFF);
  REQUIRE(cache.loads == 8);
  const TestTextureCache::Texture* bound[8];
  for (rex::u32 i = 0; i < 8; ++i) {
    bound[i] = cache.BoundTexture(i);
    REQUIRE(bound[i] != nullptr);
  }

  WriteFromCpu(shared, TextureAddress(3), TextureBytes(cache, registers));
  cache.RequestTextures(0xFF);
  CHECK(cache.loads == 9);
  for (rex::u32 i = 0; i < 8; ++i) {
    CHECK(cache.BoundTexture(i) == bound[i]);
  }
}

REX_TEST_CASE_METHOD(Fixture, "A write that changes nothing in a texture does not reload it",
                     "[gpu][texture_cache]") {
  XenosOwner settings;
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  shared.SetSkipUnchangedUploads(true);
  rex::xenos::RegisterFile registers;
  SetTextureFetches(registers, 1);
  TestTextureCache cache(registers, settings, shared);
  cache.RequestTextures(1);
  REQUIRE(cache.loads == 1);
  const rex::u32 address = TextureAddress(0);

  WriteFromCpu(shared, address, 1);
  cache.RequestTextures(1);
  CHECK(cache.loads == 1);
  // Up to date and watched again.
  *memory.TranslatePhysical<rex::u8*>(address) ^= 0xFF;
  WriteFromCpu(shared, address, 1);
  cache.RequestTextures(1);
  CHECK(cache.loads == 2);
  // The GPU may have written the same data or not.
  shared.RangeWrittenByGPU(address, 1);
  cache.RequestTextures(1);
  CHECK(cache.loads == 3);
}

REX_TEST_CASE_METHOD(Fixture,
                     "A write to a bound texture reloads it after its fetch constant is rewritten",
                     "[gpu][texture_cache]") {
  XenosOwner settings;
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile registers;
  SetTextureFetches(registers, 8);
  TestTextureCache cache(registers, settings, shared);

  cache.RequestTextures(0xFF);
  REQUIRE(cache.loads == 8);
  const TestTextureCache::Texture* bound[8];
  for (rex::u32 i = 0; i < 8; ++i) {
    bound[i] = cache.BoundTexture(i);
    REQUIRE(bound[i] != nullptr);
  }
  const rex::u64 binding_slots = cache.binding_slots;

  WriteFromCpu(shared, TextureAddress(3), TextureBytes(cache, registers));
  cache.TextureFetchConstantsWritten(0, 7);
  cache.RequestTextures(0xFF);
  CHECK(cache.loads == 9);
  CHECK(cache.binding_slots == binding_slots);
  for (rex::u32 i = 0; i < 8; ++i) {
    CHECK(cache.BoundTexture(i) == bound[i]);
  }
}

REX_TEST_CASE_METHOD(Fixture, "An outdated unused binding reloads at its next use",
                     "[gpu][texture_cache]") {
  XenosOwner settings;
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile registers;
  SetTextureFetches(registers, 2);
  TestTextureCache cache(registers, settings, shared);

  cache.RequestTextures(0b11);
  REQUIRE(cache.loads == 2);
  const TestTextureCache::Texture* texture_1 = cache.BoundTexture(1);

  WriteFromCpu(shared, TextureAddress(1), TextureBytes(cache, registers));
  cache.RequestTextures(0b01);
  CHECK(cache.loads == 2);
  cache.RequestTextures(0b11);
  CHECK(cache.loads == 3);
  CHECK(cache.BoundTexture(1) == texture_1);
  cache.RequestTextures(0b11);
  CHECK(cache.loads == 3);
}

REX_TEST_CASE_METHOD(
    Fixture,
    "A scaled resolve over a bound texture toggles it scaled and a CPU write toggles it back",
    "[gpu][texture_cache]") {
  XenosOwner settings;
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile registers;
  SetTextureFetches(registers, 1);
  TestTextureCache cache(registers, settings, shared, 2, 2);
  cache.scaled_resolve_supported = true;
  const rex::u32 texture_bytes = TextureBytes(cache, registers);

  cache.RequestTextures(1);
  REQUIRE(cache.loads == 1);
  const TestTextureCache::Texture* unscaled = cache.BoundTexture(0);
  REQUIRE(unscaled != nullptr);
  CHECK(unscaled->GetKey().scaled_resolve == 0);

  const size_t masks_before_toggle = cache.binding_masks.size();
  cache.MarkRangeAsResolved(TextureAddress(0), texture_bytes);
  cache.RequestTextures(1);
  const TestTextureCache::Texture* scaled = cache.BoundTexture(0);
  REQUIRE(scaled != nullptr);
  CHECK(scaled != unscaled);
  CHECK(scaled->GetKey().scaled_resolve == 1);
  CHECK(cache.loads == 2);
  REQUIRE(cache.binding_masks.size() > masks_before_toggle);
  CHECK((cache.binding_masks.back() & 1) != 0);

  const size_t masks_before_write = cache.binding_masks.size();
  WriteFromCpu(shared, TextureAddress(0), texture_bytes);
  cache.RequestTextures(1);
  CHECK(cache.BoundTexture(0) == unscaled);
  CHECK(cache.loads == 3);
  REQUIRE(cache.binding_masks.size() > masks_before_write);
  CHECK((cache.binding_masks.back() & 1) != 0);
}

REX_TEST_CASE_METHOD(Fixture, "Two bindings of one texture load it once", "[gpu][texture_cache]") {
  XenosOwner settings;
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile registers;
  SetTextureFetches(registers, 1);
  SetTextureFetch(registers, 1, MakeTextureFetch2D(TextureAddress(0), 64, 64));
  TestTextureCache cache(registers, settings, shared);

  cache.RequestTextures(0b11);
  CHECK(cache.loads == 1);
  CHECK(cache.creates == 1);
  REQUIRE(cache.BoundTexture(0) != nullptr);
  CHECK(cache.BoundTexture(1) == cache.BoundTexture(0));

  WriteFromCpu(shared, TextureAddress(0), TextureBytes(cache, registers));
  cache.RequestTextures(0b11);
  CHECK(cache.loads == 2);
  CHECK(cache.creates == 1);
  CHECK(cache.BoundTexture(1) == cache.BoundTexture(0));

  // A destroyed texture is not found again.
  cache.ClearCache();
  cache.RequestTextures(0b11);
  CHECK(cache.creates == 2);
  CHECK(cache.loads == 3);
}

REX_TEST_CASE_METHOD(Fixture,
                     "A texture that failed to be created is retried at the next outdated texture",
                     "[gpu][texture_cache]") {
  XenosOwner settings;
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile registers;
  SetTextureFetches(registers, 2);
  TestTextureCache cache(registers, settings, shared);

  cache.RequestTextures(0b01);
  REQUIRE(cache.loads == 1);
  cache.fail_creation = true;
  cache.RequestTextures(0b11);
  CHECK(cache.creates == 2);
  CHECK(cache.BoundTexture(1) == nullptr);
  cache.fail_creation = false;

  // Failed creation is retried only once some texture becomes outdated.
  cache.RequestTextures(0b11);
  CHECK(cache.creates == 2);
  CHECK(cache.BoundTexture(1) == nullptr);

  WriteFromCpu(shared, TextureAddress(0), TextureBytes(cache, registers));
  cache.RequestTextures(0b11);
  CHECK(cache.creates == 3);
  CHECK(cache.BoundTexture(1) != nullptr);
  CHECK(cache.loads == 3);
}

REX_TEST_CASE_METHOD(Fixture, "A write to one of 8 bound textures updates no host texture bindings",
                     "[gpu][texture_cache]") {
  XenosOwner settings;
  auto& memory = rex::test::GetTestMemory();
  FakeTitleContext title(memory);
  TestSharedMemory shared(title);
  rex::xenos::RegisterFile registers;
  SetTextureFetches(registers, 8);
  TestTextureCache cache(registers, settings, shared);

  cache.RequestTextures(0xFF);
  REQUIRE(cache.loads == 8);
  const rex::u64 binding_slots = cache.binding_slots;

  WriteFromCpu(shared, TextureAddress(3), TextureBytes(cache, registers));
  cache.RequestTextures(0xFF);
  CHECK(cache.binding_slots == binding_slots);
  CHECK(cache.loads == 9);
}

namespace {

/** A bound and loaded 64x64 texture, and resolves of 64 pixel wide areas to its memory. */
struct DirectResolveFixture : Fixture {
  DirectResolveFixture() {
    cache.direct_resolve_supported = true;
    SetTextureFetches(registers, 1);
    cache.RequestTextures(1);
    REQUIRE(cache.loads == 1);
  }

  static rex::gpu::draw_state::ResolveRequest Resolve(rex::u32 address, rex::u32 height,
                                                      bool swap = false) {
    rex::gpu::draw_state::ResolveRequest resolve{};
    resolve.copy_dest_base = address;
    resolve.copy_dest_extent_start = address;
    resolve.copy_dest_extent_length = 64 * height * 4;
    resolve.copy_dest_info.copy_dest_format = rex::xenos::ColorFormat::k_8_8_8_8;
    resolve.copy_dest_info.copy_dest_endian = rex::xenos::Endian128::k8in32;
    resolve.copy_dest_info.copy_dest_swap = swap;
    resolve.copy_dest_coordinate_info.pitch_aligned_div_32 = 64 / 32;
    return resolve;
  }

  /** Resolves to the textures found, and to memory unless skip_memory is set. */
  bool Run(const rex::gpu::draw_state::ResolveRequest& resolve, rex::u32 height,
           bool skip_memory = false) {
    if (!cache.PrepareDirectResolve(resolve, 64, height)) {
      return false;
    }
    only_targets = cache.AreDirectResolveTargetsOnlyDependents(resolve);
    targets = cache.GetDirectResolveTargets();
    if (!skip_memory) {
      cache.MarkRangeAsResolved(resolve.copy_dest_extent_start, resolve.copy_dest_extent_length);
    }
    cache.FinishDirectResolve(resolve, !skip_memory);
    return true;
  }

  XenosOwner settings;
  FakeTitleContext title{rex::test::GetTestMemory()};
  TestSharedMemory shared{title};
  rex::xenos::RegisterFile registers;
  TestTextureCache cache{registers, settings, shared};
  const rex::u32 address = TextureAddress(0);
  bool only_targets = false;
  std::vector<TestTextureCache::DirectResolveTarget> targets;
};

}  // namespace

REX_TEST_CASE_METHOD(DirectResolveFixture, "A direct resolve replaces the load of its texture",
                     "[gpu][texture_cache]") {
  bool skip_memory = false;
  SECTION("written to memory") {}
  SECTION("not written to memory") {
    skip_memory = true;
  }
  REQUIRE(Run(Resolve(address, 64), 64, skip_memory));
  CHECK(only_targets);
  REQUIRE(targets.size() == 1);
  CHECK(targets[0].texture == cache.BoundTexture(0));
  CHECK(targets[0].width == 64);
  CHECK(targets[0].height == 64);
  cache.RequestTextures(1);
  CHECK(cache.loads == 1);
  // The CPU can still replace the contents.
  WriteFromCpu(shared, address, 4);
  cache.RequestTextures(1);
  CHECK(cache.loads == 2);
}

REX_TEST_CASE_METHOD(DirectResolveFixture, "A direct resolve needs the layout of the texture",
                     "[gpu][texture_cache]") {
  auto resolve = Resolve(address, 64);
  SECTION("another pitch") {
    resolve.copy_dest_coordinate_info.pitch_aligned_div_32 = 4;
  }
  SECTION("another endianness") {
    resolve.copy_dest_info.copy_dest_endian = rex::xenos::Endian128::kNone;
  }
  SECTION("another format") {
    resolve.copy_dest_info.copy_dest_format = rex::xenos::ColorFormat::k_2_10_10_10;
  }
  SECTION("an exponent bias") {
    resolve.copy_dest_info.copy_dest_exp_bias = 1;
  }
  SECTION("no texture at the address") {
    resolve.copy_dest_base += 0x100000;
  }
  CHECK_FALSE(Run(resolve, 64));
}

REX_TEST_CASE_METHOD(DirectResolveFixture,
                     "A resolve of a part needs the rest of the texture to be current",
                     "[gpu][texture_cache]") {
  WriteFromCpu(shared, address, 4);
  CHECK_FALSE(Run(Resolve(address, 32), 32));
  CHECK(Run(Resolve(address, 64), 64));
}

REX_TEST_CASE_METHOD(DirectResolveFixture,
                     "A resolve further down continues the textures of the last one",
                     "[gpu][texture_cache]") {
  constexpr rex::u32 kHalfBytes = 64 * 32 * 4;
  CHECK_FALSE(Run(Resolve(address + kHalfBytes, 32), 32));
  REQUIRE(Run(Resolve(address, 32), 32));
  REQUIRE(Run(Resolve(address + kHalfBytes, 32), 32));
  REQUIRE(targets.size() == 1);
  CHECK(targets[0].y == 32);
  CHECK(targets[0].height == 32);
  cache.RequestTextures(1);
  CHECK(cache.loads == 1);
}

REX_TEST_CASE_METHOD(DirectResolveFixture,
                     "Exchanged red and blue update the views and end with a load",
                     "[gpu][texture_cache]") {
  cache.binding_masks.clear();
  // Half of the texture would keep the other order.
  CHECK_FALSE(Run(Resolve(address, 32, true), 32));
  REQUIRE(Run(Resolve(address, 64, true), 64));
  CHECK(cache.BoundTexture(0)->IsRedBlueExchanged());
  cache.RequestTextures(1);
  CHECK(cache.binding_masks.size() == 1);
  WriteFromCpu(shared, address, 4);
  cache.RequestTextures(1);
  CHECK(cache.loads == 2);
  CHECK_FALSE(cache.BoundTexture(0)->IsRedBlueExchanged());
  CHECK(cache.binding_masks.size() == 2);
}

REX_TEST_CASE_METHOD(DirectResolveFixture, "Another texture of the memory is loaded again",
                     "[gpu][texture_cache]") {
  // The same memory seen as a smaller texture with a wider pitch.
  rex::xenos::TextureFetch fetch = MakeTextureFetch2D(address, 32, 32);
  fetch.pitch = 4;
  SetTextureFetch(registers, 1, fetch);
  cache.TextureFetchConstantWritten(1);
  cache.RequestTextures(3);
  REQUIRE(cache.loads == 2);
  REQUIRE(Run(Resolve(address, 64), 64, true));
  CHECK_FALSE(only_targets);
  CHECK(targets.size() == 1);
  cache.RequestTextures(3);
  CHECK(cache.loads == 3);
}

REX_TEST_CASE_METHOD(DirectResolveFixture,
                     "Textures left from an earlier use of the memory are told from related ones",
                     "[gpu][texture_cache]") {
  using Dependents = TestTextureCache::DirectResolveDependents;
  const auto resolve = Resolve(address, 64);
  REQUIRE(cache.PrepareDirectResolve(resolve, 64, 64));
  CHECK(cache.GetOtherDirectResolveDependents(resolve) == Dependents::kNone);

  rex::xenos::TextureFetch fetch = MakeTextureFetch2D(address + 0x1000, 32, 32);
  auto expected = Dependents::kUnrelated;
  SECTION("another address and pitch") {
    fetch.pitch = 4;
  }
  SECTION("another address, the same format and pitch") {
    fetch.pitch = 2;
    expected = Dependents::kRelated;
  }
  SECTION("the same address, another pitch") {
    fetch = MakeTextureFetch2D(address, 32, 32);
    fetch.pitch = 4;
    expected = Dependents::kRelated;
  }
  SetTextureFetch(registers, 1, fetch);
  cache.TextureFetchConstantWritten(1);
  cache.RequestTextures(3);
  REQUIRE(cache.loads == 2);
  CHECK(cache.GetOtherDirectResolveDependents(resolve) == expected);
  CHECK_FALSE(cache.AreDirectResolveTargetsOnlyDependents(resolve));
}

namespace {

/** Texture 1 bound and loaded with a second level, in memory of its own. */
struct MipChainFixture : DirectResolveFixture {
  MipChainFixture() {
    REQUIRE(settings.resolve_direct_mip_chains.Set(true));
    rex::xenos::TextureFetch fetch = MakeTextureFetch2D(base_address, 64, 64);
    fetch.mip_address = mip_address >> 12;
    fetch.mip_max_level = 1;
    SetTextureFetch(registers, 1, fetch);
    cache.TextureFetchConstantWritten(1);
    cache.RequestTextures(0b10);
    REQUIRE(cache.loads == 2);
    REQUIRE(cache.BoundTexture(1)->GetGuestMipsSize() != 0);
    cache.load_bytes = 0;
  }

  const rex::u32 base_address = TextureAddress(1);
  const rex::u32 mip_address = TextureAddress(2);
};

}  // namespace

REX_TEST_CASE_METHOD(MipChainFixture, "Mips written during a direct resolve of the base are loaded",
                     "[gpu][texture_cache]") {
  const auto resolve = Resolve(base_address, 64);
  REQUIRE(cache.PrepareDirectResolve(resolve, 64, 64));
  WriteFromCpu(shared, mip_address, 4);
  cache.MarkRangeAsResolved(resolve.copy_dest_extent_start, resolve.copy_dest_extent_length);
  cache.FinishDirectResolve(resolve, true);
  cache.RequestTextures(0b10);
  CHECK(cache.loads == 3);
  CHECK(cache.load_bytes == cache.BoundTexture(1)->GetGuestMipsSize());
}

REX_TEST_CASE_METHOD(MipChainFixture, "Mips written during a load of the base are loaded next",
                     "[gpu][texture_cache]") {
  WriteFromCpu(shared, base_address, 4);
  // Outdates the mips and leaves their pages valid, as when another texture requests them again.
  shared.on_upload = [&] { shared.RangeWrittenByGPU(mip_address, 4); };
  cache.RequestTextures(0b10);
  shared.on_upload = nullptr;
  CHECK(cache.loads == 3);
  CHECK(cache.load_bytes == cache.BoundTexture(1)->GetGuestBaseSize());
  cache.load_bytes = 0;
  cache.RequestTextures(0b10);
  CHECK(cache.loads == 4);
  CHECK(cache.load_bytes == cache.BoundTexture(1)->GetGuestMipsSize());
}
