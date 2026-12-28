#include <algorithm>
#include <vector>
#include <array>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>
#include <rex/graphics/vertex_fetch_validity.h>

namespace {

using rex::graphics::VertexFetchValidity;

TEST_CASE("CPU writes invalidate both words of the vertex fetch cache", "[vertex_fetch]") {
  VertexFetchValidity tracker;
  uint64_t synced[] = {UINT64_MAX, UINT32_MAX};
  tracker.BeginDraw(synced);
  CHECK(synced[0] == UINT64_MAX);
  CHECK(synced[1] == UINT32_MAX);

  tracker.Invalidate();
  tracker.Invalidate();
  tracker.BeginDraw(synced);
  CHECK(synced[0] == 0);
  CHECK(synced[1] == 0);

  // Upload completed, followed by another draw with no intervening write.
  synced[0] = 4;
  tracker.BeginDraw(synced);
  CHECK(synced[0] == 4);

  // A write between request and publication must survive publication.
  tracker.Invalidate();
  synced[1] = uint64_t{1} << 31;
  tracker.BeginDraw(synced);
  CHECK(synced[0] == 0);
  CHECK(synced[1] == 0);
}

TEST_CASE("Unchanged vertex descriptors still need all their pages", "[vertex_fetch]") {
  // Exercise an output straddling a 64-page boundary. Only its last vertex
  // has been rewritten. An adjacent buffer remains usable without an upload.
  uint64_t pages[2] = {UINT64_MAX, UINT64_MAX};
  CHECK(VertexFetchValidity::PagesValid(pages, 63, 64));
  pages[1] &= ~uint64_t{1};
  CHECK_FALSE(VertexFetchValidity::PagesValid(pages, 63, 64));
  CHECK(VertexFetchValidity::PagesValid(pages, 0, 63));
  CHECK(VertexFetchValidity::PagesValid(pages, 65, 127));
  pages[1] |= 1;
  CHECK(VertexFetchValidity::PagesValid(pages, 63, 64));
}

TEST_CASE("Vertex range masks include both endpoints and only covered pages", "[vertex_fetch]") {
  constexpr std::array<uint32_t, 13> boundaries = {0,  1,  31,  32,  62,  63, 64,
                                                   65, 95, 126, 127, 128, 191};
  std::array<uint64_t, 3> pages;
  for (uint32_t missing = 0; missing < 192; ++missing) {
    pages.fill(UINT64_MAX);
    pages[missing / 64] &= ~(uint64_t{1} << (missing % 64));
    for (uint32_t first : boundaries) {
      for (uint32_t last : boundaries) {
        if (last < first)
          continue;
        const bool expected = missing < first || missing > last;
        REQUIRE(VertexFetchValidity::PagesValid(pages.data(), first, last) == expected);
      }
    }
  }
}

}  // namespace

TEST_CASE("A guest rewrite between fingerprinting and staging cannot hide a later upload",
          "[shared_memory]") {
  using rex::graphics::ValidateStagedPageHashes;
  // A CPU write invalidates the page before B reaches the staging buffer.
  // Guest data goes back to A before the next request.
  constexpr uint64_t a = 0x1234, b = 0x5678;
  uint64_t cached = a, staged = b;
  bool valid = false;
  auto request_a = [&] {
    if (cached != a) {
      staged = a;
      cached = a;
    }
  };
  request_a();
  REQUIRE(staged == b);  // Reproduce the stale copy without validation.
  ValidateStagedPageHashes(
      0, 1, [&](uint32_t, uint32_t) { return valid; },
      [&](uint32_t) -> uint64_t& { return cached; });
  REQUIRE(cached == 0);
  valid = true;
  request_a();
  REQUIRE(staged == a);
  REQUIRE(cached == a);
}

TEST_CASE("Split uploads discard only invalidated fingerprints", "[shared_memory]") {
  using rex::graphics::ValidateStagedPageHashes;
  std::vector<uint64_t> hashes(192);
  for (uint32_t missing = 0; missing < hashes.size(); ++missing) {
    std::fill(hashes.begin(), hashes.end(), 7);
    auto resident = [missing](uint32_t first, uint32_t count) {
      return missing < first || missing >= first + count;
    };
    auto hash_at = [&](uint32_t page) -> uint64_t& { return hashes.at(page); };
    ValidateStagedPageHashes(0, 0, resident, hash_at);
    ValidateStagedPageHashes(61, 4, resident, hash_at);
    ValidateStagedPageHashes(65, 65, resident, hash_at);
    const bool in_run = missing >= 61 && missing < 130;
    CHECK(hashes[missing] == (in_run ? 0 : 7));
    CHECK(std::count(hashes.begin(), hashes.end(), uint64_t{0}) == (in_run ? 1 : 0));
  }
}
