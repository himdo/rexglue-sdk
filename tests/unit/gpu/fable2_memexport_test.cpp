/**
 * @file        tests/unit/gpu/fable2_memexport_test.cpp
 * @brief       The CPU versions of the memory export shaders of Fable II.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <rex/string/text.h>
#include <rex/types.h>
#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include <rex/xenos/register.h>

#include "fake_title_context.h"
#include "gpu/xenos/fable2/fable2_skinning.h"
#include "gpu/xenos/fable2/fable2_terrain_tess.h"
#include "xenos/shader/shader.h"
#include "test_memory.h"
#include "ucode_corpus.h"

namespace {

using rex::be_u32;
using rex::f32;
using rex::i32;
using rex::u32;
using rex::u8;
namespace fable2 = rex::gpu::fable2;
namespace xenos = rex::xenos;

constexpr u32 kVertexBase = 0x200000;
constexpr u32 kBoneBase = 0x210000;
constexpr u32 kTextureBase = 0x220000;
constexpr u32 kOutputBase = 0x230000;
constexpr u32 kUntouched = 0xCDCDCDCD;

/** Fetches with the strides given, the first from fetch constant 95 and the second from 94. */
std::vector<u32> FetchUcode(const std::vector<u32>& strides) {
  namespace detail = rex::test::ucode_corpus_detail;
  std::vector<detail::Instruction> instructions;
  for (u32 i = 0; i < strides.size(); ++i) {
    detail::Instruction fetch = detail::VertexFetchPosition(1 + i, 0);
    fetch.words[0] = (fetch.words[0] & ~(u32{3} << 25)) | ((2 - i) << 25);
    fetch.words[2] = strides[i];
    instructions.push_back(fetch);
  }
  instructions.push_back(
      detail::Export(std::to_underlying(xenos::ucode::ExportRegister::kVSPosition), 1));
  return detail::AssembleExecs(instructions);
}

class MemexportDraw {
 public:
  explicit MemexportDraw(const std::vector<u32>& ucode)
      : registers(std::make_unique<xenos::RegisterFile>()),
        memory(rex::test::GetTestMemory()),
        shader(xenos::ShaderType::kVertex, 1, ucode.data(), ucode.size(), std::endian::native) {
    rex::string::StringBuffer disasm;
    shader.AnalyzeUcode(disasm, {});
    std::fill_n(Guest(kOutputBase), 64, be_u32(kUntouched));
  }

  static be_u32* Guest(u32 address) {
    return rex::test::GetTestMemory().TranslatePhysical<be_u32*>(address);
  }

  void SetDraw(u32 count, u32 index_offset) {
    xenos::reg::VGT_DRAW_INITIATOR initiator{};
    initiator.source_select = xenos::SourceSelect::kAutoIndex;
    initiator.num_indices = count;
    (*registers)[xenos::Register::VGT_DRAW_INITIATOR] = initiator.value;
    (*registers)[xenos::Register::VGT_INDX_OFFSET] = index_offset;
  }

  void SetVertexFetch(u32 index, u32 address, u32 size_dwords,
                      xenos::Endian endian = xenos::Endian::k8in32) {
    xenos::VertexFetch fetch{};
    fetch.type = xenos::FetchConstantType::kVertex;
    fetch.address = address >> 2;
    fetch.endian = endian;
    fetch.size = size_dwords;
    SetRegisters(std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0) + index * 2,
                 fetch);
  }

  void SetStream(u32 constant, xenos::ColorFormat format, xenos::SurfaceNumberFormat num_format,
                 xenos::Endian128 endian, u32 index_count) {
    xenos::MemExportStream stream{};
    stream.base_address = kOutputBase >> 2;
    stream.const_0x1 = 0x1;
    stream.const_0x4b000000 = 0x4B000000;
    stream.endianness = endian;
    stream.format = format;
    stream.num_format = num_format;
    stream.const_0x4b0 = 0x4B0;
    stream.index_count = index_count;
    stream.const_0x96 = 0x96;
    SetRegisters(std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) + constant * 4, stream);
  }

  template <typename T>
  void SetRegisters(u32 first, const T& value) {
    std::memcpy(&registers->values[first], &value, sizeof(value));
  }

  std::unique_ptr<xenos::RegisterFile> registers;
  rex::test::FakeTitleContext memory;
  rex::gpu::Shader shader;
};

/** Two vertices moved by bone 1, which adds (10, 20, 30). Half floats, second component high. */
std::unique_ptr<MemexportDraw> SkinningDraw() {
  auto draw_owner = std::make_unique<MemexportDraw>(FetchUcode({7, 6}));
  MemexportDraw& draw = *draw_owner;
  constexpr u32 kOne = 0x3C00;
  constexpr std::array<u32, 7> kVertex = {
      (0x4000u << 16) | kOne,  // y = 2, x = 1
      kOne << 16,              // w = 1, the third axis of the position
      1023u << 11,             // the normal along the first axis of the matrix
      0x01010101u,
      0x000000FFu,  // bone 1 with weight 1
      0x12345678u,
      0u};
  for (u32 i = 0; i < 14; ++i) {
    MemexportDraw::Guest(kVertexBase)[i] = kVertex[i % 7];
  }
  // Each row holds the axes in x, y and w, and the translation in z.
  const std::array<u32, 6> bone = {(0u << 16) | kOne, (0u << 16) | 0x4900u,
                                   (kOne << 16) | 0u, (0u << 16) | 0x4D00u,
                                   (0u << 16) | 0u,   (kOne << 16) | 0x4F80u};
  for (u32 i = 0; i < 6; ++i) {
    MemexportDraw::Guest(kBoneBase)[i] = 0;
    MemexportDraw::Guest(kBoneBase)[6 + i] = bone[i];
  }
  draw.SetVertexFetch(95, kVertexBase, 14);
  draw.SetVertexFetch(94, kBoneBase, 12);
  draw.SetStream(8, xenos::ColorFormat::k_32_FLOAT, xenos::SurfaceNumberFormat::kFloat,
                 xenos::Endian128::k8in32, 10);
  draw.SetStream(46, xenos::ColorFormat::k_2_10_10_10, xenos::SurfaceNumberFormat::kSignedInteger,
                 xenos::Endian128::k8in32, 10);
  draw.SetStream(47, xenos::ColorFormat::k_16_16_FLOAT, xenos::SurfaceNumberFormat::kFloat,
                 xenos::Endian128::k8in16, 10);
  draw.SetDraw(1, 1);
  return draw_owner;
}

}  // namespace

TEST_CASE("fable2 skinning writes the elements of the draw", "[gpu]") {
  const auto draw_owner = SkinningDraw();
  MemexportDraw& draw = *draw_owner;
  u32 written_start = 0, written_length = 0;
  REQUIRE(fable2::ComputeFable2Skinning(*draw.registers, draw.memory, draw.shader, nullptr,
                                        written_start, written_length));
  // The second element of 5 dwords, as the draw starts at index 1.
  CHECK(written_start == kOutputBase + 20);
  CHECK(written_length == 20);
  const be_u32* output = MemexportDraw::Guest(kOutputBase);
  CHECK(output[4] == kUntouched);
  CHECK(std::bit_cast<f32>(output[5].Get()) == 11.0f);
  CHECK(std::bit_cast<f32>(output[6].Get()) == 22.0f);
  CHECK(std::bit_cast<f32>(output[7].Get()) == 31.0f);
  CHECK(output[8] == 0x12345678u);
  CHECK((output[9] & 0x3FF) == 511u);
  CHECK(((output[9] >> 10) & 0xFFFFF) == 0u);
  CHECK(output[10] == kUntouched);
}

TEST_CASE("fable2 skinning leaves other draws to the GPU", "[gpu]") {
  const auto draw_owner = SkinningDraw();
  MemexportDraw& draw = *draw_owner;
  SECTION("a bone past the matrices") {
    draw.SetVertexFetch(94, kBoneBase, 6);
  }
  SECTION("vertices past the vertex buffer") {
    draw.SetVertexFetch(95, kVertexBase, 13);
  }
  SECTION("elements past the stream") {
    draw.SetStream(8, xenos::ColorFormat::k_32_FLOAT, xenos::SurfaceNumberFormat::kFloat,
                   xenos::Endian128::k8in32, 9);
  }
  SECTION("another endianness") {
    draw.SetVertexFetch(95, kVertexBase, 14, xenos::Endian::kNone);
  }
  SECTION("constants past the register file") {
    (*draw.registers)[xenos::Register::SQ_VS_CONST] = 511;
  }
  u32 written_start = 0, written_length = 0;
  CHECK_FALSE(fable2::ComputeFable2Skinning(*draw.registers, draw.memory, draw.shader, nullptr,
                                            written_start, written_length));
  CHECK(MemexportDraw::Guest(kOutputBase)[5] == kUntouched);
}

TEST_CASE("fable2 terrain tessellation writes the elements of the draw", "[gpu]") {
  MemexportDraw draw(FetchUcode({48}));
  std::fill_n(MemexportDraw::Guest(kVertexBase), 48 * 2, be_u32(std::bit_cast<u32>(1.0f)));
  std::fill_n(MemexportDraw::Guest(kTextureBase), 64, be_u32(0u));
  draw.SetVertexFetch(95, kVertexBase, 48 * 2);
  draw.SetStream(8, xenos::ColorFormat::k_32_32_32_32_FLOAT, xenos::SurfaceNumberFormat::kFloat,
                 xenos::Endian128::k8in32, 2);
  const u32 constant_255 = std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) + 255 * 4;
  (*draw.registers)[constant_255 + 1] = std::bit_cast<u32>(1.0f);
  xenos::TextureFetch texture{};
  texture.format = xenos::TextureFormat::k_8;
  texture.pitch = 1;
  texture.base_address = kTextureBase >> 12;
  draw.SetRegisters(std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0) + 16 * 6,
                    texture);
  draw.SetDraw(1, 1);
  u32 written_start = 0, written_length = 0;

  SECTION("in range") {
    REQUIRE(fable2::ComputeFable2TerrainTess(*draw.registers, draw.memory, draw.shader, 0,
                                             written_start, written_length));
    CHECK(written_start == kOutputBase + 16);
    CHECK(written_length == 16);
    const be_u32* output = MemexportDraw::Guest(kOutputBase);
    CHECK(output[3] == kUntouched);
    CHECK(output[4] != kUntouched);
    CHECK(output[8] == kUntouched);
  }
  SECTION("vertices past the stream are left to the GPU") {
    draw.SetDraw(2, 1);
    CHECK_FALSE(fable2::ComputeFable2TerrainTess(*draw.registers, draw.memory, draw.shader, 0,
                                                 written_start, written_length));
    CHECK(MemexportDraw::Guest(kOutputBase)[4] == kUntouched);
  }
}

TEST_CASE("fable2 terrain tessellation gives the same bits four vertices at a time", "[gpu]") {
  // Values for which many of the shader's predicates differ between the four lanes.
  const auto value = [](u32 n) { return static_cast<f32>(n * 37 % 97) / 32.0f - 1.0f; };
  constexpr u32 kVertices = 7;  // One batch of four, and three left to the scalar path.
  MemexportDraw draw(FetchUcode({48}));
  for (u32 i = 0; i < 48 * (kVertices + 1); ++i) {
    MemexportDraw::Guest(kVertexBase)[i] = std::bit_cast<u32>(value(i));
  }
  for (u32 i = 0; i < 32 * 32; ++i) {
    rex::test::GetTestMemory().TranslatePhysical<u8*>(kTextureBase)[i] =
        static_cast<u8>(i * 37 % 97);
  }
  std::array<f32, 256 * 4> constants;
  for (u32 i = 0; i < constants.size(); ++i) {
    constants[i] = value(i);
  }
  constants[255 * 4] = 0.0f;
  constants[255 * 4 + 1] = 1.0f;
  constants[255 * 4 + 2] = 0.5f;
  constants[255 * 4 + 3] = 2.0f;
  draw.SetRegisters(std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X), constants);
  draw.SetVertexFetch(95, kVertexBase, 48 * (kVertices + 1));
  draw.SetStream(8, xenos::ColorFormat::k_32_32_32_32_FLOAT, xenos::SurfaceNumberFormat::kFloat,
                 xenos::Endian128::k8in32, kVertices + 1);
  xenos::TextureFetch texture{};
  texture.format = xenos::TextureFormat::k_8;
  texture.pitch = 1;
  texture.base_address = kTextureBase >> 12;
  texture.size_2d.width = 31;
  texture.size_2d.height = 31;
  draw.SetRegisters(std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0) + 16 * 6,
                    texture);
  draw.SetDraw(kVertices, 1);

  const auto compute = [&draw](i32 simd_mode) {
    u32 written_start = 0, written_length = 0;
    REQUIRE(fable2::ComputeFable2TerrainTess(*draw.registers, draw.memory, draw.shader, simd_mode,
                                             written_start, written_length));
    CHECK(written_start == kOutputBase + 16);
    CHECK(written_length == kVertices * 16);
    std::array<u32, kVertices * 4> output;
    for (u32 i = 0; i < output.size(); ++i) {
      output[i] = MemexportDraw::Guest(kOutputBase)[4 + i];
    }
    return output;
  };
  const auto scalar = compute(0);
  CHECK(std::bit_cast<f32>(scalar[0]) == 3.1875f);
  CHECK(std::bit_cast<f32>(scalar[4]) == 0.0f);
  CHECK(compute(1) == scalar);
}
