/**
 * @file        tests/unit/gpu/dxbc_translator_test.cpp
 * @brief       The DXBC translator builds in unit_tests and its shader code walks whole.
 *
 * @copyright   Copyright (c) 2026 Rien Gupta <rgupta9@scu.edu>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <bit>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <rex/settings_registry.h>
#include <rex/string/text.h>
#include <rex/types.h>
#include <rex/xenos/fetch.h>
#include <rex/xenos/state.h>
#include <rex/xenos/ucode.h>

#include "dxbc_translate_fixture.h"
#include "gpu/xenos/format/dxbc.h"
#include "gpu/xenos/xenos_settings.h"
#include "ucode_corpus.h"

namespace {

using rex::u32;
using rex::u8;

struct XenosOwner : rex::gpu::XenosSettings {
  XenosOwner() { REQUIRE(REX_SETTINGS().Register(*this)); }
  ~XenosOwner() { REX_SETTINGS().Unregister(*this); }
};

bool StartsWithDXBC(const std::vector<u8>& bytes) {
  return bytes.size() >= 4 && std::memcmp(bytes.data(), "DXBC", 4) == 0;
}

/** A container of one SHEX chunk that holds custom data of one dword, then ret. */
std::vector<u8> HandBuiltContainer() {
  namespace dxbc = rex::gpu::dxbc;
  const u32 code[] = {
      dxbc::VersionToken(dxbc::ProgramType::kPixelShader, 5, 1),
      6,
      u32{std::to_underlying(dxbc::Opcode::kCustomData)} |
          (u32{std::to_underlying(dxbc::CustomDataClass::kComment)} << 11),
      3,
      0x12345678,
      dxbc::OpcodeToken(dxbc::Opcode::kRet, 0),
  };
  std::vector<u32> words(sizeof(dxbc::ContainerHeader) / sizeof(u32) + 1);
  auto& header = *reinterpret_cast<dxbc::ContainerHeader*>(words.data());
  header.InitializeIdentification();
  header.blob_count = 1;
  words.back() = static_cast<u32>(words.size() * sizeof(u32));
  words.push_back(std::to_underlying(dxbc::BlobHeader::FourCC::kShaderEx));
  words.push_back(sizeof(code));
  words.insert(words.end(), std::begin(code), std::end(code));
  reinterpret_cast<dxbc::ContainerHeader*>(words.data())->size_bytes =
      static_cast<u32>(words.size() * sizeof(u32));
  std::vector<u8> bytes(words.size() * sizeof(u32));
  std::memcpy(bytes.data(), words.data(), bytes.size());
  return bytes;
}

/** exec_end of max eA, r0, r0 and max eM0, r0, r0. */
std::vector<u32> MemExportUcode() {
  using rex::xenos::ucode::ExportRegister;
  constexpr u32 kExecEnd = std::to_underlying(rex::xenos::ucode::ControlFlowOpcode::kExecEnd);
  constexpr u32 kMax = std::to_underlying(rex::xenos::ucode::AluVectorOpcode::kMax);
  std::vector<u32> ucode(9);
  ucode[0] = 1 | (2 << 12);
  ucode[1] = kExecEnd << 12;
  ucode[3] = std::to_underlying(ExportRegister::kExportAddress) | (1 << 15) | (0b1111 << 16);
  ucode[5] = (kMax << 24) | (u32{0b111} << 29);
  ucode[6] = std::to_underlying(ExportRegister::kExportData0) | (1 << 15) | (0b1111 << 16);
  ucode[8] = (kMax << 24) | (u32{0b111} << 29);
  return ucode;
}

/** Walks the DXBC of a pixel shader of one texture fetch. */
rex::test::DXBCShaderStats TranslateFetch(rex::xenos::FetchOpDimension dimension, bool unnormalized,
                                          bool register_gradients) {
  XenosOwner settings;
  const rex::test::DXBCShaderStats stats = rex::test::WalkDXBCShader(rex::test::TranslateDXBC(
      rex::test::BuildTextureFetchUcode(rex::xenos::ucode::FetchOpcode::kTextureFetch, dimension,
                                        unnormalized, register_gradients),
      rex::xenos::ShaderType::kPixel, false, settings));
  REQUIRE(stats.found);
  return stats;
}

}  // namespace

REX_TEST_CASE("A trivial pixel shader translates to DXBC in RTV and ROV modes", "[gpu]") {
  XenosOwner settings;
  const std::vector<u32> ucode = rex::test::BuildTrivialPixelUcode();
  const std::vector<u8> rtv =
      rex::test::TranslateDXBC(ucode, rex::xenos::ShaderType::kPixel, false, settings);
  const std::vector<u8> rov =
      rex::test::TranslateDXBC(ucode, rex::xenos::ShaderType::kPixel, true, settings);
  CHECK(StartsWithDXBC(rtv));
  CHECK(StartsWithDXBC(rov));

  const rex::test::DXBCShaderStats rtv_stats = rex::test::WalkDXBCShader(rtv);
  const rex::test::DXBCShaderStats rov_stats = rex::test::WalkDXBCShader(rov);
  REQUIRE(rtv_stats.found);
  REQUIRE(rov_stats.found);
  CHECK(rtv_stats.instruction_count >= 1);
  CHECK(rov_stats.instruction_count > rtv_stats.instruction_count);
}

REX_TEST_CASE("The DXBC walker counts every instruction of the chunk", "[gpu]") {
  SECTION("a hand-built chunk with custom data") {
    const rex::test::DXBCShaderStats stats = rex::test::WalkDXBCShader(HandBuiltContainer());
    REQUIRE(stats.found);
    CHECK(stats.instruction_count == 2);
    CHECK(stats.length_dwords == 6);
    CHECK(stats.walked_dwords == 6);
    CHECK(stats.opcodes.at(u32{std::to_underlying(rex::gpu::dxbc::Opcode::kCustomData)}) == 1);
    CHECK(stats.opcodes.at(u32{std::to_underlying(rex::gpu::dxbc::Opcode::kRet)}) == 1);
    CHECK(stats.sequence ==
          std::vector<u32>{u32{std::to_underlying(rex::gpu::dxbc::Opcode::kCustomData)},
                           u32{std::to_underlying(rex::gpu::dxbc::Opcode::kRet)}});
    CHECK(rex::test::CountOpcode(stats, rex::gpu::dxbc::Opcode::kRet) == 1);
    CHECK(rex::test::CountOpcode(stats, rex::gpu::dxbc::Opcode::kMul) == 0);
    CHECK(rex::test::FirstIndexOf(
              stats, {rex::gpu::dxbc::Opcode::kRet, rex::gpu::dxbc::Opcode::kCustomData}) == 0);
    CHECK(rex::test::LastIndexOf(
              stats, {rex::gpu::dxbc::Opcode::kRet, rex::gpu::dxbc::Opcode::kCustomData}) == 1);
    CHECK(rex::test::FirstIndexOf(stats, {rex::gpu::dxbc::Opcode::kMul}) == SIZE_MAX);
    CHECK(rex::test::LastIndexOf(stats, {rex::gpu::dxbc::Opcode::kMul}) == SIZE_MAX);
  }

  SECTION("translated shaders") {
    XenosOwner settings;
    const std::vector<u32> vertex = rex::test::BuildVertexUcode(16, 4);
    const std::vector<u32> pixel = rex::test::BuildPixelUcode(4, 32);
    const std::vector<u32> loop = rex::test::BuildLoopPixelUcode();
    const struct {
      const std::vector<u32>& ucode;
      rex::xenos::ShaderType type;
      bool rov;
    } shaders[] = {
        {vertex, rex::xenos::ShaderType::kVertex, false},
        {pixel, rex::xenos::ShaderType::kPixel, false},
        {pixel, rex::xenos::ShaderType::kPixel, true},
        {loop, rex::xenos::ShaderType::kPixel, true},
    };
    for (const auto& shader : shaders) {
      const rex::test::DXBCShaderStats stats = rex::test::WalkDXBCShader(
          rex::test::TranslateDXBC(shader.ucode, shader.type, shader.rov, settings));
      REQUIRE(stats.found);
      CHECK(stats.length_dwords > 2);
      CHECK(stats.walked_dwords == stats.length_dwords);
      u32 counted = 0;
      for (const auto& [opcode, count] : stats.opcodes) {
        counted += count;
      }
      CHECK(counted == stats.instruction_count);
    }
  }

  SECTION("a cut chunk stops short") {
    std::vector<u8> bytes = HandBuiltContainer();
    // The custom data claims 9 dwords, past the end of the chunk.
    const size_t custom_length = bytes.size() - 3 * sizeof(u32);
    const u32 length = 9;
    std::memcpy(bytes.data() + custom_length, &length, sizeof(length));
    const rex::test::DXBCShaderStats stats = rex::test::WalkDXBCShader(bytes);
    REQUIRE(stats.found);
    CHECK(stats.instruction_count == 0);
    CHECK(stats.walked_dwords < stats.length_dwords);
  }
}

REX_TEST_CASE("A pixel shader modification edit reaches the DXBC translation", "[gpu]") {
  XenosOwner settings;
  const std::vector<u32> ucode = rex::test::BuildTrivialPixelUcode();
  const rex::test::DXBCShaderStats generic = rex::test::WalkDXBCShader(
      rex::test::TranslateDXBC(ucode, rex::xenos::ShaderType::kPixel, false, settings));
  const rex::test::DXBCShaderStats premultiplied = rex::test::WalkDXBCShader(
      rex::test::TranslateDXBC(ucode, rex::xenos::ShaderType::kPixel, false, settings,
                               rex::gpu::GraphicsProvider::GPUVendorID::kNvidia,
                               [](rex::gpu::DXBCShaderTranslator::Modification& modification) {
                                 modification.pixel.rt0_premultiply_color_by_source_alpha = 1;
                               }));
  REQUIRE(generic.found);
  REQUIRE(premultiplied.found);
  CHECK(rex::test::CountOpcode(premultiplied, rex::gpu::dxbc::Opcode::kMul) ==
        rex::test::CountOpcode(generic, rex::gpu::dxbc::Opcode::kMul) + 1);
}

REX_TEST_CASE("A signed integer memexport adds the rounding bias to the value it rounds", "[gpu]") {
  using rex::gpu::dxbc::Opcode;
  XenosOwner settings;
  const rex::test::DXBCShaderStats stats = rex::test::WalkDXBCShader(
      rex::test::TranslateDXBC(MemExportUcode(), rex::xenos::ShaderType::kVertex, false, settings));
  REQUIRE(stats.found);
  u32 biases = 0;
  for (size_t i = 0; i + 1 < stats.sequence.size(); ++i) {
    // bfi bias, 31, 0, 0.5, value then add value, value, bias.
    const auto bfi = rex::test::InstructionDwords(stats, i);
    if (stats.sequence[i] != u32{std::to_underlying(Opcode::kBFI)} || bfi.size() < 5 ||
        bfi[3] != rex::test::kDXBCScalarImmediateToken || bfi[4] != 31) {
      continue;
    }
    ++biases;
    REQUIRE(stats.sequence[i + 1] == u32{std::to_underlying(Opcode::kAdd)});
    const auto add = rex::test::InstructionDwords(stats, i + 1);
    REQUIRE(add.size() == 7);
    CHECK(add[6] == bfi[2]);
    CHECK(add[4] != bfi[2]);
  }
  CHECK(biases != 0);
}

REX_TEST_CASE("A relative float constant index is clamped to the constants in DXBC", "[gpu]") {
  using rex::gpu::dxbc::Opcode;
  XenosOwner settings;
  // exec_end of max r1, c[5 + a0], r0.
  constexpr u32 kExecEnd = std::to_underlying(rex::xenos::ucode::ControlFlowOpcode::kExecEnd);
  constexpr u32 kMax = std::to_underlying(rex::xenos::ucode::AluVectorOpcode::kMax);
  std::vector<u32> ucode(6);
  ucode[0] = 1 | (1 << 12);
  ucode[1] = kExecEnd << 12;
  ucode[3] = 1 | (0b1111 << 16);
  ucode[4] = (u32{1} << 29) | (u32{1} << 31);
  ucode[5] = (5 << 16) | (kMax << 24) | (u32{1} << 29) | (u32{1} << 30);
  for (rex::xenos::ShaderType type :
       {rex::xenos::ShaderType::kVertex, rex::xenos::ShaderType::kPixel}) {
    const rex::test::DXBCShaderStats stats =
        rex::test::WalkDXBCShader(rex::test::TranslateDXBC(ucode, type, false, settings));
    REQUIRE(stats.found);
    REQUIRE(rex::test::CountOpcodeWithImmediate(stats, Opcode::kIMin, 255) == 1);
    size_t clamp = 1;
    while (stats.sequence[clamp] != u32{std::to_underlying(Opcode::kIMin)} ||
           rex::test::InstructionDwords(stats, clamp).back() != 255) {
      ++clamp;
    }
    // A negative index becomes 0 in the same component first.
    REQUIRE(stats.sequence[clamp - 1] == u32{std::to_underlying(Opcode::kIMax)});
    const auto max = rex::test::InstructionDwords(stats, clamp - 1);
    CHECK(max.back() == 0);
    const auto index =
        rex::test::DecodeDXBCTempComponent(rex::test::InstructionDwords(stats, clamp), 1);
    REQUIRE(index);
    CHECK(rex::test::DecodeDXBCTempComponent(max, 1) == index);
  }
}

REX_TEST_CASE("A normalized 1D or 2D fetch derives its coordinates before the offset in DXBC",
              "[gpu]") {
  using rex::gpu::dxbc::Opcode;
  using rex::xenos::FetchOpDimension;
  for (FetchOpDimension dimension : {FetchOpDimension::k1D, FetchOpDimension::k2D}) {
    const rex::test::DXBCShaderStats stats = TranslateFetch(dimension, false, false);
    for (Opcode opcode : {Opcode::kDerivRTXCoarse, Opcode::kDerivRTYCoarse}) {
      REQUIRE(rex::test::CountOpcode(stats, opcode) == 1);
      const auto derivative =
          rex::test::InstructionDwords(stats, rex::test::FirstIndexOf(stats, {opcode}));
      REQUIRE(derivative.size() == 5);
      // The source is r0, the operand of the fetch.
      CHECK(derivative[4] == 0);
    }
  }
}

REX_TEST_CASE("The derivatives of a relatively addressed coordinate read its intact copy in DXBC",
              "[gpu]") {
  using rex::gpu::dxbc::Opcode;
  XenosOwner settings;
  std::vector<u32> ucode =
      rex::test::BuildTextureFetchUcode(rex::xenos::ucode::FetchOpcode::kTextureFetch,
                                        rex::xenos::FetchOpDimension::k2D, false, false);
  // The coordinates come from r[aL].
  ucode[3] |= 1 << 11;
  const rex::test::DXBCShaderStats stats = rex::test::WalkDXBCShader(
      rex::test::TranslateDXBC(ucode, rex::xenos::ShaderType::kPixel, false, settings));
  REQUIRE(stats.found);
  REQUIRE(stats.walked_dwords == stats.length_dwords);
  // The only mov from x0 copies the operand to a temp.
  size_t copy = SIZE_MAX;
  for (size_t i = 0; i < stats.sequence.size(); ++i) {
    const auto mov = rex::test::InstructionDwords(stats, i);
    if (stats.sequence[i] == u32{std::to_underlying(Opcode::kMov)} && mov.size() > 3 &&
        ((mov[1] >> 12) & 0xFF) == std::to_underlying(rex::gpu::dxbc::OperandType::kTemp) &&
        ((mov[3] >> 12) & 0xFF) ==
            std::to_underlying(rex::gpu::dxbc::OperandType::kIndexableTemp)) {
      REQUIRE(copy == SIZE_MAX);
      copy = i;
    }
  }
  REQUIRE(copy != SIZE_MAX);
  const u32 operand_temp = rex::test::InstructionDwords(stats, copy)[2];
  for (Opcode opcode : {Opcode::kDerivRTXCoarse, Opcode::kDerivRTYCoarse}) {
    REQUIRE(rex::test::CountOpcode(stats, opcode) == 1);
    const size_t index = rex::test::FirstIndexOf(stats, {opcode});
    REQUIRE(index > copy);
    const auto derivative = rex::test::InstructionDwords(stats, index);
    REQUIRE(derivative.size() == 5);
    CHECK(((derivative[3] >> 12) & 0xFF) == std::to_underlying(rex::gpu::dxbc::OperandType::kTemp));
    CHECK(derivative[4] == operand_temp);
    for (size_t i = copy + 1; i < index; ++i) {
      CHECK_FALSE(rex::test::WritesDXBCTempComponent(stats, i, {operand_temp, 0}));
      CHECK_FALSE(rex::test::WritesDXBCTempComponent(stats, i, {operand_temp, 1}));
    }
  }
}

REX_TEST_CASE("The integer scale of a texture fetch is not in a branch in DXBC", "[gpu]") {
  using rex::gpu::dxbc::Opcode;
  const rex::test::DXBCShaderStats stats =
      TranslateFetch(rex::xenos::FetchOpDimension::k2D, false, false);
  // The scale is the first shift left, after the signs are applied. A branch around it hung the GPU
  // in alpha tested draws on an NVIDIA RTX 2070 SUPER.
  const size_t shift = rex::test::FirstIndexOf(stats, {Opcode::kIShL});
  REQUIRE(shift < stats.sequence.size());
  size_t depth = 0;
  for (size_t i = 0; i < shift; ++i) {
    if (stats.sequence[i] == std::to_underlying(Opcode::kIf)) {
      ++depth;
    } else if (stats.sequence[i] == std::to_underlying(Opcode::kEndIf)) {
      REQUIRE(depth != 0);
      --depth;
    }
  }
  CHECK(depth == 0);
}

REX_TEST_CASE("Only a 3D or stacked fetch normalizes the Z of register gradients in DXBC",
              "[gpu]") {
  using rex::gpu::dxbc::Opcode;
  using rex::xenos::FetchOpDimension;
  for (FetchOpDimension dimension : {FetchOpDimension::k1D, FetchOpDimension::k2D}) {
    // One division each for the horizontal and the vertical gradients.
    CHECK(rex::test::CountOpcode(TranslateFetch(dimension, true, true), Opcode::kDiv) ==
          rex::test::CountOpcode(TranslateFetch(dimension, true, false), Opcode::kDiv) + 2);
  }
  CHECK(rex::test::CountOpcode(TranslateFetch(FetchOpDimension::k3DOrStacked, true, true),
                               Opcode::kDiv) ==
        rex::test::CountOpcode(TranslateFetch(FetchOpDimension::k3DOrStacked, true, false),
                               Opcode::kDiv) +
            4);
}

REX_TEST_CASE("A stacked fetch compares the magnitude of its layer gradients in DXBC", "[gpu]") {
  using rex::gpu::dxbc::Opcode;
  // The extended operand token of an absolute value.
  constexpr u32 kAbsolute =
      u32{std::to_underlying(rex::gpu::dxbc::ExtendedOperandType::kModifier)} |
      (u32{std::to_underlying(rex::gpu::dxbc::OperandModifier::kAbsolute)} << 6);
  for (bool register_gradients : {false, true}) {
    for (bool unnormalized : {false, true}) {
      const rex::test::DXBCShaderStats stats = TranslateFetch(
          rex::xenos::FetchOpDimension::k3DOrStacked, unnormalized, register_gradients);
      REQUIRE(rex::test::CountOpcode(stats, Opcode::kMax) == 1);
      const size_t index = rex::test::FirstIndexOf(stats, {Opcode::kMax});
      const auto max = rex::test::InstructionDwords(stats, index);
      REQUIRE(max.size() == 9);
      CHECK(max[4] == kAbsolute);
      CHECK(max[7] == kAbsolute);
      // Only normalized register gradients are scaled to layers.
      const Opcode next = register_gradients && !unnormalized ? Opcode::kMul : Opcode::kLT;
      REQUIRE(index + 1 < stats.sequence.size());
      CHECK(stats.sequence[index + 1] == u32{std::to_underlying(next)});
    }
  }
}

REX_TEST_CASE("Texture weights keep the resolution scale of unnormalized coordinates in DXBC",
              "[gpu]") {
  using rex::gpu::dxbc::Opcode;
  XenosOwner settings;
  rex::gpu::DXBCShaderTranslator translator(settings, rex::gpu::DXBCOptions{},
                                            rex::gpu::GraphicsProvider::GPUVendorID::kNvidia, true,
                                            false, false, true, 3, 2);
  const std::vector<u32> ucode =
      rex::test::BuildTextureFetchUcode(rex::xenos::ucode::FetchOpcode::kGetTextureWeights,
                                        rex::xenos::FetchOpDimension::k2D, true, false);
  rex::gpu::DXBCShader shader(rex::xenos::ShaderType::kPixel, 1, ucode.data(), ucode.size(),
                              std::endian::native);
  rex::string::StringBuffer disassembly;
  shader.AnalyzeUcode(disassembly, "");
  rex::gpu::Shader::Translation* translation = shader.GetOrCreateTranslation(
      translator.GetDefaultPixelShaderModification(shader.GetDynamicAddressableRegisterCount(2)));
  REQUIRE(translator.TranslateAnalyzedShader(*translation));
  const rex::test::DXBCShaderStats stats =
      rex::test::WalkDXBCShader(translation->GetTranslatedBinary());
  REQUIRE(stats.found);
  // The offset is added to the register that holds the scaled coordinates, then frc.
  const size_t frc = rex::test::FirstIndexOf(stats, {Opcode::kFrc});
  REQUIRE(frc < stats.sequence.size());
  REQUIRE(frc != 0);
  REQUIRE(stats.sequence[frc - 1] == u32{std::to_underlying(Opcode::kAdd)});
  const auto add = rex::test::InstructionDwords(stats, frc - 1);
  REQUIRE(add.size() > 4);
  CHECK(add[4] == add[2]);
}
