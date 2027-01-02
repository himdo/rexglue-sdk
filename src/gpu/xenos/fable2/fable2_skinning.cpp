/**
 * @file        gpu/xenos/fable2/fable2_skinning.cpp
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/fable2/fable2_skinning.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include "xenos/physical_memory.h"

namespace rex::gpu::fable2 {

namespace {

constexpr u32 kOutputDwords = 5;
constexpr u32 kVertexDwords = 7;
constexpr u32 kBoneDwords = 6;
constexpr u32 kMaxVertices = 1u << 20;

constexpr u32 kFloatConstantCount = 512;
constexpr u32 kShaderFloatConstantCount = 256;

u32 ReadBigEndian(const u8* bytes) {
  u32 value;
  std::memcpy(&value, bytes, sizeof(value));
  return rex::byte_swap(value);
}

void WriteBigEndian(u8* bytes, u32 value) {
  value = rex::byte_swap(value);
  std::memcpy(bytes, &value, sizeof(value));
}

f32 HalfToFloat(u32 half) {
  const u32 sign = (half & 0x8000) << 16;
  const u32 exponent = (half >> 10) & 0x1F;
  const u32 mantissa = half & 0x3FF;
  u32 bits;
  if (exponent == 0x1F) {
    bits = sign | 0x7F800000 | (mantissa << 13);
  } else if (exponent) {
    bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
  } else if (mantissa) {
    f32 value = static_cast<f32>(mantissa) * (1.0f / 16777216.0f);
    return sign ? -value : value;
  } else {
    bits = sign;
  }
  f32 result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

struct Half4 {
  f32 x, y, z, w;
};

Half4 ReadHalf4(const u8* bytes) {
  const u32 a = ReadBigEndian(bytes);
  const u32 b = ReadBigEndian(bytes + 4);
  return {HalfToFloat(a & 0xFFFF), HalfToFloat(a >> 16), HalfToFloat(b & 0xFFFF),
          HalfToFloat(b >> 16)};
}

f32 SignedField(u32 packed, u32 offset, u32 width, bool no_zero) {
  const i32 value = static_cast<i32>(packed << (32 - offset - width)) >> (32 - width);
  if (no_zero) {
    return (static_cast<f32>(value) * 2.0f + 1.0f) *
           (1.0f / static_cast<f32>((u32{1} << width) - 1));
  }
  return std::max(static_cast<f32>(value) * (1.0f / static_cast<f32>((u32{1} << (width - 1)) - 1)),
                  -1.0f);
}

u32 PackSignedInteger(f32 value, u32 width, u32 offset) {
  if (std::isnan(value)) {
    value = 0.0f;
  }
  const f32 largest = static_cast<f32>((u32{1} << (width - 1)) - 1);
  value = std::min(std::max(value, -1.0f - largest), largest);
  const i32 rounded = static_cast<i32>(value + std::copysign(0.5f, value));
  return (static_cast<u32>(rounded) & ((u32{1} << width) - 1)) << offset;
}

f32 XenosMul(f32 a, f32 b) {
  return (a == 0.0f || b == 0.0f) ? 0.0f : a * b;
}

}  // namespace

bool ComputeFable2Skinning(const xenos::RegisterFile& regs, IPhysicalMemory& memory,
                           const Shader& vertex_shader, std::vector<u8>* capture,
                           u32& written_start, u32& written_length) {
  const u32 constant_base = regs.Get<xenos::reg::SQ_VS_CONST>().base;
  if (constant_base + kShaderFloatConstantCount > kFloatConstantCount) {
    return false;
  }
  const auto is_stream = [&](const xenos::MemExportStream& stream, xenos::ColorFormat format,
                             xenos::Endian128 endian, xenos::SurfaceNumberFormat number_format) {
    return stream.const_0x1 == 0x1 && stream.const_0x4b0 == 0x4B0 && stream.const_0x96 == 0x96 &&
           stream.format == format && stream.endianness == endian &&
           stream.num_format == number_format && !stream.red_blue_swap;
  };
  const xenos::MemExportStream position_stream = regs.GetMemExportStream(constant_base + 8);
  const xenos::MemExportStream normal_stream = regs.GetMemExportStream(constant_base + 46);
  const xenos::MemExportStream uv_stream = regs.GetMemExportStream(constant_base + 47);
  if (!is_stream(position_stream, xenos::ColorFormat::k_32_FLOAT, xenos::Endian128::k8in32,
                 xenos::SurfaceNumberFormat::kFloat) ||
      !is_stream(normal_stream, xenos::ColorFormat::k_2_10_10_10, xenos::Endian128::k8in32,
                 xenos::SurfaceNumberFormat::kSignedInteger) ||
      !is_stream(uv_stream, xenos::ColorFormat::k_16_16_FLOAT, xenos::Endian128::k8in16,
                 xenos::SurfaceNumberFormat::kFloat) ||
      position_stream.base_address != normal_stream.base_address ||
      position_stream.base_address != uv_stream.base_address) {
    return false;
  }

  const auto& bindings = vertex_shader.GetVertexBindings();
  if (bindings.size() != 2 || bindings[0].stride_words != kVertexDwords ||
      bindings[1].stride_words != kBoneDwords) {
    return false;
  }
  bool normal_no_zero = false;
  for (const auto& attribute : bindings[0].attributes) {
    if (attribute.fetch_instr.attributes.data_format == xenos::VertexFormat::k_10_11_11) {
      normal_no_zero = attribute.fetch_instr.attributes.signed_rf_mode ==
                       xenos::SignedRepeatingFractionMode::kNoZero;
    }
  }
  const xenos::VertexFetch vertex_fetch = regs.GetVertexFetch(bindings[0].fetch_constant);
  const xenos::VertexFetch bone_fetch = regs.GetVertexFetch(bindings[1].fetch_constant);
  if (vertex_fetch.endian != xenos::Endian::k8in32 || bone_fetch.endian != xenos::Endian::k8in32) {
    return false;
  }

  const auto draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
  const u32 vertex_count = draw_initiator.num_indices;
  const u32 index_offset = regs.Get<xenos::reg::VGT_INDX_OFFSET>().indx_offset;
  const u64 vertex_end = static_cast<u64>(vertex_count) + index_offset;
  if (draw_initiator.source_select != xenos::SourceSelect::kAutoIndex || !vertex_count ||
      vertex_count > kMaxVertices || vertex_end * kOutputDwords > position_stream.index_count ||
      vertex_end * kVertexDwords > vertex_fetch.size) {
    return false;
  }
  const u32 bone_count = static_cast<u32>(bone_fetch.size) / kBoneDwords;

  const u32 destination_address =
      (static_cast<u32>(position_stream.base_address + index_offset * kOutputDwords) << 2) &
      kPhysicalAddressMask;
  const u32 destination_length = vertex_count * kOutputDwords * 4;
  const u8* vertices = GetPhysicalForRead(memory, vertex_fetch.address << 2,
                                          static_cast<u32>(vertex_end) * kVertexDwords * 4);
  const u8* bones =
      GetPhysicalForRead(memory, bone_fetch.address << 2, bone_count * kBoneDwords * 4);
  u8* destination = GetPhysicalForWrite(memory, destination_address, destination_length);
  if (!vertices || !bones || !destination) {
    return false;
  }

  // The bone matrices (three rows of four half floats each), decoded once
  // instead of for every vertex that uses them.
  static thread_local std::vector<Half4> bone_rows;
  bone_rows.resize(static_cast<size_t>(bone_count) * 3);
  for (u32 bone = 0; bone < bone_count; ++bone) {
    for (u32 row = 0; row < 3; ++row) {
      bone_rows[static_cast<size_t>(bone) * 3 + row] =
          ReadHalf4(bones + static_cast<size_t>(bone) * kBoneDwords * 4 + row * 8);
    }
  }

  static thread_local std::vector<u8> output_scratch;
  std::vector<u8> output_capture;
  std::vector<u8>& output = capture ? output_capture : output_scratch;
  output.resize(destination_length);
  for (u32 i = 0; i < vertex_count; ++i) {
    const u8* vertex = vertices + static_cast<size_t>(i + index_offset) * kVertexDwords * 4;
    const Half4 p = ReadHalf4(vertex);
    const u32 packed_normal = ReadBigEndian(vertex + 8);
    const f32 nx = SignedField(packed_normal, 0, 11, normal_no_zero);
    const f32 ny = SignedField(packed_normal, 11, 11, normal_no_zero);
    const f32 nz = SignedField(packed_normal, 22, 10, normal_no_zero);
    const u32 bone_indices = ReadBigEndian(vertex + 12);
    const u32 bone_weights = ReadBigEndian(vertex + 16);

    f32 position[3] = {};
    f32 normal[3] = {};
    for (u32 b = 0; b < 4; ++b) {
      const u32 bone = (bone_indices >> (b * 8)) & 0xFF;
      if (bone >= bone_count) {
        return false;
      }
      const f32 weight = static_cast<f32>((bone_weights >> (b * 8)) & 0xFF) * (1.0f / 255.0f);
      const Half4* const bone_matrix = &bone_rows[static_cast<size_t>(bone) * 3];
      for (u32 row = 0; row < 3; ++row) {
        const Half4& m = bone_matrix[row];
        position[row] += (m.w * p.w + m.y * p.y + m.x * p.x + m.z) * weight;
        normal[row] += (nz * m.w + nx * m.y + ny * m.x) * weight;
      }
    }
    const f32 scale =
        1.0f /
        std::sqrt(std::fabs(normal[0] * normal[0] + normal[2] * normal[2] + normal[1] * normal[1]));
    const f32 out_x = XenosMul(normal[0], scale) * 511.0f;
    const f32 out_y = XenosMul(normal[1], scale) * 511.0f;
    const f32 out_z = XenosMul(normal[2], scale) * 511.0f;

    u8* element = output.data() + static_cast<size_t>(i) * kOutputDwords * 4;
    for (u32 row = 0; row < 3; ++row) {
      u32 bits;
      std::memcpy(&bits, &position[row], sizeof(bits));
      WriteBigEndian(element + row * 4, bits);
    }
    // Decoding and re-encoding the two 16-bit floats keeps their bytes.
    std::memcpy(element + 12, vertex + 20, 4);
    WriteBigEndian(element + 16,
                   PackSignedInteger(out_x, 10, 0) | PackSignedInteger(out_y, 10, 10) |
                       PackSignedInteger(out_z, 10, 20) | PackSignedInteger(out_x, 2, 30));
  }

  if (capture) {
    *capture = std::move(output);
  } else {
    std::memcpy(destination, output.data(), output.size());
    written_start = destination_address;
    written_length = destination_length;
  }
  return true;
}

}  // namespace rex::gpu::fable2
