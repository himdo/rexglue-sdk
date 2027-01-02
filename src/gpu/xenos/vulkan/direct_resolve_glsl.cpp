/**
 * @file        gpu/xenos/vulkan/direct_resolve_glsl.cpp
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/vulkan/direct_resolve_glsl.h"

#include <string>

namespace rex::gpu::vulkan {

std::string BuildDirectConvertGLSL(bool is_depth, bool is_multisampled) {
  std::string source =
      "#version 450\n"
      "#extension GL_EXT_samplerless_texture_functions : require\n";
  source += is_depth ? "#define XE_DEPTH 1\n" : "#define XE_DEPTH 0\n";
  source += is_multisampled ? "#define XE_MS 1\n" : "#define XE_MS 0\n";
  source += R"GLSL(
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
#if XE_MS
layout(set = 0, binding = 0) uniform texture2DMS xe_source;
#else
layout(set = 0, binding = 0) uniform texture2D xe_source;
#endif
#if XE_DEPTH
layout(set = 1, binding = 0, r32f) uniform writeonly image2D xe_dest;
#else
layout(set = 1, binding = 0, rgba16f) uniform writeonly image2D xe_dest;
#endif
layout(push_constant) uniform XeConstants {
  ivec2 source_offset;
  uvec2 size;
  int sample_0;
  int sample_1;  // < 0: one sample
  uint round_depth;
} xe_c;

vec4 XeLoad(ivec2 p, int s) {
#if XE_MS
  return texelFetch(xe_source, p, s);
#else
  return texelFetch(xe_source, p, 0);
#endif
}

// Host float -> 7e3 as the EDRAM dump stores it (clamped to [0, 31.875],
// rounded to the nearest even) -> float as the resolve reads it.
float XeTo7e3AndBack(float f) {
  f = isnan(f) ? 0.0 : clamp(f, 0.0, 31.875);
  uint u = floatBitsToUint(f);
  uint biased;
  if (u < 0x3E800000u) {
    biased = ((u & 0x7FFFFFu) | 0x800000u) >> min(125u - (u >> 23u), 24u);
  } else {
    biased = u + 0xC2000000u;
  }
  uint f10 = ((biased + 0x7FFFu + ((biased >> 16u) & 1u)) >> 16u) & 0x3FFu;
  if (f10 == 0u) {
    return 0.0;
  }
  uint mantissa = f10 & 0x7Fu;
  uint exponent = f10 >> 7u;
  if (exponent == 0u) {
    uint shift = 7u - uint(findMSB(mantissa));
    exponent = 1u - shift;
    mantissa = (mantissa << shift) & 0x7Fu;
  }
  return uintBitsToFloat(((exponent + 124u) << 23u) | (mantissa << 16u));
}

vec4 XeHdrSample(vec4 v) {
  float a = isnan(v.a) ? 0.0 : clamp(v.a, 0.0, 1.0);
  return vec4(XeTo7e3AndBack(v.r), XeTo7e3AndBack(v.g), XeTo7e3AndBack(v.b),
              floor(a * 3.0 + 0.5) * (1.0 / 3.0));
}

// Host depth (guest depth * 0.5) -> 20e4 as the EDRAM dump stores it -> float
// as the k_24_8_FLOAT texture load decodes it.
float XeDepthTo20e4AndBack(float host_depth) {
  float f = host_depth * 2.0;
  if (!(f > 0.0)) {
    return 0.0;
  }
  uint u = floatBitsToUint(f);
  uint f24;
  if (u >= 0x3FFFFFF8u) {
    f24 = 0xFFFFFFu;
  } else {
    if (u < 0x38800000u) {
      u = (0x800000u | (u & 0x7FFFFFu)) >> min(113u - (u >> 23u), 24u);
    } else {
      u += 0xC8000000u;
    }
    if (xe_c.round_depth != 0u) {
      u += 4u;
    }
    f24 = (u >> 3u) & 0xFFFFFFu;
  }
  if (f24 == 0u) {
    return 0.0;
  }
  uint mantissa = f24 & 0xFFFFFu;
  uint exponent = f24 >> 20u;
  if (exponent == 0u) {
    uint shift = 20u - uint(findMSB(mantissa));
    exponent = 1u - shift;
    mantissa = (mantissa << shift) & 0xFFFFFu;
  }
  return uintBitsToFloat(((exponent + 112u) << 23u) | (mantissa << 3u));
}

void main() {
  uvec2 id = gl_GlobalInvocationID.xy;
  if (any(greaterThanEqual(id, xe_c.size))) {
    return;
  }
  ivec2 p = xe_c.source_offset + ivec2(id);
#if XE_DEPTH
  imageStore(xe_dest, ivec2(id), vec4(XeDepthTo20e4AndBack(XeLoad(p, xe_c.sample_0).r)));
#else
  vec4 color = XeHdrSample(XeLoad(p, xe_c.sample_0));
  if (xe_c.sample_1 >= 0) {
    color = (color + XeHdrSample(XeLoad(p, xe_c.sample_1))) * 0.5;
  }
  imageStore(xe_dest, ivec2(id), color);
#endif
}
)GLSL";
  return source;
}

}  // namespace rex::gpu::vulkan
