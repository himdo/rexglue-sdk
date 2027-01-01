// Direct resolves of 2:10:10:10 float color and float24 depth to textures
// (resolve_direct_hdr_depth): converts width x height pixels of a host render
// target the way the path through EDRAM and memory does, into the textures made
// of the resolve destination, or into a scratch texture then copied to them.
// - Color (2:10:10:10 float stored as float16 on the host): each sample
//   quantized to 7e3 (and 2-bit alpha) as the EDRAM dump stores it, then read
//   back as the resolve to 16_16_16_16_FLOAT does, and two samples averaged.
// - Depth (float24 stored as float32 guest depth * 0.5 on the host): encoded as
//   20e4 as the EDRAM dump stores it, then decoded as the k_24_8_FLOAT texture
//   load does.
// - 2:10:10:10 to 8888 (XE_8888, single sampled, Direct3D 12 only): the steps of
//   the 10-bit (and 2-bit alpha) value rounded to those of 8 bits.
// The same conversion as the GLSL shader of the Vulkan render target cache.
//
// Compile (from this directory):
//   fxc /nologo /T cs_5_1 /E main /O3 /D XE_DEPTH=0 /D XE_MSAA=0
//       /Vn kResolveDirectConvertHDRCS
//       /Fh bytecode/d3d12_5_1/resolve_direct_convert_hdr_cs.h
//       resolve_direct_convert.cs.hlsl
//   and likewise with XE_MSAA=1 (resolve_direct_convert_hdr_msaa_cs), XE_DEPTH=1
//   (resolve_direct_convert_depth_cs), and both (resolve_direct_convert_depth_msaa_cs),
//   then clang-format the generated headers. With XE_8888=1 and no MSAA:
//   resolve_direct_convert_8888_cs.

#ifndef XE_DEPTH
#define XE_DEPTH 0
#endif
#ifndef XE_MSAA
#define XE_MSAA 0
#endif
#ifndef XE_8888
#define XE_8888 0
#endif

cbuffer XeDirectConvertConstants : register(b0) {
  int2 xe_direct_convert_source_offset;
  uint2 xe_direct_convert_size;
  int xe_direct_convert_sample_0;
  // < 0: one sample.
  int xe_direct_convert_sample_1;
  uint xe_direct_convert_round_depth;
  uint xe_direct_convert_padding;
  uint2 xe_direct_convert_dest_offset;
  // The first columns and rows, not covered because of the half-pixel offset with
  // resolution scaling, are filled with the ones next to them.
  uint2 xe_direct_convert_fill;
};

#if XE_MSAA
Texture2DMS<float4> xe_direct_convert_source : register(t0);
#else
Texture2D<float4> xe_direct_convert_source : register(t0);
#endif
#if XE_DEPTH
RWTexture2D<float> xe_direct_convert_dest : register(u0);
#else
RWTexture2D<float4> xe_direct_convert_dest : register(u0);
#endif

float4 XeLoad(int2 p, int s) {
#if XE_MSAA
  return xe_direct_convert_source.Load(p, s);
#else
  return xe_direct_convert_source.Load(int3(p, 0));
#endif
}

// Host float -> 7e3 as the EDRAM dump stores it (clamped to [0, 31.875] - max
// and min return the other operand for NaN, so NaN becomes 0 - and rounded to
// the nearest even) -> float as the resolve reads it.
float XeTo7e3AndBack(float f) {
  f = min(max(f, 0.0f), 31.875f);
  uint u = asuint(f);
  uint biased;
  if (u < 0x3E800000u) {
    biased = ((u & 0x7FFFFFu) | 0x800000u) >> min(125u - (u >> 23u), 24u);
  } else {
    biased = u + 0xC2000000u;
  }
  uint f10 = ((biased + 0x7FFFu + ((biased >> 16u) & 1u)) >> 16u) & 0x3FFu;
  uint mantissa = f10 & 0x7Fu;
  uint exponent = f10 >> 7u;
  if (exponent == 0u && mantissa != 0u) {
    uint shift = 7u - firstbithigh(mantissa);
    exponent = 1u - shift;
    mantissa = (mantissa << shift) & 0x7Fu;
  }
  return f10 != 0u ? asfloat(((exponent + 124u) << 23u) | (mantissa << 16u)) : 0.0f;
}

float4 XeHdrSample(float4 v) {
  // saturate turns NaN into 0.
  float a = saturate(v.a);
  return float4(XeTo7e3AndBack(v.r), XeTo7e3AndBack(v.g), XeTo7e3AndBack(v.b),
                floor(a * 3.0f + 0.5f) * (1.0f / 3.0f));
}

// Host depth (guest depth * 0.5) -> 20e4 as the EDRAM dump stores it -> float as
// the k_24_8_FLOAT texture load decodes it.
float XeDepthTo20e4AndBack(float host_depth) {
  uint u = asuint(host_depth * 2.0f);
  uint f24;
  if (int(u) <= 0 || u > 0x7F800000u) {
    // Zero, negative or NaN.
    f24 = 0u;
  } else if (u >= 0x3FFFFFF8u) {
    f24 = 0xFFFFFFu;
  } else {
    if (u < 0x38800000u) {
      u = (0x800000u | (u & 0x7FFFFFu)) >> min(113u - (u >> 23u), 24u);
    } else {
      u += 0xC8000000u;
    }
    if (xe_direct_convert_round_depth != 0u) {
      u += 3u + ((u >> 3u) & 1u);
    }
    f24 = (u >> 3u) & 0xFFFFFFu;
  }
  uint mantissa = f24 & 0xFFFFFu;
  uint exponent = f24 >> 20u;
  if (exponent == 0u && mantissa != 0u) {
    uint shift = 20u - firstbithigh(mantissa);
    exponent = 1u - shift;
    mantissa = (mantissa << shift) & 0xFFFFFu;
  }
  return f24 != 0u ? asfloat(((exponent + 112u) << 23u) | (mantissa << 3u)) : 0.0f;
}

// 2:10:10:10 as the EDRAM dump stores it -> float as the resolve reads it -> 8888
// as the resolve packs it.
float4 Xe2101010To8888(float4 v) {
  float4 color = floor(v * float4(1023.0f, 1023.0f, 1023.0f, 3.0f) + 0.5f) *
                 float4(1.0f / 1023.0f, 1.0f / 1023.0f, 1.0f / 1023.0f, 1.0f / 3.0f);
  return floor(saturate(color) * 255.0f + 0.5f) * (1.0f / 255.0f);
}

[numthreads(8, 8, 1)]
void main(uint3 xe_thread_id : SV_DispatchThreadID) {
  [branch] if (any(xe_thread_id.xy >= xe_direct_convert_size)) {
    return;
  }
  int2 p = xe_direct_convert_source_offset + int2(max(xe_thread_id.xy, xe_direct_convert_fill));
  uint2 dest = xe_direct_convert_dest_offset + xe_thread_id.xy;
#if XE_DEPTH
  xe_direct_convert_dest[dest] =
      XeDepthTo20e4AndBack(XeLoad(p, xe_direct_convert_sample_0).r);
#elif XE_8888
  xe_direct_convert_dest[dest] = Xe2101010To8888(XeLoad(p, xe_direct_convert_sample_0));
#else
  float4 color = XeHdrSample(XeLoad(p, xe_direct_convert_sample_0));
  [branch] if (xe_direct_convert_sample_1 >= 0) {
    color = (color + XeHdrSample(XeLoad(p, xe_direct_convert_sample_1))) * 0.5f;
  }
  xe_direct_convert_dest[dest] = color;
#endif
}
