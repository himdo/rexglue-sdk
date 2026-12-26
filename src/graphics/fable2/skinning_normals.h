#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace rex::graphics::fable2::skinning {

inline uint32_t PackSignedInteger(float value, uint32_t width, uint32_t offset) {
  if (std::isnan(value)) {
    value = 0.0f;
  }
  const float largest = float((uint32_t(1) << (width - 1)) - 1);
  value = std::min(std::max(value, -1.0f - largest), largest);
  const int32_t rounded = int32_t(value + std::copysign(0.5f, value));
  return (uint32_t(rounded) & ((uint32_t(1) << width) - 1)) << offset;
}

inline uint32_t PackNormal(float x, float y, float z, bool use_simd) {
#if defined(__SSE2__) || defined(_M_X64)
  if (use_simd) {
    // The two-bit field repeats X but clamps to a different signed range.
    // Round using the original signed half-unit bias followed by truncation.
    const __m128 xyzx = _mm_setr_ps(x, y, z, x);
    const __m128i mag = _mm_and_si128(_mm_castps_si128(xyzx), _mm_set1_epi32(0x7fffffff));
    const __m128i nan = _mm_cmpgt_epi32(mag, _mm_set1_epi32(0x7f800000));
    const __m128 clean = _mm_andnot_ps(_mm_castsi128_ps(nan), xyzx);
    const __m128 lo = _mm_setr_ps(-512.0f, -512.0f, -512.0f, -2.0f);
    const __m128 hi = _mm_setr_ps(511.0f, 511.0f, 511.0f, 1.0f);
    const __m128 clamped = _mm_min_ps(_mm_max_ps(clean, lo), hi);
    const __m128 sign = _mm_and_ps(clamped, _mm_castsi128_ps(_mm_set1_epi32(INT32_MIN)));
    const __m128 bias = _mm_or_ps(_mm_set1_ps(0.5f), sign);
    const __m128i rounded = _mm_cvttps_epi32(_mm_add_ps(clamped, bias));
    const __m128i masked = _mm_and_si128(rounded, _mm_setr_epi32(1023, 1023, 1023, 3));
    // SSE2 has no per-lane variable shifts. Combine adjacent lanes in pairs.
    const __m128i pairs = _mm_or_si128(masked, _mm_slli_epi32(_mm_srli_si128(masked, 4), 10));
    const __m128i word = _mm_or_si128(pairs, _mm_slli_epi32(_mm_srli_si128(pairs, 8), 20));
    return static_cast<uint32_t>(_mm_cvtsi128_si32(word));
  }
#else
  (void)use_simd;
#endif
  return PackSignedInteger(x, 10, 0) | PackSignedInteger(y, 10, 10) | PackSignedInteger(z, 10, 20) |
         PackSignedInteger(x, 2, 30);
}

}  // namespace rex::graphics::fable2::skinning
