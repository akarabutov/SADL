/* The copyright in this software is being made available under the BSD
 * License, included below. This software may be subject to other third party
 * and contributor rights, including patent rights, and no such rights are
 * granted under this license.
 *
 * Copyright (c) 2010-2023, ITU/ISO/IEC
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *  * Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *  * Neither the name of the ITU/ISO/IEC nor the names of its contributors may
 *    be used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
 * THE POSSIBILITY OF SUCH DAMAGE.
 */
#pragma once
#include <cstdint>
#include <vector>
#include "tensor.h"
#if __AVX2__
#include <immintrin.h>
#define SADL_CONV_BY_FILTERS 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define SADL_CONV_BY_FILTERS 1
#endif

#if SADL_CONV_BY_FILTERS
namespace sadl
{
namespace layers
{
// Float convolutions with several filters of one output pixel in a vector
// register (Conv2D::conv2d_2x2_s_by_filters, conv2d_3x3_s_by_filters,
// Conv2DTranspose::conv2dtranspose_by_filters).
//
// Each output is the scalar kernels' sum: the same terms added one by one in
// the same order, a multiply then an add (no FMA), so it is the same bit for
// bit. The kernel is repacked as [tap][depth][filter] (tap = ki * k_w + kj).
namespace by_filters
{
#if __AVX2__
constexpr int W = 8;
using V         = __m256;
inline V    vzero() { return _mm256_setzero_ps(); }
inline V    vset1(float a) { return _mm256_set1_ps(a); }
inline V    vload(const float *p) { return _mm256_loadu_ps(p); }
inline V    vmuladd(V s, V a, V k) { return _mm256_add_ps(s, _mm256_mul_ps(a, k)); }
inline V    vadd(V a, V b) { return _mm256_add_ps(a, b); }
inline void vstore(float *p, V v) { _mm256_storeu_ps(p, v); }
#else
constexpr int W = 4;
using V         = __m128;
inline V    vzero() { return _mm_setzero_ps(); }
inline V    vset1(float a) { return _mm_set1_ps(a); }
inline V    vload(const float *p) { return _mm_loadu_ps(p); }
inline V    vmuladd(V s, V a, V k) { return _mm_add_ps(s, _mm_mul_ps(a, k)); }
inline V    vadd(V a, V b) { return _mm_add_ps(a, b); }
inline void vstore(float *p, V v) { _mm_storeu_ps(p, v); }
#endif

// kernel [ki][kj][filter][depth] as [tap][depth][filter] in `packed`; when
// `cached` (the kernel is a constant), only the first time.
inline const float *repack(const Tensor<float> &kernel, std::vector<float> &packed, bool cached)
{
  const int    k_h = kernel.dims()[0], k_w = kernel.dims()[1], nb_filters = kernel.dims()[2], in_D = kernel.dims()[3];
  const size_t n   = size_t(k_h) * k_w * in_D * nb_filters;
  if (!cached || packed.size() != n)
  {
    packed.resize(n);
    for (int ki = 0; ki < k_h; ++ki)
      for (int kj = 0; kj < k_w; ++kj)
        for (int filter = 0; filter < nb_filters; ++filter)
          for (int d = 0; d < in_D; ++d)
            packed[(size_t(ki * k_w + kj) * in_D + d) * nb_filters + filter] = kernel(ki, kj, filter, d);
  }
  return packed.data();
}

// Vectors per pixel in the main register block: 2 pixels x 4 vectors, eight
// accumulators.
constexpr int kVectors = 4;

// The summation order of a scalar kernel.
enum class Order
{
  TapMajor,     // taps ascending, the depth ascending within each tap
  DepthMajor,   // the depth ascending, the taps ascending within each depth
};

// NV * W filters [f, f + NV * W) of NP pixels. a[p][tap]: the pixel's input
// at that tap (depth 0), null when the tap is outside the input: its terms
// are skipped, as the scalar kernels do (tap-major order only). k: the
// repacked kernel; out[p] + f gets the sums.
template<int NT, Order O, int NP, int NV> inline void block(const float *const (&a)[NP][NT], const float *k, int in_D, int nb_filters, int f, float *const (&out)[NP])
{
  V s[NP][NV];
  for (int p = 0; p < NP; ++p)
    for (int v = 0; v < NV; ++v)
      s[p][v] = vzero();
  const int64_t tap_stride = int64_t(in_D) * nb_filters;
  if (O == Order::DepthMajor)
  {
    for (int d = 0; d < in_D; ++d)
    {
      for (int tap = 0; tap < NT; ++tap)
      {
        const float *kd = k + tap * tap_stride + int64_t(d) * nb_filters + f;
        V            kv[NV];
        for (int v = 0; v < NV; ++v)
          kv[v] = vload(kd + v * W);
        for (int p = 0; p < NP; ++p)
        {
          const V x = vset1(a[p][tap][d]);
          for (int v = 0; v < NV; ++v)
            s[p][v] = vmuladd(s[p][v], x, kv[v]);
        }
      }
    }
  }
  else
  {
    for (int tap = 0; tap < NT; ++tap)
    {
      bool all = true;
      for (int p = 0; p < NP; ++p)
        all = all && a[p][tap] != nullptr;
      const float *kt = k + tap * tap_stride + f;
      if (all)
      {
        for (int d = 0; d < in_D; ++d)
        {
          const float *kd = kt + int64_t(d) * nb_filters;
          V            kv[NV];
          for (int v = 0; v < NV; ++v)
            kv[v] = vload(kd + v * W);
          for (int p = 0; p < NP; ++p)
          {
            const V x = vset1(a[p][tap][d]);
            for (int v = 0; v < NV; ++v)
              s[p][v] = vmuladd(s[p][v], x, kv[v]);
          }
        }
      }
      else
      {
        for (int p = 0; p < NP; ++p)
        {
          if (a[p][tap] == nullptr)
            continue;
          for (int d = 0; d < in_D; ++d)
          {
            const float *kd = kt + int64_t(d) * nb_filters;
            const V      x  = vset1(a[p][tap][d]);
            for (int v = 0; v < NV; ++v)
              s[p][v] = vmuladd(s[p][v], x, vload(kd + v * W));
          }
        }
      }
    }
  }
  for (int p = 0; p < NP; ++p)
    for (int v = 0; v < NV; ++v)
      vstore(out[p] + f + v * W, s[p][v]);
}

// Every filter of NP pixels in one order. With groups, group g's filters
// read the input from depth g * in_D (in_D: the depth of a group).
template<int NT, Order O, int NP> inline void pixels(const float *const (&a)[NP][NT], const float *k, int in_D, int nb_filters, int groups, float *const (&out)[NP])
{
  const int cout = nb_filters / groups;
  for (int g = 0; g < groups; ++g)
  {
    const float *ag[NP][NT];
    for (int p = 0; p < NP; ++p)
      for (int tap = 0; tap < NT; ++tap)
        ag[p][tap] = a[p][tap] != nullptr ? a[p][tap] + int64_t(g) * in_D : nullptr;
    int       f     = g * cout;
    const int f_end = f + cout;
    for (; f + kVectors * W <= f_end; f += kVectors * W)
      block<NT, O, NP, kVectors>(ag, k, in_D, nb_filters, f, out);
    for (; f < f_end; f += W)
      block<NT, O, NP, 1>(ag, k, in_D, nb_filters, f, out);
  }
}

// The n output pixels of a row. pixel(j, a, out) fills pixel j's taps (the
// input at depth 0) and output; order(j) is its scalar kernel's order.
// Neighbouring pixels of one order go in pairs. nb_filters / groups must be
// a multiple of W.
template<int NT, typename Pixel, typename PixelOrder>
inline void row(int n, const float *k, int in_D, int nb_filters, int groups, Pixel &&pixel, PixelOrder &&order)
{
  auto one = [&](int j, Order o) {
    const float *a[1][NT];
    float       *out[1];
    pixel(j, a[0], out[0]);
    if (o == Order::DepthMajor)
      pixels<NT, Order::DepthMajor, 1>(a, k, in_D, nb_filters, groups, out);
    else
      pixels<NT, Order::TapMajor, 1>(a, k, in_D, nb_filters, groups, out);
  };
  int j = 0;
  while (j < n)
  {
    const Order o = order(j);
    if (j + 1 < n && order(j + 1) == o)
    {
      const float *a[2][NT];
      float       *out[2];
      pixel(j, a[0], out[0]);
      pixel(j + 1, a[1], out[1]);
      if (o == Order::DepthMajor)
        pixels<NT, Order::DepthMajor, 2>(a, k, in_D, nb_filters, groups, out);
      else
        pixels<NT, Order::TapMajor, 2>(a, k, in_D, nb_filters, groups, out);
      j += 2;
    }
    else
    {
      one(j, o);
      ++j;
    }
  }
}
}   // namespace by_filters
}   // namespace layers
}   // namespace sadl
#endif
