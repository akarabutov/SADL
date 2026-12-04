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
#include <algorithm>
#include <cstdint>
#include <type_traits>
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

// The distance between two taps in a repacked kernel: one cache line more
// than the taps' size, so that the taps of one depth do not fall in the
// same cache sets (at depth 128 x 128 filters they are 64 KB apart, the
// period of a 256 KB 4-way L2 and of the L1).
inline int64_t tap_stride(int in_D, int nb_filters) { return int64_t(in_D) * nb_filters + 16; }

// kernel [ki][kj][filter][depth] as [tap][depth][filter] in `packed`, taps
// tap_stride() apart; when `cached` (the kernel is a constant), only the
// first time.
inline const float *repack(const Tensor<float> &kernel, std::vector<float> &packed, bool cached)
{
  const int    k_h = kernel.dims()[0], k_w = kernel.dims()[1], nb_filters = kernel.dims()[2], in_D = kernel.dims()[3];
  const size_t n   = size_t(k_h) * k_w * size_t(tap_stride(in_D, nb_filters));
  if (!cached || packed.size() != n)
  {
    packed.resize(n);
    for (int ki = 0; ki < k_h; ++ki)
      for (int kj = 0; kj < k_w; ++kj)
        for (int filter = 0; filter < nb_filters; ++filter)
          for (int d = 0; d < in_D; ++d)
            packed[size_t(ki * k_w + kj) * size_t(tap_stride(in_D, nb_filters)) + size_t(d) * nb_filters + filter] = kernel(ki, kj, filter, d);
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
//
// Only the terms of taps [t0, t1) and depths [d0, d1), a run of the order's
// sequence of terms: the sums start at 0 when `first`, else from out[p] + f
// where the previous run left them, so that a sum split in runs is the same.
// Depth-major runs take every tap (t0 = 0, t1 = NT). Without R, every term
// (the bounds are constants then: runtime ones make the loops slower).
template<int NT, Order O, int NP, int NV, bool R = false>
inline void block(const float *const (&a)[NP][NT], const float *k, int in_D, int nb_filters, int f, float *const (&out)[NP], int t0_ = 0,
                  int t1_ = NT, int d0_ = 0, int d1_ = 0, bool first_ = true)
{
  const int  t0 = R ? t0_ : 0, t1 = R ? t1_ : NT, d0 = R ? d0_ : 0, d1 = R ? d1_ : in_D;
  const bool first = R ? first_ : true;
  V          s[NP][NV];
  for (int p = 0; p < NP; ++p)
    for (int v = 0; v < NV; ++v)
      s[p][v] = first ? vzero() : vload(out[p] + f + v * W);
  const int64_t tstride = tap_stride(in_D, nb_filters);
  if (O == Order::DepthMajor)
  {
    for (int d = d0; d < d1; ++d)
    {
      for (int tap = 0; tap < NT; ++tap)
      {
        const float *kd = k + tap * tstride + int64_t(d) * nb_filters + f;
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
    for (int tap = t0; tap < t1; ++tap)
    {
      bool all = true;
      for (int p = 0; p < NP; ++p)
        all = all && a[p][tap] != nullptr;
      const float *kt = k + tap * tstride + f;
      if (all)
      {
        for (int d = d0; d < d1; ++d)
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
          for (int d = d0; d < d1; ++d)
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

// The runs of a row's sums (block): a filter block's part of the kernel for
// a run fits in the L1 (32 KB) and serves every pixel of the row before the
// next run. Depth-major: all the taps of kRunDepthMajor depths (9 KB for a
// 3x3 kernel); tap-major: kRunTapMajor depths of one tap (8 KB).
constexpr int kRunDepthMajor = 64 / W;
constexpr int kRunTapMajor   = 512 / W;
// The kernel size (of a group) up to which a row goes pixel by pixel instead.
constexpr int64_t kSmallKernel = 128 * 1024;

// The n output pixels of a row. pixel(j, a, out) fills pixel j's taps (the
// input at depth 0) and output; order(j) is its scalar kernel's order.
// Neighbouring pixels of one order go in pairs. nb_filters / groups must be
// a multiple of W.
//
// With a large kernel (a 3x3 convolution of depth 128 to 128 filters: 590 KB,
// more than a 256 KB L2), the filter blocks and the runs (kRunDepthMajor)
// are the outer loops and the pixels the inner one, so that a run's part of
// the kernel stays in the L1 for the whole row. With a small one, pixel by
// pixel. Each output's sum is the same whatever the loop order.
template<int NT, typename Pixel, typename PixelOrder>
inline void row(int n, const float *k, int in_D, int nb_filters, int groups, Pixel &&pixel, PixelOrder &&order)
{
  const int cout = nb_filters / groups;
  if (int64_t(NT) * in_D * cout * sizeof(float) <= kSmallKernel)
  {
    // a small kernel: pair by pair, whole sums, the pixels' input staying in
    // the L1 for all the filters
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
    return;
  }
  // a large kernel: every pixel's taps first, then run by run
  struct Px
  {
    const float *a[NT];
    float       *out;
    Order        o;
  };
  thread_local std::vector<Px> px;
  px.resize(n);
  for (int j = 0; j < n; ++j)
  {
    pixel(j, px[j].a, px[j].out);
    px[j].o = order(j);
  }
  // the runs of each order: depth-major, run r = depths [r * kRunDepthMajor,
  // ...) of every tap; tap-major, run r = tap r / nd, depths
  // [(r % nd) * kRunTapMajor, ...)
  const int nd_dm   = (in_D + kRunDepthMajor - 1) / kRunDepthMajor;
  const int nd_tm   = (in_D + kRunTapMajor - 1) / kRunTapMajor;
  const int runs_tm = NT * nd_tm;
  // NP pixels from j: run r of filters [f, f + NV * W) of group g
  auto unit = [&](auto np, auto nv, int j, int g, int f, int r) {
    constexpr int NP = decltype(np)::value, NV = decltype(nv)::value;
    const bool    dm = px[j].o == Order::DepthMajor;
    if (r >= (dm ? nd_dm : runs_tm))
      return;
    const float *a[NP][NT];
    float       *out[NP];
    for (int p = 0; p < NP; ++p)
    {
      for (int tap = 0; tap < NT; ++tap)
        a[p][tap] = px[j + p].a[tap] != nullptr ? px[j + p].a[tap] + int64_t(g) * in_D : nullptr;
      out[p] = px[j + p].out;
    }
    if (dm)
    {
      const int d0 = r * kRunDepthMajor;
      block<NT, Order::DepthMajor, NP, NV, true>(a, k, in_D, nb_filters, f, out, 0, NT, d0, std::min(in_D, d0 + kRunDepthMajor), r == 0);
    }
    else
    {
      const int t = r / nd_tm, d0 = (r % nd_tm) * kRunTapMajor;
      block<NT, Order::TapMajor, NP, NV, true>(a, k, in_D, nb_filters, f, out, t, t + 1, d0, std::min(in_D, d0 + kRunTapMajor), r == 0);
    }
  };
  auto all_pixels = [&](auto nv, int g, int f, int r) {
    int j = 0;
    while (j < n)
    {
      // neighbouring pixels of one order go in pairs
      if (j + 1 < n && px[j + 1].o == px[j].o)
      {
        unit(std::integral_constant<int, 2>{}, nv, j, g, f, r);
        j += 2;
      }
      else
      {
        unit(std::integral_constant<int, 1>{}, nv, j, g, f, r);
        ++j;
      }
    }
  };
  const int runs = std::max(nd_dm, runs_tm);
  for (int g = 0; g < groups; ++g)
  {
    int       f     = g * cout;
    const int f_end = f + cout;
    for (; f + kVectors * W <= f_end; f += kVectors * W)
      for (int r = 0; r < runs; ++r)
        all_pixels(std::integral_constant<int, kVectors>{}, g, f, r);
    for (; f < f_end; f += W)
      for (int r = 0; r < runs; ++r)
        all_pixels(std::integral_constant<int, 1>{}, g, f, r);
  }
}
}   // namespace by_filters
}   // namespace layers
}   // namespace sadl
#endif
