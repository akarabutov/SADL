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
#include <cmath>
#include "layer.h"
#if __AVX2__
#include <immintrin.h>
#define SADL_2X2_BY_FILTERS 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define SADL_2X2_BY_FILTERS 1
#endif

namespace sadl
{
namespace layers
{
// ////////////////////////////////////////////////////////////////////////////////////////////////////////
// 2x2
// ////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename T> template<int s_h, int s_w> bool Conv2D<T>::conv2d_2x2_s_by_filters(const Tensor<T> & /*A*/, const Tensor<T> & /*kernel*/)
{
  return false;
}

#if SADL_2X2_BY_FILTERS
namespace detail_2x2
{
// W filters of one output pixel in a vector register. Multiply and add stay
// two operations (no FMA): each lane rounds like the scalar x += a * k.
#if __AVX2__
constexpr int W = 8;
using V         = __m256;
inline V    vzero() { return _mm256_setzero_ps(); }
inline V    vset1(float a) { return _mm256_set1_ps(a); }
inline V    vload(const float *p) { return _mm256_loadu_ps(p); }
inline V    vmuladd(V s, V a, V k) { return _mm256_add_ps(s, _mm256_mul_ps(a, k)); }
inline void vstore(float *p, V v) { _mm256_storeu_ps(p, v); }
#else
constexpr int W = 4;
using V         = __m128;
inline V    vzero() { return _mm_setzero_ps(); }
inline V    vset1(float a) { return _mm_set1_ps(a); }
inline V    vload(const float *p) { return _mm_loadu_ps(p); }
inline V    vmuladd(V s, V a, V k) { return _mm_add_ps(s, _mm_mul_ps(a, k)); }
inline void vstore(float *p, V v) { _mm_storeu_ps(p, v); }
#endif

// Vectors per pixel in the main register block: 2 pixels x 4 vectors, eight
// accumulators.
constexpr int kVectors = 4;

// NV * W filters [f, f + NV * W) of NP pixels: the pixels' inputs a[p][tap]
// (null: the tap is outside the input, its terms are skipped as in the
// scalar code), the kernel k as [tap][d][filter]; out[p] + f gets the sums.
template<int NP, int NV> inline void block(const float *(*a)[4], const float *k, int in_D, int nb_filters, int f, float *const *out)
{
  V s[NP][NV];
  for (int p = 0; p < NP; ++p)
    for (int v = 0; v < NV; ++v)
      s[p][v] = vzero();
  for (int tap = 0; tap < 4; ++tap)
  {
    bool any = false;
    for (int p = 0; p < NP; ++p)
      any |= a[p][tap] != nullptr;
    if (!any)
      continue;
    const float *kt = k + int64_t(tap) * in_D * nb_filters + f;
    if (NP == 1 || (a[0][tap] != nullptr && a[NP - 1][tap] != nullptr))
    {
      // every pixel has the tap (the pixels of a call share their rows; a
      // missing column is only ever the last pixel's)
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
  for (int p = 0; p < NP; ++p)
    for (int v = 0; v < NV; ++v)
      vstore(out[p] + f + v * W, s[p][v]);
}
}   // namespace detail_2x2

// Each output sums its terms in conv2d_2x2_s's order (taps (0,0), (0,1),
// (1,0), (1,1), the depth ascending within each, the taps outside the input
// skipped) with the scalar rounding, so the output is the same bit for bit;
// the vectors hold neighbouring filters of one pixel.
template<> template<int s_h, int s_w> inline bool Conv2D<float>::conv2d_2x2_s_by_filters(const Tensor<float> &A, const Tensor<float> &kernel)
{
  using namespace detail_2x2;
  const int in_H{ A.dims()[1] };
  const int in_W{ A.dims()[2] };
  const int in_D{ A.dims()[3] };
  const int nb_filters{ kernel.dims()[2] };
  if (m_groups != 1 || nb_filters % W != 0 || kernel.dims()[3] != in_D || A.dims()[0] != 1)
    return false;
#if DEBUG_PATH
  std::cout << __PRETTY_FUNCTION__ << std::endl;
#endif
  const size_t k_size = size_t(4) * in_D * nb_filters;
  if (!m_canCacheTransformedKernel || m_kernel2x2.size() != k_size)
  {
    m_kernel2x2.resize(k_size);
    for (int ki = 0; ki < 2; ++ki)
      for (int kj = 0; kj < 2; ++kj)
        for (int filter = 0; filter < nb_filters; ++filter)
          for (int d = 0; d < in_D; ++d)
            m_kernel2x2[(size_t(ki * 2 + kj) * in_D + d) * nb_filters + filter] = kernel(ki, kj, filter, d);
  }
  const float *k = m_kernel2x2.data();

  parallel_rows(0, in_H, s_h, conv_work(m_out, kernel), [&](int im_i) {
    const int oi = im_i / s_h;
    auto taps = [&](int im_j, const float *(&a)[4], float *&out) {
      for (int fi = 0; fi < 2; ++fi)
        for (int fj = 0; fj < 2; ++fj)
        {
          const int ii = im_i + fi, jj = im_j + fj;
          a[fi * 2 + fj] = (ii < in_H && jj < in_W) ? A.addr(0, ii, jj, 0) : nullptr;
        }
      out = &m_out(0, oi, im_j / s_w, 0);
    };
    int im_j = 0;
    for (; im_j + s_w < in_W; im_j += 2 * s_w)
    {
      const float *a[2][4];
      float       *out[2];
      taps(im_j, a[0], out[0]);
      taps(im_j + s_w, a[1], out[1]);
      int f = 0;
      for (; f + kVectors * W <= nb_filters; f += kVectors * W)
        detail_2x2::block<2, kVectors>(a, k, in_D, nb_filters, f, out);
      for (; f < nb_filters; f += W)
        detail_2x2::block<2, 1>(a, k, in_D, nb_filters, f, out);
    }
    for (; im_j < in_W; im_j += s_w)
    {
      const float *a[1][4];
      float       *out[1];
      taps(im_j, a[0], out[0]);
      int f = 0;
      for (; f + kVectors * W <= nb_filters; f += kVectors * W)
        detail_2x2::block<1, kVectors>(a, k, in_D, nb_filters, f, out);
      for (; f < nb_filters; f += W)
        detail_2x2::block<1, 1>(a, k, in_D, nb_filters, f, out);
    }
  });
  return true;
}
#endif

template<typename T> template<int s_h, int s_w> void Conv2D<T>::conv2d_2x2_s_dispatch(const Tensor<T> &A, const Tensor<T> &kernel)
{
  if (conv2d_2x2_s_by_filters<s_h, s_w>(A, kernel))
    return;
#if __AVX2__
#define CONV_MOD8 simd8_conv2d_2x2_s_d
#define CONV_MOD16 simd16_conv2d_2x2_s_d
#define CONV_MOD32 simd32_conv2d_2x2_s_d
#else
#define CONV_MOD8 conv2d_2x2_s_d
#define CONV_MOD16 conv2d_2x2_s_d
#define CONV_MOD32 conv2d_2x2_s_d
#endif

  const int in_D     = A.dims()[3];
  const int cin_by_g = in_D / m_groups;
  switch (cin_by_g)
  {
  case 1:
    conv2d_2x2_s_d<1, s_h, s_w>(A, kernel);
    break;
  case 2:
    conv2d_2x2_s_d<2, s_h, s_w>(A, kernel);
    break;
  case 4:
    conv2d_2x2_s_d<4, s_h, s_w>(A, kernel);
    break;
  case 6:
    conv2d_2x2_s_d<6, s_h, s_w>(A, kernel);
    break;
  case 34:
    conv2d_2x2_s_d<34, s_h, s_w>(A, kernel);
    break;
  case 8:
    CONV_MOD8<8, s_h, s_w>(A, kernel);
    break;
  case 16:
    CONV_MOD16<16, s_h, s_w>(A, kernel);
    break;
  case 24:
    CONV_MOD8<24, s_h, s_w>(A, kernel);
    break;
  case 32:
    CONV_MOD32<32, s_h, s_w>(A, kernel);
    break;
  case 48:
    CONV_MOD16<48, s_h, s_w>(A, kernel);
    break;
  case 64:
    CONV_MOD32<64, s_h, s_w>(A, kernel);
    break;
  case 72:
    // better do 64 and than 8
    CONV_MOD8<72, s_h, s_w>(A, kernel);
    break;
  case 96:
    CONV_MOD32<96, s_h, s_w>(A, kernel);
    break;
  case 112:
    CONV_MOD16<112, s_h, s_w>(A, kernel);
    break;
  case 128:
    CONV_MOD32<128, s_h, s_w>(A, kernel);
    break;
  case 144:
    CONV_MOD16<144, s_h, s_w>(A, kernel);
    break;
  case 160:
    CONV_MOD32<160, s_h, s_w>(A, kernel);
    break;
  case 176:
    CONV_MOD16<176, s_h, s_w>(A, kernel);
    break;
  case 192:
    CONV_MOD32<192, s_h, s_w>(A, kernel);
    break;
  case 272:
    CONV_MOD16<272, s_h, s_w>(A, kernel);
    break;
  case 288:
    CONV_MOD32<288, s_h, s_w>(A, kernel);
    break;
  case 384:
    CONV_MOD32<384, s_h, s_w>(A, kernel);
    break;
  case 480:
    CONV_MOD32<480, s_h, s_w>(A, kernel);
    break;
  default:
    conv2d_2x2_s<s_h, s_w>(A, kernel);
    break;
  }
#undef CONV_MOD8
#undef CONV_MOD16
#undef CONV_MOD32
}

template<typename T> template<int s_h, int s_w> void Conv2D<T>::conv2d_2x2_s(const Tensor<T> &A, const Tensor<T> &kernel)
{
  const int     in_H{ A.dims()[1] };
  const int     in_W{ A.dims()[2] };
  const int     in_D{ A.dims()[3] };
  const int     nb_filters{ kernel.dims()[2] };
  constexpr int k_size_i{ 2 };
  constexpr int k_size_j{ 2 };
  //assert(half_size_i == m_pads[0]);
  //assert(half_size_j == m_pads[1]);
  constexpr int start_h{ 0 };
  constexpr int start_w{ 0 };
#if DEBUG_SIMD && __AVX2__
  std::cout << "\n[WARN] generic version conv2d_2x2_s inD=" << in_D << " outD=" << nb_filters << " s=[" << s_w << ' ' << s_h << "] " << in_H << 'x' << in_W
            << " groups=" << m_groups << " " << (in_D * kernel.dims()[0] * kernel.dims()[1] * nb_filters * (in_H / s_h) * (in_W / s_w)) / (1000 * m_groups)
            << " kMAC" << std::endl;
#endif
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  constexpr int im_nb     = 0;
  const int     shift     = kernel.quantizer + m_q;
  const int     cout_by_g = nb_filters / m_groups;
  const int     cin_by_g  = in_D / m_groups;
  parallel_for(nb_filters, conv_work(m_out, kernel), [&](int filter_lo, int filter_hi) {
  for (int filter = filter_lo; filter < filter_hi; ++filter)
  {
    int offset = (filter / cout_by_g) * cin_by_g;
    for (int im_i = start_h; im_i < in_H; im_i += s_h)
    {
      for (int im_j = start_w; im_j < in_W; im_j += s_w)
      {
        typename ComputationType<T>::type x = 0;
        for (int filter_i = 0; filter_i < k_size_i; ++filter_i)
        {
          // fixed
          for (int filter_j = 0; filter_j < k_size_j; ++filter_j)
          {
            // fixed
            for (int filter_d = 0; filter_d < in_D / m_groups; ++filter_d)
            {
              int ii = im_i + filter_i;
              int jj = im_j + filter_j;
              int ki = filter_i;
              int kj = filter_j;
              if (A.in(im_nb, ii, jj, offset + filter_d))
              {
                x += (typename ComputationType<T>::type) A(im_nb, ii, jj, offset + filter_d) * kernel(ki, kj, filter, filter_d);
                COUNTERS_MAC(kernel(ki, kj, filter, filter_d));
              } else {
                COUNTERS_MAC_NOP(1);
              }
            }
          }
        }
        COUNTERS_ACC(x);
        ComputationType<T>::quantize(x, shift);
        COUNTERS(x);
        SATURATE(x);
        m_out(im_nb, im_i / s_h, im_j / s_w, filter) = static_cast<T>(x);
      }
    }
  }
  });
}

template<typename T> template<int in_D, int s_h, int s_w> void Conv2D<T>::conv2d_2x2_s_d(const Tensor<T> &A, const Tensor<T> &kernel)
{
  const int     in_H{ A.dims()[1] };
  const int     in_W{ A.dims()[2] };
  const int     nb_filters{ kernel.dims()[2] };
  constexpr int k_size_i{ 2 };
  constexpr int k_size_j{ 2 };
  // assert(half_size_i == m_pads[0]);
  // assert(half_size_j == m_pads[1]);
  constexpr int start_h{ 0 };
  constexpr int start_w{ 0 };

#if DEBUG_SIMD && __AVX2__
  std::cout << "\n[WARN] generic version conv2d_2x2_s_d inD=" << in_D << " outD=" << nb_filters << " s=[" << s_w << ' ' << s_h << "] " << in_H << 'x' << in_W
            << " groups=" << m_groups << " " << (in_D * kernel.dims()[0] * kernel.dims()[1] * nb_filters * (in_H / s_h) * (in_W / s_w)) / (1000 * m_groups)
            << " kMAC" << std::endl;
#endif
#if DEBUG_PATH
  std::cout << __PRETTY_FUNCTION__ << std::endl;
#endif

  constexpr int im_nb     = 0;
  const int     shift     = kernel.quantizer + m_q;
  const int     cout_by_g = nb_filters / m_groups;
  const int     cin_by_g  = in_D / m_groups;
  parallel_for(nb_filters, conv_work(m_out, kernel), [&](int filter_lo, int filter_hi) {
  for (int filter = filter_lo; filter < filter_hi; ++filter)
  {
    int offset = (filter / cout_by_g) * cin_by_g;
    for (int im_i = start_h; im_i < in_H; im_i += s_h)
    {
      for (int im_j = start_w; im_j < in_W; im_j += s_w)
      {
        typename ComputationType<T>::type x = 0;
        for (int filter_i = 0; filter_i < k_size_i; ++filter_i)
        {
          // fixed
          for (int filter_j = 0; filter_j < k_size_j; ++filter_j)
          {
            // fixed
            for (int filter_d = 0; filter_d < in_D / m_groups; ++filter_d)
            {
              int ii = im_i + filter_i;
              int jj = im_j + filter_j;
              int ki = filter_i;
              int kj = filter_j;
              if (A.in(im_nb, ii, jj, offset + filter_d))
              {
                x += (typename ComputationType<T>::type) A(im_nb, ii, jj, offset + filter_d) * kernel(ki, kj, filter, filter_d);
                COUNTERS_MAC(kernel(ki, kj, filter, filter_d));
              }
              else
              {
                COUNTERS_MAC_NOP(1);
              }
            }
          }
        }
        COUNTERS_ACC(x);
        ComputationType<T>::quantize(x, shift);
        COUNTERS(x);
        SATURATE(x);
        m_out(im_nb, im_i / s_h, im_j / s_w, filter) = static_cast<T>(x);
      }
    }
  }
  });
}

#if __AVX2__
// ////////////////////////////////////////////////////////////////////////////////////////////////////////
// 2x2
// ////////////////////////////////////////////////////////////////////////////////////////////////////////
template<> template<int in_D, int s_h, int s_w> inline void Conv2D<float>::simd8_conv2d_2x2_s_d(const Tensor<float> &A, const Tensor<float> &kernel)
{
  const int     in_H{ A.dims()[1] };
  const int     in_W{ A.dims()[2] };
  const int     nb_filters{ kernel.dims()[2] };
  constexpr int k_size_i{ 2 };
  constexpr int k_size_j{ 2 };
  // assert(half_size_i == m_pads[0]);
  // assert(half_size_j == m_pads[1]);
  constexpr int start_h{ 0 };
  constexpr int start_w{ 0 };
  constexpr int im_nb     = 0;
  const int     cout_by_g = nb_filters / m_groups;
  const int     cin_by_g  = in_D / m_groups;
  assert((cin_by_g % 8 == 0) && "in_D / m_groups should be aligned to 8.");
  
#if DEBUG_SIMD && __AVX512F__
  if (cin_by_g >= 16)
  {
    std::cout << "\n[WARN] suboptimal SIMD8 version conv2d_2x2_s_d inD=" << in_D << " outD=" << nb_filters << " s=[" << s_w << ' ' << s_h << "] " << in_H << 'x'
              << in_W << " groups=" << m_groups << " "
              << (in_D * kernel.dims()[0] * kernel.dims()[1] * nb_filters * (in_H / s_h) * (in_W / s_w)) / (1000 * m_groups) << " kMAC" << std::endl;
  }
#endif
#if DEBUG_PATH
  std::cout << __PRETTY_FUNCTION__ << std::endl;
#endif

  parallel_for(nb_filters, conv_work(m_out, kernel), [&](int filter_lo, int filter_hi) {
  for (int filter = filter_lo; filter < filter_hi; ++filter)
  {
    int offset = (filter / cout_by_g) * cin_by_g;
    for (int im_i = start_h; im_i < in_H; im_i += s_h)
    {
      for (int im_j = start_w; im_j < in_W; im_j += s_w)
      {
        __m256 sum = _mm256_setzero_ps();

        for (int filter_i = 0; filter_i < k_size_i; ++filter_i)
        {
          for (int filter_j = 0; filter_j < k_size_j; ++filter_j)
          {
            int ii = im_i + filter_i;
            int jj = im_j + filter_j;
            int ki = filter_i;
            int kj = filter_j;

            const float *aptr = A.addr(im_nb, ii, jj, offset);
            const float *kptr = kernel.addr(ki, kj, filter, 0);

            for (int filter_d = 0; filter_d < cin_by_g; filter_d += 8)
            {
              if (A.in(im_nb, ii, jj, offset + filter_d))
              {
                __m256 a = _mm256_load_ps(aptr + filter_d);    // Aligned load
                __m256 k = _mm256_loadu_ps(kptr + filter_d);   // Not always aligned
#if __FMA__
                sum = _mm256_fmadd_ps(a, k, sum);
#else
                sum = _mm256_add_ps(sum, _mm256_mul_ps(a, k));
#endif
              }
            }
          }
        }
        m_out(im_nb, im_i / s_h, im_j / s_w, filter) = sum8_float(sum);
      }
    }
  }
  });
}

#if __AVX512F__
template<> template<int in_D, int s_h, int s_w> inline void Conv2D<float>::simd16_conv2d_2x2_s_d(const Tensor<float> &A, const Tensor<float> &kernel)
{
  const int     in_H{ A.dims()[1] };
  const int     in_W{ A.dims()[2] };
  const int     nb_filters{ kernel.dims()[2] };
  constexpr int k_size_i{ 2 };
  constexpr int k_size_j{ 2 };
  // assert(half_size_i == m_pads[0]);
  // assert(half_size_j == m_pads[1]);
  constexpr int start_h{ 0 };
  constexpr int start_w{ 0 };
  constexpr int im_nb     = 0;
  const int     cout_by_g = nb_filters / m_groups;
  const int     cin_by_g  = in_D / m_groups;
  assert((cin_by_g % 16 == 0) && "in_D / m_groups should be aligned to 16 for AVX512.");
  
#if DEBUG_PATH
  std::cout << __PRETTY_FUNCTION__ << std::endl;
#endif

  for (int filter = 0; filter < nb_filters; ++filter)
  {
    int offset = (filter / cout_by_g) * cin_by_g;
    for (int im_i = start_h; im_i < in_H; im_i += s_h)
    {
      for (int im_j = start_w; im_j < in_W; im_j += s_w)
      {
        __m512 sum = _mm512_setzero_ps();

        for (int filter_i = 0; filter_i < k_size_i; ++filter_i)
        {
          for (int filter_j = 0; filter_j < k_size_j; ++filter_j)
          {
            int ii = im_i + filter_i;
            int jj = im_j + filter_j;
            int ki = filter_i;
            int kj = filter_j;

            const float *aptr = A.addr(im_nb, ii, jj, offset);
            const float *kptr = kernel.addr(ki, kj, filter, 0);

            for (int filter_d = 0; filter_d < cin_by_g; filter_d += 16)
            {
              if (A.in(im_nb, ii, jj, offset + filter_d))
              {
                __m512 a = _mm512_load_ps(aptr + filter_d);    // Aligned load
                __m512 k = _mm512_loadu_ps(kptr + filter_d);   // Not always aligned
#if __FMA__
                sum = _mm512_fmadd_ps(a, k, sum);
#else
                sum = _mm512_add_ps(sum, _mm512_mul_ps(a, k));
#endif
              }
            }
          }
        }
        m_out(im_nb, im_i / s_h, im_j / s_w, filter) = sum16_float(sum);
      }
    }
  }
}
#endif

// int16
template<> template<int in_D, int s_h, int s_w> void Conv2D<int16_t>::simd8_conv2d_2x2_s_d(const Tensor<int16_t> &A, const Tensor<int16_t> &kernel)
{   // should be sse42
  using T = int16_t;
  const int     in_H{ A.dims()[1] };
  const int     in_W{ A.dims()[2] };
  const int     nb_filters{ kernel.dims()[2] };
  constexpr int k_size_i{ 2 };
  constexpr int k_size_j{ 2 };
  // assert(half_size_i == m_pads[0]);
  // assert(half_size_j == m_pads[1]);
  constexpr int start_h{ 0 };
  constexpr int start_w{ 0 };
  constexpr int im_nb     = 0;
  const int     shift     = kernel.quantizer + m_q;
  const int     cout_by_g = nb_filters / m_groups;
  const int     cin_by_g  = in_D / m_groups;
  assert((cin_by_g % 8 == 0) && "in_D / m_groups should be aligned to 8.");
  
#if DEBUG_SIMD && __AVX2__
    if (cin_by_g >= 8)
  {
    std::cout << "\n[WARN] suboptimal SIMD8 version conv2d_2x2_s_d inD=" << in_D << " outD=" << nb_filters << " s=[" << s_w << ' ' << s_h << "] " << in_H << 'x'
              << in_W << " groups=" << m_groups << " "
              << (in_D * kernel.dims()[0] * kernel.dims()[1] * nb_filters * (in_H / s_h) * (in_W / s_w)) / (1000 * m_groups) << " kMAC" << std::endl;
  }
#endif
#if DEBUG_PATH
  std::cout << __PRETTY_FUNCTION__ << std::endl;
#endif

  for (int filter = 0; filter < nb_filters; ++filter)
  {
    int offset = (filter / cout_by_g) * cin_by_g;
    for (int im_i = start_h; im_i < in_H; im_i += s_h)
    {
      for (int im_j = start_w; im_j < in_W; im_j += s_w)
      {
        __m128i sum = _mm_setzero_si128();

        for (int filter_i = 0; filter_i < k_size_i; ++filter_i)
        {
          for (int filter_j = 0; filter_j < k_size_j; ++filter_j)
          {
            int ii = im_i + filter_i;
            int jj = im_j + filter_j;
            int ki = filter_i;
            int kj = filter_j;

            const int16_t *aptr = A.addr(im_nb, ii, jj, offset);
            const int16_t *kptr = kernel.addr(ki, kj, filter, 0);

            for (int filter_d = 0; filter_d < cin_by_g; filter_d += 8)
            {
              if (A.in(im_nb, ii, jj, offset + filter_d))
              {
                __m128i a = _mm_load_si128((const __m128i *)(aptr + filter_d));    // Aligned load
                __m128i k = _mm_loadu_si128((const __m128i *)(kptr + filter_d));   // Not always aligned
                sum = _mm_add_epi32(sum, _mm_madd_epi16(a, k));
              }
            }
          }
        }
        typename ComputationType<T>::type z = (sum32_int16(sum) >> shift);
        SATURATE(z);
        m_out(im_nb, im_i / s_h, im_j / s_w, filter) = static_cast<int16_t>(z);
      }
    }
  }
}

template<> template<int in_D, int s_h, int s_w> void Conv2D<int16_t>::simd16_conv2d_2x2_s_d(const Tensor<int16_t> &A, const Tensor<int16_t> &kernel)
{
  using T = int16_t;
  const int     in_H{ A.dims()[1] };
  const int     in_W{ A.dims()[2] };
  const int     nb_filters{ kernel.dims()[2] };
  constexpr int k_size_i{ 2 };
  constexpr int k_size_j{ 2 };
  constexpr int start_h{ 0 };
  constexpr int start_w{ 0 };
  constexpr int im_nb     = 0;
  const int     shift     = kernel.quantizer + m_q;
  const int     cout_by_g = nb_filters / m_groups;
  const int     cin_by_g  = in_D / m_groups;
  assert((cin_by_g % 16 == 0) && "in_D / m_groups should be aligned to 16.");
  
#if DEBUG_SIMD && __AVX512BW__
  if (cin_by_g >= 16)
  {
    std::cout << "\n[INFO] suboptimal SIMD16 version simd16_conv2d_2x2_s_d inD=" << in_D << " outD=" << nb_filters << " s=[" << s_w << ' ' << s_h << "] "
              << in_H << 'x' << in_W << " groups=" << m_groups << " "
              << (in_D * kernel.dims()[0] * kernel.dims()[1] * nb_filters * (in_H / s_h) * (in_W / s_w)) / (1000 * m_groups) << " kMAC" << std::endl;
  }
#endif
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif

  for (int filter = 0; filter < nb_filters; ++filter)
  {
    int offset = (filter / cout_by_g) * cin_by_g;
    for (int im_i = start_h; im_i < in_H; im_i += s_h)
    {
      for (int im_j = start_w; im_j < in_W; im_j += s_w)
      {
        __m256i sum = _mm256_setzero_si256();

        for (int filter_i = 0; filter_i < k_size_i; ++filter_i)
        {
          for (int filter_j = 0; filter_j < k_size_j; ++filter_j)
          {
            int ii = im_i + filter_i;
            int jj = im_j + filter_j;
            int ki = filter_i;
            int kj = filter_j;

            const int16_t *aptr = A.addr(im_nb, ii, jj, offset);
            const int16_t *kptr = kernel.addr(ki, kj, filter, 0);

            for (int filter_d = 0; filter_d < cin_by_g; filter_d += 16)
            {
              if (A.in(im_nb, ii, jj, offset + filter_d))
              {
                __m256i a = _mm256_load_si256((const __m256i *)(aptr + filter_d));    // Aligned load
                __m256i k = _mm256_loadu_si256((const __m256i *)(kptr + filter_d));   // Not always aligned
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(a, k));
              }
            }
          }
        }
        typename ComputationType<T>::type z = (sum32_int16(sum) >> shift);
        SATURATE(z);
        m_out(im_nb, im_i / s_h, im_j / s_w, filter) = static_cast<int16_t>(z);
      }
    }
  }
}

#if __AVX512BW__
template<> template<int in_D, int s_h, int s_w> void Conv2D<int16_t>::simd32_conv2d_2x2_s_d(const Tensor<int16_t> &A, const Tensor<int16_t> &kernel)
{
  using T = int16_t;
  const int     in_H{ A.dims()[1] };
  const int     in_W{ A.dims()[2] };
  const int     nb_filters{ kernel.dims()[2] };
  constexpr int k_size_i{ 2 };
  constexpr int k_size_j{ 2 };
  constexpr int start_h{ 0 };
  constexpr int start_w{ 0 };
  constexpr int im_nb     = 0;
  const int     shift     = kernel.quantizer + m_q;
  const int     cout_by_g = nb_filters / m_groups;
  const int     cin_by_g  = in_D / m_groups;
  assert((cin_by_g % 32 == 0) && "in_D / m_groups must be divisible by 32 for AVX512.");
  
#if DEBUG_PATH
  std::cout << __PRETTY_FUNCTION__ << std::endl;
#endif

  for (int filter = 0; filter < nb_filters; ++filter)
  {
    int offset = (filter / cout_by_g) * cin_by_g;

    for (int im_i = start_h; im_i < in_H; im_i += s_h)
    {
      for (int im_j = start_w; im_j < in_W; im_j += s_w)
      {
        __m512i sum = _mm512_setzero_si512();

        for (int filter_i = 0; filter_i < k_size_i; ++filter_i)
        {
          for (int filter_j = 0; filter_j < k_size_j; ++filter_j)
          {
            int ii = im_i + filter_i;
            int jj = im_j + filter_j;
            int ki = filter_i;
            int kj = filter_j;

            const int16_t *aptr = A.addr(im_nb, ii, jj, offset);
            const int16_t *kptr = kernel.addr(ki, kj, filter, 0);

            for (int filter_d = 0; filter_d < cin_by_g; filter_d += 32)
            {
              if (A.in(im_nb, ii, jj, offset + filter_d))
              {
                __m512i a = _mm512_load_si512((const __m512i *) (aptr + filter_d));    // Aligned load
                __m512i k = _mm512_loadu_si512((const __m512i *) (kptr + filter_d));   // Not always aligned
                sum       = _mm512_add_epi32(sum, _mm512_madd_epi16(a, k));
              }
            }
          }
        }
        typename ComputationType<int32_t>::type z = (_mm512_reduce_add_epi32(sum) >> shift);
        COUNTERS(z);
        SATURATE(z);
        m_out(im_nb, im_i / s_h, im_j / s_w, filter) = static_cast<T>(z);
      }
    }
  }
}
#endif
#endif
}   // namespace layers
}   // namespace sadl
