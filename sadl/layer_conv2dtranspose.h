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
#include <cmath>
#if __AVX2__
#include <immintrin.h>
#endif

#include "layer.h"
#include "layer_conv2d_by_filters.h"

namespace sadl
{
namespace layers
{
template<typename T> class Conv2DTranspose : public Layer<T>
{
public:
  using Layer<T>::Layer;
  using Layer<T>::m_out;   // to avoid this->
  using Layer<T>::m_initDone;

  virtual bool apply(std::vector<Tensor<T> *> &in) override;
  virtual bool init(const std::vector<Tensor<T> *> &in) override;

protected:
  virtual bool loadInternal(std::istream &file, Version /*v*/) override;
  Dimensions   m_strides;
  Dimensions   m_pads;
  Dimensions   m_out_pads;
  int          m_q = 0;
  // should never be used
  void conv2dtranspose(int nb_filters, int in_D, const Tensor<T> &A, const Tensor<T> &kernel);
  void conv2dtranspose_2x2(int nb_filters, int in_D, const Tensor<T> &A, const Tensor<T> &kernel);
  // float, several filters at once (layer_conv2d_by_filters.h), each output
  // the same as conv2dtranspose's or conv2dtranspose_2x2's; false if it does
  // not apply
  bool           conv2dtranspose_by_filters(const Tensor<T> &A, const Tensor<T> &kernel);
  std::vector<T> m_kernelByFilters;
#if __AVX2__
  template<int in_D> void conv2dtranspose_simd256(int nb_filters, const Tensor<T> &A, const Tensor<T> &kernel);
  template<int in_D> void conv2dtranspose_2x2_simd256(int nb_filters, const Tensor<T> &A, const Tensor<T> &kernel);
#endif
#if __AVX512F__
  template<int in_D> void conv2dtranspose_simd512(int nb_filters, const Tensor<T> &A, const Tensor<T> &kernel);
  template<int in_D> void conv2dtranspose_2x2_simd512(int nb_filters, const Tensor<T> &A, const Tensor<T> &kernel);
#endif
  using T2 = typename ComputationType<T>::type;
  Tensor<T2> m_tempo;
  DUMP_MODEL_EXT;
};

// assume data in in[0] and kernel in in[1]
// data [batch, in_height, in_width, in_channels]
// kernel [filter_height, filter_width, in_channels, out_channels]
template<typename T> bool Conv2DTranspose<T>::apply(std::vector<Tensor<T> *> &in)
{
  auto scope = makeLayerExecutionScope(m_out, in);
  assert(in.size() == 2);
  assert(in[0]->dims().size() == 4);
  assert(in[1]->dims().size() == 4);
  const Tensor<T> &A      = *in[0];
  const Tensor<T> &kernel = *in[1];
  m_out.quantizer         = A.quantizer - m_q;

  assert(m_out.quantizer >= 0);
  assert(kernel.quantizer + m_q >= 0);

  const int nb_filters{ m_out.dims()[3] };   // kernel.dims()[2] };
                                             //   int       in_H{ A.dims()[1] };
                                             //   int       in_W{ A.dims()[2] };
  const int in_D{ A.dims()[3] };
  // const int half_size{ kernel.dims()[0] / 2 };
  // const int top{ m_pads[0] };
  // const int left{ m_pads[1] };
  // int       start_h{ half_size - top };
  // int       start_w{ half_size - left };
  if (conv2dtranspose_by_filters(A, kernel))
    return true;
  if (in[1]->dims()[0] ==2)
  {
#if __AVX512F__
    switch (in_D)
    {
    case 32:
      conv2dtranspose_2x2_simd512<32>(nb_filters, A, kernel);
      break;
    case 64:
      conv2dtranspose_2x2_simd512<64>(nb_filters, A, kernel);
      break;
    case 128:
      conv2dtranspose_2x2_simd512<128>(nb_filters, A, kernel);
      break;
    case 192:
      conv2dtranspose_2x2_simd512<192>(nb_filters, A, kernel);
      break;
    case 256:
      conv2dtranspose_2x2_simd512<256>(nb_filters, A, kernel);
      break;
    default:
      conv2dtranspose_2x2(nb_filters, in_D, A, kernel);
    }
#elif __AVX2__
    switch (in_D)
    {
    case 32:
      conv2dtranspose_2x2_simd256<32>(nb_filters, A, kernel);
      break;
    case 64:
      conv2dtranspose_2x2_simd256<64>(nb_filters, A, kernel);
      break;
    case 128:
      conv2dtranspose_2x2_simd256<128>(nb_filters, A, kernel);
      break;
    case 192:
      conv2dtranspose_2x2_simd256<192>(nb_filters, A, kernel);
      break;
    case 256:
      conv2dtranspose_2x2_simd256<256>(nb_filters, A, kernel);
      break;
    default:
      conv2dtranspose_2x2(nb_filters, in_D, A, kernel);
    }
#else
    conv2dtranspose_2x2(nb_filters, in_D, A, kernel);
#endif
    return true;
  }

#if __AVX512F__
  switch (in_D)
  {
  case 32:
    conv2dtranspose_simd512<32>(nb_filters, A, kernel);
    break;
  case 64:
    conv2dtranspose_simd512<64>(nb_filters, A, kernel);
    break;
  case 128:
    conv2dtranspose_simd512<128>(nb_filters, A, kernel);
    break;
  case 192:
    conv2dtranspose_simd512<192>(nb_filters, A, kernel);
    break;
  case 256:
    conv2dtranspose_simd512<256>(nb_filters, A, kernel);
    break;
  default:
    conv2dtranspose(nb_filters, in_D, A, kernel);
  }
#elif __AVX2__
  switch (in_D)
  {
  case 16:
    conv2dtranspose_simd256<16>(nb_filters, A, kernel);
    break;
  case 32:
    conv2dtranspose_simd256<32>(nb_filters, A, kernel);
    break;
  case 64:
    conv2dtranspose_simd256<64>(nb_filters, A, kernel);
    break;
  case 128:
    conv2dtranspose_simd256<128>(nb_filters, A, kernel);
    break;
  case 192:
    conv2dtranspose_simd256<192>(nb_filters, A, kernel);
    break;
  case 256:
    conv2dtranspose_simd256<256>(nb_filters, A, kernel);
    break;
  default:
    conv2dtranspose(nb_filters, in_D, A, kernel);
  }
#else
  conv2dtranspose(nb_filters, in_D, A, kernel);
#endif
  return true;
}

// data [batch, in_height, in_width, in_channels]
// kernel [filter_height, filter_width, in_channels, out_channels]
template<typename T> bool Conv2DTranspose<T>::init(const std::vector<Tensor<T> *> &in)
{
  if (in.size() != 2)
    return false;
  SADL_DBG(std::cout << "  - input conv2dtranspose: " << in[0]->dims() << ' ' << in[1]->dims() << std::endl);
  if (in[0]->dims().size() != 4)
    return false;
  if (in[1]->dims().size() != 4)
    return false;
  if (in[1]->dims()[0] != in[1]->dims()[1])
    return false;

  // The spatial dimensions of a convolutional kernel must be 2, 3, 4 or 5
  if ((in[1]->dims()[0] != 2) && (in[1]->dims()[0] != 3) && (in[1]->dims()[0] != 4) && (in[1]->dims()[0] != 5))
    return false;

  if (!((in[1]->dims()[0] == 2 && m_pads[1] == 0 && m_out_pads[1] == 0) ||(in[1]->dims()[0] == 3 && m_pads[1] == 1 && m_out_pads[1] == 1) || (in[1]->dims()[0] == 4 && m_pads[1] == 1 && m_out_pads[1] == 0)
        || (in[1]->dims()[0] == 5 && m_pads[1] == 2 && m_out_pads[1] == 1)))
  {
    return false;
  }
  Dimensions dim;
  dim.resize(4);
  dim[0] = in[0]->dims()[0];
  dim[1] = m_strides[1] * (in[0]->dims()[1] - 1) + m_out_pads[0] + ((in[1]->dims()[0] - 1) * 1 + 1) - (m_pads[0] + m_pads[2]);
  dim[2] = m_strides[2] * (in[0]->dims()[2] - 1) + m_out_pads[1] + ((in[1]->dims()[1] - 1) * 1 + 1) - (m_pads[1] + m_pads[3]);
  dim[3] = in[1]->dims()[2];
  m_out.resize(dim);
  SADL_DBG(std::cout << "  - output Conv2DTranspose: " << m_out.dims() << std::endl);
  // init tempo
  int half_size = (in[1]->dims()[0] - 1) / 2;
  if (in[1]->dims()[0] == 2)
  {
      half_size = (in[1]->dims()[0]) / 2;
  }

  dim[1] += half_size * 2;
  dim[2] += half_size * 2;
  m_tempo.resize(dim);
  m_tempo.acquire(0);
  m_initDone = true;
  return true;
}

template<typename T> bool Conv2DTranspose<T>::loadInternal(std::istream &file, Version /*v*/)
{
  int32_t x = 0;
  file.read((char *) &x, sizeof(x));
  if (x <= 0 || x > Dimensions::MaxDim)
  {
    std::cerr << "[ERROR] invalid nb of dimensions: " << x << std::endl;
    return false;
  }
  m_strides.resize(x);
  for (int k = 0; k < m_strides.size(); ++k)
  {
    file.read((char *) &x, sizeof(x));
    m_strides[k] = x;
  }
  if (m_strides.size() == 2)
  {
    m_strides = Dimensions({ 1, m_strides[0], m_strides[1], 1 });
  }
  if (m_strides.size() != 4)
  {
    std::cerr << "[ERROR] invalid strides: " << m_strides.size() << std::endl;
    return false;
  }
  if (m_strides[0] != 1)
  {
    std::cerr << "[ERROR] invalid strides[0]: " << m_strides[0] << std::endl;
    return false;
  }
  if (m_strides[3] != 1)
  {
    std::cerr << "[ERROR] invalid strides[3]: " << m_strides[3] << std::endl;
    return false;
  }
  if (m_strides[1] != 2 || m_strides[2] != 2)
  {
    std::cerr << "[ERROR] stride not 2: to check " << m_strides << std::endl;
    return false;
  }
  SADL_DBG(std::cout << "  - strides: " << m_strides << std::endl);

  file.read((char *) &x, sizeof(x));
  if (x <= 0 || x > Dimensions::MaxDim)
  {
    std::cerr << "[ERROR] invalid nb of dimensions: " << x << std::endl;
    return false;
  }
  m_pads.resize(x);
  for (int k = 0; k < m_pads.size(); ++k)
  {
    file.read((char *) &x, sizeof(x));
    m_pads[k] = x;
    if (x != 0 && x != 1 && x != 2)
    {
      std::cerr << "[ERROR] pads values not supported: " << x << std::endl;
      return false;
    }
  }
  SADL_DBG(std::cout << "  - pads: " << m_pads << std::endl);

  file.read((char *) &x, sizeof(x));
  if (x <= 0 || x > Dimensions::MaxDim)
  {
    std::cerr << "[ERROR] invalid nb of dimensions: " << x << std::endl;
    return false;
  }
  m_out_pads.resize(x);
  for (int k = 0; k < m_out_pads.size(); ++k)
  {
    file.read((char *) &x, sizeof(x));
    m_out_pads[k] = x;
    if (x != 0 && x != 1)
    {
      std::cerr << "[ERROR] output pads values not supported: " << x << std::endl;
      return false;
    }
  }
  SADL_DBG(std::cout << "  - out_pads: " << m_out_pads << std::endl);

  {
    file.read((char *) &m_q, sizeof(m_q));
    SADL_DBG(std::cout << "  - q: " << m_q << std::endl);
  }

  return true;
}

// should never be used for perf reasons
template<typename T> void Conv2DTranspose<T>::conv2dtranspose(int nb_filters, int in_D, const Tensor<T> &A, const Tensor<T> &kernel)
{
#if DEBUG_SIMD && __AVX2__
  const int in_H{ A.dims()[1] };
  const int in_W{ A.dims()[2] };
  std::cout << "\n[WARN] debug generic version convtranspose inD=" << in_D << " outD=" << nb_filters <<
    //" s=[" << s_w << ' ' << s_h << "] "
    in_H << 'x' << in_W << " " <<
    // << in_D * kernel.dims()[0] * kernel.dims()[1] * nb_filters * (in_H /) * (in_W / s_w) / 1000 << " kMAC"
    std::endl;
#endif
  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  int           kernel_size = kernel.dims()[0];
  int           half_size   = (kernel.dims()[0] - 1) / 2;
  constexpr int sw          = 2;
  constexpr int sh          = 2;

  const int shift = kernel.quantizer + m_q;
  const int out_h = m_out.dims()[1];
  const int out_w = m_out.dims()[2];
  m_tempo.fill(T2{});
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  // Each input pixel (i1, j1) scatters into the rows ii = 2 i1 + ki of
  // m_tempo. Here each row ii gathers what reaches it instead, from the input
  // rows and columns in ascending order -- the order in which a scatter over
  // the input pixels adds to it -- so a row can be computed by one thread and
  // every sum is the same.
  const int tempo_h = m_tempo.dims()[1];
  parallel_rows(0, tempo_h, 1, conv_work(m_out, kernel), [&](int ii)
  {
    const int first = ii - kernel_size + 1 > 0 ? ((ii - kernel_size + 1 + sh - 1) / sh) * sh : 0;
    for (int im_i = first; im_i <= ii && im_i < out_h; im_i += sh)
    {
      const int ki = ii - im_i;
      const int i1 = im_i / sh;
      for (int im_j = 0; im_j < out_w; im_j += sw)
      {
        const int j1 = im_j / sw;
        assert(A.in(im_nb, i1, j1, 0));
        for (int kj = 0; kj < kernel_size; ++kj)
        {
          // fixed
          const int jj = im_j + kj;
          for (int filter = 0; filter < nb_filters; ++filter)
          {
            T2 s{};
            for (int filter_d = 0; filter_d < in_D; ++filter_d)
            {
              s += A(im_nb, i1, j1, filter_d) * kernel(ki, kj, filter, filter_d);
              COUNTERS_MAC(kernel(ki, kj, filter, filter_d));
            }
            m_tempo(im_nb, ii, jj, filter) += s;
          }
        }
      }
    }
  });
  parallel_rows(0, out_h, 1, static_cast<int64_t>(m_out.size()), [&](int im_i)
  {
    for (int im_j = 0; im_j < out_w; ++im_j)
    {
      for (int filter = 0; filter < nb_filters; ++filter)
      {
        auto x = m_tempo(im_nb, im_i + half_size, im_j + half_size, filter);
        COUNTERS_ACC(x);
        ComputationType<T>::quantize(x, shift);
        COUNTERS(x);
        SATURATE(x);
        m_out(im_nb, im_i, im_j, filter) = static_cast<T>(x);
      }
    }
  });
}

// should never be used for perf reasons
template<typename T> void Conv2DTranspose<T>::conv2dtranspose_2x2(int nb_filters, int in_D, const Tensor<T> &A, const Tensor<T> &kernel)
{
#if DEBUG_SIMD && __AVX2__
  const int in_H{ A.dims()[1] };
  const int in_W{ A.dims()[2] };
  std::cout << "\n[WARN] debug generic version convtranspose inD=" << in_D << " outD=" << nb_filters <<
    //" s=[" << s_w << ' ' << s_h << "] "
    in_H << 'x' << in_W << " " <<
    // << in_D * kernel.dims()[0] * kernel.dims()[1] * nb_filters * (in_H /) * (in_W / s_w) / 1000 << " kMAC"
    std::endl;
#endif

  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  constexpr int sw        = 2;
  constexpr int sh        = 2;

  const int shift = kernel.quantizer + m_q;
  const int out_h = m_out.dims()[1];
  const int out_w = m_out.dims()[2];
  m_tempo.fill(T2{});
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  // Every output is one sum of its own: a row of them per thread.
  parallel_rows(0, out_h, 1, conv_work(m_out, kernel), [&](int im_i)
  {
    const int i = im_i % 2;   // the kernel row
    for (int filter = 0; filter < nb_filters; ++filter)
    {
      for (int im_j = 0; im_j < out_w; im_j += 1)
      {
        const int j  = im_j % 2;   // the kernel column
        const int i1 = im_i / sh;
        const int j1 = im_j / sw;
        assert(A.in(im_nb, i1, j1, 0));
        T2        s{};
        for (int filter_d = 0; filter_d < in_D; ++filter_d)
        {
          s += A(im_nb, i1, j1, filter_d) * kernel(i, j, filter, filter_d);
          COUNTERS_MAC(kernel(i, j, filter, filter_d));
        }
        m_tempo(im_nb, im_i, im_j, filter)= s;
      }
      for (int im_j = 0; im_j < out_w; ++im_j)
      {
        auto x = m_tempo(im_nb, im_i, im_j, filter);
        COUNTERS_ACC(x);
        ComputationType<T>::quantize(x, shift);
        COUNTERS(x);
        SATURATE(x);
        m_out(im_nb, im_i, im_j, filter) = static_cast<T>(x);
      }
    }
  });
}

template<typename T> bool Conv2DTranspose<T>::conv2dtranspose_by_filters(const Tensor<T> & /*A*/, const Tensor<T> & /*kernel*/)
{
  return false;
}

#if SADL_CONV_BY_FILTERS
// Each output gets the terms of conv2dtranspose (or conv2dtranspose_2x2) in
// the same order with the same rounding, so it is the same bit for bit:
// - kernel 2: one sum over the depth, out(i, j) = sum_d A(i/2, j/2, d) k(i%2, j%2, d);
// - kernels 3 to 5: out(i, j) = m_tempo(i + half, j + half), which starts at
//   0 and then adds, input rows then columns ascending, each reaching input
//   pixel's sum over the depth.
// Pixels j and j + 2 use the same kernel taps: they go in pairs.
template<> inline bool Conv2DTranspose<float>::conv2dtranspose_by_filters(const Tensor<float> &A, const Tensor<float> &kernel)
{
  using namespace by_filters;
  const int k_size     = kernel.dims()[0];
  const int nb_filters = m_out.dims()[3];
  const int in_D       = A.dims()[3];
  const int out_h      = m_out.dims()[1];
  const int out_w      = m_out.dims()[2];
  if (A.dims()[0] != 1 || kernel.dims()[1] != k_size || kernel.dims()[2] != nb_filters || kernel.dims()[3] != in_D || nb_filters % W != 0)
    return false;
  if (k_size < 2 || k_size > 5 || m_strides[1] != 2 || m_strides[2] != 2 || (out_h + 1) / 2 > A.dims()[1] || (out_w + 1) / 2 > A.dims()[2])
    return false;
#if DEBUG_PATH
  std::cout << __PRETTY_FUNCTION__ << std::endl;
#endif
  const float  *k          = repack(kernel, m_kernelByFilters, false);
  const int64_t tap_stride = int64_t(in_D) * nb_filters;
  if (k_size == 2)
  {
    parallel_rows(0, out_h, 1, conv_work(m_out, kernel), [&](int oi) {
      const int i1 = oi / 2;
      for (int par = 0; par < 2; ++par)
      {
        const float *kt = k + ((oi % 2) * 2 + par) * tap_stride;
        int          oj = par;
        for (; oj + 2 < out_w; oj += 4)
        {
          const float *a[2][1] = { { A.addr(0, i1, oj / 2, 0) }, { A.addr(0, i1, oj / 2 + 1, 0) } };
          float       *out[2]  = { &m_out(0, oi, oj, 0), &m_out(0, oi, oj + 2, 0) };
          pixels<1, Order::TapMajor, 2>(a, kt, in_D, nb_filters, 1, out);
        }
        for (; oj < out_w; oj += 2)
        {
          const float *a[1][1] = { { A.addr(0, i1, oj / 2, 0) } };
          float       *out[1]  = { &m_out(0, oi, oj, 0) };
          pixels<1, Order::TapMajor, 1>(a, kt, in_D, nb_filters, 1, out);
        }
      }
    });
    return true;
  }
  const int half = (k_size - 1) / 2;
  // The input pixels reaching m_tempo row or column t = o + half, ascending:
  // m = 2 * index, tap = t - m; at most 3 for a kernel of 5.
  auto reaching = [&](int o, int n_out, int(&index)[3], int(&tap)[3]) {
    const int t = o + half;
    int       n = 0;
    for (int m = std::max(0, t - k_size + 1); m <= t && m < n_out; ++m)
      if (m % 2 == 0)
      {
        index[n] = m / 2;
        tap[n]   = t - m;
        ++n;
      }
    return n;
  };
  parallel_rows(0, out_h, 1, conv_work(m_out, kernel), [&](int oi) {
    int       ri[3], rk[3];
    const int nr = reaching(oi, out_h, ri, rk);
    std::vector<float> sums(2 * size_t(nb_filters));
    for (int par = 0; par < 2; ++par)
    {
      for (int oj = par; oj < out_w;)
      {
        int       cj[2][3], ck[2][3];
        const int nc   = reaching(oj, out_w, cj[0], ck[0]);
        bool      pair = oj + 2 < out_w && reaching(oj + 2, out_w, cj[1], ck[1]) == nc;
        for (int c = 0; pair && c < nc; ++c)
          pair = ck[1][c] == ck[0][c];
        const int np     = pair ? 2 : 1;
        float    *out[2] = { &m_out(0, oi, oj, 0), pair ? &m_out(0, oi, oj + 2, 0) : nullptr };
        for (int p = 0; p < np; ++p)
          for (int f = 0; f < nb_filters; f += W)
            vstore(out[p] + f, vzero());
        for (int r = 0; r < nr; ++r)
        {
          for (int c = 0; c < nc; ++c)
          {
            const float *kt = k + (rk[r] * k_size + ck[0][c]) * tap_stride;
            if (pair)
            {
              const float *a[2][1] = { { A.addr(0, ri[r], cj[0][c], 0) }, { A.addr(0, ri[r], cj[1][c], 0) } };
              float       *s[2]    = { sums.data(), sums.data() + nb_filters };
              pixels<1, Order::TapMajor, 2>(a, kt, in_D, nb_filters, 1, s);
            }
            else
            {
              const float *a[1][1] = { { A.addr(0, ri[r], cj[0][c], 0) } };
              float       *s[1]    = { sums.data() };
              pixels<1, Order::TapMajor, 1>(a, kt, in_D, nb_filters, 1, s);
            }
            for (int p = 0; p < np; ++p)
              for (int f = 0; f < nb_filters; f += W)
                vstore(out[p] + f, vadd(vload(out[p] + f), vload(sums.data() + p * nb_filters + f)));
          }
        }
        oj += 2 * np;
      }
    }
  });
  return true;
}
#endif

#if __AVX2__
template<>
template<int in_D>
void Conv2DTranspose<float>::conv2dtranspose_2x2_simd256(int nb_filters, const Tensor<float> &A, const Tensor<float> &kernel) 
{
  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  assert(in_D % 8 == 0);   // Should be used with mod8 filters.
  constexpr int sw = 2;
  constexpr int sh = 2;

  const int out_h = m_out.dims()[1];
  const int out_w = m_out.dims()[2];
  m_tempo.fill(T2{});
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  int i, j;
  for (int filter = 0; filter < nb_filters; ++filter)
  {
    i = 0;
    for (int im_i = 0; im_i < out_h; im_i += 1)
    {
      j = 0;
      for (int im_j = 0; im_j < out_w; im_j += 1)
      {
        const int i1 = im_i / sh;
        const int j1 = im_j / sw;
        assert(A.in(im_nb, i1, j1, 0));
        __m256 s          = _mm256_setzero_ps();
        const float *kptr = kernel.addr(i, j, filter, 0);
        const float *aptr = A.addr(im_nb, i1, j1, 0);
        for (int filter_d = 0; filter_d < in_D; filter_d += 8)
        {
          const __m256 k0 = _mm256_loadu_ps(kptr + filter_d);    // not always aligned
          const __m256 a0 = _mm256_load_ps(aptr + filter_d);
#if __FMA__
          s               = _mm256_fmadd_ps(k0, a0, s);
#else
          const __m256 m0 = _mm256_mul_ps(k0, a0);
          s               = _mm256_add_ps(s, m0);
#endif
        }
        m_tempo(im_nb, im_i, im_j, filter) = sum8_float(s);
        j++;
        if (j>1) j=0;
      }
      i++;
      if (i>1) i=0;
    }
    for (int im_i = 0; im_i < out_h; ++im_i)
    {
      for (int im_j = 0; im_j < out_w; ++im_j)
      {
        auto x = m_tempo(im_nb, im_i, im_j, filter);
        m_out(im_nb, im_i, im_j, filter) = x;
      }
    }
  }
}

template<> 
template<int in_D>
void Conv2DTranspose<int16_t>::conv2dtranspose_2x2_simd256(int nb_filters, const Tensor<int16_t> &A, const Tensor<int16_t> &kernel) 
{
  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  assert(in_D % 16 == 0);   // Should be used with mod16 filters.
  using T = int16_t;
  constexpr int sw = 2;
  constexpr int sh = 2;

  const int out_h = m_out.dims()[1];
  const int out_w = m_out.dims()[2];
  m_tempo.fill(T2{});
  const int shift = kernel.quantizer + m_q;
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  int i, j;
  for (int filter = 0; filter < nb_filters; ++filter)
  {
    i = 0;
    for (int im_i = 0; im_i < out_h; im_i += 1)
    {
      j = 0;
      for (int im_j = 0; im_j < out_w; im_j += 1)
      {
         [[maybe_unused]] const int i1 = im_i / sh;
         [[maybe_unused]] const int j1 = im_j / sw;
        assert(A.in(im_nb, i1, j1, 0));
        __m256i s            = _mm256_setzero_si256();
        const T *kptr        = kernel.addr(i, j, filter, 0);
        const T *aptr        = A.addr(im_nb, i1, j1, 0);
        for (int filter_d = 0; filter_d < in_D; filter_d += 16)
        {
          const __m256i k0   = _mm256_loadu_si256((__m256i *) (kptr + filter_d));    // not always aligned
          const __m256i a0   = _mm256_load_si256((__m256i *) (aptr + filter_d));
          const __m256i mad0 = _mm256_madd_epi16(k0, a0); // res in si32
          s                  = _mm256_add_epi32(s, mad0);
        }
        m_tempo(im_nb, im_i, im_j, filter) = sum32_int16(s);
        j++;
        if (j>1) j=0;
      }
      i++;
      if (i>1) i=0;
    }
    for (int im_i = 0; im_i < out_h; ++im_i)
    {
      for (int im_j = 0; im_j < out_w; ++im_j)
      {
        auto x = m_tempo(im_nb, im_i, im_j, filter);
        ComputationType<T>::quantize(x, shift);
        SATURATE(x);
        m_out(im_nb, im_i, im_j, filter) = static_cast<T>(x);
      }
    }
  }
}

template<typename T> 
template<int in_D>
void Conv2DTranspose<T>::conv2dtranspose_2x2_simd256(int nb_filters, const Tensor<T> &A, const Tensor<T> &kernel)
{
  std::cerr << "TODO " << std::endl;
  exit(-1);
}
#endif

#if __AVX2__
template<> 
template<int in_D>
void Conv2DTranspose<float>::conv2dtranspose_simd256(int nb_filters, const Tensor<float> &A, const Tensor<float> &kernel)
{
  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  assert(kernel.dims()[0] == kernel.dims()[1]);
  const int kernel_size = kernel.dims()[0];
  const int half_size   = (kernel.dims()[0] - 1) / 2;
  assert(in_D % 8 == 0);   // Should be used with mod8 filters.
  constexpr int sw = 2;
  constexpr int sh = 2;

  const int out_h = m_out.dims()[1];
  const int out_w = m_out.dims()[2];
  m_tempo.fill(T2{});
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  for (int im_i = 0; im_i < out_h; im_i += sh)
  {
    for (int im_j = 0; im_j < out_w; im_j += sw)
    {
      const int i1 = im_i / sh;
      const int j1 = im_j / sw;
      assert(A.in(im_nb, i1, j1, 0));
      for (int ki = 0; ki < kernel_size; ++ki)
      {
        // fixed
        for (int kj = 0; kj < kernel_size; ++kj)
        {
          const int ii = im_i + ki;
          const int jj = im_j + kj;
          for (int filter = 0; filter < nb_filters; ++filter)
          {
            __m256       s    = _mm256_setzero_ps();
            const float *kptr = kernel.addr(ki, kj, filter, 0);
            const float *aptr = A.addr(im_nb, i1, j1, 0);
            // fixed
            for (int filter_d = 0; filter_d < in_D; filter_d += 8)
            {
              const __m256 k0 = _mm256_loadu_ps(kptr + filter_d);   // not always aligned
#if __FMA__
              s = _mm256_fmadd_ps(k0, _mm256_load_ps(aptr + filter_d), s);
#else
              const __m256 m0 = _mm256_mul_ps(k0, _mm256_load_ps(aptr + filter_d));
              s               = _mm256_add_ps(s, m0);
#endif
            }
            m_tempo(im_nb, ii, jj, filter) += sum8_float(s);
          }
        }
      }
    }
  }
  for (int im_i = 0; im_i < out_h; ++im_i)
  {
    for (int im_j = 0; im_j < out_w; ++im_j)
    {
      for (int filter = 0; filter < nb_filters; ++filter)
      {
        auto x                           = m_tempo(im_nb, im_i + half_size, im_j + half_size, filter);
        m_out(im_nb, im_i, im_j, filter) = x;
      }
    }
  }
}

template<> 
template<int in_D>
void Conv2DTranspose<int16_t>::conv2dtranspose_simd256(int nb_filters, const Tensor<int16_t> &A, const Tensor<int16_t> &kernel)
{
  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  assert(nb_filters % 16 == 0);
  assert(in_D % 16 == 0);   // Should be used with mod16 filters.
  assert(kernel.dims()[0] == kernel.dims()[1]);
  const int     kernel_size = kernel.dims()[0];
  const int     half_size   = (kernel.dims()[0] - 1) / 2;
  constexpr int sw          = 2;
  constexpr int sh          = 2;
  const int     out_h       = m_out.dims()[1];
  const int     out_w       = m_out.dims()[2];
  m_tempo.fill(T2{});
  const int shift = kernel.quantizer + m_q;
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif

  for (int im_i = 0; im_i < out_h; im_i += sh)
  {
    for (int im_j = 0; im_j < out_w; im_j += sw)
    {
       [[maybe_unused]] const int i1 = im_i / sh;
       [[maybe_unused]] const int j1 = im_j / sw;
      assert(A.in(im_nb, i1, j1, 0));

      for (int filter_d = 0; filter_d < in_D; filter_d += 16)
      {
        const __m256i v0 = _mm256_load_si256((const __m256i *) A.addr(im_nb, i1, j1, filter_d));

        for (int ki = 0; ki < kernel_size; ++ki)
        {
          for (int kj = 0; kj < kernel_size; ++kj)
          {
            const int ii = im_i + ki;
            const int jj = im_j + kj;
            
            // Process 8 filters at a time
            for (int filter = 0; filter < nb_filters; filter += 8)
            {
              __m256i k0 = _mm256_loadu_si256((const __m256i *) kernel.addr(ki, kj, filter + 0, filter_d));
              __m256i k1 = _mm256_loadu_si256((const __m256i *) kernel.addr(ki, kj, filter + 1, filter_d));
              __m256i k2 = _mm256_loadu_si256((const __m256i *) kernel.addr(ki, kj, filter + 2, filter_d));
              __m256i k3 = _mm256_loadu_si256((const __m256i *) kernel.addr(ki, kj, filter + 3, filter_d));
              __m256i k4 = _mm256_loadu_si256((const __m256i *) kernel.addr(ki, kj, filter + 4, filter_d));
              __m256i k5 = _mm256_loadu_si256((const __m256i *) kernel.addr(ki, kj, filter + 5, filter_d));
              __m256i k6 = _mm256_loadu_si256((const __m256i *) kernel.addr(ki, kj, filter + 6, filter_d));
              __m256i k7 = _mm256_loadu_si256((const __m256i *) kernel.addr(ki, kj, filter + 7, filter_d));

              __m256i s0 = _mm256_madd_epi16(k0, v0);
              __m256i s1 = _mm256_madd_epi16(k1, v0);
              __m256i s2 = _mm256_madd_epi16(k2, v0);
              __m256i s3 = _mm256_madd_epi16(k3, v0);
              __m256i s4 = _mm256_madd_epi16(k4, v0);
              __m256i s5 = _mm256_madd_epi16(k5, v0);
              __m256i s6 = _mm256_madd_epi16(k6, v0);
              __m256i s7 = _mm256_madd_epi16(k7, v0);

              // Horizontal reduction: 8 regs of 8xint32 -> 1 reg of 8xint32
              __m256i h01 = _mm256_hadd_epi32(s0, s1);
              __m256i h23 = _mm256_hadd_epi32(s2, s3);
              __m256i h45 = _mm256_hadd_epi32(s4, s5);
              __m256i h67 = _mm256_hadd_epi32(s6, s7);

              __m256i q0123 = _mm256_hadd_epi32(h01, h23);
              __m256i q4567 = _mm256_hadd_epi32(h45, h67);

              __m256i low  = _mm256_permute2x128_si256(q0123, q4567, 0x20);
              __m256i high = _mm256_permute2x128_si256(q0123, q4567, 0x31);
              __m256i res  = _mm256_add_epi32(low, high);

              // Vectorized update of tempo
              int32_t *tempo_ptr = &m_tempo(im_nb, ii, jj, filter);
              __m256i  curr      = _mm256_loadu_si256((__m256i *) tempo_ptr);
              _mm256_storeu_si256((__m256i *) tempo_ptr, _mm256_add_epi32(curr, res));
            }
          }
        }
      }
    }
  }

  // Vectorized Quantization Pass
  const __m128i v_shift = _mm_cvtsi32_si128(shift);
  for (int im_i = 0; im_i < out_h; ++im_i)
  {
    for (int im_j = 0; im_j < out_w; ++im_j)
    {
      int32_t *t_ptr = &m_tempo(im_nb, im_i + half_size, im_j + half_size, 0);
      int16_t *o_ptr = &m_out(im_nb, im_i, im_j, 0);
      for (int filter = 0; filter < nb_filters; filter += 16)
      {
        __m256i t0 = _mm256_loadu_si256((const __m256i *) (t_ptr + filter));
        __m256i t1 = _mm256_loadu_si256((const __m256i *) (t_ptr + filter + 8));

        t0 = _mm256_sra_epi32(t0, v_shift);
        t1 = _mm256_sra_epi32(t1, v_shift);

        // Pack 32-bit to 16-bit with saturation
        __m256i packed = _mm256_packs_epi32(t0, t1);
        // Fix lane permutation from packs_epi32
        __m256i out = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256((__m256i *) (o_ptr + filter), out);
      }
    }
  }
}

template<typename T> 
template<int in_D>
void Conv2DTranspose<T>::conv2dtranspose_simd256(int nb_filters, const Tensor<T> &A, const Tensor<T> &kernel)
{
  std::cerr << "TODO " << std::endl;
  exit(-1);
}
#endif

#if __AVX512F__
template<> 
template<int in_D>
void Conv2DTranspose<float>::conv2dtranspose_2x2_simd512(int nb_filters, const Tensor<float> &A, const Tensor<float> &kernel) 
{
  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  assert(in_D % 16 == 0);   // Should be used with mod16 filters.
  constexpr int sw = 2;
  constexpr int sh = 2;

  const int out_h = m_out.dims()[1];
  const int out_w = m_out.dims()[2];
  m_tempo.fill(T2{});
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  int i, j;
  for (int filter = 0; filter < nb_filters; ++filter)
  {
    i = 0;
    for (int im_i = 0; im_i < out_h; im_i += 1)
    {
      j = 0;
      for (int im_j = 0; im_j < out_w; im_j += 1)
      {
        const int i1 = im_i / sh;
        const int j1 = im_j / sw;
        assert(A.in(im_nb, i1, j1, 0));
        __m512 s          = _mm512_setzero_ps();
        const float *kptr = kernel.addr(i, j, filter, 0);
        const float *aptr = A.addr(im_nb, i1, j1, 0);
        for (int filter_d = 0; filter_d < in_D; filter_d += 16)
        {
          const __m512 k0 = _mm512_loadu_ps(kptr + filter_d);    // not always aligned
          const __m512 a0 = _mm512_load_ps(aptr + filter_d);
#if __FMA__
          s               = _mm512_fmadd_ps(k0, a0, s);
#else
          const __m512 m0 = _mm512_mul_ps(k0, a0);
          s               = _mm512_add_ps(s, m0);
#endif
        }
        m_tempo(im_nb, im_i, im_j, filter) = sum16_float(s);
        j++;
        if (j>1) j=0;
      }
      i++;
      if (i>1) i=0;
    }
    for (int im_i = 0; im_i < out_h; ++im_i)
    {
      for (int im_j = 0; im_j < out_w; ++im_j)
      {
        auto x = m_tempo(im_nb, im_i, im_j, filter);
        m_out(im_nb, im_i, im_j, filter) = x;
      }
    }
  }
}
#endif

#if __AVX512BW__
template<> 
template<int in_D>
void Conv2DTranspose<int16_t>::conv2dtranspose_2x2_simd512(int nb_filters, const Tensor<int16_t> &A, const Tensor<int16_t> &kernel) 
{
  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  assert(in_D % 32 == 0);   // Should be used with mod32 filters.
  using T = int16_t;
  constexpr int sw = 2;
  constexpr int sh = 2;

  const int out_h = m_out.dims()[1];
  const int out_w = m_out.dims()[2];
  m_tempo.fill(T2{});
  const int shift = kernel.quantizer + m_q;
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  int i, j;
  for (int filter = 0; filter < nb_filters; ++filter)
  {
    i = 0;
    for (int im_i = 0; im_i < out_h; im_i += 1)
    {
      j = 0;
      for (int im_j = 0; im_j < out_w; im_j += 1)
      {
         [[maybe_unused]] const int i1 = im_i / sh;
         [[maybe_unused]] const int j1 = im_j / sw;
        assert(A.in(im_nb, i1, j1, 0));
        __m512i s            = _mm512_setzero_si512();
        const T *kptr        = kernel.addr(i, j, filter, 0);
        const T *aptr        = A.addr(im_nb, i1, j1, 0);
        for (int filter_d = 0; filter_d < in_D; filter_d += 32)
        {
          const __m512i k0   = _mm512_loadu_si512((__m512i *) (kptr + filter_d));    // not always aligned
          const __m512i a0   = _mm512_load_si512((__m512i *) (aptr + filter_d));
          const __m512i mad0 = _mm512_madd_epi16(a0, k0); // res in si32
          s                  = _mm512_add_epi32(s, mad0);
        }
        m_tempo(im_nb, im_i, im_j, filter) = _mm512_reduce_add_epi32(s);
        j++;
        if (j>1) j=0;
      }
      i++;
      if (i>1) i=0;
    }
    for (int im_i = 0; im_i < out_h; ++im_i)
    {
      for (int im_j = 0; im_j < out_w; ++im_j)
      {
        auto x = m_tempo(im_nb, im_i, im_j, filter);
        ComputationType<T>::quantize(x, shift);
        SATURATE(x);
        m_out(im_nb, im_i, im_j, filter) = x;
      }
    }
  }
}
#endif

#if __AVX512BW__ || __AVX512F__
template<typename T> 
template<int in_D>
void Conv2DTranspose<T>::conv2dtranspose_2x2_simd512(int nb_filters, const Tensor<T> &A, const Tensor<T> &kernel)
{
  std::cerr << "TODO " << std::endl;
  exit(-1);
}
#endif

#if __AVX512F__
template<> 
template<int in_D>
void Conv2DTranspose<float>::conv2dtranspose_simd512(int nb_filters, const Tensor<float> &A, const Tensor<float> &kernel)
{
  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  assert(kernel.dims()[0] == kernel.dims()[1]);
  const int kernel_size = kernel.dims()[0];
  const int half_size   = (kernel.dims()[0] - 1) / 2;
  assert(in_D % 16 == 0);   // Should be used with mod16 filters.
  constexpr int sw = 2;
  constexpr int sh = 2;

  const int out_h = m_out.dims()[1];
  const int out_w = m_out.dims()[2];
  m_tempo.fill(T2{});
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  for (int im_i = 0; im_i < out_h; im_i += sh)
  {
    for (int im_j = 0; im_j < out_w; im_j += sw)
    {
      const int i1 = im_i / sh;
      const int j1 = im_j / sw;
      assert(A.in(im_nb, i1, j1, 0));
      for (int ki = 0; ki < kernel_size; ++ki)
      {
        // fixed
        for (int kj = 0; kj < kernel_size; ++kj)
        {
          const int ii = im_i + ki;
          const int jj = im_j + kj;
          for (int filter = 0; filter < nb_filters; ++filter)
          {
            __m512       s    = _mm512_setzero_ps();
            const float *kptr = kernel.addr(ki, kj, filter, 0);
            const float *aptr = A.addr(im_nb, i1, j1, 0);
            // fixed
            for (int filter_d = 0; filter_d < in_D; filter_d += 16)
            {
              const __m512 k0 = _mm512_loadu_ps(kptr + filter_d);   // not always aligned
#if __FMA__
              s = _mm512_fmadd_ps(k0, _mm512_load_ps(aptr + filter_d), s);
#else
              const __m512 m0 = _mm512_mul_ps(k0, _mm512_load_ps(aptr + filter_d));
              s               = _mm512_add_ps(s, m0);
#endif
            }
            m_tempo(im_nb, ii, jj, filter) += sum16_float(s);
          }
        }
      }
    }
  }
  for (int im_i = 0; im_i < out_h; ++im_i)
  {
    for (int im_j = 0; im_j < out_w; ++im_j)
    {
      for (int filter = 0; filter < nb_filters; ++filter)
      {
        auto x                           = m_tempo(im_nb, im_i + half_size, im_j + half_size, filter);
        m_out(im_nb, im_i, im_j, filter) = x;
      }
    }
  }
}
#endif

#if __AVX512BW__
template<> 
template<int in_D>
void Conv2DTranspose<int16_t>::conv2dtranspose_simd512(int nb_filters, const Tensor<int16_t> &A, const Tensor<int16_t> &kernel)
{
  constexpr int im_nb = 0;
  assert(m_strides[1] == 2);
  assert(m_strides[2] == 2);
  assert(in_D % 32 == 0);   // Should be used with mod32 filters.
  using T = int16_t;
  assert(kernel.dims()[0] == kernel.dims()[1]);
  const int     kernel_size = kernel.dims()[0];
  const int     half_size   = (kernel.dims()[0] - 1) / 2;
  constexpr int sw          = 2;
  constexpr int sh          = 2;
  const int     out_h       = m_out.dims()[1];
  const int     out_w       = m_out.dims()[2];
  m_tempo.fill(T2{});
  const int shift = kernel.quantizer + m_q;
#if DEBUG_PATH
  std::cout<<__PRETTY_FUNCTION__<<std::endl;
#endif
  for (int im_i = 0; im_i < out_h; im_i += sh)
  {
    for (int im_j = 0; im_j < out_w; im_j += sw)
    {
       [[maybe_unused]] const int i1 = im_i / sh;
       [[maybe_unused]] const int j1 = im_j / sw;
      assert(A.in(im_nb, i1, j1, 0));
      for (int ki = 0; ki < kernel_size; ++ki)
      {
        // fixed
        for (int kj = 0; kj < kernel_size; ++kj)
        {
          const int ii = im_i + ki;
          const int jj = im_j + kj;
          for (int filter = 0; filter < nb_filters; ++filter)
          {
            __m512i  s    = _mm512_setzero_si512();
            const T *aptr = A.addr(im_nb, i1, j1, 0);
            const T *kptr = kernel.addr(ki, kj, filter, 0);
            // fixed
            for (int filter_d = 0; filter_d < in_D; filter_d += 32)
            {
              const __m512i k0   = _mm512_loadu_si512(kptr + filter_d);   // not always aligned
              const __m512i v0   = _mm512_load_si512(aptr + filter_d);
              const __m512i mad0 = _mm512_madd_epi16(k0, v0);   // res in si32
              s                  = _mm512_add_epi32(s, mad0);
            }
            m_tempo(im_nb, ii, jj, filter) += _mm512_reduce_add_epi32(s);
          }
        }
      }
    }
  }
  for (int im_i = 0; im_i < out_h; ++im_i)
  {
    for (int im_j = 0; im_j < out_w; ++im_j)
    {
      for (int filter = 0; filter < nb_filters; ++filter)
      {
        auto z = m_tempo(im_nb, im_i + half_size, im_j + half_size, filter) >> shift;
        SATURATE(z);
        m_out(im_nb, im_i, im_j, filter) = z;
      }
    }
  }
}
#endif

#if __AVX512BW__ || __AVX512F__
template<typename T> 
template<int in_D>
void Conv2DTranspose<T>::conv2dtranspose_simd512(int nb_filters, const Tensor<T> &A, const Tensor<T> &kernel)
{
  std::cerr << "TODO " << std::endl;
  exit(-1);
}
#endif

}   // namespace layers
}   // namespace sadl
