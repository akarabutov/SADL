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
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace sadl
{
// Threads for the layers' heaviest loops.
//
// A Model runs on the calling thread unless it is given a pool
// (Model::setThreads, Model::setThreadPool). With one, the convolutions split
// their outer loop (over output rows, or over filters) into parts that the
// caller and the pool's workers take in turn. The parts write disjoint
// outputs and each output is still summed by one thread in the original
// order, so the results are bit-identical whatever the thread count.
class ThreadPool
{
public:
  // `threads` take part in a loop: the caller and threads - 1 workers
  // (none for 1 or less).
  explicit ThreadPool(int threads)
  {
    for (int i = 1; i < threads; ++i)
      m_workers.emplace_back([this] { workerLoop(); });
  }

  ~ThreadPool()
  {
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      m_stop = true;
    }
    m_cv.notify_all();
    for (std::thread &t: m_workers)
      t.join();
  }

  ThreadPool(const ThreadPool &)            = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;

  int threads() const { return static_cast<int>(m_workers.size()) + 1; }

  // fn(ctx, lo, hi) over a partition of [0, n), on the caller and the
  // workers; returns once every part is done. Several threads may run loops
  // on one pool at once: a loop never waits for a worker, the caller does
  // whatever no worker has taken.
  void run(int n, void *ctx, void (*fn)(void *ctx, int lo, int hi))
  {
    if (n <= 0)
      return;
    const int parts = std::min(n, 4 * threads());
    if (m_workers.empty() || parts == 1)
    {
      fn(ctx, 0, n);
      return;
    }
    struct State
    {
      std::atomic<int>        next{ 0 };
      std::atomic<int>        done{ 0 };
      std::mutex              mutex;
      std::condition_variable cv;
      std::exception_ptr      error;
    };
    auto state = std::make_shared<State>();
    // A helper that starts after the loop is over finds no part left and
    // never touches ctx.
    auto work = [state, parts, n, ctx, fn] {
      for (;;)
      {
        const int p = state->next.fetch_add(1);
        if (p >= parts)
          return;
        try
        {
          fn(ctx, static_cast<int>(int64_t(n) * p / parts), static_cast<int>(int64_t(n) * (p + 1) / parts));
        }
        catch (...)
        {
          std::lock_guard<std::mutex> lock(state->mutex);
          if (!state->error)
            state->error = std::current_exception();
        }
        if (state->done.fetch_add(1) + 1 == parts)
        {
          std::lock_guard<std::mutex> lock(state->mutex);
          state->cv.notify_all();
        }
      }
    };
    const int helpers = std::min(static_cast<int>(m_workers.size()), parts - 1);
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      for (int h = 0; h < helpers; ++h)
        m_queue.push_back(work);
    }
    if (helpers == 1)
      m_cv.notify_one();
    else
      m_cv.notify_all();
    work();
    std::unique_lock<std::mutex> lock(state->mutex);
    state->cv.wait(lock, [&] { return state->done.load() == parts; });
    if (state->error)
      std::rethrow_exception(state->error);
  }

private:
  void workerLoop()
  {
    for (;;)
    {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv.wait(lock, [this] { return m_stop || !m_queue.empty(); });
        if (m_queue.empty())
          return;   // stopping
        job = std::move(m_queue.front());
        m_queue.pop_front();
      }
      job();
    }
  }

  std::vector<std::thread>          m_workers;
  std::deque<std::function<void()>> m_queue;
  std::mutex                        m_mutex;
  std::condition_variable           m_cv;
  bool                              m_stop = false;
};

namespace detail
{
// The pool of the model this thread is running (Model::apply); null: none.
inline ThreadPool *&currentPool()
{
  thread_local ThreadPool *pool = nullptr;
  return pool;
}

class PoolScope
{
public:
  explicit PoolScope(ThreadPool *pool) : m_previous(currentPool()) { currentPool() = pool; }
  ~PoolScope() { currentPool() = m_previous; }
  PoolScope(const PoolScope &)            = delete;
  PoolScope &operator=(const PoolScope &) = delete;

private:
  ThreadPool *m_previous;
};
}   // namespace detail

// Loops with less work than this (about one multiply-add each) run whole on
// the caller: waking the workers would cost more than they save, and when
// the machine is busy a part a worker took may wait for that worker's next
// time slice.
constexpr int64_t kMinParallelWork = int64_t(1) << 21;

// The multiply-adds of a convolution: each output sums kernel.size() /
// nb_filters products (kernel dims: rows, columns, filters, input depth).
template<typename Out, typename Kernel> int64_t conv_work(const Out &out, const Kernel &kernel)
{
  return static_cast<int64_t>(out.size()) * (static_cast<int64_t>(kernel.size()) / kernel.dims()[2]);
}

// body(lo, hi) over a partition of [0, n), on the running model's pool when
// `work` (the loop's multiply-adds, about) is worth it. The workers have no
// pool of their own, so a loop inside a part runs whole on its thread.
template<typename F> void parallel_for(int n, int64_t work, F &&body)
{
  if (n <= 0)
    return;
  ThreadPool *pool = detail::currentPool();
  if (pool == nullptr || pool->threads() == 1 || n == 1 || work < kMinParallelWork)
  {
    body(0, n);
    return;
  }
  using Body = std::remove_reference_t<F>;
  pool->run(n, const_cast<void *>(static_cast<const void *>(&body)), [](void *ctx, int lo, int hi) { (*static_cast<Body *>(ctx))(lo, hi); });
}

// row(i) for i = begin, begin + step, ... < end: the rows of a kernel's
// output, each computed whole by one thread.
template<typename F> void parallel_rows(int begin, int end, int step, int64_t work, F &&row)
{
  if (end <= begin)
    return;
  const int n = (end - begin + step - 1) / step;
  parallel_for(n, work, [&](int lo, int hi) {
    for (int k = lo; k < hi; ++k)
      row(begin + k * step);
  });
}

}   // namespace sadl
