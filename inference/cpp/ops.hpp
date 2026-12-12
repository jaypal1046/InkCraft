#pragma once

#include "npz.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace inkcraft {

struct Weight {
    std::vector<float> data;    // Dense float32 storage (!is_q8)
    std::vector<int8_t> qdata;  // Quantized int8 storage (is_q8)
    std::vector<float> qscale;  // Per-row float32 scales when is_q8
    int rows = 0;
    int cols = 0;
    bool is_q8 = false;

    void copy_row(int r, float* dst) const {
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(cols);
        if (!is_q8) {
            std::memcpy(dst, data.data() + off, static_cast<size_t>(cols) * sizeof(float));
            return;
        }
        const int8_t* src = qdata.data() + off;
        const float s = qscale[static_cast<size_t>(r)];
        int c = 0;
#if defined(__AVX2__)
        const __m256 vs = _mm256_set1_ps(s);
        for (; c + 8 <= cols; c += 8) {
            __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + c));
            __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            _mm256_storeu_ps(dst + c, _mm256_mul_ps(f, vs));
        }
#endif
        for (; c < cols; ++c) dst[c] = static_cast<float>(src[c]) * s;
    }

    static Weight from_npz(const std::map<std::string, npz::Array>& z, const std::string& name) {
        const auto& arr = z.at(name);
        Weight W;
        if (arr.shape.size() == 2) {
            W.rows = static_cast<int>(arr.shape[0]);
            W.cols = static_cast<int>(arr.shape[1]);
        } else if (arr.shape.size() == 1) {
            W.rows = 1;
            W.cols = static_cast<int>(arr.shape[0]);
        } else if (arr.shape.empty() && arr.numel() == 1) {
            W.rows = 1;
            W.cols = 1;
        }

        auto sc_it = z.find(name + ".scale");
        bool is_i1 = (arr.descr == "|i1" || arr.descr == "i1");
        if (is_i1 && arr.shape.size() == 2 && W.rows > 0 && W.cols > 0) {
            bool can_q8 = true;
            std::vector<float> sc_vec;
            if (sc_it != z.end()) {
                auto sc = sc_it->second.as_float32();
                if (sc.size() == static_cast<size_t>(W.rows)) {
                    sc_vec = std::move(sc);
                } else if (sc.size() == 1) {
                    sc_vec.assign(static_cast<size_t>(W.rows), sc[0]);
                } else {
                    can_q8 = false;
                }
            } else {
                sc_vec.assign(static_cast<size_t>(W.rows), 1.0f);
            }
            if (can_q8) {
                W.is_q8 = true;
                W.qdata = arr.as_int8();
                W.qscale = std::move(sc_vec);
                return W;
            }
        }

        W.is_q8 = false;
        W.data = arr.as_float32();
        if (sc_it != z.end()) {
            auto sc = sc_it->second.as_float32();
            if (sc.size() == static_cast<size_t>(W.rows) && W.rows > 0 && W.cols > 0) {
                for (int r = 0; r < W.rows; ++r) {
                    float s = sc[static_cast<size_t>(r)];
                    for (int c = 0; c < W.cols; ++c) {
                        W.data[static_cast<size_t>(r) * W.cols + c] *= s;
                    }
                }
            } else if (sc.size() == 1) {
                float s = sc[0];
                for (float& v : W.data) v *= s;
            } else if (sc.size() == W.data.size()) {
                for (size_t i = 0; i < W.data.size(); ++i) W.data[i] *= sc[i];
            }
        }
        return W;
    }
};

class ThreadPool {
    using Thunk = void (*)(void*, int, int);

    std::vector<std::thread> workers;
    std::mutex sleep_mtx;
    std::condition_variable cv_start;
    std::atomic<int> sleeping_count{0};
    std::atomic<bool> stopping{false};
    std::atomic<bool> in_use{false};

    std::atomic<uint64_t> epoch{0};
    std::atomic<int> next_idx{0};
    std::atomic<int> remaining_workers{0};
    Thunk cur_thunk = nullptr;
    void* cur_ctx = nullptr;
    int cur_end = 0;
    int cur_grain = 1;

    static void cpu_relax() {
#if defined(__AVX2__) || defined(__SSE2__)
        _mm_pause();
#endif
    }

    void worker_loop() {
        uint64_t seen = 0;
        while (!stopping.load(std::memory_order_acquire)) {
            uint64_t cur = epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                // Spin briefly so consecutive layer calls wake in sub-microseconds without kernel sleeps
                for (int sp = 0; sp < 4000; ++sp) {
                    cpu_relax();
                    cur = epoch.load(std::memory_order_acquire);
                    if (cur != seen || stopping.load(std::memory_order_relaxed)) break;
                }
                if (cur == seen && !stopping.load(std::memory_order_relaxed)) {
                    std::unique_lock<std::mutex> lk(sleep_mtx);
                    cur = epoch.load(std::memory_order_acquire);
                    if (cur == seen && !stopping.load(std::memory_order_acquire)) {
                        sleeping_count.fetch_add(1, std::memory_order_relaxed);
                        cv_start.wait(lk, [&] {
                            return stopping.load(std::memory_order_acquire) ||
                                   epoch.load(std::memory_order_acquire) != seen;
                        });
                        sleeping_count.fetch_sub(1, std::memory_order_relaxed);
                    }
                    cur = epoch.load(std::memory_order_acquire);
                }
            }
            if (stopping.load(std::memory_order_acquire)) break;
            if (cur == seen) continue;
            seen = cur;

            const Thunk thunk = cur_thunk;
            void* const ctx = cur_ctx;
            const int end = cur_end;
            const int grain = cur_grain;
            while (true) {
                int s = next_idx.fetch_add(grain, std::memory_order_relaxed);
                if (s >= end) break;
                int e = std::min(end, s + grain);
                thunk(ctx, s, e);
            }
            remaining_workers.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

public:
    ThreadPool() {
        unsigned n = std::thread::hardware_concurrency();
        if (n < 2) return;
        size_t n_workers = static_cast<size_t>(n - 1);
        workers.reserve(n_workers);
        for (size_t i = 0; i < n_workers; ++i) {
            workers.emplace_back([this] { worker_loop(); });
        }
    }

    ~ThreadPool() {
        stopping.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            cv_start.notify_all();
        }
        for (auto& t : workers) {
#ifndef INKCRAFT_SHARED
            if (t.joinable()) t.join();
#else
            if (t.joinable()) t.detach();
#endif
        }
    }

    int thread_count() const {
        return static_cast<int>(workers.size()) + 1;
    }

    template <typename Fn>
    void parallel_for(int begin, int end, int min_grain, const Fn& fn) {
        int total = end - begin;
        if (total <= 0) return;
        if (workers.empty() || total <= min_grain || in_use.exchange(true, std::memory_order_acquire)) {
            fn(begin, end);
            return;
        }

        int nthreads = thread_count();
        int grain = std::max(min_grain, (total + nthreads * 4 - 1) / (nthreads * 4));
        grain = std::min(grain, std::max(1, total / nthreads));
        grain = std::max(1, grain);

        cur_thunk = [](void* p, int a, int b) { (*static_cast<const Fn*>(p))(a, b); };
        cur_ctx = const_cast<Fn*>(&fn);
        next_idx.store(begin, std::memory_order_relaxed);
        cur_end = end;
        cur_grain = grain;
        remaining_workers.store(static_cast<int>(workers.size()), std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);

        if (sleeping_count.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            cv_start.notify_all();
        }

        while (true) {
            int s = next_idx.fetch_add(grain, std::memory_order_relaxed);
            if (s >= end) break;
            int e = std::min(end, s + grain);
            fn(s, e);
        }

        while (remaining_workers.load(std::memory_order_acquire) > 0) {
            cpu_relax();
        }
        in_use.store(false, std::memory_order_release);
    }
};

inline ThreadPool& global_pool() {
#ifdef INKCRAFT_SHARED
    static ThreadPool* instance = new ThreadPool();
    return *instance;
#else
    static ThreadPool instance;
    return instance;
#endif
}

inline float dot_f32(const float* a, const float* b, int n) {
    int c = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (; c + 32 <= n; c += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c), _mm256_loadu_ps(b + c), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 8), _mm256_loadu_ps(b + c + 8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 16), _mm256_loadu_ps(b + c + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 24), _mm256_loadu_ps(b + c + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; c + 8 <= n; c += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c), _mm256_loadu_ps(b + c), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 sum4 = _mm_add_ps(lo, hi);
    sum4 = _mm_hadd_ps(sum4, sum4);
    sum4 = _mm_hadd_ps(sum4, sum4);
    float sum = _mm_cvtss_f32(sum4);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (; c + 8 <= n; c += 8) {
        s0 += a[c] * b[c];
        s1 += a[c + 1] * b[c + 1];
        s2 += a[c + 2] * b[c + 2];
        s3 += a[c + 3] * b[c + 3];
        s4 += a[c + 4] * b[c + 4];
        s5 += a[c + 5] * b[c + 5];
        s6 += a[c + 6] * b[c + 6];
        s7 += a[c + 7] * b[c + 7];
    }
    float sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
#endif
    for (; c < n; ++c) sum += a[c] * b[c];
    return sum;
}

inline float dot_q8_f32(const int8_t* a, const float* b, int n) {
    int c = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (; c + 32 <= n; c += 32) {
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + c))));
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + c + 8))));
        __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + c + 16))));
        __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + c + 24))));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(b + c), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(b + c + 8), acc1);
        acc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(b + c + 16), acc2);
        acc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(b + c + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; c + 8 <= n; c += 8) {
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + c))));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(b + c), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 sum4 = _mm_add_ps(lo, hi);
    sum4 = _mm_hadd_ps(sum4, sum4);
    sum4 = _mm_hadd_ps(sum4, sum4);
    float sum = _mm_cvtss_f32(sum4);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (; c + 8 <= n; c += 8) {
        s0 += static_cast<float>(a[c]) * b[c];
        s1 += static_cast<float>(a[c + 1]) * b[c + 1];
        s2 += static_cast<float>(a[c + 2]) * b[c + 2];
        s3 += static_cast<float>(a[c + 3]) * b[c + 3];
        s4 += static_cast<float>(a[c + 4]) * b[c + 4];
        s5 += static_cast<float>(a[c + 5]) * b[c + 5];
        s6 += static_cast<float>(a[c + 6]) * b[c + 6];
        s7 += static_cast<float>(a[c + 7]) * b[c + 7];
    }
    float sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
#endif
    for (; c < n; ++c) sum += static_cast<float>(a[c]) * b[c];
    return sum;
}

inline void matvec(const Weight& W, const float* x, float* out) {
    const int R = W.rows;
    const int C = W.cols;
    const size_t work = static_cast<size_t>(R) * static_cast<size_t>(C);

    auto run_rows = [&](int r0, int r1) {
        if (W.is_q8) {
            const int8_t* q = W.qdata.data();
            const float* sc = W.qscale.data();
            for (int r = r0; r < r1; ++r) {
                out[r] = dot_q8_f32(q + static_cast<size_t>(r) * C, x, C) * sc[r];
            }
        } else {
            const float* w = W.data.data();
            for (int r = r0; r < r1; ++r) {
                out[r] = dot_f32(w + static_cast<size_t>(r) * C, x, C);
            }
        }
    };

    if (work >= 262144 && R >= 32) {
        int grain = std::max(16, static_cast<int>(16384 / std::max(C, 1)));
        global_pool().parallel_for(0, R, grain, run_rows);
    } else {
        run_rows(0, R);
    }
}

inline void matvec_add(const Weight& W, const float* x, float* out) {
    const int R = W.rows;
    const int C = W.cols;
    const size_t work = static_cast<size_t>(R) * static_cast<size_t>(C);

    auto run_rows = [&](int r0, int r1) {
        if (W.is_q8) {
            const int8_t* q = W.qdata.data();
            const float* sc = W.qscale.data();
            for (int r = r0; r < r1; ++r) {
                out[r] += dot_q8_f32(q + static_cast<size_t>(r) * C, x, C) * sc[r];
            }
        } else {
            const float* w = W.data.data();
            for (int r = r0; r < r1; ++r) {
                out[r] += dot_f32(w + static_cast<size_t>(r) * C, x, C);
            }
        }
    };

    if (work >= 262144 && R >= 32) {
        int grain = std::max(16, static_cast<int>(16384 / std::max(C, 1)));
        global_pool().parallel_for(0, R, grain, run_rows);
    } else {
        run_rows(0, R);
    }
}

// Batched linear layer: Y[t, r] = (X[t] . W[r]) + (bias ? bias[r] : 0) for t in [0, T),
// reusing each loaded W[r] across up to 8 sequence rows per inner loop for cache locality.
inline void linear_batch(const Weight& W, const float* bias, const float* X, int T, float* Y) {
    const int R = W.rows;
    const int C = W.cols;
    if (R == 0 || C == 0 || T == 0) return;

    auto run_rows = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float b = bias ? bias[r] : 0.0f;
            if (W.is_q8) {
                const int8_t* wr = W.qdata.data() + static_cast<size_t>(r) * C;
                const float sc = W.qscale[r];
                int t = 0;
#if defined(__AVX2__) && defined(__FMA__)
                auto hsum = [](__m256 v) {
                    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                    s = _mm_hadd_ps(s, s);
                    s = _mm_hadd_ps(s, s);
                    return _mm_cvtss_f32(s);
                };
                for (; t + 8 <= T; t += 8) {
                    const float* x0 = X + static_cast<size_t>(t) * C;
                    const float* x1 = x0 + C;
                    const float* x2 = x1 + C;
                    const float* x3 = x2 + C;
                    const float* x4 = x3 + C;
                    const float* x5 = x4 + C;
                    const float* x6 = x5 + C;
                    const float* x7 = x6 + C;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                    int c = 0;
                    for (; c + 8 <= C; c += 8) {
                        __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wr + c))));
                        a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + c), a0);
                        a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1 + c), a1);
                        a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2 + c), a2);
                        a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3 + c), a3);
                        a4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x4 + c), a4);
                        a5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x5 + c), a5);
                        a6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x6 + c), a6);
                        a7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x7 + c), a7);
                    }
                    float sums[8] = {
                        hsum(a0), hsum(a1), hsum(a2), hsum(a3),
                        hsum(a4), hsum(a5), hsum(a6), hsum(a7)
                    };
                    for (; c < C; ++c) {
                        float wv = static_cast<float>(wr[c]);
                        sums[0] += wv * x0[c];
                        sums[1] += wv * x1[c];
                        sums[2] += wv * x2[c];
                        sums[3] += wv * x3[c];
                        sums[4] += wv * x4[c];
                        sums[5] += wv * x5[c];
                        sums[6] += wv * x6[c];
                        sums[7] += wv * x7[c];
                    }
                    for (int k = 0; k < 8; ++k) {
                        Y[static_cast<size_t>(t + k) * R + r] = sums[k] * sc + b;
                    }
                }
                for (; t + 4 <= T; t += 4) {
                    const float* x0 = X + static_cast<size_t>(t) * C;
                    const float* x1 = x0 + C;
                    const float* x2 = x1 + C;
                    const float* x3 = x2 + C;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    int c = 0;
                    for (; c + 8 <= C; c += 8) {
                        __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wr + c))));
                        a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + c), a0);
                        a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1 + c), a1);
                        a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2 + c), a2);
                        a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3 + c), a3);
                    }
                    float s0 = hsum(a0), s1 = hsum(a1), s2 = hsum(a2), s3 = hsum(a3);
                    for (; c < C; ++c) {
                        float wv = static_cast<float>(wr[c]);
                        s0 += wv * x0[c];
                        s1 += wv * x1[c];
                        s2 += wv * x2[c];
                        s3 += wv * x3[c];
                    }
                    Y[static_cast<size_t>(t) * R + r] = s0 * sc + b;
                    Y[static_cast<size_t>(t + 1) * R + r] = s1 * sc + b;
                    Y[static_cast<size_t>(t + 2) * R + r] = s2 * sc + b;
                    Y[static_cast<size_t>(t + 3) * R + r] = s3 * sc + b;
                }
#endif
                for (; t < T; ++t) {
                    const float* xt = X + static_cast<size_t>(t) * C;
                    Y[static_cast<size_t>(t) * R + r] = dot_q8_f32(wr, xt, C) * sc + b;
                }
            } else {
                const float* wr = W.data.data() + static_cast<size_t>(r) * C;
                for (int t = 0; t < T; ++t) {
                    const float* xt = X + static_cast<size_t>(t) * C;
                    Y[static_cast<size_t>(t) * R + r] = dot_f32(wr, xt, C) + b;
                }
            }
        }
    };

    if (static_cast<size_t>(R) * static_cast<size_t>(C) >= 262144 && R >= 16) {
        int grain = std::max(8, static_cast<int>(16384 / std::max(C, 1)));
        global_pool().parallel_for(0, R, grain, run_rows);
    } else {
        run_rows(0, R);
    }
}

}  // namespace inkcraft
