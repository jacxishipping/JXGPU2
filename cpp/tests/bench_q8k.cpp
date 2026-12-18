// Temporary microbenchmark for the Q8_K K-quant GEMV kernels.
#include "jxvgpu_kernels_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

uint32_t g_rng = 0x12345678u;
uint32_t next_rand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

template <typename Fn>
double bench_bytes(const char* label, size_t total_bytes, size_t iters, Fn&& fn) {
    // Warm-up.
    fn();
    // Best of several short segments: this host is shared and heavily
    // contended, so the mean over one long run mostly measures preemption.
    // The fastest segment approximates the uncontended kernel throughput.
    double best = 0.0;
    for (int seg = 0; seg < 12; ++seg) {
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < iters; ++i) fn();
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        const double gbs =
            static_cast<double>(total_bytes) * static_cast<double>(iters) / secs / 1e9;
        if (gbs > best) best = gbs;
    }
    std::printf("%-28s %8.2f GB/s  (best of 12 segments x %zu iterations)\n", label, best,
                iters);
    return best;
}

} // namespace

int main() {
    constexpr size_t kRows = 3584;
    constexpr size_t kBlocks = 14; // 3584 / 256

    std::vector<jxvgpu_act_q8_k_block_t> qx(kBlocks);
    std::memset(qx.data(), 0, qx.size() * sizeof(jxvgpu_act_q8_k_block_t));
    for (auto& b : qx) {
        b.d = 0.01f;
        for (size_t j = 0; j < 256; ++j) b.qs[j] = static_cast<int8_t>((next_rand() % 255) - 127);
        for (size_t j = 0; j < 16; ++j) {
            int sum = 0;
            for (size_t l = 0; l < 16; ++l) sum += b.qs[j * 16 + l];
            b.bsums[j] = static_cast<int16_t>(sum);
        }
    }

    std::vector<float> out(kRows, 0.0f);
    const size_t q3_bytes = kRows * kBlocks * 110;
    const size_t q4_bytes = kRows * kBlocks * 144;
    const size_t q5_bytes = kRows * kBlocks * 176;
    const size_t q6_bytes = kRows * kBlocks * 210;

    std::vector<uint8_t> w3(q3_bytes), w4(q4_bytes), w5(q5_bytes), w6(q6_bytes);
    for (auto* w : {&w3, &w4, &w5, &w6}) {
        for (auto& v : *w) v = static_cast<uint8_t>(next_rand());
    }
    // Keep f16 scale fields in a sane range.
    auto fix_scales = [](std::vector<uint8_t>& w, size_t block_bytes, size_t off) {
        for (size_t i = 0; i < w.size(); i += block_bytes) {
            const uint16_t h = 0x2c00; // ~0.0625 in f16
            std::memcpy(&w[i + off], &h, sizeof(h));
        }
    };
    fix_scales(w3, 110, 108);
    fix_scales(w4, 144, 0);
    fix_scales(w4, 144, 2);
    fix_scales(w5, 176, 0);
    fix_scales(w5, 176, 2);
    fix_scales(w6, 210, 208);

    const size_t iters = 20;
    bench_bytes("q3_k_q8_k matvec avx2", q3_bytes, iters, [&] {
        jxvgpu_kernel_matvec_q3_k_q8_k_avx2(w3.data(), qx.data(), out.data(), kRows, kBlocks);
    });
    bench_bytes("q4_k_q8_k matvec avx2", q4_bytes, iters, [&] {
        jxvgpu_kernel_matvec_q4_k_q8_k_avx2(w4.data(), qx.data(), out.data(), kRows, kBlocks);
    });
    bench_bytes("q5_k_q8_k matvec avx2", q5_bytes, iters, [&] {
        jxvgpu_kernel_matvec_q5_k_q8_k_avx2(w5.data(), qx.data(), out.data(), kRows, kBlocks);
    });
    bench_bytes("q6_k_q8_k matvec avx2", q6_bytes, iters, [&] {
        jxvgpu_kernel_matvec_q6_k_q8_k_avx2(w6.data(), qx.data(), out.data(), kRows, kBlocks);
    });

    // Correctness: paired driver vs scalar reference. Saturation of the integer
    // dot only matters for out-of-range synthetic weights, so compare the AVX2
    // pair path against the dequantized FP32 reference instead.
    auto verify = [&](const char* label, const uint8_t* w,
                      jxvgpu_status_t (*scalar)(const void*, const jxvgpu_act_q8_k_block_t*, float*, size_t, size_t),
                      jxvgpu_status_t (*avx2)(const void*, const jxvgpu_act_q8_k_block_t*, float*, size_t, size_t)) {
        std::vector<float> os(kRows), ov(kRows);
        scalar(w, qx.data(), os.data(), kRows, kBlocks);
        avx2(w, qx.data(), ov.data(), kRows, kBlocks);
        size_t bad = kRows;
        float worst = 0.0f;
        for (size_t r = 0; r < kRows; ++r) {
            const float diff = std::fabs(os[r] - ov[r]);
            if (diff > worst) worst = diff;
            if (diff > 1e-4f && bad == kRows) bad = r;
        }
        std::printf("verify %-10s worst_diff=%g first_bad_row=%zu\n", label, worst, bad);
    };
    verify("q3_k", w3.data(), jxvgpu_kernel_matvec_q3_k_q8_k_scalar,
           jxvgpu_kernel_matvec_q3_k_q8_k_avx2);
    verify("q4_k", w4.data(), jxvgpu_kernel_matvec_q4_k_q8_k_scalar,
           jxvgpu_kernel_matvec_q4_k_q8_k_avx2);
    verify("q5_k", w5.data(), jxvgpu_kernel_matvec_q5_k_q8_k_scalar,
           jxvgpu_kernel_matvec_q5_k_q8_k_avx2);
    verify("q6_k", w6.data(), jxvgpu_kernel_matvec_q6_k_q8_k_scalar,
           jxvgpu_kernel_matvec_q6_k_q8_k_avx2);

    // Interleaved single-row (one row per call) vs paired-row throughput on the
    // same weights, so host contention affects both measurements equally.
    auto bench_pair_vs_single = [&](const char* label, const uint8_t* w, size_t rows,
                                    size_t row_bytes, size_t total_bytes,
                                    jxvgpu_status_t (*avx2)(const void*, const jxvgpu_act_q8_k_block_t*, float*, size_t, size_t)) {
        std::vector<float> o(rows);
        double best_pair = 0.0;
        double best_single = 0.0;
        for (int rep = 0; rep < 8; ++rep) {
            double pair_s = 0.0;
            double single_s = 0.0;
            auto run_pair = [&] {
                auto t0 = std::chrono::steady_clock::now();
                avx2(w, qx.data(), o.data(), rows, kBlocks);
                pair_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            };
            auto run_single = [&] {
                auto t0 = std::chrono::steady_clock::now();
                for (size_t r = 0; r < rows; ++r) {
                    avx2(w + r * row_bytes, qx.data(), &o[r], 1, kBlocks);
                }
                single_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            };
            // Alternate order so neither path is systematically measured on a
            // colder cache.
            if (rep % 2 == 0) {
                run_pair();
                run_single();
            } else {
                run_single();
                run_pair();
            }
            const double pair = total_bytes / pair_s / 1e9;
            const double single = total_bytes / single_s / 1e9;
            if (pair > best_pair) best_pair = pair;
            if (single > best_single) best_single = single;
        }
        std::printf("%-6s best pair=%6.2f GB/s single=%6.2f GB/s ratio=%.2fx\n", label,
                    best_pair, best_single, best_single / best_pair);
    };
    bench_pair_vs_single("q3_k", w3.data(), kRows, kBlocks * 110, q3_bytes,
                         jxvgpu_kernel_matvec_q3_k_q8_k_avx2);
    bench_pair_vs_single("q4_k", w4.data(), kRows, kBlocks * 144, q4_bytes,
                         jxvgpu_kernel_matvec_q4_k_q8_k_avx2);

    // Working set far above the 35.75 MiB L3 slice: emulates streaming a real
    // model from DRAM instead of measuring an L3-resident matrix.
    constexpr size_t kBigRows = kRows * 16;
    std::vector<uint8_t> w3_big(q3_bytes * 16), w4_big(q4_bytes * 16);
    for (auto* w : {&w3_big, &w4_big}) {
        for (auto& v : *w) v = static_cast<uint8_t>(next_rand());
    }
    bench_pair_vs_single("q3_big", w3_big.data(), kBigRows, kBlocks * 110, q3_bytes * 16,
                         jxvgpu_kernel_matvec_q3_k_q8_k_avx2);
    bench_pair_vs_single("q4_big", w4_big.data(), kBigRows, kBlocks * 144, q4_bytes * 16,
                         jxvgpu_kernel_matvec_q4_k_q8_k_avx2);

    return 0;
}
