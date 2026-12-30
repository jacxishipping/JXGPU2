#include "jxvgpu_kernels_abi.h"
#include "abi_validate.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#define JXVGPU_HAS_ARM_NEON_TU 1
#else
#define JXVGPU_HAS_ARM_NEON_TU 0
#endif

namespace {

#if JXVGPU_HAS_ARM_NEON_TU

inline float f16_bits_to_f32_neon(uint16_t half) noexcept {
    /* AArch64 FCVT: exact IEEE half -> single (subnormals, infinities and NaNs included). */
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(half))), 0);
}

#pragma pack(push, 1)
struct RawBlockQ8_0 {
    uint16_t d_f16;
    int8_t qs[32];
};

struct RawBlockQ4_0 {
    uint16_t d_f16;
    uint8_t qs[16];
};
#pragma pack(pop)

#endif

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_kernel_vec_add_f32_neon(const float* a, const float* b, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (a == nullptr || b == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        }
        for (; i < len; ++i) out[i] = a[i] + b[i];
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_neon(const float* a, const float* b, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (a == nullptr || b == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        }
        for (; i < len; ++i) out[i] = a[i] * b[i];
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_f32_neon(const float* a, const float* b, size_t len, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (len == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    if (a == nullptr || b == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end8 = len & ~static_cast<size_t>(7);
        for (; i < end8; i += 8) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        }
        double total = static_cast<double>(vaddvq_f32(vaddq_f32(acc0, acc1)));
        for (; i < len; ++i) total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        *out_sum = static_cast<float>(total);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)len; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_relu_f32_neon(const float* input, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (input == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const float32x4_t zero = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vmaxq_f32(vld1q_f32(input + i), zero));
        }
        for (; i < len; ++i) out[i] = input[i] > 0.0f ? input[i] : 0.0f;
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_f32_neon_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n, size_t row_start, size_t row_end
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end);
    if (chk != JXVGPU_STATUS_OK || m == 0 || k == 0 || n == 0 || row_start == row_end) return chk;
    try {
        constexpr size_t KC = 128;
        constexpr size_t NR = 8;
        alignas(64) float packed_b[KC * NR];
        std::memset(c_rows, 0, (row_end - row_start) * n * sizeof(float));

        for (size_t kk = 0; kk < k; kk += KC) {
            const size_t k_len = std::min(KC, k - kk);
            for (size_t jj = 0; jj < n; jj += NR) {
                const size_t j_len = std::min(NR, n - jj);
                const bool full_nr = (j_len == NR);
                for (size_t p = 0; p < k_len; ++p) {
                    const float* b_src = &b[(kk + p) * n + jj];
                    float* b_dst = &packed_b[p * NR];
                    if (full_nr) {
                        vst1q_f32(b_dst, vld1q_f32(b_src));
                        vst1q_f32(b_dst + 4, vld1q_f32(b_src + 4));
                    } else {
                        std::memcpy(b_dst, b_src, j_len * sizeof(float));
                        std::memset(b_dst + j_len, 0, (NR - j_len) * sizeof(float));
                    }
                }
                for (size_t i = row_start; i < row_end; ++i) {
                    const float* a_row = &a[i * k + kk];
                    float32x4_t c0 = vdupq_n_f32(0.0f);
                    float32x4_t c1 = vdupq_n_f32(0.0f);
                    for (size_t p = 0; p < k_len; ++p) {
                        const float* pb = &packed_b[p * NR];
                        const float32x4_t va = vdupq_n_f32(a_row[p]);
                        c0 = vfmaq_f32(c0, va, vld1q_f32(pb));
                        c1 = vfmaq_f32(c1, va, vld1q_f32(pb + 4));
                    }
                    float* cdst = &c_rows[(i - row_start) * n + jj];
                    if (full_nr) {
                        vst1q_f32(cdst, vaddq_f32(vld1q_f32(cdst), c0));
                        vst1q_f32(cdst + 4, vaddq_f32(vld1q_f32(cdst + 4), c1));
                    } else {
                        alignas(16) float tmp[NR];
                        vst1q_f32(tmp, c0);
                        vst1q_f32(tmp + 4, c1);
                        for (size_t j = 0; j < j_len; ++j) cdst[j] += tmp[j];
                    }
                }
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)c_rows; (void)m; (void)k; (void)n; (void)row_start; (void)row_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_neon(const float* input, size_t len, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (len == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    if (input == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end8 = len & ~static_cast<size_t>(7);
        for (; i < end8; i += 8) {
            acc0 = vaddq_f32(acc0, vld1q_f32(input + i));
            acc1 = vaddq_f32(acc1, vld1q_f32(input + i + 4));
        }
        double total = static_cast<double>(vaddvq_f32(vaddq_f32(acc0, acc1)));
        for (; i < len; ++i) total += static_cast<double>(input[i]);
        *out_sum = static_cast<float>(total);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)len; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_neon(
    const float* input, const float* weight, float* out, size_t len, float eps
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk = jxvgpu_abi::validate_rms_norm(input, weight, out, len, eps);
    if (chk != JXVGPU_STATUS_OK || len == 0) return chk;
    try {
        float32x4_t sq = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            const float32x4_t v = vld1q_f32(input + i);
            sq = vfmaq_f32(sq, v, v);
        }
        double sum_sq = static_cast<double>(vaddvq_f32(sq));
        for (; i < len; ++i) sum_sq += static_cast<double>(input[i]) * static_cast<double>(input[i]);
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(len)) + eps);
        const float32x4_t vinv = vdupq_n_f32(inv_rms);
        i = 0;
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(input + i), vinv), vld1q_f32(weight + i)));
        }
        for (; i < len; ++i) out[i] = input[i] * inv_rms * weight[i];
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)weight; (void)out; (void)len; (void)eps;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_neon(const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (num_blocks == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    return jxvgpu_kernel_matvec_q8_0_f32_neon(q8_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q8_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_neon(const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (num_blocks == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    return jxvgpu_kernel_matvec_q4_0_f32_neon(q4_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q4_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_f32_neon(const float* w, const float* x, float* out, size_t out_rows, size_t in_cols) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w, x, out, out_rows, in_cols, sizeof(float), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const size_t end4 = in_cols & ~static_cast<size_t>(3);
        for (size_t r = 0; r < out_rows; ++r) {
            const float* wr = w + r * in_cols;
            float32x4_t acc = vdupq_n_f32(0.0f);
            size_t c = 0;
            for (; c < end4; c += 4) acc = vfmaq_f32(acc, vld1q_f32(wr + c), vld1q_f32(x + c));
            float s = vaddvq_f32(acc);
            for (; c < in_cols; ++c) s += wr[c] * x[c];
            out[r] = s;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w; (void)x; (void)out; (void)out_rows; (void)in_cols;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_neon(const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_f16, x, out, out_rows, in_cols, sizeof(uint16_t), 2);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        for (size_t r = 0; r < out_rows; ++r) {
            const uint16_t* wr = w_f16 + r * in_cols;
            float32x4_t acc = vdupq_n_f32(0.0f);
            size_t c = 0;
            const size_t end4 = in_cols & ~static_cast<size_t>(3);
            for (; c < end4; c += 4) {
                float wv[4] = {
                    f16_bits_to_f32_neon(wr[c]), f16_bits_to_f32_neon(wr[c + 1]),
                    f16_bits_to_f32_neon(wr[c + 2]), f16_bits_to_f32_neon(wr[c + 3])
                };
                acc = vfmaq_f32(acc, vld1q_f32(wv), vld1q_f32(x + c));
            }
            float s = vaddvq_f32(acc);
            for (; c < in_cols; ++c) s += f16_bits_to_f32_neon(wr[c]) * x[c];
            out[r] = s;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_f16; (void)x; (void)out; (void)out_rows; (void)in_cols;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_neon(const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q8, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ8_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ8_0* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                const float* xb = x + b * 32;
                float32x4_t b_acc = vdupq_n_f32(0.0f);
                for (size_t g = 0; g < 32; g += 8) {
                    const int8x8_t q8 = vld1_s8(row[b].qs + g);
                    const int16x8_t q16 = vmovl_s8(q8);
                    const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                    const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                    b_acc = vfmaq_f32(b_acc, f0, vld1q_f32(xb + g));
                    b_acc = vfmaq_f32(b_acc, f1, vld1q_f32(xb + g + 4));
                }
                acc = vfmaq_f32(acc, b_acc, vd);
            }
            out[r] = vaddvq_f32(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_neon(const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
        const int8x16_t eight = vdupq_n_s8(8);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_0* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                const float* xb = x + b * 32;
                const uint8x16_t packed = vld1q_u8(row[b].qs);
                const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), eight);
                const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
                float32x4_t b_acc = vdupq_n_f32(0.0f);
                const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
                const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
                const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
                const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vld1q_f32(xb));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xb + 4));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vld1q_f32(xb + 8));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xb + 12));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vld1q_f32(xb + 16));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xb + 20));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vld1q_f32(xb + 24));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xb + 28));
                acc = vfmaq_f32(acc, b_acc, vd);
            }
            out[r] = vaddvq_f32(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

namespace {
#pragma pack(push, 1)
struct RawBlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d_f16;
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ6_K) == 210, "RawBlockQ6_K must be 210 bytes");
} // namespace

jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_neon(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q6k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ6_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
        const uint8x16_t mask_2b = vdupq_n_u8(0x03u);
        const int8x16_t bias32 = vdupq_n_s8(32);

        auto dot16 = [](int8x16_t q, const float* xp) -> float32x4_t {
            const int16x8_t lo = vmovl_s8(vget_low_s8(q));
            const int16x8_t hi = vmovl_s8(vget_high_s8(q));
            float32x4_t acc = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(xp));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(xp + 4));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(xp + 8));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(xp + 12));
            return acc;
        };

        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ6_K* row = base + r * blocks_per_row;
            float32x4_t row_acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ6_K& blk = row[b];
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(blk.d_f16));
                const float* xb = x + b * 256;
                float32x4_t b_acc = vdupq_n_f32(0.0f);
                for (size_t n_half = 0; n_half < 2; ++n_half) {
                    const float* yh = xb + n_half * 128;
                    const uint8_t* ql = blk.ql + n_half * 64;
                    const uint8_t* qh = blk.qh + n_half * 32;
                    const int8_t* sc = blk.scales + n_half * 8;
                    for (size_t is = 0; is < 2; ++is) {
                        const size_t l = is * 16;
                        const uint8x16_t ql0 = vld1q_u8(ql + l);
                        const uint8x16_t ql1 = vld1q_u8(ql + l + 32);
                        const uint8x16_t qh0 = vld1q_u8(qh + l);

                        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), vshlq_n_u8(vandq_u8(qh0, mask_2b), 4))), bias32);
                        const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), mask_2b), 4))), bias32);
                        const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), mask_2b), 4))), bias32);
                        const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), bias32);

                        b_acc = vfmaq_f32(b_acc, dot16(q1, yh + l), vdupq_n_f32(static_cast<float>(sc[is + 0])));
                        b_acc = vfmaq_f32(b_acc, dot16(q2, yh + l + 32), vdupq_n_f32(static_cast<float>(sc[is + 2])));
                        b_acc = vfmaq_f32(b_acc, dot16(q3, yh + l + 64), vdupq_n_f32(static_cast<float>(sc[is + 4])));
                        b_acc = vfmaq_f32(b_acc, dot16(q4, yh + l + 96), vdupq_n_f32(static_cast<float>(sc[is + 6])));
                    }
                }
                row_acc = vfmaq_f32(row_acc, b_acc, vd);
            }
            out[r] = vaddvq_f32(row_acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q6k; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_neon(
    const void* w_q4,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 32;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q4_0_f32_neon(
                w_q4, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

#if JXVGPU_HAS_ARM_NEON_TU
namespace {
#pragma pack(push, 1)
struct RawBlockQ4_1 {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ4_1) == 20, "RawBlockQ4_1 must be 20 bytes");
} // namespace
#endif

jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_neon(
    const void* w_q4_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) {
        return chk;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_1*>(w_q4_1);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
        auto dot16_u8 = [](uint8x16_t q16, const float* xp) -> float32x4_t {
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q16));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q16));
            float32x4_t a = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), vld1q_f32(xp));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vld1q_f32(xp + 4));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), vld1q_f32(xp + 8));
            return vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vld1q_f32(xp + 12));
        };
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_1* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float* xb = x + b * 32;
                float32x4_t xs = vaddq_f32(vaddq_f32(vld1q_f32(xb), vld1q_f32(xb + 4)),
                                           vaddq_f32(vld1q_f32(xb + 8), vld1q_f32(xb + 12)));
                xs = vaddq_f32(xs, vaddq_f32(vaddq_f32(vld1q_f32(xb + 16), vld1q_f32(xb + 20)),
                                             vaddq_f32(vld1q_f32(xb + 24), vld1q_f32(xb + 28))));
                const uint8x16_t p = vld1q_u8(row[b].qs);
                const float32x4_t t = vaddq_f32(dot16_u8(vandq_u8(p, mask_lo), xb),
                                                dot16_u8(vshrq_n_u8(p, 4), xb + 16));
                acc = vfmaq_f32(acc, xs, vdupq_n_f32(f16_bits_to_f32_neon(row[b].m_f16)));
                acc = vfmaq_f32(acc, t, vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16)));
            }
            out[r] = vaddvq_f32(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4_1; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_neon(
    const void* w_q8,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ8_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 32;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q8_0_f32_neon(
                w_q8, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_f32_neon(
    const void* w_q6k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ6_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q6k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 256;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q6_k_f32_neon(
                w_q6k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q6k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

#if JXVGPU_HAS_ARM_NEON_TU
namespace {
#pragma pack(push, 1)
struct RawBlockQ4_K {
    uint16_t d_f16;
    uint16_t dmin_f16;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct RawBlockQ5_0 {
    uint16_t d_f16;
    uint8_t qh[4];
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ4_K) == 144, "RawBlockQ4_K must be 144 bytes");
static_assert(sizeof(RawBlockQ5_0) == 22, "RawBlockQ5_0 must be 22 bytes");

inline void get_scale_min_k4_neon(size_t j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
} // namespace
#endif

jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_f32_neon(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q4k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ4_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        auto dot16_u8 = [](uint8x16_t q16, const float* xp) -> float32x4_t {
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q16));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q16));
            float32x4_t a = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), vld1q_f32(xp));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vld1q_f32(xp + 4));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), vld1q_f32(xp + 8));
            return vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vld1q_f32(xp + 12));
        };
        auto sum16 = [](const float* xp) -> float32x4_t {
            return vaddq_f32(vaddq_f32(vld1q_f32(xp), vld1q_f32(xp + 4)),
                             vaddq_f32(vld1q_f32(xp + 8), vld1q_f32(xp + 12)));
        };
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_K* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ4_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                const float dmin = f16_bits_to_f32_neon(blk.dmin_f16);
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    get_scale_min_k4_neon(2 * c + 0, blk.scales, sc1, m1);
                    get_scale_min_k4_neon(2 * c + 1, blk.scales, sc2, m2);
                    const uint8_t* qp = blk.qs + c * 32;
                    const float* xc = x + b * 256 + c * 64;
                    const uint8x16_t p0 = vld1q_u8(qp);
                    const uint8x16_t p1 = vld1q_u8(qp + 16);
                    const float32x4_t t_lo = vaddq_f32(dot16_u8(vandq_u8(p0, mask_lo), xc),
                                                       dot16_u8(vandq_u8(p1, mask_lo), xc + 16));
                    const float32x4_t xs_lo = vaddq_f32(sum16(xc), sum16(xc + 16));
                    acc = vfmaq_f32(acc, t_lo, vdupq_n_f32(d * static_cast<float>(sc1)));
                    acc = vfmsq_f32(acc, xs_lo, vdupq_n_f32(dmin * static_cast<float>(m1)));
                    const float32x4_t t_hi = vaddq_f32(dot16_u8(vshrq_n_u8(p0, 4), xc + 32),
                                                       dot16_u8(vshrq_n_u8(p1, 4), xc + 48));
                    const float32x4_t xs_hi = vaddq_f32(sum16(xc + 32), sum16(xc + 48));
                    acc = vfmaq_f32(acc, t_hi, vdupq_n_f32(d * static_cast<float>(sc2)));
                    acc = vfmsq_f32(acc, xs_hi, vdupq_n_f32(dmin * static_cast<float>(m2)));
                }
            }
            out[r] = vaddvq_f32(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4k; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_f32_neon(
    const void* w_q4k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 256;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q4_k_f32_neon(
                w_q4k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_f32_neon(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_0, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_0), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ5_0*>(w_q5_0);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_0* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                int8_t qbuf[32];
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    qbuf[i] = static_cast<int8_t>(static_cast<int>((byte & 0x0Fu) | (((qh >> i) & 1u) << 4)) - 16);
                    qbuf[i + 16] = static_cast<int8_t>(static_cast<int>(((byte >> 4) & 0x0Fu) | (((qh >> (i + 16)) & 1u) << 4)) - 16);
                }
                const float* xb = x + b * 32;
                float32x4_t blk_acc = vdupq_n_f32(0.0f);
                for (size_t off = 0; off < 32; off += 16) {
                    const int8x16_t q16 = vld1q_s8(qbuf + off);
                    const int16x8_t lo16 = vmovl_s8(vget_low_s8(q16));
                    const int16x8_t hi16 = vmovl_s8(vget_high_s8(q16));
                    blk_acc = vfmaq_f32(blk_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(xb + off));
                    blk_acc = vfmaq_f32(blk_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(xb + off + 4));
                    blk_acc = vfmaq_f32(blk_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(xb + off + 8));
                    blk_acc = vfmaq_f32(blk_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(xb + off + 12));
                }
                acc = vfmaq_f32(acc, blk_acc, vd);
            }
            out[r] = vaddvq_f32(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5_0; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_f32_neon(
    const void* w_q5_0,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_0)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5_0 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 32;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q5_0_f32_neon(
                w_q5_0, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5_0; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

#if JXVGPU_HAS_ARM_NEON_TU
namespace {
#pragma pack(push, 1)
struct RawBlockQ5_K {
    uint16_t d_f16;
    uint16_t dmin_f16;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct RawBlockQ5_1 {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t qh[4];
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ5_K) == 176, "RawBlockQ5_K must be 176 bytes");
static_assert(sizeof(RawBlockQ5_1) == 24, "RawBlockQ5_1 must be 24 bytes");

/* 16-lane signed int8 dot product: uses ARMv8.2 SDOT (vdotq_s32) when enabled, else portable ARMv8.0 vmull+vpadalq. */
inline int32_t dot16_s8_neon(int8x16_t a, int8x16_t b) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), a, b));
#else
    const int16x8_t p_lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    const int16x8_t p_hi = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    const int32x4_t acc = vpadalq_s16(vpaddlq_s16(p_lo), p_hi);
    return vaddvq_s32(acc);
#endif
}

inline int32_t dot32_s8_neon(int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), a0, b0);
    acc = vdotq_s32(acc, a1, b1);
    return vaddvq_s32(acc);
#else
    int32x4_t acc = vpaddlq_s16(vmull_s8(vget_low_s8(a0), vget_low_s8(b0)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(a0), vget_high_s8(b0)));
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a1), vget_low_s8(b1)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(a1), vget_high_s8(b1)));
    return vaddvq_s32(acc);
#endif
}

extern "C++" {
/* ---- Register-blocked legacy-quant x ActQ8_0 GEMV/GEMM (R weight rows x S tokens per tile) ----
 * Integer dot products accumulate into int32x4 lanes and are scaled into float32x4
 * accumulators once per block, so the block loop has no horizontal reduction, each
 * activation block is loaded once per R rows, and each weight block once per S tokens.
 * The SDOT variant is compiled for ARMv8.2-A+dotprod and selected at runtime. */
#if defined(__GNUC__) || defined(__clang__)
#define JXVGPU_NEON_DOTPROD_FN __attribute__((target("arch=armv8.2-a+dotprod")))
#define JXVGPU_NEON_HAS_DOTPROD_VARIANT 1
#else
#define JXVGPU_NEON_DOTPROD_FN
#define JXVGPU_NEON_HAS_DOTPROD_VARIANT 0
#endif

inline int32x4_t dot32_acc_base(int32x4_t acc, int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1) noexcept {
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a0), vget_low_s8(b0)));
    acc = vpadalq_s16(acc, vmull_high_s8(a0, b0));
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a1), vget_low_s8(b1)));
    acc = vpadalq_s16(acc, vmull_high_s8(a1, b1));
    return acc;
}

#if JXVGPU_NEON_HAS_DOTPROD_VARIANT
JXVGPU_NEON_DOTPROD_FN inline int32x4_t dot32_acc_sdot(int32x4_t acc, int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1) noexcept {
    return vdotq_s32(vdotq_s32(acc, a0, b0), a1, b1);
}
#endif

inline float32x4_t f16x4_to_f32(const uint16_t h[4]) noexcept {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h)));
}

/* Expands the 32 packed high bits of a Q5 block into 0x10 per lane: lanes 0..15 take
 * bits 0..15 (pairing with the low nibbles), lanes 16..31 bits 16..31 (high nibbles). */
inline void q5_high_bits(const uint8_t qh[4], uint8x16_t& h0, uint8x16_t& h1) noexcept {
    static const uint8_t kBit[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bit = vld1q_u8(kBit);
    const uint8x16_t sixteen = vdupq_n_u8(0x10);
    const uint8x16_t b01 = vcombine_u8(vdup_n_u8(qh[0]), vdup_n_u8(qh[1]));
    const uint8x16_t b23 = vcombine_u8(vdup_n_u8(qh[2]), vdup_n_u8(qh[3]));
    h0 = vandq_u8(vtstq_u8(b01, bit), sixteen);
    h1 = vandq_u8(vtstq_u8(b23, bit), sixteen);
}

struct TraitsQ4_0 {
    using Blk = RawBlockQ4_0;
    static constexpr bool kHasMin = false;
    /* decode() yields unsigned nibbles 0..15; the -8 offset is applied once per activation
     * block as -8 * sum(x) in the integer accumulator's seed (see kOffset). */
    static constexpr int32_t kOffset = 8;
    static inline void decode(const Blk& b, int8x16_t& q0, int8x16_t& q1) noexcept {
        const uint8x16_t p = vld1q_u8(b.qs);
        q0 = vreinterpretq_s8_u8(vandq_u8(p, vdupq_n_u8(0x0F)));
        q1 = vreinterpretq_s8_u8(vshrq_n_u8(p, 4));
    }
    static inline uint16_t d(const Blk& b) noexcept { return b.d_f16; }
    static inline uint16_t m(const Blk&) noexcept { return 0; }
};

struct TraitsQ8_0 {
    using Blk = RawBlockQ8_0;
    static constexpr bool kHasMin = false;
    static constexpr int32_t kOffset = 0;
    static inline void decode(const Blk& b, int8x16_t& q0, int8x16_t& q1) noexcept {
        q0 = vld1q_s8(b.qs);
        q1 = vld1q_s8(b.qs + 16);
    }
    static inline uint16_t d(const Blk& b) noexcept { return b.d_f16; }
    static inline uint16_t m(const Blk&) noexcept { return 0; }
};

struct TraitsQ5_0 {
    using Blk = RawBlockQ5_0;
    static constexpr bool kHasMin = false;
    static constexpr int32_t kOffset = 16;
    static inline void decode(const Blk& b, int8x16_t& q0, int8x16_t& q1) noexcept {
        uint8x16_t h0, h1;
        q5_high_bits(b.qh, h0, h1);
        const uint8x16_t p = vld1q_u8(b.qs);
        q0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p, vdupq_n_u8(0x0F)), h0));
        q1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p, 4), h1));
    }
    static inline uint16_t d(const Blk& b) noexcept { return b.d_f16; }
    static inline uint16_t m(const Blk&) noexcept { return 0; }
};

struct TraitsQ5_1 {
    using Blk = RawBlockQ5_1;
    static constexpr bool kHasMin = true;
    static constexpr int32_t kOffset = 0;
    static inline void decode(const Blk& b, int8x16_t& q0, int8x16_t& q1) noexcept {
        uint8x16_t h0, h1;
        q5_high_bits(b.qh, h0, h1);
        const uint8x16_t p = vld1q_u8(b.qs);
        q0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p, vdupq_n_u8(0x0F)), h0));
        q1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p, 4), h1));
    }
    static inline uint16_t d(const Blk& b) noexcept { return b.d_f16; }
    static inline uint16_t m(const Blk& b) noexcept { return b.m_f16; }
};

#define JXVGPU_DEFINE_LEGACY_TILE(NAME, ATTR, DOT)                                                 \
template <typename T, size_t R, size_t S>                                                         \
ATTR inline void NAME(const typename T::Blk* const* rows, const jxvgpu_act_q8_0_block_t* const* xs,\
                      size_t blocks, float* const* outs) noexcept {                               \
    float32x4_t acc[R][S];                                                                         \
    float macc[R][S];                                                                              \
    for (size_t r = 0; r < R; ++r)                                                                 \
        for (size_t s = 0; s < S; ++s) { acc[r][s] = vdupq_n_f32(0.0f); macc[r][s] = 0.0f; }       \
    for (size_t b = 0; b < blocks; ++b) {                                                          \
        int8x16_t x0[S], x1[S];                                                                    \
        float dx[S], sx[S];                                                                        \
        int32x4_t seed[S];                                                                         \
        for (size_t s = 0; s < S; ++s) {                                                           \
            x0[s] = vld1q_s8(xs[s][b].qs);                                                         \
            x1[s] = vld1q_s8(xs[s][b].qs + 16);                                                    \
            dx[s] = xs[s][b].d;                                                                    \
            seed[s] = T::kOffset == 0 ? vdupq_n_s32(0) : vsetq_lane_s32(-T::kOffset * (             \
                static_cast<int32_t>(xs[s][b].sum_q_lo) + static_cast<int32_t>(xs[s][b].sum_q_hi)),  \
                vdupq_n_s32(0), 0);                                                                \
            if (T::kHasMin) sx[s] = dx[s] * static_cast<float>(                                    \
                static_cast<int32_t>(xs[s][b].sum_q_lo) + static_cast<int32_t>(xs[s][b].sum_q_hi));\
        }                                                                                          \
        uint16_t hd[4] = {0, 0, 0, 0}, hm[4] = {0, 0, 0, 0};                                       \
        for (size_t r = 0; r < R; ++r) { hd[r] = T::d(rows[r][b]); if (T::kHasMin) hm[r] = T::m(rows[r][b]); } \
        float dw[4], mw[4];                                                                        \
        vst1q_f32(dw, f16x4_to_f32(hd));                                                           \
        if (T::kHasMin) vst1q_f32(mw, f16x4_to_f32(hm));                                           \
        for (size_t r = 0; r < R; ++r) {                                                           \
            int8x16_t q0, q1;                                                                      \
            T::decode(rows[r][b], q0, q1);                                                         \
            for (size_t s = 0; s < S; ++s) {                                                       \
                const int32x4_t d = DOT(seed[s], q0, q1, x0[s], x1[s]);                            \
                acc[r][s] = vfmaq_n_f32(acc[r][s], vcvtq_f32_s32(d), dw[r] * dx[s]);               \
                if (T::kHasMin) macc[r][s] += mw[r] * sx[s];                                       \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
    for (size_t r = 0; r < R; ++r)                                                                 \
        for (size_t s = 0; s < S; ++s) outs[s][r] = vaddvq_f32(acc[r][s]) + macc[r][s];           \
}

#define JXVGPU_DEFINE_LEGACY_DRIVER(NAME, ATTR, TILE, GEMV4)                                            \
template <typename T>                                                                             \
ATTR inline void NAME(const typename T::Blk* base, const jxvgpu_act_q8_0_block_t* qx, float* out, \
                      size_t seq_len, size_t out_rows, size_t bpr, size_t out_stride) noexcept {  \
    for (size_t s0 = 0; s0 < seq_len; s0 += 4) {                                                   \
        const size_t sn = std::min<size_t>(4, seq_len - s0);                                       \
        const jxvgpu_act_q8_0_block_t* xs[4] = {nullptr, nullptr, nullptr, nullptr};              \
        for (size_t s = 0; s < sn; ++s) xs[s] = qx + (s0 + s) * bpr;                               \
        for (size_t r0 = 0; r0 < out_rows; r0 += 4) {                                              \
            const size_t rn = std::min<size_t>(4, out_rows - r0);                                  \
            const typename T::Blk* rows[4] = {nullptr, nullptr, nullptr, nullptr};                \
            for (size_t r = 0; r < rn; ++r) rows[r] = base + (r0 + r) * bpr;                       \
            float* outs[4] = {nullptr, nullptr, nullptr, nullptr};                                 \
            for (size_t s = 0; s < sn; ++s) outs[s] = out + (s0 + s) * out_stride + r0;            \
            if (rn == 4 && sn == 4) TILE<T, 4, 4>(rows, xs, bpr, outs);                            \
            else if (rn == 4 && sn == 1) GEMV4<T>(rows, xs[0], bpr, outs[0]);                      \
            else if (rn == 4 && sn == 2) TILE<T, 4, 2>(rows, xs, bpr, outs);                       \
            else if (rn == 4 && sn == 3) TILE<T, 4, 3>(rows, xs, bpr, outs);                       \
            else {                                                                                 \
                for (size_t r = 0; r < rn; ++r)                                                    \
                    for (size_t s = 0; s < sn; ++s) {                                              \
                        const typename T::Blk* one_row[1] = {rows[r]};                             \
                        const jxvgpu_act_q8_0_block_t* one_x[1] = {xs[s]};                         \
                        float* one_out[1] = {outs[s] + r};                                         \
                        TILE<T, 1, 1>(one_row, one_x, bpr, one_out);                               \
                    }                                                                              \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
}

/* Decode hot path (R = 4 rows, S = 1 token): scales are formed as one vector multiply and
 * applied with lane FMAs, with the four rows' accumulators kept in registers. */
#define JXVGPU_DEFINE_LEGACY_GEMV4(NAME, ATTR, DOT)                                                \
template <typename T>                                                                             \
ATTR inline void NAME(const typename T::Blk* const* rows, const jxvgpu_act_q8_0_block_t* x,       \
                      size_t blocks, float* out) noexcept {                                       \
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;                                 \
    float32x4_t m4 = vdupq_n_f32(0.0f);                                                            \
    const typename T::Blk* r0 = rows[0];                                                           \
    const typename T::Blk* r1 = rows[1];                                                           \
    const typename T::Blk* r2 = rows[2];                                                           \
    const typename T::Blk* r3 = rows[3];                                                           \
    for (size_t b = 0; b < blocks; ++b) {                                                          \
        const int8x16_t x0 = vld1q_s8(x[b].qs), x1 = vld1q_s8(x[b].qs + 16);                       \
        const int32_t sq = static_cast<int32_t>(x[b].sum_q_lo) + static_cast<int32_t>(x[b].sum_q_hi); \
        const int32x4_t seed = T::kOffset == 0 ? vdupq_n_s32(0)                                    \
                                               : vsetq_lane_s32(-T::kOffset * sq, vdupq_n_s32(0), 0); \
        const uint16_t hd[4] = {T::d(r0[b]), T::d(r1[b]), T::d(r2[b]), T::d(r3[b])};               \
        const float32x4_t sc = vmulq_n_f32(f16x4_to_f32(hd), x[b].d);                              \
        int8x16_t q0, q1;                                                                          \
        T::decode(r0[b], q0, q1);                                                                  \
        a0 = vfmaq_laneq_f32(a0, vcvtq_f32_s32(DOT(seed, q0, q1, x0, x1)), sc, 0);                 \
        T::decode(r1[b], q0, q1);                                                                  \
        a1 = vfmaq_laneq_f32(a1, vcvtq_f32_s32(DOT(seed, q0, q1, x0, x1)), sc, 1);                 \
        T::decode(r2[b], q0, q1);                                                                  \
        a2 = vfmaq_laneq_f32(a2, vcvtq_f32_s32(DOT(seed, q0, q1, x0, x1)), sc, 2);                 \
        T::decode(r3[b], q0, q1);                                                                  \
        a3 = vfmaq_laneq_f32(a3, vcvtq_f32_s32(DOT(seed, q0, q1, x0, x1)), sc, 3);                 \
        if (T::kHasMin) {                                                                          \
            const uint16_t hm[4] = {T::m(r0[b]), T::m(r1[b]), T::m(r2[b]), T::m(r3[b])};           \
            m4 = vfmaq_n_f32(m4, f16x4_to_f32(hm), x[b].d * static_cast<float>(sq));               \
        }                                                                                          \
    }                                                                                              \
    /* Horizontal sums of a0..a3 into one vector {sum a0, sum a1, sum a2, sum a3}. */              \
    const float32x4_t p01 = vpaddq_f32(a0, a1), p23 = vpaddq_f32(a2, a3);                          \
    vst1q_f32(out, vaddq_f32(vpaddq_f32(p01, p23), m4));                                           \
}

JXVGPU_DEFINE_LEGACY_TILE(legacy_tile_base, , dot32_acc_base)
JXVGPU_DEFINE_LEGACY_GEMV4(legacy_gemv4_base, , dot32_acc_base)
JXVGPU_DEFINE_LEGACY_DRIVER(legacy_gemm_base, , legacy_tile_base, legacy_gemv4_base)
#if JXVGPU_NEON_HAS_DOTPROD_VARIANT
JXVGPU_DEFINE_LEGACY_TILE(legacy_tile_sdot, JXVGPU_NEON_DOTPROD_FN, dot32_acc_sdot)
JXVGPU_DEFINE_LEGACY_GEMV4(legacy_gemv4_sdot, JXVGPU_NEON_DOTPROD_FN, dot32_acc_sdot)
JXVGPU_DEFINE_LEGACY_DRIVER(legacy_gemm_sdot, JXVGPU_NEON_DOTPROD_FN, legacy_tile_sdot, legacy_gemv4_sdot)
#endif

inline bool neon_cpu_has_dotprod() noexcept {
#if defined(__APPLE__)
    return true;
#elif defined(__linux__) && defined(__aarch64__)
    static const bool has = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    return has;
#else
    return false;
#endif
}


/* ---- i8mm (SMMLA) path for GEMM tiles of 4 weight rows x 4 tokens ----
 * SMMLA multiplies a 2x8 int8 block by an 8x2 int8 block into a 2x2 int32 tile, i.e. lanes
 * {r0s0, r0s1, r1s0, r1s1}. Per 32-weight block, the integer tile is scaled with a single
 * vector FMA by {dw0*dx0, dw0*dx1, dw1*dx0, dw1*dx1}, so float work drops 4x relative to the
 * SDOT tile and integer throughput doubles. Selected at runtime via HWCAP2_I8MM. */
#if (defined(__GNUC__) || defined(__clang__)) && defined(__linux__)
#define JXVGPU_NEON_I8MM_FN __attribute__((target("arch=armv8.2-a+dotprod+i8mm")))
#define JXVGPU_NEON_HAS_I8MM_VARIANT 1
#else
#define JXVGPU_NEON_I8MM_FN
#define JXVGPU_NEON_HAS_I8MM_VARIANT 0
#endif

inline bool neon_cpu_has_i8mm() noexcept {
#if defined(__linux__) && defined(__aarch64__) && defined(HWCAP2_I8MM)
    static const bool has = (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
    return has;
#elif defined(__linux__) && defined(__aarch64__)
    static const bool has = (getauxval(AT_HWCAP2) & (1UL << 13)) != 0;
    return has;
#else
    return false;
#endif
}

#if JXVGPU_NEON_HAS_I8MM_VARIANT
/* Interleaves two 16-lane int8 vectors 8 bytes at a time: {a[0:8], b[0:8]} and {a[8:16], b[8:16]}. */
inline void zip8(int8x16_t a, int8x16_t b, int8x16_t& lo, int8x16_t& hi) noexcept {
    lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
}

/* One 32-weight activation block of 4 tokens, pre-interleaved for SMMLA (packed once per GEMM). */
struct PackedAct4 {
    int8x16_t x[2][4];   /* [token pair][k chunk of 8] */
    float32x4_t dx[2];   /* {dx(2sp), dx(2sp+1), dx(2sp), dx(2sp+1)} */
    float32x4_t sx[2];   /* same layout, dx * sum(q) (for formats with a min) */
    int32x4_t sq[2];     /* {sum(q)(2sp), sum(q)(2sp+1), sum(q)(2sp), sum(q)(2sp+1)} */
};

JXVGPU_NEON_I8MM_FN inline void pack_act4(const jxvgpu_act_q8_0_block_t* const* xs, size_t blocks,
                                          PackedAct4* dst) noexcept {
    for (size_t b = 0; b < blocks; ++b) {
        for (size_t sp = 0; sp < 2; ++sp) {
            const jxvgpu_act_q8_0_block_t& a0 = xs[2 * sp][b];
            const jxvgpu_act_q8_0_block_t& a1 = xs[2 * sp + 1][b];
            zip8(vld1q_s8(a0.qs), vld1q_s8(a1.qs), dst[b].x[sp][0], dst[b].x[sp][1]);
            zip8(vld1q_s8(a0.qs + 16), vld1q_s8(a1.qs + 16), dst[b].x[sp][2], dst[b].x[sp][3]);
            const float d2[4] = {a0.d, a1.d, a0.d, a1.d};
            dst[b].dx[sp] = vld1q_f32(d2);
            const float s0 = a0.d * static_cast<float>(static_cast<int32_t>(a0.sum_q_lo) + static_cast<int32_t>(a0.sum_q_hi));
            const float s1 = a1.d * static_cast<float>(static_cast<int32_t>(a1.sum_q_lo) + static_cast<int32_t>(a1.sum_q_hi));
            const float sv[4] = {s0, s1, s0, s1};
            dst[b].sx[sp] = vld1q_f32(sv);
            const int32_t q0s = static_cast<int32_t>(a0.sum_q_lo) + static_cast<int32_t>(a0.sum_q_hi);
            const int32_t q1s = static_cast<int32_t>(a1.sum_q_lo) + static_cast<int32_t>(a1.sum_q_hi);
            const int32_t qv[4] = {q0s, q1s, q0s, q1s};
            dst[b].sq[sp] = vld1q_s32(qv);
        }
    }
}

template <typename T>
JXVGPU_NEON_I8MM_FN inline void legacy_tile_i8mm_4x4(const typename T::Blk* const* rows, const PackedAct4* xa,
                                                     size_t blocks, float* const* outs) noexcept {
    /* acc[rp][sp]: lanes {r(2rp) s(2sp), r(2rp) s(2sp+1), r(2rp+1) s(2sp), r(2rp+1) s(2sp+1)} */
    float32x4_t acc[2][2];
    for (size_t i = 0; i < 2; ++i)
        for (size_t k = 0; k < 2; ++k) acc[i][k] = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < blocks; ++b) {
        const PackedAct4& a = xa[b];
        uint16_t hd[4], hm[4] = {0, 0, 0, 0};
        for (size_t r = 0; r < 4; ++r) { hd[r] = T::d(rows[r][b]); if (T::kHasMin) hm[r] = T::m(rows[r][b]); }
        const float32x4_t dw = f16x4_to_f32(hd);
        const float32x4_t mw = T::kHasMin ? f16x4_to_f32(hm) : vdupq_n_f32(0.0f);
        for (size_t rp = 0; rp < 2; ++rp) {
            int8x16_t q00, q01, q10, q11;
            T::decode(rows[2 * rp][b], q00, q01);
            T::decode(rows[2 * rp + 1][b], q10, q11);
            int8x16_t wp[4];
            zip8(q00, q10, wp[0], wp[1]);
            zip8(q01, q11, wp[2], wp[3]);
            /* {dw(2rp), dw(2rp), dw(2rp+1), dw(2rp+1)} */
            const float32x4_t dwr = rp == 0 ? vzip1q_f32(dw, dw) : vzip2q_f32(dw, dw);
            const float32x4_t mwr = rp == 0 ? vzip1q_f32(mw, mw) : vzip2q_f32(mw, mw);
            for (size_t sp = 0; sp < 2; ++sp) {
                int32x4_t i = vmmlaq_s32(T::kOffset == 0 ? vdupq_n_s32(0) : vmulq_n_s32(a.sq[sp], -T::kOffset),
                                         wp[0], a.x[sp][0]);
                i = vmmlaq_s32(i, wp[1], a.x[sp][1]);
                i = vmmlaq_s32(i, wp[2], a.x[sp][2]);
                i = vmmlaq_s32(i, wp[3], a.x[sp][3]);
                acc[rp][sp] = vfmaq_f32(acc[rp][sp], vcvtq_f32_s32(i), vmulq_f32(dwr, a.dx[sp]));
                if (T::kHasMin) acc[rp][sp] = vfmaq_f32(acc[rp][sp], mwr, a.sx[sp]);
            }
        }
    }
    for (size_t rp = 0; rp < 2; ++rp)
        for (size_t sp = 0; sp < 2; ++sp) {
            float v[4];
            vst1q_f32(v, acc[rp][sp]);
            outs[2 * sp][2 * rp] = v[0];
            outs[2 * sp + 1][2 * rp] = v[1];
            outs[2 * sp][2 * rp + 1] = v[2];
            outs[2 * sp + 1][2 * rp + 1] = v[3];
        }
}

/* GEMM driver: full 4x4 tiles go through SMMLA, every tail through the SDOT tiles. */
template <typename T>
JXVGPU_NEON_I8MM_FN inline void legacy_gemm_i8mm(const typename T::Blk* base, const jxvgpu_act_q8_0_block_t* qx,
                                                 float* out, size_t seq_len, size_t out_rows, size_t bpr,
                                                 size_t out_stride, PackedAct4* packed) noexcept {
    const size_t full_s = seq_len / 4 * 4, full_r = out_rows / 4 * 4;
    for (size_t s0 = 0; s0 < full_s; s0 += 4) {
        const jxvgpu_act_q8_0_block_t* xs[4];
        for (size_t s = 0; s < 4; ++s) xs[s] = qx + (s0 + s) * bpr;
        pack_act4(xs, bpr, packed);
        for (size_t r0 = 0; r0 < full_r; r0 += 4) {
            const typename T::Blk* rows[4];
            for (size_t r = 0; r < 4; ++r) rows[r] = base + (r0 + r) * bpr;
            float* outs[4];
            for (size_t s = 0; s < 4; ++s) outs[s] = out + (s0 + s) * out_stride + r0;
            legacy_tile_i8mm_4x4<T>(rows, packed, bpr, outs);
        }
        if (full_r < out_rows) {
            /* Row tail: SDOT on the remaining rows for these 4 tokens. */
            for (size_t r = full_r; r < out_rows; ++r)
                for (size_t s = 0; s < 4; ++s) {
                    const typename T::Blk* one_row[1] = {base + r * bpr};
                    const jxvgpu_act_q8_0_block_t* one_x[1] = {xs[s]};
                    float* one_out[1] = {out + (s0 + s) * out_stride + r};
                    legacy_tile_sdot<T, 1, 1>(one_row, one_x, bpr, one_out);
                }
        }
    }
    if (full_s < seq_len) {
        legacy_gemm_sdot<T>(base, qx + full_s * bpr, out + full_s * out_stride, seq_len - full_s, out_rows,
                            bpr, out_stride);
    }
}
#endif

/* Validates arguments, then runs the register-blocked GEMM (seq_len == 1 is the GEMV). */
template <typename T>
jxvgpu_status_t legacy_gemm_neon(const void* w, const jxvgpu_act_q8_0_block_t* qx, float* out,
                                 size_t seq_len, size_t out_rows, size_t bpr, size_t out_stride) noexcept {
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, bpr, sizeof(typename T::Blk)) ||
        jxvgpu_abi::mul3_overflows(seq_len, bpr, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w == nullptr || (bpr > 0 && qx == nullptr) || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    const auto* base = static_cast<const typename T::Blk*>(w);
#if JXVGPU_NEON_HAS_I8MM_VARIANT
    if (seq_len >= 4 && out_rows >= 4 && neon_cpu_has_i8mm() && neon_cpu_has_dotprod()) {
        PackedAct4* packed = static_cast<PackedAct4*>(std::aligned_alloc(16, ((bpr * sizeof(PackedAct4) + 15) / 16) * 16));
        if (packed != nullptr) {
            legacy_gemm_i8mm<T>(base, qx, out, seq_len, out_rows, bpr, out_stride, packed);
            std::free(packed);
            return JXVGPU_STATUS_OK;
        }
    }
#endif
#if JXVGPU_NEON_HAS_DOTPROD_VARIANT
    if (neon_cpu_has_dotprod()) {
        legacy_gemm_sdot<T>(base, qx, out, seq_len, out_rows, bpr, out_stride);
        return JXVGPU_STATUS_OK;
    }
#endif
    legacy_gemm_base<T>(base, qx, out, seq_len, out_rows, bpr, out_stride);
    return JXVGPU_STATUS_OK;
}
} // extern "C++"
} // namespace
#endif

jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_f32_neon(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5k, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_K), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        auto dot16_u8 = [](uint8x16_t q16, const float* xp) -> float32x4_t {
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q16));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q16));
            float32x4_t a = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), vld1q_f32(xp));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vld1q_f32(xp + 4));
            a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), vld1q_f32(xp + 8));
            return vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vld1q_f32(xp + 12));
        };
        auto sum16 = [](const float* xp) -> float32x4_t {
            return vaddq_f32(vaddq_f32(vld1q_f32(xp), vld1q_f32(xp + 4)),
                             vaddq_f32(vld1q_f32(xp + 8), vld1q_f32(xp + 12)));
        };
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_K* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ5_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                const float dmin = f16_bits_to_f32_neon(blk.dmin_f16);
                const uint8x16_t qh0 = vld1q_u8(blk.qh);
                const uint8x16_t qh1 = vld1q_u8(blk.qh + 16);
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    get_scale_min_k4_neon(2 * c + 0, blk.scales, sc1, m1);
                    get_scale_min_k4_neon(2 * c + 1, blk.scales, sc2, m2);
                    const uint8_t* qp = blk.qs + c * 32;
                    const float* xc = x + b * 256 + c * 64;
                    const uint8x16_t p0 = vld1q_u8(qp);
                    const uint8x16_t p1 = vld1q_u8(qp + 16);
                    const uint8x16_t u1v = vdupq_n_u8(static_cast<uint8_t>(1u << (2 * c)));
                    const uint8x16_t u2v = vdupq_n_u8(static_cast<uint8_t>(2u << (2 * c)));
                    const uint8x16_t sixteen = vdupq_n_u8(16);
                    const uint8x16_t ql0 = vorrq_u8(vandq_u8(p0, mask_lo), vandq_u8(vtstq_u8(qh0, u1v), sixteen));
                    const uint8x16_t ql1 = vorrq_u8(vandq_u8(p1, mask_lo), vandq_u8(vtstq_u8(qh1, u1v), sixteen));
                    const uint8x16_t qhi0 = vorrq_u8(vshrq_n_u8(p0, 4), vandq_u8(vtstq_u8(qh0, u2v), sixteen));
                    const uint8x16_t qhi1 = vorrq_u8(vshrq_n_u8(p1, 4), vandq_u8(vtstq_u8(qh1, u2v), sixteen));
                    const float32x4_t t_lo = vaddq_f32(dot16_u8(ql0, xc), dot16_u8(ql1, xc + 16));
                    const float32x4_t xs_lo = vaddq_f32(sum16(xc), sum16(xc + 16));
                    acc = vfmaq_f32(acc, t_lo, vdupq_n_f32(d * static_cast<float>(sc1)));
                    acc = vfmsq_f32(acc, xs_lo, vdupq_n_f32(dmin * static_cast<float>(m1)));
                    const float32x4_t t_hi = vaddq_f32(dot16_u8(qhi0, xc + 32), dot16_u8(qhi1, xc + 48));
                    const float32x4_t xs_hi = vaddq_f32(sum16(xc + 32), sum16(xc + 48));
                    acc = vfmaq_f32(acc, t_hi, vdupq_n_f32(d * static_cast<float>(sc2)));
                    acc = vfmsq_f32(acc, xs_hi, vdupq_n_f32(dmin * static_cast<float>(m2)));
                }
            }
            out[r] = vaddvq_f32(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5k; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_f32_neon(
    const void* w_q5k,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 256;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q5_k_f32_neon(
                w_q5k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* --- ARM64 NEON ActQ8_0 Quantized-Activation Integer SIMD Kernels (ABI 0.10.0) --- */

jxvgpu_status_t jxvgpu_quantize_act_q8_0_f32_neon(
    const float* x,
    jxvgpu_act_q8_0_block_t* out_blocks,
    size_t num_blocks
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (num_blocks == 0) return JXVGPU_STATUS_OK;
    if (x == nullptr || out_blocks == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const float32x4_t vmin = vdupq_n_f32(-127.0f);
        const float32x4_t vmax = vdupq_n_f32(127.0f);
        for (size_t b = 0; b < num_blocks; ++b) {
            const float* xb = x + b * 32;
            float32x4_t m = vdupq_n_f32(0.0f);
            for (size_t i = 0; i < 32; i += 4) {
                m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
            }
            const float amax = vmaxvq_f32(m);
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const float32x4_t vid = vdupq_n_f32(id);

            auto quant16 = [&](const float* src, int8_t* dst) -> int16_t {
                const int32x4_t i0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + 0), vid), vmin), vmax));
                const int32x4_t i1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + 4), vid), vmin), vmax));
                const int32x4_t i2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + 8), vid), vmin), vmax));
                const int32x4_t i3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + 12), vid), vmin), vmax));
                const int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                const int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                const int8x16_t q16 = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
                vst1q_s8(dst, q16);
                return static_cast<int16_t>(vaddvq_s16(vaddq_s16(p01, p23)));
            };
            out_blocks[b].d = d;
            out_blocks[b].sum_q_lo = quant16(xb, out_blocks[b].qs);
            out_blocks[b].sum_q_hi = quant16(xb + 16, out_blocks[b].qs + 16);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)x; (void)out_blocks; (void)num_blocks;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_neon(
    const void* w_q4,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    return legacy_gemm_neon<TraitsQ4_0>(w_q4, qx, out, 1, out_rows, blocks_per_row, out_rows);
#else
    (void)w_q4; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_neon(
    const void* w_q8,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    return legacy_gemm_neon<TraitsQ8_0>(w_q8, qx, out, 1, out_rows, blocks_per_row, out_rows);
#else
    (void)w_q8; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_neon(
    const void* w_q5,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    return legacy_gemm_neon<TraitsQ5_0>(w_q5, qx, out, 1, out_rows, blocks_per_row, out_rows);
#else
    (void)w_q5; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_0_neon(
    const void* w_q4k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ4_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_K*>(w_q4k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ4_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                const float dmin = f16_bits_to_f32_neon(blk.dmin_f16);
                float d_acc = 0.0f, m_acc = 0.0f;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4_neon(2 * c, blk.scales, sc0, m0);
                    get_scale_min_k4_neon(2 * c + 1, blk.scales, sc1, m1);
                    const jxvgpu_act_q8_0_block_t& qa = qx[b * 8 + 2 * c];
                    const jxvgpu_act_q8_0_block_t& qb = qx[b * 8 + 2 * c + 1];
                    const uint8x16_t p0 = vld1q_u8(blk.qs + c * 32);
                    const uint8x16_t p1 = vld1q_u8(blk.qs + c * 32 + 16);
                    const int32_t dot0 = dot32_s8_neon(
                        vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)),
                        vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)),
                        vld1q_s8(qa.qs), vld1q_s8(qa.qs + 16));
                    const int32_t dot1 = dot32_s8_neon(
                        vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),
                        vld1q_s8(qb.qs), vld1q_s8(qb.qs + 16));
                    const int32_t sq0 = static_cast<int32_t>(qa.sum_q_lo) + static_cast<int32_t>(qa.sum_q_hi);
                    const int32_t sq1 = static_cast<int32_t>(qb.sum_q_lo) + static_cast<int32_t>(qb.sum_q_hi);
                    d_acc += qa.d * static_cast<float>(dot0 * static_cast<int32_t>(sc0))
                           + qb.d * static_cast<float>(dot1 * static_cast<int32_t>(sc1));
                    m_acc += qa.d * static_cast<float>(sq0 * static_cast<int32_t>(m0))
                           + qb.d * static_cast<float>(sq1 * static_cast<int32_t>(m1));
                }
                sum += d * d_acc - dmin * m_acc;
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4k; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_0_neon(
    const void* w_q5k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ5_K*>(w_q5k);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        const uint8x16_t sixteen = vdupq_n_u8(16);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ5_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                const float dmin = f16_bits_to_f32_neon(blk.dmin_f16);
                const uint8x16_t qh0 = vld1q_u8(blk.qh);
                const uint8x16_t qh1 = vld1q_u8(blk.qh + 16);
                float d_acc = 0.0f, m_acc = 0.0f;
                for (size_t c = 0; c < 4; ++c) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4_neon(2 * c, blk.scales, sc0, m0);
                    get_scale_min_k4_neon(2 * c + 1, blk.scales, sc1, m1);
                    const jxvgpu_act_q8_0_block_t& qa = qx[b * 8 + 2 * c];
                    const jxvgpu_act_q8_0_block_t& qb = qx[b * 8 + 2 * c + 1];
                    const uint8x16_t p0 = vld1q_u8(blk.qs + c * 32);
                    const uint8x16_t p1 = vld1q_u8(blk.qs + c * 32 + 16);
                    const uint8x16_t u1v = vdupq_n_u8(static_cast<uint8_t>(1u << (2 * c)));
                    const uint8x16_t u2v = vdupq_n_u8(static_cast<uint8_t>(2u << (2 * c)));
                    const int8x16_t ql0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p0, mask_lo), vandq_u8(vtstq_u8(qh0, u1v), sixteen)));
                    const int8x16_t ql1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p1, mask_lo), vandq_u8(vtstq_u8(qh1, u1v), sixteen)));
                    const int8x16_t qhi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p0, 4), vandq_u8(vtstq_u8(qh0, u2v), sixteen)));
                    const int8x16_t qhi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p1, 4), vandq_u8(vtstq_u8(qh1, u2v), sixteen)));
                    const int32_t dot0 = dot32_s8_neon(ql0, ql1, vld1q_s8(qa.qs), vld1q_s8(qa.qs + 16));
                    const int32_t dot1 = dot32_s8_neon(qhi0, qhi1, vld1q_s8(qb.qs), vld1q_s8(qb.qs + 16));
                    const int32_t sq0 = static_cast<int32_t>(qa.sum_q_lo) + static_cast<int32_t>(qa.sum_q_hi);
                    const int32_t sq1 = static_cast<int32_t>(qb.sum_q_lo) + static_cast<int32_t>(qb.sum_q_hi);
                    d_acc += qa.d * static_cast<float>(dot0 * static_cast<int32_t>(sc0))
                           + qb.d * static_cast<float>(dot1 * static_cast<int32_t>(sc1));
                    m_acc += qa.d * static_cast<float>(sq0 * static_cast<int32_t>(m0))
                           + qb.d * static_cast<float>(sq1 * static_cast<int32_t>(m1));
                }
                sum += d * d_acc - dmin * m_acc;
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5k; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_0_neon(
    const void* w_q6k,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ6_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q6k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ6_K*>(w_q6k);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
        const uint8x16_t mask_03 = vdupq_n_u8(0x03);
        const int8x16_t thirty_two = vdupq_n_s8(32);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ6_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ6_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                float blk_sum = 0.0f;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const uint8_t* ql = blk.ql + nh * 64;
                    const uint8_t* qh = blk.qh + nh * 32;
                    const int8_t* sc = blk.scales + nh * 8;
                    const jxvgpu_act_q8_0_block_t* qb = qx + b * 8 + nh * 4;
                    for (size_t half16 = 0; half16 < 2; ++half16) {
                        const uint8x16_t ql0 = vld1q_u8(ql + half16 * 16);
                        const uint8x16_t ql1 = vld1q_u8(ql + 32 + half16 * 16);
                        const uint8x16_t qhv = vld1q_u8(qh + half16 * 16);
                        const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_0f), vshlq_n_u8(vandq_u8(qhv, mask_03), 4))), thirty_two);
                        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask_03), 4))), thirty_two);
                        const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask_03), 4))), thirty_two);
                        const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), thirty_two);
                        const int32_t d0 = dot16_s8_neon(q0, vld1q_s8(qb[0].qs + half16 * 16));
                        const int32_t d1 = dot16_s8_neon(q1, vld1q_s8(qb[1].qs + half16 * 16));
                        const int32_t d2 = dot16_s8_neon(q2, vld1q_s8(qb[2].qs + half16 * 16));
                        const int32_t d3 = dot16_s8_neon(q3, vld1q_s8(qb[3].qs + half16 * 16));
                        blk_sum += qb[0].d * static_cast<float>(d0 * static_cast<int32_t>(sc[0 + half16]))
                                 + qb[1].d * static_cast<float>(d1 * static_cast<int32_t>(sc[2 + half16]))
                                 + qb[2].d * static_cast<float>(d2 * static_cast<int32_t>(sc[4 + half16]))
                                 + qb[3].d * static_cast<float>(d3 * static_cast<int32_t>(sc[6 + half16]));
                    }
                }
                sum += d * blk_sum;
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q6k; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_f32_neon(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    const jxvgpu_status_t chk =
        jxvgpu_abi::validate_matvec(w_q5_1, x, out, out_rows, blocks_per_row, sizeof(RawBlockQ5_1), 1);
    if (chk != JXVGPU_STATUS_OK || out_rows == 0) return chk;
    try {
        const auto* base = static_cast<const RawBlockQ5_1*>(w_q5_1);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ5_1* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                const float32x4_t vm = vdupq_n_f32(f16_bits_to_f32_neon(row[b].m_f16));
                uint32_t qh = 0;
                std::memcpy(&qh, row[b].qh, sizeof(uint32_t));
                uint8_t qbuf[32];
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = row[b].qs[i];
                    qbuf[i] = static_cast<uint8_t>((byte & 0x0Fu) | (((qh >> i) & 1u) << 4));
                    qbuf[i + 16] = static_cast<uint8_t>(((byte >> 4) & 0x0Fu) | (((qh >> (i + 16)) & 1u) << 4));
                }
                const float* xb = x + b * 32;
                float32x4_t blk_q = vdupq_n_f32(0.0f);
                float32x4_t blk_x = vdupq_n_f32(0.0f);
                for (size_t off = 0; off < 32; off += 16) {
                    const uint8x16_t q16 = vld1q_u8(qbuf + off);
                    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q16));
                    const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q16));
                    const float32x4_t x0 = vld1q_f32(xb + off);
                    const float32x4_t x1 = vld1q_f32(xb + off + 4);
                    const float32x4_t x2 = vld1q_f32(xb + off + 8);
                    const float32x4_t x3 = vld1q_f32(xb + off + 12);
                    blk_x = vaddq_f32(blk_x, vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)));
                    blk_q = vfmaq_f32(blk_q, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), x0);
                    blk_q = vfmaq_f32(blk_q, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), x1);
                    blk_q = vfmaq_f32(blk_q, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), x2);
                    blk_q = vfmaq_f32(blk_q, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), x3);
                }
                acc = vfmaq_f32(vfmaq_f32(acc, blk_x, vm), blk_q, vd);
            }
            out[r] = vaddvq_f32(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5_1; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_f32_neon(
    const void* w_q5_1,
    const float* x,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ5_1)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 32, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q5_1 == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t in_cols = blocks_per_row * 32;
        for (size_t s = 0; s < seq_len; ++s) {
            const jxvgpu_status_t st = jxvgpu_kernel_matvec_q5_1_f32_neon(
                w_q5_1, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
            if (st != JXVGPU_STATUS_OK) return st;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q5_1; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_1_q8_0_neon(
    const void* w_q5_1,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    return legacy_gemm_neon<TraitsQ5_1>(w_q5_1, qx, out, 1, out_rows, blocks_per_row, out_rows);
#else
    (void)w_q5_1; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"

/* --- ABI 0.11.0 Batched ActQ8_0 GEMM (ARM64 NEON) --- */
#if JXVGPU_HAS_ARM_NEON_TU
namespace {
template <typename RawBlk, size_t ActPerBlk, typename MatvecFn>
inline jxvgpu_status_t matmul_q8_0_neon_driver(
    const void* w,
    const jxvgpu_act_q8_0_block_t* qx,
    float* out,
    size_t seq_len,
    size_t out_rows,
    size_t blocks_per_row,
    size_t out_stride,
    MatvecFn matvec_fn
) {
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlk)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * ActPerBlk, sizeof(jxvgpu_act_q8_0_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const size_t act_stride = blocks_per_row * ActPerBlk;
    for (size_t s = 0; s < seq_len; ++s) {
        const jxvgpu_status_t st = matvec_fn(w, qx + s * act_stride, out + s * out_stride, out_rows, blocks_per_row);
        if (st != JXVGPU_STATUS_OK) return st;
    }
    return JXVGPU_STATUS_OK;
}
} // namespace
#endif

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_neon(
    const void* w_q4, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return legacy_gemm_neon<TraitsQ4_0>(w_q4, qx, out, seq_len, out_rows, blocks_per_row, out_stride);
#else
    (void)w_q4; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_neon(
    const void* w_q8, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return legacy_gemm_neon<TraitsQ8_0>(w_q8, qx, out, seq_len, out_rows, blocks_per_row, out_stride);
#else
    (void)w_q8; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_neon(
    const void* w_q5, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return legacy_gemm_neon<TraitsQ5_0>(w_q5, qx, out, seq_len, out_rows, blocks_per_row, out_stride);
#else
    (void)w_q5; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q5_1_q8_0_neon(
    const void* w_q5_1, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return legacy_gemm_neon<TraitsQ5_1>(w_q5_1, qx, out, seq_len, out_rows, blocks_per_row, out_stride);
#else
    (void)w_q5_1; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_0_neon(
    const void* w_q4k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ4_K, 8>(
        w_q4k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q4_k_q8_0_neon);
#else
    (void)w_q4k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_0_neon(
    const void* w_q5k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ5_K, 8>(
        w_q5k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q5_k_q8_0_neon);
#else
    (void)w_q5k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_0_neon(
    const void* w_q6k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ6_K, 8>(
        w_q6k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q6_k_q8_0_neon);
#else
    (void)w_q6k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"

#if JXVGPU_HAS_ARM_NEON_TU
namespace {
#pragma pack(push, 1)
struct RawBlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d_f16;
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ3_K) == 110, "RawBlockQ3_K must be 110 bytes");
#pragma pack(push, 1)
struct RawBlockQ2_K {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d_f16;
    uint16_t dmin_f16;
};
#pragma pack(pop)
static_assert(sizeof(RawBlockQ2_K) == 84, "RawBlockQ2_K must be 84 bytes");

inline void unpack_q3_k_scales_neon(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
    uint32_t aux[4];
    std::memcpy(aux, scales, 12);
    const uint32_t tmp = aux[2];
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    uint8_t raw[16];
    std::memcpy(raw, aux, 16);
    for (int i = 0; i < 16; ++i) {
        out_sc[i] = static_cast<int8_t>(static_cast<int32_t>(raw[i]) - 32);
    }
}
} // namespace
#endif

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_f32_neon(
    const void* w_q3k, const float* x, float* out, size_t out_rows, size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const uint8x16_t mask_03 = vdupq_n_u8(0x03);
        const uint8x16_t four_u8 = vdupq_n_u8(4);
        const int8x16_t four_s8 = vdupq_n_s8(4);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ3_K* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ3_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                int8_t sc[16];
                unpack_q3_k_scales_neon(blk.scales, sc);
                const uint8x16_t hm0 = vld1q_u8(blk.hmask);
                const uint8x16_t hm1 = vld1q_u8(blk.hmask + 16);
                const float* xb = x + b * 256;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const uint8x16_t qv0 = vld1q_u8(blk.qs + nh * 32);
                    const uint8x16_t qv1 = vld1q_u8(blk.qs + nh * 32 + 16);
                    for (size_t grp = 0; grp < 4; ++grp) {
                        const size_t k = nh * 4 + grp;
                        const uint8x16_t mv = vdupq_n_u8(static_cast<uint8_t>(1u << k));
                        const uint8x16_t lo0 = (grp == 0) ? vandq_u8(qv0, mask_03)
                                             : (grp == 1) ? vandq_u8(vshrq_n_u8(qv0, 2), mask_03)
                                             : (grp == 2) ? vandq_u8(vshrq_n_u8(qv0, 4), mask_03)
                                                          : vshrq_n_u8(qv0, 6);
                        const uint8x16_t lo1 = (grp == 0) ? vandq_u8(qv1, mask_03)
                                             : (grp == 1) ? vandq_u8(vshrq_n_u8(qv1, 2), mask_03)
                                             : (grp == 2) ? vandq_u8(vshrq_n_u8(qv1, 4), mask_03)
                                                          : vshrq_n_u8(qv1, 6);
                        const int8x16_t qs0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo0, vandq_u8(vtstq_u8(hm0, mv), four_u8))), four_s8);
                        const int8x16_t qs1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo1, vandq_u8(vtstq_u8(hm1, mv), four_u8))), four_s8);
                        const float32x4_t dl0 = vdupq_n_f32(d * static_cast<float>(sc[2 * k + 0]));
                        const float32x4_t dl1 = vdupq_n_f32(d * static_cast<float>(sc[2 * k + 1]));
                        const float* xk = xb + k * 32;
                        auto mac16 = [&](int8x16_t q, float32x4_t dl, const float* xp) {
                            const int16x8_t qlo = vmovl_s8(vget_low_s8(q));
                            const int16x8_t qhi = vmovl_s8(vget_high_s8(q));
                            float32x4_t t = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))), vld1q_f32(xp + 0));
                            t = vfmaq_f32(t, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vld1q_f32(xp + 4));
                            t = vfmaq_f32(t, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))), vld1q_f32(xp + 8));
                            t = vfmaq_f32(t, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vld1q_f32(xp + 12));
                            acc = vfmaq_f32(acc, t, dl);
                        };
                        mac16(qs0, dl0, xk + 0);
                        mac16(qs1, dl1, xk + 16);
                    }
                }
            }
            out[r] = vaddvq_f32(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q3k; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_f32_neon(
    const void* w_q3k, const float* x, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K)) ||
        jxvgpu_abi::mul3_overflows(seq_len, blocks_per_row * 256, sizeof(float)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && x == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    const size_t in_cols = blocks_per_row * 256;
    for (size_t s = 0; s < seq_len; ++s) {
        const jxvgpu_status_t st = jxvgpu_kernel_matvec_q3_k_f32_neon(
            w_q3k, x + s * in_cols, out + s * out_stride, out_rows, blocks_per_row);
        if (st != JXVGPU_STATUS_OK) return st;
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_q3k; (void)x; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_0_neon(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, sizeof(RawBlockQ3_K))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q3k == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ3_K*>(w_q3k);
        const uint8x16_t mask_03 = vdupq_n_u8(0x03);
        const uint8x16_t four_u8 = vdupq_n_u8(4);
        const int8x16_t four_s8 = vdupq_n_s8(4);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ3_K* row = base + r * blocks_per_row;
            float sum = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const RawBlockQ3_K& blk = row[b];
                const float d = f16_bits_to_f32_neon(blk.d_f16);
                int8_t sc[16];
                unpack_q3_k_scales_neon(blk.scales, sc);
                const uint8x16_t hm0 = vld1q_u8(blk.hmask);
                const uint8x16_t hm1 = vld1q_u8(blk.hmask + 16);
                float blk_sum = 0.0f;
                for (size_t nh = 0; nh < 2; ++nh) {
                    const uint8x16_t qv0 = vld1q_u8(blk.qs + nh * 32);
                    const uint8x16_t qv1 = vld1q_u8(blk.qs + nh * 32 + 16);
                    for (size_t grp = 0; grp < 4; ++grp) {
                        const size_t k = nh * 4 + grp;
                        const uint8x16_t mv = vdupq_n_u8(static_cast<uint8_t>(1u << k));
                        const uint8x16_t lo0 = (grp == 0) ? vandq_u8(qv0, mask_03)
                                             : (grp == 1) ? vandq_u8(vshrq_n_u8(qv0, 2), mask_03)
                                             : (grp == 2) ? vandq_u8(vshrq_n_u8(qv0, 4), mask_03)
                                                          : vshrq_n_u8(qv0, 6);
                        const uint8x16_t lo1 = (grp == 0) ? vandq_u8(qv1, mask_03)
                                             : (grp == 1) ? vandq_u8(vshrq_n_u8(qv1, 2), mask_03)
                                             : (grp == 2) ? vandq_u8(vshrq_n_u8(qv1, 4), mask_03)
                                                          : vshrq_n_u8(qv1, 6);
                        const int8x16_t qs0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo0, vandq_u8(vtstq_u8(hm0, mv), four_u8))), four_s8);
                        const int8x16_t qs1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo1, vandq_u8(vtstq_u8(hm1, mv), four_u8))), four_s8);
                        const jxvgpu_act_q8_0_block_t& qb = qx[b * 8 + k];
                        const int32_t d0 = dot16_s8_neon(qs0, vld1q_s8(qb.qs));
                        const int32_t d1 = dot16_s8_neon(qs1, vld1q_s8(qb.qs + 16));
                        blk_sum += qb.d * static_cast<float>(
                            d0 * static_cast<int32_t>(sc[2 * k + 0]) + d1 * static_cast<int32_t>(sc[2 * k + 1]));
                    }
                }
                sum += d * blk_sum;
            }
            out[r] = sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q3k; (void)qx; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_0_neon(
    const void* w_q3k, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride
) {
#if JXVGPU_HAS_ARM_NEON_TU
    return matmul_q8_0_neon_driver<RawBlockQ3_K, 8>(
        w_q3k, qx, out, seq_len, out_rows, blocks_per_row, out_stride, jxvgpu_kernel_matvec_q3_k_q8_0_neon);
#else
    (void)w_q3k; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"

#if JXVGPU_HAS_ARM_NEON_TU
/* ---- K-quant x ActQ8_K (one activation scale per 256-weight super-block) ----
 * Matches the ggml/llama.cpp formulation: sub-block integer dots are multiplied by the
 * integer sub-block scales and summed in int32 lanes, so each super-block costs a single
 * float multiply-add per output, and the Q4_K/Q5_K mins come from the activation bsums.
 * Register-blocked over 4 weight rows x up to 4 tokens, with a runtime-selected SDOT path. */
namespace jxvgpu_neon_q8k {

/* Unpacks the eight 6-bit scales and mins of a Q4_K/Q5_K super-block (ggml layout). */
inline void k4_scales_mins_u8(const uint8_t packed[12], uint8_t sc[8], uint8_t mn[8]) noexcept {
    uint32_t u[4];
    std::memcpy(u, packed, 12);
    constexpr uint32_t kmask1 = 0x3f3f3f3fu, kmask2 = 0x0f0f0f0fu, kmask3 = 0x03030303u;
    u[3] = ((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = u[1] & kmask1;
    u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
    u[2] = uaux;
    u[0] &= kmask1;
    std::memcpy(sc, u, 8);
    std::memcpy(mn, u + 2, 8);
}

/* Vector form of k4_scales_mins_u8: reads 16 bytes at `packed` (the 12 scale bytes plus 4
 * bytes of the quants that follow inside the block) and never goes through memory. */
inline void k4_scales_mins_v(const uint8_t* packed, uint8x8_t& sc, uint8x8_t& mn) noexcept {
    const uint8x16_t v = vld1q_u8(packed);
    const uint8x8_t a = vget_low_u8(v), b = vget_high_u8(v);
    const uint8x8_t low = vand_u8(a, vdup_n_u8(63));             /* sc0..3 | m0..3 */
    const uint8x8_t a6 = vshl_n_u8(vshr_n_u8(a, 6), 4);           /* top bits of q0..7 at 4..5 */
    const uint8x8_t sc_hi = vorr_u8(vand_u8(b, vdup_n_u8(0x0F)), a6); /* lanes 0..3: sc4..7 */
    const uint8x8_t m_hi = vorr_u8(vshr_n_u8(b, 4), vext_u8(a6, a6, 4)); /* lanes 0..3: m4..7 */
    sc = vreinterpret_u8_u32(vzip1_u32(vreinterpret_u32_u8(low), vreinterpret_u32_u8(sc_hi)));
    mn = vext_u8(low, m_hi, 4);
}

inline int32_t bsums_dot_mins_v(const int16_t bsums[16], uint8x8_t mn) noexcept {
    const int16x8_t b0 = vld1q_s16(bsums), b1 = vld1q_s16(bsums + 8);
    const int16x8_t pair = vpaddq_s16(b0, b1);
    const int16x8_t m = vreinterpretq_s16_u16(vmovl_u8(mn));
    int32x4_t acc = vmull_s16(vget_low_s16(pair), vget_low_s16(m));
    acc = vmlal_high_s16(acc, pair, m);
    return vaddvq_s32(acc);
}

/* Sum over the 16 bsums of a Q8_K block weighted by the 8 sub-block mins (two bsums each). */
inline int32_t bsums_dot_mins(const int16_t bsums[16], const uint8_t mn[8]) noexcept {
    const int16x8_t b0 = vld1q_s16(bsums), b1 = vld1q_s16(bsums + 8);
    const int16x8_t pair = vpaddq_s16(b0, b1); /* 8 x (sum of a 32-weight sub-block) */
    const int16x8_t m = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn)));
    int32x4_t acc = vmull_s16(vget_low_s16(pair), vget_low_s16(m));
    acc = vmlal_high_s16(acc, pair, m);
    return vaddvq_s32(acc);
}

struct Q4K {
    static constexpr bool kMin16 = false;
    static inline int32_t min_dot16(const RawBlockQ2_K*, const int16_t*) noexcept { return 0; }
    using Blk = RawBlockQ4_K;
    static constexpr bool kHasMin = true;
    static constexpr bool kSplit = false;
    static inline void iscales(const Blk& b, int32_t sc[16], uint8_t mn[8]) noexcept {
        uint8_t s8[8];
        k4_scales_mins_u8(b.scales, s8, mn);
        for (size_t j = 0; j < 8; ++j) sc[2 * j] = sc[2 * j + 1] = s8[j];
    }
    static inline void iscales_v(const Blk& b, int32x4_t scv[4], uint8x8_t& mn) noexcept {
        uint8x8_t s8;
        k4_scales_mins_v(b.scales, s8, mn);
        const uint16x8_t w = vmovl_u8(s8);
        scv[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w)));
        scv[1] = vreinterpretq_s32_u32(vmovl_high_u16(w));
    }
    static inline float d(const Blk& b) noexcept { return f16_bits_to_f32_neon(b.d_f16); }
    static inline float dmin(const Blk& b) noexcept { return f16_bits_to_f32_neon(b.dmin_f16); }
    static inline void decode(const Blk& b, size_t j, int8x16_t& q0, int8x16_t& q1) noexcept {
        const size_t c = j / 2;
        const uint8x16_t p0 = vld1q_u8(b.qs + c * 32), p1 = vld1q_u8(b.qs + c * 32 + 16);
        if ((j & 1) == 0) {
            q0 = vreinterpretq_s8_u8(vandq_u8(p0, vdupq_n_u8(0x0F)));
            q1 = vreinterpretq_s8_u8(vandq_u8(p1, vdupq_n_u8(0x0F)));
        } else {
            q0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
            q1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
        }
    }
};

struct Q5K {
    static constexpr bool kMin16 = false;
    static inline int32_t min_dot16(const RawBlockQ2_K*, const int16_t*) noexcept { return 0; }
    using Blk = RawBlockQ5_K;
    static constexpr bool kHasMin = true;
    static constexpr bool kSplit = false;
    static inline void iscales(const Blk& b, int32_t sc[16], uint8_t mn[8]) noexcept {
        uint8_t s8[8];
        k4_scales_mins_u8(b.scales, s8, mn);
        for (size_t j = 0; j < 8; ++j) sc[2 * j] = sc[2 * j + 1] = s8[j];
    }
    static inline void iscales_v(const Blk& b, int32x4_t scv[4], uint8x8_t& mn) noexcept {
        uint8x8_t s8;
        k4_scales_mins_v(b.scales, s8, mn);
        const uint16x8_t w = vmovl_u8(s8);
        scv[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w)));
        scv[1] = vreinterpretq_s32_u32(vmovl_high_u16(w));
    }
    static inline float d(const Blk& b) noexcept { return f16_bits_to_f32_neon(b.d_f16); }
    static inline float dmin(const Blk& b) noexcept { return f16_bits_to_f32_neon(b.dmin_f16); }
    static inline void decode(const Blk& b, size_t j, int8x16_t& q0, int8x16_t& q1) noexcept {
        const size_t c = j / 2;
        const uint8x16_t p0 = vld1q_u8(b.qs + c * 32), p1 = vld1q_u8(b.qs + c * 32 + 16);
        const uint8x16_t bit = vdupq_n_u8(static_cast<uint8_t>(1u << j));
        const uint8x16_t sixteen = vdupq_n_u8(16);
        const uint8x16_t hb0 = vandq_u8(vtstq_u8(vld1q_u8(b.qh), bit), sixteen);
        const uint8x16_t hb1 = vandq_u8(vtstq_u8(vld1q_u8(b.qh + 16), bit), sixteen);
        if ((j & 1) == 0) {
            q0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p0, vdupq_n_u8(0x0F)), hb0));
            q1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p1, vdupq_n_u8(0x0F)), hb1));
        } else {
            q0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p0, 4), hb0));
            q1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p1, 4), hb1));
        }
    }
};

struct Q6K {
    static constexpr bool kMin16 = false;
    static inline int32_t min_dot16(const RawBlockQ2_K*, const int16_t*) noexcept { return 0; }
    using Blk = RawBlockQ6_K;
    static constexpr bool kHasMin = false;
    static constexpr bool kSplit = true;
    static inline void iscales(const Blk& b, int32_t sc[16], uint8_t*) noexcept {
        /* Sub-block j (32 weights) = half nh = j/4, group k = j%4; its two 16-weight halves
         * use scales[nh*8 + 2k] and scales[nh*8 + 2k + 1], i.e. scales[2j] and scales[2j+1]. */
        for (size_t i = 0; i < 16; ++i) sc[i] = b.scales[i];
    }
    static inline void iscales_v(const Blk& b, int32x4_t scv[4], uint8x8_t&) noexcept {
        const int8x16_t v = vld1q_s8(b.scales);
        const int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_high_s8(v);
        scv[0] = vmovl_s16(vget_low_s16(lo));
        scv[1] = vmovl_high_s16(lo);
        scv[2] = vmovl_s16(vget_low_s16(hi));
        scv[3] = vmovl_high_s16(hi);
    }
    static inline float d(const Blk& b) noexcept { return f16_bits_to_f32_neon(b.d_f16); }
    static inline float dmin(const Blk&) noexcept { return 0.0f; }
    /* 6-bit weights minus 32; the two high bits are shifted straight into bits 4..5. */
    static inline int8x16_t half(const Blk& b, size_t nh, size_t k, size_t h) noexcept {
        const uint8x16_t qhv = vld1q_u8(b.qh + nh * 32 + h * 16);
        const uint8x16_t l = vld1q_u8(b.ql + nh * 64 + (k & 1) * 32 + h * 16);
        const uint8x16_t lo = (k < 2) ? vandq_u8(l, vdupq_n_u8(0x0F)) : vshrq_n_u8(l, 4);
        const uint8x16_t m30 = vdupq_n_u8(0x30);
        uint8x16_t hi;
        switch (k) {
            case 0: hi = vandq_u8(vshlq_n_u8(qhv, 4), m30); break;
            case 1: hi = vandq_u8(vshlq_n_u8(qhv, 2), m30); break;
            case 2: hi = vandq_u8(qhv, m30); break;
            default: hi = vshrq_n_u8(vandq_u8(qhv, vdupq_n_u8(0xC0)), 2); break;
        }
        return vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, hi)), vdupq_n_s8(32));
    }
    static inline void decode(const Blk& b, size_t j, int8x16_t& q0, int8x16_t& q1) noexcept {
        q0 = half(b, j / 4, j % 4, 0);
        q1 = half(b, j / 4, j % 4, 1);
    }
};

struct Q3K {
    static constexpr bool kMin16 = false;
    static inline int32_t min_dot16(const RawBlockQ2_K*, const int16_t*) noexcept { return 0; }
    using Blk = RawBlockQ3_K;
    static constexpr bool kHasMin = false;
    static constexpr bool kSplit = true;
    static inline void iscales(const Blk& b, int32_t sc[16], uint8_t*) noexcept {
        int8_t s8[16];
        unpack_q3_k_scales_neon(b.scales, s8);
        for (size_t i = 0; i < 16; ++i) sc[i] = s8[i];
    }
    static inline void iscales_v(const Blk& b, int32x4_t scv[4], uint8x8_t&) noexcept {
        int8_t s8[16];
        unpack_q3_k_scales_neon(b.scales, s8);
        const int8x16_t v = vld1q_s8(s8);
        const int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_high_s8(v);
        scv[0] = vmovl_s16(vget_low_s16(lo));
        scv[1] = vmovl_high_s16(lo);
        scv[2] = vmovl_s16(vget_low_s16(hi));
        scv[3] = vmovl_high_s16(hi);
    }
    static inline float d(const Blk& b) noexcept { return f16_bits_to_f32_neon(b.d_f16); }
    static inline float dmin(const Blk&) noexcept { return 0.0f; }
    static inline uint8x16_t two_bits(uint8x16_t v, size_t grp) noexcept {
        switch (grp) {
            case 0: return vandq_u8(v, vdupq_n_u8(0x03));
            case 1: return vandq_u8(vshrq_n_u8(v, 2), vdupq_n_u8(0x03));
            case 2: return vandq_u8(vshrq_n_u8(v, 4), vdupq_n_u8(0x03));
            default: return vshrq_n_u8(v, 6);
        }
    }
    static inline void decode(const Blk& b, size_t k, int8x16_t& q0, int8x16_t& q1) noexcept {
        const size_t nh = k / 4, grp = k % 4;
        const uint8x16_t mv = vdupq_n_u8(static_cast<uint8_t>(1u << k));
        const uint8x16_t four = vdupq_n_u8(4);
        const uint8x16_t lo0 = two_bits(vld1q_u8(b.qs + nh * 32), grp);
        const uint8x16_t lo1 = two_bits(vld1q_u8(b.qs + nh * 32 + 16), grp);
        q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo0, vandq_u8(vtstq_u8(vld1q_u8(b.hmask), mv), four))), vdupq_n_s8(4));
        q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo1, vandq_u8(vtstq_u8(vld1q_u8(b.hmask + 16), mv), four))), vdupq_n_s8(4));
    }
};

/* Q2_K: pair k = 4n + j (n = 128-weight chunk, j = 2-bit plane) covers sub-blocks 2k (qs[32n..+16])
 * and 2k + 1 (qs[32n+16..+32]); 4-bit scales and mins are per 16-weight sub-block. */
struct Q2K {
    using Blk = RawBlockQ2_K;
    static constexpr bool kHasMin = true;
    static constexpr bool kSplit = true;
    static constexpr bool kMin16 = true;
    static inline void iscales(const Blk& b, int32_t sc[16], uint8_t*) noexcept {
        for (size_t i = 0; i < 16; ++i) sc[i] = b.scales[i] & 0x0F;
    }
    static inline void iscales_v(const Blk& b, int32x4_t scv[4], uint8x8_t&) noexcept {
        const uint8x16_t v = vandq_u8(vld1q_u8(b.scales), vdupq_n_u8(0x0F));
        const uint16x8_t lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_high_u8(v);
        scv[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo)));
        scv[1] = vreinterpretq_s32_u32(vmovl_high_u16(lo));
        scv[2] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi)));
        scv[3] = vreinterpretq_s32_u32(vmovl_high_u16(hi));
    }
    static inline int32_t min_dot16(const Blk* b, const int16_t* bsums) noexcept {
        const uint8x16_t m = vshrq_n_u8(vld1q_u8(b->scales), 4);
        const int16x8_t m0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(m)));
        const int16x8_t m1 = vreinterpretq_s16_u16(vmovl_high_u8(m));
        const int16x8_t b0 = vld1q_s16(bsums), b1 = vld1q_s16(bsums + 8);
        int32x4_t acc = vmull_s16(vget_low_s16(m0), vget_low_s16(b0));
        acc = vmlal_high_s16(acc, m0, b0);
        acc = vmlal_s16(acc, vget_low_s16(m1), vget_low_s16(b1));
        acc = vmlal_high_s16(acc, m1, b1);
        return vaddvq_s32(acc);
    }
    static inline float d(const Blk& b) noexcept { return f16_bits_to_f32_neon(b.d_f16); }
    static inline float dmin(const Blk& b) noexcept { return f16_bits_to_f32_neon(b.dmin_f16); }
    static inline void decode(const Blk& b, size_t k, int8x16_t& q0, int8x16_t& q1) noexcept {
        const size_t n = k / 4, j = k % 4;
        q0 = vreinterpretq_s8_u8(Q3K::two_bits(vld1q_u8(b.qs + n * 32), j));
        q1 = vreinterpretq_s8_u8(Q3K::two_bits(vld1q_u8(b.qs + n * 32 + 16), j));
    }
};

inline int32x4_t dot16_base(int32x4_t acc, int8x16_t a, int8x16_t b) noexcept {
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    return vpadalq_s16(acc, vmull_high_s8(a, b));
}
#if JXVGPU_NEON_HAS_DOTPROD_VARIANT
JXVGPU_NEON_DOTPROD_FN inline int32x4_t dot16_sdot(int32x4_t acc, int8x16_t a, int8x16_t b) noexcept {
    return vdotq_s32(acc, a, b);
}
#endif

#define JXVGPU_Q8K_STEP(J, DOT16)                                                                  \
    {                                                                                              \
            int8x16_t x0[S], x1[S];                                                                \
            for (size_t s = 0; s < S; ++s) {                                                       \
                x0[s] = vld1q_s8(xs[s][b].qs + (J) * 32);                                            \
                x1[s] = vld1q_s8(xs[s][b].qs + (J) * 32 + 16);                                       \
            }                                                                                      \
            for (size_t r = 0; r < R; ++r) {                                                       \
                int8x16_t q0, q1;                                                                  \
                T::decode(rows[r][b], (J), q0, q1);                                                  \
                for (size_t s = 0; s < S; ++s) {                                                   \
                    if (T::kSplit) {                                                               \
                        iacc[r][s] = vmlaq_laneq_s32(iacc[r][s], DOT16(vdupq_n_s32(0), q0, x0[s]),   \
                                                     scv[r][(2 * (J)) / 4], (2 * (J)) % 4);          \
                        iacc[r][s] = vmlaq_laneq_s32(iacc[r][s], DOT16(vdupq_n_s32(0), q1, x1[s]),   \
                                                     scv[r][(2 * (J) + 1) / 4], (2 * (J) + 1) % 4);  \
                    } else {                                                                       \
                        const int32x4_t g = DOT16(DOT16(vdupq_n_s32(0), q0, x0[s]), q1, x1[s]);    \
                        iacc[r][s] = vmlaq_laneq_s32(iacc[r][s], g, scv[r][(J) / 4], (J) % 4);     \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
    }

#define JXVGPU_DEFINE_Q8K_TILE(NAME, ATTR, DOT16)                                                  \
template <typename T, size_t R, size_t S>                                                         \
ATTR inline void NAME(const typename T::Blk* const* rows, const jxvgpu_act_q8_k_block_t* const* xs,\
                      size_t nsb, float* const* outs) noexcept {                                  \
    float facc[R][S];                                                                              \
    for (size_t r = 0; r < R; ++r)                                                                 \
        for (size_t s = 0; s < S; ++s) facc[r][s] = 0.0f;                                          \
    for (size_t b = 0; b < nsb; ++b) {                                                             \
        int32x4_t scv[R][4];                                                                       \
        uint8x8_t mn[R];                                                                           \
        for (size_t r = 0; r < R; ++r) T::iscales_v(rows[r][b], scv[r], mn[r]);                    \
        int32x4_t iacc[R][S];                                                                      \
        for (size_t r = 0; r < R; ++r)                                                             \
            for (size_t s = 0; s < S; ++s) iacc[r][s] = vdupq_n_s32(0);                            \
        JXVGPU_Q8K_STEP(0, DOT16) JXVGPU_Q8K_STEP(1, DOT16) JXVGPU_Q8K_STEP(2, DOT16)          \
        JXVGPU_Q8K_STEP(3, DOT16) JXVGPU_Q8K_STEP(4, DOT16) JXVGPU_Q8K_STEP(5, DOT16)          \
        JXVGPU_Q8K_STEP(6, DOT16) JXVGPU_Q8K_STEP(7, DOT16)                                    \
        for (size_t r = 0; r < R; ++r) {                                                           \
            const float dw = T::d(rows[r][b]);                                                     \
            const float mw = T::kHasMin ? T::dmin(rows[r][b]) : 0.0f;                              \
            for (size_t s = 0; s < S; ++s) {                                                       \
                const float dy = xs[s][b].d;                                                       \
                float v = dw * dy * static_cast<float>(vaddvq_s32(iacc[r][s]));                    \
                if constexpr (T::kMin16) v -= mw * dy * static_cast<float>(T::min_dot16(&rows[r][b], xs[s][b].bsums)); \
                else if (T::kHasMin) v -= mw * dy * static_cast<float>(bsums_dot_mins_v(xs[s][b].bsums, mn[r])); \
                facc[r][s] += v;                                                                   \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
    for (size_t r = 0; r < R; ++r)                                                                 \
        for (size_t s = 0; s < S; ++s) outs[s][r] = facc[r][s];                                    \
}

#define JXVGPU_DEFINE_Q8K_DRIVER(NAME, ATTR, TILE)                                                 \
template <typename T>                                                                             \
ATTR inline void NAME(const typename T::Blk* base, const jxvgpu_act_q8_k_block_t* qx, float* out, \
                      size_t seq_len, size_t out_rows, size_t nsb, size_t out_stride) noexcept {  \
    for (size_t s0 = 0; s0 < seq_len; s0 += 4) {                                                   \
        const size_t sn = std::min<size_t>(4, seq_len - s0);                                       \
        const jxvgpu_act_q8_k_block_t* xs[4] = {nullptr, nullptr, nullptr, nullptr};              \
        for (size_t s = 0; s < sn; ++s) xs[s] = qx + (s0 + s) * nsb;                               \
        for (size_t r0 = 0; r0 < out_rows; r0 += 4) {                                              \
            const size_t rn = std::min<size_t>(4, out_rows - r0);                                  \
            const typename T::Blk* rows[4] = {nullptr, nullptr, nullptr, nullptr};                \
            for (size_t r = 0; r < rn; ++r) rows[r] = base + (r0 + r) * nsb;                       \
            float* outs[4] = {nullptr, nullptr, nullptr, nullptr};                                 \
            for (size_t s = 0; s < sn; ++s) outs[s] = out + (s0 + s) * out_stride + r0;            \
            if (rn == 4 && sn == 4) TILE<T, 4, 4>(rows, xs, nsb, outs);                            \
            else if (rn == 4 && sn == 1) TILE<T, 4, 1>(rows, xs, nsb, outs);                       \
            else if (rn == 4 && sn == 2) TILE<T, 4, 2>(rows, xs, nsb, outs);                       \
            else if (rn == 4 && sn == 3) TILE<T, 4, 3>(rows, xs, nsb, outs);                       \
            else {                                                                                 \
                for (size_t r = 0; r < rn; ++r)                                                    \
                    for (size_t s = 0; s < sn; ++s) {                                              \
                        const typename T::Blk* one_row[1] = {rows[r]};                             \
                        const jxvgpu_act_q8_k_block_t* one_x[1] = {xs[s]};                         \
                        float* one_out[1] = {outs[s] + r};                                         \
                        TILE<T, 1, 1>(one_row, one_x, nsb, one_out);                               \
                    }                                                                              \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
}

JXVGPU_DEFINE_Q8K_TILE(tile_base, , dot16_base)
JXVGPU_DEFINE_Q8K_DRIVER(gemm_base, , tile_base)
#if JXVGPU_NEON_HAS_DOTPROD_VARIANT
JXVGPU_DEFINE_Q8K_TILE(tile_sdot, JXVGPU_NEON_DOTPROD_FN, dot16_sdot)
JXVGPU_DEFINE_Q8K_DRIVER(gemm_sdot, JXVGPU_NEON_DOTPROD_FN, tile_sdot)
#endif

#if JXVGPU_NEON_HAS_I8MM_VARIANT
/* ---- i8mm (SMMLA) 4-row x 4-token tiles for K-quant x ActQ8_K GEMM ----
 * Integer 2x2 tiles {r0s0, r0s1, r1s0, r1s1} are scaled by the integer sub-block scales
 * {sc_r0, sc_r0, sc_r1, sc_r1} and summed across the super-block in int32, then scaled to
 * float once per super-block. */
struct PackedActK4 {
    int8x16_t x[2][32];  /* [token pair][k chunk of 8] over the 256-weight super-block */
    float dy[4];
};

JXVGPU_NEON_I8MM_FN inline void pack_actk4(const jxvgpu_act_q8_k_block_t* const* xs, size_t nsb,
                                           PackedActK4* dst) noexcept {
    for (size_t b = 0; b < nsb; ++b) {
        for (size_t sp = 0; sp < 2; ++sp) {
            const jxvgpu_act_q8_k_block_t& a0 = xs[2 * sp][b];
            const jxvgpu_act_q8_k_block_t& a1 = xs[2 * sp + 1][b];
            for (size_t c = 0; c < 16; ++c) {
                const int64x2_t u = vreinterpretq_s64_s8(vld1q_s8(a0.qs + 16 * c));
                const int64x2_t v = vreinterpretq_s64_s8(vld1q_s8(a1.qs + 16 * c));
                dst[b].x[sp][2 * c] = vreinterpretq_s8_s64(vzip1q_s64(u, v));
                dst[b].x[sp][2 * c + 1] = vreinterpretq_s8_s64(vzip2q_s64(u, v));
            }
        }
        for (size_t s = 0; s < 4; ++s) dst[b].dy[s] = xs[s][b].d;
    }
}

#define JXVGPU_Q8K_I8MM_STEP(J)                                                                    \
    {                                                                                              \
        int8x16_t q00, q01, q10, q11;                                                              \
        T::decode(r0b, (J), q00, q01);                                                             \
        T::decode(r1b, (J), q10, q11);                                                             \
        const int64x2_t a0 = vreinterpretq_s64_s8(q00), a1 = vreinterpretq_s64_s8(q01);            \
        const int64x2_t c0 = vreinterpretq_s64_s8(q10), c1 = vreinterpretq_s64_s8(q11);            \
        const int8x16_t w0 = vreinterpretq_s8_s64(vzip1q_s64(a0, c0));                             \
        const int8x16_t w1 = vreinterpretq_s8_s64(vzip2q_s64(a0, c0));                             \
        const int8x16_t w2 = vreinterpretq_s8_s64(vzip1q_s64(a1, c1));                             \
        const int8x16_t w3 = vreinterpretq_s8_s64(vzip2q_s64(a1, c1));                             \
        const int32_t sa[4] = {sc[0][2 * (J)], sc[0][2 * (J)], sc[1][2 * (J)], sc[1][2 * (J)]};    \
        const int32x4_t s_lo = vld1q_s32(sa);                                                      \
        for (size_t sp = 0; sp < 2; ++sp) {                                                        \
            const int8x16_t* xv = a.x[sp] + 4 * (J);                                               \
            if (T::kSplit) {                                                                       \
                const int32_t sb[4] = {sc[0][2 * (J) + 1], sc[0][2 * (J) + 1], sc[1][2 * (J) + 1], sc[1][2 * (J) + 1]}; \
                int32x4_t lo = vmmlaq_s32(vdupq_n_s32(0), w0, xv[0]);                              \
                lo = vmmlaq_s32(lo, w1, xv[1]);                                                    \
                int32x4_t hi = vmmlaq_s32(vdupq_n_s32(0), w2, xv[2]);                              \
                hi = vmmlaq_s32(hi, w3, xv[3]);                                                    \
                iacc[sp] = vmlaq_s32(iacc[sp], lo, s_lo);                                          \
                iacc[sp] = vmlaq_s32(iacc[sp], hi, vld1q_s32(sb));                                 \
            } else {                                                                               \
                int32x4_t g = vmmlaq_s32(vdupq_n_s32(0), w0, xv[0]);                               \
                g = vmmlaq_s32(g, w1, xv[1]);                                                      \
                g = vmmlaq_s32(g, w2, xv[2]);                                                      \
                g = vmmlaq_s32(g, w3, xv[3]);                                                      \
                iacc[sp] = vmlaq_s32(iacc[sp], g, s_lo);                                           \
            }                                                                                      \
        }                                                                                          \
    }

template <typename T>
JXVGPU_NEON_I8MM_FN inline void tile_i8mm_4x4(const typename T::Blk* const* rows, const PackedActK4* xa,
                                              const jxvgpu_act_q8_k_block_t* const* xs, size_t nsb,
                                              float* const* outs) noexcept {
    float32x4_t facc[2][2];
    for (size_t i = 0; i < 2; ++i)
        for (size_t k = 0; k < 2; ++k) facc[i][k] = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < nsb; ++b) {
        const PackedActK4& a = xa[b];
        for (size_t rp = 0; rp < 2; ++rp) {
            const typename T::Blk& r0b = rows[2 * rp][b];
            const typename T::Blk& r1b = rows[2 * rp + 1][b];
            int32_t sc[2][16];
            uint8_t mn[2][8];
            T::iscales(r0b, sc[0], mn[0]);
            T::iscales(r1b, sc[1], mn[1]);
            int32x4_t iacc[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
            JXVGPU_Q8K_I8MM_STEP(0) JXVGPU_Q8K_I8MM_STEP(1) JXVGPU_Q8K_I8MM_STEP(2) JXVGPU_Q8K_I8MM_STEP(3)
            JXVGPU_Q8K_I8MM_STEP(4) JXVGPU_Q8K_I8MM_STEP(5) JXVGPU_Q8K_I8MM_STEP(6) JXVGPU_Q8K_I8MM_STEP(7)
            const float d0 = T::d(r0b), d1 = T::d(r1b);
            const float m0 = T::kHasMin ? T::dmin(r0b) : 0.0f, m1 = T::kHasMin ? T::dmin(r1b) : 0.0f;
            for (size_t sp = 0; sp < 2; ++sp) {
                const float y0 = a.dy[2 * sp], y1 = a.dy[2 * sp + 1];
                const float sv[4] = {d0 * y0, d0 * y1, d1 * y0, d1 * y1};
                facc[rp][sp] = vfmaq_f32(facc[rp][sp], vcvtq_f32_s32(iacc[sp]), vld1q_f32(sv));
                if (T::kHasMin) {
                    const int16_t* b0 = xs[2 * sp][b].bsums;
                    const int16_t* b1 = xs[2 * sp + 1][b].bsums;
                    int32_t md[4];
                    if constexpr (T::kMin16) {
                        md[0] = T::min_dot16(&r0b, b0); md[1] = T::min_dot16(&r0b, b1);
                        md[2] = T::min_dot16(&r1b, b0); md[3] = T::min_dot16(&r1b, b1);
                    } else {
                        md[0] = bsums_dot_mins(b0, mn[0]); md[1] = bsums_dot_mins(b1, mn[0]);
                        md[2] = bsums_dot_mins(b0, mn[1]); md[3] = bsums_dot_mins(b1, mn[1]);
                    }
                    const float mv[4] = {m0 * y0 * static_cast<float>(md[0]), m0 * y1 * static_cast<float>(md[1]),
                                         m1 * y0 * static_cast<float>(md[2]), m1 * y1 * static_cast<float>(md[3])};
                    facc[rp][sp] = vsubq_f32(facc[rp][sp], vld1q_f32(mv));
                }
            }
        }
    }
    for (size_t rp = 0; rp < 2; ++rp)
        for (size_t sp = 0; sp < 2; ++sp) {
            float v[4];
            vst1q_f32(v, facc[rp][sp]);
            outs[2 * sp][2 * rp] = v[0];
            outs[2 * sp + 1][2 * rp] = v[1];
            outs[2 * sp][2 * rp + 1] = v[2];
            outs[2 * sp + 1][2 * rp + 1] = v[3];
        }
}

template <typename T>
JXVGPU_NEON_I8MM_FN inline void gemm_i8mm(const typename T::Blk* base, const jxvgpu_act_q8_k_block_t* qx, float* out,
                                          size_t seq_len, size_t out_rows, size_t nsb, size_t out_stride,
                                          PackedActK4* packed) noexcept {
    const size_t full_s = seq_len / 4 * 4, full_r = out_rows / 4 * 4;
    for (size_t s0 = 0; s0 < full_s; s0 += 4) {
        const jxvgpu_act_q8_k_block_t* xs[4];
        for (size_t s = 0; s < 4; ++s) xs[s] = qx + (s0 + s) * nsb;
        pack_actk4(xs, nsb, packed);
        for (size_t r0 = 0; r0 < full_r; r0 += 4) {
            const typename T::Blk* rows[4];
            for (size_t r = 0; r < 4; ++r) rows[r] = base + (r0 + r) * nsb;
            float* outs[4];
            for (size_t s = 0; s < 4; ++s) outs[s] = out + (s0 + s) * out_stride + r0;
            tile_i8mm_4x4<T>(rows, packed, xs, nsb, outs);
        }
        for (size_t r = full_r; r < out_rows; ++r)
            for (size_t s = 0; s < 4; ++s) {
                const typename T::Blk* one_row[1] = {base + r * nsb};
                const jxvgpu_act_q8_k_block_t* one_x[1] = {xs[s]};
                float* one_out[1] = {out + (s0 + s) * out_stride + r};
                tile_sdot<T, 1, 1>(one_row, one_x, nsb, one_out);
            }
    }
    if (full_s < seq_len) {
        gemm_sdot<T>(base, qx + full_s * nsb, out + full_s * out_stride, seq_len - full_s, out_rows, nsb, out_stride);
    }
}
#endif

template <typename T>
jxvgpu_status_t gemm(const void* w, const jxvgpu_act_q8_k_block_t* qx, float* out,
                     size_t seq_len, size_t out_rows, size_t nsb, size_t out_stride) noexcept {
    if (out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, nsb, sizeof(typename T::Blk)) ||
        jxvgpu_abi::mul3_overflows(seq_len, nsb, sizeof(jxvgpu_act_q8_k_block_t)) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w == nullptr || (nsb > 0 && qx == nullptr) || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    const auto* base = static_cast<const typename T::Blk*>(w);
#if JXVGPU_NEON_HAS_I8MM_VARIANT
    if (seq_len >= 4 && out_rows >= 4 && neon_cpu_has_i8mm() && neon_cpu_has_dotprod()) {
        auto* packed = static_cast<PackedActK4*>(std::aligned_alloc(16, nsb * sizeof(PackedActK4)));
        if (packed != nullptr) {
            gemm_i8mm<T>(base, qx, out, seq_len, out_rows, nsb, out_stride, packed);
            std::free(packed);
            return JXVGPU_STATUS_OK;
        }
    }
#endif
#if JXVGPU_NEON_HAS_DOTPROD_VARIANT
    if (neon_cpu_has_dotprod()) {
        gemm_sdot<T>(base, qx, out, seq_len, out_rows, nsb, out_stride);
        return JXVGPU_STATUS_OK;
    }
#endif
    gemm_base<T>(base, qx, out, seq_len, out_rows, nsb, out_stride);
    return JXVGPU_STATUS_OK;
}

} // namespace jxvgpu_neon_q8k
#endif

extern "C" {

jxvgpu_status_t jxvgpu_quantize_act_q8_k_f32_neon(
    const float* x, jxvgpu_act_q8_k_block_t* out_blocks, size_t num_blocks
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (num_blocks == 0) return JXVGPU_STATUS_OK;
    if (x == nullptr || out_blocks == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float* xb = x + b * 256;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (size_t j = 0; j < 256; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xb + j)));
        const float amax = vmaxvq_f32(vmax);
        jxvgpu_act_q8_k_block_t& y = out_blocks[b];
        if (!(amax > 0.0f)) {
            y.d = 0.0f;
            std::memset(y.qs, 0, sizeof(y.qs));
            std::memset(y.bsums, 0, sizeof(y.bsums));
            continue;
        }
        float maxv = 0.0f; /* first element with |x| == amax, keeping its sign (as the scalar kernel) */
        for (size_t j = 0; j < 256; ++j) {
            if (std::fabs(xb[j]) == amax) { maxv = xb[j]; break; }
        }
        const float iscale = -127.0f / maxv;
        const int32x4_t hi = vdupq_n_s32(127);
        for (size_t j = 0; j < 256; j += 16) {
            int32x4_t v[4];
            for (size_t k = 0; k < 4; ++k) {
                v[k] = vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j + 4 * k), iscale)), hi);
            }
            const int16x8_t a = vcombine_s16(vqmovn_s32(v[0]), vqmovn_s32(v[1]));
            const int16x8_t c = vcombine_s16(vqmovn_s32(v[2]), vqmovn_s32(v[3]));
            const int8x16_t q = vcombine_s8(vqmovn_s16(a), vqmovn_s16(c));
            vst1q_s8(y.qs + j, q);
            y.bsums[j / 16] = static_cast<int16_t>(vaddlvq_s8(q));
        }
        y.d = 1.0f / iscale;
    }
    return JXVGPU_STATUS_OK;
#else
    (void)x; (void)out_blocks; (void)num_blocks;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

#define JXVGPU_Q8K_NEON_ENTRIES(FMT, TR)                                                           \
jxvgpu_status_t jxvgpu_kernel_matvec_##FMT##_q8_k_neon(                                            \
    const void* w, const jxvgpu_act_q8_k_block_t* qx, float* out, size_t out_rows, size_t blocks_per_row) { \
    JXVGPU_Q8K_NEON_CALL(TR, w, qx, out, 1, out_rows, blocks_per_row, out_rows)                    \
}                                                                                                  \
jxvgpu_status_t jxvgpu_kernel_matmul_##FMT##_q8_k_neon(                                            \
    const void* w, const jxvgpu_act_q8_k_block_t* qx, float* out,                                  \
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {                    \
    JXVGPU_Q8K_NEON_CALL(TR, w, qx, out, seq_len, out_rows, blocks_per_row, out_stride)            \
}

#if JXVGPU_HAS_ARM_NEON_TU
#define JXVGPU_Q8K_NEON_CALL(TR, w, qx, out, seq, rows, bpr, stride) \
    return jxvgpu_neon_q8k::gemm<jxvgpu_neon_q8k::TR>(w, qx, out, seq, rows, bpr, stride);
#else
#define JXVGPU_Q8K_NEON_CALL(TR, w, qx, out, seq, rows, bpr, stride) \
    (void)w; (void)qx; (void)out; (void)(seq); (void)(rows); (void)(bpr); (void)(stride); \
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif

JXVGPU_Q8K_NEON_ENTRIES(q4_k, Q4K)
JXVGPU_Q8K_NEON_ENTRIES(q5_k, Q5K)
JXVGPU_Q8K_NEON_ENTRIES(q6_k, Q6K)
JXVGPU_Q8K_NEON_ENTRIES(q3_k, Q3K)
JXVGPU_Q8K_NEON_ENTRIES(q2_k, Q2K)

} // extern "C"

/* ---- Q4_0 x ActQ8_0 on the AArch64 packed layout (4-row x 8-byte interleave, llama.cpp-style) ----
 * Same container as the x86 packed layout: 16-row groups, 288 bytes per 32-weight block
 * column. On AArch64 each 288-byte column holds four 72-byte sub-groups of 4 rows r0..r3:
 *   [0..8)    the 4 rows' f16 scales,
 *   [8..24)   V0 = qs_r0[0..8]  | qs_r1[0..8]
 *   [24..40)  V1 = qs_r2[0..8]  | qs_r3[0..8]
 *   [40..56)  V2 = qs_r0[8..16] | qs_r1[8..16]
 *   [56..72)  V3 = qs_r2[8..16] | qs_r3[8..16]
 * every byte XORed with 0x88, so each nibble is the signed 4-bit weight q - 8 (low nibble:
 * weight i, high nibble: weight i + 16). `v << 4` and `v & 0xF0` give 16 * (q - 8) for the two
 * halves; the 1/16 folds into the float scale. Each 16-byte half is a 2-row x 8-weight SMMLA
 * operand, and SDOT against a duplicated 8-byte activation chunk serves the GEMV. */
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
namespace jxvgpu_neon_q40p {

constexpr size_t kGroupRows = 16;
constexpr size_t kColBytes = 288;
constexpr size_t kSubBytes = 72;

inline int8x16_t lo4(int8x16_t v) noexcept { return vshlq_n_s8(v, 4); }
inline int8x16_t hi4(int8x16_t v) noexcept { return vandq_s8(v, vdupq_n_s8(static_cast<int8_t>(0xF0))); }
inline int8x16_t dup_lo64(int8x16_t v) noexcept {
    return vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(v), 0));
}
inline int8x16_t dup_hi64(int8x16_t v) noexcept {
    return vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(v), 1));
}

/* GEMV: one token against one 16-row group. */
JXVGPU_NEON_DOTPROD_FN inline void group_gemv(const uint8_t* grp, const jxvgpu_act_q8_0_block_t* x, size_t bpr,
                                              float* out) noexcept {
    float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t* col = grp + b * kColBytes;
        const int8x16_t xl = vld1q_s8(x[b].qs), xh = vld1q_s8(x[b].qs + 16);
        const int8x16_t x00 = dup_lo64(xl), x08 = dup_hi64(xl), x16 = dup_lo64(xh), x24 = dup_hi64(xh);
        const float dx = x[b].d * 0.0625f;
        for (size_t g = 0; g < 4; ++g) {
            const uint8_t* sub = col + g * kSubBytes;
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub))));
            const int8x16_t v0 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 8));
            const int8x16_t v1 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 24));
            const int8x16_t v2 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 40));
            const int8x16_t v3 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 56));
            int32x4_t a01 = vdotq_s32(vdupq_n_s32(0), lo4(v0), x00);
            int32x4_t a23 = vdotq_s32(vdupq_n_s32(0), lo4(v1), x00);
            a01 = vdotq_s32(a01, hi4(v0), x16);
            a23 = vdotq_s32(a23, hi4(v1), x16);
            a01 = vdotq_s32(a01, lo4(v2), x08);
            a23 = vdotq_s32(a23, lo4(v3), x08);
            a01 = vdotq_s32(a01, hi4(v2), x24);
            a23 = vdotq_s32(a23, hi4(v3), x24);
            acc[g] = vfmaq_f32(acc[g], vcvtq_f32_s32(vpaddq_s32(a01, a23)), vmulq_n_f32(dw, dx));
        }
    }
    for (size_t g = 0; g < 4; ++g) vst1q_f32(out + 4 * g, acc[g]);
}

JXVGPU_NEON_DOTPROD_FN inline void gemv_tokens(const uint8_t* w, const jxvgpu_act_q8_0_block_t* qx, float* out,
                                               size_t seq_len, size_t groups, size_t bpr, size_t out_stride) noexcept {
    for (size_t s = 0; s < seq_len; ++s)
        for (size_t rg = 0; rg < groups; ++rg)
            group_gemv(w + rg * bpr * kColBytes, qx + s * bpr, bpr, out + s * out_stride + rg * kGroupRows);
}

#if JXVGPU_NEON_HAS_I8MM_VARIANT
/* Activations of 4 tokens for one 32-weight block, as SMMLA B operands:
 * b[pair][c] = {x_s(2pair)[8c..8c+8], x_s(2pair+1)[8c..8c+8]}, c = 0..3 (k0, k8, k16, k24). */
struct ActPairs4 {
    int8x16_t b[2][4];
    float32x4_t dx[2]; /* {dx(2p), dx(2p+1), dx(2p), dx(2p+1)} / 16 */
};

JXVGPU_NEON_I8MM_FN inline void pack_pairs4(const jxvgpu_act_q8_0_block_t* const* xs, size_t bpr,
                                            ActPairs4* dst) noexcept {
    for (size_t b = 0; b < bpr; ++b) {
        for (size_t p = 0; p < 2; ++p) {
            const jxvgpu_act_q8_0_block_t& a0 = xs[2 * p][b];
            const jxvgpu_act_q8_0_block_t& a1 = xs[2 * p + 1][b];
            const int64x2_t l0 = vreinterpretq_s64_s8(vld1q_s8(a0.qs)), h0 = vreinterpretq_s64_s8(vld1q_s8(a0.qs + 16));
            const int64x2_t l1 = vreinterpretq_s64_s8(vld1q_s8(a1.qs)), h1 = vreinterpretq_s64_s8(vld1q_s8(a1.qs + 16));
            dst[b].b[p][0] = vreinterpretq_s8_s64(vzip1q_s64(l0, l1));
            dst[b].b[p][1] = vreinterpretq_s8_s64(vzip2q_s64(l0, l1));
            dst[b].b[p][2] = vreinterpretq_s8_s64(vzip1q_s64(h0, h1));
            dst[b].b[p][3] = vreinterpretq_s8_s64(vzip2q_s64(h0, h1));
            const float d4[4] = {a0.d * 0.0625f, a1.d * 0.0625f, a0.d * 0.0625f, a1.d * 0.0625f};
            dst[b].dx[p] = vld1q_f32(d4);
        }
    }
}

/* 4 tokens against one 16-row group with SMMLA: tiles {r_a s0, r_a s1, r_b s0, r_b s1}. */
template <size_t NP>
JXVGPU_NEON_I8MM_FN inline void group_gemm_np(const uint8_t* grp, const ActPairs4* xa, size_t bpr,
                                            float* const* outs) noexcept {
    /* acc[g][rp][p]: sub-group g, row pair rp (rows 4g+2rp, 4g+2rp+1), token pair p. */
    float32x4_t acc[4][2][NP];
    for (size_t g = 0; g < 4; ++g)
        for (size_t rp = 0; rp < 2; ++rp)
            for (size_t p = 0; p < NP; ++p) acc[g][rp][p] = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t* col = grp + b * kColBytes;
        const ActPairs4& a = xa[b];
        for (size_t g = 0; g < 4; ++g) {
            const uint8_t* sub = col + g * kSubBytes;
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub))));
            const float32x4_t dw01 = vzip1q_f32(dw, dw); /* {d0, d0, d1, d1} */
            const float32x4_t dw23 = vzip2q_f32(dw, dw); /* {d2, d2, d3, d3} */
            const int8x16_t v0 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 8));
            const int8x16_t v1 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 24));
            const int8x16_t v2 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 40));
            const int8x16_t v3 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 56));
            const int8x16_t r01k0 = lo4(v0), r01k16 = hi4(v0), r01k8 = lo4(v2), r01k24 = hi4(v2);
            const int8x16_t r23k0 = lo4(v1), r23k16 = hi4(v1), r23k8 = lo4(v3), r23k24 = hi4(v3);
            for (size_t p = 0; p < NP; ++p) {
                int32x4_t t01 = vmmlaq_s32(vdupq_n_s32(0), r01k0, a.b[p][0]);
                int32x4_t t23 = vmmlaq_s32(vdupq_n_s32(0), r23k0, a.b[p][0]);
                t01 = vmmlaq_s32(t01, r01k8, a.b[p][1]);
                t23 = vmmlaq_s32(t23, r23k8, a.b[p][1]);
                t01 = vmmlaq_s32(t01, r01k16, a.b[p][2]);
                t23 = vmmlaq_s32(t23, r23k16, a.b[p][2]);
                t01 = vmmlaq_s32(t01, r01k24, a.b[p][3]);
                t23 = vmmlaq_s32(t23, r23k24, a.b[p][3]);
                acc[g][0][p] = vfmaq_f32(acc[g][0][p], vcvtq_f32_s32(t01), vmulq_f32(dw01, a.dx[p]));
                acc[g][1][p] = vfmaq_f32(acc[g][1][p], vcvtq_f32_s32(t23), vmulq_f32(dw23, a.dx[p]));
            }
        }
    }
    for (size_t g = 0; g < 4; ++g)
        for (size_t rp = 0; rp < 2; ++rp)
            for (size_t p = 0; p < NP; ++p) {
                float v[4];
                vst1q_f32(v, acc[g][rp][p]);
                const size_t r = 4 * g + 2 * rp;
                outs[2 * p][r] = v[0];
                outs[2 * p + 1][r] = v[1];
                outs[2 * p][r + 1] = v[2];
                outs[2 * p + 1][r + 1] = v[3];
            }
}

JXVGPU_NEON_I8MM_FN inline void group_gemm4(const uint8_t* grp, const ActPairs4* xa, size_t bpr,
                                            float* const* outs) noexcept {
    group_gemm_np<2>(grp, xa, bpr, outs);
}

JXVGPU_NEON_I8MM_FN inline void gemm_i8mm(const uint8_t* w, const jxvgpu_act_q8_0_block_t* qx, float* out,
                                          size_t seq_len, size_t groups, size_t bpr, size_t out_stride,
                                          ActPairs4* packed) noexcept {
    const size_t full = seq_len / 4 * 4;
    const size_t rem = seq_len - full;
    /* Leftover tokens are padded to the next pair (repeating the last token, extra outputs
     * dropped in scratch) and run as an i8mm pair tile right after the last full tile, while
     * that group's weights are still in L1. */
    ActPairs4* tail = packed + bpr;
    alignas(16) float scratch[kGroupRows];
    if (rem > 1) {
        const jxvgpu_act_q8_0_block_t* ts[4];
        for (size_t t = 0; t < 4; ++t) ts[t] = qx + (full + (t < rem ? t : rem - 1)) * bpr;
        pack_pairs4(ts, bpr, tail);
    }
    for (size_t s0 = 0; s0 < full; s0 += 4) {
        const jxvgpu_act_q8_0_block_t* xs[4];
        for (size_t s = 0; s < 4; ++s) xs[s] = qx + (s0 + s) * bpr;
        pack_pairs4(xs, bpr, packed);
        /* The 1-3 leftover tokens ride along with the last 4-token tile, group by group, so
         * their SDOT pass reads weights the i8mm tile just pulled into L1. */
        const bool fuse_tail = rem != 0 && s0 + 4 == full;
        for (size_t rg = 0; rg < groups; ++rg) {
            float* outs[4];
            for (size_t s = 0; s < 4; ++s) outs[s] = out + (s0 + s) * out_stride + rg * kGroupRows;
            const uint8_t* grp = w + rg * bpr * kColBytes;
            group_gemm4(grp, packed, bpr, outs);
            if (fuse_tail) {
                float* touts[4];
                for (size_t t = 0; t < 4; ++t)
                    touts[t] = t < rem ? out + (full + t) * out_stride + rg * kGroupRows : scratch;
                /* One leftover token is cheaper as SDOT than as a half-wasted pair tile. */
                if (rem == 1) gemv_tokens(grp, qx + full * bpr, touts[0], 1, 1, bpr, out_stride);
                else if (rem == 2) group_gemm_np<1>(grp, tail, bpr, touts);
                else group_gemm_np<2>(grp, tail, bpr, touts);
            }
        }
    }
    if (full == 0) gemv_tokens(w, qx, out, seq_len, groups, bpr, out_stride);
}
#endif

} // namespace jxvgpu_neon_q40p
#endif

/* ---- Q5_0 x ActQ8_0 on the AArch64 packed layout ----
 * Same 352-byte container as the x86 packed Q5_0 layout. Each column holds four 88-byte 4-row
 * sub-groups laid out like packed Q4_0 (f16 scales stored as 2d, then V0..V3 of plain nibbles)
 * plus H at [72..88): bit t of byte j is 1 - (high bit) for target t, lane j, where targets are
 * V0 low, V0 high, V1 low, ..., V3 high nibbles. Decoding gives 8 * (q - 16) per byte; the 1/8
 * is the stored 2d times the shared 1/16 activation scale. */
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
namespace jxvgpu_neon_q50p {

constexpr size_t kGroupRows = 16;
constexpr size_t kColBytes = 352;
constexpr size_t kSubBytes = 88;

/* Lane = 8 * (q - 16) for a 5-bit weight q = n + 16h: bits 3..6 carry the nibble n and bit 7 the
 * stored bit s = 1 - h, so the signed byte is 8n - 128s. `hb` holds s at bit 7 and zeros in bits
 * 0..2; the 0x78 select keeps the nibble from the shifted data. */
inline int8x16_t q5lo(int8x16_t v, uint8x16_t hb) noexcept {
    return vreinterpretq_s8_u8(vbslq_u8(vdupq_n_u8(0x78), vshlq_n_u8(vreinterpretq_u8_s8(v), 3), hb));
}
inline int8x16_t q5hi(int8x16_t v, uint8x16_t hb) noexcept {
    return vreinterpretq_s8_u8(vbslq_u8(vdupq_n_u8(0x78), vshrq_n_u8(vreinterpretq_u8_s8(v), 1), hb));
}
/* Bit t of H byte j is the stored bit of target t lane j (t = 2 * Vi + {0: low, 1: high nibble}). */
struct HighBits {
    uint8x16_t t[8];
    explicit HighBits(const uint8_t* p) noexcept {
        const uint8x16_t h = vld1q_u8(p);
        const uint8x16_t hc = vandq_u8(h, vdupq_n_u8(0xF8));
        t[0] = vshlq_n_u8(h, 7); t[1] = vshlq_n_u8(h, 6); t[2] = vshlq_n_u8(h, 5);
        t[3] = vshlq_n_u8(h, 4); t[4] = vshlq_n_u8(h, 3); t[5] = vshlq_n_u8(hc, 2);
        t[6] = vshlq_n_u8(hc, 1); t[7] = hc;
    }
};
inline int8x16_t dup_lo64(int8x16_t v) noexcept {
    return vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(v), 0));
}
inline int8x16_t dup_hi64(int8x16_t v) noexcept {
    return vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(v), 1));
}

/* GEMV: one token against one 16-row group. */
JXVGPU_NEON_DOTPROD_FN inline void group_gemv(const uint8_t* grp, const jxvgpu_act_q8_0_block_t* x, size_t bpr,
                                              float* out) noexcept {
    float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t* col = grp + b * kColBytes;
        const int8x16_t xl = vld1q_s8(x[b].qs), xh = vld1q_s8(x[b].qs + 16);
        const int8x16_t x00 = dup_lo64(xl), x08 = dup_hi64(xl), x16 = dup_lo64(xh), x24 = dup_hi64(xh);
        const float dx = x[b].d * 0.0625f;
        for (size_t g = 0; g < 4; ++g) {
            const uint8_t* sub = col + g * kSubBytes;
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub))));
            const int8x16_t v0 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 8));
            const int8x16_t v1 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 24));
            const int8x16_t v2 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 40));
            const int8x16_t v3 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 56));
            const HighBits hb(sub + 72);
            int32x4_t a01 = vdotq_s32(vdupq_n_s32(0), q5lo(v0, hb.t[0]), x00);
            int32x4_t a23 = vdotq_s32(vdupq_n_s32(0), q5lo(v1, hb.t[2]), x00);
            a01 = vdotq_s32(a01, q5hi(v0, hb.t[1]), x16);
            a23 = vdotq_s32(a23, q5hi(v1, hb.t[3]), x16);
            a01 = vdotq_s32(a01, q5lo(v2, hb.t[4]), x08);
            a23 = vdotq_s32(a23, q5lo(v3, hb.t[6]), x08);
            a01 = vdotq_s32(a01, q5hi(v2, hb.t[5]), x24);
            a23 = vdotq_s32(a23, q5hi(v3, hb.t[7]), x24);
            acc[g] = vfmaq_f32(acc[g], vcvtq_f32_s32(vpaddq_s32(a01, a23)), vmulq_n_f32(dw, dx));
        }
    }
    for (size_t g = 0; g < 4; ++g) vst1q_f32(out + 4 * g, acc[g]);
}

JXVGPU_NEON_DOTPROD_FN inline void gemv_tokens(const uint8_t* w, const jxvgpu_act_q8_0_block_t* qx, float* out,
                                               size_t seq_len, size_t groups, size_t bpr, size_t out_stride) noexcept {
    for (size_t s = 0; s < seq_len; ++s)
        for (size_t rg = 0; rg < groups; ++rg)
            group_gemv(w + rg * bpr * kColBytes, qx + s * bpr, bpr, out + s * out_stride + rg * kGroupRows);
}

#if JXVGPU_NEON_HAS_I8MM_VARIANT
/* Activations of 4 tokens for one 32-weight block, as SMMLA B operands:
 * b[pair][c] = {x_s(2pair)[8c..8c+8], x_s(2pair+1)[8c..8c+8]}, c = 0..3 (k0, k8, k16, k24). */
struct ActPairs4 {
    int8x16_t b[2][4];
    float32x4_t dx[2]; /* {dx(2p), dx(2p+1), dx(2p), dx(2p+1)} / 16 */
};

JXVGPU_NEON_I8MM_FN inline void pack_pairs4(const jxvgpu_act_q8_0_block_t* const* xs, size_t bpr,
                                            ActPairs4* dst) noexcept {
    for (size_t b = 0; b < bpr; ++b) {
        for (size_t p = 0; p < 2; ++p) {
            const jxvgpu_act_q8_0_block_t& a0 = xs[2 * p][b];
            const jxvgpu_act_q8_0_block_t& a1 = xs[2 * p + 1][b];
            const int64x2_t l0 = vreinterpretq_s64_s8(vld1q_s8(a0.qs)), h0 = vreinterpretq_s64_s8(vld1q_s8(a0.qs + 16));
            const int64x2_t l1 = vreinterpretq_s64_s8(vld1q_s8(a1.qs)), h1 = vreinterpretq_s64_s8(vld1q_s8(a1.qs + 16));
            dst[b].b[p][0] = vreinterpretq_s8_s64(vzip1q_s64(l0, l1));
            dst[b].b[p][1] = vreinterpretq_s8_s64(vzip2q_s64(l0, l1));
            dst[b].b[p][2] = vreinterpretq_s8_s64(vzip1q_s64(h0, h1));
            dst[b].b[p][3] = vreinterpretq_s8_s64(vzip2q_s64(h0, h1));
            const float d4[4] = {a0.d * 0.0625f, a1.d * 0.0625f, a0.d * 0.0625f, a1.d * 0.0625f};
            dst[b].dx[p] = vld1q_f32(d4);
        }
    }
}

/* 4 tokens against one 16-row group with SMMLA: tiles {r_a s0, r_a s1, r_b s0, r_b s1}. */
template <size_t NP>
JXVGPU_NEON_I8MM_FN inline void group_gemm_np(const uint8_t* grp, const ActPairs4* xa, size_t bpr,
                                            float* const* outs) noexcept {
    /* acc[g][rp][p]: sub-group g, row pair rp (rows 4g+2rp, 4g+2rp+1), token pair p. */
    float32x4_t acc[4][2][NP];
    for (size_t g = 0; g < 4; ++g)
        for (size_t rp = 0; rp < 2; ++rp)
            for (size_t p = 0; p < NP; ++p) acc[g][rp][p] = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t* col = grp + b * kColBytes;
        const ActPairs4& a = xa[b];
        for (size_t g = 0; g < 4; ++g) {
            const uint8_t* sub = col + g * kSubBytes;
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub))));
            const float32x4_t dw01 = vzip1q_f32(dw, dw); /* {d0, d0, d1, d1} */
            const float32x4_t dw23 = vzip2q_f32(dw, dw); /* {d2, d2, d3, d3} */
            const int8x16_t v0 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 8));
            const int8x16_t v1 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 24));
            const int8x16_t v2 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 40));
            const int8x16_t v3 = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 56));
            const HighBits hb(sub + 72);
            const int8x16_t r01k0 = q5lo(v0, hb.t[0]), r01k16 = q5hi(v0, hb.t[1]);
            const int8x16_t r01k8 = q5lo(v2, hb.t[4]), r01k24 = q5hi(v2, hb.t[5]);
            const int8x16_t r23k0 = q5lo(v1, hb.t[2]), r23k16 = q5hi(v1, hb.t[3]);
            const int8x16_t r23k8 = q5lo(v3, hb.t[6]), r23k24 = q5hi(v3, hb.t[7]);
            for (size_t p = 0; p < NP; ++p) {
                int32x4_t t01 = vmmlaq_s32(vdupq_n_s32(0), r01k0, a.b[p][0]);
                int32x4_t t23 = vmmlaq_s32(vdupq_n_s32(0), r23k0, a.b[p][0]);
                t01 = vmmlaq_s32(t01, r01k8, a.b[p][1]);
                t23 = vmmlaq_s32(t23, r23k8, a.b[p][1]);
                t01 = vmmlaq_s32(t01, r01k16, a.b[p][2]);
                t23 = vmmlaq_s32(t23, r23k16, a.b[p][2]);
                t01 = vmmlaq_s32(t01, r01k24, a.b[p][3]);
                t23 = vmmlaq_s32(t23, r23k24, a.b[p][3]);
                acc[g][0][p] = vfmaq_f32(acc[g][0][p], vcvtq_f32_s32(t01), vmulq_f32(dw01, a.dx[p]));
                acc[g][1][p] = vfmaq_f32(acc[g][1][p], vcvtq_f32_s32(t23), vmulq_f32(dw23, a.dx[p]));
            }
        }
    }
    for (size_t g = 0; g < 4; ++g)
        for (size_t rp = 0; rp < 2; ++rp)
            for (size_t p = 0; p < NP; ++p) {
                float v[4];
                vst1q_f32(v, acc[g][rp][p]);
                const size_t r = 4 * g + 2 * rp;
                outs[2 * p][r] = v[0];
                outs[2 * p + 1][r] = v[1];
                outs[2 * p][r + 1] = v[2];
                outs[2 * p + 1][r + 1] = v[3];
            }
}

JXVGPU_NEON_I8MM_FN inline void group_gemm4(const uint8_t* grp, const ActPairs4* xa, size_t bpr,
                                            float* const* outs) noexcept {
    group_gemm_np<2>(grp, xa, bpr, outs);
}

JXVGPU_NEON_I8MM_FN inline void gemm_i8mm(const uint8_t* w, const jxvgpu_act_q8_0_block_t* qx, float* out,
                                          size_t seq_len, size_t groups, size_t bpr, size_t out_stride,
                                          ActPairs4* packed) noexcept {
    const size_t full = seq_len / 4 * 4;
    const size_t rem = seq_len - full;
    /* Leftover tokens are padded to the next pair (repeating the last token, extra outputs
     * dropped in scratch) and run as an i8mm pair tile right after the last full tile, while
     * that group's weights are still in L1. */
    ActPairs4* tail = packed + bpr;
    alignas(16) float scratch[kGroupRows];
    if (rem > 1) {
        const jxvgpu_act_q8_0_block_t* ts[4];
        for (size_t t = 0; t < 4; ++t) ts[t] = qx + (full + (t < rem ? t : rem - 1)) * bpr;
        pack_pairs4(ts, bpr, tail);
    }
    for (size_t s0 = 0; s0 < full; s0 += 4) {
        const jxvgpu_act_q8_0_block_t* xs[4];
        for (size_t s = 0; s < 4; ++s) xs[s] = qx + (s0 + s) * bpr;
        pack_pairs4(xs, bpr, packed);
        /* The 1-3 leftover tokens ride along with the last 4-token tile, group by group, so
         * their SDOT pass reads weights the i8mm tile just pulled into L1. */
        const bool fuse_tail = rem != 0 && s0 + 4 == full;
        for (size_t rg = 0; rg < groups; ++rg) {
            float* outs[4];
            for (size_t s = 0; s < 4; ++s) outs[s] = out + (s0 + s) * out_stride + rg * kGroupRows;
            const uint8_t* grp = w + rg * bpr * kColBytes;
            group_gemm4(grp, packed, bpr, outs);
            if (fuse_tail) {
                float* touts[4];
                for (size_t t = 0; t < 4; ++t)
                    touts[t] = t < rem ? out + (full + t) * out_stride + rg * kGroupRows : scratch;
                /* One leftover token is cheaper as SDOT than as a half-wasted pair tile. */
                if (rem == 1) gemv_tokens(grp, qx + full * bpr, touts[0], 1, 1, bpr, out_stride);
                else if (rem == 2) group_gemm_np<1>(grp, tail, bpr, touts);
                else group_gemm_np<2>(grp, tail, bpr, touts);
            }
        }
    }
    if (full == 0) gemv_tokens(w, qx, out, seq_len, groups, bpr, out_stride);
}
#endif

} // namespace jxvgpu_neon_q50p

#endif

extern "C" {

jxvgpu_status_t jxvgpu_repack_neon_q4_0(const void* src, void* dst, size_t row_bytes, size_t bpr,
                                         size_t rg_lo, size_t rg_hi) {
    if (src == nullptr || dst == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (row_bytes < bpr * 18) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (size_t rg = rg_lo; rg < rg_hi; ++rg) {
        uint8_t* gdst = d + (rg - rg_lo) * bpr * 288;
        for (size_t b = 0; b < bpr; ++b) {
            for (size_t g = 0; g < 4; ++g) {
                uint8_t* sub = gdst + b * 288 + g * 72;
                for (size_t r = 0; r < 4; ++r) {
                    const uint8_t* blk = s + (rg * 16 + g * 4 + r) * row_bytes + b * 18;
                    sub[2 * r] = blk[0];
                    sub[2 * r + 1] = blk[1];
                    /* rows 0,1 -> V0 (bytes 0..8) and V2 (8..16); rows 2,3 -> V1 and V3. */
                    const size_t vlo = (r < 2) ? 8 : 24;
                    const size_t half = (r & 1) * 8;
                    for (size_t t = 0; t < 8; ++t) {
                        sub[vlo + half + t] = static_cast<uint8_t>(blk[2 + t] ^ 0x88u);
                        sub[vlo + 32 + half + t] = static_cast<uint8_t>(blk[2 + 8 + t] ^ 0x88u);
                    }
                }
            }
        }
    }
    return JXVGPU_STATUS_OK;
}

jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_q8_0_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
    if (out_rows % 16 != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 18) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (!neon_cpu_has_dotprod()) return JXVGPU_STATUS_UNSUPPORTED_ISA;
    const auto* w = static_cast<const uint8_t*>(w_packed);
    const size_t groups = out_rows / 16;
#if JXVGPU_NEON_HAS_I8MM_VARIANT
    if (seq_len >= 4 && neon_cpu_has_i8mm()) {
        auto* packed = static_cast<jxvgpu_neon_q40p::ActPairs4*>(
            std::aligned_alloc(16, 2 * blocks_per_row * sizeof(jxvgpu_neon_q40p::ActPairs4)));
        if (packed != nullptr) {
            jxvgpu_neon_q40p::gemm_i8mm(w, qx, out, seq_len, groups, blocks_per_row, out_stride, packed);
            std::free(packed);
            return JXVGPU_STATUS_OK;
        }
    }
#endif
    jxvgpu_neon_q40p::gemv_tokens(w, qx, out, seq_len, groups, blocks_per_row, out_stride);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_q8_0_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row) {
    return jxvgpu_kernel_matmul_q4_0_q8_0_neon_packed(w_packed, qx, out, 1, out_rows, blocks_per_row, out_rows);
}

jxvgpu_status_t jxvgpu_kernel_matmul_q5_0_q8_0_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
    if (out_rows % 16 != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 22) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (!neon_cpu_has_dotprod()) return JXVGPU_STATUS_UNSUPPORTED_ISA;
    const auto* w = static_cast<const uint8_t*>(w_packed);
    const size_t groups = out_rows / 16;
#if JXVGPU_NEON_HAS_I8MM_VARIANT
    if (seq_len >= 4 && neon_cpu_has_i8mm()) {
        auto* packed = static_cast<jxvgpu_neon_q50p::ActPairs4*>(
            std::aligned_alloc(16, 2 * blocks_per_row * sizeof(jxvgpu_neon_q50p::ActPairs4)));
        if (packed != nullptr) {
            jxvgpu_neon_q50p::gemm_i8mm(w, qx, out, seq_len, groups, blocks_per_row, out_stride, packed);
            std::free(packed);
            return JXVGPU_STATUS_OK;
        }
    }
#endif
    jxvgpu_neon_q50p::gemv_tokens(w, qx, out, seq_len, groups, blocks_per_row, out_stride);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_0_q8_0_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row) {
    return jxvgpu_kernel_matmul_q5_0_q8_0_neon_packed(w_packed, qx, out, 1, out_rows, blocks_per_row, out_rows);
}

} // extern "C"

/* ---- Q4_K x ActQ8_K on the AArch64 packed layout (rows in lanes) ----
 * Same container size as the x86 packed Q4_K layout: 16-row groups, 2368 bytes (16 x 148) per
 * 256-weight super-block column. On AArch64 each column holds four 592-byte sub-groups of 4 rows:
 *   [0..8)     the 4 rows' f16 d,      [8..16)   the 4 rows' f16 dmin,
 *   [16..48)   6-bit scales unpacked as sc[j][r] (sub-block j = 0..7, row r = 0..3),
 *   [48..80)   mins unpacked as mn[j][r],
 *   [80..592)  32 x 16 bytes V[c][t] (c = 0..3 64-weight chunks, t = 0..7): byte 4*r + u of
 *              V[c][t] is qs_r[32c + 4t + u], i.e. its low nibble is weight 4t+u of sub-block
 *              2c and its high nibble weight 4t+u of sub-block 2c+1.
 * One SDOT by element then covers 4 rows x 4 weights, and the sub-block scales multiply all
 * four rows' integer sums with a single vector MLA. */
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
namespace jxvgpu_neon_q4kp {

constexpr size_t kGroupRows = 16;
/* Q5_K adds H[t] (t = 0..7, 16 bytes each, byte 4*r + u = qh_r[4t + u]) at [592..720). */
template <bool Q5> struct Geo {
    static constexpr size_t kColBytes = Q5 ? 2880 : 2368;
    static constexpr size_t kSubBytes = Q5 ? 720 : 592;
};

#define JXVGPU_Q4KP_T(T, LANEV, LANE)                                                              \
    {                                                                                              \
        const uint8x16_t v_ = vld1q_u8(q + 16 * (T));                                              \
        uint8x16_t lou_ = vandq_u8(v_, m0f), hiu_ = vshrq_n_u8(v_, 4);                             \
        if (Q5) {                                                                                  \
            const uint8x16_t h_ = vld1q_u8(hq + 16 * (T));                                         \
            lou_ = vorrq_u8(lou_, vandq_u8(vtstq_u8(h_, blo), m10));                               \
            hiu_ = vorrq_u8(hiu_, vandq_u8(vtstq_u8(h_, bhi), m10));                               \
        }                                                                                          \
        const int8x16_t lo_ = vreinterpretq_s8_u8(lou_);                                           \
        const int8x16_t hi_ = vreinterpretq_s8_u8(hiu_);                                           \
        for (size_t s = 0; s < S; ++s) {                                                           \
            dlo[s] = vdotq_laneq_s32(dlo[s], lo_, xe[s][LANEV], LANE);                             \
            dhi[s] = vdotq_laneq_s32(dhi[s], hi_, xo[s][LANEV], LANE);                             \
        }                                                                                          \
    }

template <size_t S, bool Q5>
JXVGPU_NEON_DOTPROD_FN inline void group_tile(const uint8_t* grp, const jxvgpu_act_q8_k_block_t* const* xs,
                                              size_t nsb, float* const* outs) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F), m10 = vdupq_n_u8(0x10);
    constexpr size_t kColBytes = Geo<Q5>::kColBytes, kSubBytes = Geo<Q5>::kSubBytes;
    float32x4_t acc[4][S];
    for (size_t g = 0; g < 4; ++g)
        for (size_t s = 0; s < S; ++s) acc[g][s] = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < nsb; ++b) {
        const uint8_t* col = grp + b * kColBytes;
        /* Per token: 8 sub-block pair sums (for the mins) and dy. */
        int16x8_t pairs[S];
        float dy[S];
        for (size_t s = 0; s < S; ++s) {
            pairs[s] = vpaddq_s16(vld1q_s16(xs[s][b].bsums), vld1q_s16(xs[s][b].bsums + 8));
            dy[s] = xs[s][b].d;
        }
        for (size_t g = 0; g < 4; ++g) {
            const uint8_t* sub = col + g * kSubBytes;
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub))));
            const float32x4_t mw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub + 8))));
            const uint8x16_t sc01 = vld1q_u8(sub + 16), sc23 = vld1q_u8(sub + 32);
            const uint16x8_t s0 = vmovl_u8(vget_low_u8(sc01)), s1 = vmovl_high_u8(sc01);
            const uint16x8_t s2 = vmovl_u8(vget_low_u8(sc23)), s3 = vmovl_high_u8(sc23);
            int32x4_t scj[8];
            scj[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s0)));
            scj[1] = vreinterpretq_s32_u32(vmovl_high_u16(s0));
            scj[2] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s1)));
            scj[3] = vreinterpretq_s32_u32(vmovl_high_u16(s1));
            scj[4] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s2)));
            scj[5] = vreinterpretq_s32_u32(vmovl_high_u16(s2));
            scj[6] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s3)));
            scj[7] = vreinterpretq_s32_u32(vmovl_high_u16(s3));
            int32x4_t iacc[S];
            for (size_t s = 0; s < S; ++s) iacc[s] = vdupq_n_s32(0);
            for (size_t c = 0; c < 4; ++c) {
                const uint8_t* q = sub + 80 + c * 128;
                const uint8_t* hq = sub + 592;
                const uint8x16_t blo = vdupq_n_u8(static_cast<uint8_t>(1u << (2 * c)));
                const uint8x16_t bhi = vdupq_n_u8(static_cast<uint8_t>(2u << (2 * c)));
                (void)hq; (void)blo; (void)bhi; (void)m10;
                int8x16_t xe[S][2], xo[S][2];
                for (size_t s = 0; s < S; ++s) {
                    const int8_t* xq = xs[s][b].qs + 64 * c;
                    xe[s][0] = vld1q_s8(xq);
                    xe[s][1] = vld1q_s8(xq + 16);
                    xo[s][0] = vld1q_s8(xq + 32);
                    xo[s][1] = vld1q_s8(xq + 48);
                }
                int32x4_t dlo[S], dhi[S];
                for (size_t s = 0; s < S; ++s) { dlo[s] = vdupq_n_s32(0); dhi[s] = vdupq_n_s32(0); }
                JXVGPU_Q4KP_T(0, 0, 0) JXVGPU_Q4KP_T(1, 0, 1) JXVGPU_Q4KP_T(2, 0, 2) JXVGPU_Q4KP_T(3, 0, 3)
                JXVGPU_Q4KP_T(4, 1, 0) JXVGPU_Q4KP_T(5, 1, 1) JXVGPU_Q4KP_T(6, 1, 2) JXVGPU_Q4KP_T(7, 1, 3)
                for (size_t s = 0; s < S; ++s) {
                    iacc[s] = vmlaq_s32(iacc[s], dlo[s], scj[2 * c]);
                    iacc[s] = vmlaq_s32(iacc[s], dhi[s], scj[2 * c + 1]);
                }
            }
            /* Mins: sum_j mn[j][r] * pair_j, rows in lanes. */
            const uint8x16_t mn01 = vld1q_u8(sub + 48), mn23 = vld1q_u8(sub + 64);
            const int16x8_t n0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mn01)));
            const int16x8_t n1 = vreinterpretq_s16_u16(vmovl_high_u8(mn01));
            const int16x8_t n2 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mn23)));
            const int16x8_t n3 = vreinterpretq_s16_u16(vmovl_high_u8(mn23));
            for (size_t s = 0; s < S; ++s) {
                int32x4_t m = vmull_laneq_s16(vget_low_s16(n0), pairs[s], 0);
                m = vmlal_laneq_s16(m, vget_high_s16(n0), pairs[s], 1);
                m = vmlal_laneq_s16(m, vget_low_s16(n1), pairs[s], 2);
                m = vmlal_laneq_s16(m, vget_high_s16(n1), pairs[s], 3);
                m = vmlal_laneq_s16(m, vget_low_s16(n2), pairs[s], 4);
                m = vmlal_laneq_s16(m, vget_high_s16(n2), pairs[s], 5);
                m = vmlal_laneq_s16(m, vget_low_s16(n3), pairs[s], 6);
                m = vmlal_laneq_s16(m, vget_high_s16(n3), pairs[s], 7);
                acc[g][s] = vfmaq_f32(acc[g][s], vcvtq_f32_s32(iacc[s]), vmulq_n_f32(dw, dy[s]));
                acc[g][s] = vfmsq_f32(acc[g][s], vcvtq_f32_s32(m), vmulq_n_f32(mw, dy[s]));
            }
        }
    }
    for (size_t g = 0; g < 4; ++g)
        for (size_t s = 0; s < S; ++s) vst1q_f32(outs[s] + 4 * g, acc[g][s]);
}

template <bool Q5>
JXVGPU_NEON_DOTPROD_FN inline void gemm(const uint8_t* w, const jxvgpu_act_q8_k_block_t* qx, float* out,
                                        size_t seq_len, size_t out_rows, size_t nsb, size_t out_stride) noexcept {
    const size_t groups = out_rows / kGroupRows;
    /* A 1-3 token tail runs per group right after the last full 4-token tile, while that
     * group's weights are still in L1, instead of streaming every weight a second time. */
    const size_t full = seq_len / 4 * 4, rem = seq_len - full;
    const auto tile = [&](const uint8_t* grp, size_t s0, size_t sn, size_t rg) {
        const jxvgpu_act_q8_k_block_t* xs[4] = {nullptr, nullptr, nullptr, nullptr};
        float* outs[4] = {nullptr, nullptr, nullptr, nullptr};
        for (size_t s = 0; s < sn; ++s) {
            xs[s] = qx + (s0 + s) * nsb;
            outs[s] = out + (s0 + s) * out_stride + rg * kGroupRows;
        }
        switch (sn) {
            case 1: group_tile<1, Q5>(grp, xs, nsb, outs); break;
            case 2: group_tile<2, Q5>(grp, xs, nsb, outs); break;
            case 3: group_tile<3, Q5>(grp, xs, nsb, outs); break;
            default: group_tile<4, Q5>(grp, xs, nsb, outs); break;
        }
    };
    if (full == 0) {
        for (size_t rg = 0; rg < groups; ++rg) tile(w + rg * nsb * Geo<Q5>::kColBytes, 0, rem, rg);
        return;
    }
    for (size_t s0 = 0; s0 < full; s0 += 4) {
        const bool fuse_tail = rem != 0 && s0 + 4 == full;
        for (size_t rg = 0; rg < groups; ++rg) {
            const uint8_t* grp = w + rg * nsb * Geo<Q5>::kColBytes;
            tile(grp, s0, 4, rg);
            if (fuse_tail) tile(grp, full, rem, rg);
        }
    }
}

} // namespace jxvgpu_neon_q4kp
#endif

extern "C" {

jxvgpu_status_t jxvgpu_repack_neon_q4_k(const void* src, void* dst, size_t row_bytes, size_t sbpr,
                                         size_t rg_lo, size_t rg_hi) {
    if (src == nullptr || dst == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (row_bytes < sbpr * 144) return JXVGPU_STATUS_INVALID_ARG;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (size_t rg = rg_lo; rg < rg_hi; ++rg) {
        uint8_t* gdst = d + (rg - rg_lo) * sbpr * 2368;
        for (size_t b = 0; b < sbpr; ++b) {
            for (size_t g = 0; g < 4; ++g) {
                uint8_t* sub = gdst + b * 2368 + g * 592;
                for (size_t r = 0; r < 4; ++r) {
                    const uint8_t* blk = s + (rg * 16 + g * 4 + r) * row_bytes + b * 144;
                    sub[2 * r] = blk[0];
                    sub[2 * r + 1] = blk[1];
                    sub[8 + 2 * r] = blk[2];
                    sub[8 + 2 * r + 1] = blk[3];
                    const uint8_t* q = blk + 4; /* 12 packed scale bytes */
                    for (size_t j = 0; j < 8; ++j) {
                        uint8_t sc, mn;
                        if (j < 4) {
                            sc = q[j] & 63;
                            mn = q[j + 4] & 63;
                        } else {
                            sc = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
                            mn = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
                        }
                        sub[16 + 4 * j + r] = sc;
                        sub[48 + 4 * j + r] = mn;
                    }
                    const uint8_t* qs = blk + 16;
                    for (size_t c = 0; c < 4; ++c)
                        for (size_t t = 0; t < 8; ++t)
                            for (size_t u = 0; u < 4; ++u)
                                sub[80 + c * 128 + 16 * t + 4 * r + u] = qs[32 * c + 4 * t + u];
                }
            }
        }
    }
    return JXVGPU_STATUS_OK;
}

jxvgpu_status_t jxvgpu_kernel_matmul_q4_k_q8_k_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_k_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t superblocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
    if (out_rows % 16 != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, superblocks_per_row, 148) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (!neon_cpu_has_dotprod()) return JXVGPU_STATUS_UNSUPPORTED_ISA;
    jxvgpu_neon_q4kp::gemm<false>(static_cast<const uint8_t*>(w_packed), qx, out, seq_len, out_rows,
                           superblocks_per_row, out_stride);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)superblocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_k_q8_k_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_k_block_t* qx, float* out,
    size_t out_rows, size_t superblocks_per_row) {
    return jxvgpu_kernel_matmul_q4_k_q8_k_neon_packed(w_packed, qx, out, 1, out_rows, superblocks_per_row, out_rows);
}

} // extern "C"

/* ---- Q6_K x ActQ8_K on the AArch64 packed layout (rows in lanes) ----
 * Same container size as the x86 packed Q6_K layout: 16-row groups, 3360 bytes (16 x 210) per
 * 256-weight super-block column, as four 840-byte sub-groups of 4 rows:
 *   [0..8)     the 4 rows' f16 d,
 *   [8..72)    signed scales sc[i][r] (16-weight group i = 0..15, row r = 0..3),
 *   [72..840)  per half nh = 0..1 (384 bytes): QL[nh][t] (t = 0..15) then QH[nh][t] (t = 0..7),
 *              16 bytes each, byte 4*r + u holding ql_r[64nh + 4t + u] / qh_r[32nh + 4t + u].
 * For l = 4t + u (t < 8), QL[t], QL[t+8] and QH[t] give weights l, l+32, l+64, l+96 of the
 * half exactly as ggml's Q6_K decode does; the -32 offset is applied per 16-weight group as
 * 32 * sc * bsum, which the bsums of ActQ8_K provide directly. */
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
namespace jxvgpu_neon_q6kp {

constexpr size_t kGroupRows = 16;
constexpr size_t kColBytes = 3360;
constexpr size_t kSubBytes = 840;

/* One t (= 4 weights per row per k) of one half: 4 decoded vectors, 4 SDOT by element per token. */
#define JXVGPU_Q6KP_T(T)                                                                           \
    {                                                                                              \
        const uint8x16_t l0 = vld1q_u8(qbase + 16 * (T));                                          \
        const uint8x16_t l1 = vld1q_u8(qbase + 16 * ((T) + 8));                                    \
        const uint8x16_t h = vld1q_u8(qbase + 256 + 16 * (T));                                     \
        const int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m0f), vandq_u8(vshlq_n_u8(h, 4), m30))); \
        const int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m0f), vandq_u8(vshlq_n_u8(h, 2), m30))); \
        const int8x16_t w2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(h, m30)));   \
        const int8x16_t w3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshrq_n_u8(vandq_u8(h, mc0), 2))); \
        for (size_t s = 0; s < S; ++s) {                                                           \
            d[s][0][(T) / 4] = vdotq_laneq_s32(d[s][0][(T) / 4], w0, xv[s][0][(T) / 4], (T) % 4);  \
            d[s][1][(T) / 4] = vdotq_laneq_s32(d[s][1][(T) / 4], w1, xv[s][1][(T) / 4], (T) % 4);  \
            d[s][2][(T) / 4] = vdotq_laneq_s32(d[s][2][(T) / 4], w2, xv[s][2][(T) / 4], (T) % 4);  \
            d[s][3][(T) / 4] = vdotq_laneq_s32(d[s][3][(T) / 4], w3, xv[s][3][(T) / 4], (T) % 4);  \
        }                                                                                          \
    }

template <size_t S>
JXVGPU_NEON_DOTPROD_FN inline void group_tile(const uint8_t* grp, const jxvgpu_act_q8_k_block_t* const* xs,
                                              size_t nsb, float* const* outs) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30), mc0 = vdupq_n_u8(0xC0);
    float32x4_t acc[4][S];
    for (size_t g = 0; g < 4; ++g)
        for (size_t s = 0; s < S; ++s) acc[g][s] = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < nsb; ++b) {
        const uint8_t* col = grp + b * kColBytes;
        int16x8_t bs0[S], bs1[S];
        float dy[S];
        for (size_t s = 0; s < S; ++s) {
            bs0[s] = vld1q_s16(xs[s][b].bsums);
            bs1[s] = vld1q_s16(xs[s][b].bsums + 8);
            dy[s] = xs[s][b].d;
        }
        for (size_t g = 0; g < 4; ++g) {
            const uint8_t* sub = col + g * kSubBytes;
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub))));
            /* 16 groups x 4 rows of int8 scales -> int16x4 per group. */
            int16x4_t sc16[16];
            for (size_t q = 0; q < 4; ++q) {
                const int8x16_t v = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 8 + 16 * q));
                const int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_high_s8(v);
                sc16[4 * q + 0] = vget_low_s16(lo);
                sc16[4 * q + 1] = vget_high_s16(lo);
                sc16[4 * q + 2] = vget_low_s16(hi);
                sc16[4 * q + 3] = vget_high_s16(hi);
            }
            int32x4_t iacc[S], corr[S];
            for (size_t s = 0; s < S; ++s) {
                iacc[s] = vdupq_n_s32(0);
                /* corr = sum_i sc_i * bsum_i (rows in lanes); subtracted x32 below. */
                corr[s] = vmull_laneq_s16(sc16[0], bs0[s], 0);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[1], bs0[s], 1);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[2], bs0[s], 2);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[3], bs0[s], 3);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[4], bs0[s], 4);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[5], bs0[s], 5);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[6], bs0[s], 6);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[7], bs0[s], 7);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[8], bs1[s], 0);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[9], bs1[s], 1);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[10], bs1[s], 2);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[11], bs1[s], 3);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[12], bs1[s], 4);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[13], bs1[s], 5);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[14], bs1[s], 6);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[15], bs1[s], 7);
            }
            for (size_t nh = 0; nh < 2; ++nh) {
                const uint8_t* qbase = sub + 72 + nh * 384;
                /* xv[s][k][h]: activations for weights 128nh + 32k + 16h .. +16. */
                int8x16_t xv[S][4][2];
                for (size_t s = 0; s < S; ++s)
                    for (size_t k = 0; k < 4; ++k)
                        for (size_t h = 0; h < 2; ++h) xv[s][k][h] = vld1q_s8(xs[s][b].qs + 128 * nh + 32 * k + 16 * h);
                int32x4_t d[S][4][2];
                for (size_t s = 0; s < S; ++s)
                    for (size_t k = 0; k < 4; ++k) { d[s][k][0] = vdupq_n_s32(0); d[s][k][1] = vdupq_n_s32(0); }
                JXVGPU_Q6KP_T(0) JXVGPU_Q6KP_T(1) JXVGPU_Q6KP_T(2) JXVGPU_Q6KP_T(3)
                JXVGPU_Q6KP_T(4) JXVGPU_Q6KP_T(5) JXVGPU_Q6KP_T(6) JXVGPU_Q6KP_T(7)
                for (size_t s = 0; s < S; ++s)
                    for (size_t k = 0; k < 4; ++k)
                        for (size_t h = 0; h < 2; ++h)
                            iacc[s] = vmlaq_s32(iacc[s], d[s][k][h], vmovl_s16(sc16[nh * 8 + 2 * k + h]));
            }
            for (size_t s = 0; s < S; ++s) {
                const int32x4_t tot = vmlsq_n_s32(iacc[s], corr[s], 32);
                acc[g][s] = vfmaq_f32(acc[g][s], vcvtq_f32_s32(tot), vmulq_n_f32(dw, dy[s]));
            }
        }
    }
    for (size_t g = 0; g < 4; ++g)
        for (size_t s = 0; s < S; ++s) vst1q_f32(outs[s] + 4 * g, acc[g][s]);
}

JXVGPU_NEON_DOTPROD_FN inline void gemm(const uint8_t* w, const jxvgpu_act_q8_k_block_t* qx, float* out,
                                        size_t seq_len, size_t out_rows, size_t nsb, size_t out_stride) noexcept {
    const size_t groups = out_rows / kGroupRows;
    /* A 1-3 token tail runs per group right after the last full 4-token tile, while that
     * group's weights are still in L1, instead of streaming every weight a second time. */
    const size_t full = seq_len / 4 * 4, rem = seq_len - full;
    const auto tile = [&](const uint8_t* grp, size_t s0, size_t sn, size_t rg) {
        const jxvgpu_act_q8_k_block_t* xs[4] = {nullptr, nullptr, nullptr, nullptr};
        float* outs[4] = {nullptr, nullptr, nullptr, nullptr};
        for (size_t s = 0; s < sn; ++s) {
            xs[s] = qx + (s0 + s) * nsb;
            outs[s] = out + (s0 + s) * out_stride + rg * kGroupRows;
        }
        switch (sn) {
            case 1: group_tile<1>(grp, xs, nsb, outs); break;
            case 2: group_tile<2>(grp, xs, nsb, outs); break;
            case 3: group_tile<3>(grp, xs, nsb, outs); break;
            default: group_tile<4>(grp, xs, nsb, outs); break;
        }
    };
    if (full == 0) {
        for (size_t rg = 0; rg < groups; ++rg) tile(w + rg * nsb * kColBytes, 0, rem, rg);
        return;
    }
    for (size_t s0 = 0; s0 < full; s0 += 4) {
        const bool fuse_tail = rem != 0 && s0 + 4 == full;
        for (size_t rg = 0; rg < groups; ++rg) {
            const uint8_t* grp = w + rg * nsb * kColBytes;
            tile(grp, s0, 4, rg);
            if (fuse_tail) tile(grp, full, rem, rg);
        }
    }
}

} // namespace jxvgpu_neon_q6kp
#endif

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matmul_q6_k_q8_k_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_k_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t superblocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
    if (out_rows % 16 != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, superblocks_per_row, 210) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (!neon_cpu_has_dotprod()) return JXVGPU_STATUS_UNSUPPORTED_ISA;
    jxvgpu_neon_q6kp::gemm(static_cast<const uint8_t*>(w_packed), qx, out, seq_len, out_rows,
                           superblocks_per_row, out_stride);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)superblocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_q8_k_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_k_block_t* qx, float* out,
    size_t out_rows, size_t superblocks_per_row) {
    return jxvgpu_kernel_matmul_q6_k_q8_k_neon_packed(w_packed, qx, out, 1, out_rows, superblocks_per_row, out_rows);
}

} // extern "C"

/* ---- Q3_K x ActQ8_K on the AArch64 packed layout (rows in lanes) ----
 * Same container size as the x86 packed Q3_K layout: 16-row groups, 1824 bytes (16 x 114) per
 * 256-weight super-block column, as four 456-byte sub-groups of 4 rows:
 *   [0..8)     the 4 rows' f16 d,
 *   [8..72)    decoded signed scales sc[i][r] (16-weight group i = 0..15, row r = 0..3),
 *   [72..328)  QS[nh][t] (nh = 0..1, t = 0..7) at 72 + 128 nh + 16 t, byte 4r + u = qs_r[32nh + 4t + u],
 *   [328..456) HM[t] at 328 + 16 t, byte 4r + u = hmask_r[4t + u].
 * Weight 128nh + 32k + 4t + u of row r is u3 - 4 with u3 = ((QS >> 2k) & 3) | (bit (4nh + k) of
 * HM) << 2 in 0..7; the -4 is applied per 16-weight group as 4 * sc * bsum. */
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
namespace jxvgpu_neon_q3kp {

constexpr size_t kGroupRows = 16;
constexpr size_t kColBytes = 1824;
constexpr size_t kSubBytes = 456;

template <int P>
inline uint8x16_t hbit_at2(uint8x16_t h) noexcept {
    if constexpr (P == 2) return h;
    else if constexpr (P < 2) return vshlq_n_u8(h, 2 - P);
    else return vshrq_n_u8(h, P - 2);
}

#define JXVGPU_Q3KP_T(T, NH)                                                                       \
    {                                                                                              \
        const uint8x16_t q = vld1q_u8(sub + 72 + 128 * (NH) + 16 * (T));                           \
        const uint8x16_t h = vld1q_u8(sub + 328 + 16 * (T));                                       \
        const int8x16_t w0 = vreinterpretq_s8_u8(vbslq_u8(m04, hbit_at2<4 * (NH) + 0>(h), vandq_u8(q, m03))); \
        const int8x16_t w1 = vreinterpretq_s8_u8(vbslq_u8(m04, hbit_at2<4 * (NH) + 1>(h), vandq_u8(vshrq_n_u8(q, 2), m03))); \
        const int8x16_t w2 = vreinterpretq_s8_u8(vbslq_u8(m04, hbit_at2<4 * (NH) + 2>(h), vandq_u8(vshrq_n_u8(q, 4), m03))); \
        const int8x16_t w3 = vreinterpretq_s8_u8(vbslq_u8(m04, hbit_at2<4 * (NH) + 3>(h), vshrq_n_u8(q, 6))); \
        for (size_t s = 0; s < S; ++s) {                                                           \
            d[s][0][(T) / 4] = vdotq_laneq_s32(d[s][0][(T) / 4], w0, xv[s][0][(T) / 4], (T) % 4);  \
            d[s][1][(T) / 4] = vdotq_laneq_s32(d[s][1][(T) / 4], w1, xv[s][1][(T) / 4], (T) % 4);  \
            d[s][2][(T) / 4] = vdotq_laneq_s32(d[s][2][(T) / 4], w2, xv[s][2][(T) / 4], (T) % 4);  \
            d[s][3][(T) / 4] = vdotq_laneq_s32(d[s][3][(T) / 4], w3, xv[s][3][(T) / 4], (T) % 4);  \
        }                                                                                          \
    }

#define JXVGPU_Q3KP_HALF(NH)                                                                       \
    {                                                                                              \
        int8x16_t xv[S][4][2];                                                                     \
        for (size_t s = 0; s < S; ++s)                                                             \
            for (size_t k = 0; k < 4; ++k)                                                         \
                for (size_t hh = 0; hh < 2; ++hh)                                                  \
                    xv[s][k][hh] = vld1q_s8(xs[s][b].qs + 128 * (NH) + 32 * k + 16 * hh);          \
        int32x4_t d[S][4][2];                                                                      \
        for (size_t s = 0; s < S; ++s)                                                             \
            for (size_t k = 0; k < 4; ++k) { d[s][k][0] = vdupq_n_s32(0); d[s][k][1] = vdupq_n_s32(0); } \
        JXVGPU_Q3KP_T(0, NH) JXVGPU_Q3KP_T(1, NH) JXVGPU_Q3KP_T(2, NH) JXVGPU_Q3KP_T(3, NH)        \
        JXVGPU_Q3KP_T(4, NH) JXVGPU_Q3KP_T(5, NH) JXVGPU_Q3KP_T(6, NH) JXVGPU_Q3KP_T(7, NH)        \
        for (size_t s = 0; s < S; ++s)                                                             \
            for (size_t k = 0; k < 4; ++k)                                                         \
                for (size_t hh = 0; hh < 2; ++hh)                                                  \
                    iacc[s] = vmlaq_s32(iacc[s], d[s][k][hh], vmovl_s16(sc16[(NH) * 8 + 2 * k + hh])); \
    }

template <size_t S>
JXVGPU_NEON_DOTPROD_FN inline void group_tile(const uint8_t* grp, const jxvgpu_act_q8_k_block_t* const* xs,
                                              size_t nsb, float* const* outs) noexcept {
    const uint8x16_t m03 = vdupq_n_u8(0x03), m04 = vdupq_n_u8(0x04);
    float32x4_t acc[4][S];
    for (size_t g = 0; g < 4; ++g)
        for (size_t s = 0; s < S; ++s) acc[g][s] = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < nsb; ++b) {
        const uint8_t* col = grp + b * kColBytes;
        int16x8_t bs0[S], bs1[S];
        float dy[S];
        for (size_t s = 0; s < S; ++s) {
            bs0[s] = vld1q_s16(xs[s][b].bsums);
            bs1[s] = vld1q_s16(xs[s][b].bsums + 8);
            dy[s] = xs[s][b].d;
        }
        for (size_t g = 0; g < 4; ++g) {
            const uint8_t* sub = col + g * kSubBytes;
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub))));
            int16x4_t sc16[16];
            for (size_t q = 0; q < 4; ++q) {
                const int8x16_t v = vld1q_s8(reinterpret_cast<const int8_t*>(sub + 8 + 16 * q));
                const int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_high_s8(v);
                sc16[4 * q + 0] = vget_low_s16(lo);
                sc16[4 * q + 1] = vget_high_s16(lo);
                sc16[4 * q + 2] = vget_low_s16(hi);
                sc16[4 * q + 3] = vget_high_s16(hi);
            }
            int32x4_t iacc[S], corr[S];
            for (size_t s = 0; s < S; ++s) {
                iacc[s] = vdupq_n_s32(0);
                corr[s] = vmull_laneq_s16(sc16[0], bs0[s], 0);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[1], bs0[s], 1);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[2], bs0[s], 2);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[3], bs0[s], 3);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[4], bs0[s], 4);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[5], bs0[s], 5);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[6], bs0[s], 6);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[7], bs0[s], 7);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[8], bs1[s], 0);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[9], bs1[s], 1);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[10], bs1[s], 2);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[11], bs1[s], 3);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[12], bs1[s], 4);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[13], bs1[s], 5);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[14], bs1[s], 6);
                corr[s] = vmlal_laneq_s16(corr[s], sc16[15], bs1[s], 7);
            }
            JXVGPU_Q3KP_HALF(0)
            JXVGPU_Q3KP_HALF(1)
            for (size_t s = 0; s < S; ++s) {
                const int32x4_t tot = vmlsq_n_s32(iacc[s], corr[s], 4);
                acc[g][s] = vfmaq_f32(acc[g][s], vcvtq_f32_s32(tot), vmulq_n_f32(dw, dy[s]));
            }
        }
    }
    for (size_t g = 0; g < 4; ++g)
        for (size_t s = 0; s < S; ++s) vst1q_f32(outs[s] + 4 * g, acc[g][s]);
}

#undef JXVGPU_Q3KP_HALF
#undef JXVGPU_Q3KP_T

JXVGPU_NEON_DOTPROD_FN inline void gemm(const uint8_t* w, const jxvgpu_act_q8_k_block_t* qx, float* out,
                                        size_t seq_len, size_t out_rows, size_t nsb, size_t out_stride) noexcept {
    const size_t groups = out_rows / kGroupRows;
    const size_t full = seq_len / 4 * 4, rem = seq_len - full;
    const auto tile = [&](const uint8_t* grp, size_t s0, size_t sn, size_t rg) {
        const jxvgpu_act_q8_k_block_t* xs[4] = {nullptr, nullptr, nullptr, nullptr};
        float* outs[4] = {nullptr, nullptr, nullptr, nullptr};
        for (size_t s = 0; s < sn; ++s) {
            xs[s] = qx + (s0 + s) * nsb;
            outs[s] = out + (s0 + s) * out_stride + rg * kGroupRows;
        }
        switch (sn) {
            case 1: group_tile<1>(grp, xs, nsb, outs); break;
            case 2: group_tile<2>(grp, xs, nsb, outs); break;
            case 3: group_tile<3>(grp, xs, nsb, outs); break;
            default: group_tile<4>(grp, xs, nsb, outs); break;
        }
    };
    if (full == 0) {
        for (size_t rg = 0; rg < groups; ++rg) tile(w + rg * nsb * kColBytes, 0, rem, rg);
        return;
    }
    for (size_t s0 = 0; s0 < full; s0 += 4) {
        const bool fuse_tail = rem != 0 && s0 + 4 == full;
        for (size_t rg = 0; rg < groups; ++rg) {
            const uint8_t* grp = w + rg * nsb * kColBytes;
            tile(grp, s0, 4, rg);
            if (fuse_tail) tile(grp, full, rem, rg);
        }
    }
}

} // namespace jxvgpu_neon_q3kp
#endif

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matmul_q3_k_q8_k_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_k_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t superblocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
    if (out_rows % 16 != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, superblocks_per_row, 114) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (!neon_cpu_has_dotprod()) return JXVGPU_STATUS_UNSUPPORTED_ISA;
    jxvgpu_neon_q3kp::gemm(static_cast<const uint8_t*>(w_packed), qx, out, seq_len, out_rows,
                           superblocks_per_row, out_stride);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)superblocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q3_k_q8_k_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_k_block_t* qx, float* out,
    size_t out_rows, size_t superblocks_per_row) {
    return jxvgpu_kernel_matmul_q3_k_q8_k_neon_packed(w_packed, qx, out, 1, out_rows, superblocks_per_row, out_rows);
}

} // extern "C"

/* ---- Q8_0 x ActQ8_0 on the AArch64 packed layout (4-row x 8-byte interleave) ----
 * Same container as the x86 packed Q8_0 layout: 16-row groups, 544 bytes per 32-weight block
 * column, as four 136-byte sub-groups of 4 rows r0..r3: [0..8) the 4 rows' f16 scales, then
 * eight 16-byte 2-row x 8-weight operands W[2k+h] = {qs_ra[8k..8k+8], qs_rb[8k..8k+8]} with
 * (ra, rb) = (r0, r1) for h = 0 and (r2, r3) for h = 1. */
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
namespace jxvgpu_neon_q80p {

constexpr size_t kGroupRows = 16;
constexpr size_t kColBytes = 544;
constexpr size_t kSubBytes = 136;

inline int8x16_t dup_lo64(int8x16_t v) noexcept {
    return vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(v), 0));
}
inline int8x16_t dup_hi64(int8x16_t v) noexcept {
    return vreinterpretq_s8_s64(vdupq_laneq_s64(vreinterpretq_s64_s8(v), 1));
}

/* GEMV: one token against one 16-row group. */
JXVGPU_NEON_DOTPROD_FN inline void group_gemv(const uint8_t* grp, const jxvgpu_act_q8_0_block_t* x, size_t bpr,
                                              float* out) noexcept {
    float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t* col = grp + b * kColBytes;
        const int8x16_t xl = vld1q_s8(x[b].qs), xh = vld1q_s8(x[b].qs + 16);
        const int8x16_t x00 = dup_lo64(xl), x08 = dup_hi64(xl), x16 = dup_lo64(xh), x24 = dup_hi64(xh);
        const float dx = x[b].d;
        for (size_t g = 0; g < 4; ++g) {
            const uint8_t* sub = col + g * kSubBytes;
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub))));
            const int8_t* wq = reinterpret_cast<const int8_t*>(sub + 8);
            int32x4_t a01 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wq), x00);
            int32x4_t a23 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wq + 16), x00);
            a01 = vdotq_s32(a01, vld1q_s8(wq + 32), x08);
            a23 = vdotq_s32(a23, vld1q_s8(wq + 48), x08);
            a01 = vdotq_s32(a01, vld1q_s8(wq + 64), x16);
            a23 = vdotq_s32(a23, vld1q_s8(wq + 80), x16);
            a01 = vdotq_s32(a01, vld1q_s8(wq + 96), x24);
            a23 = vdotq_s32(a23, vld1q_s8(wq + 112), x24);
            acc[g] = vfmaq_f32(acc[g], vcvtq_f32_s32(vpaddq_s32(a01, a23)), vmulq_n_f32(dw, dx));
        }
    }
    for (size_t g = 0; g < 4; ++g) vst1q_f32(out + 4 * g, acc[g]);
}

JXVGPU_NEON_DOTPROD_FN inline void gemv_tokens(const uint8_t* w, const jxvgpu_act_q8_0_block_t* qx, float* out,
                                               size_t seq_len, size_t groups, size_t bpr, size_t out_stride) noexcept {
    for (size_t s = 0; s < seq_len; ++s)
        for (size_t rg = 0; rg < groups; ++rg)
            group_gemv(w + rg * bpr * kColBytes, qx + s * bpr, bpr, out + s * out_stride + rg * kGroupRows);
}

#if JXVGPU_NEON_HAS_I8MM_VARIANT
/* Activations of 4 tokens for one 32-weight block, as SMMLA B operands:
 * b[pair][c] = {x_s(2pair)[8c..8c+8], x_s(2pair+1)[8c..8c+8]}, c = 0..3 (k0, k8, k16, k24). */
struct ActPairs4 {
    int8x16_t b[2][4];
    float32x4_t dx[2]; /* {dx(2p), dx(2p+1), dx(2p), dx(2p+1)} */
};

JXVGPU_NEON_I8MM_FN inline void pack_pairs4(const jxvgpu_act_q8_0_block_t* const* xs, size_t bpr,
                                            ActPairs4* dst) noexcept {
    for (size_t b = 0; b < bpr; ++b) {
        for (size_t p = 0; p < 2; ++p) {
            const jxvgpu_act_q8_0_block_t& a0 = xs[2 * p][b];
            const jxvgpu_act_q8_0_block_t& a1 = xs[2 * p + 1][b];
            const int64x2_t l0 = vreinterpretq_s64_s8(vld1q_s8(a0.qs)), h0 = vreinterpretq_s64_s8(vld1q_s8(a0.qs + 16));
            const int64x2_t l1 = vreinterpretq_s64_s8(vld1q_s8(a1.qs)), h1 = vreinterpretq_s64_s8(vld1q_s8(a1.qs + 16));
            dst[b].b[p][0] = vreinterpretq_s8_s64(vzip1q_s64(l0, l1));
            dst[b].b[p][1] = vreinterpretq_s8_s64(vzip2q_s64(l0, l1));
            dst[b].b[p][2] = vreinterpretq_s8_s64(vzip1q_s64(h0, h1));
            dst[b].b[p][3] = vreinterpretq_s8_s64(vzip2q_s64(h0, h1));
            const float d4[4] = {a0.d, a1.d, a0.d, a1.d};
            dst[b].dx[p] = vld1q_f32(d4);
        }
    }
}

/* 4 tokens against one 16-row group with SMMLA: tiles {r_a s0, r_a s1, r_b s0, r_b s1}. */
JXVGPU_NEON_I8MM_FN inline void group_gemm4(const uint8_t* grp, const ActPairs4* xa, size_t bpr,
                                            float* const* outs) noexcept {
    /* acc[g][rp][p]: sub-group g, row pair rp (rows 4g+2rp, 4g+2rp+1), token pair p. */
    float32x4_t acc[4][2][2];
    for (size_t g = 0; g < 4; ++g)
        for (size_t rp = 0; rp < 2; ++rp)
            for (size_t p = 0; p < 2; ++p) acc[g][rp][p] = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < bpr; ++b) {
        const uint8_t* col = grp + b * kColBytes;
        const ActPairs4& a = xa[b];
        for (size_t g = 0; g < 4; ++g) {
            const uint8_t* sub = col + g * kSubBytes;
            const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(sub))));
            const float32x4_t dw01 = vzip1q_f32(dw, dw); /* {d0, d0, d1, d1} */
            const float32x4_t dw23 = vzip2q_f32(dw, dw); /* {d2, d2, d3, d3} */
            const int8_t* wq = reinterpret_cast<const int8_t*>(sub + 8);
            const int8x16_t r01k0 = vld1q_s8(wq), r23k0 = vld1q_s8(wq + 16);
            const int8x16_t r01k8 = vld1q_s8(wq + 32), r23k8 = vld1q_s8(wq + 48);
            const int8x16_t r01k16 = vld1q_s8(wq + 64), r23k16 = vld1q_s8(wq + 80);
            const int8x16_t r01k24 = vld1q_s8(wq + 96), r23k24 = vld1q_s8(wq + 112);
            for (size_t p = 0; p < 2; ++p) {
                int32x4_t t01 = vmmlaq_s32(vdupq_n_s32(0), r01k0, a.b[p][0]);
                int32x4_t t23 = vmmlaq_s32(vdupq_n_s32(0), r23k0, a.b[p][0]);
                t01 = vmmlaq_s32(t01, r01k8, a.b[p][1]);
                t23 = vmmlaq_s32(t23, r23k8, a.b[p][1]);
                t01 = vmmlaq_s32(t01, r01k16, a.b[p][2]);
                t23 = vmmlaq_s32(t23, r23k16, a.b[p][2]);
                t01 = vmmlaq_s32(t01, r01k24, a.b[p][3]);
                t23 = vmmlaq_s32(t23, r23k24, a.b[p][3]);
                acc[g][0][p] = vfmaq_f32(acc[g][0][p], vcvtq_f32_s32(t01), vmulq_f32(dw01, a.dx[p]));
                acc[g][1][p] = vfmaq_f32(acc[g][1][p], vcvtq_f32_s32(t23), vmulq_f32(dw23, a.dx[p]));
            }
        }
    }
    for (size_t g = 0; g < 4; ++g)
        for (size_t rp = 0; rp < 2; ++rp)
            for (size_t p = 0; p < 2; ++p) {
                float v[4];
                vst1q_f32(v, acc[g][rp][p]);
                const size_t r = 4 * g + 2 * rp;
                outs[2 * p][r] = v[0];
                outs[2 * p + 1][r] = v[1];
                outs[2 * p][r + 1] = v[2];
                outs[2 * p + 1][r + 1] = v[3];
            }
}

JXVGPU_NEON_I8MM_FN inline void gemm_i8mm(const uint8_t* w, const jxvgpu_act_q8_0_block_t* qx, float* out,
                                          size_t seq_len, size_t groups, size_t bpr, size_t out_stride,
                                          ActPairs4* packed) noexcept {
    const size_t full = seq_len / 4 * 4;
    const size_t rem = seq_len - full;
    for (size_t s0 = 0; s0 < full; s0 += 4) {
        const jxvgpu_act_q8_0_block_t* xs[4];
        for (size_t s = 0; s < 4; ++s) xs[s] = qx + (s0 + s) * bpr;
        pack_pairs4(xs, bpr, packed);
        /* The 1-3 leftover tokens ride along with the last 4-token tile, group by group, so
         * their SDOT pass reads weights the i8mm tile just pulled into L1. */
        const bool fuse_tail = rem != 0 && s0 + 4 == full;
        for (size_t rg = 0; rg < groups; ++rg) {
            float* outs[4];
            for (size_t s = 0; s < 4; ++s) outs[s] = out + (s0 + s) * out_stride + rg * kGroupRows;
            const uint8_t* grp = w + rg * bpr * kColBytes;
            group_gemm4(grp, packed, bpr, outs);
            if (fuse_tail)
                gemv_tokens(grp, qx + full * bpr, out + full * out_stride + rg * kGroupRows, rem, 1, bpr, out_stride);
        }
    }
    if (full == 0) gemv_tokens(w, qx, out, seq_len, groups, bpr, out_stride);
}
#endif

} // namespace jxvgpu_neon_q80p
#endif

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_q8_0_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t blocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
    if (out_rows % 16 != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, blocks_per_row, 34) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (blocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (!neon_cpu_has_dotprod()) return JXVGPU_STATUS_UNSUPPORTED_ISA;
    const auto* w = static_cast<const uint8_t*>(w_packed);
    const size_t groups = out_rows / 16;
#if JXVGPU_NEON_HAS_I8MM_VARIANT
    if (seq_len >= 4 && neon_cpu_has_i8mm()) {
        auto* packed = static_cast<jxvgpu_neon_q80p::ActPairs4*>(
            std::aligned_alloc(16, blocks_per_row * sizeof(jxvgpu_neon_q80p::ActPairs4)));
        if (packed != nullptr) {
            jxvgpu_neon_q80p::gemm_i8mm(w, qx, out, seq_len, groups, blocks_per_row, out_stride, packed);
            std::free(packed);
            return JXVGPU_STATUS_OK;
        }
    }
#endif
    jxvgpu_neon_q80p::gemv_tokens(w, qx, out, seq_len, groups, blocks_per_row, out_stride);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)blocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_q8_0_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_0_block_t* qx, float* out,
    size_t out_rows, size_t blocks_per_row) {
    return jxvgpu_kernel_matmul_q8_0_q8_0_neon_packed(w_packed, qx, out, 1, out_rows, blocks_per_row, out_rows);
}

} // extern "C"

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matmul_q5_k_q8_k_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_k_block_t* qx, float* out,
    size_t seq_len, size_t out_rows, size_t superblocks_per_row, size_t out_stride) {
#if JXVGPU_HAS_ARM_NEON_TU && JXVGPU_NEON_HAS_DOTPROD_VARIANT
    if (out_rows % 16 != 0 || out_stride < out_rows) return JXVGPU_STATUS_INVALID_ARG;
    if (jxvgpu_abi::mul3_overflows(out_rows, superblocks_per_row, 180) ||
        jxvgpu_abi::mul3_overflows(seq_len, out_stride, sizeof(float))) {
        return JXVGPU_STATUS_OVERFLOW;
    }
    if (seq_len == 0 || out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_packed == nullptr || (superblocks_per_row > 0 && qx == nullptr) || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (!neon_cpu_has_dotprod()) return JXVGPU_STATUS_UNSUPPORTED_ISA;
    jxvgpu_neon_q4kp::gemm<true>(static_cast<const uint8_t*>(w_packed), qx, out, seq_len, out_rows,
                                 superblocks_per_row, out_stride);
    return JXVGPU_STATUS_OK;
#else
    (void)w_packed; (void)qx; (void)out; (void)seq_len; (void)out_rows; (void)superblocks_per_row; (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q5_k_q8_k_neon_packed(
    const void* w_packed, const jxvgpu_act_q8_k_block_t* qx, float* out,
    size_t out_rows, size_t superblocks_per_row) {
    return jxvgpu_kernel_matmul_q5_k_q8_k_neon_packed(w_packed, qx, out, 1, out_rows, superblocks_per_row, out_rows);
}

} // extern "C"
