#include "ls_kernels.h"

/* ============================================================================
 * GGML Quantized Block Structures (Packed Exact Binary Layout)
 * ============================================================================ */

#pragma pack(push, 1)

typedef struct {
    uint16_t d;
    uint8_t  qs[16];
} block_q4_0_t;

typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t  qs[16];
} block_q4_1_t;

typedef struct {
    uint16_t d;
    uint8_t  qh[4];
    uint8_t  qs[16];
} block_q5_0_t;

typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
} block_q5_1_t;

typedef struct {
    uint16_t d;
    int8_t   qs[32];
} block_q8_0_t;

typedef struct {
    uint8_t  scales[16];
    uint8_t  qs[64];
    uint16_t d;
    uint16_t dmin;
} block_q2_K_t;

typedef struct {
    uint8_t  hmask[32];
    uint8_t  qs[64];
    uint8_t  scales[12];
    uint16_t d;
} block_q3_K_t;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
} block_q4_K_t;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
} block_q5_K_t;

typedef struct {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} block_q6_K_t;

typedef struct {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
} block_q8_K_t;

typedef struct {
    uint16_t d;
    uint8_t  qs[16];
} block_iq4_nl_t;

typedef struct {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
} block_iq4_xs_t;

#pragma pack(pop)

/* Runtime activation block for Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 (aligned) */
typedef struct {
    float   d;
    int32_t s;      /* sum of qs[0..31] for ultra-fast offset compensation */
    int8_t  qs[32];
} block_q8_act_t;

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

LS_INLINE void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j]     >> 6) << 4));
    }
}

/* ============================================================================
 * Quantization Scratch Buffer
 * ============================================================================ */

void ls_quant_buf_init(ls_quant_buf_t *qb) {
    qb->buf = NULL;
    qb->cap = 0;
}

void ls_quant_buf_free(ls_quant_buf_t *qb) {
    ls_aligned_free(qb->buf);
    qb->buf = NULL;
    qb->cap = 0;
}

static void *ls_quant_buf_ensure(ls_quant_buf_t *qb, size_t need) {
    if (qb->cap < need) {
        ls_aligned_free(qb->buf);
        size_t alloc_sz = (need + 63) & ~(size_t)63;
        qb->buf = ls_aligned_alloc(64, alloc_sz);
        qb->cap = alloc_sz;
    }
    return qb->buf;
}

/* ============================================================================
 * Row Dequantization (All Major GGML Quantization Types -> FP32)
 * ============================================================================ */

static void dequant_row_q4_0(const block_q4_0_t *x, float *y, int k) {
    const int nb = k / 32;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        for (int j = 0; j < 16; j++) {
            const int x0 = (x[i].qs[j] & 0x0F) - 8;
            const int x1 = (x[i].qs[j] >> 4)   - 8;
            y[i * 32 + j +  0] = x0 * d;
            y[i * 32 + j + 16] = x1 * d;
        }
    }
}

static void dequant_row_q4_1(const block_q4_1_t *x, float *y, int k) {
    const int nb = k / 32;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        const float m = ls_fp16_to_fp32(x[i].m);
        for (int j = 0; j < 16; j++) {
            const int x0 = x[i].qs[j] & 0x0F;
            const int x1 = x[i].qs[j] >> 4;
            y[i * 32 + j +  0] = x0 * d + m;
            y[i * 32 + j + 16] = x1 * d + m;
        }
    }
}

static void dequant_row_q5_0(const block_q5_0_t *x, float *y, int k) {
    const int nb = k / 32;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        uint32_t qh;
        memcpy(&qh, x[i].qh, sizeof(qh));
        for (int j = 0; j < 16; j++) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12)))      & 0x10;
            const int32_t x0 = ((x[i].qs[j] & 0x0F) | xh_0) - 16;
            const int32_t x1 = ((x[i].qs[j] >> 4)   | xh_1) - 16;
            y[i * 32 + j +  0] = x0 * d;
            y[i * 32 + j + 16] = x1 * d;
        }
    }
}

static void dequant_row_q5_1(const block_q5_1_t *x, float *y, int k) {
    const int nb = k / 32;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        const float m = ls_fp16_to_fp32(x[i].m);
        uint32_t qh;
        memcpy(&qh, x[i].qh, sizeof(qh));
        for (int j = 0; j < 16; j++) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12)))      & 0x10;
            const int32_t x0 = (x[i].qs[j] & 0x0F) | xh_0;
            const int32_t x1 = (x[i].qs[j] >> 4)   | xh_1;
            y[i * 32 + j +  0] = x0 * d + m;
            y[i * 32 + j + 16] = x1 * d + m;
        }
    }
}

static void dequant_row_q8_0(const block_q8_0_t *x, float *y, int k) {
    const int nb = k / 32;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        for (int j = 0; j < 32; j++) {
            y[i * 32 + j] = x[i].qs[j] * d;
        }
    }
}

static void dequant_row_q2_K(const block_q2_K_t *x, float *y, int k) {
    const int nb = k / 256;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        const float min = ls_fp16_to_fp32(x[i].dmin);
        const uint8_t *q = x[i].qs;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc = x[i].scales[is++];
                float dl = d * (sc & 0xF);
                float ml = min * (sc >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;
                sc = x[i].scales[is++];
                dl = d * (sc & 0xF);
                ml = min * (sc >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}

static void dequant_row_q3_K(const block_q3_K_t *x, float *y, int k) {
    const int nb = k / 256;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    for (int i = 0; i < nb; i++) {
        const float d_all = ls_fp16_to_fp32(x[i].d);
        const uint8_t *q = x[i].qs;
        const uint8_t *hm = x[i].hmask;
        uint32_t aux[4];
        memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t *scales = (const int8_t *)aux;

        uint8_t m = 1;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    *y++ = dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                }
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

static void dequant_row_q4_K(const block_q4_K_t *x, float *y, int k) {
    const int nb = k / 256;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        const float min = ls_fp16_to_fp32(x[i].dmin);
        const uint8_t *q = x[i].qs;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4)   - m2;
            q += 32;
            is += 2;
        }
    }
}

static void dequant_row_q5_K(const block_q5_K_t *x, float *y, int k) {
    const int nb = k / 256;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        const float min = ls_fp16_to_fp32(x[i].dmin);
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; l++) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static void dequant_row_q6_K(const block_q6_K_t *x, float *y, int k) {
    const int nb = k / 256;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static void dequant_row_q8_K(const block_q8_K_t *x, float *y, int k) {
    const int nb = k / 256;
    for (int i = 0; i < nb; i++) {
        for (int j = 0; j < 256; j++) y[i * 256 + j] = x[i].d * x[i].qs[j];
    }
}

static void dequant_row_iq4_nl(const block_iq4_nl_t *x, float *y, int k) {
    const int nb = k / 32;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        for (int j = 0; j < 16; j++) {
            y[i * 32 + j +  0] = d * kvalues_iq4nl[x[i].qs[j] & 0xF];
            y[i * 32 + j + 16] = d * kvalues_iq4nl[x[i].qs[j] >> 4];
        }
    }
}

static void dequant_row_iq4_xs(const block_iq4_xs_t *x, float *y, int k) {
    const int nb = k / 256;
    for (int i = 0; i < nb; i++) {
        const float d = ls_fp16_to_fp32(x[i].d);
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                     (((x[i].scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (ls - 32);
            const uint8_t *q = x[i].qs + ib * 16;
            for (int j = 0; j < 16; j++) {
                y[ib * 32 + j +  0] = dl * kvalues_iq4nl[q[j] & 0xF];
                y[ib * 32 + j + 16] = dl * kvalues_iq4nl[q[j] >> 4];
            }
        }
        y += 256;
    }
}

void ls_dequant_row(const gguf_tensor_t *t, uint64_t row_idx, float *dst) {
    const int k = (int)t->ne[0];
    const size_t rsz = ggml_row_size(t->type, t->ne[0]);
    const uint8_t *row = (const uint8_t *)t->data + row_idx * rsz;

    switch (t->type) {
        case GGML_TYPE_F32:
            memcpy(dst, row, (size_t)k * sizeof(float));
            break;
        case GGML_TYPE_F16:
            ls_fp16_to_fp32_vec(dst, (const uint16_t *)row, k);
            break;
        case GGML_TYPE_BF16: {
            const uint16_t *src = (const uint16_t *)row;
            for (int i = 0; i < k; i++) dst[i] = ls_bf16_to_fp32(src[i]);
            break;
        }
        case GGML_TYPE_Q4_0:   dequant_row_q4_0((const block_q4_0_t *)row, dst, k); break;
        case GGML_TYPE_Q4_1:   dequant_row_q4_1((const block_q4_1_t *)row, dst, k); break;
        case GGML_TYPE_Q5_0:   dequant_row_q5_0((const block_q5_0_t *)row, dst, k); break;
        case GGML_TYPE_Q5_1:   dequant_row_q5_1((const block_q5_1_t *)row, dst, k); break;
        case GGML_TYPE_Q8_0:   dequant_row_q8_0((const block_q8_0_t *)row, dst, k); break;
        case GGML_TYPE_Q2_K:   dequant_row_q2_K((const block_q2_K_t *)row, dst, k); break;
        case GGML_TYPE_Q3_K:   dequant_row_q3_K((const block_q3_K_t *)row, dst, k); break;
        case GGML_TYPE_Q4_K:   dequant_row_q4_K((const block_q4_K_t *)row, dst, k); break;
        case GGML_TYPE_Q5_K:   dequant_row_q5_K((const block_q5_K_t *)row, dst, k); break;
        case GGML_TYPE_Q6_K:   dequant_row_q6_K((const block_q6_K_t *)row, dst, k); break;
        case GGML_TYPE_Q8_K:   dequant_row_q8_K((const block_q8_K_t *)row, dst, k); break;
        case GGML_TYPE_IQ4_NL: dequant_row_iq4_nl((const block_iq4_nl_t *)row, dst, k); break;
        case GGML_TYPE_IQ4_XS: dequant_row_iq4_xs((const block_iq4_xs_t *)row, dst, k); break;
        default:
            memset(dst, 0, (size_t)k * sizeof(float));
            break;
    }
}

void ls_dequant_tensor(const gguf_tensor_t *t, float *dst, size_t n_elems) {
    uint64_t ne0 = t->ne[0];
    uint64_t n_rows = (n_elems + ne0 - 1) / ne0;
    for (uint64_t r = 0; r < n_rows; r++) {
        ls_dequant_row(t, r, dst + r * ne0);
    }
}

/* ============================================================================
 * Fast On-The-Fly Activation Quantization (FP32 -> Q8_act / Q8_K)
 * ============================================================================ */

static void quantize_q8_act(const float * LS_RESTRICT x, block_q8_act_t * LS_RESTRICT y, int K) {
    const int nb = K / 32;
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * 32;
        float amax = 0.0f;
#if LS_HAS_AVX2
        __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 v0 = _mm256_and_ps(_mm256_loadu_ps(xb +  0), vabs_mask);
        __m256 v1 = _mm256_and_ps(_mm256_loadu_ps(xb +  8), vabs_mask);
        __m256 v2 = _mm256_and_ps(_mm256_loadu_ps(xb + 16), vabs_mask);
        __m256 v3 = _mm256_and_ps(_mm256_loadu_ps(xb + 24), vabs_mask);
        __m256 vmax = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m4 = _mm_max_ps(lo, hi);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        amax = _mm_cvtss_f32(m4);
#else
        for (int j = 0; j < 32; j++) {
            float v = fabsf(xb[j]);
            if (v > amax) amax = v;
        }
#endif
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[i].d = d;
        int32_t sum = 0;
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = (int8_t)v;
            sum += v;
        }
        y[i].s = sum;
    }
}

static void quantize_q8_K(const float * LS_RESTRICT x, block_q8_K_t * LS_RESTRICT y, int K) {
    const int nb = K / 256;
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * 256;
        float max_v = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < 256; j++) {
            float ax = fabsf(xb[j]);
            if (ax > amax) { amax = ax; max_v = xb[j]; }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, 256);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / max_v;
        for (int j = 0; j < 256; j++) {
            int v = (int)lrintf(iscale * xb[j]);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = (int8_t)v;
        }
        for (int j = 0; j < 16; j++) {
            int sum = 0;
            for (int l = 0; l < 16; l++) sum += y[i].qs[j * 16 + l];
            y[i].bsums[j] = (int16_t)sum;
        }
        y[i].d = 1.0f / iscale;
    }
}

static int quant_input_kind(ggml_type_t t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return 1; /* block_q8_act_t */
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_K:
            return 2; /* block_q8_K_t */
        default:
            return 0; /* FP32 direct */
    }
}

static size_t quant_input_bytes(ggml_type_t t, int K) {
    int kind = quant_input_kind(t);
    if (kind == 1) return (size_t)(K / 32) * sizeof(block_q8_act_t);
    if (kind == 2) return (size_t)(K / 256) * sizeof(block_q8_K_t);
    return 0;
}

void ls_quantize_input(ggml_type_t w_type, const float *x, int K, ls_quant_buf_t *qb) {
    int kind = quant_input_kind(w_type);
    if (kind == 0) return;
    size_t need = quant_input_bytes(w_type, K);
    void *dst = ls_quant_buf_ensure(qb, need);
    if (kind == 1) quantize_q8_act(x, (block_q8_act_t *)dst, K);
    else           quantize_q8_K(x, (block_q8_K_t *)dst, K);
}

/* ============================================================================
 * Hand-Tuned AVX2 + FMA + F16C Fused Vector Dot Product Kernels
 * ============================================================================ */

#if LS_HAS_AVX2
LS_INLINE float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    __m128 sums = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

LS_INLINE int32_t hsum256_epi32(__m256i v) {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

LS_INLINE __m256i mul_sum_us8_pairs(__m256i u8, __m256i i8) {
    const __m256i prod = _mm256_maddubs_epi16(u8, i8);
    return _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
}
#endif

static float vec_dot_f32(const float * LS_RESTRICT w, const float * LS_RESTRICT x, int K) {
#if LS_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 31 < K; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i +  0), _mm256_loadu_ps(x + i +  0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i +  8), _mm256_loadu_ps(x + i +  8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16), _mm256_loadu_ps(x + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24), _mm256_loadu_ps(x + i + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 7 < K; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; i < K; i++) sum += w[i] * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < K; i++) sum += w[i] * x[i];
    return sum;
#endif
}

static float vec_dot_f16(const uint16_t * LS_RESTRICT w, const float * LS_RESTRICT x, int K) {
#if LS_HAS_AVX2 && LS_HAS_F16C
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < K; i += 16) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 0)));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 7 < K; i += 8) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; i < K; i++) sum += ls_fp16_to_fp32(w[i]) * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < K; i++) sum += ls_fp16_to_fp32(w[i]) * x[i];
    return sum;
#endif
}

static float vec_dot_bf16(const uint16_t * LS_RESTRICT w, const float * LS_RESTRICT x, int K) {
#if LS_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < K; i += 16) {
        __m256i wi0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i + 0))), 16);
        __m256i wi1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i + 8))), 16);
        acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(wi0), _mm256_loadu_ps(x + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(wi1), _mm256_loadu_ps(x + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    float sum = hsum256_ps(acc0);
    for (; i < K; i++) sum += ls_bf16_to_fp32(w[i]) * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < K; i++) sum += ls_bf16_to_fp32(w[i]) * x[i];
    return sum;
#endif
}

static float vec_dot_q8_0(const block_q8_0_t * LS_RESTRICT w, const block_q8_act_t * LS_RESTRICT x, int K) {
    const int nb = K / 32;
#if LS_HAS_AVX2
    __m256 acc = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (int i = 0; i < nb; i++) {
        __m256 d = _mm256_set1_ps(ls_fp16_to_fp32(w[i].d) * x[i].d);
        __m256i qw = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i qx = _mm256_loadu_si256((const __m256i *)x[i].qs);
        /* |qx| in [0..127], sign-flipped qw -> exact signed*signed dot with maddubs */
        __m256i ax = _mm256_sign_epi8(qx, qx);
        __m256i sw = _mm256_sign_epi8(qw, qx);
        __m256i p16 = _mm256_maddubs_epi16(ax, sw);
        __m256i p32 = _mm256_madd_epi16(p16, ones);
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p32), acc);
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        int32_t s = 0;
        for (int j = 0; j < 32; j++) s += (int32_t)w[i].qs[j] * (int32_t)x[i].qs[j];
        sum += ls_fp16_to_fp32(w[i].d) * x[i].d * (float)s;
    }
    return sum;
#endif
}

static float vec_dot_q4_0(const block_q4_0_t * LS_RESTRICT w, const block_q8_act_t * LS_RESTRICT x, int K) {
    const int nb = K / 32;
#if LS_HAS_AVX2
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        __m128i raw = _mm_loadu_si128((const __m128i *)w[i].qs);
        /* Pack low nibbles in lower 128, high nibbles in upper 128 (matches Q4_0 split layout!) */
        __m256i q4 = _mm256_and_si256(
            _mm256_set_m128i(_mm_srli_epi16(raw, 4), raw),
            lowMask);
        __m256i qx = _mm256_loadu_si256((const __m256i *)x[i].qs);
        __m256i p16 = _mm256_maddubs_epi16(q4, qx);
        __m256i p32 = _mm256_madd_epi16(p16, ones);
        int32_t dot = hsum256_epi32(p32) - 8 * x[i].s;
        sumf += ls_fp16_to_fp32(w[i].d) * x[i].d * (float)dot;
    }
    return sumf;
#else
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            s += (int32_t)(w[i].qs[j] & 0x0F) * (int32_t)x[i].qs[j];
            s += (int32_t)(w[i].qs[j] >> 4)   * (int32_t)x[i].qs[j + 16];
        }
        sum += ls_fp16_to_fp32(w[i].d) * x[i].d * (float)(s - 8 * x[i].s);
    }
    return sum;
#endif
}

static float vec_dot_q4_1(const block_q4_1_t * LS_RESTRICT w, const block_q8_act_t * LS_RESTRICT x, int K) {
    const int nb = K / 32;
#if LS_HAS_AVX2
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        __m128i raw = _mm_loadu_si128((const __m128i *)w[i].qs);
        __m256i q4 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowMask);
        __m256i qx = _mm256_loadu_si256((const __m256i *)x[i].qs);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, qx), ones);
        int32_t dot = hsum256_epi32(p32);
        sumf += ls_fp16_to_fp32(w[i].d) * x[i].d * (float)dot + ls_fp16_to_fp32(w[i].m) * x[i].d * (float)x[i].s;
    }
    return sumf;
#else
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            s += (int32_t)(w[i].qs[j] & 0x0F) * (int32_t)x[i].qs[j];
            s += (int32_t)(w[i].qs[j] >> 4)   * (int32_t)x[i].qs[j + 16];
        }
        sum += ls_fp16_to_fp32(w[i].d) * x[i].d * (float)s + ls_fp16_to_fp32(w[i].m) * x[i].d * (float)x[i].s;
    }
    return sum;
#endif
}

static float vec_dot_q5_0(const block_q5_0_t * LS_RESTRICT w, const block_q8_act_t * LS_RESTRICT x, int K) {
    const int nb = K / 32;
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        uint32_t qh;
        memcpy(&qh, w[i].qh, 4);
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            const int xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const int xh_1 = ((qh >> (j + 12)))      & 0x10;
            s += ((w[i].qs[j] & 0x0F) | xh_0) * (int32_t)x[i].qs[j];
            s += ((w[i].qs[j] >> 4)   | xh_1) * (int32_t)x[i].qs[j + 16];
        }
        sum += ls_fp16_to_fp32(w[i].d) * x[i].d * (float)(s - 16 * x[i].s);
    }
    return sum;
}

static float vec_dot_q5_1(const block_q5_1_t * LS_RESTRICT w, const block_q8_act_t * LS_RESTRICT x, int K) {
    const int nb = K / 32;
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        uint32_t qh;
        memcpy(&qh, w[i].qh, 4);
        int32_t s = 0;
        for (int j = 0; j < 16; j++) {
            const int xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const int xh_1 = ((qh >> (j + 12)))      & 0x10;
            s += ((w[i].qs[j] & 0x0F) | xh_0) * (int32_t)x[i].qs[j];
            s += ((w[i].qs[j] >> 4)   | xh_1) * (int32_t)x[i].qs[j + 16];
        }
        sum += ls_fp16_to_fp32(w[i].d) * x[i].d * (float)s + ls_fp16_to_fp32(w[i].m) * x[i].d * (float)x[i].s;
    }
    return sum;
}

static float vec_dot_q4_K(const block_q4_K_t * LS_RESTRICT w, const block_q8_K_t * LS_RESTRICT x, int K) {
    const int nb = K / 256;
#if LS_HAS_AVX2
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    __m256 acc_f = _mm256_setzero_ps();
    float sum_min_f = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = x[i].d * ls_fp16_to_fp32(w[i].d);
        const float dmin = x[i].d * ls_fp16_to_fp32(w[i].dmin);
        const uint8_t *q4 = w[i].qs;
        const int8_t  *q8 = x[i].qs;

        int32_t sum_min = 0;
        __m256i blk_acc = _mm256_setzero_si256();
        int is = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, w[i].scales, &sc0, &m0);
            get_scale_min_k4(is + 1, w[i].scales, &sc1, &m1);
            sum_min += (int32_t)m0 * (x[i].bsums[2 * is + 0] + x[i].bsums[2 * is + 1]);
            sum_min += (int32_t)m1 * (x[i].bsums[2 * is + 2] + x[i].bsums[2 * is + 3]);

            __m256i qbytes = _mm256_loadu_si256((const __m256i *)q4);
            __m256i q4_lo = _mm256_and_si256(qbytes, lowMask);
            __m256i q4_hi = _mm256_and_si256(_mm256_srli_epi16(qbytes, 4), lowMask);

            __m256i p0 = _mm256_maddubs_epi16(q4_lo, _mm256_loadu_si256((const __m256i *)(q8 + 0)));
            __m256i p1 = _mm256_maddubs_epi16(q4_hi, _mm256_loadu_si256((const __m256i *)(q8 + 32)));

            blk_acc = _mm256_add_epi32(blk_acc, _mm256_madd_epi16(p0, _mm256_set1_epi16((int16_t)sc0)));
            blk_acc = _mm256_add_epi32(blk_acc, _mm256_madd_epi16(p1, _mm256_set1_epi16((int16_t)sc1)));

            q4 += 32;
            q8 += 64;
            is += 2;
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(blk_acc), acc_f);
        sum_min_f += dmin * (float)sum_min;
    }
    return hsum256_ps(acc_f) - sum_min_f;
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = x[i].d * ls_fp16_to_fp32(w[i].d);
        const float dmin = x[i].d * ls_fp16_to_fp32(w[i].dmin);
        const uint8_t *q4 = w[i].qs;
        const int8_t  *q8 = x[i].qs;
        int32_t sum_min = 0, sum_sc = 0;
        int is = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, w[i].scales, &sc0, &m0);
            get_scale_min_k4(is + 1, w[i].scales, &sc1, &m1);
            sum_min += (int32_t)m0 * (x[i].bsums[2 * is + 0] + x[i].bsums[2 * is + 1]);
            sum_min += (int32_t)m1 * (x[i].bsums[2 * is + 2] + x[i].bsums[2 * is + 3]);
            int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 32; l++) {
                d0 += (q4[l] & 0xF) * (int32_t)q8[l];
                d1 += (q4[l] >> 4)  * (int32_t)q8[l + 32];
            }
            sum_sc += (int32_t)sc0 * d0 + (int32_t)sc1 * d1;
            q4 += 32;
            q8 += 64;
            is += 2;
        }
        sumf += d * (float)sum_sc - dmin * (float)sum_min;
    }
    return sumf;
#endif
}

static float vec_dot_q5_K(const block_q5_K_t * LS_RESTRICT w, const block_q8_K_t * LS_RESTRICT x, int K) {
    const int nb = K / 256;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = x[i].d * ls_fp16_to_fp32(w[i].d);
        const float dmin = x[i].d * ls_fp16_to_fp32(w[i].dmin);
        const uint8_t *ql = w[i].qs;
        const uint8_t *qh = w[i].qh;
        const int8_t  *q8 = x[i].qs;
        int32_t sum_min = 0, sum_sc = 0;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; j++) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, w[i].scales, &sc0, &m0);
            get_scale_min_k4(is + 1, w[i].scales, &sc1, &m1);
            sum_min += (int32_t)m0 * (x[i].bsums[2 * is + 0] + x[i].bsums[2 * is + 1]);
            sum_min += (int32_t)m1 * (x[i].bsums[2 * is + 2] + x[i].bsums[2 * is + 3]);
            int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 32; l++) {
                d0 += ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) * (int32_t)q8[l];
                d1 += ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) * (int32_t)q8[l + 32];
            }
            sum_sc += (int32_t)sc0 * d0 + (int32_t)sc1 * d1;
            ql += 32;
            q8 += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += d * (float)sum_sc - dmin * (float)sum_min;
    }
    return sumf;
}

static float vec_dot_q6_K(const block_q6_K_t * LS_RESTRICT w, const block_q8_K_t * LS_RESTRICT x, int K) {
    const int nb = K / 256;
#if LS_HAS_AVX2
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    __m256 acc_f = _mm256_setzero_ps();
    float sub_f = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = x[i].d * ls_fp16_to_fp32(w[i].d);
        const uint8_t *ql = w[i].ql;
        const uint8_t *qh = w[i].qh;
        const int8_t  *sc = w[i].scales;
        const int8_t  *q8 = x[i].qs;
        const int16_t *bs = x[i].bsums;

        __m256i blk_acc = _mm256_setzero_si256();
        int32_t bsum_sc = 0;
        for (int n = 0; n < 2; n++) {
            __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql +  0));
            __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh +  0));

            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));

            __m256i p1 = _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(q8 +  0)));
            __m256i p2 = _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(q8 + 32)));
            __m256i p3 = _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(q8 + 64)));
            __m256i p4 = _mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i *)(q8 + 96)));

            /* Multiply each 16-element half by its scale in SIMD (zero horizontal reductions in inner loop!) */
            __m256i s1 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
            __m256i s2 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
            __m256i s3 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
            __m256i s4 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));

            blk_acc = _mm256_add_epi32(blk_acc, _mm256_madd_epi16(p1, s1));
            blk_acc = _mm256_add_epi32(blk_acc, _mm256_madd_epi16(p2, s2));
            blk_acc = _mm256_add_epi32(blk_acc, _mm256_madd_epi16(p3, s3));
            blk_acc = _mm256_add_epi32(blk_acc, _mm256_madd_epi16(p4, s4));

            bsum_sc += sc[0]*bs[0] + sc[1]*bs[1] + sc[2]*bs[2] + sc[3]*bs[3]
                     + sc[4]*bs[4] + sc[5]*bs[5] + sc[6]*bs[6] + sc[7]*bs[7];

            ql += 64; qh += 32; sc += 8; q8 += 128; bs += 8;
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(blk_acc), acc_f);
        sub_f += d * (float)(32 * bsum_sc);
    }
    return hsum256_ps(acc_f) - sub_f;
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = x[i].d * ls_fp16_to_fp32(w[i].d);
        const uint8_t *ql = w[i].ql;
        const uint8_t *qh = w[i].qh;
        const int8_t  *sc = w[i].scales;
        const int8_t  *q8 = x[i].qs;
        int32_t isum = 0;
        for (int n = 0; n < 2; n++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                isum += sc[is + 0] * q1 * q8[l +  0];
                isum += sc[is + 2] * q2 * q8[l + 32];
                isum += sc[is + 4] * q3 * q8[l + 64];
                isum += sc[is + 6] * q4 * q8[l + 96];
            }
            ql += 64; qh += 32; sc += 8; q8 += 128;
        }
        sumf += d * (float)isum;
    }
    return sumf;
#endif
}

static float vec_dot_q8_K(const block_q8_K_t * LS_RESTRICT w, const block_q8_K_t * LS_RESTRICT x, int K) {
    const int nb = K / 256;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        int32_t s = 0;
        for (int j = 0; j < 256; j++) s += (int32_t)w[i].qs[j] * (int32_t)x[i].qs[j];
        sumf += w[i].d * x[i].d * (float)s;
    }
    return sumf;
}

static float vec_dot_generic(const gguf_tensor_t *W, uint64_t row_idx, const float *x, int K, float *tmp) {
    ls_dequant_row(W, row_idx, tmp);
    return vec_dot_f32(tmp, x, K);
}

static float vec_dot_dispatch(const gguf_tensor_t *W, uint64_t row_idx,
                              const void *x_quant, const float *x_f32, int K, float *tmp) {
    const size_t rsz = ggml_row_size(W->type, W->ne[0]);
    const uint8_t *row = (const uint8_t *)W->data + row_idx * rsz;
    switch (W->type) {
        case GGML_TYPE_F32:  return vec_dot_f32((const float *)row, x_f32, K);
        case GGML_TYPE_F16:  return vec_dot_f16((const uint16_t *)row, x_f32, K);
        case GGML_TYPE_BF16: return vec_dot_bf16((const uint16_t *)row, x_f32, K);
        case GGML_TYPE_Q8_0: return vec_dot_q8_0((const block_q8_0_t *)row, (const block_q8_act_t *)x_quant, K);
        case GGML_TYPE_Q4_0: return vec_dot_q4_0((const block_q4_0_t *)row, (const block_q8_act_t *)x_quant, K);
        case GGML_TYPE_Q4_1: return vec_dot_q4_1((const block_q4_1_t *)row, (const block_q8_act_t *)x_quant, K);
        case GGML_TYPE_Q5_0: return vec_dot_q5_0((const block_q5_0_t *)row, (const block_q8_act_t *)x_quant, K);
        case GGML_TYPE_Q5_1: return vec_dot_q5_1((const block_q5_1_t *)row, (const block_q8_act_t *)x_quant, K);
        case GGML_TYPE_Q4_K: return vec_dot_q4_K((const block_q4_K_t *)row, (const block_q8_K_t *)x_quant, K);
        case GGML_TYPE_Q5_K: return vec_dot_q5_K((const block_q5_K_t *)row, (const block_q8_K_t *)x_quant, K);
        case GGML_TYPE_Q6_K: return vec_dot_q6_K((const block_q6_K_t *)row, (const block_q8_K_t *)x_quant, K);
        case GGML_TYPE_Q8_K: return vec_dot_q8_K((const block_q8_K_t *)row, (const block_q8_K_t *)x_quant, K);
        default:             return vec_dot_generic(W, row_idx, x_f32, K, tmp);
    }
}

/* ============================================================================
 * Multi-Threaded Matrix-Vector Multiply & Batched GEMM
 * ============================================================================ */

typedef struct {
    float               *y;
    const gguf_tensor_t *W;
    uint64_t             row_offset;
    int                  M;
    int                  K;
    const void          *x_quant;
    const float         *x_f32;
    const float         *bias;
    bool                 add_to_y;
} matvec_ctx_t;

static void matvec_worker(int tid, int n_threads, void *ud) {
    const matvec_ctx_t *c = (const matvec_ctx_t *)ud;
    const int chunk = (c->M + n_threads - 1) / n_threads;
    const int r0 = tid * chunk;
    const int r1 = LS_MIN(r0 + chunk, c->M);
    if (r0 >= r1) return;

    float *tmp = NULL;
    bool need_tmp = (c->W->type != GGML_TYPE_F32 && c->W->type != GGML_TYPE_F16 &&
                     c->W->type != GGML_TYPE_BF16 && quant_input_kind(c->W->type) == 0);
    if (need_tmp) tmp = (float *)ls_aligned_alloc(64, (size_t)c->K * sizeof(float));

    const gguf_tensor_t *W = c->W;
    const int K = c->K;
    const size_t rsz = ggml_row_size(W->type, W->ne[0]);
    const uint8_t *base = (const uint8_t *)W->data + c->row_offset * rsz;

    /* Fast path for F32/F16/Q8_0/Q4_0/Q4_K/Q6_K: avoid per-row switch inside inner loop */
    if (W->type == GGML_TYPE_F32) {
        for (int r = r0; r < r1; r++) {
            float v = vec_dot_f32((const float *)(base + (size_t)r * rsz), c->x_f32, K);
            if (c->bias) v += c->bias[r];
            c->y[r] = c->add_to_y ? (c->y[r] + v) : v;
        }
    } else if (W->type == GGML_TYPE_F16) {
        for (int r = r0; r < r1; r++) {
            float v = vec_dot_f16((const uint16_t *)(base + (size_t)r * rsz), c->x_f32, K);
            if (c->bias) v += c->bias[r];
            c->y[r] = c->add_to_y ? (c->y[r] + v) : v;
        }
    } else if (W->type == GGML_TYPE_Q4_K) {
        const block_q8_K_t *qx = (const block_q8_K_t *)c->x_quant;
        for (int r = r0; r < r1; r++) {
            float v = vec_dot_q4_K((const block_q4_K_t *)(base + (size_t)r * rsz), qx, K);
            if (c->bias) v += c->bias[r];
            c->y[r] = c->add_to_y ? (c->y[r] + v) : v;
        }
    } else if (W->type == GGML_TYPE_Q6_K) {
        const block_q8_K_t *qx = (const block_q8_K_t *)c->x_quant;
        for (int r = r0; r < r1; r++) {
            float v = vec_dot_q6_K((const block_q6_K_t *)(base + (size_t)r * rsz), qx, K);
            if (c->bias) v += c->bias[r];
            c->y[r] = c->add_to_y ? (c->y[r] + v) : v;
        }
    } else if (W->type == GGML_TYPE_Q8_0) {
        const block_q8_act_t *qx = (const block_q8_act_t *)c->x_quant;
        for (int r = r0; r < r1; r++) {
            float v = vec_dot_q8_0((const block_q8_0_t *)(base + (size_t)r * rsz), qx, K);
            if (c->bias) v += c->bias[r];
            c->y[r] = c->add_to_y ? (c->y[r] + v) : v;
        }
    } else if (W->type == GGML_TYPE_Q4_0) {
        const block_q8_act_t *qx = (const block_q8_act_t *)c->x_quant;
        for (int r = r0; r < r1; r++) {
            float v = vec_dot_q4_0((const block_q4_0_t *)(base + (size_t)r * rsz), qx, K);
            if (c->bias) v += c->bias[r];
            c->y[r] = c->add_to_y ? (c->y[r] + v) : v;
        }
    } else {
        for (int r = r0; r < r1; r++) {
            float v = vec_dot_dispatch(W, c->row_offset + (uint64_t)r, c->x_quant, c->x_f32, K, tmp);
            if (c->bias) v += c->bias[r];
            c->y[r] = c->add_to_y ? (c->y[r] + v) : v;
        }
    }

    if (tmp) ls_aligned_free(tmp);
}

void ls_matvec(ls_pool_t *pool,
               float *y,
               const gguf_tensor_t *W,
               uint64_t row_offset,
               int M,
               const float *x,
               const float *bias,
               bool add_to_y,
               ls_quant_buf_t *qb) {
    const int K = (int)W->ne[0];
    ls_quant_buf_t local_qb;
    if (!qb) {
        ls_quant_buf_init(&local_qb);
        qb = &local_qb;
    }
    ls_quantize_input(W->type, x, K, qb);

    matvec_ctx_t ctx = {
        .y = y, .W = W, .row_offset = row_offset, .M = M, .K = K,
        .x_quant = qb->buf, .x_f32 = x, .bias = bias, .add_to_y = add_to_y
    };

    /* Avoid threading overhead on tiny matrices */
    if (!pool || M * K < 16384) {
        matvec_worker(0, 1, &ctx);
    } else {
        ls_pool_run(pool, matvec_worker, &ctx);
    }

    if (qb == &local_qb) ls_quant_buf_free(&local_qb);
}

typedef struct {
    float               *Y;
    int                  y_stride;
    const gguf_tensor_t *W;
    uint64_t             row_offset;
    int                  M;
    int                  K;
    const uint8_t       *Xq;
    size_t               xq_stride;
    const float         *X;
    int                  x_stride;
    int                  B;
    const float         *bias;
    bool                 add_to_y;
} matmul_batch_ctx_t;

static void matmul_batch_worker(int tid, int n_threads, void *ud) {
    const matmul_batch_ctx_t *c = (const matmul_batch_ctx_t *)ud;
    const int chunk = (c->M + n_threads - 1) / n_threads;
    const int r0 = tid * chunk;
    const int r1 = LS_MIN(r0 + chunk, c->M);
    if (r0 >= r1) return;

    const int K = c->K;
    const int B = c->B;
    const gguf_tensor_t *W = c->W;
    float *tmp = NULL;
    bool need_tmp = (W->type != GGML_TYPE_F32 && W->type != GGML_TYPE_F16 &&
                     W->type != GGML_TYPE_BF16 && quant_input_kind(W->type) == 0);
    if (need_tmp) tmp = (float *)ls_aligned_alloc(64, (size_t)K * sizeof(float));

    /* Weight-stationary specialized loops: zero per-element switch overhead! */
    const size_t rsz = ggml_row_size(W->type, W->ne[0]);
    const uint8_t *base = (const uint8_t *)W->data + c->row_offset * rsz;

    if (W->type == GGML_TYPE_Q4_K) {
        for (int r = r0; r < r1; r++) {
            const block_q4_K_t *wr = (const block_q4_K_t *)(base + (size_t)r * rsz);
            const float bval = c->bias ? c->bias[r] : 0.0f;
            for (int b = 0; b < B; b++) {
                float v = vec_dot_q4_K(wr, (const block_q8_K_t *)(c->Xq + (size_t)b * c->xq_stride), K) + bval;
                float *dst = &c->Y[(size_t)b * c->y_stride + r];
                *dst = c->add_to_y ? (*dst + v) : v;
            }
        }
    } else if (W->type == GGML_TYPE_Q6_K) {
        for (int r = r0; r < r1; r++) {
            const block_q6_K_t *wr = (const block_q6_K_t *)(base + (size_t)r * rsz);
            const float bval = c->bias ? c->bias[r] : 0.0f;
            for (int b = 0; b < B; b++) {
                float v = vec_dot_q6_K(wr, (const block_q8_K_t *)(c->Xq + (size_t)b * c->xq_stride), K) + bval;
                float *dst = &c->Y[(size_t)b * c->y_stride + r];
                *dst = c->add_to_y ? (*dst + v) : v;
            }
        }
    } else if (W->type == GGML_TYPE_Q8_0) {
        for (int r = r0; r < r1; r++) {
            const block_q8_0_t *wr = (const block_q8_0_t *)(base + (size_t)r * rsz);
            const float bval = c->bias ? c->bias[r] : 0.0f;
            for (int b = 0; b < B; b++) {
                float v = vec_dot_q8_0(wr, (const block_q8_act_t *)(c->Xq + (size_t)b * c->xq_stride), K) + bval;
                float *dst = &c->Y[(size_t)b * c->y_stride + r];
                *dst = c->add_to_y ? (*dst + v) : v;
            }
        }
    } else if (W->type == GGML_TYPE_Q4_0) {
        for (int r = r0; r < r1; r++) {
            const block_q4_0_t *wr = (const block_q4_0_t *)(base + (size_t)r * rsz);
            const float bval = c->bias ? c->bias[r] : 0.0f;
            for (int b = 0; b < B; b++) {
                float v = vec_dot_q4_0(wr, (const block_q8_act_t *)(c->Xq + (size_t)b * c->xq_stride), K) + bval;
                float *dst = &c->Y[(size_t)b * c->y_stride + r];
                *dst = c->add_to_y ? (*dst + v) : v;
            }
        }
    } else if (W->type == GGML_TYPE_F16) {
        for (int r = r0; r < r1; r++) {
            const uint16_t *wr = (const uint16_t *)(base + (size_t)r * rsz);
            const float bval = c->bias ? c->bias[r] : 0.0f;
            for (int b = 0; b < B; b++) {
                float v = vec_dot_f16(wr, c->X + (size_t)b * c->x_stride, K) + bval;
                float *dst = &c->Y[(size_t)b * c->y_stride + r];
                *dst = c->add_to_y ? (*dst + v) : v;
            }
        }
    } else if (W->type == GGML_TYPE_F32) {
        for (int r = r0; r < r1; r++) {
            const float *wr = (const float *)(base + (size_t)r * rsz);
            const float bval = c->bias ? c->bias[r] : 0.0f;
            for (int b = 0; b < B; b++) {
                float v = vec_dot_f32(wr, c->X + (size_t)b * c->x_stride, K) + bval;
                float *dst = &c->Y[(size_t)b * c->y_stride + r];
                *dst = c->add_to_y ? (*dst + v) : v;
            }
        }
    } else {
        for (int r = r0; r < r1; r++) {
            const float bval = c->bias ? c->bias[r] : 0.0f;
            if (need_tmp) {
                ls_dequant_row(W, c->row_offset + (uint64_t)r, tmp);
                for (int b = 0; b < B; b++) {
                    float v = vec_dot_f32(tmp, c->X + (size_t)b * c->x_stride, K) + bval;
                    float *dst = &c->Y[(size_t)b * c->y_stride + r];
                    *dst = c->add_to_y ? (*dst + v) : v;
                }
            } else {
                for (int b = 0; b < B; b++) {
                    const void *xq = c->Xq ? (c->Xq + (size_t)b * c->xq_stride) : NULL;
                    const float *xf = c->X + (size_t)b * c->x_stride;
                    float v = vec_dot_dispatch(W, c->row_offset + (uint64_t)r, xq, xf, K, NULL) + bval;
                    float *dst = &c->Y[(size_t)b * c->y_stride + r];
                    *dst = c->add_to_y ? (*dst + v) : v;
                }
            }
        }
    }

    if (tmp) ls_aligned_free(tmp);
}

void ls_matmul_batch(ls_pool_t *pool,
                     float *Y, int y_stride,
                     const gguf_tensor_t *W,
                     uint64_t row_offset,
                     int M,
                     const float *X, int x_stride,
                     int B,
                     const float *bias,
                     bool add_to_y,
                     ls_quant_buf_t *qb) {
    if (B <= 0) return;
    if (B == 1) {
        ls_matvec(pool, Y, W, row_offset, M, X, bias, add_to_y, qb);
        return;
    }

    const int K = (int)W->ne[0];
    int kind = quant_input_kind(W->type);
    size_t xq_stride = quant_input_bytes(W->type, K);
    ls_quant_buf_t local_qb;
    if (!qb) {
        ls_quant_buf_init(&local_qb);
        qb = &local_qb;
    }
    uint8_t *Xq = NULL;
    if (kind > 0) {
        Xq = (uint8_t *)ls_quant_buf_ensure(qb, xq_stride * (size_t)B);
        for (int b = 0; b < B; b++) {
            const float *xb = X + (size_t)b * x_stride;
            if (kind == 1) quantize_q8_act(xb, (block_q8_act_t *)(Xq + (size_t)b * xq_stride), K);
            else           quantize_q8_K(xb, (block_q8_K_t *)(Xq + (size_t)b * xq_stride), K);
        }
    }

    matmul_batch_ctx_t ctx = {
        .Y = Y, .y_stride = y_stride,
        .W = W, .row_offset = row_offset, .M = M, .K = K,
        .Xq = Xq, .xq_stride = xq_stride,
        .X = X, .x_stride = x_stride, .B = B,
        .bias = bias, .add_to_y = add_to_y
    };

    if (!pool || (size_t)M * (size_t)K * (size_t)B < 32768) {
        matmul_batch_worker(0, 1, &ctx);
    } else {
        ls_pool_run(pool, matmul_batch_worker, &ctx);
    }

    if (qb == &local_qb) ls_quant_buf_free(&local_qb);
}

/* ============================================================================
 * Normalization, Activations, RoPE, FP16 Conversions
 * ============================================================================ */

void ls_rmsnorm(float *dst, const float *x, const float *w, int n, float eps, float weight_offset) {
    float ss = 0.0f;
#if LS_HAS_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    ss = hsum256_ps(acc);
    for (; i < n; i++) ss += x[i] * x[i];
#else
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
#endif
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
        if (weight_offset == 0.0f) {
            for (int i = 0; i < n; i++) dst[i] = x[i] * inv * w[i];
        } else {
            for (int i = 0; i < n; i++) dst[i] = x[i] * inv * (w[i] + weight_offset);
        }
    } else {
        for (int i = 0; i < n; i++) dst[i] = x[i] * inv;
    }
}

void ls_layernorm(float *dst, const float *x, const float *w, const float *b, int n, float eps, float weight_offset) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    const float inv = 1.0f / sqrtf(var / (float)n + eps);
    for (int i = 0; i < n; i++) {
        float v = (x[i] - mean) * inv;
        if (w) v *= (w[i] + weight_offset);
        if (b) v += b[i];
        dst[i] = v;
    }
}

void ls_vec_add(float *dst, const float *a, const float *b, int n) {
    int i = 0;
#if LS_HAS_AVX2
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
#endif
    for (; i < n; i++) dst[i] = a[i] + b[i];
}

void ls_vec_scale(float *dst, const float *a, float s, int n) {
    int i = 0;
#if LS_HAS_AVX2
    __m256 vs = _mm256_set1_ps(s);
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vs));
    }
#endif
    for (; i < n; i++) dst[i] = a[i] * s;
}

LS_INLINE float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

LS_INLINE float fast_gelu(float x) {
    /* Tanh-approximation GELU (matches GPT-2 / Gemma / Phi / BERT) */
    const float c = 0.7978845608028654f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

void ls_vec_mul_silu(float *dst, const float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) dst[i] = fast_silu(gate[i]) * up[i];
}

void ls_vec_mul_gelu(float *dst, const float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) dst[i] = fast_gelu(gate[i]) * up[i];
}

void ls_vec_mul_relu2(float *dst, const float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) {
        float g = gate[i] > 0.0f ? gate[i] : 0.0f;
        dst[i] = (g * g) * up[i];
    }
}

void ls_vec_silu(float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = fast_silu(x[i]);
}

void ls_vec_gelu(float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = fast_gelu(x[i]);
}

void ls_vec_relu2(float *x, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i] > 0.0f ? x[i] : 0.0f;
        x[i] = v * v;
    }
}

void ls_vec_relu(float *x, int n) {
    for (int i = 0; i < n; i++) if (x[i] < 0.0f) x[i] = 0.0f;
}

void ls_vec_softcap(float *x, int n, float cap) {
    if (cap <= 0.0f) return;
    const float inv = 1.0f / cap;
    for (int i = 0; i < n; i++) x[i] = cap * tanhf(x[i] * inv);
}

void ls_softmax(float *x, int n) {
    if (n <= 0) return;
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

void ls_rope(float *vec, int n_heads, int head_dim, int rope_dim,
             int pos, float freq_base, float freq_scale, bool neox_style) {
    if (rope_dim <= 0 || rope_dim > head_dim) rope_dim = head_dim;
    const float p = (float)pos * freq_scale;
    const int half = rope_dim / 2;

    /* Precompute cos/sin once for all heads at this pos */
    float cos_tab[512], sin_tab[512];
    int pairs = half < 512 ? half : 512;
    for (int i = 0; i < pairs; i++) {
        float freq = powf(freq_base, -2.0f * (float)i / (float)rope_dim);
        float ang = p * freq;
        cos_tab[i] = cosf(ang);
        sin_tab[i] = sinf(ang);
    }

    if (neox_style) {
        /* Split-half NeoX style (Qwen, Gemma, Phi, GPT-NeoX, DeepSeek, etc.) */
        for (int h = 0; h < n_heads; h++) {
            float *vh = vec + h * head_dim;
            for (int i = 0; i < pairs; i++) {
                float x0 = vh[i];
                float x1 = vh[i + half];
                float c = cos_tab[i], s = sin_tab[i];
                vh[i]        = x0 * c - x1 * s;
                vh[i + half] = x0 * s + x1 * c;
            }
        }
    } else {
        /* Interleaved pair style (Llama, Mistral, etc.) */
        for (int h = 0; h < n_heads; h++) {
            float *vh = vec + h * head_dim;
            for (int i = 0; i < pairs; i++) {
                float x0 = vh[2 * i + 0];
                float x1 = vh[2 * i + 1];
                float c = cos_tab[i], s = sin_tab[i];
                vh[2 * i + 0] = x0 * c - x1 * s;
                vh[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

void ls_fp32_to_fp16_vec(uint16_t *dst, const float *src, int n) {
    int i = 0;
#if LS_HAS_AVX2 && LS_HAS_F16C
    for (; i + 7 < n; i += 8) {
        __m256 vf = _mm256_loadu_ps(src + i);
        __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *)(dst + i), vh);
    }
#endif
    for (; i < n; i++) dst[i] = ls_fp32_to_fp16(src[i]);
}

void ls_fp16_to_fp32_vec(float *dst, const uint16_t *src, int n) {
    int i = 0;
#if LS_HAS_AVX2 && LS_HAS_F16C
    for (; i + 7 < n; i += 8) {
        __m128i vh = _mm_loadu_si128((const __m128i *)(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(vh));
    }
#endif
    for (; i < n; i++) dst[i] = ls_fp16_to_fp32(src[i]);
}

/* ============================================================================
 * Flash-Style Online-Softmax FP16 KV-Cache Attention (AVX2+F16C+Multi-Head)
 * ============================================================================ */

typedef struct {
    float          *out;
    const float    *q;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    int             n_heads;
    int             n_kv_heads;
    int             head_dim;
    int             v_head_dim;
    int             seq_len;
    int             cur_pos;
    int             win_size;
    float           scale;
    float           softcap;
    float           alibi_max;
} attn_ctx_t;

static float alibi_slope(int h, int n_heads, float max_bias) {
    /* Standard ALiBi geometric slope schedule */
    int n_pow2 = 1;
    while (n_pow2 * 2 <= n_heads) n_pow2 *= 2;
    float base = powf(2.0f, -max_bias / (float)n_pow2);
    if (h < n_pow2) {
        return powf(base, (float)(h + 1));
    }
    float base2 = powf(2.0f, -max_bias / (float)(2 * n_pow2));
    return powf(base2, (float)(2 * (h - n_pow2) + 1));
}

static void attn_f16_worker(int tid, int n_threads, void *ud) {
    const attn_ctx_t *c = (const attn_ctx_t *)ud;
    const int heads_per_kv = c->n_heads / c->n_kv_heads;
    const int k_stride = c->n_kv_heads * c->head_dim;
    const int v_stride = c->n_kv_heads * c->v_head_dim;
    const int start_pos = (c->win_size > 0 && c->cur_pos - c->win_size + 1 > 0)
                          ? (c->cur_pos - c->win_size + 1) : 0;

    for (int h = tid; h < c->n_heads; h += n_threads) {
        const int kv_h = h / heads_per_kv;
        const float *qh = c->q + (size_t)h * c->head_dim;
        float *oh = c->out + (size_t)h * c->v_head_dim;
        memset(oh, 0, (size_t)c->v_head_dim * sizeof(float));

        float m_max = -1e30f;
        float l_sum = 0.0f;
        const float slope = (c->alibi_max > 0.0f) ? alibi_slope(h, c->n_heads, c->alibi_max) : 0.0f;

        for (int t = start_pos; t < c->seq_len; t++) {
            const uint16_t *kh = c->k_cache + (size_t)t * k_stride + (size_t)kv_h * c->head_dim;
            float score = vec_dot_f16(kh, qh, c->head_dim) * c->scale;
            if (c->softcap > 0.0f) score = c->softcap * tanhf(score / c->softcap);
            if (slope != 0.0f) score += slope * (float)(t - c->cur_pos);

            /* Online softmax update (Milakov & Gimelshein / FlashAttention) */
            float m_new = (score > m_max) ? score : m_max;
            float alpha = expf(m_max - m_new);
            float p     = expf(score - m_new);
            l_sum = l_sum * alpha + p;
            m_max = m_new;

            const uint16_t *vh = c->v_cache + (size_t)t * v_stride + (size_t)kv_h * c->v_head_dim;
            int d = 0;
#if LS_HAS_AVX2 && LS_HAS_F16C
            __m256 va = _mm256_set1_ps(alpha);
            __m256 vp = _mm256_set1_ps(p);
            for (; d + 7 < c->v_head_dim; d += 8) {
                __m256 vo = _mm256_loadu_ps(oh + d);
                __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vh + d)));
                vo = _mm256_fmadd_ps(vp, vv, _mm256_mul_ps(vo, va));
                _mm256_storeu_ps(oh + d, vo);
            }
#endif
            for (; d < c->v_head_dim; d++) {
                oh[d] = oh[d] * alpha + p * ls_fp16_to_fp32(vh[d]);
            }
        }

        if (l_sum > 0.0f) {
            const float inv = 1.0f / l_sum;
            ls_vec_scale(oh, oh, inv, c->v_head_dim);
        }
    }
}

void ls_attention_f16(ls_pool_t *pool,
                      float *out,
                      const float *q,
                      const uint16_t *k_cache,
                      const uint16_t *v_cache,
                      int n_heads,
                      int n_kv_heads,
                      int head_dim,
                      int v_head_dim,
                      int seq_len,
                      int cur_pos,
                      int win_size,
                      float scale,
                      float softcap,
                      float alibi_max) {
    attn_ctx_t ctx = {
        .out = out, .q = q, .k_cache = k_cache, .v_cache = v_cache,
        .n_heads = n_heads, .n_kv_heads = n_kv_heads,
        .head_dim = head_dim, .v_head_dim = v_head_dim,
        .seq_len = seq_len, .cur_pos = cur_pos, .win_size = win_size,
        .scale = scale, .softcap = softcap, .alibi_max = alibi_max
    };
    if (!pool || n_heads <= 1 || seq_len < 8) {
        attn_f16_worker(0, 1, &ctx);
    } else {
        ls_pool_run(pool, attn_f16_worker, &ctx);
    }
}
