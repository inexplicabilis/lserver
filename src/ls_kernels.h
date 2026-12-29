#ifndef LS_KERNELS_H
#define LS_KERNELS_H

#include "ls_common.h"
#include "ls_gguf.h"
#include "ls_pool.h"

/* Pre-quantized activation scratch buffer for ultra-fast integer SIMD matmul */
typedef struct {
    void  *buf;
    size_t cap;
} ls_quant_buf_t;

void ls_quant_buf_init(ls_quant_buf_t *qb);
void ls_quant_buf_free(ls_quant_buf_t *qb);

/* Row dequantization: extracts row `row_idx` (length `ne0`) from any GGUF tensor into FP32 `dst`. */
void ls_dequant_row(const gguf_tensor_t *t, uint64_t row_idx, float *dst);

/* Dequantize a full 1D/small tensor to FP32 */
void ls_dequant_tensor(const gguf_tensor_t *t, float *dst, size_t n_elems);

/* Quantize FP32 vector of length K to activation format suited for weight type W->type */
void ls_quantize_input(ggml_type_t w_type, const float *x, int K, ls_quant_buf_t *qb);

/* Single-token Matrix-Vector multiply:
 *   y[0..M-1] = W[M x K] * x[0..K-1]   (plus optional bias[0..M-1])
 *   If add_to_y is true: y += W * x.
 *   W has ne[0] == K, ne[1] == M (GGML row-major storage).
 *   For 3D expert tensors, pass `row_offset` = expert_idx * M. */
void ls_matvec(ls_pool_t *pool,
               float *y,
               const gguf_tensor_t *W,
               uint64_t row_offset,
               int M,
               const float *x,
               const float *bias,
               bool add_to_y,
               ls_quant_buf_t *qb);

/* Multi-token Batched GEMM (for fast prompt prefill!):
 *   Y[b * y_stride + 0..M-1] = W[M x K] * X[b * x_stride + 0..K-1]  for b = 0..B-1 */
void ls_matmul_batch(ls_pool_t *pool,
                     float *Y, int y_stride,
                     const gguf_tensor_t *W,
                     uint64_t row_offset,
                     int M,
                     const float *X, int x_stride,
                     int B,
                     const float *bias,
                     bool add_to_y,
                     ls_quant_buf_t *qb);

/* Normalization kernels */
void ls_rmsnorm(float *dst, const float *x, const float *w, int n, float eps, float weight_offset);
void ls_layernorm(float *dst, const float *x, const float *w, const float *b, int n, float eps, float weight_offset);

/* Vector elementwise ops */
void ls_vec_add(float *dst, const float *a, const float *b, int n);
void ls_vec_scale(float *dst, const float *a, float s, int n);
void ls_vec_mul_silu(float *dst, const float *gate, const float *up, int n);
void ls_vec_mul_gelu(float *dst, const float *gate, const float *up, int n);
void ls_vec_mul_relu2(float *dst, const float *gate, const float *up, int n);
void ls_vec_silu(float *x, int n);
void ls_vec_gelu(float *x, int n);
void ls_vec_relu2(float *x, int n);
void ls_vec_relu(float *x, int n);
void ls_vec_softcap(float *x, int n, float cap);
void ls_softmax(float *x, int n);

/* RoPE (standard interleaved & NeoX split-half, supports partial rope_dim, linear/YaRN scale) */
void ls_rope(float *vec, int n_heads, int head_dim, int rope_dim,
             int pos, float freq_base, float freq_scale, bool neox_style);

/* FP16 <-> FP32 vector conversions (for FP16 KV Cache) */
void ls_fp32_to_fp16_vec(uint16_t *dst, const float *src, int n);
void ls_fp16_to_fp32_vec(float *dst, const uint16_t *src, int n);

/* Flash-style single-pass online-softmax Multi-Head / GQA / MQA Attention using FP16 KV cache.
 *   q:       [n_heads * head_dim]
 *   k_cache: [max_seq * kv_dim] FP16 (row = pos * kv_dim + kv_head * head_dim)
 *   v_cache: [max_seq * kv_dim] FP16
 *   out:     [n_heads * head_dim]
 *   seq_len: number of cached tokens including current (positions 0 .. seq_len-1)
 *   win_size: sliding window size (<= 0 means full causal attention)
 *   softcap: attention logit softcapping (<= 0 means disabled)
 *   alibi_max: ALiBi max bias (<= 0 means disabled) */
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
                      float alibi_max);

#endif /* LS_KERNELS_H */
