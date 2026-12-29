#ifndef LS_GRAPH_H
#define LS_GRAPH_H

#include "ls_common.h"
#include "ls_gguf.h"
#include "ls_pool.h"
#include "ls_kernels.h"

#define LS_MAX_EXPERTS 256

typedef enum {
    LS_NORM_NONE = 0,
    LS_NORM_RMS,
    LS_NORM_LAYER
} ls_norm_type_t;

typedef enum {
    LS_MIXER_NONE = 0,
    LS_MIXER_ATTN_SEPARATE,   /* attn_q, attn_k, attn_v */
    LS_MIXER_ATTN_FUSED_QKV,  /* attn_qkv */
    LS_MIXER_ATTN_MLA,        /* DeepSeek Multi-Head Latent Attention */
    LS_MIXER_SSM,             /* Mamba / Mamba-2 Selective State Space */
    LS_MIXER_GENERIC_LINEAR   /* Unknown custom linear residual block */
} ls_mixer_type_t;

typedef enum {
    LS_FFN_NONE = 0,
    LS_FFN_GATED,             /* gate, up, down (SwiGLU / GeGLU / ReGLU) */
    LS_FFN_FUSED_GATE_UP,     /* fused gate_up, down (Phi-3 / Phi-4 / etc.) */
    LS_FFN_MLP,               /* standard 2-layer up + act + down (GPT-2 / Phi-2) */
    LS_FFN_MOE_PACKED,        /* 3D packed expert tensors (ffn_*_exps) */
    LS_FFN_MOE_SPLIT          /* per-expert indexed tensors (ffn_gate.0, ...) */
} ls_ffn_type_t;

typedef enum {
    LS_ACT_SILU = 0,
    LS_ACT_GELU,
    LS_ACT_RELU2,
    LS_ACT_RELU
} ls_act_type_t;

typedef struct {
    ls_norm_type_t type;
    float         *weight;    /* pre-dequantized FP32 [dim] */
    float         *bias;      /* optional pre-dequantized FP32 [dim] */
    int            dim;
    float          eps;
    float          weight_offset;
} ls_norm_op_t;

typedef struct {
    int            layer_idx;

    /* Normalization & residual topology */
    ls_norm_op_t   attn_norm;
    ls_norm_op_t   post_attn_norm;
    ls_norm_op_t   ffn_norm;
    ls_norm_op_t   post_ffn_norm;
    bool           parallel_residual; /* true if attn & ffn both read attn_norm(x) */

    /* Sequence Mixer */
    ls_mixer_type_t mixer_type;
    int             n_heads;
    int             n_kv_heads;
    int             head_dim;
    int             v_head_dim;
    int             q_dim;
    int             k_dim;
    int             v_dim;
    int             sliding_window;   /* <= 0 means full causal */
    float           attn_scale;
    float           attn_softcap;

    const gguf_tensor_t *wq, *wk, *wv, *wqkv, *wo;
    float               *bq, *bk, *bv, *bqkv, *bo;

    /* Optional QK-Norm (Qwen3, Gemma3, OLMo2, Cohere) */
    ls_norm_op_t   q_norm;
    ls_norm_op_t   k_norm;

    /* Optional MLA tensors (DeepSeek-V2/V3) */
    const gguf_tensor_t *wq_a, *wq_b, *wkv_a, *wkv_b;
    ls_norm_op_t         q_a_norm, kv_a_norm;
    int                  q_lora_rank;
    int                  kv_lora_rank;
    int                  qk_nope_dim;
    int                  qk_rope_dim;

    /* Optional SSM / Mamba tensors */
    const gguf_tensor_t *ssm_in, *ssm_x, *ssm_dt, *ssm_out;
    float               *ssm_conv1d_w, *ssm_conv1d_b;
    float               *ssm_dt_b, *ssm_a, *ssm_d;
    ls_norm_op_t         ssm_norm;
    int                  ssm_d_inner;
    int                  ssm_d_conv;
    int                  ssm_d_state;
    int                  ssm_dt_rank;

    /* Generic fallback mixer tensor */
    const gguf_tensor_t *generic_w;

    /* Channel Mixer / FFN / MoE */
    ls_ffn_type_t  ffn_type;
    ls_act_type_t  ffn_act;
    int            d_ff;

    const gguf_tensor_t *w_gate, *w_up, *w_down, *w_gate_up;
    float               *b_gate, *b_up, *b_down, *b_gate_up;

    /* MoE */
    int                  n_experts;
    int                  n_experts_used;
    bool                 moe_norm_weights;
    bool                 moe_sigmoid_gating;
    const gguf_tensor_t *w_router;
    float               *b_router;
    float               *exp_probs_b;
    const gguf_tensor_t *w_gate_exps, *w_up_exps, *w_down_exps, *w_gate_up_exps;
    const gguf_tensor_t *w_gate_exp[LS_MAX_EXPERTS];
    const gguf_tensor_t *w_up_exp[LS_MAX_EXPERTS];
    const gguf_tensor_t *w_down_exp[LS_MAX_EXPERTS];

    /* Optional Shared Expert (DeepSeek-MoE / Qwen2-MoE) */
    bool                 has_shared_expert;
    int                  d_ff_shared;
    const gguf_tensor_t *w_gate_shexp, *w_up_shexp, *w_down_shexp, *w_gate_inp_shexp;
} ls_layer_t;

typedef struct {
    /* FP16 KV cache per attention layer */
    uint16_t **k_cache;    /* [n_layers], NULL for non-attention layers */
    uint16_t **v_cache;    /* [n_layers], NULL for non-attention layers */

    /* SSM / Mamba recurrent state per SSM layer */
    float    **ssm_conv_state; /* [n_layers], [d_inner * (d_conv - 1)] */
    float    **ssm_h_state;    /* [n_layers], [d_inner * d_state] */

    int        max_seq;
    int        cur_len;    /* number of tokens currently in state */

    /* Prompt prefix cache tracking */
    int32_t   *cached_tokens;
    int        cached_cap;
    bool       has_recurrent_layers; /* if true, cannot truncate KV arbitrarily */
} ls_state_t;

typedef struct {
    /* Optional CLI overrides (0 / negative = auto-detect) */
    int   n_ctx;
    int   n_threads;
    int   rope_style_override; /* -1 = auto, 0 = normal/interleaved, 1 = neox */
    float norm_offset_override;/* NAN = auto */
} ls_model_opts_t;

typedef struct {
    gguf_file_t *gguf;
    ls_pool_t   *pool;

    char         arch_name[128];
    char         model_name[256];
    char         layer_prefix[64];

    /* Global dimensions */
    int          d_model;
    int          vocab_size;
    int          n_layers;
    int          n_ctx_train;
    int          n_ctx;
    int          max_d_ff;
    int          max_q_dim;
    int          max_kv_dim;

    /* Global hyperparameters */
    float        rms_eps;
    float        ln_eps;
    float        rope_freq_base;
    float        rope_freq_scale;
    int          rope_dim;
    bool         rope_neox;
    bool         use_rope;
    float        alibi_max_bias;
    float        embed_scale;
    float        final_logit_softcap;
    float        norm_weight_offset;
    bool         tied_embeddings;

    /* Global tensors */
    const gguf_tensor_t *tok_embd;
    const gguf_tensor_t *pos_embd;
    ls_norm_op_t         out_norm;
    const gguf_tensor_t *out_weight;
    float               *out_bias;

    /* Per-layer heterogeneous execution plans */
    ls_layer_t  *layers;

    /* Inference state & scratch buffers */
    ls_state_t   state;
    float       *logits;         /* [vocab_size] */
    float       *last_hidden;    /* [d_model] (post-output-norm embedding) */

    /* Reusable scratch buffers for single-token and batched forward */
    float       *scratch_x;
    float       *scratch_xn;
    float       *scratch_xn2;
    float       *scratch_q;
    float       *scratch_k;
    float       *scratch_v;
    float       *scratch_attn;
    float       *scratch_ffn1;
    float       *scratch_ffn2;
    float       *scratch_ffn3;
    float       *scratch_moe_out;
    int          batch_cap;
    ls_quant_buf_t qbuf;

    /* Statistics for architecture discovery report */
    int          n_attn_layers;
    int          n_ssm_layers;
    int          n_moe_layers;
    int          n_dense_ffn_layers;
    int          n_generic_layers;
} ls_model_t;

ls_model_t *ls_model_load(const char *path, const ls_model_opts_t *opts);
void        ls_model_free(ls_model_t *m);

/* Reset KV / SSM state */
void ls_model_reset_state(ls_model_t *m);

/* Evaluate a single token at position `pos` (populates m->logits if compute_logits=true) */
bool ls_model_eval_token(ls_model_t *m, int32_t token_id, int pos, bool compute_logits);

/* Evaluate a sequence of tokens using prefix cache + fast batched prefill!
 * Populates m->logits for the final token. Returns number of tokens actually evaluated. */
int  ls_model_eval_prompt(ls_model_t *m, const int32_t *tokens, int n_tokens, bool compute_logits);

/* Print detailed auto-discovered universal computation graph */
void ls_model_print_graph(const ls_model_t *m, FILE *out);

/* Build JSON description of the auto-discovered architecture graph */
char *ls_model_graph_json(const ls_model_t *m);

#endif /* LS_GRAPH_H */
