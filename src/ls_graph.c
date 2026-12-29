#include "ls_graph.h"
#include <float.h>

/* ============================================================================
 * Universal Architecture-Agnostic Tensor Discovery Helpers
 * ============================================================================ */

static bool str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle) return false;
    size_t nlen = strlen(needle);
    if (nlen == 0) return true;
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return true;
    }
    return false;
}

static const gguf_tensor_t *find_any_global(const gguf_file_t *gf, const char *const *names) {
    for (int i = 0; names[i] != NULL; i++) {
        const gguf_tensor_t *t = gguf_find_tensor(gf, names[i]);
        if (t) return t;
    }
    return NULL;
}

/* Searches layer-indexed tensor across detected prefix AND common alternative prefixes */
static const gguf_tensor_t *find_layer_tensor(const gguf_file_t *gf,
                                              const char *prefix,
                                              int layer_idx,
                                              const char *const *suffixes) {
    static const char *const extra_prefixes[] = {
        "blk.%d.", "layers.%d.", "model.layers.%d.", "transformer.h.%d.",
        "h.%d.", "blocks.%d.", "decoder.layers.%d.", "gpt_neox.layers.%d.", NULL
    };
    char name[256];
    for (int s = 0; suffixes[s] != NULL; s++) {
        if (prefix && prefix[0]) {
            snprintf(name, sizeof(name), "%s%d.%s", prefix, layer_idx, suffixes[s]);
            const gguf_tensor_t *t = gguf_find_tensor(gf, name);
            if (t) return t;
        }
        for (int p = 0; extra_prefixes[p] != NULL; p++) {
            char pbuf[64];
            snprintf(pbuf, sizeof(pbuf), extra_prefixes[p], layer_idx);
            snprintf(name, sizeof(name), "%s%s", pbuf, suffixes[s]);
            const gguf_tensor_t *t = gguf_find_tensor(gf, name);
            if (t) return t;
        }
    }
    return NULL;
}

static float *load_tensor_f32(const gguf_tensor_t *t) {
    if (!t) return NULL;
    size_t n = (size_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]);
    float *buf = (float *)ls_aligned_alloc(64, n * sizeof(float));
    if (!buf) return NULL;
    ls_dequant_tensor(t, buf, n);
    return buf;
}

static void init_norm_op(ls_norm_op_t *op,
                         const gguf_tensor_t *w,
                         const gguf_tensor_t *b,
                         bool prefer_layernorm,
                         float rms_eps,
                         float ln_eps,
                         float weight_offset) {
    memset(op, 0, sizeof(*op));
    if (!w && !b) {
        op->type = LS_NORM_NONE;
        return;
    }
    op->weight = load_tensor_f32(w);
    op->bias   = load_tensor_f32(b);
    op->dim    = (int)(w ? w->ne[0] : b->ne[0]);
    op->weight_offset = weight_offset;
    if (b != NULL || prefer_layernorm) {
        op->type = LS_NORM_LAYER;
        op->eps  = ln_eps;
    } else {
        op->type = LS_NORM_RMS;
        op->eps  = rms_eps;
    }
}

static void free_norm_op(ls_norm_op_t *op) {
    ls_aligned_free(op->weight);
    ls_aligned_free(op->bias);
    memset(op, 0, sizeof(*op));
}

static void apply_norm_op(float *dst, const float *src, const ls_norm_op_t *op, int dim) {
    if (op->type == LS_NORM_RMS) {
        ls_rmsnorm(dst, src, op->weight, dim, op->eps, op->weight_offset);
    } else if (op->type == LS_NORM_LAYER) {
        ls_layernorm(dst, src, op->weight, op->bias, dim, op->eps, op->weight_offset);
    } else if (dst != src) {
        memcpy(dst, src, (size_t)dim * sizeof(float));
    }
}

/* Discover layer prefix and layer count purely from tensor names (works even with ZERO metadata!) */
static void discover_layers_from_tensors(const gguf_file_t *gf, char *out_prefix, size_t pcap, int *out_n_layers) {
    static const char *const candidates[] = {
        "blk.", "layers.", "model.layers.", "transformer.h.", "h.",
        "blocks.", "decoder.layers.", "gpt_neox.layers.", NULL
    };
    int max_idx = -1;
    const char *best_prefix = "blk.";

    for (uint64_t i = 0; i < gf->n_tensors; i++) {
        const char *name = gf->tensors[i].name;
        for (int c = 0; candidates[c] != NULL; c++) {
            size_t clen = strlen(candidates[c]);
            if (strncmp(name, candidates[c], clen) == 0 && isdigit((unsigned char)name[clen])) {
                char *endp = NULL;
                long idx = strtol(name + clen, &endp, 10);
                if (endp && *endp == '.' && idx >= 0 && idx < 4096) {
                    if ((int)idx > max_idx) {
                        max_idx = (int)idx;
                        best_prefix = candidates[c];
                    }
                }
            }
        }
    }
    snprintf(out_prefix, pcap, "%s", best_prefix);
    *out_n_layers = (max_idx >= 0) ? (max_idx + 1) : 0;
}

/* ============================================================================
 * Universal Graph Compiler: Compiles ANY GGUF Into an Executable Model Graph
 * ============================================================================ */

ls_model_t *ls_model_load(const char *path, const ls_model_opts_t *opts) {
    double t0 = ls_time_ms();
    gguf_file_t *gf = gguf_open(path);
    if (!gf) return NULL;

    ls_model_t *m = (ls_model_t *)calloc(1, sizeof(ls_model_t));
    if (!m) { gguf_close(gf); return NULL; }
    m->gguf = gf;

    int n_threads = (opts && opts->n_threads > 0) ? opts->n_threads : ls_cpu_count();
    m->pool = ls_pool_create(n_threads);

    /* Never reject ANY architecture name! Read purely as informational hint. */
    const char *arch = gguf_kv_as_str(gguf_find_kv(gf, "general.architecture"), "custom");
    const char *mname = gguf_kv_as_str(gguf_find_kv(gf, "general.name"), path);
    snprintf(m->arch_name, sizeof(m->arch_name), "%s", arch);
    snprintf(m->model_name, sizeof(m->model_name), "%s", mname);

    /* 1. Discover global embedding & output tensors */
    static const char *const embd_names[] = {
        "token_embd.weight", "model.embed_tokens.weight", "transformer.wte.weight",
        "wte.weight", "embed_tokens.weight", "tok_embeddings.weight", "embeddings.word_embeddings.weight", NULL
    };
    static const char *const pos_names[] = {
        "position_embd.weight", "transformer.wpe.weight", "wpe.weight",
        "embeddings.position_embeddings.weight", NULL
    };
    static const char *const out_norm_w_names[] = {
        "output_norm.weight", "model.norm.weight", "transformer.ln_f.weight",
        "ln_f.weight", "norm.weight", "final_layernorm.weight", NULL
    };
    static const char *const out_norm_b_names[] = {
        "output_norm.bias", "model.norm.bias", "transformer.ln_f.bias",
        "ln_f.bias", "norm.bias", "final_layernorm.bias", NULL
    };
    static const char *const out_w_names[] = {
        "output.weight", "lm_head.weight", "head.weight", NULL
    };
    static const char *const out_b_names[] = {
        "output.bias", "lm_head.bias", "head.bias", NULL
    };

    m->tok_embd = find_any_global(gf, embd_names);
    if (!m->tok_embd) {
        /* Last-resort fallback: pick the largest 2D tensor with vocab-like shape */
        for (uint64_t i = 0; i < gf->n_tensors; i++) {
            if (gf->tensors[i].n_dims == 2 && str_contains_ci(gf->tensors[i].name, "emb")) {
                m->tok_embd = &gf->tensors[i];
                break;
            }
        }
    }
    if (!m->tok_embd) {
        LS_ERR("Could not locate any token embedding tensor in GGUF.");
        ls_model_free(m);
        return NULL;
    }

    m->pos_embd   = find_any_global(gf, pos_names);
    m->out_weight = find_any_global(gf, out_w_names);
    m->out_bias   = load_tensor_f32(find_any_global(gf, out_b_names));
    if (!m->out_weight) {
        m->out_weight = m->tok_embd;
        m->tied_embeddings = true;
    }

    /* 2. Infer global dimensions (metadata + tensor-shape fallback!) */
    m->d_model    = (int)gguf_get_i64(gf, arch, "embedding_length", (int64_t)m->tok_embd->ne[0]);
    if (m->d_model <= 0) m->d_model = (int)m->tok_embd->ne[0];
    m->vocab_size = (int)m->tok_embd->ne[1];
    if (m->out_weight && (int)m->out_weight->ne[1] > 0) {
        m->vocab_size = (int)m->out_weight->ne[1];
    }

    int discovered_layers = 0;
    discover_layers_from_tensors(gf, m->layer_prefix, sizeof(m->layer_prefix), &discovered_layers);
    int meta_layers = (int)gguf_get_i64(gf, arch, "block_count", 0);
    m->n_layers = (discovered_layers > 0) ? discovered_layers : meta_layers;
    if (meta_layers > 0 && meta_layers < m->n_layers) m->n_layers = meta_layers;

    m->n_ctx_train = (int)gguf_get_i64(gf, arch, "context_length", 2048);
    if (m->n_ctx_train <= 0) m->n_ctx_train = 2048;
    int req_ctx = (opts && opts->n_ctx > 0) ? opts->n_ctx : LS_MIN(m->n_ctx_train, 4096);
    if (m->pos_embd && req_ctx > (int)m->pos_embd->ne[1]) req_ctx = (int)m->pos_embd->ne[1];
    m->n_ctx = req_ctx;

    /* 3. Hyperparameters (discovered architecture-agnostically) */
    const gguf_kv_t *kv_rms = gguf_find_kv_any(gf, arch, "attention.layer_norm_rms_epsilon");
    const gguf_kv_t *kv_ln  = gguf_find_kv_any(gf, arch, "attention.layer_norm_epsilon");
    m->rms_eps = (float)gguf_kv_as_f64(kv_rms, 1e-5);
    m->ln_eps  = (float)gguf_kv_as_f64(kv_ln,  1e-5);
    bool global_prefer_ln = (kv_ln != NULL && kv_rms == NULL);

    /* Detect norm weight offset (e.g. Gemma/Gemma2/Gemma3 store w-1 in some conversions,
     * note llama.cpp GGUF converter already adds +1.0f to Gemma norm weights in GGUF!
     * So default offset is 0.0f unless metadata explicitly specifies norm_weight_offset or CLI override) */
    m->norm_weight_offset = (float)gguf_get_f64(gf, arch, "norm_weight_offset", 0.0);
    if (opts && !isnan(opts->norm_offset_override)) {
        m->norm_weight_offset = opts->norm_offset_override;
    }

    /* Embedding scale: check explicit metadata first, then Gemma sqrt(d_model) rule */
    const gguf_kv_t *kv_escale = gguf_find_kv_any(gf, arch, "embedding_scale");
    if (kv_escale) {
        m->embed_scale = (float)gguf_kv_as_f64(kv_escale, 1.0);
    } else if (str_contains_ci(arch, "gemma")) {
        m->embed_scale = sqrtf((float)m->d_model);
    } else {
        m->embed_scale = 1.0f;
    }

    m->final_logit_softcap = (float)gguf_get_f64(gf, arch, "final_logit_softcapping", 0.0);
    m->alibi_max_bias      = (float)gguf_get_f64(gf, arch, "attention.max_alibi_bias", 0.0);

    /* RoPE settings */
    m->rope_freq_base  = (float)gguf_get_f64(gf, arch, "rope.freq_base", 10000.0);
    double scale_factor = gguf_get_f64(gf, arch, "rope.scaling.factor", 1.0);
    m->rope_freq_scale = (scale_factor > 0.0) ? (float)(1.0 / scale_factor) : 1.0f;
    m->rope_dim        = (int)gguf_get_i64(gf, arch, "rope.dimension_count", 0);
    /* Disable RoPE automatically if learned position embeddings or ALiBi exist without explicit RoPE metadata */
    bool has_rope_meta = (gguf_find_kv_any(gf, arch, "rope.freq_base") != NULL ||
                          gguf_find_kv_any(gf, arch, "rope.dimension_count") != NULL);
    m->use_rope = (m->pos_embd == NULL && m->alibi_max_bias <= 0.0f) || has_rope_meta;

    /* RoPE style (interleaved vs NeoX split-half) */
    const char *rope_type_str = gguf_get_str(gf, arch, "rope.type", NULL);
    if (opts && opts->rope_style_override >= 0) {
        m->rope_neox = (opts->rope_style_override == 1);
    } else if (rope_type_str) {
        m->rope_neox = str_contains_ci(rope_type_str, "neox");
    } else {
        /* Well-known NeoX split-half families; default interleaved for standard GGUF */
        m->rope_neox = str_contains_ci(arch, "qwen") || str_contains_ci(arch, "gemma") ||
                       str_contains_ci(arch, "phi")  || str_contains_ci(arch, "neox")  ||
                       str_contains_ci(arch, "stablelm") || str_contains_ci(arch, "starcoder") ||
                       str_contains_ci(arch, "olmo") || str_contains_ci(arch, "cohere") ||
                       str_contains_ci(arch, "command") || str_contains_ci(arch, "gptj") ||
                       str_contains_ci(arch, "smollm3") || str_contains_ci(arch, "internlm");
    }

    /* Output norm */
    init_norm_op(&m->out_norm,
                 find_any_global(gf, out_norm_w_names),
                 find_any_global(gf, out_norm_b_names),
                 global_prefer_ln, m->rms_eps, m->ln_eps, m->norm_weight_offset);

    /* Global defaults for head counts / MoE / sliding window */
    int def_n_heads    = (int)gguf_get_i64(gf, arch, "attention.head_count", 0);
    int def_n_kv_heads = (int)gguf_get_i64(gf, arch, "attention.head_count_kv", def_n_heads);
    int def_key_len    = (int)gguf_get_i64(gf, arch, "attention.key_length", 0);
    int def_val_len    = (int)gguf_get_i64(gf, arch, "attention.value_length", def_key_len);
    int def_win        = (int)gguf_get_i64(gf, arch, "attention.sliding_window", 0);
    float def_attn_cap = (float)gguf_get_f64(gf, arch, "attn_logit_softcapping", 0.0);
    int def_n_exp      = (int)gguf_get_i64(gf, arch, "expert_count", 0);
    int def_n_exp_used = (int)gguf_get_i64(gf, arch, "expert_used_count", 2);
    int def_ssm_conv   = (int)gguf_get_i64(gf, arch, "ssm.conv_kernel", 4);
    int def_ssm_state  = (int)gguf_get_i64(gf, arch, "ssm.state_size", 16);
    int def_ssm_inner  = (int)gguf_get_i64(gf, arch, "ssm.inner_size", m->d_model * 2);
    int def_ssm_dtrank = (int)gguf_get_i64(gf, arch, "ssm.time_step_rank", 0);

    const gguf_kv_t *kv_head_arr    = gguf_find_kv_any(gf, arch, "attention.head_count");
    const gguf_kv_t *kv_head_kv_arr = gguf_find_kv_any(gf, arch, "attention.head_count_kv");

    /* Activation hint */
    const char *act_meta = gguf_get_str(gf, arch, "feed_forward_activation",
                           gguf_get_str(gf, arch, "activation", NULL));

    /* 4. Per-Layer Heterogeneous Graph Discovery */
    m->layers = (ls_layer_t *)calloc((size_t)(m->n_layers > 0 ? m->n_layers : 1), sizeof(ls_layer_t));
    m->max_d_ff = m->d_model;
    m->max_q_dim = m->d_model;
    m->max_kv_dim = m->d_model;

    /* Common alias lists per tensor role */
    static const char *const s_attn_norm_w[] = { "attn_norm.weight", "input_layernorm.weight", "ln_1.weight", "attention_norm.weight", NULL };
    static const char *const s_attn_norm_b[] = { "attn_norm.bias", "input_layernorm.bias", "ln_1.bias", "attention_norm.bias", NULL };
    static const char *const s_post_attn_w[] = { "post_attention_norm.weight", "post_attn_norm.weight", NULL };
    static const char *const s_post_attn_b[] = { "post_attention_norm.bias", "post_attn_norm.bias", NULL };
    static const char *const s_ffn_norm_w[]  = { "ffn_norm.weight", "post_attention_layernorm.weight", "ln_2.weight", "mlp_norm.weight", NULL };
    static const char *const s_ffn_norm_b[]  = { "ffn_norm.bias", "post_attention_layernorm.bias", "ln_2.bias", "mlp_norm.bias", NULL };
    static const char *const s_post_ffn_w[]  = { "post_ffw_norm.weight", "post_ffn_norm.weight", "post_feedforward_layernorm.weight", NULL };
    static const char *const s_post_ffn_b[]  = { "post_ffw_norm.bias", "post_ffn_norm.bias", "post_feedforward_layernorm.bias", NULL };

    static const char *const s_wq[]    = { "attn_q.weight", "self_attn.q_proj.weight", "attention.wq.weight", NULL };
    static const char *const s_bq[]    = { "attn_q.bias",   "self_attn.q_proj.bias",   "attention.wq.bias", NULL };
    static const char *const s_wk[]    = { "attn_k.weight", "self_attn.k_proj.weight", "attention.wk.weight", NULL };
    static const char *const s_bk[]    = { "attn_k.bias",   "self_attn.k_proj.bias",   "attention.wk.bias", NULL };
    static const char *const s_wv[]    = { "attn_v.weight", "self_attn.v_proj.weight", "attention.wv.weight", NULL };
    static const char *const s_bv[]    = { "attn_v.bias",   "self_attn.v_proj.bias",   "attention.wv.bias", NULL };
    static const char *const s_wqkv[]  = { "attn_qkv.weight", "self_attn.qkv_proj.weight", "attn.c_attn.weight", "attention.query_key_value.weight", NULL };
    static const char *const s_bqkv[]  = { "attn_qkv.bias",   "self_attn.qkv_proj.bias",   "attn.c_attn.bias",   "attention.query_key_value.bias", NULL };
    static const char *const s_wo[]    = { "attn_output.weight", "self_attn.o_proj.weight", "attention.wo.weight", "attn.c_proj.weight", NULL };
    static const char *const s_bo[]    = { "attn_output.bias",   "self_attn.o_proj.bias",   "attention.wo.bias",   "attn.c_proj.bias", NULL };
    static const char *const s_qn_w[]  = { "attn_q_norm.weight", "self_attn.q_norm.weight", NULL };
    static const char *const s_qn_b[]  = { "attn_q_norm.bias",   "self_attn.q_norm.bias", NULL };
    static const char *const s_kn_w[]  = { "attn_k_norm.weight", "self_attn.k_norm.weight", NULL };
    static const char *const s_kn_b[]  = { "attn_k_norm.bias",   "self_attn.k_norm.bias", NULL };

    static const char *const s_ssm_in[]   = { "ssm_in.weight", "mixer.in_proj.weight", NULL };
    static const char *const s_ssm_conv[] = { "ssm_conv1d.weight", "mixer.conv1d.weight", NULL };
    static const char *const s_ssm_cb[]   = { "ssm_conv1d.bias", "mixer.conv1d.bias", NULL };
    static const char *const s_ssm_x[]    = { "ssm_x.weight", "mixer.x_proj.weight", NULL };
    static const char *const s_ssm_dt[]   = { "ssm_dt.weight", "mixer.dt_proj.weight", NULL };
    static const char *const s_ssm_dtb[]  = { "ssm_dt.bias", "mixer.dt_proj.bias", NULL };
    static const char *const s_ssm_a[]    = { "ssm_a", "ssm_a.weight", "mixer.A_log", NULL };
    static const char *const s_ssm_d[]    = { "ssm_d", "ssm_d.weight", "mixer.D", NULL };
    static const char *const s_ssm_out[]  = { "ssm_out.weight", "mixer.out_proj.weight", NULL };
    static const char *const s_ssm_norm[] = { "ssm_norm.weight", "mixer.norm.weight", NULL };

    static const char *const s_wgate[]   = { "ffn_gate.weight", "mlp.gate_proj.weight", "feed_forward.w1.weight", NULL };
    static const char *const s_bgate[]   = { "ffn_gate.bias",   "mlp.gate_proj.bias", NULL };
    static const char *const s_wup[]     = { "ffn_up.weight",   "mlp.up_proj.weight",   "feed_forward.w3.weight", "mlp.c_fc.weight", NULL };
    static const char *const s_bup[]     = { "ffn_up.bias",     "mlp.up_proj.bias",     "mlp.c_fc.bias", NULL };
    static const char *const s_wdown[]   = { "ffn_down.weight", "mlp.down_proj.weight", "feed_forward.w2.weight", "mlp.c_proj.weight", NULL };
    static const char *const s_bdown[]   = { "ffn_down.bias",   "mlp.down_proj.bias",   "mlp.c_proj.bias", NULL };
    static const char *const s_wgup[]    = { "ffn_gate_up.weight", "mlp.gate_up_proj.weight", NULL };
    static const char *const s_bgup[]    = { "ffn_gate_up.bias",   "mlp.gate_up_proj.bias", NULL };

    static const char *const s_router[]      = { "ffn_gate_inp.weight", "block_sparse_moe.gate.weight", "mlp.gate.weight", NULL };
    static const char *const s_router_b[]    = { "ffn_gate_inp.bias", NULL };
    static const char *const s_exp_pb[]      = { "exp_probs_b.bias", "exp_probs_b", NULL };
    static const char *const s_gate_exps[]   = { "ffn_gate_exps.weight", NULL };
    static const char *const s_up_exps[]     = { "ffn_up_exps.weight", NULL };
    static const char *const s_down_exps[]   = { "ffn_down_exps.weight", NULL };
    static const char *const s_gup_exps[]    = { "ffn_gate_up_exps.weight", NULL };
    static const char *const s_gate_shexp[]  = { "ffn_gate_shexp.weight", NULL };
    static const char *const s_up_shexp[]    = { "ffn_up_shexp.weight", NULL };
    static const char *const s_down_shexp[]  = { "ffn_down_shexp.weight", NULL };
    static const char *const s_ginp_shexp[]  = { "ffn_gate_inp_shexp.weight", NULL };

    for (int l = 0; l < m->n_layers; l++) {
        ls_layer_t *ly = &m->layers[l];
        ly->layer_idx = l;

        /* Norms */
        init_norm_op(&ly->attn_norm,
                     find_layer_tensor(gf, m->layer_prefix, l, s_attn_norm_w),
                     find_layer_tensor(gf, m->layer_prefix, l, s_attn_norm_b),
                     global_prefer_ln, m->rms_eps, m->ln_eps, m->norm_weight_offset);
        init_norm_op(&ly->post_attn_norm,
                     find_layer_tensor(gf, m->layer_prefix, l, s_post_attn_w),
                     find_layer_tensor(gf, m->layer_prefix, l, s_post_attn_b),
                     false, m->rms_eps, m->ln_eps, m->norm_weight_offset);
        init_norm_op(&ly->ffn_norm,
                     find_layer_tensor(gf, m->layer_prefix, l, s_ffn_norm_w),
                     find_layer_tensor(gf, m->layer_prefix, l, s_ffn_norm_b),
                     global_prefer_ln, m->rms_eps, m->ln_eps, m->norm_weight_offset);
        init_norm_op(&ly->post_ffn_norm,
                     find_layer_tensor(gf, m->layer_prefix, l, s_post_ffn_w),
                     find_layer_tensor(gf, m->layer_prefix, l, s_post_ffn_b),
                     false, m->rms_eps, m->ln_eps, m->norm_weight_offset);

        /* Sequence Mixer Discovery */
        ly->wq   = find_layer_tensor(gf, m->layer_prefix, l, s_wq);
        ly->wk   = find_layer_tensor(gf, m->layer_prefix, l, s_wk);
        ly->wv   = find_layer_tensor(gf, m->layer_prefix, l, s_wv);
        ly->wqkv = find_layer_tensor(gf, m->layer_prefix, l, s_wqkv);
        ly->wo   = find_layer_tensor(gf, m->layer_prefix, l, s_wo);

        ly->ssm_in = find_layer_tensor(gf, m->layer_prefix, l, s_ssm_in);

        /* Per-layer head count (supports heterogeneous per-layer arrays like Gemma2/Nemotron!) */
        int l_n_heads = def_n_heads;
        if (kv_head_arr && kv_head_arr->type == GGUF_TYPE_ARRAY && (uint64_t)l < kv_head_arr->val.arr.count &&
            kv_head_arr->val.arr.elem_type == GGUF_TYPE_UINT32) {
            l_n_heads = (int)((const uint32_t *)kv_head_arr->val.arr.data)[l];
        }
        int l_n_kv_heads = def_n_kv_heads;
        if (kv_head_kv_arr && kv_head_kv_arr->type == GGUF_TYPE_ARRAY && (uint64_t)l < kv_head_kv_arr->val.arr.count &&
            kv_head_kv_arr->val.arr.elem_type == GGUF_TYPE_UINT32) {
            l_n_kv_heads = (int)((const uint32_t *)kv_head_kv_arr->val.arr.data)[l];
        }

        if (ly->wq && ly->wk && ly->wv) {
            ly->mixer_type = LS_MIXER_ATTN_SEPARATE;
            ly->bq = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bq));
            ly->bk = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bk));
            ly->bv = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bv));
            ly->bo = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bo));

            ly->q_dim = (int)ly->wq->ne[1];
            ly->k_dim = (int)ly->wk->ne[1];
            ly->v_dim = (int)ly->wv->ne[1];

            /* Infer head geometry even if metadata omitted head_count! */
            const gguf_tensor_t *qn_w = find_layer_tensor(gf, m->layer_prefix, l, s_qn_w);
            const gguf_tensor_t *kn_w = find_layer_tensor(gf, m->layer_prefix, l, s_kn_w);
            init_norm_op(&ly->q_norm, qn_w, find_layer_tensor(gf, m->layer_prefix, l, s_qn_b), false, m->rms_eps, m->ln_eps, m->norm_weight_offset);
            init_norm_op(&ly->k_norm, kn_w, find_layer_tensor(gf, m->layer_prefix, l, s_kn_b), false, m->rms_eps, m->ln_eps, m->norm_weight_offset);

            if (l_n_heads <= 0) {
                if (def_key_len > 0) l_n_heads = ly->q_dim / def_key_len;
                else if (qn_w && (int)qn_w->ne[0] < ly->q_dim) l_n_heads = ly->q_dim / (int)qn_w->ne[0];
                else l_n_heads = (ly->q_dim >= 64) ? (ly->q_dim / 64) : 1;
            }
            if (l_n_heads <= 0) l_n_heads = 1;
            ly->n_heads = l_n_heads;
            ly->head_dim = (def_key_len > 0 && ly->q_dim == l_n_heads * def_key_len) ? def_key_len : (ly->q_dim / ly->n_heads);
            if (ly->head_dim <= 0) ly->head_dim = ly->q_dim;
            ly->n_kv_heads = (l_n_kv_heads > 0 && ly->k_dim == l_n_kv_heads * ly->head_dim)
                             ? l_n_kv_heads : (ly->k_dim / ly->head_dim);
            if (ly->n_kv_heads <= 0) ly->n_kv_heads = 1;
            ly->v_head_dim = (def_val_len > 0 && ly->v_dim == ly->n_kv_heads * def_val_len)
                             ? def_val_len : (ly->v_dim / ly->n_kv_heads);
            if (ly->v_head_dim <= 0) ly->v_head_dim = ly->head_dim;

            ly->attn_scale = 1.0f / sqrtf((float)ly->head_dim);
            float query_pre_scalar = (float)gguf_get_f64(gf, arch, "attention.query_pre_attn_scalar", 0.0);
            if (query_pre_scalar > 0.0f) ly->attn_scale = 1.0f / sqrtf(query_pre_scalar);
            ly->attn_softcap = def_attn_cap;
            ly->sliding_window = def_win;
            m->n_attn_layers++;
        } else if (ly->wqkv) {
            ly->mixer_type = LS_MIXER_ATTN_FUSED_QKV;
            ly->bqkv = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bqkv));
            ly->bo   = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bo));
            int total_qkv = (int)ly->wqkv->ne[1];

            init_norm_op(&ly->q_norm, find_layer_tensor(gf, m->layer_prefix, l, s_qn_w),
                         find_layer_tensor(gf, m->layer_prefix, l, s_qn_b), false, m->rms_eps, m->ln_eps, m->norm_weight_offset);
            init_norm_op(&ly->k_norm, find_layer_tensor(gf, m->layer_prefix, l, s_kn_w),
                         find_layer_tensor(gf, m->layer_prefix, l, s_kn_b), false, m->rms_eps, m->ln_eps, m->norm_weight_offset);

            if (l_n_heads <= 0) l_n_heads = (m->d_model >= 64) ? (m->d_model / 64) : 1;
            if (l_n_kv_heads <= 0) l_n_kv_heads = l_n_heads;
            int hd = (def_key_len > 0) ? def_key_len : (total_qkv / (l_n_heads + 2 * l_n_kv_heads));
            if (hd <= 0) hd = m->d_model / l_n_heads;
            ly->n_heads    = l_n_heads;
            ly->n_kv_heads = l_n_kv_heads;
            ly->head_dim   = hd;
            ly->v_head_dim = hd;
            ly->q_dim      = l_n_heads * hd;
            ly->k_dim      = l_n_kv_heads * hd;
            ly->v_dim      = l_n_kv_heads * hd;
            if (ly->q_dim + ly->k_dim + ly->v_dim != total_qkv && total_qkv % 3 == 0) {
                ly->q_dim = ly->k_dim = ly->v_dim = total_qkv / 3;
                ly->n_kv_heads = ly->n_heads;
                ly->head_dim = ly->v_head_dim = ly->q_dim / ly->n_heads;
            }
            ly->attn_scale = 1.0f / sqrtf((float)ly->head_dim);
            ly->attn_softcap = def_attn_cap;
            ly->sliding_window = def_win;
            m->n_attn_layers++;
        } else if (ly->ssm_in) {
            ly->mixer_type = LS_MIXER_SSM;
            ly->ssm_x   = find_layer_tensor(gf, m->layer_prefix, l, s_ssm_x);
            ly->ssm_dt  = find_layer_tensor(gf, m->layer_prefix, l, s_ssm_dt);
            ly->ssm_out = find_layer_tensor(gf, m->layer_prefix, l, s_ssm_out);
            const gguf_tensor_t *t_conv = find_layer_tensor(gf, m->layer_prefix, l, s_ssm_conv);
            ly->ssm_conv1d_w = load_tensor_f32(t_conv);
            ly->ssm_conv1d_b = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_ssm_cb));
            ly->ssm_dt_b     = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_ssm_dtb));
            const gguf_tensor_t *t_a = find_layer_tensor(gf, m->layer_prefix, l, s_ssm_a);
            ly->ssm_a        = load_tensor_f32(t_a);
            ly->ssm_d        = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_ssm_d));
            init_norm_op(&ly->ssm_norm, find_layer_tensor(gf, m->layer_prefix, l, s_ssm_norm),
                         NULL, false, m->rms_eps, m->ln_eps, 0.0f);

            ly->ssm_d_inner = ly->ssm_out ? (int)ly->ssm_out->ne[0] : (int)(ly->ssm_in->ne[1] / 2);
            if (ly->ssm_d_inner <= 0) ly->ssm_d_inner = def_ssm_inner;
            ly->ssm_d_conv  = t_conv ? (int)t_conv->ne[0] : def_ssm_conv;
            ly->ssm_d_state = t_a ? (int)t_a->ne[0] : def_ssm_state;
            ly->ssm_dt_rank = ly->ssm_dt ? (int)ly->ssm_dt->ne[0] :
                              (def_ssm_dtrank > 0 ? def_ssm_dtrank : (ly->ssm_d_inner / 16));
            m->n_ssm_layers++;
            m->state.has_recurrent_layers = true;
        } else {
            /* Generic fallback: scan for any 2D square matrix belonging to this layer */
            char lpref[96];
            snprintf(lpref, sizeof(lpref), "%s%d.", m->layer_prefix, l);
            size_t plen = strlen(lpref);
            for (uint64_t ti = 0; ti < gf->n_tensors; ti++) {
                const gguf_tensor_t *t = &gf->tensors[ti];
                if (strncmp(t->name, lpref, plen) == 0 && t->n_dims == 2 &&
                    (int)t->ne[0] == m->d_model && (int)t->ne[1] == m->d_model &&
                    !str_contains_ci(t->name, "ffn") && !str_contains_ci(t->name, "mlp")) {
                    ly->mixer_type = LS_MIXER_GENERIC_LINEAR;
                    ly->generic_w = t;
                    m->n_generic_layers++;
                    break;
                }
            }
        }

        if (ly->q_dim > m->max_q_dim) m->max_q_dim = ly->q_dim;
        if (ly->k_dim > m->max_kv_dim) m->max_kv_dim = ly->k_dim;
        if (ly->v_dim > m->max_kv_dim) m->max_kv_dim = ly->v_dim;
        if (ly->ssm_d_inner * 2 > m->max_q_dim) m->max_q_dim = ly->ssm_d_inner * 2;

        /* Channel Mixer (FFN / MoE) Discovery */
        ly->w_router    = find_layer_tensor(gf, m->layer_prefix, l, s_router);
        ly->w_gate_exps = find_layer_tensor(gf, m->layer_prefix, l, s_gate_exps);
        ly->w_up_exps   = find_layer_tensor(gf, m->layer_prefix, l, s_up_exps);
        ly->w_down_exps = find_layer_tensor(gf, m->layer_prefix, l, s_down_exps);
        ly->w_gate_up_exps = find_layer_tensor(gf, m->layer_prefix, l, s_gup_exps);

        ly->w_gate    = find_layer_tensor(gf, m->layer_prefix, l, s_wgate);
        ly->w_up      = find_layer_tensor(gf, m->layer_prefix, l, s_wup);
        ly->w_down    = find_layer_tensor(gf, m->layer_prefix, l, s_wdown);
        ly->w_gate_up = find_layer_tensor(gf, m->layer_prefix, l, s_wgup);

        /* Detect MoE first */
        if (ly->w_router && (ly->w_down_exps != NULL)) {
            ly->ffn_type = LS_FFN_MOE_PACKED;
            ly->b_router = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_router_b));
            ly->exp_probs_b = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_exp_pb));
            ly->n_experts = (int)ly->w_router->ne[1];
            if (ly->w_down_exps->n_dims >= 3 && (int)ly->w_down_exps->ne[2] > 0) {
                ly->n_experts = (int)ly->w_down_exps->ne[2];
            }
            if (ly->n_experts <= 0) ly->n_experts = def_n_exp;
            ly->n_experts_used = LS_MIN(def_n_exp_used > 0 ? def_n_exp_used : 2, ly->n_experts);
            ly->d_ff = (int)ly->w_down_exps->ne[0];
            ly->moe_norm_weights = (gguf_get_i64(gf, arch, "expert_weights_norm", 1) != 0);
            ly->moe_sigmoid_gating = (gguf_get_i64(gf, arch, "expert_gating_func", 1) == 2);
            m->n_moe_layers++;
        } else if (ly->w_router) {
            /* Check for per-expert split tensors: ffn_gate.0.weight ... */
            int found_exps = 0;
            int max_e = (def_n_exp > 0 && def_n_exp <= LS_MAX_EXPERTS) ? def_n_exp : (int)ly->w_router->ne[1];
            if (max_e > LS_MAX_EXPERTS) max_e = LS_MAX_EXPERTS;
            for (int e = 0; e < max_e; e++) {
                char sg[64], su[64], sd[64];
                snprintf(sg, sizeof(sg), "ffn_gate.%d.weight", e);
                snprintf(su, sizeof(su), "ffn_up.%d.weight", e);
                snprintf(sd, sizeof(sd), "ffn_down.%d.weight", e);
                const char *ag[] = { sg, NULL }, *au[] = { su, NULL }, *ad[] = { sd, NULL };
                ly->w_gate_exp[e] = find_layer_tensor(gf, m->layer_prefix, l, ag);
                ly->w_up_exp[e]   = find_layer_tensor(gf, m->layer_prefix, l, au);
                ly->w_down_exp[e] = find_layer_tensor(gf, m->layer_prefix, l, ad);
                if (ly->w_up_exp[e] && ly->w_down_exp[e]) found_exps++;
                else break;
            }
            if (found_exps > 0) {
                ly->ffn_type = LS_FFN_MOE_SPLIT;
                ly->b_router = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_router_b));
                ly->n_experts = found_exps;
                ly->n_experts_used = LS_MIN(def_n_exp_used > 0 ? def_n_exp_used : 2, found_exps);
                ly->d_ff = (int)ly->w_down_exp[0]->ne[0];
                ly->moe_norm_weights = true;
                m->n_moe_layers++;
            }
        }

        /* Shared expert detection */
        ly->w_gate_shexp = find_layer_tensor(gf, m->layer_prefix, l, s_gate_shexp);
        ly->w_up_shexp   = find_layer_tensor(gf, m->layer_prefix, l, s_up_shexp);
        ly->w_down_shexp = find_layer_tensor(gf, m->layer_prefix, l, s_down_shexp);
        ly->w_gate_inp_shexp = find_layer_tensor(gf, m->layer_prefix, l, s_ginp_shexp);
        if (ly->w_up_shexp && ly->w_down_shexp) {
            ly->has_shared_expert = true;
            ly->d_ff_shared = (int)ly->w_down_shexp->ne[0];
            if (ly->d_ff_shared > m->max_d_ff) m->max_d_ff = ly->d_ff_shared;
        }

        /* Dense FFN Discovery */
        if (ly->ffn_type == LS_FFN_NONE) {
            if (ly->w_gate && ly->w_up && ly->w_down) {
                ly->ffn_type = LS_FFN_GATED;
                ly->d_ff = (int)ly->w_down->ne[0];
                ly->b_gate = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bgate));
                ly->b_up   = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bup));
                ly->b_down = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bdown));
                m->n_dense_ffn_layers++;
            } else if (ly->w_gate_up && ly->w_down) {
                ly->ffn_type = LS_FFN_FUSED_GATE_UP;
                ly->d_ff = (int)ly->w_down->ne[0];
                ly->b_gate_up = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bgup));
                ly->b_down    = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bdown));
                m->n_dense_ffn_layers++;
            } else if (ly->w_up && ly->w_down) {
                /* Auto-detect Phi-3 style fused gate+up stored under `ffn_up.weight` with 2*d_ff rows! */
                if ((int)ly->w_up->ne[1] == 2 * (int)ly->w_down->ne[0]) {
                    ly->ffn_type  = LS_FFN_FUSED_GATE_UP;
                    ly->w_gate_up = ly->w_up;
                    ly->b_gate_up = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bup));
                    ly->b_down    = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bdown));
                    ly->d_ff      = (int)ly->w_down->ne[0];
                } else {
                    ly->ffn_type = LS_FFN_MLP;
                    ly->d_ff     = (int)ly->w_down->ne[0];
                    ly->b_up     = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bup));
                    ly->b_down   = load_tensor_f32(find_layer_tensor(gf, m->layer_prefix, l, s_bdown));
                }
                m->n_dense_ffn_layers++;
            }
        }

        /* Activation selection */
        if (act_meta) {
            if (str_contains_ci(act_meta, "gelu")) ly->ffn_act = LS_ACT_GELU;
            else if (str_contains_ci(act_meta, "relu2") || str_contains_ci(act_meta, "squared_relu")) ly->ffn_act = LS_ACT_RELU2;
            else if (str_contains_ci(act_meta, "relu")) ly->ffn_act = LS_ACT_RELU;
            else ly->ffn_act = LS_ACT_SILU;
        } else if (ly->ffn_type == LS_FFN_MLP) {
            ly->ffn_act = LS_ACT_GELU;
        } else if (str_contains_ci(arch, "gemma")) {
            ly->ffn_act = LS_ACT_GELU;
        } else {
            ly->ffn_act = LS_ACT_SILU;
        }

        /* Parallel residual detection (e.g. GPT-J, Phi-2, Cohere, Falcon-7B) */
        if (ly->mixer_type != LS_MIXER_NONE && ly->ffn_type != LS_FFN_NONE &&
            ly->ffn_norm.type == LS_NORM_NONE && ly->post_attn_norm.type == LS_NORM_NONE &&
            ly->attn_norm.type != LS_NORM_NONE) {
            ly->parallel_residual = true;
        }

        if (ly->d_ff > m->max_d_ff) m->max_d_ff = ly->d_ff;
    }

    /* 5. Allocate FP16 KV cache & SSM states */
    m->state.max_seq = m->n_ctx;
    m->state.cur_len = 0;
    m->state.k_cache = (uint16_t **)calloc((size_t)(m->n_layers + 1), sizeof(uint16_t *));
    m->state.v_cache = (uint16_t **)calloc((size_t)(m->n_layers + 1), sizeof(uint16_t *));
    m->state.ssm_conv_state = (float **)calloc((size_t)(m->n_layers + 1), sizeof(float *));
    m->state.ssm_h_state    = (float **)calloc((size_t)(m->n_layers + 1), sizeof(float *));
    m->state.cached_cap = m->n_ctx;
    m->state.cached_tokens = (int32_t *)malloc((size_t)m->n_ctx * sizeof(int32_t));

    for (int l = 0; l < m->n_layers; l++) {
        ls_layer_t *ly = &m->layers[l];
        if (ly->mixer_type == LS_MIXER_ATTN_SEPARATE || ly->mixer_type == LS_MIXER_ATTN_FUSED_QKV) {
            m->state.k_cache[l] = (uint16_t *)ls_aligned_calloc(64, (size_t)m->n_ctx * (size_t)ly->k_dim * sizeof(uint16_t));
            m->state.v_cache[l] = (uint16_t *)ls_aligned_calloc(64, (size_t)m->n_ctx * (size_t)ly->v_dim * sizeof(uint16_t));
        } else if (ly->mixer_type == LS_MIXER_SSM) {
            int conv_hist = LS_MAX(ly->ssm_d_conv - 1, 1);
            m->state.ssm_conv_state[l] = (float *)ls_aligned_calloc(64, (size_t)ly->ssm_d_inner * (size_t)conv_hist * sizeof(float));
            m->state.ssm_h_state[l]    = (float *)ls_aligned_calloc(64, (size_t)ly->ssm_d_inner * (size_t)ly->ssm_d_state * sizeof(float));
        }
    }

    /* 6. Allocate reusable scratch buffers (supports batch prefill up to B=32) */
    m->batch_cap = 32;
    size_t B = (size_t)m->batch_cap;
    int max_qkv_out = LS_MAX(m->max_q_dim + 2 * m->max_kv_dim, m->d_model * 4);
    int max_ffn_buf = LS_MAX(m->max_d_ff * 2, m->d_model * 2);

    m->logits         = (float *)ls_aligned_calloc(64, (size_t)m->vocab_size * sizeof(float));
    m->last_hidden    = (float *)ls_aligned_calloc(64, (size_t)m->d_model * sizeof(float));
    m->scratch_x      = (float *)ls_aligned_calloc(64, B * (size_t)m->d_model * sizeof(float));
    m->scratch_xn     = (float *)ls_aligned_calloc(64, B * (size_t)m->d_model * sizeof(float));
    m->scratch_xn2    = (float *)ls_aligned_calloc(64, B * (size_t)m->d_model * sizeof(float));
    m->scratch_q      = (float *)ls_aligned_calloc(64, B * (size_t)max_qkv_out * sizeof(float));
    m->scratch_k      = (float *)ls_aligned_calloc(64, B * (size_t)LS_MAX(m->max_kv_dim, m->d_model) * sizeof(float));
    m->scratch_v      = (float *)ls_aligned_calloc(64, B * (size_t)LS_MAX(m->max_kv_dim, m->d_model) * sizeof(float));
    m->scratch_attn   = (float *)ls_aligned_calloc(64, B * (size_t)LS_MAX(m->max_q_dim, m->d_model) * sizeof(float));
    m->scratch_ffn1   = (float *)ls_aligned_calloc(64, B * (size_t)max_ffn_buf * sizeof(float));
    m->scratch_ffn2   = (float *)ls_aligned_calloc(64, B * (size_t)max_ffn_buf * sizeof(float));
    m->scratch_ffn3   = (float *)ls_aligned_calloc(64, (size_t)max_ffn_buf * sizeof(float));
    m->scratch_moe_out= (float *)ls_aligned_calloc(64, (size_t)m->d_model * sizeof(float));
    ls_quant_buf_init(&m->qbuf);

    double elapsed = ls_time_ms() - t0;
    LS_LOG("Loaded '%s' in %.1f ms | arch='%s' (agnostic graph compiled) | %d layers (attn:%d ssm:%d moe:%d ffn:%d) | d=%d vocab=%d ctx=%d threads=%d",
           m->model_name, elapsed, m->arch_name, m->n_layers,
           m->n_attn_layers, m->n_ssm_layers, m->n_moe_layers, m->n_dense_ffn_layers,
           m->d_model, m->vocab_size, m->n_ctx, n_threads);

    return m;
}

void ls_model_free(ls_model_t *m) {
    if (!m) return;
    if (m->layers) {
        for (int l = 0; l < m->n_layers; l++) {
            ls_layer_t *ly = &m->layers[l];
            free_norm_op(&ly->attn_norm);
            free_norm_op(&ly->post_attn_norm);
            free_norm_op(&ly->ffn_norm);
            free_norm_op(&ly->post_ffn_norm);
            free_norm_op(&ly->q_norm);
            free_norm_op(&ly->k_norm);
            free_norm_op(&ly->ssm_norm);
            ls_aligned_free(ly->bq); ls_aligned_free(ly->bk); ls_aligned_free(ly->bv);
            ls_aligned_free(ly->bqkv); ls_aligned_free(ly->bo);
            ls_aligned_free(ly->b_gate); ls_aligned_free(ly->b_up);
            ls_aligned_free(ly->b_down); ls_aligned_free(ly->b_gate_up);
            ls_aligned_free(ly->b_router); ls_aligned_free(ly->exp_probs_b);
            ls_aligned_free(ly->ssm_conv1d_w); ls_aligned_free(ly->ssm_conv1d_b);
            ls_aligned_free(ly->ssm_dt_b); ls_aligned_free(ly->ssm_a); ls_aligned_free(ly->ssm_d);
            if (m->state.k_cache) ls_aligned_free(m->state.k_cache[l]);
            if (m->state.v_cache) ls_aligned_free(m->state.v_cache[l]);
            if (m->state.ssm_conv_state) ls_aligned_free(m->state.ssm_conv_state[l]);
            if (m->state.ssm_h_state) ls_aligned_free(m->state.ssm_h_state[l]);
        }
        free(m->layers);
    }
    free(m->state.k_cache);
    free(m->state.v_cache);
    free(m->state.ssm_conv_state);
    free(m->state.ssm_h_state);
    free(m->state.cached_tokens);
    free_norm_op(&m->out_norm);
    ls_aligned_free(m->out_bias);
    ls_aligned_free(m->logits);
    ls_aligned_free(m->last_hidden);
    ls_aligned_free(m->scratch_x);
    ls_aligned_free(m->scratch_xn);
    ls_aligned_free(m->scratch_xn2);
    ls_aligned_free(m->scratch_q);
    ls_aligned_free(m->scratch_k);
    ls_aligned_free(m->scratch_v);
    ls_aligned_free(m->scratch_attn);
    ls_aligned_free(m->scratch_ffn1);
    ls_aligned_free(m->scratch_ffn2);
    ls_aligned_free(m->scratch_ffn3);
    ls_aligned_free(m->scratch_moe_out);
    ls_quant_buf_free(&m->qbuf);
    ls_pool_destroy(m->pool);
    gguf_close(m->gguf);
    free(m);
}

void ls_model_reset_state(ls_model_t *m) {
    if (!m) return;
    m->state.cur_len = 0;
    for (int l = 0; l < m->n_layers; l++) {
        ls_layer_t *ly = &m->layers[l];
        if (m->state.ssm_conv_state[l]) {
            int conv_hist = LS_MAX(ly->ssm_d_conv - 1, 1);
            memset(m->state.ssm_conv_state[l], 0, (size_t)ly->ssm_d_inner * (size_t)conv_hist * sizeof(float));
        }
        if (m->state.ssm_h_state[l]) {
            memset(m->state.ssm_h_state[l], 0, (size_t)ly->ssm_d_inner * (size_t)ly->ssm_d_state * sizeof(float));
        }
    }
}

/* ============================================================================
 * Per-Layer Execution Primitives (Attention, SSM/Mamba, Dense FFN, MoE)
 * ============================================================================ */

static void apply_qk_norm(float *vec, int n_heads, int head_dim, const ls_norm_op_t *norm) {
    if (norm->type == LS_NORM_NONE) return;
    if (norm->dim == head_dim) {
        /* Per-head QK norm (Qwen3, Gemma3) */
        for (int h = 0; h < n_heads; h++) {
            apply_norm_op(vec + h * head_dim, vec + h * head_dim, norm, head_dim);
        }
    } else if (norm->dim == n_heads * head_dim) {
        /* Full-vector QK norm (OLMo2) */
        apply_norm_op(vec, vec, norm, n_heads * head_dim);
    }
}

static void apply_activation(float *x, int n, ls_act_type_t act) {
    switch (act) {
        case LS_ACT_SILU:  ls_vec_silu(x, n);  break;
        case LS_ACT_GELU:  ls_vec_gelu(x, n);  break;
        case LS_ACT_RELU2: ls_vec_relu2(x, n); break;
        case LS_ACT_RELU:  ls_vec_relu(x, n);  break;
    }
}

static void apply_gated_activation(float *dst, const float *gate, const float *up, int n, ls_act_type_t act) {
    switch (act) {
        case LS_ACT_SILU:  ls_vec_mul_silu(dst, gate, up, n);  break;
        case LS_ACT_GELU:  ls_vec_mul_gelu(dst, gate, up, n);  break;
        case LS_ACT_RELU2: ls_vec_mul_relu2(dst, gate, up, n); break;
        case LS_ACT_RELU:
            for (int i = 0; i < n; i++) dst[i] = (gate[i] > 0.0f ? gate[i] : 0.0f) * up[i];
            break;
    }
}

/* Mamba / Selective State Space single-token recurrence */
static void run_ssm_token(ls_model_t *m, const ls_layer_t *ly, const float *in_vec, float *out_vec) {
    const int d_in    = ly->ssm_d_inner;
    const int d_conv  = ly->ssm_d_conv;
    const int d_state = ly->ssm_d_state;
    const int dt_rank = ly->ssm_dt_rank;
    const int l       = ly->layer_idx;

    /* 1. in_proj -> [x_branch (d_in), z_branch (d_in)] */
    float *xz = m->scratch_q; /* size >= 2 * d_in */
    ls_matvec(m->pool, xz, ly->ssm_in, 0, 2 * d_in, in_vec, NULL, false, &m->qbuf);
    float *xb = xz;
    float *zb = xz + d_in;

    /* 2. Causal 1D depthwise convolution with rolling conv_state */
    float *cstate = m->state.ssm_conv_state[l];
    const int hist = LS_MAX(d_conv - 1, 1);
    float *x_conv = m->scratch_attn;

    for (int i = 0; i < d_in; i++) {
        float acc = ly->ssm_conv1d_b ? ly->ssm_conv1d_b[i] : 0.0f;
        const float *cw = ly->ssm_conv1d_w ? (ly->ssm_conv1d_w + i * d_conv) : NULL;
        float *cs = cstate + i * hist;
        if (cw) {
            for (int k = 0; k < hist; k++) acc += cs[k] * cw[k];
            acc += xb[i] * cw[d_conv - 1];
        } else {
            acc += xb[i];
        }
        /* Shift rolling history left and insert current xb[i] */
        for (int k = 0; k < hist - 1; k++) cs[k] = cs[k + 1];
        cs[hist - 1] = xb[i];
        /* SiLU activation */
        x_conv[i] = acc / (1.0f + expf(-acc));
    }

    /* 3. Selective parameters: x_proj(x_conv) -> [dt_raw (dt_rank), B (d_state), C (d_state)] */
    float *x_proj_out = m->scratch_ffn1;
    int x_proj_dim = ly->ssm_x ? (int)ly->ssm_x->ne[1] : (dt_rank + 2 * d_state);
    if (ly->ssm_x) {
        ls_matvec(m->pool, x_proj_out, ly->ssm_x, 0, x_proj_dim, x_conv, NULL, false, &m->qbuf);
    } else {
        memset(x_proj_out, 0, (size_t)x_proj_dim * sizeof(float));
    }
    const float *dt_raw = x_proj_out;
    const float *B_vec  = x_proj_out + dt_rank;
    const float *C_vec  = x_proj_out + dt_rank + d_state;

    /* dt = softplus(dt_proj(dt_raw) + dt_bias) */
    float *dt = m->scratch_ffn2;
    if (ly->ssm_dt) {
        ls_matvec(m->pool, dt, ly->ssm_dt, 0, d_in, dt_raw, ly->ssm_dt_b, false, &m->qbuf);
    } else {
        for (int i = 0; i < d_in; i++) dt[i] = ly->ssm_dt_b ? ly->ssm_dt_b[i] : 0.0f;
    }
    for (int i = 0; i < d_in; i++) {
        float v = dt[i];
        dt[i] = (v > 20.0f) ? v : log1pf(expf(v)); /* softplus */
    }

    /* 4. Selective SSM state recurrence: h = exp(dt * A) * h + dt * B * x_conv; y = C . h + D * x_conv */
    float *hstate = m->state.ssm_h_state[l];
    float *y_ssm  = m->scratch_ffn3;
    for (int i = 0; i < d_in; i++) {
        float dti = dt[i];
        float xi  = x_conv[i];
        float *hi = hstate + (size_t)i * d_state;
        const float *ai = ly->ssm_a ? (ly->ssm_a + (size_t)i * d_state) : NULL;
        float yi = (ly->ssm_d ? ly->ssm_d[i] : 0.0f) * xi;
        for (int s = 0; s < d_state; s++) {
            float a_val = ai ? (-expf(ai[s])) : -1.0f;
            float dA = expf(dti * a_val);
            float dB = dti * B_vec[s];
            hi[s] = dA * hi[s] + dB * xi;
            yi += hi[s] * C_vec[s];
        }
        /* Gated by SiLU(zb) */
        float gz = zb[i] / (1.0f + expf(-zb[i]));
        y_ssm[i] = yi * gz;
    }

    if (ly->ssm_norm.type != LS_NORM_NONE) {
        apply_norm_op(y_ssm, y_ssm, &ly->ssm_norm, d_in);
    }

    /* 5. out_proj -> [d_model] */
    if (ly->ssm_out) {
        ls_matvec(m->pool, out_vec, ly->ssm_out, 0, m->d_model, y_ssm, NULL, false, &m->qbuf);
    } else {
        memcpy(out_vec, y_ssm, (size_t)LS_MIN(d_in, m->d_model) * sizeof(float));
    }
}

/* MoE single-token forward (supports 3D packed experts, split experts, and shared experts!) */
static void run_moe_token(ls_model_t *m, const ls_layer_t *ly, const float *in_vec, float *out_vec) {
    const int n_exp = ly->n_experts;
    const int topk  = ly->n_experts_used;
    const int d_ff  = ly->d_ff;

    float probs[LS_MAX_EXPERTS];
    ls_matvec(NULL, probs, ly->w_router, 0, n_exp, in_vec, ly->b_router, false, &m->qbuf);

    if (ly->moe_sigmoid_gating) {
        for (int e = 0; e < n_exp; e++) probs[e] = 1.0f / (1.0f + expf(-probs[e]));
    } else {
        ls_softmax(probs, n_exp);
    }

    /* Select Top-K experts (using optional routing bias exp_probs_b for selection) */
    int   sel_idx[32];
    float sel_w[32];
    int   k_used = LS_MIN(topk, 32);
    bool  used[LS_MAX_EXPERTS];
    memset(used, 0, (size_t)n_exp * sizeof(bool));

    float w_sum = 0.0f;
    for (int k = 0; k < k_used; k++) {
        int best = -1;
        float best_score = -FLT_MAX;
        for (int e = 0; e < n_exp; e++) {
            if (used[e]) continue;
            float sc = probs[e] + (ly->exp_probs_b ? ly->exp_probs_b[e] : 0.0f);
            if (sc > best_score) { best_score = sc; best = e; }
        }
        if (best < 0) { k_used = k; break; }
        used[best] = true;
        sel_idx[k] = best;
        sel_w[k]   = probs[best];
        w_sum += sel_w[k];
    }
    if (ly->moe_norm_weights && w_sum > 0.0f) {
        for (int k = 0; k < k_used; k++) sel_w[k] /= w_sum;
    }

    memset(out_vec, 0, (size_t)m->d_model * sizeof(float));

    for (int k = 0; k < k_used; k++) {
        int e = sel_idx[k];
        float w = sel_w[k];
        if (ly->ffn_type == LS_FFN_MOE_PACKED) {
            if (ly->w_gate_exps && ly->w_up_exps) {
                ls_matvec(m->pool, m->scratch_ffn1, ly->w_gate_exps, (uint64_t)e * (uint64_t)d_ff, d_ff, in_vec, NULL, false, &m->qbuf);
                ls_matvec(m->pool, m->scratch_ffn2, ly->w_up_exps,   (uint64_t)e * (uint64_t)d_ff, d_ff, in_vec, NULL, false, &m->qbuf);
                apply_gated_activation(m->scratch_ffn1, m->scratch_ffn1, m->scratch_ffn2, d_ff, ly->ffn_act);
            } else if (ly->w_gate_up_exps) {
                ls_matvec(m->pool, m->scratch_ffn1, ly->w_gate_up_exps, (uint64_t)e * (uint64_t)(2 * d_ff), 2 * d_ff, in_vec, NULL, false, &m->qbuf);
                apply_gated_activation(m->scratch_ffn2, m->scratch_ffn1, m->scratch_ffn1 + d_ff, d_ff, ly->ffn_act);
                memcpy(m->scratch_ffn1, m->scratch_ffn2, (size_t)d_ff * sizeof(float));
            } else if (ly->w_up_exps) {
                ls_matvec(m->pool, m->scratch_ffn1, ly->w_up_exps, (uint64_t)e * (uint64_t)d_ff, d_ff, in_vec, NULL, false, &m->qbuf);
                apply_activation(m->scratch_ffn1, d_ff, ly->ffn_act);
            }
            ls_matvec(m->pool, m->scratch_moe_out, ly->w_down_exps, (uint64_t)e * (uint64_t)m->d_model, m->d_model, m->scratch_ffn1, NULL, false, &m->qbuf);
        } else {
            if (ly->w_gate_exp[e] && ly->w_up_exp[e]) {
                ls_matvec(m->pool, m->scratch_ffn1, ly->w_gate_exp[e], 0, d_ff, in_vec, NULL, false, &m->qbuf);
                ls_matvec(m->pool, m->scratch_ffn2, ly->w_up_exp[e],   0, d_ff, in_vec, NULL, false, &m->qbuf);
                apply_gated_activation(m->scratch_ffn1, m->scratch_ffn1, m->scratch_ffn2, d_ff, ly->ffn_act);
            } else {
                ls_matvec(m->pool, m->scratch_ffn1, ly->w_up_exp[e], 0, d_ff, in_vec, NULL, false, &m->qbuf);
                apply_activation(m->scratch_ffn1, d_ff, ly->ffn_act);
            }
            ls_matvec(m->pool, m->scratch_moe_out, ly->w_down_exp[e], 0, m->d_model, m->scratch_ffn1, NULL, false, &m->qbuf);
        }
        for (int i = 0; i < m->d_model; i++) out_vec[i] += w * m->scratch_moe_out[i];
    }

    /* Optional shared expert (DeepSeek-MoE / Qwen2-MoE) */
    if (ly->has_shared_expert) {
        int ds = ly->d_ff_shared;
        if (ly->w_gate_shexp) {
            ls_matvec(m->pool, m->scratch_ffn1, ly->w_gate_shexp, 0, ds, in_vec, NULL, false, &m->qbuf);
            ls_matvec(m->pool, m->scratch_ffn2, ly->w_up_shexp,   0, ds, in_vec, NULL, false, &m->qbuf);
            apply_gated_activation(m->scratch_ffn1, m->scratch_ffn1, m->scratch_ffn2, ds, ly->ffn_act);
        } else {
            ls_matvec(m->pool, m->scratch_ffn1, ly->w_up_shexp, 0, ds, in_vec, NULL, false, &m->qbuf);
            apply_activation(m->scratch_ffn1, ds, ly->ffn_act);
        }
        ls_matvec(m->pool, m->scratch_moe_out, ly->w_down_shexp, 0, m->d_model, m->scratch_ffn1, NULL, false, &m->qbuf);
        float sh_gate = 1.0f;
        if (ly->w_gate_inp_shexp) {
            float g = 0.0f;
            ls_matvec(NULL, &g, ly->w_gate_inp_shexp, 0, 1, in_vec, NULL, false, &m->qbuf);
            sh_gate = 1.0f / (1.0f + expf(-g));
        }
        for (int i = 0; i < m->d_model; i++) out_vec[i] += sh_gate * m->scratch_moe_out[i];
    }
}

/* ============================================================================
 * Batched Forward Pass (B = 1 for Decode, B > 1 for High-Speed Prompt Prefill!)
 * ============================================================================ */

static bool ls_model_eval_chunk(ls_model_t *m, const int32_t *tokens, int B, int start_pos, bool compute_logits) {
    if (B <= 0 || start_pos + B > m->n_ctx) return false;
    const int d = m->d_model;

    /* 1. Token embeddings + optional position embeddings + optional Gemma scaling */
    for (int b = 0; b < B; b++) {
        int32_t tok = tokens[b];
        if (tok < 0 || tok >= m->vocab_size) tok = 0;
        float *xb = m->scratch_x + (size_t)b * d;
        ls_dequant_row(m->tok_embd, (uint64_t)tok, xb);
        if (m->embed_scale != 1.0f) ls_vec_scale(xb, xb, m->embed_scale, d);
        if (m->pos_embd) {
            int pos = start_pos + b;
            if (pos < (int)m->pos_embd->ne[1]) {
                ls_dequant_row(m->pos_embd, (uint64_t)pos, m->scratch_xn);
                ls_vec_add(xb, xb, m->scratch_xn, d);
            }
        }
    }

    /* 2. Execute each layer according to its discovered graph plan */
    for (int l = 0; l < m->n_layers; l++) {
        const ls_layer_t *ly = &m->layers[l];

        /* Pre-attention / Pre-mixer normalization */
        for (int b = 0; b < B; b++) {
            apply_norm_op(m->scratch_xn + (size_t)b * d,
                          m->scratch_x  + (size_t)b * d,
                          &ly->attn_norm, d);
        }

        /* --- Sequence Mixer --- */
        if (ly->mixer_type == LS_MIXER_ATTN_SEPARATE || ly->mixer_type == LS_MIXER_ATTN_FUSED_QKV) {
            const int qd = ly->q_dim;
            const int kd = ly->k_dim;
            const int vd = ly->v_dim;
            const int qkv_total = qd + kd + vd;

            if (ly->mixer_type == LS_MIXER_ATTN_SEPARATE) {
                ls_matmul_batch(m->pool, m->scratch_q, qd, ly->wq, 0, qd, m->scratch_xn, d, B, ly->bq, false, &m->qbuf);
                ls_matmul_batch(m->pool, m->scratch_k, kd, ly->wk, 0, kd, m->scratch_xn, d, B, ly->bk, false, &m->qbuf);
                ls_matmul_batch(m->pool, m->scratch_v, vd, ly->wv, 0, vd, m->scratch_xn, d, B, ly->bv, false, &m->qbuf);
            } else {
                ls_matmul_batch(m->pool, m->scratch_q, qkv_total, ly->wqkv, 0, qkv_total, m->scratch_xn, d, B, ly->bqkv, false, &m->qbuf);
                /* Unpack fused QKV into separate Q, K, V buffers */
                for (int b = 0; b < B; b++) {
                    const float *src = m->scratch_q + (size_t)b * qkv_total;
                    memcpy(m->scratch_k + (size_t)b * kd, src + qd,      (size_t)kd * sizeof(float));
                    memcpy(m->scratch_v + (size_t)b * vd, src + qd + kd, (size_t)vd * sizeof(float));
                }
                /* Compact Q in-place (stride qkv_total -> qd) */
                for (int b = 1; b < B; b++) {
                    memmove(m->scratch_q + (size_t)b * qd, m->scratch_q + (size_t)b * qkv_total, (size_t)qd * sizeof(float));
                }
            }

            /* Per-token QK-Norm, RoPE, KV-Cache write, and Flash-style FP16 Attention */
            uint16_t *k_cache = m->state.k_cache[l];
            uint16_t *v_cache = m->state.v_cache[l];
            int rdim = (m->rope_dim > 0 && m->rope_dim <= ly->head_dim) ? m->rope_dim : ly->head_dim;

            for (int b = 0; b < B; b++) {
                int pos = start_pos + b;
                float *qb = m->scratch_q + (size_t)b * qd;
                float *kb = m->scratch_k + (size_t)b * kd;
                float *vb = m->scratch_v + (size_t)b * vd;
                float *ab = m->scratch_attn + (size_t)b * (ly->n_heads * ly->v_head_dim);

                apply_qk_norm(qb, ly->n_heads,    ly->head_dim, &ly->q_norm);
                apply_qk_norm(kb, ly->n_kv_heads, ly->head_dim, &ly->k_norm);

                if (m->use_rope) {
                    ls_rope(qb, ly->n_heads,    ly->head_dim, rdim, pos, m->rope_freq_base, m->rope_freq_scale, m->rope_neox);
                    ls_rope(kb, ly->n_kv_heads, ly->head_dim, rdim, pos, m->rope_freq_base, m->rope_freq_scale, m->rope_neox);
                }

                /* Store K, V in FP16 KV cache */
                ls_fp32_to_fp16_vec(k_cache + (size_t)pos * kd, kb, kd);
                ls_fp32_to_fp16_vec(v_cache + (size_t)pos * vd, vb, vd);

                ls_attention_f16(m->pool, ab, qb, k_cache, v_cache,
                                 ly->n_heads, ly->n_kv_heads, ly->head_dim, ly->v_head_dim,
                                 pos + 1, pos, ly->sliding_window,
                                 ly->attn_scale, ly->attn_softcap, m->alibi_max_bias);
            }

            /* Output projection */
            int attn_out_dim = ly->n_heads * ly->v_head_dim;
            if (ly->wo) {
                ls_matmul_batch(m->pool, m->scratch_xn2, d, ly->wo, 0, d, m->scratch_attn, attn_out_dim, B, ly->bo, false, &m->qbuf);
            } else {
                for (int b = 0; b < B; b++) {
                    memcpy(m->scratch_xn2 + (size_t)b * d, m->scratch_attn + (size_t)b * attn_out_dim, (size_t)LS_MIN(d, attn_out_dim) * sizeof(float));
                }
            }

            /* Post-attention norm (Gemma2/3 / OLMo2) + Residual add */
            for (int b = 0; b < B; b++) {
                float *ao = m->scratch_xn2 + (size_t)b * d;
                if (ly->post_attn_norm.type != LS_NORM_NONE) {
                    apply_norm_op(ao, ao, &ly->post_attn_norm, d);
                }
                ls_vec_add(m->scratch_x + (size_t)b * d, m->scratch_x + (size_t)b * d, ao, d);
            }
        } else if (ly->mixer_type == LS_MIXER_SSM) {
            for (int b = 0; b < B; b++) {
                run_ssm_token(m, ly, m->scratch_xn + (size_t)b * d, m->scratch_xn2 + (size_t)b * d);
                ls_vec_add(m->scratch_x + (size_t)b * d, m->scratch_x + (size_t)b * d, m->scratch_xn2 + (size_t)b * d, d);
            }
        } else if (ly->mixer_type == LS_MIXER_GENERIC_LINEAR && ly->generic_w) {
            ls_matmul_batch(m->pool, m->scratch_xn2, d, ly->generic_w, 0, d, m->scratch_xn, d, B, NULL, false, &m->qbuf);
            for (int b = 0; b < B; b++) {
                ls_vec_add(m->scratch_x + (size_t)b * d, m->scratch_x + (size_t)b * d, m->scratch_xn2 + (size_t)b * d, d);
            }
        }

        /* --- Channel Mixer (FFN / MoE) --- */
        if (ly->ffn_type != LS_FFN_NONE) {
            const float *ffn_in = m->scratch_xn;
            if (!ly->parallel_residual) {
                for (int b = 0; b < B; b++) {
                    apply_norm_op(m->scratch_xn + (size_t)b * d,
                                  m->scratch_x  + (size_t)b * d,
                                  &ly->ffn_norm, d);
                }
            }

            const int d_ff = ly->d_ff;
            if (ly->ffn_type == LS_FFN_GATED) {
                ls_matmul_batch(m->pool, m->scratch_ffn1, d_ff, ly->w_gate, 0, d_ff, ffn_in, d, B, ly->b_gate, false, &m->qbuf);
                ls_matmul_batch(m->pool, m->scratch_ffn2, d_ff, ly->w_up,   0, d_ff, ffn_in, d, B, ly->b_up,   false, &m->qbuf);
                for (int b = 0; b < B; b++) {
                    apply_gated_activation(m->scratch_ffn1 + (size_t)b * d_ff,
                                           m->scratch_ffn1 + (size_t)b * d_ff,
                                           m->scratch_ffn2 + (size_t)b * d_ff,
                                           d_ff, ly->ffn_act);
                }
                ls_matmul_batch(m->pool, m->scratch_xn2, d, ly->w_down, 0, d, m->scratch_ffn1, d_ff, B, ly->b_down, false, &m->qbuf);
            } else if (ly->ffn_type == LS_FFN_FUSED_GATE_UP) {
                ls_matmul_batch(m->pool, m->scratch_ffn1, 2 * d_ff, ly->w_gate_up, 0, 2 * d_ff, ffn_in, d, B, ly->b_gate_up, false, &m->qbuf);
                for (int b = 0; b < B; b++) {
                    const float *gu = m->scratch_ffn1 + (size_t)b * (2 * d_ff);
                    apply_gated_activation(m->scratch_ffn2 + (size_t)b * d_ff, gu, gu + d_ff, d_ff, ly->ffn_act);
                }
                ls_matmul_batch(m->pool, m->scratch_xn2, d, ly->w_down, 0, d, m->scratch_ffn2, d_ff, B, ly->b_down, false, &m->qbuf);
            } else if (ly->ffn_type == LS_FFN_MLP) {
                ls_matmul_batch(m->pool, m->scratch_ffn1, d_ff, ly->w_up, 0, d_ff, ffn_in, d, B, ly->b_up, false, &m->qbuf);
                for (int b = 0; b < B; b++) {
                    apply_activation(m->scratch_ffn1 + (size_t)b * d_ff, d_ff, ly->ffn_act);
                }
                ls_matmul_batch(m->pool, m->scratch_xn2, d, ly->w_down, 0, d, m->scratch_ffn1, d_ff, B, ly->b_down, false, &m->qbuf);
            } else if (ly->ffn_type == LS_FFN_MOE_PACKED || ly->ffn_type == LS_FFN_MOE_SPLIT) {
                for (int b = 0; b < B; b++) {
                    run_moe_token(m, ly, ffn_in + (size_t)b * d, m->scratch_xn2 + (size_t)b * d);
                }
            }

            /* Post-FFN norm + Residual add */
            for (int b = 0; b < B; b++) {
                float *fo = m->scratch_xn2 + (size_t)b * d;
                if (ly->post_ffn_norm.type != LS_NORM_NONE) {
                    apply_norm_op(fo, fo, &ly->post_ffn_norm, d);
                }
                ls_vec_add(m->scratch_x + (size_t)b * d, m->scratch_x + (size_t)b * d, fo, d);
            }
        }
    }

    /* Record evaluated tokens in prefix cache */
    for (int b = 0; b < B; b++) {
        m->state.cached_tokens[start_pos + b] = tokens[b];
    }
    m->state.cur_len = start_pos + B;

    /* 3. Final output norm & LM head logits (for the final token in the chunk) */
    const float *last_x = m->scratch_x + (size_t)(B - 1) * d;
    apply_norm_op(m->last_hidden, last_x, &m->out_norm, d);

    if (compute_logits && m->out_weight) {
        ls_matvec(m->pool, m->logits, m->out_weight, 0, m->vocab_size, m->last_hidden, m->out_bias, false, &m->qbuf);
        if (m->final_logit_softcap > 0.0f) {
            ls_vec_softcap(m->logits, m->vocab_size, m->final_logit_softcap);
        }
    }
    return true;
}

bool ls_model_eval_token(ls_model_t *m, int32_t token_id, int pos, bool compute_logits) {
    return ls_model_eval_chunk(m, &token_id, 1, pos, compute_logits);
}

int ls_model_eval_prompt(ls_model_t *m, const int32_t *tokens, int n_tokens, bool compute_logits) {
    if (!m || !tokens || n_tokens <= 0) return 0;
    if (n_tokens > m->n_ctx) {
        tokens   += (n_tokens - m->n_ctx);
        n_tokens  = m->n_ctx;
    }

    /* Prompt prefix cache reuse! */
    int common = 0;
    if (!m->state.has_recurrent_layers) {
        int max_c = LS_MIN(m->state.cur_len, n_tokens - 1); /* always re-eval at least the last token for fresh logits */
        while (common < max_c && m->state.cached_tokens[common] == tokens[common]) {
            common++;
        }
    } else {
        /* Recurrent SSM models can only continue if exact prefix matches cur_len */
        if (m->state.cur_len > 0 && m->state.cur_len < n_tokens) {
            bool match = true;
            for (int i = 0; i < m->state.cur_len; i++) {
                if (m->state.cached_tokens[i] != tokens[i]) { match = false; break; }
            }
            if (match) common = m->state.cur_len;
            else ls_model_reset_state(m);
        } else {
            ls_model_reset_state(m);
        }
    }

    int pos = common;
    int evaluated = 0;
    while (pos < n_tokens) {
        int rem = n_tokens - pos;
        int chunk = LS_MIN(rem, m->batch_cap);
        bool is_last = (pos + chunk == n_tokens);
        if (!ls_model_eval_chunk(m, tokens + pos, chunk, pos, is_last && compute_logits)) {
            return -1;
        }
        pos += chunk;
        evaluated += chunk;
    }
    return evaluated;
}

/* ============================================================================
 * Architecture Graph Inspection & JSON Export
 * ============================================================================ */

static const char *mixer_name(ls_mixer_type_t t) {
    switch (t) {
        case LS_MIXER_ATTN_SEPARATE:  return "Attention(Q,K,V)";
        case LS_MIXER_ATTN_FUSED_QKV: return "Attention(FusedQKV)";
        case LS_MIXER_ATTN_MLA:       return "Attention(MLA)";
        case LS_MIXER_SSM:            return "SSM(Mamba)";
        case LS_MIXER_GENERIC_LINEAR: return "GenericLinear";
        default:                      return "None";
    }
}

static const char *ffn_name(ls_ffn_type_t t) {
    switch (t) {
        case LS_FFN_GATED:         return "GatedFFN";
        case LS_FFN_FUSED_GATE_UP: return "FusedGateUpFFN";
        case LS_FFN_MLP:           return "MLP";
        case LS_FFN_MOE_PACKED:    return "MoE(Packed3D)";
        case LS_FFN_MOE_SPLIT:     return "MoE(Split)";
        default:                   return "None";
    }
}

static const char *norm_name(ls_norm_type_t t) {
    switch (t) {
        case LS_NORM_RMS:   return "RMSNorm";
        case LS_NORM_LAYER: return "LayerNorm";
        default:            return "None";
    }
}

static const char *act_name(ls_act_type_t t) {
    switch (t) {
        case LS_ACT_SILU:  return "SiLU";
        case LS_ACT_GELU:  return "GELU";
        case LS_ACT_RELU2: return "ReLU2";
        case LS_ACT_RELU:  return "ReLU";
        default:           return "SiLU";
    }
}

void ls_model_print_graph(const ls_model_t *m, FILE *out) {
    fprintf(out, "=== lserver Universal Discovered Architecture Graph ===\n");
    fprintf(out, "Model        : %s\n", m->model_name);
    fprintf(out, "GGUF Arch Tag: %s (ignored — compiled dynamically from tensors)\n", m->arch_name);
    fprintf(out, "Dimensions   : d_model=%d, vocab=%d, layers=%d, ctx=%d (train=%d)\n",
            m->d_model, m->vocab_size, m->n_layers, m->n_ctx, m->n_ctx_train);
    fprintf(out, "Embeddings   : %s (%s)%s%s\n",
            m->tok_embd->name, ggml_type_name(m->tok_embd->type),
            m->tied_embeddings ? " [tied with output]" : "",
            m->pos_embd ? " + learned_pos_embd" : "");
    fprintf(out, "Positional   : %s (base=%.1f, dim=%d, style=%s)%s\n",
            m->use_rope ? "RoPE" : (m->alibi_max_bias > 0 ? "ALiBi" : (m->pos_embd ? "LearnedAbs" : "None")),
            m->rope_freq_base, m->rope_dim, m->rope_neox ? "NeoX" : "Interleaved",
            m->final_logit_softcap > 0 ? " + logit_softcap" : "");
    fprintf(out, "Output Norm  : %s | LM Head: %s (%s)\n",
            norm_name(m->out_norm.type), m->out_weight->name, ggml_type_name(m->out_weight->type));
    fprintf(out, "Layer Summary: attn=%d, ssm=%d, moe=%d, dense_ffn=%d, generic=%d\n",
            m->n_attn_layers, m->n_ssm_layers, m->n_moe_layers, m->n_dense_ffn_layers, m->n_generic_layers);

    int show = LS_MIN(m->n_layers, 8);
    for (int l = 0; l < show; l++) {
        const ls_layer_t *ly = &m->layers[l];
        fprintf(out, "  [%02d] %s -> %s", l, norm_name(ly->attn_norm.type), mixer_name(ly->mixer_type));
        if (ly->mixer_type == LS_MIXER_ATTN_SEPARATE || ly->mixer_type == LS_MIXER_ATTN_FUSED_QKV) {
            fprintf(out, "(h=%d,kv=%d,hd=%d%s%s)",
                    ly->n_heads, ly->n_kv_heads, ly->head_dim,
                    ly->q_norm.type != LS_NORM_NONE ? ",QKNorm" : "",
                    ly->sliding_window > 0 ? ",SWA" : "");
        } else if (ly->mixer_type == LS_MIXER_SSM) {
            fprintf(out, "(d_in=%d,conv=%d,state=%d)", ly->ssm_d_inner, ly->ssm_d_conv, ly->ssm_d_state);
        }
        fprintf(out, " %s %s -> %s(%s,d_ff=%d",
                ly->parallel_residual ? "||" : "->",
                norm_name(ly->ffn_norm.type),
                ffn_name(ly->ffn_type), act_name(ly->ffn_act), ly->d_ff);
        if (ly->ffn_type == LS_FFN_MOE_PACKED || ly->ffn_type == LS_FFN_MOE_SPLIT) {
            fprintf(out, ",exp=%d/%d%s", ly->n_experts_used, ly->n_experts,
                    ly->has_shared_expert ? "+shared" : "");
        }
        fprintf(out, ")\n");
    }
    if (m->n_layers > show) {
        fprintf(out, "  ... (%d more layers)\n", m->n_layers - show);
    }
}

char *ls_model_graph_json(const ls_model_t *m) {
    size_t cap = 4096 + (size_t)m->n_layers * 256;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t pos = 0;
    pos += (size_t)snprintf(buf + pos, cap - pos,
        "{\"model\":\"%s\",\"gguf_arch_tag\":\"%s\",\"architecture_agnostic\":true,"
        "\"d_model\":%d,\"vocab_size\":%d,\"n_layers\":%d,\"n_ctx\":%d,"
        "\"tied_embeddings\":%s,\"use_rope\":%s,\"rope_style\":\"%s\","
        "\"summary\":{\"attn_layers\":%d,\"ssm_layers\":%d,\"moe_layers\":%d,\"dense_ffn_layers\":%d},"
        "\"layers\":[",
        m->model_name, m->arch_name,
        m->d_model, m->vocab_size, m->n_layers, m->n_ctx,
        m->tied_embeddings ? "true" : "false",
        m->use_rope ? "true" : "false",
        m->rope_neox ? "neox" : "interleaved",
        m->n_attn_layers, m->n_ssm_layers, m->n_moe_layers, m->n_dense_ffn_layers);

    for (int l = 0; l < m->n_layers && pos + 256 < cap; l++) {
        const ls_layer_t *ly = &m->layers[l];
        pos += (size_t)snprintf(buf + pos, cap - pos,
            "%s{\"id\":%d,\"norm\":\"%s\",\"mixer\":\"%s\",\"ffn\":\"%s\",\"act\":\"%s\","
            "\"heads\":%d,\"kv_heads\":%d,\"head_dim\":%d,\"d_ff\":%d,\"experts\":%d,\"parallel\":%s}",
            l > 0 ? "," : "", l,
            norm_name(ly->attn_norm.type), mixer_name(ly->mixer_type),
            ffn_name(ly->ffn_type), act_name(ly->ffn_act),
            ly->n_heads, ly->n_kv_heads, ly->head_dim, ly->d_ff, ly->n_experts,
            ly->parallel_residual ? "true" : "false");
    }
    snprintf(buf + pos, cap - pos, "]}");
    return buf;
}
