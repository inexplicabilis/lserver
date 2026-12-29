#include "ls_tokenizer.h"

static uint32_t tok_hash_n(const char *s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static int tok_lookup_n(const ls_tokenizer_t *tok, const char *s, size_t len) {
    if (!tok->piece_ht) return -1;
    uint32_t mask = (uint32_t)(tok->piece_ht_cap - 1);
    uint32_t h = tok_hash_n(s, len) & mask;
    while (tok->piece_ht[h] != -1) {
        int id = tok->piece_ht[h];
        const char *p = tok->pieces[id];
        if (strlen(p) == len && memcmp(p, s, len) == 0) return id;
        h = (h + 1) & mask;
    }
    return -1;
}

static int tok_lookup(const ls_tokenizer_t *tok, const char *s) {
    return tok_lookup_n(tok, s, strlen(s));
}

static int merge_lookup(const ls_tokenizer_t *tok, const char *a, const char *b) {
    if (!tok->merge_ht || tok->n_merges == 0) return -1;
    size_t la = strlen(a), lb = strlen(b);
    if (la + lb + 2 > 512) return -1;
    char key[512];
    memcpy(key, a, la);
    key[la] = ' ';
    memcpy(key + la + 1, b, lb);
    size_t klen = la + lb + 1;
    key[klen] = '\0';

    uint32_t mask = (uint32_t)(tok->merge_ht_cap - 1);
    uint32_t h = tok_hash_n(key, klen) & mask;
    while (tok->merge_ht[h] != -1) {
        int idx = tok->merge_ht[h];
        if (strcmp(tok->merge_keys[idx], key) == 0) return tok->merge_ranks[idx];
        h = (h + 1) & mask;
    }
    return -1;
}

/* Standard GPT-2 byte <-> unicode mapping used by GPT-2, Llama-3, Qwen2, DeepSeek, etc. */
static void init_gpt2_byte_tables(ls_tokenizer_t *tok) {
    for (int i = 0; i < 512; i++) tok->unicode_to_byte[i] = -1;
    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33;  b <= 126; b++) direct[b] = true;
    for (int b = 161; b <= 172; b++) direct[b] = true;
    for (int b = 174; b <= 255; b++) direct[b] = true;

    int next_cp = 256;
    for (int b = 0; b < 256; b++) {
        int cp = direct[b] ? b : next_cp++;
        tok->unicode_to_byte[cp] = b;
        if (cp < 0x80) {
            tok->byte_to_utf8[b][0] = (char)cp;
            tok->byte_to_utf8[b][1] = '\0';
            tok->byte_to_utf8_len[b] = 1;
        } else {
            tok->byte_to_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            tok->byte_to_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            tok->byte_to_utf8[b][2] = '\0';
            tok->byte_to_utf8_len[b] = 2;
        }
    }
}

static bool str_has(const char *s, const char *sub) {
    return s && sub && strstr(s, sub) != NULL;
}

ls_tokenizer_t *ls_tokenizer_load(const gguf_file_t *gf, int fallback_vocab_size) {
    ls_tokenizer_t *tok = (ls_tokenizer_t *)calloc(1, sizeof(ls_tokenizer_t));
    if (!tok) return NULL;
    init_gpt2_byte_tables(tok);

    tok->bos_id = -1;
    tok->eos_id = -1;
    tok->eot_id = -1;

    const gguf_kv_t *kv_tokens = gguf_find_kv(gf, "tokenizer.ggml.tokens");
    if (!kv_tokens || kv_tokens->type != GGUF_TYPE_ARRAY || kv_tokens->val.arr.elem_type != GGUF_TYPE_STRING ||
        kv_tokens->val.arr.count == 0) {
        /* Raw byte fallback so even tokenizer-less GGUFs run! */
        tok->type = LS_TOK_RAW_BYTE;
        tok->chat_tpl = LS_CHAT_GENERIC;
        tok->vocab_size = fallback_vocab_size > 256 ? fallback_vocab_size : 256;
        tok->pieces = (char **)calloc((size_t)tok->vocab_size, sizeof(char *));
        for (int i = 0; i < tok->vocab_size; i++) {
            char tmp[16];
            if (i < 256) { tmp[0] = (char)i; tmp[1] = '\0'; }
            else snprintf(tmp, sizeof(tmp), "<%d>", i);
            tok->pieces[i] = strdup(tmp);
        }
        tok->bos_id = 1;
        tok->eos_id = 2;
        return tok;
    }

    int V = (int)kv_tokens->val.arr.count;
    tok->vocab_size = V;
    tok->pieces = (char **)calloc((size_t)V, sizeof(char *));
    tok->scores = (float *)calloc((size_t)V, sizeof(float));
    tok->token_types = (int32_t *)calloc((size_t)V, sizeof(int32_t));

    char **src_toks = (char **)kv_tokens->val.arr.data;
    for (int i = 0; i < V; i++) {
        tok->pieces[i] = strdup(src_toks[i] ? src_toks[i] : "");
        tok->token_types[i] = 1; /* normal */
    }

    const gguf_kv_t *kv_scores = gguf_find_kv(gf, "tokenizer.ggml.scores");
    if (kv_scores && kv_scores->type == GGUF_TYPE_ARRAY && kv_scores->val.arr.elem_type == GGUF_TYPE_FLOAT32) {
        uint64_t cnt = LS_MIN(kv_scores->val.arr.count, (uint64_t)V);
        memcpy(tok->scores, kv_scores->val.arr.data, (size_t)cnt * sizeof(float));
    }

    const gguf_kv_t *kv_types = gguf_find_kv(gf, "tokenizer.ggml.token_type");
    if (kv_types && kv_types->type == GGUF_TYPE_ARRAY &&
        (kv_types->val.arr.elem_type == GGUF_TYPE_INT32 || kv_types->val.arr.elem_type == GGUF_TYPE_UINT32)) {
        uint64_t cnt = LS_MIN(kv_types->val.arr.count, (uint64_t)V);
        memcpy(tok->token_types, kv_types->val.arr.data, (size_t)cnt * sizeof(int32_t));
    }

    /* Build O(1) piece hash table */
    int cap = 16;
    while (cap < V * 2 + 16) cap <<= 1;
    tok->piece_ht_cap = cap;
    tok->piece_ht = (int *)malloc((size_t)cap * sizeof(int));
    for (int i = 0; i < cap; i++) tok->piece_ht[i] = -1;
    for (int i = 0; i < V; i++) {
        uint32_t h = tok_hash_n(tok->pieces[i], strlen(tok->pieces[i])) & (uint32_t)(cap - 1);
        while (tok->piece_ht[h] != -1) h = (h + 1) & (uint32_t)(cap - 1);
        tok->piece_ht[h] = i;
    }

    /* Load BPE merges if present */
    const gguf_kv_t *kv_merges = gguf_find_kv(gf, "tokenizer.ggml.merges");
    if (kv_merges && kv_merges->type == GGUF_TYPE_ARRAY && kv_merges->val.arr.elem_type == GGUF_TYPE_STRING &&
        kv_merges->val.arr.count > 0) {
        int nm = (int)kv_merges->val.arr.count;
        tok->n_merges = nm;
        tok->merge_keys = (char **)malloc((size_t)nm * sizeof(char *));
        tok->merge_ranks = (int *)malloc((size_t)nm * sizeof(int));
        int mcap = 16;
        while (mcap < nm * 2 + 16) mcap <<= 1;
        tok->merge_ht_cap = mcap;
        tok->merge_ht = (int *)malloc((size_t)mcap * sizeof(int));
        for (int i = 0; i < mcap; i++) tok->merge_ht[i] = -1;
        char **marr = (char **)kv_merges->val.arr.data;
        for (int i = 0; i < nm; i++) {
            tok->merge_keys[i] = strdup(marr[i]);
            tok->merge_ranks[i] = i;
            uint32_t h = tok_hash_n(marr[i], strlen(marr[i])) & (uint32_t)(mcap - 1);
            while (tok->merge_ht[h] != -1) h = (h + 1) & (uint32_t)(mcap - 1);
            tok->merge_ht[h] = i;
        }
    }

    /* Determine tokenizer algorithm */
    const char *tmodel = gguf_kv_as_str(gguf_find_kv(gf, "tokenizer.ggml.model"), "");
    if (strcmp(tmodel, "gpt2") == 0 || strcmp(tmodel, "bpe") == 0 || tok->n_merges > 0) {
        /* Check if pieces use GPT-2 'Ġ' (0xC4 0xA0) vs SentencePiece '▁' (0xE2 0x96 0x81) */
        int cnt_g = 0, cnt_sp = 0;
        for (int i = 0; i < LS_MIN(V, 4096); i++) {
            if (strstr(tok->pieces[i], "\xC4\xA0")) cnt_g++;
            if (strstr(tok->pieces[i], "\xE2\x96\x81")) cnt_sp++;
        }
        tok->type = (cnt_sp > cnt_g && strcmp(tmodel, "gpt2") != 0) ? LS_TOK_SPM : LS_TOK_BPE;
    } else if (strcmp(tmodel, "bert") == 0) {
        tok->type = LS_TOK_WORDPIECE;
    } else {
        tok->type = LS_TOK_SPM;
    }

    /* BOS / EOS / EOT tokens */
    tok->bos_id = (int32_t)gguf_kv_as_i64(gguf_find_kv(gf, "tokenizer.ggml.bos_token_id"), -1);
    tok->eos_id = (int32_t)gguf_kv_as_i64(gguf_find_kv(gf, "tokenizer.ggml.eos_token_id"), -1);
    tok->add_bos = gguf_kv_as_bool(gguf_find_kv(gf, "tokenizer.ggml.add_bos_token"),
                                   (tok->type == LS_TOK_SPM && tok->bos_id >= 0));
    tok->add_space_prefix = gguf_kv_as_bool(gguf_find_kv(gf, "tokenizer.ggml.add_space_prefix"),
                                            (tok->type == LS_TOK_SPM));

    /* Find common end-of-turn stop tokens */
    static const char *const eot_candidates[] = {
        "<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<|end|>", "<|endoftext|>", "</s>", NULL
    };
    for (int i = 0; eot_candidates[i]; i++) {
        int id = tok_lookup(tok, eot_candidates[i]);
        if (id >= 0 && id != tok->eos_id) {
            tok->eot_id = id;
            break;
        }
    }

    /* Collect special / control tokens (length >= 3) for exact matching during tokenization */
    int sp_cap = 64;
    tok->special_ids = (int32_t *)malloc((size_t)sp_cap * sizeof(int32_t));
    for (int i = 0; i < V; i++) {
        int tt = tok->token_types[i];
        const char *p = tok->pieces[i];
        size_t plen = strlen(p);
        bool looks_special = (tt == 3 || tt == 4) && plen >= 3;
        if (!looks_special && plen >= 5 && p[0] == '<' && p[plen - 1] == '>' &&
            (p[1] == '|' || strncmp(p, "<start_of_turn>", 15) == 0 || strncmp(p, "<end_of_turn>", 13) == 0)) {
            looks_special = true;
        }
        if (looks_special) {
            if (tok->n_special >= sp_cap) {
                sp_cap *= 2;
                tok->special_ids = (int32_t *)realloc(tok->special_ids, (size_t)sp_cap * sizeof(int32_t));
            }
            tok->special_ids[tok->n_special++] = i;
        }
    }

    /* Auto-detect chat template from metadata or special tokens */
    const char *tpl = gguf_kv_as_str(gguf_find_kv(gf, "tokenizer.chat_template"), NULL);
    if (str_has(tpl, "<|im_start|>") || tok_lookup(tok, "<|im_start|>") >= 0) {
        tok->chat_tpl = LS_CHAT_CHATML;
    } else if (str_has(tpl, "<|start_header_id|>") || tok_lookup(tok, "<|start_header_id|>") >= 0) {
        tok->chat_tpl = LS_CHAT_LLAMA3;
    } else if (str_has(tpl, "<start_of_turn>") || tok_lookup(tok, "<start_of_turn>") >= 0) {
        tok->chat_tpl = LS_CHAT_GEMMA;
    } else if (str_has(tpl, "<|user|>") && (str_has(tpl, "<|end|>") || tok_lookup(tok, "<|end|>") >= 0)) {
        tok->chat_tpl = LS_CHAT_PHI3;
    } else if (str_has(tpl, "[INST]")) {
        tok->chat_tpl = LS_CHAT_MISTRAL;
    } else {
        tok->chat_tpl = LS_CHAT_GENERIC;
    }

    return tok;
}

void ls_tokenizer_free(ls_tokenizer_t *tok) {
    if (!tok) return;
    if (tok->pieces) {
        for (int i = 0; i < tok->vocab_size; i++) free(tok->pieces[i]);
        free(tok->pieces);
    }
    free(tok->scores);
    free(tok->token_types);
    free(tok->special_ids);
    free(tok->piece_ht);
    if (tok->merge_keys) {
        for (int i = 0; i < tok->n_merges; i++) free(tok->merge_keys[i]);
        free(tok->merge_keys);
    }
    free(tok->merge_ranks);
    free(tok->merge_ht);
    free(tok);
}

bool ls_tokenizer_is_eog(const ls_tokenizer_t *tok, int32_t token_id) {
    if (!tok) return false;
    if (token_id < 0) return true;
    if (tok->eos_id >= 0 && token_id == tok->eos_id) return true;
    if (tok->eot_id >= 0 && token_id == tok->eot_id) return true;
    return false;
}

/* ============================================================================
 * Encoding (BPE + SentencePiece + Special Tokens + Fallback)
 * ============================================================================ */

typedef struct {
    char *str;
    int   id;
} sym_t;

static int encode_bpe_segment(const ls_tokenizer_t *tok, const char *seg, size_t len, int32_t *out, int max_out) {
    if (len == 0) return 0;

    /* Convert raw bytes to GPT-2 byte-unicode symbols */
    sym_t *syms = (sym_t *)malloc((len + 1) * sizeof(sym_t));
    int n = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t b = (uint8_t)seg[i];
        syms[n].str = strdup(tok->byte_to_utf8[b]);
        syms[n].id  = tok_lookup(tok, syms[n].str);
        n++;
    }

    /* Iteratively apply lowest-rank merge (or highest-score piece merge if no merge table) */
    for (;;) {
        int best_idx = -1;
        int best_rank = 0x7FFFFFFF;
        float best_score = -1e30f;
        int best_merged_id = -1;
        char comb[512];

        for (int i = 0; i + 1 < n; i++) {
            size_t la = strlen(syms[i].str);
            size_t lb = strlen(syms[i + 1].str);
            if (la + lb >= sizeof(comb)) continue;
            memcpy(comb, syms[i].str, la);
            memcpy(comb + la, syms[i + 1].str, lb + 1);
            int mid = tok_lookup(tok, comb);
            if (mid < 0) continue;

            if (tok->n_merges > 0) {
                int rank = merge_lookup(tok, syms[i].str, syms[i + 1].str);
                if (rank >= 0 && rank < best_rank) {
                    best_rank = rank;
                    best_idx = i;
                    best_merged_id = mid;
                }
            } else {
                float sc = tok->scores[mid];
                if (sc > best_score) {
                    best_score = sc;
                    best_idx = i;
                    best_merged_id = mid;
                }
            }
        }
        if (best_idx < 0) break;

        size_t la = strlen(syms[best_idx].str);
        size_t lb = strlen(syms[best_idx + 1].str);
        char *merged = (char *)malloc(la + lb + 1);
        memcpy(merged, syms[best_idx].str, la);
        memcpy(merged + la, syms[best_idx + 1].str, lb + 1);
        free(syms[best_idx].str);
        free(syms[best_idx + 1].str);
        syms[best_idx].str = merged;
        syms[best_idx].id  = best_merged_id;
        for (int j = best_idx + 1; j + 1 < n; j++) syms[j] = syms[j + 1];
        n--;
    }

    int written = 0;
    for (int i = 0; i < n; i++) {
        if (written < max_out && syms[i].id >= 0) {
            out[written++] = syms[i].id;
        }
        free(syms[i].str);
    }
    free(syms);
    return written;
}

static int encode_spm_segment(const ls_tokenizer_t *tok, const char *seg, size_t len, bool leading_space, int32_t *out, int max_out) {
    if (len == 0) return 0;

    /* Replace spaces with UTF-8 '▁' (\xE2\x96\x81) */
    size_t buf_cap = len * 3 + 8;
    char *norm = (char *)malloc(buf_cap);
    size_t nlen = 0;
    if (leading_space && seg[0] != ' ') {
        norm[nlen++] = '\xE2'; norm[nlen++] = '\x96'; norm[nlen++] = '\x81';
    }
    for (size_t i = 0; i < len; i++) {
        if (seg[i] == ' ') {
            norm[nlen++] = '\xE2'; norm[nlen++] = '\x96'; norm[nlen++] = '\x81';
        } else {
            norm[nlen++] = seg[i];
        }
    }
    norm[nlen] = '\0';

    /* Split into UTF-8 codepoints */
    sym_t *syms = (sym_t *)malloc((nlen + 1) * sizeof(sym_t));
    int n = 0;
    for (size_t i = 0; i < nlen; ) {
        uint8_t c = (uint8_t)norm[i];
        size_t clen = 1;
        if ((c & 0xE0) == 0xC0 && i + 1 < nlen) clen = 2;
        else if ((c & 0xF0) == 0xE0 && i + 2 < nlen) clen = 3;
        else if ((c & 0xF8) == 0xF0 && i + 3 < nlen) clen = 4;
        syms[n].str = (char *)malloc(clen + 1);
        memcpy(syms[n].str, norm + i, clen);
        syms[n].str[clen] = '\0';
        syms[n].id = tok_lookup_n(tok, syms[n].str, clen);
        n++;
        i += clen;
    }
    free(norm);

    /* Greedy merge by highest score (or merge rank if merges exist) */
    for (;;) {
        int best_idx = -1;
        float best_score = -1e30f;
        int best_rank = 0x7FFFFFFF;
        int best_id = -1;
        char comb[512];

        for (int i = 0; i + 1 < n; i++) {
            size_t la = strlen(syms[i].str), lb = strlen(syms[i + 1].str);
            if (la + lb >= sizeof(comb)) continue;
            memcpy(comb, syms[i].str, la);
            memcpy(comb + la, syms[i + 1].str, lb + 1);
            int mid = tok_lookup(tok, comb);
            if (mid < 0) continue;

            if (tok->n_merges > 0) {
                int r = merge_lookup(tok, syms[i].str, syms[i + 1].str);
                if (r >= 0 && r < best_rank) { best_rank = r; best_idx = i; best_id = mid; }
            } else {
                float sc = tok->scores[mid];
                if (sc > best_score) { best_score = sc; best_idx = i; best_id = mid; }
            }
        }
        if (best_idx < 0) break;

        size_t la = strlen(syms[best_idx].str), lb = strlen(syms[best_idx + 1].str);
        char *merged = (char *)malloc(la + lb + 1);
        memcpy(merged, syms[best_idx].str, la);
        memcpy(merged + la, syms[best_idx + 1].str, lb + 1);
        free(syms[best_idx].str);
        free(syms[best_idx + 1].str);
        syms[best_idx].str = merged;
        syms[best_idx].id  = best_id;
        for (int j = best_idx + 1; j + 1 < n; j++) syms[j] = syms[j + 1];
        n--;
    }

    int written = 0;
    for (int i = 0; i < n; i++) {
        if (written < max_out) {
            if (syms[i].id >= 0) {
                out[written++] = syms[i].id;
            } else {
                /* Byte fallback: <0xXX> */
                size_t sl = strlen(syms[i].str);
                for (size_t b = 0; b < sl && written < max_out; b++) {
                    char hex[8];
                    snprintf(hex, sizeof(hex), "<0x%02X>", (uint8_t)syms[i].str[b]);
                    int bid = tok_lookup(tok, hex);
                    if (bid >= 0) out[written++] = bid;
                }
            }
        }
        free(syms[i].str);
    }
    free(syms);
    return written;
}

int ls_tokenize(const ls_tokenizer_t *tok, const char *text, int32_t *out_tokens, int max_tokens, bool add_bos) {
    if (!tok || !text || !out_tokens || max_tokens <= 0) return 0;
    int n_out = 0;
    if (add_bos && tok->bos_id >= 0 && n_out < max_tokens) {
        out_tokens[n_out++] = tok->bos_id;
    }
    size_t len = strlen(text);
    if (len == 0) return n_out;

    if (tok->type == LS_TOK_RAW_BYTE) {
        for (size_t i = 0; i < len && n_out < max_tokens; i++) {
            out_tokens[n_out++] = (uint8_t)text[i] % tok->vocab_size;
        }
        return n_out;
    }

    /* Split text around exact special tokens first */
    size_t pos = 0;
    bool first_seg = true;
    while (pos < len && n_out < max_tokens) {
        /* Find earliest special token match starting at or after pos */
        size_t best_pos = len;
        int32_t best_sp_id = -1;
        size_t best_sp_len = 0;

        for (int s = 0; s < tok->n_special; s++) {
            int32_t sid = tok->special_ids[s];
            const char *sp = tok->pieces[sid];
            const char *found = strstr(text + pos, sp);
            if (found) {
                size_t fpos = (size_t)(found - text);
                size_t slen = strlen(sp);
                if (fpos < best_pos || (fpos == best_pos && slen > best_sp_len)) {
                    best_pos = fpos;
                    best_sp_id = sid;
                    best_sp_len = slen;
                }
            }
        }

        /* Encode normal text before best_pos */
        if (best_pos > pos) {
            size_t seg_len = best_pos - pos;
            if (tok->type == LS_TOK_BPE) {
                /* Pre-tokenize into word/whitespace chunks for fast, accurate BPE */
                size_t p = 0;
                while (p < seg_len && n_out < max_tokens) {
                    size_t start = p;
                    if (text[pos + p] == ' ' && p + 1 < seg_len && text[pos + p + 1] != ' ' && text[pos + p + 1] != '\n') {
                        p++;
                        while (p < seg_len && isalnum((unsigned char)text[pos + p])) p++;
                    } else if (isalnum((unsigned char)text[pos + p])) {
                        while (p < seg_len && isalnum((unsigned char)text[pos + p])) p++;
                    } else if (text[pos + p] == '\n' || text[pos + p] == '\r') {
                        while (p < seg_len && (text[pos + p] == '\n' || text[pos + p] == '\r')) p++;
                    } else {
                        p++;
                    }
                    n_out += encode_bpe_segment(tok, text + pos + start, p - start, out_tokens + n_out, max_tokens - n_out);
                }
            } else {
                n_out += encode_spm_segment(tok, text + pos, seg_len, first_seg && tok->add_space_prefix,
                                            out_tokens + n_out, max_tokens - n_out);
            }
            first_seg = false;
        }

        if (best_sp_id >= 0 && n_out < max_tokens) {
            out_tokens[n_out++] = best_sp_id;
            pos = best_pos + best_sp_len;
            first_seg = false;
        } else {
            pos = best_pos;
        }
    }
    return n_out;
}

/* ============================================================================
 * Decoding (Single Token & Full Sequence)
 * ============================================================================ */

int ls_detokenize_one(const ls_tokenizer_t *tok, int32_t token_id, char *out, size_t out_cap) {
    if (!tok || !out || out_cap == 0) return 0;
    out[0] = '\0';
    if (token_id < 0 || token_id >= tok->vocab_size) return 0;

    /* Skip pure control tokens during user-visible streaming */
    if (tok->token_types && tok->token_types[token_id] == 3) return 0;

    const char *p = tok->pieces[token_id];
    if (!p) return 0;
    size_t plen = strlen(p);

    if (tok->type == LS_TOK_RAW_BYTE) {
        size_t n = LS_MIN(plen, out_cap - 1);
        memcpy(out, p, n);
        out[n] = '\0';
        return (int)n;
    }

    /* Check <0xXX> single-byte token */
    if (plen == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
        unsigned int val = 0;
        if (sscanf(p + 3, "%2x", &val) == 1 && out_cap >= 2) {
            out[0] = (char)(uint8_t)val;
            out[1] = '\0';
            return 1;
        }
    }

    size_t w = 0;
    if (tok->type == LS_TOK_BPE) {
        /* Decode GPT-2 byte-unicode UTF-8 codepoints back to raw UTF-8 bytes */
        for (size_t i = 0; i < plen && w + 1 < out_cap; ) {
            uint8_t c = (uint8_t)p[i];
            int cp = -1;
            size_t clen = 1;
            if (c < 0x80) {
                cp = c; clen = 1;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < plen) {
                cp = ((c & 0x1F) << 6) | ((uint8_t)p[i + 1] & 0x3F);
                clen = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < plen) {
                clen = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < plen) {
                clen = 4;
            }
            if (cp >= 0 && cp < 512 && tok->unicode_to_byte[cp] >= 0) {
                out[w++] = (char)(uint8_t)tok->unicode_to_byte[cp];
            } else {
                for (size_t k = 0; k < clen && w + 1 < out_cap; k++) out[w++] = p[i + k];
            }
            i += clen;
        }
    } else {
        /* SentencePiece: replace UTF-8 '▁' (\xE2\x96\x81) with ' ' */
        for (size_t i = 0; i < plen && w + 1 < out_cap; ) {
            if (i + 2 < plen && (uint8_t)p[i] == 0xE2 && (uint8_t)p[i + 1] == 0x96 && (uint8_t)p[i + 2] == 0x81) {
                out[w++] = ' ';
                i += 3;
            } else {
                out[w++] = p[i++];
            }
        }
    }
    out[w] = '\0';
    return (int)w;
}

char *ls_detokenize(const ls_tokenizer_t *tok, const int32_t *tokens, int n_tokens) {
    size_t cap = (size_t)(n_tokens * 8 + 64);
    char *res = (char *)malloc(cap);
    if (!res) return NULL;
    size_t len = 0;
    char piece[256];
    for (int i = 0; i < n_tokens; i++) {
        int plen = ls_detokenize_one(tok, tokens[i], piece, sizeof(piece));
        if (len + (size_t)plen + 1 >= cap) {
            cap = (cap + (size_t)plen + 64) * 2;
            res = (char *)realloc(res, cap);
        }
        memcpy(res + len, piece, (size_t)plen);
        len += (size_t)plen;
    }
    res[len] = '\0';
    return res;
}

/* ============================================================================
 * Chat Template Formatter
 * ============================================================================ */

static void sb_append(char **buf, size_t *len, size_t *cap, const char *s) {
    if (!s) return;
    size_t sl = strlen(s);
    if (*len + sl + 1 >= *cap) {
        *cap = (*cap + sl + 256) * 2;
        *buf = (char *)realloc(*buf, *cap);
    }
    memcpy(*buf + *len, s, sl);
    *len += sl;
    (*buf)[*len] = '\0';
}

char *ls_apply_chat_template(const ls_tokenizer_t *tok, const ls_chat_msg_t *msgs, int n_msgs, bool add_generation_prompt) {
    size_t cap = 1024, len = 0;
    char *out = (char *)malloc(cap);
    out[0] = '\0';

    ls_chat_tpl_t tpl = tok ? tok->chat_tpl : LS_CHAT_GENERIC;

    if (tpl == LS_CHAT_CHATML) {
        for (int i = 0; i < n_msgs; i++) {
            sb_append(&out, &len, &cap, "<|im_start|>");
            sb_append(&out, &len, &cap, msgs[i].role ? msgs[i].role : "user");
            sb_append(&out, &len, &cap, "\n");
            sb_append(&out, &len, &cap, msgs[i].content ? msgs[i].content : "");
            sb_append(&out, &len, &cap, "<|im_end|>\n");
        }
        if (add_generation_prompt) sb_append(&out, &len, &cap, "<|im_start|>assistant\n");
    } else if (tpl == LS_CHAT_LLAMA3) {
        for (int i = 0; i < n_msgs; i++) {
            sb_append(&out, &len, &cap, "<|start_header_id|>");
            sb_append(&out, &len, &cap, msgs[i].role ? msgs[i].role : "user");
            sb_append(&out, &len, &cap, "<|end_header_id|>\n\n");
            sb_append(&out, &len, &cap, msgs[i].content ? msgs[i].content : "");
            sb_append(&out, &len, &cap, "<|eot_id|>");
        }
        if (add_generation_prompt) sb_append(&out, &len, &cap, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else if (tpl == LS_CHAT_GEMMA) {
        for (int i = 0; i < n_msgs; i++) {
            const char *r = (msgs[i].role && strcmp(msgs[i].role, "assistant") == 0) ? "model" : "user";
            sb_append(&out, &len, &cap, "<start_of_turn>");
            sb_append(&out, &len, &cap, r);
            sb_append(&out, &len, &cap, "\n");
            sb_append(&out, &len, &cap, msgs[i].content ? msgs[i].content : "");
            sb_append(&out, &len, &cap, "<end_of_turn>\n");
        }
        if (add_generation_prompt) sb_append(&out, &len, &cap, "<start_of_turn>model\n");
    } else if (tpl == LS_CHAT_PHI3) {
        for (int i = 0; i < n_msgs; i++) {
            sb_append(&out, &len, &cap, "<|");
            sb_append(&out, &len, &cap, msgs[i].role ? msgs[i].role : "user");
            sb_append(&out, &len, &cap, "|>\n");
            sb_append(&out, &len, &cap, msgs[i].content ? msgs[i].content : "");
            sb_append(&out, &len, &cap, "<|end|>\n");
        }
        if (add_generation_prompt) sb_append(&out, &len, &cap, "<|assistant|>\n");
    } else if (tpl == LS_CHAT_MISTRAL) {
        for (int i = 0; i < n_msgs; i++) {
            if (msgs[i].role && strcmp(msgs[i].role, "assistant") == 0) {
                sb_append(&out, &len, &cap, msgs[i].content ? msgs[i].content : "");
                sb_append(&out, &len, &cap, "</s>");
            } else {
                sb_append(&out, &len, &cap, "[INST] ");
                sb_append(&out, &len, &cap, msgs[i].content ? msgs[i].content : "");
                sb_append(&out, &len, &cap, " [/INST]");
            }
        }
    } else {
        for (int i = 0; i < n_msgs; i++) {
            const char *r = msgs[i].role ? msgs[i].role : "user";
            if (strcmp(r, "system") == 0) sb_append(&out, &len, &cap, "System: ");
            else if (strcmp(r, "assistant") == 0) sb_append(&out, &len, &cap, "Assistant: ");
            else sb_append(&out, &len, &cap, "User: ");
            sb_append(&out, &len, &cap, msgs[i].content ? msgs[i].content : "");
            sb_append(&out, &len, &cap, "\n");
        }
        if (add_generation_prompt) sb_append(&out, &len, &cap, "Assistant:");
    }
    return out;
}
