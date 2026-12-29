#include "ls_sampler.h"

ls_sampler_params_t ls_sampler_default_params(void) {
    ls_sampler_params_t p;
    p.temperature       = 0.7f;
    p.top_k             = 40;
    p.top_p             = 0.95f;
    p.min_p             = 0.05f;
    p.repeat_penalty    = 1.1f;
    p.presence_penalty  = 0.0f;
    p.frequency_penalty = 0.0f;
    p.repeat_last_n     = 64;
    p.seed              = 0;
    return p;
}

static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static float rng_f32(uint64_t *state) {
    return (float)(rng_next(state) >> 40) * (1.0f / 16777216.0f);
}

ls_sampler_t *ls_sampler_create(int vocab_size, const ls_sampler_params_t *params) {
    ls_sampler_t *s = (ls_sampler_t *)calloc(1, sizeof(ls_sampler_t));
    if (!s) return NULL;
    s->params = params ? *params : ls_sampler_default_params();
    s->vocab_size = vocab_size;
    s->rng_state = s->params.seed ? s->params.seed : ((uint64_t)(ls_time_ms() * 1000.0) ^ 0x9E3779B97F4A7C15ULL);
    if (s->rng_state == 0) s->rng_state = 0x123456789ABCDEFULL;
    s->idx_buf  = (int *)malloc((size_t)vocab_size * sizeof(int));
    s->prob_buf = (float *)malloc((size_t)vocab_size * sizeof(float));
    return s;
}

void ls_sampler_free(ls_sampler_t *s) {
    if (!s) return;
    free(s->idx_buf);
    free(s->prob_buf);
    free(s);
}

typedef struct {
    int   id;
    float val;
} cand_t;

static int cmp_cand_desc(const void *a, const void *b) {
    float va = ((const cand_t *)a)->val;
    float vb = ((const cand_t *)b)->val;
    return (va < vb) ? 1 : ((va > vb) ? -1 : 0);
}

int32_t ls_sample(ls_sampler_t *s, const float *logits, const int32_t *recent_tokens, int n_recent) {
    const int V = s->vocab_size;
    float *l = s->prob_buf;
    memcpy(l, logits, (size_t)V * sizeof(float));

    /* Apply repetition / presence / frequency penalties */
    if (recent_tokens && n_recent > 0 &&
        (s->params.repeat_penalty != 1.0f || s->params.presence_penalty != 0.0f || s->params.frequency_penalty != 0.0f)) {
        int start = LS_MAX(0, n_recent - s->params.repeat_last_n);
        for (int i = start; i < n_recent; i++) {
            int32_t t = recent_tokens[i];
            if (t < 0 || t >= V) continue;
            if (s->params.repeat_penalty != 1.0f) {
                if (l[t] > 0.0f) l[t] /= s->params.repeat_penalty;
                else             l[t] *= s->params.repeat_penalty;
            }
            l[t] -= s->params.frequency_penalty;
        }
        if (s->params.presence_penalty != 0.0f) {
            /* Apply presence penalty once per unique recent token */
            for (int i = start; i < n_recent; i++) {
                int32_t t = recent_tokens[i];
                if (t < 0 || t >= V) continue;
                bool dup = false;
                for (int j = start; j < i; j++) if (recent_tokens[j] == t) { dup = true; break; }
                if (!dup) l[t] -= s->params.presence_penalty;
            }
        }
    }

    /* Greedy argmax fast path */
    if (s->params.temperature <= 0.0f) {
        int best = 0;
        float best_v = l[0];
        for (int i = 1; i < V; i++) {
            if (l[i] > best_v) { best_v = l[i]; best = i; }
        }
        return (int32_t)best;
    }

    /* Temperature scaling + softmax */
    const float inv_temp = 1.0f / s->params.temperature;
    float mx = l[0];
    for (int i = 1; i < V; i++) if (l[i] > mx) mx = l[i];

    /* Build candidate list (pre-filter tiny logits for speed on 128K-256K vocabs!) */
    int cap_k = (s->params.top_k > 0 && s->params.top_k < V) ? s->params.top_k : V;
    int max_cands = LS_MIN(V, LS_MAX(cap_k * 4, 2048));
    cand_t *cands = (cand_t *)malloc((size_t)V * sizeof(cand_t));
    int n_cands = 0;
    float cutoff = mx - 18.0f * s->params.temperature; /* exp(-18) < 2e-8 */
    for (int i = 0; i < V; i++) {
        if (l[i] >= cutoff) {
            cands[n_cands].id = i;
            cands[n_cands].val = l[i];
            n_cands++;
        }
    }
    if (n_cands == 0) { cands[0].id = 0; cands[0].val = l[0]; n_cands = 1; }
    (void)max_cands;

    qsort(cands, (size_t)n_cands, sizeof(cand_t), cmp_cand_desc);

    if (s->params.top_k > 0 && n_cands > s->params.top_k) {
        n_cands = s->params.top_k;
    }

    /* Softmax over top candidates */
    float sum = 0.0f;
    float top_l = cands[0].val;
    for (int i = 0; i < n_cands; i++) {
        cands[i].val = expf((cands[i].val - top_l) * inv_temp);
        sum += cands[i].val;
    }
    for (int i = 0; i < n_cands; i++) cands[i].val /= sum;

    /* Min-P filter */
    if (s->params.min_p > 0.0f && n_cands > 1) {
        float thresh = cands[0].val * s->params.min_p;
        int keep = 1;
        while (keep < n_cands && cands[keep].val >= thresh) keep++;
        n_cands = keep;
    }

    /* Top-P (nucleus) filter */
    if (s->params.top_p > 0.0f && s->params.top_p < 1.0f && n_cands > 1) {
        float cum = 0.0f;
        int keep = 0;
        for (int i = 0; i < n_cands; i++) {
            cum += cands[i].val;
            keep = i + 1;
            if (cum >= s->params.top_p) break;
        }
        n_cands = keep;
    }

    /* Renormalize & sample */
    float norm_sum = 0.0f;
    for (int i = 0; i < n_cands; i++) norm_sum += cands[i].val;
    float r = rng_f32(&s->rng_state) * norm_sum;
    float cdf = 0.0f;
    int32_t chosen = cands[n_cands - 1].id;
    for (int i = 0; i < n_cands; i++) {
        cdf += cands[i].val;
        if (r <= cdf) { chosen = cands[i].id; break; }
    }
    free(cands);
    return chosen;
}
