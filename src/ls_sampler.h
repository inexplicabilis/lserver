#ifndef LS_SAMPLER_H
#define LS_SAMPLER_H

#include "ls_common.h"

typedef struct {
    float    temperature;       /* 0 = greedy argmax */
    int      top_k;             /* <= 0 disables */
    float    top_p;             /* 1.0 disables */
    float    min_p;             /* 0.0 disables */
    float    repeat_penalty;    /* 1.0 disables */
    float    presence_penalty;  /* 0.0 disables */
    float    frequency_penalty; /* 0.0 disables */
    int      repeat_last_n;
    uint64_t seed;
} ls_sampler_params_t;

typedef struct {
    ls_sampler_params_t params;
    uint64_t            rng_state;
    int                 vocab_size;
    int                *idx_buf;
    float              *prob_buf;
} ls_sampler_t;

ls_sampler_params_t ls_sampler_default_params(void);
ls_sampler_t       *ls_sampler_create(int vocab_size, const ls_sampler_params_t *params);
void                ls_sampler_free(ls_sampler_t *s);

/* Sample next token ID from logits[vocab_size] (does not corrupt caller's logits) */
int32_t ls_sample(ls_sampler_t *s, const float *logits, const int32_t *recent_tokens, int n_recent);

#endif /* LS_SAMPLER_H */
