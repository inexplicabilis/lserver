#ifndef LS_SERVER_H
#define LS_SERVER_H

#include "ls_common.h"
#include "ls_graph.h"
#include "ls_tokenizer.h"
#include "ls_sampler.h"

typedef struct {
    const char *host;
    int         port;
    const char *api_key; /* optional bearer token check */
} ls_server_cfg_t;

/* Starts the blocking OpenAI-compatible HTTP/1.1 + SSE server. Returns 0 on clean shutdown. */
int ls_server_run(ls_model_t *model, ls_tokenizer_t *tok, const ls_server_cfg_t *cfg);

#endif /* LS_SERVER_H */
