#ifndef LS_POOL_H
#define LS_POOL_H

#include "ls_common.h"

typedef void (*ls_task_fn)(int tid, int n_threads, void *userdata);

typedef struct ls_pool ls_pool_t;

ls_pool_t *ls_pool_create(int n_threads);
void       ls_pool_destroy(ls_pool_t *pool);
int        ls_pool_size(const ls_pool_t *pool);

/* Runs fn(tid, n_threads, userdata) across all threads (including caller as tid=0).
 * Very low latency barrier using atomics + spin-yield. */
void       ls_pool_run(ls_pool_t *pool, ls_task_fn fn, void *userdata);

#endif /* LS_POOL_H */
