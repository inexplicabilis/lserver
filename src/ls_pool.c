#include "ls_pool.h"
#include <stdatomic.h>

#ifdef _WIN32
  #include <process.h>
  #define LS_PAUSE() _mm_pause()
#else
  #include <sched.h>
  #if defined(__x86_64__) || defined(__i386__)
    #define LS_PAUSE() __builtin_ia32_pause()
  #else
    #define LS_PAUSE() ((void)0)
  #endif
#endif

typedef struct {
    ls_pool_t *pool;
    int        tid;
} ls_worker_arg_t;

struct ls_pool {
    int n_threads;

    /* Cache-line padded shared dispatch state */
    LS_ALIGN(64) _Atomic uint64_t generation;
    LS_ALIGN(64) _Atomic int      active_workers;
    LS_ALIGN(64) _Atomic int      shutdown;

    ls_task_fn current_fn;
    void      *current_ud;

#ifdef _WIN32
    HANDLE *threads;
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv;
#else
    pthread_t *threads;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
#endif
    ls_worker_arg_t *args;
};

static void ls_worker_loop(ls_pool_t *p, int tid) {
    uint64_t last_gen = 0;
    for (;;) {
        uint64_t gen = atomic_load_explicit(&p->generation, memory_order_acquire);
        if (gen == last_gen) {
            /* Brief active spin to keep sub-microsecond latency between layers */
            int spins = 0;
            while ((gen = atomic_load_explicit(&p->generation, memory_order_acquire)) == last_gen) {
                if (atomic_load_explicit(&p->shutdown, memory_order_relaxed)) return;
                if (spins < 2000) {
                    LS_PAUSE();
                    spins++;
                } else {
#ifdef _WIN32
                    EnterCriticalSection(&p->cs);
                    gen = atomic_load_explicit(&p->generation, memory_order_acquire);
                    if (gen == last_gen && !atomic_load_explicit(&p->shutdown, memory_order_relaxed)) {
                        SleepConditionVariableCS(&p->cv, &p->cs, 5);
                    }
                    LeaveCriticalSection(&p->cs);
#else
                    pthread_mutex_lock(&p->mu);
                    gen = atomic_load_explicit(&p->generation, memory_order_acquire);
                    if (gen == last_gen && !atomic_load_explicit(&p->shutdown, memory_order_relaxed)) {
                        pthread_cond_wait(&p->cv, &p->mu);
                    }
                    pthread_mutex_unlock(&p->mu);
#endif
                    spins = 0;
                }
            }
        }
        if (atomic_load_explicit(&p->shutdown, memory_order_acquire)) return;
        last_gen = gen;

        ls_task_fn fn = p->current_fn;
        void *ud = p->current_ud;
        if (fn) {
            fn(tid, p->n_threads, ud);
        }

        atomic_fetch_sub_explicit(&p->active_workers, 1, memory_order_release);
    }
}

#ifdef _WIN32
static unsigned __stdcall ls_win_thread_entry(void *arg) {
    ls_worker_arg_t *wa = (ls_worker_arg_t *)arg;
    ls_worker_loop(wa->pool, wa->tid);
    return 0;
}
#else
static void *ls_posix_thread_entry(void *arg) {
    ls_worker_arg_t *wa = (ls_worker_arg_t *)arg;
    ls_worker_loop(wa->pool, wa->tid);
    return NULL;
}
#endif

ls_pool_t *ls_pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    ls_pool_t *p = (ls_pool_t *)ls_aligned_calloc(64, sizeof(ls_pool_t));
    if (!p) return NULL;

    p->n_threads = n_threads;
    atomic_init(&p->generation, 0);
    atomic_init(&p->active_workers, 0);
    atomic_init(&p->shutdown, 0);

    if (n_threads == 1) return p;

#ifdef _WIN32
    InitializeCriticalSection(&p->cs);
    InitializeConditionVariable(&p->cv);
    p->threads = (HANDLE *)calloc((size_t)(n_threads - 1), sizeof(HANDLE));
#else
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    p->threads = (pthread_t *)calloc((size_t)(n_threads - 1), sizeof(pthread_t));
#endif
    p->args = (ls_worker_arg_t *)calloc((size_t)(n_threads - 1), sizeof(ls_worker_arg_t));

    for (int i = 1; i < n_threads; i++) {
        p->args[i - 1].pool = p;
        p->args[i - 1].tid = i;
#ifdef _WIN32
        p->threads[i - 1] = (HANDLE)_beginthreadex(NULL, 0, ls_win_thread_entry, &p->args[i - 1], 0, NULL);
#else
        pthread_create(&p->threads[i - 1], NULL, ls_posix_thread_entry, &p->args[i - 1]);
#endif
    }
    return p;
}

void ls_pool_destroy(ls_pool_t *p) {
    if (!p) return;
    if (p->n_threads > 1) {
        atomic_store_explicit(&p->shutdown, 1, memory_order_release);
        atomic_fetch_add_explicit(&p->generation, 1, memory_order_release);
#ifdef _WIN32
        EnterCriticalSection(&p->cs);
        WakeAllConditionVariable(&p->cv);
        LeaveCriticalSection(&p->cs);
        WaitForMultipleObjects((DWORD)(p->n_threads - 1), p->threads, TRUE, INFINITE);
        for (int i = 0; i < p->n_threads - 1; i++) CloseHandle(p->threads[i]);
        DeleteCriticalSection(&p->cs);
#else
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
        for (int i = 0; i < p->n_threads - 1; i++) pthread_join(p->threads[i], NULL);
        pthread_cond_destroy(&p->cv);
        pthread_mutex_destroy(&p->mu);
#endif
        free(p->threads);
        free(p->args);
    }
    ls_aligned_free(p);
}

int ls_pool_size(const ls_pool_t *pool) {
    return pool ? pool->n_threads : 1;
}

void ls_pool_run(ls_pool_t *p, ls_task_fn fn, void *userdata) {
    if (!p || p->n_threads <= 1) {
        fn(0, 1, userdata);
        return;
    }

    p->current_fn = fn;
    p->current_ud = userdata;
    atomic_store_explicit(&p->active_workers, p->n_threads - 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->generation, 1, memory_order_release);

    /* Wake any workers that entered sleep */
#ifdef _WIN32
    WakeAllConditionVariable(&p->cv);
#else
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
#endif

    /* Caller executes shard 0 */
    fn(0, p->n_threads, userdata);

    /* Wait for worker shards to finish */
    int spins = 0;
    while (atomic_load_explicit(&p->active_workers, memory_order_acquire) > 0) {
        if (spins < 10000) {
            LS_PAUSE();
            spins++;
        } else {
#ifdef _WIN32
            SwitchToThread();
#else
            sched_yield();
#endif
            spins = 0;
        }
    }
}
