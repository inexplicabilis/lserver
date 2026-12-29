#include "ls_common.h"
#include "ls_gguf.h"
#include "ls_graph.h"
#include "ls_tokenizer.h"
#include "ls_sampler.h"
#include "ls_server.h"

int g_ls_verbose = 0;

static void print_usage(const char *prog) {
    fprintf(stderr,
        "lserver — Ultra-fast Architecture-Agnostic GGUF OpenAI-Compatible Server (Pure C)\n\n"
        "Usage: %s -m <model.gguf> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>       Path to ANY GGUF v2/v3 model file (required)\n"
        "  --host <ip>              Bind address (default: 127.0.0.1)\n"
        "  --port <port>            Listen port (default: 8080)\n"
        "  -t, --threads <n>        Worker threads (default: %d)\n"
        "  -c, --ctx-size <n>       Context window size (default: auto, up to 4096)\n"
        "  --api-key <key>          Optional Bearer API key for authentication\n"
        "  --rope-type <mode>       RoPE override: auto | normal | neox\n"
        "  --norm-offset <val>      Optional norm weight offset override (e.g. 1.0)\n"
        "  --inspect                Print auto-discovered architecture graph & exit\n"
        "  --dump-logits <id,...>   Run exact forward pass on token IDs & print logits JSON\n"
        "  --bench [n_gen]          Benchmark prompt prefill & decode tok/s & exit\n"
        "  -p, --prompt <text>      One-shot CLI text generation (instead of server)\n"
        "  -n, --n-predict <n>      Max tokens to generate in -p mode (default: 128)\n"
        "  --temp <float>           Sampling temperature in -p mode (default: 0.7)\n"
        "  --seed <uint64>          PRNG seed\n"
        "  -v, --verbose            Enable debug logging\n"
        "  -h, --help               Show this help\n",
        prog, ls_cpu_count());
}

static int run_bench(ls_model_t *m, int n_prompt, int n_gen) {
    if (n_prompt > m->n_ctx - n_gen - 1) n_prompt = LS_MAX(1, m->n_ctx / 2);
    int32_t *toks = (int32_t *)malloc((size_t)n_prompt * sizeof(int32_t));
    for (int i = 0; i < n_prompt; i++) toks[i] = (i + 1) % m->vocab_size;

    ls_model_reset_state(m);
    double t0 = ls_time_ms();
    ls_model_eval_prompt(m, toks, n_prompt, true);
    double pp_ms = ls_time_ms() - t0;

    ls_sampler_params_t sp = ls_sampler_default_params();
    sp.temperature = 0.0f;
    ls_sampler_t *s = ls_sampler_create(m->vocab_size, &sp);

    double t1 = ls_time_ms();
    int pos = n_prompt;
    for (int i = 0; i < n_gen && pos < m->n_ctx; i++) {
        int32_t tok = ls_sample(s, m->logits, NULL, 0);
        ls_model_eval_token(m, tok, pos++, true);
    }
    double tg_ms = ls_time_ms() - t1;

    printf("Benchmark Results (%s, threads=%d, SIMD=%s):\n",
           m->model_name, ls_pool_size(m->pool),
#if LS_HAS_AVX2
           "AVX2+FMA+F16C"
#else
           "Scalar"
#endif
    );
    printf("  Prefill (%d tokens): %.2f ms  (%.2f tok/s)\n", n_prompt, pp_ms, (double)n_prompt * 1000.0 / LS_MAX(pp_ms, 0.001));
    printf("  Decode  (%d tokens): %.2f ms  (%.2f tok/s)\n", n_gen,    tg_ms, (double)n_gen    * 1000.0 / LS_MAX(tg_ms, 0.001));

    ls_sampler_free(s);
    free(toks);
    return 0;
}

static int run_dump_logits(ls_model_t *m, const char *tok_csv) {
    int32_t toks[4096];
    int n = 0;
    const char *p = tok_csv;
    while (*p && n < 4096) {
        char *endp = NULL;
        long v = strtol(p, &endp, 10);
        if (endp == p) break;
        toks[n++] = (int32_t)v;
        p = endp;
        while (*p == ',' || *p == ' ') p++;
    }
    if (n == 0) { toks[0] = 0; n = 1; }
    ls_model_reset_state(m);
    ls_model_eval_prompt(m, toks, n, true);

    printf("{\"n_tokens\":%d,\"vocab_size\":%d,\"logits\":[", n, m->vocab_size);
    for (int i = 0; i < m->vocab_size; i++) {
        printf("%s%.7g", i > 0 ? "," : "", m->logits[i]);
    }
    printf("]}\n");
    return 0;
}

static int run_cli_prompt(ls_model_t *m, ls_tokenizer_t *tok, const char *prompt,
                          int n_predict, float temp, uint64_t seed) {
    int32_t *ptoks = (int32_t *)malloc((size_t)(m->n_ctx + 16) * sizeof(int32_t));
    int n_prompt = ls_tokenize(tok, prompt, ptoks, m->n_ctx - 1, tok->add_bos);
    if (n_prompt <= 0) { ptoks[0] = 0; n_prompt = 1; }

    double t0 = ls_time_ms();
    ls_model_eval_prompt(m, ptoks, n_prompt, true);
    double pp_ms = ls_time_ms() - t0;

    ls_sampler_params_t sp = ls_sampler_default_params();
    sp.temperature = temp;
    sp.seed = seed;
    ls_sampler_t *s = ls_sampler_create(m->vocab_size, &sp);

    int32_t *recent = (int32_t *)malloc((size_t)(n_prompt + n_predict + 8) * sizeof(int32_t));
    memcpy(recent, ptoks, (size_t)n_prompt * sizeof(int32_t));
    int n_recent = n_prompt;

    printf("%s", prompt);
    fflush(stdout);

    double t1 = ls_time_ms();
    int n_gen = 0, pos = n_prompt;
    for (int i = 0; i < n_predict && pos < m->n_ctx; i++) {
        int32_t nt = ls_sample(s, m->logits, recent, n_recent);
        if (ls_tokenizer_is_eog(tok, nt)) break;
        recent[n_recent++] = nt;
        n_gen++;
        char piece[256];
        ls_detokenize_one(tok, nt, piece, sizeof(piece));
        fputs(piece, stdout);
        fflush(stdout);
        if (i + 1 < n_predict && pos < m->n_ctx) ls_model_eval_token(m, nt, pos++, true);
    }
    double gen_ms = ls_time_ms() - t1;
    printf("\n");
    LS_LOG("CLI done | prefill=%d tok (%.1f tok/s) | gen=%d tok (%.1f tok/s)",
           n_prompt, (double)n_prompt * 1000.0 / LS_MAX(pp_ms, 0.001),
           n_gen, (double)n_gen * 1000.0 / LS_MAX(gen_ms, 0.001));

    ls_sampler_free(s);
    free(recent);
    free(ptoks);
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path  = NULL;
    const char *host        = "127.0.0.1";
    const char *api_key     = NULL;
    const char *cli_prompt  = NULL;
    const char *dump_logits = NULL;
    int   port        = 8080;
    int   n_predict   = 128;
    float temp        = 0.7f;
    uint64_t seed     = 0;
    bool  do_inspect  = false;
    bool  do_bench    = false;
    int   bench_gen   = 64;

    ls_model_opts_t opts;
    opts.n_ctx                = 0;
    opts.n_threads            = 0;
    opts.rope_style_override  = -1;
    opts.norm_offset_override = NAN;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(a, "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (strcmp(a, "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && i + 1 < argc) {
            opts.n_threads = atoi(argv[++i]);
        } else if ((strcmp(a, "-c") == 0 || strcmp(a, "--ctx-size") == 0) && i + 1 < argc) {
            opts.n_ctx = atoi(argv[++i]);
        } else if (strcmp(a, "--api-key") == 0 && i + 1 < argc) {
            api_key = argv[++i];
        } else if (strcmp(a, "--rope-type") == 0 && i + 1 < argc) {
            const char *rt = argv[++i];
            if (strcmp(rt, "normal") == 0) opts.rope_style_override = 0;
            else if (strcmp(rt, "neox") == 0) opts.rope_style_override = 1;
            else opts.rope_style_override = -1;
        } else if (strcmp(a, "--norm-offset") == 0 && i + 1 < argc) {
            opts.norm_offset_override = (float)atof(argv[++i]);
        } else if (strcmp(a, "--inspect") == 0) {
            do_inspect = true;
        } else if (strcmp(a, "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits = argv[++i];
        } else if (strcmp(a, "--bench") == 0) {
            do_bench = true;
            if (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0])) {
                bench_gen = atoi(argv[++i]);
            }
        } else if ((strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) && i + 1 < argc) {
            cli_prompt = argv[++i];
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--n-predict") == 0) && i + 1 < argc) {
            n_predict = atoi(argv[++i]);
        } else if (strcmp(a, "--temp") == 0 && i + 1 < argc) {
            temp = (float)atof(argv[++i]);
        } else if (strcmp(a, "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(a, "-v") == 0 || strcmp(a, "--verbose") == 0) {
            g_ls_verbose = 1;
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            LS_ERR("Unknown option: %s", a);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 1;
    }

    ls_model_t *model = ls_model_load(model_path, &opts);
    if (!model) return 1;

    ls_tokenizer_t *tok = ls_tokenizer_load(model->gguf, model->vocab_size);
    if (!tok) {
        ls_model_free(model);
        return 1;
    }

    int rc = 0;
    if (do_inspect) {
        ls_model_print_graph(model, stdout);
    } else if (dump_logits) {
        rc = run_dump_logits(model, dump_logits);
    } else if (do_bench) {
        ls_model_print_graph(model, stdout);
        rc = run_bench(model, 64, bench_gen);
    } else if (cli_prompt) {
        rc = run_cli_prompt(model, tok, cli_prompt, n_predict, temp, seed);
    } else {
        ls_model_print_graph(model, stderr);
        ls_server_cfg_t scfg = { .host = host, .port = port, .api_key = api_key };
        rc = ls_server_run(model, tok, &scfg);
    }

    ls_tokenizer_free(tok);
    ls_model_free(model);
    return rc;
}
