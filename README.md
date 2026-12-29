# lserver

**Ultra-fast, architecture-agnostic GGUF inference engine and OpenAI-compatible HTTP/SSE server written in pure C11.**

Unlike `llama-server`, which checks `general.architecture` against a hardcoded list of known model families and rejects unrecognized models, **lserver does not care what `general.architecture` says**. It inspects the GGUF file's actual tensor inventory, shapes, and metadata to dynamically compile a **per-layer execution graph** at load time.

## Key Features

- **Universal Architecture-Agnostic Graph Compiler (`src/ls_graph.c`)**:
  - Ignores architecture allowlists — even completely custom or invented `general.architecture` tags load and run.
  - Compiles **each layer independently** from its tensors, natively supporting heterogeneous & hybrid architectures:
    - **Attention**: Separate `Q/K/V`, Fused `QKV`, MHA / GQA / MQA, Per-Head & Full-Dim QK-Norm, RoPE (Interleaved & NeoX split-half, partial RoPE, scaled RoPE), ALiBi, Learned Positional Embeddings, Sliding Window Attention, Logit Softcapping.
    - **State-Space Models**: Mamba / SSM selective recurrence (`ssm_in`, `ssm_conv1d`, `ssm_x`, `ssm_dt`, `ssm_a`, `ssm_d`, `ssm_out`), even mixed with Attention layers in the same file.
    - **FFN & Mixture of Experts (MoE)**: Gated SwiGLU / GeGLU / ReGLU, Fused Gate+Up (Phi-3/4), Standard 2-Layer MLP (GPT-2 / Phi-2), 3D Packed Experts (`ffn_*_exps`), Split Per-Expert Tensors (`ffn_*.<e>`), Softmax/Sigmoid Top-K Routing, and Shared Experts.
    - **Norms & Residuals**: Auto-detected RMSNorm vs LayerNorm (with biases), Pre-Norm, Post-Norm (Gemma-2/3 / OLMo-2), Parallel Residual blocks (GPT-J / Phi-2 / Cohere / Falcon), Tied or Untied LM Heads, and multiple naming conventions (GGUF `blk.N.*`, HuggingFace `model.layers.N.*`, GPT-2 `h.N.*`, etc.).
- **Blazing Fast Pure-C Engine (`src/ls_kernels.c`, `src/ls_pool.c`)**:
  - **Zero-copy `mmap` / `MapViewOfFile`** GGUF v2 & v3 loader.
  - **Hand-tuned AVX2 + FMA + F16C SIMD kernels** with on-the-fly `Q8` / `Q8_K` activation quantization (`_mm256_maddubs_epi16`) for `Q4_K`, `Q6_K`, `Q5_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_K`, `Q2_K`, `Q3_K`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`, and `F32`.
  - **Weight-stationary batched prompt prefill (GEMM)** to amortize memory bandwidth across prompt tokens.
  - **Low-latency atomic spin+wait thread pool** with zero per-op OS thread creation overhead.
  - **FP16 KV Cache** with **Flash-style single-pass online-softmax attention** and **automatic prompt prefix caching**.
- **Zero-Dependency OpenAI-Compatible HTTP/1.1 + SSE Server (`src/ls_server.c`)**:
  - `POST /v1/chat/completions` (streaming SSE + non-streaming, auto-detected ChatML / Llama-3 / Gemma / Phi-3 / Mistral chat templates)
  - `POST /v1/completions` (streaming SSE + non-streaming)
  - `POST /v1/embeddings` (L2-normalized embeddings)
  - `GET /v1/models`, `GET /health`, `GET /architecture`, `POST /tokenize`, `POST /detokenize`
  - Built-in interactive Web UI & live Architecture Graph Inspector at `GET /`

## Build

**Windows (MinGW-w64 / MSYS2 UCRT64 GCC):**
```powershell
.\build.ps1
```

**Linux / macOS / Make:**
```bash
make
```

For a portable build without `-march=native`:
```powershell
.\build.ps1 -Portable
```

## Usage

**Start the OpenAI-compatible server:**
```bash
./lserver -m path/to/any-model.gguf --host 127.0.0.1 --port 8080 -t 16 -c 4096
```

**Inspect the auto-discovered computation graph of any GGUF:**
```bash
./lserver -m path/to/any-model.gguf --inspect
```

**Run a prefill + decode speed benchmark:**
```bash
./lserver -m path/to/any-model.gguf --bench 64
```

**One-shot CLI generation:**
```bash
./lserver -m path/to/any-model.gguf -p "Hello, world!" -n 128 --temp 0.7
```

**Query with `curl` or any OpenAI SDK (`openai` Python/JS, Cursor, Cline, etc.):**
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

## Verification Suite

Run the automated numerical-parity, heterogeneous-architecture, OpenAI HTTP/SSE, and Q4_K benchmark test suite:
```bash
python tests/test_lserver.py
```
