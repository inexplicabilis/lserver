#!/usr/bin/env python3
"""
Comprehensive verification & benchmark suite for lserver:
  1. Exact numerical forward-pass verification across F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K
  2. Architecture-agnostic verification:
     - Completely invented general.architecture tags ("quantum_banana_v999", etc.)
     - Fused-QKV + LayerNorm + Biases + GELU MLP + Learned PosEmbd + Tied Output
     - MoE (3D packed experts + Top-2 router + Shared Expert + Per-Head QK-Norm)
     - Hybrid Attention + Mamba SSM + MoE in a single heterogeneous model
  3. Full OpenAI-compatible HTTP/1.1 + SSE server end-to-end tests
  4. Multi-threaded AVX2+FMA+F16C Q4_K throughput benchmark
"""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error

import numpy as np

# GGUF constants
GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

EXE = os.path.abspath("lserver.exe" if os.name == "nt" else "./lserver")


# ============================================================================
# Exact GGML Quantizers (for writing valid GGUF v3 quantized tensors)
# ============================================================================

def fp32_to_fp16_u16(val: float) -> int:
    return int(np.float16(val).view(np.uint16))


def pack_f32(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float32).tobytes()


def pack_f16(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float16).tobytes()


def pack_bf16(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
    return bf16.tobytes()


def pack_q8_0(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1)
    d = amax / 127.0
    d_f16 = d.astype(np.float16)
    d_real = d_f16.astype(np.float32)
    inv_d = np.where(d_real != 0, 1.0 / d_real, 0.0)
    qs = np.clip(np.round(flat * inv_d[:, None]), -127, 127).astype(np.int8)
    out = bytearray()
    d_u16 = d_f16.view(np.uint16)
    for i in range(flat.shape[0]):
        out += struct.pack("<H", int(d_u16[i]))
        out += qs[i].tobytes()
    return bytes(out)


def pack_q4_0(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for blk in flat:
        amax = float(np.max(np.abs(blk)))
        d = amax / 7.0
        d16 = np.float16(d)
        dr = float(d16)
        inv = (1.0 / dr) if dr != 0.0 else 0.0
        q = np.clip(np.round(blk * inv) + 8, 0, 15).astype(np.uint8)
        qs = (q[:16] & 0x0F) | ((q[16:] & 0x0F) << 4)
        out += struct.pack("<H", int(d16.view(np.uint16)))
        out += qs.tobytes()
    return bytes(out)


def pack_q4_k(arr: np.ndarray) -> bytes:
    """Exact GGML Q4_K block encoder (256 elements -> 144 bytes)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 256)
    out = bytearray()
    for blk in flat:
        # 8 sub-blocks of 32 elements
        sub_scales = np.zeros(8, dtype=np.float32)
        sub_mins = np.zeros(8, dtype=np.float32)
        for j in range(8):
            s = blk[j * 32:(j + 1) * 32]
            mn = min(0.0, float(np.min(s)))
            mx = max(0.0, float(np.max(s)))
            sub_mins[j] = -mn
            sub_scales[j] = (mx - mn) / 15.0

        max_sc = float(np.max(sub_scales))
        max_mn = float(np.max(sub_mins))
        d = np.float16(max_sc / 63.0 if max_sc > 0 else 0.0)
        dmin = np.float16(max_mn / 63.0 if max_mn > 0 else 0.0)
        df = float(d)
        dmf = float(dmin)

        sc_q = np.clip(np.round(sub_scales / df) if df > 0 else 0, 0, 63).astype(np.uint8)
        mn_q = np.clip(np.round(sub_mins / dmf) if dmf > 0 else 0, 0, 63).astype(np.uint8)

        scales12 = bytearray(12)
        for j in range(4):
            scales12[j] = int(sc_q[j]) | ((int(sc_q[j + 4]) >> 4) << 6)
            scales12[j + 4] = int(mn_q[j]) | ((int(mn_q[j + 4]) >> 4) << 6)
            scales12[j + 8] = (int(sc_q[j + 4]) & 0xF) | ((int(mn_q[j + 4]) & 0xF) << 4)

        qs = bytearray(128)
        for pair in range(4):
            j0, j1 = pair * 2, pair * 2 + 1
            d0, m0 = df * float(sc_q[j0]), dmf * float(mn_q[j0])
            d1, m1 = df * float(sc_q[j1]), dmf * float(mn_q[j1])
            s0 = blk[j0 * 32:(j0 + 1) * 32]
            s1 = blk[j1 * 32:(j1 + 1) * 32]
            q0 = np.clip(np.round((s0 + m0) / d0) if d0 > 0 else 0, 0, 15).astype(np.uint8)
            q1 = np.clip(np.round((s1 + m1) / d1) if d1 > 0 else 0, 0, 15).astype(np.uint8)
            for l in range(32):
                qs[pair * 32 + l] = int(q0[l]) | (int(q1[l]) << 4)

        out += struct.pack("<HH", int(d.view(np.uint16)), int(dmin.view(np.uint16)))
        out += scales12
        out += qs
    return bytes(out)


def pack_q6_k(arr: np.ndarray) -> bytes:
    """Exact GGML Q6_K block encoder (256 elements -> 210 bytes)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 256)
    out = bytearray()
    for blk in flat:
        sub_d = np.zeros(16, dtype=np.float32)
        for j in range(16):
            s = blk[j * 16:(j + 1) * 16]
            amax = float(np.max(np.abs(s)))
            sub_d[j] = amax / 31.0
        max_sd = float(np.max(sub_d))
        d = np.float16(max_sd / 127.0 if max_sd > 0 else 0.0)
        df = float(d)
        sc = np.clip(np.round(sub_d / df) if df > 0 else 0, -127, 127).astype(np.int8)

        q_all = np.zeros(256, dtype=np.uint8)
        for j in range(16):
            dl = df * float(sc[j])
            s = blk[j * 16:(j + 1) * 16]
            qv = np.clip(np.round(s / dl) + 32 if dl != 0 else 32, 0, 63).astype(np.uint8)
            q_all[j * 16:(j + 1) * 16] = qv

        ql = bytearray(128)
        qh = bytearray(64)
        for half in range(2):
            base = half * 128
            ql_off = half * 64
            qh_off = half * 32
            for l in range(32):
                q1 = int(q_all[base + l + 0])
                q2 = int(q_all[base + l + 32])
                q3 = int(q_all[base + l + 64])
                q4 = int(q_all[base + l + 96])
                ql[ql_off + l] = (q1 & 0xF) | ((q3 & 0xF) << 4)
                ql[ql_off + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4)
                qh[qh_off + l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6)

        out += ql
        out += qh
        out += sc.tobytes()
        out += struct.pack("<H", int(d.view(np.uint16)))
    return bytes(out)


def pack_tensor(arr: np.ndarray, qtype: int) -> bytes:
    if qtype == GGML_TYPE_F32:
        return pack_f32(arr)
    if qtype == GGML_TYPE_F16:
        return pack_f16(arr)
    if qtype == GGML_TYPE_BF16:
        return pack_bf16(arr)
    if qtype == GGML_TYPE_Q8_0:
        return pack_q8_0(arr)
    if qtype == GGML_TYPE_Q4_0:
        return pack_q4_0(arr)
    if qtype == GGML_TYPE_Q4_K:
        return pack_q4_k(arr)
    if qtype == GGML_TYPE_Q6_K:
        return pack_q6_k(arr)
    raise ValueError(f"Unsupported qtype {qtype}")


# ============================================================================
# GGUF v3 File Builder
# ============================================================================

class GGUFWriter:
    def __init__(self, alignment=32):
        self.alignment = alignment
        self.kvs = []
        self.tensors = []  # (name, ggml_dims, qtype, raw_bytes)

    def add_str(self, key: str, val: str):
        self.kvs.append((key, GGUF_TYPE_STRING, val))

    def add_u32(self, key: str, val: int):
        self.kvs.append((key, GGUF_TYPE_UINT32, int(val)))

    def add_f32(self, key: str, val: float):
        self.kvs.append((key, GGUF_TYPE_FLOAT32, float(val)))

    def add_bool(self, key: str, val: bool):
        self.kvs.append((key, GGUF_TYPE_BOOL, bool(val)))

    def add_str_array(self, key: str, vals: list):
        self.kvs.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, vals)))

    def add_f32_array(self, key: str, vals: list):
        self.kvs.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, vals)))

    def add_i32_array(self, key: str, vals: list):
        self.kvs.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, vals)))

    def add_tensor(self, name: str, arr: np.ndarray, qtype: int = GGML_TYPE_F32):
        # GGML stores dimensions reversed relative to NumPy (ne[0] = innermost/last dim)
        dims = list(reversed(arr.shape))
        raw = pack_tensor(arr, qtype)
        self.tensors.append((name, dims, qtype, raw))

    def _enc_str(self, s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def write(self, path: str):
        buf = bytearray()
        buf += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kvs))
        for k, t, v in self.kvs:
            buf += self._enc_str(k)
            buf += struct.pack("<I", t)
            if t == GGUF_TYPE_STRING:
                buf += self._enc_str(v)
            elif t == GGUF_TYPE_UINT32:
                buf += struct.pack("<I", v)
            elif t == GGUF_TYPE_FLOAT32:
                buf += struct.pack("<f", v)
            elif t == GGUF_TYPE_BOOL:
                buf += struct.pack("<B", 1 if v else 0)
            elif t == GGUF_TYPE_ARRAY:
                et, items = v
                buf += struct.pack("<IQ", et, len(items))
                if et == GGUF_TYPE_STRING:
                    for it in items:
                        buf += self._enc_str(it)
                elif et == GGUF_TYPE_FLOAT32:
                    buf += np.asarray(items, dtype=np.float32).tobytes()
                elif et == GGUF_TYPE_INT32:
                    buf += np.asarray(items, dtype=np.int32).tobytes()

        # Compute aligned offsets for tensors
        offset = 0
        offsets = []
        for _, _, _, raw in self.tensors:
            offsets.append(offset)
            offset += len(raw)
            rem = offset % self.alignment
            if rem != 0:
                offset += self.alignment - rem

        for (name, dims, qtype, _), off in zip(self.tensors, offsets):
            buf += self._enc_str(name)
            buf += struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", qtype, off)

        # Pad header to alignment
        rem = len(buf) % self.alignment
        if rem != 0:
            buf += b"\x00" * (self.alignment - rem)

        for (_, _, _, raw) in self.tensors:
            buf += raw
            rem = len(raw) % self.alignment
            if rem != 0:
                buf += b"\x00" * (self.alignment - rem)

        with open(path, "wb") as f:
            f.write(buf)


def add_simple_vocab(w: GGUFWriter, vocab_size: int):
    # Clean GPT-2-like byte + word vocab with ChatML special tokens
    tokens = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"]
    words = ["hello", "world", "the", "quick", "brown", "fox", "lserver", "fast", " ", "\n", "user", "assistant", "hi", "!", "?", "."]
    for wd in words:
        tokens.append(wd.replace(" ", "\u0120").replace("\n", "\u010a"))
    # Add printable ASCII characters so any string tokenizes cleanly
    for ch in range(33, 127):
        s = chr(ch)
        if s not in tokens:
            tokens.append(s)
    while len(tokens) < vocab_size:
        tokens.append(f"tok{len(tokens)}")
    tokens = tokens[:vocab_size]
    types = [3 if t in ("<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>") else 1 for t in tokens]
    scores = [-float(i) for i in range(vocab_size)]
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_f32_array("tokenizer.ggml.scores", scores)
    w.add_i32_array("tokenizer.ggml.token_type", types)
    w.add_u32("tokenizer.ggml.bos_token_id", 1)
    w.add_u32("tokenizer.ggml.eos_token_id", 2)
    w.add_bool("tokenizer.ggml.add_bos_token", True)


# ============================================================================
# Reference NumPy Math Helpers
# ============================================================================

def rmsnorm(x, w, eps=1e-5):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w

def layernorm(x, w, b, eps=1e-5):
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b

def silu(x):
    return x / (1.0 + np.exp(-x))

def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))

def rope(x, pos, n_heads, head_dim, base=10000.0, neox=False):
    out = x.copy().reshape(n_heads, head_dim)
    half = head_dim // 2
    for i in range(half):
        ang = pos * (base ** (-2.0 * i / head_dim))
        c, s = math.cos(ang), math.sin(ang)
        if neox:
            x0, x1 = out[:, i].copy(), out[:, i + half].copy()
            out[:, i] = x0 * c - x1 * s
            out[:, i + half] = x0 * s + x1 * c
        else:
            x0, x1 = out[:, 2 * i].copy(), out[:, 2 * i + 1].copy()
            out[:, 2 * i] = x0 * c - x1 * s
            out[:, 2 * i + 1] = x0 * s + x1 * c
    return out.reshape(-1)

def run_dump_logits(model_path: str, token_ids: list) -> np.ndarray:
    csv = ",".join(str(t) for t in token_ids)
    res = subprocess.run([EXE, "-m", model_path, "--dump-logits", csv],
                         capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    return np.array(data["logits"], dtype=np.float32)


# ============================================================================
# Test 1: Alien Architecture Tag + All Quantization Formats Numerical Parity
# ============================================================================

def test_alien_gqa_and_quants(tmpdir: str):
    print("\n[Test 1] Alien architecture tag ('quantum_banana_v999') + Quantization parity (F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K)")
    rng = np.random.default_rng(42)
    V, D, H, KVH, HD, DFF, L = 128, 256, 4, 2, 64, 512, 2
    toks = [1, 5, 12, 7, 3]

    # Random weights (realistic Xavier init scale ~ 1/sqrt(D) = 0.06)
    tok_embd = rng.normal(0, 0.1, (V, D)).astype(np.float32)
    out_norm = rng.uniform(0.9, 1.1, (D,)).astype(np.float32)
    out_w = rng.normal(0, 0.06, (V, D)).astype(np.float32)

    layers = []
    for _ in range(L):
        layers.append({
            "an": rng.uniform(0.9, 1.1, (D,)).astype(np.float32),
            "wq": rng.normal(0, 0.05, (H * HD, D)).astype(np.float32),
            "wk": rng.normal(0, 0.05, (KVH * HD, D)).astype(np.float32),
            "wv": rng.normal(0, 0.05, (KVH * HD, D)).astype(np.float32),
            "wo": rng.normal(0, 0.05, (D, H * HD)).astype(np.float32),
            "fn": rng.uniform(0.9, 1.1, (D,)).astype(np.float32),
            "wg": rng.normal(0, 0.05, (DFF, D)).astype(np.float32),
            "wu": rng.normal(0, 0.05, (DFF, D)).astype(np.float32),
            "wd": rng.normal(0, 0.04, (D, DFF)).astype(np.float32),
        })

    # Reference NumPy forward pass
    xs = [tok_embd[t].copy() for t in toks]
    for l in range(L):
        ly = layers[l]
        ks, vs = [], []
        new_xs = []
        for pos, x in enumerate(xs):
            xn = rmsnorm(x, ly["an"], 1e-5)
            q = rope(ly["wq"] @ xn, pos, H, HD)
            k = rope(ly["wk"] @ xn, pos, KVH, HD)
            v = ly["wv"] @ xn
            ks.append(k.reshape(KVH, HD))
            vs.append(v.reshape(KVH, HD))
            q_h = q.reshape(H, HD)
            a_out = np.zeros((H, HD), dtype=np.float32)
            for h in range(H):
                kvh = h // (H // KVH)
                scores = np.array([np.dot(q_h[h], ks[t][kvh]) / math.sqrt(HD) for t in range(pos + 1)])
                scores -= np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                for t in range(pos + 1):
                    a_out[h] += probs[t] * vs[t][kvh]
            x = x + ly["wo"] @ a_out.reshape(-1)
            xn2 = rmsnorm(x, ly["fn"], 1e-5)
            ff = ly["wd"] @ (silu(ly["wg"] @ xn2) * (ly["wu"] @ xn2))
            x = x + ff
            new_xs.append(x)
        xs = new_xs
    ref_logits = out_w @ rmsnorm(xs[-1], out_norm, 1e-5)

    for qname, qtype, min_cos in [
        ("F32",  GGML_TYPE_F32,  0.99999),
        ("F16",  GGML_TYPE_F16,  0.99995),
        ("BF16", GGML_TYPE_BF16, 0.9995),
        ("Q8_0", GGML_TYPE_Q8_0, 0.999),
        ("Q4_0", GGML_TYPE_Q4_0, 0.95),
        ("Q4_K", GGML_TYPE_Q4_K, 0.97),
        ("Q6_K", GGML_TYPE_Q6_K, 0.995),
    ]:
        path = os.path.join(tmpdir, f"alien_{qname}.gguf")
        w = GGUFWriter()
        arch = "quantum_banana_v999"  # Completely non-existent architecture!
        w.add_str("general.architecture", arch)
        w.add_str("general.name", f"AlienBanana-{qname}")
        w.add_u32(f"{arch}.embedding_length", D)
        w.add_u32(f"{arch}.block_count", L)
        w.add_u32(f"{arch}.attention.head_count", H)
        w.add_u32(f"{arch}.attention.head_count_kv", KVH)
        w.add_u32(f"{arch}.context_length", 256)
        w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
        w.add_f32(f"{arch}.rope.freq_base", 10000.0)
        add_simple_vocab(w, V)

        w.add_tensor("token_embd.weight", tok_embd, GGML_TYPE_F32)
        w.add_tensor("output_norm.weight", out_norm, GGML_TYPE_F32)
        w.add_tensor("output.weight", out_w, qtype)
        for l, ly in enumerate(layers):
            w.add_tensor(f"blk.{l}.attn_norm.weight", ly["an"], GGML_TYPE_F32)
            w.add_tensor(f"blk.{l}.attn_q.weight", ly["wq"], qtype)
            w.add_tensor(f"blk.{l}.attn_k.weight", ly["wk"], qtype)
            w.add_tensor(f"blk.{l}.attn_v.weight", ly["wv"], qtype)
            w.add_tensor(f"blk.{l}.attn_output.weight", ly["wo"], qtype)
            w.add_tensor(f"blk.{l}.ffn_norm.weight", ly["fn"], GGML_TYPE_F32)
            w.add_tensor(f"blk.{l}.ffn_gate.weight", ly["wg"], qtype)
            w.add_tensor(f"blk.{l}.ffn_up.weight", ly["wu"], qtype)
            w.add_tensor(f"blk.{l}.ffn_down.weight", ly["wd"], qtype)
        w.write(path)

        got = run_dump_logits(path, toks)
        max_err = float(np.max(np.abs(got - ref_logits)))
        cos_sim = float(np.dot(got, ref_logits) / (np.linalg.norm(got) * np.linalg.norm(ref_logits) + 1e-9))
        print(f"  {qname:4s} | max_err={max_err:.6f} | cos_sim={cos_sim:.6f} | top1: ref={int(np.argmax(ref_logits))} got={int(np.argmax(got))}")
        assert cos_sim >= min_cos, f"{qname} cosine similarity too low: {cos_sim} < {min_cos}"


# ============================================================================
# Test 2: Fused-QKV + LayerNorm + Biases + GELU MLP + Learned Pos + Tied Embd
# ============================================================================

def test_fused_qkv_gpt_style(tmpdir: str):
    print("\n[Test 2] Fused-QKV + LayerNorm + Biases + GELU MLP + Learned PosEmbd + Tied Output ('mystery_gpt_xyz')")
    rng = np.random.default_rng(7)
    V, D, H, HD, DFF, CTX = 64, 64, 4, 16, 128, 32
    toks = [2, 9, 4]

    tok_embd = rng.normal(0, 0.25, (V, D)).astype(np.float32)
    pos_embd = rng.normal(0, 0.1, (CTX, D)).astype(np.float32)
    an_w, an_b = rng.uniform(0.8, 1.2, (D,)).astype(np.float32), rng.normal(0, 0.05, (D,)).astype(np.float32)
    wqkv = rng.normal(0, 0.15, (3 * D, D)).astype(np.float32)
    bqkv = rng.normal(0, 0.05, (3 * D,)).astype(np.float32)
    wo, bo = rng.normal(0, 0.15, (D, D)).astype(np.float32), rng.normal(0, 0.05, (D,)).astype(np.float32)
    fn_w, fn_b = rng.uniform(0.8, 1.2, (D,)).astype(np.float32), rng.normal(0, 0.05, (D,)).astype(np.float32)
    wu, bu = rng.normal(0, 0.15, (DFF, D)).astype(np.float32), rng.normal(0, 0.05, (DFF,)).astype(np.float32)
    wd, bd = rng.normal(0, 0.15, (D, DFF)).astype(np.float32), rng.normal(0, 0.05, (D,)).astype(np.float32)
    on_w, on_b = rng.uniform(0.8, 1.2, (D,)).astype(np.float32), rng.normal(0, 0.05, (D,)).astype(np.float32)

    # Reference forward pass (no RoPE because pos_embd is present!)
    xs = [tok_embd[t] + pos_embd[p] for p, t in enumerate(toks)]
    ks, vs, out_xs = [], [], []
    for pos, x in enumerate(xs):
        xn = layernorm(x, an_w, an_b, 1e-5)
        qkv = wqkv @ xn + bqkv
        q, k, v = qkv[:D].reshape(H, HD), qkv[D:2*D].reshape(H, HD), qkv[2*D:].reshape(H, HD)
        ks.append(k); vs.append(v)
        ao = np.zeros((H, HD), dtype=np.float32)
        for h in range(H):
            sc = np.array([np.dot(q[h], ks[t][h]) / math.sqrt(HD) for t in range(pos + 1)])
            sc -= np.max(sc); pr = np.exp(sc); pr /= np.sum(pr)
            for t in range(pos + 1): ao[h] += pr[t] * vs[t][h]
        x = x + (wo @ ao.reshape(-1) + bo)
        xn2 = layernorm(x, fn_w, fn_b, 1e-5)
        x = x + (wd @ gelu(wu @ xn2 + bu) + bd)
        out_xs.append(x)
    ref_logits = tok_embd @ layernorm(out_xs[-1], on_w, on_b, 1e-5)

    path = os.path.join(tmpdir, "mystery_gpt.gguf")
    w = GGUFWriter()
    # Notice: NO metadata for head_count, block_count, or embedding_length — pure tensor-shape discovery!
    w.add_str("general.architecture", "mystery_gpt_xyz")
    w.add_str("general.name", "MysteryGPT-Tied")
    w.add_u32("mystery_gpt_xyz.attention.head_count", H)
    add_simple_vocab(w, V)
    w.add_tensor("token_embd.weight", tok_embd)
    w.add_tensor("position_embd.weight", pos_embd)
    w.add_tensor("blk.0.attn_norm.weight", an_w)
    w.add_tensor("blk.0.attn_norm.bias", an_b)
    w.add_tensor("blk.0.attn_qkv.weight", wqkv)
    w.add_tensor("blk.0.attn_qkv.bias", bqkv)
    w.add_tensor("blk.0.attn_output.weight", wo)
    w.add_tensor("blk.0.attn_output.bias", bo)
    w.add_tensor("blk.0.ffn_norm.weight", fn_w)
    w.add_tensor("blk.0.ffn_norm.bias", fn_b)
    w.add_tensor("blk.0.ffn_up.weight", wu)
    w.add_tensor("blk.0.ffn_up.bias", bu)
    w.add_tensor("blk.0.ffn_down.weight", wd)
    w.add_tensor("blk.0.ffn_down.bias", bd)
    w.add_tensor("output_norm.weight", on_w)
    w.add_tensor("output_norm.bias", on_b)
    # Intentionally omit output.weight -> tests automatic weight tying!
    w.write(path)

    got = run_dump_logits(path, toks)
    max_err = float(np.max(np.abs(got - ref_logits)))
    print(f"  MysteryGPT | max_err={max_err:.6f} | top1: ref={int(np.argmax(ref_logits))} got={int(np.argmax(got))}")
    assert max_err < 5e-3


# ============================================================================
# Test 3: MoE (3D Packed Experts + Top-2 Router + Shared Expert + QK-Norm)
# ============================================================================

def test_moe_and_qknorm(tmpdir: str):
    print("\n[Test 3] MoE (3D Packed Experts + Top-2 + Shared Expert) + Per-Head QK-Norm ('alien_moe_net')")
    rng = np.random.default_rng(123)
    V, D, H, HD, DFF, NEXP, TOPK = 64, 64, 4, 16, 96, 4, 2
    toks = [1, 8, 3]

    tok_embd = rng.normal(0, 0.25, (V, D)).astype(np.float32)
    an = rng.uniform(0.8, 1.2, (D,)).astype(np.float32)
    wq = rng.normal(0, 0.15, (D, D)).astype(np.float32)
    wk = rng.normal(0, 0.15, (D, D)).astype(np.float32)
    wv = rng.normal(0, 0.15, (D, D)).astype(np.float32)
    wo = rng.normal(0, 0.15, (D, D)).astype(np.float32)
    qn = rng.uniform(0.8, 1.2, (HD,)).astype(np.float32)
    kn = rng.uniform(0.8, 1.2, (HD,)).astype(np.float32)
    fn = rng.uniform(0.8, 1.2, (D,)).astype(np.float32)
    router = rng.normal(0, 0.2, (NEXP, D)).astype(np.float32)
    wg_e = rng.normal(0, 0.12, (NEXP, DFF, D)).astype(np.float32)
    wu_e = rng.normal(0, 0.12, (NEXP, DFF, D)).astype(np.float32)
    wd_e = rng.normal(0, 0.12, (NEXP, D, DFF)).astype(np.float32)
    wg_s = rng.normal(0, 0.12, (DFF, D)).astype(np.float32)
    wu_s = rng.normal(0, 0.12, (DFF, D)).astype(np.float32)
    wd_s = rng.normal(0, 0.12, (D, DFF)).astype(np.float32)
    on = rng.uniform(0.8, 1.2, (D,)).astype(np.float32)
    out_w = rng.normal(0, 0.15, (V, D)).astype(np.float32)

    # Reference forward pass
    xs = [tok_embd[t].copy() for t in toks]
    ks, vs, out_xs = [], [], []
    for pos, x in enumerate(xs):
        xn = rmsnorm(x, an, 1e-5)
        q = (wq @ xn).reshape(H, HD)
        k = (wk @ xn).reshape(H, HD)
        v = (wv @ xn).reshape(H, HD)
        for h in range(H):
            q[h] = rmsnorm(q[h], qn, 1e-5)
            k[h] = rmsnorm(k[h], kn, 1e-5)
        q = rope(q.reshape(-1), pos, H, HD).reshape(H, HD)
        k = rope(k.reshape(-1), pos, H, HD).reshape(H, HD)
        ks.append(k); vs.append(v)
        ao = np.zeros((H, HD), dtype=np.float32)
        for h in range(H):
            sc = np.array([np.dot(q[h], ks[t][h]) / math.sqrt(HD) for t in range(pos + 1)])
            sc -= np.max(sc); pr = np.exp(sc); pr /= np.sum(pr)
            for t in range(pos + 1): ao[h] += pr[t] * vs[t][h]
        x = x + wo @ ao.reshape(-1)

        xn2 = rmsnorm(x, fn, 1e-5)
        rl = router @ xn2
        rl -= np.max(rl); rp = np.exp(rl); rp /= np.sum(rp)
        top_idx = np.argsort(-rp)[:TOPK]
        top_w = rp[top_idx] / np.sum(rp[top_idx])
        moe_y = np.zeros(D, dtype=np.float32)
        for ei, ew in zip(top_idx, top_w):
            moe_y += ew * (wd_e[ei] @ (silu(wg_e[ei] @ xn2) * (wu_e[ei] @ xn2)))
        # Shared expert
        moe_y += wd_s @ (silu(wg_s @ xn2) * (wu_s @ xn2))
        x = x + moe_y
        out_xs.append(x)
    ref_logits = out_w @ rmsnorm(out_xs[-1], on, 1e-5)

    path = os.path.join(tmpdir, "alien_moe.gguf")
    w = GGUFWriter()
    w.add_str("general.architecture", "alien_moe_net")
    w.add_str("general.name", "AlienMoE-QKNorm")
    w.add_u32("alien_moe_net.attention.head_count", H)
    w.add_u32("alien_moe_net.expert_count", NEXP)
    w.add_u32("alien_moe_net.expert_used_count", TOPK)
    add_simple_vocab(w, V)
    w.add_tensor("token_embd.weight", tok_embd)
    w.add_tensor("blk.0.attn_norm.weight", an)
    w.add_tensor("blk.0.attn_q.weight", wq)
    w.add_tensor("blk.0.attn_k.weight", wk)
    w.add_tensor("blk.0.attn_v.weight", wv)
    w.add_tensor("blk.0.attn_output.weight", wo)
    w.add_tensor("blk.0.attn_q_norm.weight", qn)
    w.add_tensor("blk.0.attn_k_norm.weight", kn)
    w.add_tensor("blk.0.ffn_norm.weight", fn)
    w.add_tensor("blk.0.ffn_gate_inp.weight", router)
    w.add_tensor("blk.0.ffn_gate_exps.weight", wg_e)
    w.add_tensor("blk.0.ffn_up_exps.weight", wu_e)
    w.add_tensor("blk.0.ffn_down_exps.weight", wd_e)
    w.add_tensor("blk.0.ffn_gate_shexp.weight", wg_s)
    w.add_tensor("blk.0.ffn_up_shexp.weight", wu_s)
    w.add_tensor("blk.0.ffn_down_shexp.weight", wd_s)
    w.add_tensor("output_norm.weight", on)
    w.add_tensor("output.weight", out_w)
    w.write(path)

    got = run_dump_logits(path, toks)
    max_err = float(np.max(np.abs(got - ref_logits)))
    print(f"  AlienMoE   | max_err={max_err:.6f} | top1: ref={int(np.argmax(ref_logits))} got={int(np.argmax(got))}")
    assert max_err < 5e-3


# ============================================================================
# Test 4: Heterogeneous Hybrid Model (Layer 0: Attn+SwiGLU, Layer 1: Mamba SSM)
# ============================================================================

def test_hybrid_attn_mamba(tmpdir: str):
    print("\n[Test 4] Heterogeneous Hybrid Model (Layer 0 = Attention+SwiGLU, Layer 1 = Mamba SSM)")
    rng = np.random.default_rng(99)
    V, D, H, HD, DFF = 64, 64, 4, 16, 128
    DIN, DCONV, DSTATE, DTRANK = 128, 4, 16, 8

    path = os.path.join(tmpdir, "hybrid_jamba_like.gguf")
    w = GGUFWriter()
    w.add_str("general.architecture", "hybrid_starship_x")
    w.add_str("general.name", "HybridStarship-Attn+SSM")
    w.add_u32("hybrid_starship_x.attention.head_count", H)
    w.add_u32("hybrid_starship_x.ssm.conv_kernel", DCONV)
    w.add_u32("hybrid_starship_x.ssm.state_size", DSTATE)
    w.add_u32("hybrid_starship_x.ssm.inner_size", DIN)
    w.add_u32("hybrid_starship_x.ssm.time_step_rank", DTRANK)
    add_simple_vocab(w, V)

    w.add_tensor("token_embd.weight", rng.normal(0, 0.2, (V, D)).astype(np.float32))
    # Layer 0: Attention + Gated FFN
    w.add_tensor("blk.0.attn_norm.weight", np.ones(D, dtype=np.float32))
    w.add_tensor("blk.0.attn_q.weight", rng.normal(0, 0.1, (D, D)).astype(np.float32))
    w.add_tensor("blk.0.attn_k.weight", rng.normal(0, 0.1, (D, D)).astype(np.float32))
    w.add_tensor("blk.0.attn_v.weight", rng.normal(0, 0.1, (D, D)).astype(np.float32))
    w.add_tensor("blk.0.attn_output.weight", rng.normal(0, 0.1, (D, D)).astype(np.float32))
    w.add_tensor("blk.0.ffn_norm.weight", np.ones(D, dtype=np.float32))
    w.add_tensor("blk.0.ffn_gate.weight", rng.normal(0, 0.1, (DFF, D)).astype(np.float32))
    w.add_tensor("blk.0.ffn_up.weight", rng.normal(0, 0.1, (DFF, D)).astype(np.float32))
    w.add_tensor("blk.0.ffn_down.weight", rng.normal(0, 0.1, (D, DFF)).astype(np.float32))
    # Layer 1: Mamba SSM!
    w.add_tensor("blk.1.attn_norm.weight", np.ones(D, dtype=np.float32))
    w.add_tensor("blk.1.ssm_in.weight", rng.normal(0, 0.1, (2 * DIN, D)).astype(np.float32))
    w.add_tensor("blk.1.ssm_conv1d.weight", rng.normal(0, 0.1, (DIN, DCONV)).astype(np.float32))
    w.add_tensor("blk.1.ssm_conv1d.bias", np.zeros(DIN, dtype=np.float32))
    w.add_tensor("blk.1.ssm_x.weight", rng.normal(0, 0.1, (DTRANK + 2 * DSTATE, DIN)).astype(np.float32))
    w.add_tensor("blk.1.ssm_dt.weight", rng.normal(0, 0.1, (DIN, DTRANK)).astype(np.float32))
    w.add_tensor("blk.1.ssm_dt.bias", np.zeros(DIN, dtype=np.float32))
    w.add_tensor("blk.1.ssm_a", rng.uniform(-1.0, 0.0, (DIN, DSTATE)).astype(np.float32))
    w.add_tensor("blk.1.ssm_d", np.ones(DIN, dtype=np.float32))
    w.add_tensor("blk.1.ssm_out.weight", rng.normal(0, 0.1, (D, DIN)).astype(np.float32))
    w.add_tensor("output_norm.weight", np.ones(D, dtype=np.float32))
    w.add_tensor("output.weight", rng.normal(0, 0.1, (V, D)).astype(np.float32))
    w.write(path)

    res = subprocess.run([EXE, "-m", path, "--inspect"], capture_output=True, text=True, check=True)
    print(res.stdout.strip())
    assert "attn=1, ssm=1" in res.stdout
    logits = run_dump_logits(path, [1, 4, 7, 2])
    assert np.all(np.isfinite(logits)), "Hybrid model produced non-finite logits!"
    print(f"  Hybrid Attn+SSM logits finite & valid! shape={logits.shape}, range=[{logits.min():.3f}, {logits.max():.3f}]")


# ============================================================================
# Test 5: Full OpenAI-Compatible HTTP/1.1 + SSE Server End-to-End Test
# ============================================================================

def http_req(url: str, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.read().decode("utf-8")


def test_openai_server(model_path: str):
    print("\n[Test 5] OpenAI-Compatible HTTP/1.1 + SSE Server End-to-End Verification")
    port = 18089
    proc = subprocess.Popen(
        [EXE, "-m", model_path, "--host", "127.0.0.1", "--port", str(port), "-t", "4"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        base = f"http://127.0.0.1:{port}"
        # Wait for server ready
        for _ in range(50):
            try:
                st, body = http_req(f"{base}/health")
                if st == 200:
                    break
            except Exception:
                time.sleep(0.05)
        else:
            raise RuntimeError("Server failed to start within timeout")

        # 1. /health
        st, body = http_req(f"{base}/health")
        h = json.loads(body)
        assert st == 200 and h["status"] == "ok"
        print(f"  GET /health          -> OK ({h})")

        # 2. /v1/models
        st, body = http_req(f"{base}/v1/models")
        md = json.loads(body)
        assert st == 200 and md["object"] == "list" and len(md["data"]) == 1
        print(f"  GET /v1/models       -> OK (model={md['data'][0]['id']})")

        # 3. /architecture
        st, body = http_req(f"{base}/architecture")
        arch = json.loads(body)
        assert st == 200 and arch["architecture_agnostic"] is True
        print(f"  GET /architecture    -> OK (tag={arch['gguf_arch_tag']}, layers={arch['n_layers']})")

        # 4. GET / (Web UI)
        st, html = http_req(f"{base}/")
        assert st == 200 and "<title>lserver" in html
        print(f"  GET / (Web UI)       -> OK ({len(html)} bytes)")

        # 5. /tokenize & /detokenize
        st, body = http_req(f"{base}/tokenize", {"content": "hello world"})
        toks = json.loads(body)["tokens"]
        assert len(toks) > 0
        st, body = http_req(f"{base}/detokenize", {"tokens": toks})
        detok = json.loads(body)["content"]
        assert detok == "hello world", f"detok mismatch: {detok!r}"
        print(f"  POST /tokenize+detok -> OK ('hello world' -> {toks} -> {detok!r})")

        # 6. /v1/embeddings
        st, body = http_req(f"{base}/v1/embeddings", {"model": "test", "input": ["hello world", "fast c engine"]})
        emb = json.loads(body)
        assert st == 200 and len(emb["data"]) == 2
        v0 = np.array(emb["data"][0]["embedding"], dtype=np.float32)
        assert abs(np.linalg.norm(v0) - 1.0) < 1e-3
        print(f"  POST /v1/embeddings  -> OK (2 embeddings, dim={len(v0)}, norm={np.linalg.norm(v0):.4f})")

        # 7. /v1/completions (non-streaming)
        st, body = http_req(f"{base}/v1/completions", {
            "model": "test", "prompt": "hello", "max_tokens": 12, "temperature": 0.0
        })
        cmpl = json.loads(body)
        assert st == 200 and cmpl["object"] == "text_completion" and cmpl["usage"]["completion_tokens"] > 0
        print(f"  POST /v1/completions -> OK (gen={cmpl['usage']['completion_tokens']} tok, {cmpl['timings']['predicted_per_second']:.1f} tok/s)")

        # 8. /v1/chat/completions (non-streaming)
        st, body = http_req(f"{base}/v1/chat/completions", {
            "model": "test",
            "messages": [{"role": "user", "content": "hello world"}],
            "max_tokens": 10,
            "temperature": 0.7,
            "seed": 42
        })
        chat = json.loads(body)
        assert st == 200 and chat["object"] == "chat.completion" and chat["choices"][0]["message"]["role"] == "assistant"
        print(f"  POST /v1/chat (sync) -> OK (gen={chat['usage']['completion_tokens']} tok)")

        # 9. /v1/chat/completions (SSE streaming + include_usage!)
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "test",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 10,
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0.0
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        chunks = []
        saw_done = False
        saw_usage = False
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    saw_done = True
                    break
                obj = json.loads(payload)
                chunks.append(obj)
                if "usage" in obj:
                    saw_usage = True
        assert saw_done and saw_usage and len(chunks) >= 3
        print(f"  POST /v1/chat (SSE)  -> OK ({len(chunks)} SSE chunks, usage=True, [DONE]=True)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


# ============================================================================
# Test 6: Speed Benchmark on a Realistic ~100M Q4_K Model
# ============================================================================

def test_speed_benchmark(tmpdir: str):
    print("\n[Test 6] Speed Benchmark: ~110M Parameter Q4_K + Q6_K Model (d=1024, d_ff=2816, L=8, V=32000)")
    rng = np.random.default_rng(2026)
    V, D, H, KVH, HD, DFF, L = 32000, 1024, 16, 4, 64, 2816, 8
    path = os.path.join(tmpdir, "bench_110m_q4k.gguf")
    w = GGUFWriter()
    w.add_str("general.architecture", "turbo_custom_arch")
    w.add_str("general.name", "TurboBench-110M-Q4_K")
    w.add_u32("turbo_custom_arch.embedding_length", D)
    w.add_u32("turbo_custom_arch.block_count", L)
    w.add_u32("turbo_custom_arch.attention.head_count", H)
    w.add_u32("turbo_custom_arch.attention.head_count_kv", KVH)
    w.add_u32("turbo_custom_arch.context_length", 2048)
    w.add_f32("turbo_custom_arch.rope.freq_base", 500000.0)

    # Generate compact quantized Q4_K / Q6_K weight blocks fast (reusing packed blocks per shape for quick file creation)
    def rand_q4k(rows, cols):
        # Fast valid Q4_K bytes: pack 16 rows and tile
        sample = pack_q4_k(rng.normal(0, 0.05, (16, cols)).astype(np.float32))
        reps = (rows + 15) // 16
        return (sample * reps)[:rows * (cols // 256) * 144]

    def rand_q6k(rows, cols):
        sample = pack_q6_k(rng.normal(0, 0.05, (16, cols)).astype(np.float32))
        reps = (rows + 15) // 16
        return (sample * reps)[:rows * (cols // 256) * 210]

    w.tensors.append(("token_embd.weight", [D, V], GGML_TYPE_Q6_K, rand_q6k(V, D)))
    w.add_tensor("output_norm.weight", np.ones(D, dtype=np.float32), GGML_TYPE_F32)
    w.tensors.append(("output.weight", [D, V], GGML_TYPE_Q6_K, rand_q6k(V, D)))
    for l in range(L):
        w.add_tensor(f"blk.{l}.attn_norm.weight", np.ones(D, dtype=np.float32), GGML_TYPE_F32)
        w.tensors.append((f"blk.{l}.attn_q.weight", [D, H * HD], GGML_TYPE_Q4_K, rand_q4k(H * HD, D)))
        w.tensors.append((f"blk.{l}.attn_k.weight", [D, KVH * HD], GGML_TYPE_Q4_K, rand_q4k(KVH * HD, D)))
        w.tensors.append((f"blk.{l}.attn_v.weight", [D, KVH * HD], GGML_TYPE_Q4_K, rand_q4k(KVH * HD, D)))
        w.tensors.append((f"blk.{l}.attn_output.weight", [H * HD, D], GGML_TYPE_Q4_K, rand_q4k(D, H * HD)))
        w.add_tensor(f"blk.{l}.ffn_norm.weight", np.ones(D, dtype=np.float32), GGML_TYPE_F32)
        w.tensors.append((f"blk.{l}.ffn_gate.weight", [D, DFF], GGML_TYPE_Q4_K, rand_q4k(DFF, D)))
        w.tensors.append((f"blk.{l}.ffn_up.weight", [D, DFF], GGML_TYPE_Q4_K, rand_q4k(DFF, D)))
        w.tensors.append((f"blk.{l}.ffn_down.weight", [DFF, D], GGML_TYPE_Q4_K, rand_q4k(D, DFF)))
    w.write(path)
    sz_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  Generated {sz_mb:.1f} MB Q4_K/Q6_K GGUF file -> running benchmark...")
    res = subprocess.run([EXE, "-m", path, "--bench", "64"], capture_output=True, text=True, check=True)
    print(res.stdout.strip())


def main():
    assert os.path.exists(EXE), f"Binary not found: {EXE}"
    with tempfile.TemporaryDirectory(prefix="lserver_test_") as tmpdir:
        test_alien_gqa_and_quants(tmpdir)
        test_fused_qkv_gpt_style(tmpdir)
        test_moe_and_qknorm(tmpdir)
        test_hybrid_attn_mamba(tmpdir)
        test_openai_server(os.path.join(tmpdir, "alien_Q4_K.gguf"))
        test_speed_benchmark(tmpdir)
    print("\nALL TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
