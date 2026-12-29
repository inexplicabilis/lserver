#include "ls_gguf.h"

size_t ggml_blck_size(ggml_type_t t) {
    switch (t) {
        case GGML_TYPE_F32:     return 1;
        case GGML_TYPE_F16:     return 1;
        case GGML_TYPE_BF16:    return 1;
        case GGML_TYPE_F64:     return 1;
        case GGML_TYPE_I8:      return 1;
        case GGML_TYPE_I16:     return 1;
        case GGML_TYPE_I32:     return 1;
        case GGML_TYPE_I64:     return 1;
        case GGML_TYPE_Q4_0:    return 32;
        case GGML_TYPE_Q4_1:    return 32;
        case GGML_TYPE_Q5_0:    return 32;
        case GGML_TYPE_Q5_1:    return 32;
        case GGML_TYPE_Q8_0:    return 32;
        case GGML_TYPE_Q8_1:    return 32;
        case GGML_TYPE_Q2_K:    return 256;
        case GGML_TYPE_Q3_K:    return 256;
        case GGML_TYPE_Q4_K:    return 256;
        case GGML_TYPE_Q5_K:    return 256;
        case GGML_TYPE_Q6_K:    return 256;
        case GGML_TYPE_Q8_K:    return 256;
        case GGML_TYPE_IQ2_XXS: return 256;
        case GGML_TYPE_IQ2_XS:  return 256;
        case GGML_TYPE_IQ3_XXS: return 256;
        case GGML_TYPE_IQ1_S:   return 256;
        case GGML_TYPE_IQ4_NL:  return 32;
        case GGML_TYPE_IQ3_S:   return 256;
        case GGML_TYPE_IQ2_S:   return 256;
        case GGML_TYPE_IQ4_XS:  return 256;
        case GGML_TYPE_IQ1_M:   return 256;
        case GGML_TYPE_TQ1_0:   return 256;
        case GGML_TYPE_TQ2_0:   return 256;
        default:                return 1;
    }
}

size_t ggml_type_size(ggml_type_t t) {
    switch (t) {
        case GGML_TYPE_F32:     return 4;
        case GGML_TYPE_F16:     return 2;
        case GGML_TYPE_BF16:    return 2;
        case GGML_TYPE_F64:     return 8;
        case GGML_TYPE_I8:      return 1;
        case GGML_TYPE_I16:     return 2;
        case GGML_TYPE_I32:     return 4;
        case GGML_TYPE_I64:     return 8;
        case GGML_TYPE_Q4_0:    return 2 + 16;             /* 18 */
        case GGML_TYPE_Q4_1:    return 2 + 2 + 16;         /* 20 */
        case GGML_TYPE_Q5_0:    return 2 + 4 + 16;         /* 22 */
        case GGML_TYPE_Q5_1:    return 2 + 2 + 4 + 16;     /* 24 */
        case GGML_TYPE_Q8_0:    return 2 + 32;             /* 34 */
        case GGML_TYPE_Q8_1:    return 4 + 4 + 32;         /* 40 */
        case GGML_TYPE_Q2_K:    return 16 + 64 + 2 + 2;    /* 84 */
        case GGML_TYPE_Q3_K:    return 32 + 64 + 12 + 2;   /* 110 */
        case GGML_TYPE_Q4_K:    return 2 + 2 + 12 + 128;   /* 144 */
        case GGML_TYPE_Q5_K:    return 2 + 2 + 12 + 32 + 128; /* 176 */
        case GGML_TYPE_Q6_K:    return 128 + 64 + 16 + 2;  /* 210 */
        case GGML_TYPE_Q8_K:    return 4 + 256 + 32;       /* 292 */
        case GGML_TYPE_IQ2_XXS: return 2 + 64;             /* 66 */
        case GGML_TYPE_IQ2_XS:  return 2 + 64 + 8;         /* 74 */
        case GGML_TYPE_IQ3_XXS: return 2 + 96;             /* 98 */
        case GGML_TYPE_IQ1_S:   return 2 + 32 + 16;        /* 50 */
        case GGML_TYPE_IQ4_NL:  return 2 + 16;             /* 18 */
        case GGML_TYPE_IQ3_S:   return 2 + 64 + 32 + 4 + 8;/* 110 */
        case GGML_TYPE_IQ2_S:   return 2 + 64 + 8 + 8;     /* 82 */
        case GGML_TYPE_IQ4_XS:  return 2 + 2 + 4 + 128;    /* 136 */
        case GGML_TYPE_IQ1_M:   return 32 + 16 + 8;        /* 56 */
        case GGML_TYPE_TQ1_0:   return 48 + 4 + 2;         /* 54 */
        case GGML_TYPE_TQ2_0:   return 64 + 2;             /* 66 */
        default:                return 0;
    }
}

const char *ggml_type_name(ggml_type_t t) {
    switch (t) {
        case GGML_TYPE_F32:     return "F32";
        case GGML_TYPE_F16:     return "F16";
        case GGML_TYPE_BF16:    return "BF16";
        case GGML_TYPE_Q4_0:    return "Q4_0";
        case GGML_TYPE_Q4_1:    return "Q4_1";
        case GGML_TYPE_Q5_0:    return "Q5_0";
        case GGML_TYPE_Q5_1:    return "Q5_1";
        case GGML_TYPE_Q8_0:    return "Q8_0";
        case GGML_TYPE_Q8_1:    return "Q8_1";
        case GGML_TYPE_Q2_K:    return "Q2_K";
        case GGML_TYPE_Q3_K:    return "Q3_K";
        case GGML_TYPE_Q4_K:    return "Q4_K";
        case GGML_TYPE_Q5_K:    return "Q5_K";
        case GGML_TYPE_Q6_K:    return "Q6_K";
        case GGML_TYPE_Q8_K:    return "Q8_K";
        case GGML_TYPE_IQ4_NL:  return "IQ4_NL";
        case GGML_TYPE_IQ4_XS:  return "IQ4_XS";
        case GGML_TYPE_I8:      return "I8";
        case GGML_TYPE_I16:     return "I16";
        case GGML_TYPE_I32:     return "I32";
        case GGML_TYPE_I64:     return "I64";
        case GGML_TYPE_F64:     return "F64";
        default:                return "UNKNOWN";
    }
}

size_t ggml_row_size(ggml_type_t t, uint64_t ne0) {
    size_t bs = ggml_blck_size(t);
    size_t ts = ggml_type_size(t);
    return (size_t)((ne0 / bs) * ts);
}

/* Safe cursor over mmap */
typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} cursor_t;

static bool cur_read(cursor_t *c, void *dst, size_t n) {
    if (c->pos + n > c->size) return false;
    memcpy(dst, c->base + c->pos, n);
    c->pos += n;
    return true;
}

static bool cur_read_u32(cursor_t *c, uint32_t *out) { return cur_read(c, out, 4); }
static bool cur_read_u64(cursor_t *c, uint64_t *out) { return cur_read(c, out, 8); }

static char *cur_read_str(cursor_t *c) {
    uint64_t len = 0;
    if (!cur_read_u64(c, &len)) return NULL;
    if (len > c->size - c->pos) return NULL;
    char *s = (char *)malloc((size_t)len + 1);
    if (!s) return NULL;
    if (len > 0) memcpy(s, c->base + c->pos, (size_t)len);
    s[len] = '\0';
    c->pos += (size_t)len;
    return s;
}

static size_t gguf_scalar_size(gguf_type_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default:                return 0;
    }
}

static bool cur_skip_value(cursor_t *c, gguf_type_t t) {
    if (t == GGUF_TYPE_STRING) {
        uint64_t len = 0;
        if (!cur_read_u64(c, &len) || len > c->size - c->pos) return false;
        c->pos += (size_t)len;
        return true;
    }
    if (t == GGUF_TYPE_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!cur_read_u32(c, &et) || !cur_read_u64(c, &cnt)) return false;
        size_t ss = gguf_scalar_size((gguf_type_t)et);
        if (ss > 0) {
            if (cnt > (c->size - c->pos) / ss) return false;
            c->pos += (size_t)(cnt * ss);
            return true;
        }
        for (uint64_t i = 0; i < cnt; i++) {
            if (!cur_skip_value(c, (gguf_type_t)et)) return false;
        }
        return true;
    }
    size_t ss = gguf_scalar_size(t);
    if (ss == 0 || ss > c->size - c->pos) return false;
    c->pos += ss;
    return true;
}

static bool cur_read_kv_value(cursor_t *c, gguf_kv_t *kv) {
    switch (kv->type) {
        case GGUF_TYPE_UINT8:   return cur_read(c, &kv->val.u8, 1);
        case GGUF_TYPE_INT8:    return cur_read(c, &kv->val.i8, 1);
        case GGUF_TYPE_BOOL:    { uint8_t b = 0; if (!cur_read(c, &b, 1)) return false; kv->val.b = b != 0; return true; }
        case GGUF_TYPE_UINT16:  return cur_read(c, &kv->val.u16, 2);
        case GGUF_TYPE_INT16:   return cur_read(c, &kv->val.i16, 2);
        case GGUF_TYPE_UINT32:  return cur_read(c, &kv->val.u32, 4);
        case GGUF_TYPE_INT32:   return cur_read(c, &kv->val.i32, 4);
        case GGUF_TYPE_FLOAT32: return cur_read(c, &kv->val.f32, 4);
        case GGUF_TYPE_UINT64:  return cur_read(c, &kv->val.u64, 8);
        case GGUF_TYPE_INT64:   return cur_read(c, &kv->val.i64, 8);
        case GGUF_TYPE_FLOAT64: return cur_read(c, &kv->val.f64, 8);
        case GGUF_TYPE_STRING:
            kv->val.str = cur_read_str(c);
            return kv->val.str != NULL;
        case GGUF_TYPE_ARRAY: {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!cur_read_u32(c, &et) || !cur_read_u64(c, &cnt)) return false;
            kv->val.arr.elem_type = (gguf_type_t)et;
            kv->val.arr.count = cnt;
            kv->val.arr.data = NULL;
            if (cnt == 0) return true;
            if (et == GGUF_TYPE_STRING) {
                char **arr = (char **)calloc((size_t)cnt, sizeof(char *));
                if (!arr) return false;
                for (uint64_t i = 0; i < cnt; i++) {
                    arr[i] = cur_read_str(c);
                    if (!arr[i]) {
                        for (uint64_t j = 0; j < i; j++) free(arr[j]);
                        free(arr);
                        return false;
                    }
                }
                kv->val.arr.data = arr;
                return true;
            }
            size_t ss = gguf_scalar_size((gguf_type_t)et);
            if (ss > 0) {
                if (cnt > (c->size - c->pos) / ss) return false;
                void *buf = malloc((size_t)(cnt * ss));
                if (!buf) return false;
                memcpy(buf, c->base + c->pos, (size_t)(cnt * ss));
                c->pos += (size_t)(cnt * ss);
                kv->val.arr.data = buf;
                return true;
            }
            /* Nested arrays: skip cleanly */
            for (uint64_t i = 0; i < cnt; i++) {
                if (!cur_skip_value(c, (gguf_type_t)et)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

static uint32_t fnv1a_hash(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) {
        h ^= (uint8_t)*s++;
        h *= 16777619u;
    }
    return h;
}

gguf_file_t *gguf_open(const char *path) {
    gguf_file_t *gf = (gguf_file_t *)calloc(1, sizeof(gguf_file_t));
    if (!gf) return NULL;
    gf->path = strdup(path);
    gf->alignment = GGUF_DEFAULT_ALIGNMENT;

#ifdef _WIN32
    gf->h_file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (gf->h_file == INVALID_HANDLE_VALUE) {
        LS_ERR("Failed to open GGUF file: %s", path);
        free(gf->path);
        free(gf);
        return NULL;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(gf->h_file, &fsz) || fsz.QuadPart < 24) {
        LS_ERR("Invalid GGUF file size: %s", path);
        CloseHandle(gf->h_file);
        free(gf->path);
        free(gf);
        return NULL;
    }
    gf->file_size = (size_t)fsz.QuadPart;
    gf->h_map = CreateFileMappingA(gf->h_file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!gf->h_map) {
        LS_ERR("CreateFileMapping failed for: %s", path);
        CloseHandle(gf->h_file);
        free(gf->path);
        free(gf);
        return NULL;
    }
    gf->mmap_base = (uint8_t *)MapViewOfFile(gf->h_map, FILE_MAP_READ, 0, 0, 0);
    if (!gf->mmap_base) {
        LS_ERR("MapViewOfFile failed for: %s", path);
        CloseHandle(gf->h_map);
        CloseHandle(gf->h_file);
        free(gf->path);
        free(gf);
        return NULL;
    }
#else
    gf->fd = open(path, O_RDONLY);
    if (gf->fd < 0) {
        LS_ERR("Failed to open GGUF file: %s", path);
        free(gf->path);
        free(gf);
        return NULL;
    }
    struct stat st;
    if (fstat(gf->fd, &st) != 0 || st.st_size < 24) {
        close(gf->fd);
        free(gf->path);
        free(gf);
        return NULL;
    }
    gf->file_size = (size_t)st.st_size;
    gf->mmap_base = (uint8_t *)mmap(NULL, gf->file_size, PROT_READ, MAP_PRIVATE, gf->fd, 0);
    if (gf->mmap_base == MAP_FAILED) {
        gf->mmap_base = NULL;
        close(gf->fd);
        free(gf->path);
        free(gf);
        return NULL;
    }
#endif

    cursor_t cur = { gf->mmap_base, gf->file_size, 0 };
    uint32_t magic = 0;
    if (!cur_read_u32(&cur, &magic) || magic != GGUF_MAGIC) {
        LS_ERR("Not a valid GGUF file (bad magic 0x%08X): %s", magic, path);
        gguf_close(gf);
        return NULL;
    }
    if (!cur_read_u32(&cur, &gf->version) || (gf->version != 2 && gf->version != 3)) {
        LS_ERR("Unsupported GGUF version %u (supported: 2, 3)", gf->version);
        gguf_close(gf);
        return NULL;
    }
    if (!cur_read_u64(&cur, &gf->n_tensors) || !cur_read_u64(&cur, &gf->n_kv)) {
        LS_ERR("Truncated GGUF header");
        gguf_close(gf);
        return NULL;
    }

    gf->kvs = (gguf_kv_t *)calloc((size_t)gf->n_kv, sizeof(gguf_kv_t));
    if (!gf->kvs && gf->n_kv > 0) { gguf_close(gf); return NULL; }

    for (uint64_t i = 0; i < gf->n_kv; i++) {
        gf->kvs[i].key = cur_read_str(&cur);
        uint32_t t = 0;
        if (!gf->kvs[i].key || !cur_read_u32(&cur, &t)) {
            LS_ERR("Truncated GGUF KV #%llu", (unsigned long long)i);
            gf->n_kv = i;
            gguf_close(gf);
            return NULL;
        }
        gf->kvs[i].type = (gguf_type_t)t;
        if (!cur_read_kv_value(&cur, &gf->kvs[i])) {
            LS_ERR("Failed parsing GGUF KV '%s' (type %u)", gf->kvs[i].key, t);
            gf->n_kv = i + 1;
            gguf_close(gf);
            return NULL;
        }
        if (strcmp(gf->kvs[i].key, "general.alignment") == 0) {
            int64_t al = gguf_kv_as_i64(&gf->kvs[i], GGUF_DEFAULT_ALIGNMENT);
            if (al > 0) gf->alignment = (uint64_t)al;
        }
    }

    gf->tensors = (gguf_tensor_t *)calloc((size_t)gf->n_tensors, sizeof(gguf_tensor_t));
    if (!gf->tensors && gf->n_tensors > 0) { gguf_close(gf); return NULL; }

    for (uint64_t i = 0; i < gf->n_tensors; i++) {
        gguf_tensor_t *t = &gf->tensors[i];
        t->name = cur_read_str(&cur);
        if (!t->name || !cur_read_u32(&cur, &t->n_dims) || t->n_dims > 4) {
            LS_ERR("Bad tensor header #%llu", (unsigned long long)i);
            gf->n_tensors = i;
            gguf_close(gf);
            return NULL;
        }
        for (uint32_t d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->n_dims; d++) {
            if (!cur_read_u64(&cur, &t->ne[d])) {
                gf->n_tensors = i + 1;
                gguf_close(gf);
                return NULL;
            }
        }
        uint32_t type_u32 = 0;
        if (!cur_read_u32(&cur, &type_u32) || !cur_read_u64(&cur, &t->offset)) {
            gf->n_tensors = i + 1;
            gguf_close(gf);
            return NULL;
        }
        t->type = (ggml_type_t)type_u32;
        uint64_t n_rows = t->ne[1] * t->ne[2] * t->ne[3];
        t->nbytes = ggml_row_size(t->type, t->ne[0]) * (size_t)n_rows;
    }

    /* Align tensor data section */
    uint64_t rem = cur.pos % gf->alignment;
    gf->tensor_data_offset = (rem == 0) ? cur.pos : (cur.pos + gf->alignment - rem);

    /* Bind mmap pointers & build O(1) lookup hash table */
    int cap = 16;
    while (cap < (int)(gf->n_tensors * 2 + 16)) cap <<= 1;
    gf->tensor_hash_cap = cap;
    gf->tensor_hash = (int *)malloc((size_t)cap * sizeof(int));
    for (int i = 0; i < cap; i++) gf->tensor_hash[i] = -1;

    for (uint64_t i = 0; i < gf->n_tensors; i++) {
        gguf_tensor_t *t = &gf->tensors[i];
        uint64_t abs_off = gf->tensor_data_offset + t->offset;
        if (abs_off + t->nbytes > gf->file_size) {
            LS_ERR("Tensor '%s' exceeds file size (%llu + %zu > %zu)",
                   t->name, (unsigned long long)abs_off, t->nbytes, gf->file_size);
            gguf_close(gf);
            return NULL;
        }
        t->data = gf->mmap_base + abs_off;

        uint32_t h = fnv1a_hash(t->name) & (uint32_t)(cap - 1);
        while (gf->tensor_hash[h] != -1) h = (h + 1) & (uint32_t)(cap - 1);
        gf->tensor_hash[h] = (int)i;
    }

    return gf;
}

void gguf_close(gguf_file_t *gf) {
    if (!gf) return;
    if (gf->kvs) {
        for (uint64_t i = 0; i < gf->n_kv; i++) {
            free(gf->kvs[i].key);
            if (gf->kvs[i].type == GGUF_TYPE_STRING) {
                free(gf->kvs[i].val.str);
            } else if (gf->kvs[i].type == GGUF_TYPE_ARRAY) {
                if (gf->kvs[i].val.arr.elem_type == GGUF_TYPE_STRING && gf->kvs[i].val.arr.data) {
                    char **arr = (char **)gf->kvs[i].val.arr.data;
                    for (uint64_t j = 0; j < gf->kvs[i].val.arr.count; j++) free(arr[j]);
                }
                free(gf->kvs[i].val.arr.data);
            }
        }
        free(gf->kvs);
    }
    if (gf->tensors) {
        for (uint64_t i = 0; i < gf->n_tensors; i++) free(gf->tensors[i].name);
        free(gf->tensors);
    }
    free(gf->tensor_hash);
#ifdef _WIN32
    if (gf->mmap_base) UnmapViewOfFile(gf->mmap_base);
    if (gf->h_map)     CloseHandle(gf->h_map);
    if (gf->h_file && gf->h_file != INVALID_HANDLE_VALUE) CloseHandle(gf->h_file);
#else
    if (gf->mmap_base) munmap(gf->mmap_base, gf->file_size);
    if (gf->fd >= 0)   close(gf->fd);
#endif
    free(gf->path);
    free(gf);
}

const gguf_kv_t *gguf_find_kv(const gguf_file_t *gf, const char *key) {
    if (!gf || !key) return NULL;
    for (uint64_t i = 0; i < gf->n_kv; i++) {
        if (strcmp(gf->kvs[i].key, key) == 0) return &gf->kvs[i];
    }
    return NULL;
}

const gguf_kv_t *gguf_find_kv_any(const gguf_file_t *gf, const char *arch, const char *suffix) {
    if (!gf || !suffix) return NULL;
    /* 1. Exact match */
    const gguf_kv_t *kv = gguf_find_kv(gf, suffix);
    if (kv) return kv;
    /* 2. <arch>.<suffix> */
    if (arch && arch[0]) {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s.%s", arch, suffix);
        kv = gguf_find_kv(gf, buf);
        if (kv) return kv;
    }
    /* 3. Architecture-agnostic wildcard: ANY key ending with `.<suffix>` */
    size_t slen = strlen(suffix);
    for (uint64_t i = 0; i < gf->n_kv; i++) {
        const char *k = gf->kvs[i].key;
        size_t klen = strlen(k);
        if (klen > slen && k[klen - slen - 1] == '.' && strcmp(k + klen - slen, suffix) == 0) {
            return &gf->kvs[i];
        }
    }
    return NULL;
}

int64_t gguf_kv_as_i64(const gguf_kv_t *kv, int64_t def) {
    if (!kv) return def;
    switch (kv->type) {
        case GGUF_TYPE_UINT8:   return (int64_t)kv->val.u8;
        case GGUF_TYPE_INT8:    return (int64_t)kv->val.i8;
        case GGUF_TYPE_UINT16:  return (int64_t)kv->val.u16;
        case GGUF_TYPE_INT16:   return (int64_t)kv->val.i16;
        case GGUF_TYPE_UINT32:  return (int64_t)kv->val.u32;
        case GGUF_TYPE_INT32:   return (int64_t)kv->val.i32;
        case GGUF_TYPE_UINT64:  return (int64_t)kv->val.u64;
        case GGUF_TYPE_INT64:   return kv->val.i64;
        case GGUF_TYPE_FLOAT32: return (int64_t)kv->val.f32;
        case GGUF_TYPE_FLOAT64: return (int64_t)kv->val.f64;
        case GGUF_TYPE_BOOL:    return kv->val.b ? 1 : 0;
        default:                return def;
    }
}

double gguf_kv_as_f64(const gguf_kv_t *kv, double def) {
    if (!kv) return def;
    switch (kv->type) {
        case GGUF_TYPE_FLOAT32: return (double)kv->val.f32;
        case GGUF_TYPE_FLOAT64: return kv->val.f64;
        case GGUF_TYPE_UINT32:  return (double)kv->val.u32;
        case GGUF_TYPE_INT32:   return (double)kv->val.i32;
        case GGUF_TYPE_UINT64:  return (double)kv->val.u64;
        case GGUF_TYPE_INT64:   return (double)kv->val.i64;
        case GGUF_TYPE_UINT16:  return (double)kv->val.u16;
        case GGUF_TYPE_INT16:   return (double)kv->val.i16;
        case GGUF_TYPE_UINT8:   return (double)kv->val.u8;
        case GGUF_TYPE_INT8:    return (double)kv->val.i8;
        default:                return def;
    }
}

const char *gguf_kv_as_str(const gguf_kv_t *kv, const char *def) {
    if (!kv || kv->type != GGUF_TYPE_STRING || !kv->val.str) return def;
    return kv->val.str;
}

bool gguf_kv_as_bool(const gguf_kv_t *kv, bool def) {
    if (!kv) return def;
    if (kv->type == GGUF_TYPE_BOOL) return kv->val.b;
    return gguf_kv_as_i64(kv, def ? 1 : 0) != 0;
}

int64_t gguf_get_i64(const gguf_file_t *gf, const char *arch, const char *suffix, int64_t def) {
    return gguf_kv_as_i64(gguf_find_kv_any(gf, arch, suffix), def);
}

double gguf_get_f64(const gguf_file_t *gf, const char *arch, const char *suffix, double def) {
    return gguf_kv_as_f64(gguf_find_kv_any(gf, arch, suffix), def);
}

const char *gguf_get_str(const gguf_file_t *gf, const char *arch, const char *suffix, const char *def) {
    return gguf_kv_as_str(gguf_find_kv_any(gf, arch, suffix), def);
}

const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *gf, const char *name) {
    if (!gf || !name || !gf->tensor_hash) return NULL;
    uint32_t mask = (uint32_t)(gf->tensor_hash_cap - 1);
    uint32_t h = fnv1a_hash(name) & mask;
    while (gf->tensor_hash[h] != -1) {
        int idx = gf->tensor_hash[h];
        if (strcmp(gf->tensors[idx].name, name) == 0) {
            return &gf->tensors[idx];
        }
        h = (h + 1) & mask;
    }
    return NULL;
}
