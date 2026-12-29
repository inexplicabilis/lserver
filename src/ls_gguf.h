#ifndef LS_GGUF_H
#define LS_GGUF_H

#include "ls_common.h"

#define GGUF_MAGIC 0x46554747u /* "GGUF" in little-endian */
#define GGUF_DEFAULT_ALIGNMENT 32

typedef enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
} gguf_type_t;

typedef enum {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    GGML_TYPE_TQ1_0   = 34,
    GGML_TYPE_TQ2_0   = 35,
    GGML_TYPE_COUNT   = 39
} ggml_type_t;

typedef struct {
    const char *str;
    uint64_t    len;
} gguf_str_t;

typedef struct {
    char       *key;
    gguf_type_t type;
    union {
        uint8_t  u8;
        int8_t   i8;
        uint16_t u16;
        int16_t  i16;
        uint32_t u32;
        int32_t  i32;
        float    f32;
        bool     b;
        uint64_t u64;
        int64_t  i64;
        double   f64;
        char    *str;
        struct {
            gguf_type_t elem_type;
            uint64_t    count;
            void       *data; /* for strings: char**; for scalars: raw array */
        } arr;
    } val;
} gguf_kv_t;

typedef struct {
    char       *name;
    uint32_t    n_dims;
    uint64_t    ne[4];      /* ne[0] = fastest/innermost dimension (cols), ne[1] = rows */
    ggml_type_t type;
    uint64_t    offset;     /* offset relative to tensor_data_offset */
    const void *data;       /* direct pointer into mmap */
    size_t      nbytes;
} gguf_tensor_t;

typedef struct {
    char          *path;
    uint32_t       version;
    uint64_t       n_tensors;
    uint64_t       n_kv;
    uint64_t       alignment;
    uint64_t       tensor_data_offset;

    gguf_kv_t     *kvs;
    gguf_tensor_t *tensors;

    /* Hash table for O(1) tensor lookup */
    int           *tensor_hash;
    int            tensor_hash_cap;

    /* Memory-mapped file backing */
    uint8_t       *mmap_base;
    size_t         file_size;
#ifdef _WIN32
    HANDLE         h_file;
    HANDLE         h_map;
#else
    int            fd;
#endif
} gguf_file_t;

/* Quantization geometry helpers */
size_t      ggml_blck_size(ggml_type_t t);
size_t      ggml_type_size(ggml_type_t t);
const char *ggml_type_name(ggml_type_t t);
size_t      ggml_row_size(ggml_type_t t, uint64_t ne0);

/* Load / free GGUF file (zero-copy mmap) */
gguf_file_t *gguf_open(const char *path);
void         gguf_close(gguf_file_t *gf);

/* Metadata lookup helpers (architecture-agnostic suffix matching!) */
const gguf_kv_t *gguf_find_kv(const gguf_file_t *gf, const char *key);
/* Finds exact key first, then `<arch>.<suffix>`, then ANY key ending with `.<suffix>`! */
const gguf_kv_t *gguf_find_kv_any(const gguf_file_t *gf, const char *arch, const char *suffix);

int64_t     gguf_kv_as_i64(const gguf_kv_t *kv, int64_t def);
double      gguf_kv_as_f64(const gguf_kv_t *kv, double def);
const char *gguf_kv_as_str(const gguf_kv_t *kv, const char *def);
bool        gguf_kv_as_bool(const gguf_kv_t *kv, bool def);

int64_t     gguf_get_i64(const gguf_file_t *gf, const char *arch, const char *suffix, int64_t def);
double      gguf_get_f64(const gguf_file_t *gf, const char *arch, const char *suffix, double def);
const char *gguf_get_str(const gguf_file_t *gf, const char *arch, const char *suffix, const char *def);

/* Tensor lookup */
const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *gf, const char *name);

#endif /* LS_GGUF_H */
