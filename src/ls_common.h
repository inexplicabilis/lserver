#ifndef LS_COMMON_H
#define LS_COMMON_H

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <stdarg.h>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <malloc.h>
#else
  #include <unistd.h>
  #include <time.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <fcntl.h>
  #include <pthread.h>
#endif

#if defined(__AVX2__)
  #include <immintrin.h>
  #define LS_HAS_AVX2 1
#else
  #define LS_HAS_AVX2 0
#endif

#if defined(__F16C__)
  #define LS_HAS_F16C 1
#else
  #define LS_HAS_F16C 0
#endif

#if defined(__FMA__)
  #define LS_HAS_FMA 1
#else
  #define LS_HAS_FMA 0
#endif

#if defined(_MSC_VER)
  #define LS_ALIGN(x) __declspec(align(x))
  #define LS_INLINE __forceinline
  #define LS_RESTRICT __restrict
#else
  #define LS_ALIGN(x) __attribute__((aligned(x)))
  #define LS_INLINE static inline __attribute__((always_inline))
  #define LS_RESTRICT __restrict__
#endif

#define LS_MIN(a, b) ((a) < (b) ? (a) : (b))
#define LS_MAX(a, b) ((a) > (b) ? (a) : (b))
#define LS_CLAMP(x, lo, hi) (LS_MIN(LS_MAX((x), (lo)), (hi)))

static inline void *ls_aligned_alloc(size_t alignment, size_t size) {
    if (size == 0) size = alignment;
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) return NULL;
    return ptr;
#endif
}

static inline void *ls_aligned_calloc(size_t alignment, size_t size) {
    void *p = ls_aligned_alloc(alignment, size);
    if (p) memset(p, 0, size);
    return p;
}

static inline void ls_aligned_free(void *ptr) {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static inline double ls_time_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static inline int ls_cpu_count(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (int)(si.dwNumberOfProcessors > 0 ? si.dwNumberOfProcessors : 1);
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (int)(n > 0 ? n : 1);
#endif
}

/* Fast FP16 <-> FP32 conversion */
LS_INLINE float ls_fp16_to_fp32(uint16_t h) {
#if LS_HAS_F16C
    return _cvtsh_ss(h);
#else
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

LS_INLINE uint16_t ls_fp32_to_fp16(float f) {
#if LS_HAS_F16C
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x0400u) >> (1 - exp);
        return (uint16_t)(sign | mant);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
#endif
}

LS_INLINE float ls_bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

LS_INLINE uint16_t ls_fp32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

/* Global verbosity flag */
extern int g_ls_verbose;

#define LS_LOG(fmt, ...) do { fprintf(stderr, "[lserver] " fmt "\n", ##__VA_ARGS__); fflush(stderr); } while (0)
#define LS_DBG(fmt, ...) do { if (g_ls_verbose) { fprintf(stderr, "[lserver:dbg] " fmt "\n", ##__VA_ARGS__); fflush(stderr); } } while (0)
#define LS_ERR(fmt, ...) do { fprintf(stderr, "[lserver:ERR] " fmt "\n", ##__VA_ARGS__); fflush(stderr); } while (0)

#endif /* LS_COMMON_H */
