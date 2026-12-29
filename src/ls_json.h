#ifndef LS_JSON_H
#define LS_JSON_H

#include "ls_common.h"

typedef enum {
    LS_JSON_NULL = 0,
    LS_JSON_BOOL,
    LS_JSON_NUM,
    LS_JSON_STR,
    LS_JSON_ARR,
    LS_JSON_OBJ
} ls_json_type_t;

typedef struct ls_json ls_json_t;

struct ls_json {
    ls_json_type_t type;
    char          *key;      /* set when inside an object */
    union {
        bool   b;
        double num;
        char  *str;
        struct {
            ls_json_t **items;
            int         count;
            int         cap;
        } list;
    } v;
};

ls_json_t       *ls_json_parse(const char *text);
void             ls_json_free(ls_json_t *j);

const ls_json_t *ls_json_get(const ls_json_t *obj, const char *key);
const char      *ls_json_str(const ls_json_t *j, const char *def);
double           ls_json_num(const ls_json_t *j, double def);
int64_t          ls_json_i64(const ls_json_t *j, int64_t def);
bool             ls_json_bool(const ls_json_t *j, bool def);

/* Dynamic string builder for fast JSON construction */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} ls_sb_t;

void ls_sb_init(ls_sb_t *sb);
void ls_sb_free(ls_sb_t *sb);
void ls_sb_append_n(ls_sb_t *sb, const char *s, size_t n);
void ls_sb_append(ls_sb_t *sb, const char *s);
void ls_sb_printf(ls_sb_t *sb, const char *fmt, ...);
void ls_sb_append_json_str(ls_sb_t *sb, const char *s); /* emits quoted & escaped JSON string */

#endif /* LS_JSON_H */
