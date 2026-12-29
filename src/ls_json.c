#include "ls_json.h"

/* ============================================================================
 * Minimal, Spec-Compliant Recursive-Descent JSON Parser
 * ============================================================================ */

static void skip_ws(const char **p) {
    while (**p == ' ' || **p == '\t' || **p == '\r' || **p == '\n') (*p)++;
}

static ls_json_t *json_new(ls_json_type_t t) {
    ls_json_t *j = (ls_json_t *)calloc(1, sizeof(ls_json_t));
    if (j) j->type = t;
    return j;
}

static void json_list_push(ls_json_t *parent, ls_json_t *child) {
    if (parent->v.list.count >= parent->v.list.cap) {
        int nc = parent->v.list.cap ? parent->v.list.cap * 2 : 8;
        parent->v.list.items = (ls_json_t **)realloc(parent->v.list.items, (size_t)nc * sizeof(ls_json_t *));
        parent->v.list.cap = nc;
    }
    parent->v.list.items[parent->v.list.count++] = child;
}

static char *parse_string_raw(const char **p) {
    if (**p != '"') return NULL;
    (*p)++;
    size_t cap = 64, len = 0;
    char *buf = (char *)malloc(cap);
    while (**p && **p != '"') {
        if (len + 8 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); }
        char c = *(*p)++;
        if (c == '\\') {
            char e = *(*p)++;
            switch (e) {
                case '"':  buf[len++] = '"';  break;
                case '\\': buf[len++] = '\\'; break;
                case '/':  buf[len++] = '/';  break;
                case 'b':  buf[len++] = '\b'; break;
                case 'f':  buf[len++] = '\f'; break;
                case 'n':  buf[len++] = '\n'; break;
                case 'r':  buf[len++] = '\r'; break;
                case 't':  buf[len++] = '\t'; break;
                case 'u': {
                    unsigned int cp = 0;
                    for (int i = 0; i < 4 && **p; i++) {
                        char h = *(*p)++;
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                    }
                    if (cp < 0x80) {
                        buf[len++] = (char)cp;
                    } else if (cp < 0x800) {
                        buf[len++] = (char)(0xC0 | (cp >> 6));
                        buf[len++] = (char)(0x80 | (cp & 0x3F));
                    } else {
                        buf[len++] = (char)(0xE0 | (cp >> 12));
                        buf[len++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        buf[len++] = (char)(0x80 | (cp & 0x3F));
                    }
                    break;
                }
                default: buf[len++] = e; break;
            }
        } else {
            buf[len++] = c;
        }
    }
    if (**p == '"') (*p)++;
    buf[len] = '\0';
    return buf;
}

static ls_json_t *parse_value(const char **p, int depth);

static ls_json_t *parse_array(const char **p, int depth) {
    (*p)++; /* '[' */
    ls_json_t *arr = json_new(LS_JSON_ARR);
    skip_ws(p);
    if (**p == ']') { (*p)++; return arr; }
    while (**p) {
        ls_json_t *item = parse_value(p, depth + 1);
        if (!item) { ls_json_free(arr); return NULL; }
        json_list_push(arr, item);
        skip_ws(p);
        if (**p == ',') { (*p)++; skip_ws(p); }
        else if (**p == ']') { (*p)++; return arr; }
        else { ls_json_free(arr); return NULL; }
    }
    ls_json_free(arr);
    return NULL;
}

static ls_json_t *parse_object(const char **p, int depth) {
    (*p)++; /* '{' */
    ls_json_t *obj = json_new(LS_JSON_OBJ);
    skip_ws(p);
    if (**p == '}') { (*p)++; return obj; }
    while (**p) {
        skip_ws(p);
        char *key = parse_string_raw(p);
        if (!key) { ls_json_free(obj); return NULL; }
        skip_ws(p);
        if (**p != ':') { free(key); ls_json_free(obj); return NULL; }
        (*p)++;
        ls_json_t *val = parse_value(p, depth + 1);
        if (!val) { free(key); ls_json_free(obj); return NULL; }
        val->key = key;
        json_list_push(obj, val);
        skip_ws(p);
        if (**p == ',') { (*p)++; skip_ws(p); }
        else if (**p == '}') { (*p)++; return obj; }
        else { ls_json_free(obj); return NULL; }
    }
    ls_json_free(obj);
    return NULL;
}

static ls_json_t *parse_value(const char **p, int depth) {
    if (depth > 64) return NULL;
    skip_ws(p);
    char c = **p;
    if (c == '{') return parse_object(p, depth);
    if (c == '[') return parse_array(p, depth);
    if (c == '"') {
        char *s = parse_string_raw(p);
        if (!s) return NULL;
        ls_json_t *j = json_new(LS_JSON_STR);
        j->v.str = s;
        return j;
    }
    if (strncmp(*p, "true", 4) == 0) {
        *p += 4;
        ls_json_t *j = json_new(LS_JSON_BOOL);
        j->v.b = true;
        return j;
    }
    if (strncmp(*p, "false", 5) == 0) {
        *p += 5;
        ls_json_t *j = json_new(LS_JSON_BOOL);
        j->v.b = false;
        return j;
    }
    if (strncmp(*p, "null", 4) == 0) {
        *p += 4;
        return json_new(LS_JSON_NULL);
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        char *endp = NULL;
        double d = strtod(*p, &endp);
        if (endp == *p) return NULL;
        *p = endp;
        ls_json_t *j = json_new(LS_JSON_NUM);
        j->v.num = d;
        return j;
    }
    return NULL;
}

ls_json_t *ls_json_parse(const char *text) {
    if (!text) return NULL;
    const char *p = text;
    return parse_value(&p, 0);
}

void ls_json_free(ls_json_t *j) {
    if (!j) return;
    free(j->key);
    if (j->type == LS_JSON_STR) {
        free(j->v.str);
    } else if (j->type == LS_JSON_ARR || j->type == LS_JSON_OBJ) {
        for (int i = 0; i < j->v.list.count; i++) ls_json_free(j->v.list.items[i]);
        free(j->v.list.items);
    }
    free(j);
}

const ls_json_t *ls_json_get(const ls_json_t *obj, const char *key) {
    if (!obj || obj->type != LS_JSON_OBJ || !key) return NULL;
    for (int i = 0; i < obj->v.list.count; i++) {
        if (obj->v.list.items[i]->key && strcmp(obj->v.list.items[i]->key, key) == 0) {
            return obj->v.list.items[i];
        }
    }
    return NULL;
}

const char *ls_json_str(const ls_json_t *j, const char *def) {
    return (j && j->type == LS_JSON_STR && j->v.str) ? j->v.str : def;
}

double ls_json_num(const ls_json_t *j, double def) {
    return (j && j->type == LS_JSON_NUM) ? j->v.num : def;
}

int64_t ls_json_i64(const ls_json_t *j, int64_t def) {
    return (j && j->type == LS_JSON_NUM) ? (int64_t)j->v.num : def;
}

bool ls_json_bool(const ls_json_t *j, bool def) {
    return (j && j->type == LS_JSON_BOOL) ? j->v.b : def;
}

/* ============================================================================
 * Fast Dynamic String Builder + JSON String Escaper
 * ============================================================================ */

void ls_sb_init(ls_sb_t *sb) {
    sb->cap = 256;
    sb->len = 0;
    sb->data = (char *)malloc(sb->cap);
    sb->data[0] = '\0';
}

void ls_sb_free(ls_sb_t *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0;
}

static void sb_reserve(ls_sb_t *sb, size_t extra) {
    if (sb->len + extra + 1 > sb->cap) {
        size_t nc = (sb->cap + extra + 256) * 2;
        sb->data = (char *)realloc(sb->data, nc);
        sb->cap = nc;
    }
}

void ls_sb_append_n(ls_sb_t *sb, const char *s, size_t n) {
    if (!s || n == 0) return;
    sb_reserve(sb, n);
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

void ls_sb_append(ls_sb_t *sb, const char *s) {
    if (s) ls_sb_append_n(sb, s, strlen(s));
}

void ls_sb_printf(ls_sb_t *sb, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need > 0) {
        sb_reserve(sb, (size_t)need);
        vsnprintf(sb->data + sb->len, (size_t)need + 1, fmt, ap2);
        sb->len += (size_t)need;
    }
    va_end(ap2);
}

void ls_sb_append_json_str(ls_sb_t *sb, const char *s) {
    ls_sb_append_n(sb, "\"", 1);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            switch (c) {
                case '"':  ls_sb_append_n(sb, "\\\"", 2); break;
                case '\\': ls_sb_append_n(sb, "\\\\", 2); break;
                case '\b': ls_sb_append_n(sb, "\\b", 2);  break;
                case '\f': ls_sb_append_n(sb, "\\f", 2);  break;
                case '\n': ls_sb_append_n(sb, "\\n", 2);  break;
                case '\r': ls_sb_append_n(sb, "\\r", 2);  break;
                case '\t': ls_sb_append_n(sb, "\\t", 2);  break;
                default:
                    if (c < 0x20) {
                        char esc[8];
                        snprintf(esc, sizeof(esc), "\\u%04x", c);
                        ls_sb_append_n(sb, esc, 6);
                    } else {
                        ls_sb_append_n(sb, (const char *)p, 1);
                    }
                    break;
            }
        }
    }
    ls_sb_append_n(sb, "\"", 1);
}
