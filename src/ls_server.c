#include "ls_server.h"
#include "ls_json.h"
#include <time.h>

#ifdef _WIN32
  #include <winsock2.h>
  #include <ws2tcpip.h>
  typedef SOCKET ls_sock_t;
  #define LS_INVALID_SOCK INVALID_SOCKET
  #define ls_close_sock closesocket
#else
  #include <sys/socket.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <arpa/inet.h>
  typedef int ls_sock_t;
  #define LS_INVALID_SOCK (-1)
  #define ls_close_sock close
#endif

static bool send_all(ls_sock_t fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = (int)send(fd, buf + sent, (int)(len - sent), 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static void send_http_response(ls_sock_t fd, int status, const char *status_text,
                               const char *content_type, const char *body, size_t body_len) {
    char hdr[1024];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n"
        "\r\n",
        status, status_text, content_type, body_len);
    send_all(fd, hdr, (size_t)hlen);
    if (body && body_len > 0) send_all(fd, body, body_len);
}

static void send_json(ls_sock_t fd, int status, const char *status_text, const char *json) {
    send_http_response(fd, status, status_text, "application/json; charset=utf-8", json, strlen(json));
}

static void send_error(ls_sock_t fd, int status, const char *msg) {
    ls_sb_t sb;
    ls_sb_init(&sb);
    ls_sb_append(&sb, "{\"error\":{\"message\":");
    ls_sb_append_json_str(&sb, msg);
    ls_sb_append(&sb, ",\"type\":\"invalid_request_error\"}}");
    send_json(fd, status, status == 404 ? "Not Found" : "Bad Request", sb.data);
    ls_sb_free(&sb);
}

static bool send_sse_headers(ls_sock_t fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n"
        "\r\n";
    return send_all(fd, hdr, strlen(hdr));
}

static bool send_sse_event(ls_sock_t fd, const char *json_data) {
    if (!send_all(fd, "data: ", 6)) return false;
    if (!send_all(fd, json_data, strlen(json_data))) return false;
    return send_all(fd, "\n\n", 2);
}

/* Built-in interactive Web UI (served on GET /) */
static const char *LS_WEB_UI_HTML =
"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
"<meta name='viewport' content='width=device-width,initial-scale=1'/>"
"<title>lserver — Architecture-Agnostic GGUF Server</title>"
"<style>"
"*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#0b0f17;color:#e6edf3;display:flex;height:100vh}"
"aside{width:320px;background:#111827;border-right:1px solid #1f2937;padding:16px;overflow:auto;display:flex;flex-direction:column;gap:12px}"
"main{flex:1;display:flex;flex-direction:column;height:100vh}"
"h1{margin:0;font-size:18px;color:#38bdf8} .badge{display:inline-block;padding:2px 8px;border-radius:999px;background:#1e3a8a;color:#93c5fd;font-size:11px;font-weight:600}"
".card{background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:10px;font-size:12px;line-height:1.5}"
"#chat{flex:1;overflow:auto;padding:20px;display:flex;flex-direction:column;gap:14px}"
".msg{max-width:780px;padding:12px 16px;border-radius:12px;white-space:pre-wrap;line-height:1.55}"
".user{align-self:flex-end;background:#1d4ed8;color:#fff}.assistant{align-self:flex-start;background:#161f30;border:1px solid #263248}"
"form{display:flex;gap:10px;padding:14px 20px;border-top:1px solid #1f2937;background:#111827}"
"textarea{flex:1;resize:none;height:48px;background:#0b0f17;color:#e6edf3;border:1px solid #334155;border-radius:8px;padding:12px;font-family:inherit;font-size:14px}"
"button{background:#0284c7;color:#fff;border:none;border-radius:8px;padding:0 20px;font-weight:600;cursor:pointer}button:hover{background:#0369a1}"
".meta{font-size:11px;color:#94a3b8;margin-top:6px}"
"</style></head><body>"
"<aside><div><h1>lserver</h1><span class='badge'>Architecture-Agnostic C Engine</span></div>"
"<div class='card' id='arch'>Loading discovered graph...</div>"
"<div class='card'><b>OpenAI Endpoints</b><br/>POST /v1/chat/completions<br/>POST /v1/completions<br/>POST /v1/embeddings<br/>GET /v1/models<br/>GET /architecture</div>"
"</aside><main><div id='chat'></div>"
"<form id='f'><textarea id='inp' placeholder='Send a message... (Enter to send)'></textarea><button type='submit'>Send</button></form></main>"
"<script>"
"const chat=document.getElementById('chat'),inp=document.getElementById('inp'),msgs=[];"
"fetch('/architecture').then(r=>r.json()).then(g=>{"
"document.getElementById('arch').innerHTML=`<b>Model:</b> ${g.model}<br/><b>GGUF Tag:</b> ${g.gguf_arch_tag}<br/><b>Dims:</b> d=${g.d_model}, L=${g.n_layers}, V=${g.vocab_size}<br/><b>Mixers:</b> attn=${g.summary.attn_layers}, ssm=${g.summary.ssm_layers}<br/><b>FFN:</b> dense=${g.summary.dense_ffn_layers}, moe=${g.summary.moe_layers}<br/><b>RoPE:</b> ${g.use_rope?g.rope_style:'off'}`;"
"});"
"function addMsg(role,txt){const d=document.createElement('div');d.className='msg '+role;d.textContent=txt;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;return d;}"
"inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();document.getElementById('f').requestSubmit();}});"
"document.getElementById('f').addEventListener('submit',async e=>{"
"e.preventDefault();const text=inp.value.trim();if(!text)return;inp.value='';"
"msgs.push({role:'user',content:text});addMsg('user',text);"
"const el=addMsg('assistant','');let acc='';const t0=performance.now();let toks=0;"
"const res=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:'lserver',messages:msgs,stream:true,max_tokens:512})});"
"const rd=res.body.getReader(),dec=new TextDecoder();let buf='';"
"while(true){const{value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});"
"for(const line of buf.split('\\n')){if(!line.startsWith('data: '))continue;const p=line.slice(6).trim();if(p==='[DONE]')continue;"
"try{const j=JSON.parse(p);const c=j.choices?.[0]?.delta?.content;if(c){acc+=c;toks++;el.textContent=acc;chat.scrollTop=chat.scrollHeight;}}catch{}}"
"buf=buf.slice(buf.lastIndexOf('\\n')+1);}"
"const dt=(performance.now()-t0)/1000;const m=document.createElement('div');m.className='meta';m.textContent=`${toks} tokens · ${(toks/Math.max(dt,0.001)).toFixed(1)} tok/s`;el.appendChild(m);"
"msgs.push({role:'assistant',content:acc});});"
"</script></body></html>";

/* ============================================================================
 * HTTP Request Reader (handles Content-Length & header parsing)
 * ============================================================================ */

typedef struct {
    char   method[16];
    char   path[256];
    char  *body;
    size_t body_len;
    char   auth[256];
} http_req_t;

static bool read_http_request(ls_sock_t fd, http_req_t *req) {
    memset(req, 0, sizeof(*req));
    size_t cap = 8192, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return false;

    char *hdr_end = NULL;
    while (!hdr_end) {
        if (len + 4096 >= cap) {
            cap *= 2;
            if (cap > 16 * 1024 * 1024) { free(buf); return false; }
            buf = (char *)realloc(buf, cap);
        }
        int n = (int)recv(fd, buf + len, (int)(cap - len - 1), 0);
        if (n <= 0) { free(buf); return false; }
        len += (size_t)n;
        buf[len] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
    }

    size_t hdr_len = (size_t)(hdr_end - buf) + 4;

    /* Parse request line */
    char *sp1 = strchr(buf, ' ');
    if (!sp1 || sp1 > hdr_end) { free(buf); return false; }
    size_t mlen = LS_MIN((size_t)(sp1 - buf), sizeof(req->method) - 1);
    memcpy(req->method, buf, mlen);
    req->method[mlen] = '\0';

    char *sp2 = strchr(sp1 + 1, ' ');
    if (!sp2 || sp2 > hdr_end) { free(buf); return false; }
    size_t plen = LS_MIN((size_t)(sp2 - (sp1 + 1)), sizeof(req->path) - 1);
    memcpy(req->path, sp1 + 1, plen);
    req->path[plen] = '\0';
    /* Strip query string from path */
    char *q = strchr(req->path, '?');
    if (q) *q = '\0';

    /* Scan headers for Content-Length & Authorization */
    size_t content_len = 0;
    const char *line = strstr(buf, "\r\n");
    while (line && line < hdr_end) {
        line += 2;
        if (line >= hdr_end) break;
        if (strncasecmp(line, "Content-Length:", 15) == 0) {
            content_len = (size_t)strtoull(line + 15, NULL, 10);
        } else if (strncasecmp(line, "Authorization:", 14) == 0) {
            const char *v = line + 14;
            while (*v == ' ') v++;
            const char *eol = strstr(v, "\r\n");
            size_t vl = eol ? LS_MIN((size_t)(eol - v), sizeof(req->auth) - 1) : 0;
            memcpy(req->auth, v, vl);
            req->auth[vl] = '\0';
        }
        line = strstr(line, "\r\n");
    }

    size_t total_need = hdr_len + content_len;
    if (total_need > 32 * 1024 * 1024) { free(buf); return false; }
    if (total_need + 1 > cap) {
        cap = total_need + 1;
        buf = (char *)realloc(buf, cap);
    }
    while (len < total_need) {
        int n = (int)recv(fd, buf + len, (int)(total_need - len), 0);
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';

    req->body_len = (len > hdr_len) ? (len - hdr_len) : 0;
    req->body = (char *)malloc(req->body_len + 1);
    if (req->body_len > 0) memcpy(req->body, buf + hdr_len, req->body_len);
    req->body[req->body_len] = '\0';
    free(buf);
    return true;
}

/* ============================================================================
 * Stop Sequence Helper & Generation Core (Shared by Chat & Completions)
 * ============================================================================ */

typedef struct {
    char *strs[16];
    int   count;
} stop_list_t;

static void parse_stops(const ls_json_t *jstop, stop_list_t *sl) {
    memset(sl, 0, sizeof(*sl));
    if (!jstop) return;
    if (jstop->type == LS_JSON_STR && jstop->v.str && jstop->v.str[0]) {
        sl->strs[sl->count++] = strdup(jstop->v.str);
    } else if (jstop->type == LS_JSON_ARR) {
        for (int i = 0; i < jstop->v.list.count && sl->count < 16; i++) {
            const char *s = ls_json_str(jstop->v.list.items[i], NULL);
            if (s && s[0]) sl->strs[sl->count++] = strdup(s);
        }
    }
}

static void free_stops(stop_list_t *sl) {
    for (int i = 0; i < sl->count; i++) free(sl->strs[i]);
    sl->count = 0;
}

static bool hit_stop_seq(const char *text, size_t len, const stop_list_t *sl, size_t *cut_len) {
    for (int i = 0; i < sl->count; i++) {
        size_t slen = strlen(sl->strs[i]);
        if (slen > 0 && len >= slen && memcmp(text + len - slen, sl->strs[i], slen) == 0) {
            *cut_len = slen;
            return true;
        }
    }
    return false;
}

static void handle_generation(ls_sock_t fd, ls_model_t *m, ls_tokenizer_t *tok,
                              const ls_json_t *req_json, const char *prompt, bool is_chat) {
    bool stream = ls_json_bool(ls_json_get(req_json, "stream"), false);
    int max_tokens = (int)ls_json_i64(ls_json_get(req_json, "max_tokens"),
                     (int)ls_json_i64(ls_json_get(req_json, "max_completion_tokens"), 256));
    if (max_tokens <= 0) max_tokens = 256;
    if (max_tokens > m->n_ctx) max_tokens = m->n_ctx;

    ls_sampler_params_t sp = ls_sampler_default_params();
    sp.temperature       = (float)ls_json_num(ls_json_get(req_json, "temperature"), 0.7);
    sp.top_p             = (float)ls_json_num(ls_json_get(req_json, "top_p"), 0.95);
    sp.top_k             = (int)ls_json_i64(ls_json_get(req_json, "top_k"), 40);
    sp.min_p             = (float)ls_json_num(ls_json_get(req_json, "min_p"), 0.05);
    sp.repeat_penalty    = (float)ls_json_num(ls_json_get(req_json, "repeat_penalty"), 1.1);
    sp.presence_penalty  = (float)ls_json_num(ls_json_get(req_json, "presence_penalty"), 0.0);
    sp.frequency_penalty = (float)ls_json_num(ls_json_get(req_json, "frequency_penalty"), 0.0);
    sp.seed              = (uint64_t)ls_json_i64(ls_json_get(req_json, "seed"), 0);

    bool include_usage = false;
    const ls_json_t *so = ls_json_get(req_json, "stream_options");
    if (so) include_usage = ls_json_bool(ls_json_get(so, "include_usage"), false);

    stop_list_t stops;
    parse_stops(ls_json_get(req_json, "stop"), &stops);

    /* Tokenize prompt */
    int32_t *ptoks = (int32_t *)malloc((size_t)(m->n_ctx + 64) * sizeof(int32_t));
    int n_prompt = ls_tokenize(tok, prompt, ptoks, m->n_ctx - 1, tok->add_bos);
    if (n_prompt <= 0) {
        ptoks[0] = tok->bos_id >= 0 ? tok->bos_id : 0;
        n_prompt = 1;
    }

    /* Prefill prompt (with prefix cache reuse + batched GEMM!) */
    double t_prefill_0 = ls_time_ms();
    int n_eval = ls_model_eval_prompt(m, ptoks, n_prompt, true);
    double prefill_ms = ls_time_ms() - t_prefill_0;
    if (n_eval < 0) {
        free(ptoks); free_stops(&stops);
        send_error(fd, 500, "Model prompt evaluation failed");
        return;
    }

    int64_t created = (int64_t)time(NULL);
    char req_id[64];
    snprintf(req_id, sizeof(req_id), "%s-%llx", is_chat ? "chatcmpl" : "cmpl", (unsigned long long)(ls_time_ms() * 1000.0));

    if (stream) {
        if (!send_sse_headers(fd)) { free(ptoks); free_stops(&stops); return; }
        if (is_chat) {
            /* Initial role delta per OpenAI spec */
            ls_sb_t sb; ls_sb_init(&sb);
            ls_sb_printf(&sb, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":",
                         req_id, (long long)created);
            ls_sb_append_json_str(&sb, m->model_name);
            ls_sb_append(&sb, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}");
            send_sse_event(fd, sb.data);
            ls_sb_free(&sb);
        }
    }

    ls_sampler_t *sampler = ls_sampler_create(m->vocab_size, &sp);
    int32_t *recent = (int32_t *)malloc((size_t)(n_prompt + max_tokens + 8) * sizeof(int32_t));
    memcpy(recent, ptoks, (size_t)n_prompt * sizeof(int32_t));
    int n_recent = n_prompt;

    ls_sb_t full_text;
    ls_sb_init(&full_text);

    const char *finish_reason = "length";
    int n_gen = 0;
    int cur_pos = n_prompt;
    double t_gen_0 = ls_time_ms();

    for (int step = 0; step < max_tokens && cur_pos < m->n_ctx; step++) {
        int32_t next_tok = ls_sample(sampler, m->logits, recent, n_recent);
        if (ls_tokenizer_is_eog(tok, next_tok)) {
            finish_reason = "stop";
            break;
        }
        recent[n_recent++] = next_tok;
        n_gen++;

        char piece[256];
        int plen = ls_detokenize_one(tok, next_tok, piece, sizeof(piece));
        ls_sb_append_n(&full_text, piece, (size_t)plen);

        size_t cut = 0;
        bool stopped = hit_stop_seq(full_text.data, full_text.len, &stops, &cut);
        if (stopped) {
            full_text.len -= cut;
            full_text.data[full_text.len] = '\0';
            finish_reason = "stop";
            break;
        }

        if (stream && plen > 0) {
            ls_sb_t chunk; ls_sb_init(&chunk);
            ls_sb_printf(&chunk, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":",
                         req_id, is_chat ? "chat.completion.chunk" : "text_completion", (long long)created);
            ls_sb_append_json_str(&chunk, m->model_name);
            if (is_chat) {
                ls_sb_append(&chunk, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
                ls_sb_append_json_str(&chunk, piece);
                ls_sb_append(&chunk, "},\"finish_reason\":null}]}");
            } else {
                ls_sb_append(&chunk, ",\"choices\":[{\"index\":0,\"text\":");
                ls_sb_append_json_str(&chunk, piece);
                ls_sb_append(&chunk, ",\"finish_reason\":null}]}");
            }
            bool ok = send_sse_event(fd, chunk.data);
            ls_sb_free(&chunk);
            if (!ok) break;
        }

        if (step + 1 < max_tokens && cur_pos < m->n_ctx) {
            ls_model_eval_token(m, next_tok, cur_pos++, true);
        }
    }

    double gen_ms = ls_time_ms() - t_gen_0;
    double tok_per_s = (gen_ms > 0.0) ? ((double)n_gen * 1000.0 / gen_ms) : 0.0;
    double pp_per_s  = (prefill_ms > 0.0) ? ((double)n_eval * 1000.0 / prefill_ms) : 0.0;

    LS_LOG("Completed %s | prompt=%d (eval=%d, %.1f tok/s) | gen=%d (%.1f tok/s) | finish=%s",
           is_chat ? "/v1/chat/completions" : "/v1/completions",
           n_prompt, n_eval, pp_per_s, n_gen, tok_per_s, finish_reason);

    if (stream) {
        ls_sb_t fin; ls_sb_init(&fin);
        ls_sb_printf(&fin, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":",
                     req_id, is_chat ? "chat.completion.chunk" : "text_completion", (long long)created);
        ls_sb_append_json_str(&fin, m->model_name);
        if (is_chat) {
            ls_sb_printf(&fin, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}", finish_reason);
        } else {
            ls_sb_printf(&fin, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]}", finish_reason);
        }
        send_sse_event(fd, fin.data);
        ls_sb_free(&fin);

        if (include_usage) {
            ls_sb_t usg; ls_sb_init(&usg);
            ls_sb_printf(&usg, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":",
                         req_id, is_chat ? "chat.completion.chunk" : "text_completion", (long long)created);
            ls_sb_append_json_str(&usg, m->model_name);
            ls_sb_printf(&usg, ",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                         n_prompt, n_gen, n_prompt + n_gen);
            send_sse_event(fd, usg.data);
            ls_sb_free(&usg);
        }
        send_all(fd, "data: [DONE]\n\n", 14);
    } else {
        ls_sb_t resp; ls_sb_init(&resp);
        ls_sb_printf(&resp, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":",
                     req_id, is_chat ? "chat.completion" : "text_completion", (long long)created);
        ls_sb_append_json_str(&resp, m->model_name);
        if (is_chat) {
            ls_sb_append(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            ls_sb_append_json_str(&resp, full_text.data);
            ls_sb_printf(&resp, "},\"finish_reason\":\"%s\"}]", finish_reason);
        } else {
            ls_sb_append(&resp, ",\"choices\":[{\"index\":0,\"text\":");
            ls_sb_append_json_str(&resp, full_text.data);
            ls_sb_printf(&resp, ",\"finish_reason\":\"%s\"}]", finish_reason);
        }
        ls_sb_printf(&resp,
            ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
            "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f}}",
            n_prompt, n_gen, n_prompt + n_gen,
            n_eval, prefill_ms, pp_per_s,
            n_gen, gen_ms, tok_per_s);
        send_json(fd, 200, "OK", resp.data);
        ls_sb_free(&resp);
    }

    ls_sb_free(&full_text);
    ls_sampler_free(sampler);
    free(recent);
    free(ptoks);
    free_stops(&stops);
}

/* ============================================================================
 * Endpoint Handlers
 * ============================================================================ */

static void handle_chat_completions(ls_sock_t fd, ls_model_t *m, ls_tokenizer_t *tok, const char *body) {
    ls_json_t *j = ls_json_parse(body);
    if (!j || j->type != LS_JSON_OBJ) { ls_json_free(j); send_error(fd, 400, "Invalid JSON body"); return; }

    const ls_json_t *jmsgs = ls_json_get(j, "messages");
    if (!jmsgs || jmsgs->type != LS_JSON_ARR || jmsgs->v.list.count == 0) {
        ls_json_free(j);
        send_error(fd, 400, "Missing or empty 'messages' array");
        return;
    }

    int n = jmsgs->v.list.count;
    ls_chat_msg_t *msgs = (ls_chat_msg_t *)calloc((size_t)n, sizeof(ls_chat_msg_t));
    char **owned_content = (char **)calloc((size_t)n, sizeof(char *));

    for (int i = 0; i < n; i++) {
        const ls_json_t *jm = jmsgs->v.list.items[i];
        msgs[i].role = ls_json_str(ls_json_get(jm, "role"), "user");
        const ls_json_t *jc = ls_json_get(jm, "content");
        if (jc && jc->type == LS_JSON_STR) {
            msgs[i].content = jc->v.str;
        } else if (jc && jc->type == LS_JSON_ARR) {
            /* OpenAI multimodal content array: extract text parts */
            ls_sb_t sb; ls_sb_init(&sb);
            for (int k = 0; k < jc->v.list.count; k++) {
                const char *t = ls_json_str(ls_json_get(jc->v.list.items[k], "text"), NULL);
                if (t) ls_sb_append(&sb, t);
            }
            owned_content[i] = sb.data;
            msgs[i].content = owned_content[i];
        } else {
            msgs[i].content = "";
        }
    }

    char *prompt = ls_apply_chat_template(tok, msgs, n, true);
    handle_generation(fd, m, tok, j, prompt, true);

    free(prompt);
    for (int i = 0; i < n; i++) free(owned_content[i]);
    free(owned_content);
    free(msgs);
    ls_json_free(j);
}

static void handle_completions(ls_sock_t fd, ls_model_t *m, ls_tokenizer_t *tok, const char *body) {
    ls_json_t *j = ls_json_parse(body);
    if (!j || j->type != LS_JSON_OBJ) { ls_json_free(j); send_error(fd, 400, "Invalid JSON body"); return; }
    const char *prompt = ls_json_str(ls_json_get(j, "prompt"), "");
    handle_generation(fd, m, tok, j, prompt, false);
    ls_json_free(j);
}

static void handle_embeddings(ls_sock_t fd, ls_model_t *m, ls_tokenizer_t *tok, const char *body) {
    ls_json_t *j = ls_json_parse(body);
    if (!j || j->type != LS_JSON_OBJ) { ls_json_free(j); send_error(fd, 400, "Invalid JSON body"); return; }
    const ls_json_t *jinp = ls_json_get(j, "input");
    if (!jinp) { ls_json_free(j); send_error(fd, 400, "Missing 'input'"); return; }

    const char *inputs[64];
    int n_in = 0;
    if (jinp->type == LS_JSON_STR) {
        inputs[n_in++] = jinp->v.str;
    } else if (jinp->type == LS_JSON_ARR) {
        for (int i = 0; i < jinp->v.list.count && n_in < 64; i++) {
            const char *s = ls_json_str(jinp->v.list.items[i], NULL);
            if (s) inputs[n_in++] = s;
        }
    }
    if (n_in == 0) { ls_json_free(j); send_error(fd, 400, "Empty 'input'"); return; }

    int32_t *toks = (int32_t *)malloc((size_t)(m->n_ctx + 16) * sizeof(int32_t));
    ls_sb_t sb; ls_sb_init(&sb);
    ls_sb_append(&sb, "{\"object\":\"list\",\"data\":[");
    int total_toks = 0;

    for (int i = 0; i < n_in; i++) {
        int nt = ls_tokenize(tok, inputs[i], toks, m->n_ctx, tok->add_bos);
        if (nt <= 0) { toks[0] = 0; nt = 1; }
        total_toks += nt;
        ls_model_reset_state(m);
        ls_model_eval_prompt(m, toks, nt, false);

        /* L2-normalize hidden state */
        double norm2 = 0.0;
        for (int d = 0; d < m->d_model; d++) norm2 += (double)m->last_hidden[d] * (double)m->last_hidden[d];
        float inv = (norm2 > 1e-12) ? (float)(1.0 / sqrt(norm2)) : 1.0f;

        ls_sb_printf(&sb, "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":[", i > 0 ? "," : "", i);
        for (int d = 0; d < m->d_model; d++) {
            ls_sb_printf(&sb, "%s%.6g", d > 0 ? "," : "", m->last_hidden[d] * inv);
        }
        ls_sb_append(&sb, "]}");
    }
    ls_sb_append(&sb, "],\"model\":");
    ls_sb_append_json_str(&sb, m->model_name);
    ls_sb_printf(&sb, ",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}", total_toks, total_toks);

    send_json(fd, 200, "OK", sb.data);
    ls_sb_free(&sb);
    free(toks);
    ls_json_free(j);
}

static void handle_tokenize(ls_sock_t fd, ls_tokenizer_t *tok, const char *body) {
    ls_json_t *j = ls_json_parse(body);
    if (!j) { send_error(fd, 400, "Invalid JSON"); return; }
    const char *content = ls_json_str(ls_json_get(j, "content"), ls_json_str(ls_json_get(j, "text"), ""));
    bool add_special = ls_json_bool(ls_json_get(j, "add_special"), false);
    int32_t *out = (int32_t *)malloc(16384 * sizeof(int32_t));
    int n = ls_tokenize(tok, content, out, 16384, add_special);
    ls_sb_t sb; ls_sb_init(&sb);
    ls_sb_append(&sb, "{\"tokens\":[");
    for (int i = 0; i < n; i++) ls_sb_printf(&sb, "%s%d", i > 0 ? "," : "", out[i]);
    ls_sb_append(&sb, "]}");
    send_json(fd, 200, "OK", sb.data);
    ls_sb_free(&sb);
    free(out);
    ls_json_free(j);
}

static void handle_detokenize(ls_sock_t fd, ls_tokenizer_t *tok, const char *body) {
    ls_json_t *j = ls_json_parse(body);
    if (!j) { send_error(fd, 400, "Invalid JSON"); return; }
    const ls_json_t *jt = ls_json_get(j, "tokens");
    if (!jt || jt->type != LS_JSON_ARR) { ls_json_free(j); send_error(fd, 400, "Missing 'tokens' array"); return; }
    int n = jt->v.list.count;
    int32_t *ids = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    for (int i = 0; i < n; i++) ids[i] = (int32_t)ls_json_i64(jt->v.list.items[i], 0);
    char *text = ls_detokenize(tok, ids, n);
    ls_sb_t sb; ls_sb_init(&sb);
    ls_sb_append(&sb, "{\"content\":");
    ls_sb_append_json_str(&sb, text ? text : "");
    ls_sb_append(&sb, "}");
    send_json(fd, 200, "OK", sb.data);
    ls_sb_free(&sb);
    free(text);
    free(ids);
    ls_json_free(j);
}

/* ============================================================================
 * Main Server Loop
 * ============================================================================ */

int ls_server_run(ls_model_t *m, ls_tokenizer_t *tok, const ls_server_cfg_t *cfg) {
    const char *host = (cfg && cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1";
    int port = (cfg && cfg->port > 0) ? cfg->port : 8080;

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        LS_ERR("WSAStartup failed");
        return 1;
    }
#endif

    ls_sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == LS_INVALID_SOCK) {
        LS_ERR("Failed to create socket");
        return 1;
    }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        addr.sin_addr.s_addr = inet_addr(host);
    }

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        LS_ERR("Failed to bind to %s:%d", host, port);
        ls_close_sock(srv);
        return 1;
    }
    if (listen(srv, 64) != 0) {
        LS_ERR("Failed to listen on %s:%d", host, port);
        ls_close_sock(srv);
        return 1;
    }

    LS_LOG("OpenAI-compatible server listening on http://%s:%d", host, port);
    LS_LOG("Web UI: http://%s:%d/  |  API: http://%s:%d/v1/chat/completions", host, port, host, port);

    for (;;) {
        struct sockaddr_in cli_addr;
        socklen_t cli_len = sizeof(cli_addr);
        ls_sock_t cli = accept(srv, (struct sockaddr *)&cli_addr, &cli_len);
        if (cli == LS_INVALID_SOCK) continue;

        /* Disable Nagle's algorithm for instant zero-latency token streaming */
        int nodelay = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay, sizeof(nodelay));

        http_req_t req;
        if (read_http_request(cli, &req)) {
            if (strcmp(req.method, "OPTIONS") == 0) {
                send_http_response(cli, 204, "No Content", "text/plain", "", 0);
            } else if (cfg && cfg->api_key && cfg->api_key[0] &&
                       strcmp(req.path, "/health") != 0 && strcmp(req.path, "/") != 0) {
                char expected[300];
                snprintf(expected, sizeof(expected), "Bearer %s", cfg->api_key);
                if (strcmp(req.auth, expected) != 0) {
                    send_error(cli, 401, "Invalid API key");
                    free(req.body);
                    ls_close_sock(cli);
                    continue;
                }
                goto dispatch;
            } else {
dispatch:
                if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/") == 0) {
                    send_http_response(cli, 200, "OK", "text/html; charset=utf-8",
                                       LS_WEB_UI_HTML, strlen(LS_WEB_UI_HTML));
                } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/health") == 0) {
                    ls_sb_t sb; ls_sb_init(&sb);
                    ls_sb_append(&sb, "{\"status\":\"ok\",\"model\":");
                    ls_sb_append_json_str(&sb, m->model_name);
                    ls_sb_append(&sb, ",\"architecture\":");
                    ls_sb_append_json_str(&sb, m->arch_name);
                    ls_sb_printf(&sb, ",\"n_layers\":%d,\"d_model\":%d,\"n_ctx\":%d}",
                                 m->n_layers, m->d_model, m->n_ctx);
                    send_json(cli, 200, "OK", sb.data);
                    ls_sb_free(&sb);
                } else if (strcmp(req.method, "GET") == 0 &&
                           (strcmp(req.path, "/v1/models") == 0 || strcmp(req.path, "/models") == 0)) {
                    ls_sb_t sb; ls_sb_init(&sb);
                    ls_sb_append(&sb, "{\"object\":\"list\",\"data\":[{\"id\":");
                    ls_sb_append_json_str(&sb, m->model_name);
                    ls_sb_printf(&sb, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"lserver\","
                                      "\"meta\":{\"vocab_size\":%d,\"n_ctx\":%d,\"n_embd\":%d,\"n_layers\":%d,\"arch_tag\":",
                                 (long long)time(NULL), m->vocab_size, m->n_ctx, m->d_model, m->n_layers);
                    ls_sb_append_json_str(&sb, m->arch_name);
                    ls_sb_append(&sb, "}}]}");
                    send_json(cli, 200, "OK", sb.data);
                    ls_sb_free(&sb);
                } else if (strcmp(req.method, "GET") == 0 &&
                           (strcmp(req.path, "/architecture") == 0 || strcmp(req.path, "/props") == 0)) {
                    char *gjson = ls_model_graph_json(m);
                    send_json(cli, 200, "OK", gjson ? gjson : "{}");
                    free(gjson);
                } else if (strcmp(req.method, "POST") == 0 &&
                           (strcmp(req.path, "/v1/chat/completions") == 0 || strcmp(req.path, "/chat/completions") == 0)) {
                    handle_chat_completions(cli, m, tok, req.body);
                } else if (strcmp(req.method, "POST") == 0 &&
                           (strcmp(req.path, "/v1/completions") == 0 || strcmp(req.path, "/completions") == 0 ||
                            strcmp(req.path, "/completion") == 0)) {
                    handle_completions(cli, m, tok, req.body);
                } else if (strcmp(req.method, "POST") == 0 &&
                           (strcmp(req.path, "/v1/embeddings") == 0 || strcmp(req.path, "/embeddings") == 0)) {
                    handle_embeddings(cli, m, tok, req.body);
                } else if (strcmp(req.method, "POST") == 0 && strcmp(req.path, "/tokenize") == 0) {
                    handle_tokenize(cli, tok, req.body);
                } else if (strcmp(req.method, "POST") == 0 && strcmp(req.path, "/detokenize") == 0) {
                    handle_detokenize(cli, tok, req.body);
                } else {
                    send_error(cli, 404, "Endpoint not found");
                }
            }
            free(req.body);
        }
        ls_close_sock(cli);
    }

    ls_close_sock(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}
