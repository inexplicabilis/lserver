#ifndef LS_TOKENIZER_H
#define LS_TOKENIZER_H

#include "ls_common.h"
#include "ls_gguf.h"

typedef enum {
    LS_TOK_SPM = 0,     /* SentencePiece (▁ space + <0xXX> byte fallback) */
    LS_TOK_BPE,         /* GPT-2 / Llama-3 / Qwen byte-level BPE (Ġ space + merges) */
    LS_TOK_WORDPIECE,   /* BERT-style ## */
    LS_TOK_RAW_BYTE     /* Fallback when GGUF has no tokenizer metadata */
} ls_tok_type_t;

typedef enum {
    LS_CHAT_CHATML = 0,
    LS_CHAT_LLAMA3,
    LS_CHAT_GEMMA,
    LS_CHAT_PHI3,
    LS_CHAT_MISTRAL,
    LS_CHAT_GENERIC
} ls_chat_tpl_t;

typedef struct {
    const char *role;
    const char *content;
} ls_chat_msg_t;

typedef struct ls_tokenizer {
    ls_tok_type_t type;
    ls_chat_tpl_t chat_tpl;

    int           vocab_size;
    char        **pieces;       /* [vocab_size] */
    float        *scores;       /* [vocab_size] */
    int32_t      *token_types;  /* [vocab_size] (1=normal, 3=control, 4=user_defined, 6=byte) */

    int32_t       bos_id;
    int32_t       eos_id;
    int32_t       eot_id;       /* optional extra stop token (e.g. <|eot_id|>, <|im_end|>, <end_of_turn>) */
    bool          add_bos;
    bool          add_space_prefix;

    /* Special / control tokens list for pre-BPE exact matching */
    int32_t      *special_ids;
    int           n_special;

    /* O(1) piece -> token_id hash table */
    int          *piece_ht;
    int           piece_ht_cap;

    /* O(1) merge ("a b") -> rank hash table */
    char        **merge_keys;
    int          *merge_ranks;
    int          *merge_ht;
    int           merge_ht_cap;
    int           n_merges;

    /* GPT-2 byte <-> UTF-8 char tables */
    char          byte_to_utf8[256][4];
    int           byte_to_utf8_len[256];
    int           unicode_to_byte[512];
} ls_tokenizer_t;

ls_tokenizer_t *ls_tokenizer_load(const gguf_file_t *gf, int fallback_vocab_size);
void            ls_tokenizer_free(ls_tokenizer_t *tok);

/* Encode UTF-8 text into token IDs. Returns number of tokens written (up to max_tokens). */
int   ls_tokenize(const ls_tokenizer_t *tok, const char *text, int32_t *out_tokens, int max_tokens, bool add_bos);

/* Decode a single token ID into UTF-8 bytes in `out` (null-terminated). Returns byte length. */
int   ls_detokenize_one(const ls_tokenizer_t *tok, int32_t token_id, char *out, size_t out_cap);

/* Decode token array into a newly allocated null-terminated string */
char *ls_detokenize(const ls_tokenizer_t *tok, const int32_t *tokens, int n_tokens);

/* Check if token_id is an end-of-generation token */
bool  ls_tokenizer_is_eog(const ls_tokenizer_t *tok, int32_t token_id);

/* Format OpenAI chat messages using the auto-detected chat template. Caller frees result. */
char *ls_apply_chat_template(const ls_tokenizer_t *tok, const ls_chat_msg_t *msgs, int n_msgs, bool add_generation_prompt);

#endif /* LS_TOKENIZER_H */
