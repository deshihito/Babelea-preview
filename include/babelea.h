/*
 * Babelea v0.4.0–v0.6.0 C-ABI / FFI Header (Phase 14 #94, Phase 16, Phase 21 #163)
 *
 * Zero-allocation C interface for llama.cpp, vLLM, and Babelea-Minidora
 * sampling loops:
 *   - Speculative continuation draft tree proposals (babelea_draft_propose)
 *   - Two-stage MTP x Babelea grafted continuation draft tree + 128-bit causal
 *     attention masks (babelea_mtp_graft_propose)
 *   - 25,000-byte (3,125 x uint64_t) allowed-vocabulary bitmask DFA
 *     (babelea_dfa_vocab_mask)
 *
 * All functions enforce strict fail-closed null-pointer, zero-length, and
 * buffer-capacity checks and never unwind panics across the C ABI boundary.
 */

#ifndef BABELEA_H
#define BABELEA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Status & Error Codes
 * ========================================================================= */

#define BABELEA_OK                     (0)
#define BABELEA_ERR_NULL_PTR          (-1)
#define BABELEA_ERR_INVALID_LEN       (-2)
#define BABELEA_ERR_BUFFER_TOO_SMALL  (-3)
#define BABELEA_ERR_INVALID_STATE     (-4)
#define BABELEA_ERR_INVALID_UTF8      (-5)
#define BABELEA_ERR_CAPACITY_EXCEEDED (-6)
#define BABELEA_ERR_INTERNAL_PANIC    (-7)
#define BABELEA_ERR_UNMAPPED_TOKEN    (-8)

/* =========================================================================
 * Fixed Buffer Capacities
 * ========================================================================= */

#define BABELEA_VOCAB_200K_WORDS        ((size_t)3125u)
#define BABELEA_VOCAB_200K_SIZE         ((size_t)200000u)
#define BABELEA_VOCAB_200K_BYTES        ((size_t)25000u)
#define BABELEA_MAX_TREE_NODES          ((size_t)128u)
#define BABELEA_MAX_PROJECTION_RULES    ((size_t)16u)
#define BABELEA_MTP_BRANCH_MAX_TOKENS   ((size_t)4u)
#define BABELEA_MAX_MTP_BRANCHES        ((size_t)32u)
#define BABELEA_MTP_SOURCE_FACT_ORD     ((uint16_t)0xFFFFu)

/* =========================================================================
 * Grounded Decoding DFA States
 * ========================================================================= */

#define BABELEA_DFA_FREE_PROSE                      ((uint32_t)0u)
#define BABELEA_DFA_SPAN_TAG_CITATION               ((uint32_t)1u)
#define BABELEA_DFA_VERBATIM_QUOTE                  ((uint32_t)2u)
#define BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER  ((uint32_t)3u)

/* =========================================================================
 * Opaque Handles & C-ABI Structs
 * ========================================================================= */

typedef struct BabeleaDraftHandle BabeleaDraftHandle;
typedef struct BabeleaDfaHandle BabeleaDfaHandle;
typedef struct BabeleaProjectionHandle BabeleaProjectionHandle;

typedef struct BabeleaProjectionRule {
    uint32_t babelea_start;
    uint32_t decoder_start;
    uint32_t len;
} BabeleaProjectionRule;

typedef struct BabeleaDraftConfig {
    uint32_t min_suffix_len;
    uint32_t max_suffix_len;
    uint32_t max_depth;
    uint32_t max_branch;
    uint32_t max_nodes;
} BabeleaDraftConfig;

typedef struct BabeleaDraftNode {
    uint32_t token;
    int16_t parent;
    uint8_t depth;
    uint8_t reserved;
    uint16_t support_count;
    uint16_t source_fact_ord;
} BabeleaDraftNode;

typedef struct BabeleaMtpBranch {
    uint32_t tokens[4];
    uint8_t len;
    uint8_t reserved;
    uint16_t score_q8;
} BabeleaMtpBranch;

typedef struct BabeleaSpanInput {
    const uint8_t *span_id_ptr;
    size_t span_id_len;
    const uint32_t *tokens_ptr;
    size_t tokens_len;
    const uint8_t *verbatim_ptr;
    size_t verbatim_len;
} BabeleaSpanInput;

/* =========================================================================
 * Speculative Continuation Draft Tree API
 * ========================================================================= */

BabeleaDraftHandle *babelea_draft_handle_new(void);
void babelea_draft_handle_free(BabeleaDraftHandle *handle);
int32_t babelea_draft_handle_clear(BabeleaDraftHandle *handle);
int32_t babelea_draft_handle_push_fact(
    BabeleaDraftHandle *handle,
    const uint32_t *tokens,
    size_t len
);

/**
 * Propose a speculative continuation draft tree into a caller-owned buffer
 * with zero heap allocations.
 *
 * Pass cfg == NULL to use default DraftTreeConfig settings.
 * Fails closed with BABELEA_ERR_BUFFER_TOO_SMALL if out_capacity is smaller
 * than the generated tree size.
 */
int32_t babelea_draft_propose(
    const BabeleaDraftHandle *handle,
    const uint32_t *prefix_tokens,
    size_t prefix_len,
    const BabeleaDraftConfig *cfg,
    BabeleaDraftNode *out_nodes,
    size_t out_capacity,
    size_t *out_written
);

/* =========================================================================
 * 25 KB Allowed-Vocabulary Bitmask DFA API
 * ========================================================================= */

BabeleaDfaHandle *babelea_dfa_handle_new(
    const BabeleaSpanInput *spans,
    size_t spans_len
);
void babelea_dfa_handle_free(BabeleaDfaHandle *handle);

/**
 * Populate a caller-owned 25,000-byte (3,125 x uint64_t) allowed-vocabulary
 * bitmask for (state, recent_tokens) with zero heap allocations.
 *
 * out_words_len must be >= BABELEA_VOCAB_200K_WORDS (3125); otherwise fails
 * closed with BABELEA_ERR_BUFFER_TOO_SMALL.
 */
int32_t babelea_dfa_vocab_mask(
    const BabeleaDfaHandle *handle,
    uint32_t state,
    const uint32_t *recent_tokens,
    size_t recent_len,
    uint64_t *out_mask_words,
    size_t out_words_len
);

/* =========================================================================
 * Phase 16 (v0.5.0): Multimodal Vocabulary Projection & Bounded DFA API
 * ========================================================================= */

BabeleaProjectionHandle *babelea_projection_handle_new(
    uint32_t text_passthrough_limit,
    const BabeleaProjectionRule *rules,
    size_t rules_len
);
void babelea_projection_handle_free(BabeleaProjectionHandle *handle);

int32_t babelea_projection_to_decoder(
    const BabeleaProjectionHandle *handle,
    uint32_t babelea_token,
    uint32_t *out_decoder_token
);
int32_t babelea_projection_from_decoder(
    const BabeleaProjectionHandle *handle,
    uint32_t decoder_token,
    uint32_t *out_babelea_token
);

int32_t babelea_draft_propose_projected(
    const BabeleaDraftHandle *handle,
    const BabeleaProjectionHandle *projection,
    const uint32_t *decoder_prefix_tokens,
    size_t prefix_len,
    const BabeleaDraftConfig *cfg,
    BabeleaDraftNode *out_nodes,
    size_t out_capacity,
    size_t *out_written
);

#define BABELEA_TOKENIZER_O200K   ((uint32_t)0u)
#define BABELEA_TOKENIZER_CL100K  ((uint32_t)1u)

BabeleaDfaHandle *babelea_dfa_handle_new_bounded(
    const BabeleaSpanInput *spans,
    size_t spans_len,
    uint32_t tokenizer_profile,
    size_t decoder_vocab_size
);

/* =========================================================================
 * Phase 21 (v0.6.0, Sub-Issue #163): Two-Stage MTP x Babelea Tree Grafting
 * ========================================================================= */

/**
 * Propose a two-stage MTP x Babelea grafted speculative continuation draft
 * tree and 128-bit causal ancestor attention masks into caller-owned fixed
 * buffers with zero heap allocations.
 *
 * - Pass cfg == NULL to use default DraftTreeConfig settings.
 * - Pass mtp_branches == NULL with mtp_branches_len == 0 for pure arena
 *   proposals; if mtp_branches_len > 0 and mtp_branches == NULL, fails closed
 *   with BABELEA_ERR_NULL_PTR.
 * - Every branch in mtp_branches must have 1 <= len <= 4; otherwise fails
 *   closed with BABELEA_ERR_INVALID_LEN.
 * - out_causal_mask_lo and out_causal_mask_hi are optional nullable output
 *   buffers (each holding >= out_capacity uint64_t elements when non-null)
 *   receiving the low 64 bits (nodes 0..63) and high 64 bits (nodes 64..127)
 *   of each node's 128-bit causal ancestor mask.
 * - Fails closed with BABELEA_ERR_BUFFER_TOO_SMALL if out_capacity is smaller
 *   than the generated tree size.
 */
int32_t babelea_mtp_graft_propose(
    const BabeleaDraftHandle *handle,
    const uint32_t *prefix_tokens,
    size_t prefix_len,
    const BabeleaMtpBranch *mtp_branches,
    size_t mtp_branches_len,
    const BabeleaDraftConfig *cfg,
    BabeleaDraftNode *out_nodes,
    uint64_t *out_causal_mask_lo,
    uint64_t *out_causal_mask_hi,
    size_t out_capacity,
    size_t *out_written
);

/* =========================================================================
 * Phase 22 (v0.7.0, Issue #188 P22-W3a): Uketori L3 Witness HMAC-SHA256
 * ========================================================================= */

/**
 * Compute and sign an L3 consumer delivery witness HMAC-SHA256 hex digest
 * (64 lowercase ASCII hex bytes + trailing NUL terminator = 65 bytes).
 *
 * Fails closed with:
 * - BABELEA_ERR_NULL_PTR on null required pointers (accepted_tokens may be NULL
 *   only when accepted_tokens_len == 0).
 * - BABELEA_ERR_INVALID_LEN if hmac_key_len < 16, attempt == 0, or any required
 *   identifier string is empty.
 * - BABELEA_ERR_INVALID_UTF8 if any C-string contains invalid UTF-8 bytes.
 * - BABELEA_ERR_BUFFER_TOO_SMALL if out_hex_capacity < 65.
 */
int32_t babelea_uketori_sign_l3_witness(
    const uint8_t *hmac_key,
    size_t hmac_key_len,
    const char *adapter_id,
    const char *request_id,
    uint64_t attempt,
    const char *tokenizer_id,
    const uint32_t *accepted_tokens,
    size_t accepted_tokens_len,
    size_t accepted_byte_len,
    uint32_t server_truncated,
    uint64_t permission_epoch,
    uint64_t context_epoch,
    uint8_t *out_hex_buf,
    size_t out_hex_capacity
);

#ifdef __cplusplus
}
#endif

#endif /* BABELEA_H */
