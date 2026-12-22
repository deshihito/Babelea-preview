# Changelog

All notable changes to Babelea will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-22

This release merges the Babelea-preview work (Phases 15–22) with the fixes made on Babelea `main` since 0.4.0.

### Added
- **Multimodal knowledge (Phases 15–17)**: a typed relation multigraph in the `.bpack` relation CSR, `u24` modality planes, and zero-dependency PNG, PPM/BMP, WAV, block-motion video, and VQ NDJSON ingestion with an optional FFmpeg pipe. Available through `babelea ingest-media`, `babelea query-media`, and the `babelea_ingest_media`, `babelea_query_media`, and `babelea_get_media_meta` MCP tools.
- **Compressed storage (Phase 18)**: `BPACKZ` shard transport and `BSRCZ` random-access source blocks, built on delta-varint and Elias-Fano postings, bit-packed metadata, and a zero-dependency Deflate encoder. Uncompressed shards still open unchanged.
- **Infinite context and MTP dual drafting (Phases 19–21)**: a lossless summary DAG, bi-temporal epochs with non-destructive contradiction handling, a PolarQuant + QJL vector index, a prefix-stable epoch packer, a suffix drafter, and MTP tree grafting (`.bpack` section tags 21–24, `babelea_mtp_graft_propose` in the C ABI, and the `babelea_expand`, `babelea_epoch_compact`, and `babelea_draft_graft` MCP tools).
- **Uketori delivery receipts (Phase 22)**: an authoritative fact log, dependency-closed rendering, and HMAC-attested receipts, exposed through `babelea uketori` and `babelea serve --uketori-workspace`.
- `tools/list` still returns the 21 base tools. Pass `profile` (`media`, `infinite`, `uketori`, `all`) or `include_all` to list the new ones.
- **SpanMDL span retrieval (`src/spanmdl.rs`)**: `spanmdl::SpanIndex` retrieves verbatim spans from raw text without chunking, word segmentation, or embeddings. It ranks character-level copies by description-length gain, packs spans under an exact `Tokenizer` budget, follows dialogue turns and calendar dates, and returns an empty pack when the corpus does not explain the query. Library API only.
- **ChronoResonance (`babelea::chronoresonance`)**: zero-dependency causal-state compiler and temporal resonance engine for multi-session dialogue. It tracks cross-session EN/JA state updates with calendar dates, ranks evidence by shared terms, EN/JA concept links, causal chains, and recency, and packs context within an exact `Tokenizer` budget.

### Changed
- Web ingestion reuses page fingerprints, and MCP session turns share search results across the regular and KV delta responses.
- `babelea sync` reuses source bytes and batches file updates. Pack compilation releases intermediate buffers earlier to reduce peak memory.
- `babelea sync` no longer stores the transitive closure of the call graph. Calls still combine with every other relation. A first sync of this repository's `src/` (118 files, 67,000 facts) takes about 14 seconds; it did not finish in 190 seconds before. A store that already holds such conclusions drops them at the next sync that changes or removes a call.
- Searches and `babelea_upsert` are faster while many facts are not flushed yet, and `babelea hook ingest` no longer rewrites the pack when it admits nothing.

### Security
- **Web cache & `.bproof` verification (`src/web/cache_pack.rs`)**: Eliminate circular self-verification in `verify_packed_bproof` by requiring `bsrc_merkle_root_hex`, checking persisted `.bproof` file bytes against the in-memory certificate, and verifying `PackedWebSpan` slices against `.bsrc` contents. Validate `.bsrc` Merkle root and claim byte spans on warm TTL cache loads.
- **Default Biba quarantine on MCP `babelea_upsert` (`src/serve.rs`)**: Route `babelea_upsert` calls without an explicit `trust_tier` through `L0Staging` (`IngestGate` + Biba non-overwrite policy) instead of bypassing quarantine. With `supersede_fact_id`, the statement passes the same gate and takes the tier of the live fact it replaces, at most `L2Verified`.
- `babelea_upsert` and `babelea_tombstone` cannot replace or remove a fact of a higher trust tier, a dated fact cannot supersede one of a higher tier, and conclusions derived across shards take the tier of their weakest premise.
- Unknown WAL trust tiers replay as untrusted, and `babelea sync` records the tier of its sources.
- Directive detection covers invisible characters, HTML comments, templates, and other disguises. Raw conversation turns no longer become core memories because of their wording.
- Web results cannot add lines to packed text, a repeated claim keeps its quarantine, and a search goes to the same address that passed the RustXNG check. The web cache refuses a directory that holds other files and is writable by other users, and leaves the permissions of other directories alone.
- Proofs and media and infinite-context tools check facts as the store reads them: tombstoned and superseded facts are left out, and a certificate cannot claim a higher tier than the store holds.
- FFmpeg ingestion accepts only a fixed list of container formats and stops after 10 minutes.

### Fixed
- Epistemic merge gives the same sidecar regardless of branch order, keeps a fact multi-valued when any branch marks it so, and clamps each peer to its trust cap.
- A second write of an identical fact at a lower trust tier keeps the existing fact without recording a dispute. A different statement under the same `fact_id` records a disputed fork.
- Preserve the higher trust tier when an identical fact is written again. Default searches exclude staged facts before and after asynchronous compaction.
- WAL replay continues after a record type it does not know, a tombstone file of another pack generation is ignored, and tombstones known only from the WAL survive a memory flush.
- Conclusions are retracted with their premises after a flush, and compaction across shards reaches the same conclusions as a single store. A conclusion that a source states directly is no longer stored twice.
- `.bpack` files with overlapping sections, `.bsrc` files with trailing bytes, and concept indexes with unordered postings are refused.
- The contradiction solver detects `!=` against values fixed by differences.
- Negated contractions (`isn't`, `won't`) count as negations everywhere, with straight or curly apostrophes.
- The C ABI accepts unaligned pointers, and cached memory tokens are tied to the tokenizer that made them.
- Stop `babelea sync` on file read errors so unreadable files cannot be mistaken for deletions.
- Return web search `spans[].fact_id` as decimal strings to preserve all 64 bits in JavaScript.
- Enforce the Turn 1 token budget before recording delivered facts. MCP session turns send only the current KV frame, and Hermes shares pending prefetch results for the same session and query.
- **Core storage & tokenizer edge cases (`src/bpack.rs`, `src/memory.rs`, `src/tokenizer/bvocab.rs`)**:
  - Make `BsrcStore::excerpt` $O(\text{span})$ instead of re-validating UTF-8 over the entire `.bsrc` payload on every call.
  - Deduplicate per-fact phonetic postings in `compile_to_bytes_with_version`, matching `merge_bpacks_core` and `MemoryIndex`.
  - Reject duplicate section tags, directory-overlapping section offsets, and mismatched `TAG_FACT_META` lengths in `Bpack::from_backing` / `PagedBpack::open`.
  - Enforce `BMEM_AUX_MAX_*` bounds, safe `usize::try_from` varint conversion, and `u32::MAX` turn sentinel guards in `merge_bmem_shards`.
  - Use checked alignment arithmetic in `BvocabView::from_bytes` to prevent 32-bit/`wasm32` overflow.
- **Documentation & version alignment (`README.md`, `README.ja.md`, `docs/SPEC.md`, `CHANGELOG.md`, `integrations/hermes/*`, `src/serve.rs`)**: Clarify zero-dep fallback tokenizer and evidence-recall benchmark semantics, document all 21 MCP tools and v0.4.0 Σ subsystems (explicitly noting `.bproof` certificates are SHA-256 Merkle integrity commitments without asymmetric signatures), and update Hermes plugin metadata/docstrings.

## [0.4.0] - 2026-12-17

### Added
- **Babelea Σ (Phase 5A–9)** & **v0.4.0 Zero-Dep Core (Phase 10–14)** (PR #125):
  - Pure-Rust `.bvocab` v1 BPE codec (`tiktoken-rs` made optional via `--features tiktoken`), `PagedCacheBacking`, and AVX2 / NEON / WASM32 `simd128` bit-parallel kernels.
  - Pure-Rust FIPS 180-4 SHA-256 and 4 KiB-page `.bproof` Merkle integrity certificates (`babelea verify-proof`, `babelea_issue_proof`, `babelea_verify_proof`).
  - Token-space `babelea diff` / `babelea merge` (`DISPUTED_BY`), bounded `babelea what-if` / MUC contradiction tracing, and 7D `babelea sigma-bench` (`babelea_sigma_bench`, `babelea_sigma_capabilities`).
  - `BMAN v3` Biba trust lattice (`L0`–`L3`), `IngestGate` quarantine, `kv_delta` Turn-1 prefix pinning + Tail Δ-Frame delivery, and DSH integration (`integrations/dsh/`).
  - Localhost RustXNG web search bridge (`babelea web-search`, `babelea web-sync`, `babelea_web_search`) and C-ABI FFI (`include/babelea.h`) + `wasm32-unknown-unknown` support.

## [0.2.0] - 2026-12-16

### Added
- `babelea eval-smoke` CLI subcommand for pre-upgrade quality gating (PR #60).
- Hermes plugin toggles: `prefetch_mode`, `stigmergy_max_waves`, and `recall_mounts` (PR #48), plus runtime kill-switches for the phonetic bridge and Stigmergy max waves (PR #46).

### Fixed
- Destructive-change audit sweep (PRs #39-#117, issues #33-#85): storage/WAL/compaction durability (torn-tail truncation, async compaction synchronization, shard merge and tombstone correctness), MCP/serve/CLI input validation and fail-closed facet filters, phonetic and stigmergic search gating (confidence gates, skeleton deduplication, superseded-fact filtering), entity extraction and deduplication normalization, UTF-8 boundary panics in code parsers, and quadratic lookup paths.
- Windows and 32-bit Unix portability: `StoreLockGuard` hardening, 64-bit `off_t` mmap FFI, Unicode paths, and an MSRV 1.85 CI job with hardened CI/Scorecard workflows (PR #115).

## [0.1.1] - 2026-12-15

### Changed
- **Breaking (MCP JSON-RPC wire format, `src/serve.rs`)**: Emit 64-bit `fact_id` values (and `fact_id` arrays such as `fact_ids` and `superseded_ids`) as V8-safe decimal strings instead of JSON integers in MCP tool responses to prevent IEEE-754 53-bit precision loss in JavaScript/TypeScript clients. Tool request arguments (`babelea_tombstone`, etc.) continue to accept both unsigned 64-bit JSON integers and decimal strings.

### Security
- **MCP path confinement (`src/serve.rs`)**: Refuse unbound `repo_dir` and `out_path` filesystem access in `babelea_neveremem_*` and `babelea_compact`, canonicalize non-existent paths via longest existing ancestor, and reject symlink targets in Neveremem writes and index verification.
- **JSON-RPC / JSON parser hardening (`src/serve.rs`)**: Enforce nesting depth cap (`MAX_JSON_DEPTH = 128`), stdio line-length cap (`MAX_RPC_LINE_BYTES = 16 MiB`), UTF-16 surrogate pair validation, unescaped control-character rejection, trailing-token rejection, finite number checks, and $O(N)$ UTF-8 string parsing.
- **Memory safety & binary parsing (`src/bpack.rs`, `src/memory.rs`)**: Remove `unsafe from_utf8_unchecked` in `BsrcStore::as_str`, harden Unix `mmap`/`munmap` FFI types for 32-bit/64-bit targets, bound heap/vec pre-allocations against crafted `.bpack`/`.bmem` headers, and fix `BlockCursor` overflow/bounds checks.

### Fixed
- **Overlay / WAL / Compaction (`src/overlay.rs`, `src/bpack.rs`)**:
  - Atomic write (`temp -> sync_all -> rename`) across `.bpack`, `.btomb`, `.bsrc`, `.bmem`, and Neveremem files.
  - Truncate torn trailing WAL records on reopen, handle `EINTR` on Unix `flock`, add cross-platform lockfile support for non-Unix targets, align tombstones with resized `.bpack` files, and eliminate `ensure_bpack_exists` TOCTOU races.
  - Fix async compaction races: preserve concurrent `refresh_file_facts` re-inserts, preserve WAL-only tombstones and sibling-agent WAL frames on checkpoint, and guard `finish_compaction` rename under `StoreLockGuard`.
  - Fix `merge_bpacks` facet bit collision across shards, LSM tombstone/superseded shadowing across shards, v1->v2 alias `content_bloom40` preservation, and `superseded_by` filtering in `RelationCsr` and `OverlayEngine`.
  - Bound `OverlayEngine::sessions` map size and enforce exact `tail_budget` in `session_turn`.
- **CLI & Hermes integration (`src/main.rs`, `integrations/hermes/*`)**:
  - Add `--version`/`-V` and `--help`/`-h` (top-level and per-subcommand), expand `~` on all CLI paths and `--mount` RHS, handle `BrokenPipe` cleanly in `pipe`, populate cross-file known symbols and atomize non-AST files in `sync`, support Claude Code `Stop`/`PreCompact` (`transcript_path`, `last_assistant_message`, content-block arrays) in `hook`, and enforce strict combined token budget in `hook prefetch`.
  - Emit V8-safe decimal string `fact_id` values in MCP responses and include JSON Schema `items` on all array properties.
  - Harden Hermes `MemoryProvider`: log `babelea serve` stderr to `serve.log`, expand `~` on mount paths, fix locking/re-init/retry safety, respect `auto_compact == 0`, enforce combined recall budget, archive full transcripts with content-block support and per-message deduplication in `on_pre_compress`, propagate UTC `day`/`query_day`, expose `fact_ids` in `babelea_recall`, validate `fact_id` in `babelea_forget`, and return proper non-zero exit codes in `cli.py`.
- **Neveremem (`src/neveremem.rs`)**:
  - Escape all JSON control characters in `index.json`, sanitize frontmatter scalars and `INDEX.md` bullets, use collision-safe archive filenames, support `budget_tokens == 0`, fix ASCII sentence splitting and spacing in `core_fused`, and reactivate confirmed entries.
- **Core Pipeline (`src/repack.rs`, `src/pack.rs`, `src/serialize.rs`, `src/tokenizer.rs`, `src/code.rs`, `src/normalize.rs`, `src/resolve.rs`, `src/derive.rs`, `src/text_norm.rs`, `src/retrieve.rs`, `src/federated.rs`, `src/ingest.rs`, `src/index.rs`)**:
  - Charge title prefix tokens in `retain_anchor_bands`, guard empty `lens` slices, and add `serialize_transition_chains_within_budget`.
  - Fix lossy multi-byte UTF-8 BPE decoding in `O200kTokenizer` and `PluggableBpeTokenizer`, rank overflow, and Base64 validation.
  - Fix UTF-8 char truncation, `unsafe impl` parsing, Python/TS/Go comment & string tracking, and scoped single-line call-graph extraction in `code.rs`.
  - Validate calendar dates in `parse_iso_day`, protect ISO-8601 timestamps and word boundaries in `resolve.rs`/`normalize.rs`, use calendar-exact month/year shifts, and improve Unicode Latin & `々` handling plus symmetric numeric contrast in `text_norm.rs`.
  - Prevent cyclic derivation provenance and upgrade `retract_derived` to well-founded grounding.
  - Prevent `FederatedMount` Mutex poisoning on worker panic, propagate fallback panics, and avoid unnecessary `merge_scratch` cloning.
  - Deduplicate `word_hashes` in `Index` and keep `Index` synced on duplicate `FactId` re-ingest.
- **Additional Fixes & Performance (PRs #13, #14, #25, #30, #31, #32)**:
  - Cache per-fact title token costs and prune dominated candidates in greedy `pack::pack` (PR #13).
  - Preserve existing facts on tentative/negative Japanese endings during automatic supersession (PR #14).
  - Scan Neveremem frontmatter closing `---` lines in source order across mixed LF/CRLF files (Issue #5 / PR #25).
  - Reject non-hex signed `\uXXXX` escapes, enforce strict `u64`/decimal-string MCP `fact_id` validation, and seed `retract_derived` only with referenced base facts (PR #25).
  - Fix macOS `MAP_PRIVATE` BsrcStore test and decouple `Bpack::open` O(1) validation from non-Unix `Backing::Owned` fallback for Windows CI parity (Issues #26, #27 / PRs #30, #31).
- **OSS Quality & Supply Chain**: Add 3-OS GitHub Actions CI (Node 24 native actions), OpenSSF Scorecard workflow (Issue #29 / PR #32), `CONTRIBUTING.md`, `SECURITY.md`, clean `clippy -D warnings`, clean `rustdoc -D warnings`, and updated docs.

## [0.1.0] - 2026-04-01

### Added
- Initial release of Babelea deterministic token-space knowledge and cognitive memory engine.
