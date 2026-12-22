# Babelea Architecture & Specification

**Babelea** is a deterministic token-space knowledge and cognitive memory layer written in Rust 2021 (`0` neural weights, `0` LLM calls inside the engine, `0` external crate dependencies in the default build, optional `tiktoken-rs` via `--features tiktoken`).

Babelea shifts fact atomization, calendar date resolution, entity typing, contradiction supersession, and relational closure from query time to **write time**, then serves exact-budget, KV-cache-preserving unlabeled memory state at sub-millisecond latency.

## 1. Design Principles

1. **Write-Time Resolution**: Ambiguity, relative dates (`yesterday`, `昨日`, `last week`), numeric grouping, bi-temporal validity intervals, and contradiction supersession are resolved deterministically during ingestion.
2. **Token-Space Exactness**: Facts are stored directly as pre-encoded BPE `TokenBlock` instances (`o200k_base` via `.bvocab` or `--features tiktoken`, `PluggableBpeTokenizer` `.tiktoken` / `cl100k_base`, or the built-in zero-dep fallback codec when no `.bvocab` is present), so every packed context strictly satisfies `total_tokens <= budget_tokens` without character-ratio heuristics.
3. **Intrinsic Pre-Existing Memory (`L1 + L2 + L3`)**: Matched knowledge is rendered as unlabeled declarative world-state prose (`EpistemicMode::Intrinsic`) rather than quoted RAG snippets, while unmatched queries cleanly pass through (`passthrough: true`, `0` injected tokens, `abstain: false`) so the language model behaves 100% normally.
4. **Replaceable Reader Models**: Because multi-hop entity chaining, cross-script phonological bridging, date/sum arithmetic, and `U4` missing-attribute detection execute deterministically before generation, off-the-shelf reader models operate reliably without retrieval RL.

## 2. Write-Time Pipeline (`atomize` -> `normalize` -> `entities` -> `resolve` -> `derive`)

- **Atomization (`src/atomize.rs`, `src/code.rs`)**: Splits prose (English & Japanese) into self-contained statements, or extracts symbol signatures, docstrings, imports, and caller-to-callee graph edges from **Rust, Python, TypeScript/JavaScript, and Go** files.
- **Normalization & Calendar Resolution (`src/normalize.rs`, `src/resolve.rs`)**: Folds full-width forms, normalizes numbers, and resolves absolute and relative EN/JA date expressions against a reference `Day` into canonical dates and `[valid_from, valid_to]` intervals.
- **Entity Typing & Auto-Supersession (`src/entities.rs`, `src/ingest.rs`)**: Extracts typed entities (`Person`, `Organization`, `Place`, `Date`, `Number`, `Other` — including qualified `module::symbol` code paths) and predicate signatures, linking older facts via `superseded_by` and excluding them from active packs whenever a newer statement updates an active single-valued `(subject, predicate_frame)` with overlapping validity.
- **Write-Time Relational Derivation (`src/derive.rs`)**: Computes bounded transitive `located-in` / `subclass-of` / `part-of` / `depends-on` closures and retracts derived conclusions automatically via well-founded reachability when any premise is superseded or removed.

## 3. Binary `.bpack` Format (`v1` / `v2`) & 3-Tier Multi-Shard LSM `OverlayEngine`

- **`.bpack` (`src/bpack.rs`)**: Little-endian, 64-byte-header, `mmap`-backed (`MADV_RANDOM`) immutable container supporting `.bpack` v2 generation alongside full `.bpack` v1 read compatibility:
  - Tokenizer verification hash, $O(1)$ header-and-directory FNV-1a verification on `mmap` open, and 64-bit payload integrity verification (`Bpack::verify_integrity`).
  - 64-byte cache-line-aligned `FactMetaV2` records (`48-bit` token offsets, `32-bit` `source_pack_id`, `64-bit` `.bsrc` byte offsets, and `40-bit` zero-false-negative content-feature Bloom masks), packed `u24` (3-byte) `TokenArena` storage for vocabularies up to `16,777,216` tokens, 64-bit facet bitmasks, and CSR bidirectional relation edges.
  - 128-doc blocked postings lists with contiguous `BlockSkipEntry` tables queried via $O(\log B)$ galloping/binary **Block-Max WAND** exact top-$K$ pruning.
  - Write-time precompiled cross-script Katakana ↔ ASCII phonetic skeleton CSR postings (`TAG_PHONETIC_INDEX`), per-shard 64-Kbit 2-hash token-and-phonetic Bloom filters (`TAG_SHARD_BLOOM`), and optional `.bsrc` verbatim span sidecar for sub-span promotion.
- **3-Tier LSM `OverlayEngine` (`src/overlay.rs`), `.bmanifest` & Shared-Theta Multi-Shard WAND**: Coordinates an in-memory `L0` delta, minor `L1` `mmap` shards, and size-tiered/partitioned `L2+` `mmap` base shards:
  - `.bmanifest` CRC-verified, path-confined shard directory tracking `L1`/`L2+` `.bpack` shards and per-shard `.btomb` tombstone bitsets across live multi-process `sync_external_changes`.
  - `.bwal` CRC-verified write-ahead log replaying uncompacted `upsert_fact`, `tombstone_fact`, and `append_memory_turn` mutations on startup.
  - Fast $O(|\Delta|)$ `L0 -> L1` shard flushes (`flush_delta_shard`, `--auto-compact`) and cascading logarithmic Size-Tiered Merges (`LsmConfig`) leaving multi-GB `L2` base shards untouched, plus size-capped partitioned `L2` consolidation (`merge_bpacks_partitioned_with_tokenizer`, `compact_to_path`, and $O(S)$-snapshot `start_async_compaction`) merging `.bpack` v2 sections directly in token space without BPE decoding.
  - `search_multi_shard_block_max_wand` combining $O(|Q|)$ `TAG_SHARD_BLOOM` shard pruning, exact Unified Global IDF across shards, and newest-to-oldest Shared-Theta upper-bound shard and block pruning.

## 4. Pre-Existing Cognitive State & Clean No-Match Passthrough

- **Content-Grounded Noise Elimination (`QueryContentMatcher`)**: Eliminates raw BPE particle/stopword/punctuation-only WAND matches (e.g., Japanese `の`, `は`, `。` or partial Katakana bigram collisions such as `ログイン` vs `ログ`) at the search root.
- **L1 Epistemic Premise & `U4` `KnownUnknownBoundary` (`render_intrinsic_premise`)**:
  - `EpistemicMode::Silent` (`passthrough: true`): Babelea returns `""` (`0` tokens, `abstain: false`) whenever Babelea includes no grounded match, guaranteeing normal default LLM behavior (`attach_memory_or_passthrough`).
  - `EpistemicMode::Intrinsic`: Strips structural/bi-temporal markers (`[CURRENT ...]`, `(supersedes ...)`, `<|endoftext|>`) into unlabeled declarative sentences.
  - `EpistemicMode::KnownUnknownBoundary`: On entity-matched missing-attribute traps (e.g., intermediate entity exists in memory, terminal possessed attribute does not), emits verified intermediate facts alongside an explicit natural memory-boundary sentence.
- **L2 Monotonic Append-Only Resident KV (`SessionPacker`, `OverlayEngine::session_turn`)**: Splits the token budget into an append-only `resident_prefix` (retaining promoted anchors byte-identically across topic switches for 100% LLM KV-cache reuse until superseded/tombstoned) and a recency-decayed `fleeting_tail`, while preserving `resident_prefix` internally and setting `premise_text` to `""` (`passthrough: true`) on unmatched turns.
- **L3 Sub-Conscious Stream Delta Repack (`OverlayEngine::preconscious_delta_repack`)**: Monitors streaming partial input or `<think>` / code tokens, triggering recall strictly on newly surfaced session identifiers and returning only unseen 2–3 hop delta facts.

## 5. Cross-Script Phonetic, Multi-Hop & Stigmergic Reasoning

- **Zero-Dictionary Katakana ↔ ASCII Metaphone Matching (`src/reasoning.rs`)**: Projects Katakana loanwords and English tokens into consonant skeletons (`キャッシュ ↔ cache`, `データベース ↔ database`, `レートリミット ↔ rate limit`, `ログイン ↔ login`) indexed in $O(1)$ via `PhoneticBpackIndex`.
- **2–3 Hop Directional Entity Chasing & Symbolic Micro-Operators**: Expands `RHS(S_1) -> LHS(S_2) [-> LHS(S_3)]` chains across `.bpack` / `OverlayEngine`. It evaluates chronological `latest`/`earliest`, exact day-span deltas, comma-aware unit-aligned sums, distinct counts, coordinated `AとB` / `A and B` pairing, and dimension-generic All-but-the-Top (`k = 2`) Whitened `SpanMaxSim`.
- **Multi-Wave Stigmergic Blackboard (`src/federated.rs`)**: `FederatedMount::pack_stigmergic` and `OverlayEngine::stigmergic_pack` post Wave-1 recalled callees, structured identifiers, and RHS entities onto a shared blackboard to wake dormant peer `.bpack` shards (`Memory -> Code -> Knowledge`) across up to 5 waves.

## 6. Pure-IR `MemoryIndex`, `.bmem` v3 `mmap` LSM Shards & Evaluation Summary

`MemoryIndex` (`src/memory.rs`) stores and indexes conversational turns using a 4-pass morphological stemmer, `CamelCase` splitter, CJK script-boundary bigrams, cross-script phonetic postings, lightweight common abbreviation normalization, BM25 + Per-Facet RRF, role-aware RM3 pseudo-relevance feedback, 1-hop/2-hop rare-stem expansion, and submodular saturation packing:
- **`.bmem` v3 `mmap` Shards (`MappedMemoryPack`, with `.bmem` v2 read compatibility)**: Provides $O(1)$ header-and-directory FNV-1a verification on `mmap` open, fixed-width 48-byte `TurnMetaV3` random access, pre-encoded 3-byte `u24` BPE `TokenArena` excerpts (`0` candidate-turn BPE re-encodings at query time), 64-Kbit 2-hash stem-and-phonetic Shard Bloom pruning, and zero-re-stem K-way binary merge (`merge_bmem_shards`).
- **Zero-WAL-Bloat LSM Integration (`OverlayEngine`)**: `flush_memory_shard`, `set_auto_flush_memory`, `flush_delta_shard`, `compact_to_path`, and `start_async_compaction` flush live `L0` turns into `L1`/`L2+` `.bmem` v3 `mmap` shards tracked by `.bmanifest` (`BMAN v3`, with read compatibility for v1 and v2), shrinking `.bwal` back to its 8-byte header after flush while querying shards sparsely via `retrieve_and_pack_multi_shard`.

Evaluated as evidence-turn / session recall (`examples/mem_retrieval_bench.rs`, external TSV datasets not bundled) under `o200k_base` at an exact **500-token budget** (`max_excerpt_tokens = 8`, `0` neural weights, `0` domain thesaurus inside `MemoryIndex`, while `src/reasoning/concept_csr.rs` provides an optional built-in synset table):

| Benchmark | Questions | TURN | MEAN | SESSION |
|---|---:|---:|---:|---:|
| **LoCoMo** | `1,978` | **88.1%** | **91.6%** | **96.4%** |
| **LongMemEval-S** | `479` | **96.9%** | **97.9%** | **98.2%** |

## 7. MCP / JSON-RPC 2.0 Server (`babelea serve`)

`babelea serve` runs a zero-dependency newline-delimited JSON-RPC 2.0 / MCP (`protocolVersion: "2024-11-05"`) server on stdio. The `tools/list` response advertises 21 tools.
- **Core & Memory (17 tools in `src/serve.rs`)**: `babelea_query`, `babelea_reason`, `babelea_repack`, `babelea_upsert`, `babelea_tombstone`, `babelea_compact`, `babelea_memory_append`, `babelea_memory_pack`, `babelea_hybrid_pack`, `babelea_neveremem_ingest`, `babelea_neveremem_inject`, `babelea_neveremem_decay`, `babelea_session_turn`, `babelea_preconscious`, `babelea_stigmergy`, `babelea_stats`, and `babelea_web_search`.
- **Babelea Σ (4 tools in `src/serve/sigma_rpc.rs`)**: `babelea_issue_proof`, `babelea_verify_proof`, `babelea_sigma_capabilities`, and `babelea_sigma_bench`.

Extension tools are callable at any time but listed only when `tools/list` asks for them with `profile` (`"media"`, `"infinite"`, `"uketori"`, or `"all"`) or `include_all`:
- **Media (3 tools in `src/serve/media_rpc.rs`)**: `babelea_ingest_media`, `babelea_query_media`, and `babelea_get_media_meta`.
- **Infinite context (3 tools in `src/serve/infinite_rpc.rs`)**: `babelea_expand`, `babelea_epoch_compact`, and `babelea_draft_graft`.
- **Uketori (`src/serve/uketori_rpc.rs`)**: `uketori_*` delivery-receipt tools such as `uketori_prepare`.

64-bit fact IDs in MCP tool responses (including `fact_id`, `fact_ids`, `superseded_ids`, and web search `spans[].fact_id`) are serialized as decimal strings to avoid IEEE-754 53-bit precision loss in JavaScript/V8 clients, while request parameters accept either unsigned 64-bit JSON integers or decimal strings.

When `kv_delta` is enabled, `babelea_session_turn` returns the same text in `content[0].text` and `structuredContent.pack_text`. Turn 1 delivers the frozen prefix within the token budget. Later turns deliver only the delta, which may be empty. The full prefix remains available in `structuredContent.kv_prefix_text`.

## 8. Babelea Σ & v0.4.0 Subsystems

- **Zero-Dep `.bvocab` & SIMD (`src/tokenizer/bvocab.rs`, `src/tokenizer/paged_backing.rs`, `src/tokenizer/simd_kernels.rs`)**: Pure-Rust `.bvocab` v1 BPE codec discovered via `$BABELEA_BVOCAB_PATH` or standard user/executable directories, `PagedCacheBacking` (`< 300 KB` `wasm32` budget), and AVX2 / NEON / WASM32 `simd128` bit-parallel kernels.
- **Epistemic Diff / Merge & Counterfactual MUC (`src/federated/`, `src/code/`)**: `babelea diff` / `babelea merge` token-space epistemic diff and 3-way merge (`DISPUTED_BY`), plus `babelea what-if` / `unsat_engine` / `muc_trace` bounded (`<= 256` atoms) Allen-interval + Bellman-Ford difference-logic contradiction analysis.
- **Biba Integrity Lattice & `kv_delta` (`src/ingest/biba_manifest.rs`, `src/repack/kv_delta.rs`)**: `BMAN v3` 5-tier Biba lattice (`ColdArchive`, `L0Staging`/`L0Untrusted`, `L1Corroborated`, `L2Verified`, `L3Axiom`/`L3Sovereign`), `IngestGate` directive quarantine (applied by default to `babelea_upsert` without `supersede_fact_id`), and monotonic Turn-1 KV-prefix pinning with Tail Δ-Frame delivery.
- **`.bproof` Integrity Certificates (`src/serve/bproof.rs`)**: Pure-Rust FIPS 180-4 SHA-256 and 4 KiB-page binary Merkle inclusion proofs (`BPRF\x00\x01\x00\x00`) with `(fact_id, span)` and envelope hash commitments. Note: `.bproof` v1 certificates provide SHA-256 Merkle integrity commitments only and do not yet carry asymmetric digital signatures (such as Ed25519); verify against an externally pinned `expected_merkle_root` / `expected_commitment_digest` or live engine state.
- **Localhost RustXNG Web Bridge (`src/web/`)**: Loopback-only HTTP client (`127.0.0.1:29483` default), non-redirecting fetch, heuristic prompt-injection quarantine, and `.bpack`/`.bsrc`/`.bproof` TTL cache (`babelea web-search`, `babelea web-sync`, `babelea_web_search`).
- **C-ABI FFI & WASM32 (`src/ffi.rs`, `include/babelea.h`)**: Zero-allocation C11 interface for speculative continuation draft trees (`babelea_draft_propose`) and 25 KB `o200k` vocabulary bitmask DFAs (`babelea_dfa_vocab_mask`), alongside `wasm32-unknown-unknown` builds.

## 9. Infinite Context Core & `MTP × Babelea` Dual-Drafter Architecture (`v0.6.0`)

`v0.6.0` extends the deterministic `.bpack` / `BPACKZ` knowledge layer to multi-hundred-turn, multi-million-token engineering sessions while pairing model-internal short-horizon Multi-Token Prediction (`MTP`) with zero-training, bi-temporally masked long-range `u24` suffix drafting.

### 9.1 `.bpack` Extension Section Tags `21..=24` & `BPACKZ` Wire Compatibility

Building directly after Phase 18's `TAG_COMPRESSED_SECTION_TABLE = 20`, `v0.6.0` reserves four little-endian, CRC-32-verified `.bpack` extension sections:

| Tag | Constant | Purpose & Wire Contract |
|---:|---|---|
| `21` | `TAG_SUMMARY_DAG` | Zero-LLM hierarchical lossless summary DAG nodes, convergence levels (`1..=3`), embedded `LosslessSpanPtr` records (`.bsrc` 64-bit byte offset, `byte_len`, `TokenArena` span, 8-byte SHA-256 commitment prefix), and `.bproof` page-inclusion certificates. |
| `22` | `TAG_BITEMPORAL_EPOCH` | Columnar bi-temporal interaction-epoch validity intervals `[valid_from, invalid_at)` (`u32::MAX` = currently active), Q16.16 fixed-point static survival scores (`omega_q16`), Biba trust tiers, and non-destructive Sigma MUC invalidation witness IDs. |
| `23` | `TAG_POLAR_QJL_INDEX` | Zero-dependency 3-bit PolarQuant + 1-bit QJL compressed associative subspace index (`SplitMix64` seed, power-of-two padded dimension `D`, global `f32` norm, residual `f32` norm, packed 3-bit recursive polar angles, and 64-bit-packed 1-bit QJL sign words). |
| `24` | `TAG_SUFFIX_AUTOMATON` | Pre-indexed `u24` `TokenArena` infinite-context suffix automaton / suffix arena (`BSFX` v1, including lossless 20-byte empty `0`-span / `0`-token wire round-trip with CRC-32 validation) with `dense_id` provenance bindings for bi-temporal and Biba `L0Staging` draft masking. |

- **100% Backward Compatibility**: Legacy `.bpack` v1 / v2 shards without Tags `21..=24` open transparently with zero migration steps (defaulting every alive fact to `valid_from = 0, invalid_at = u32::MAX`).
- **Deterministic `BPACKZ` Transport**: All extension sections `21..=24` round-trip bit-for-bit through `BPACKZ` (`BPACKZ\x00\x01\x00`, per-64-KiB-chunk RFC 1951 Fixed-Huffman Deflate / Raw codec selection with per-chunk CRC-32 and full-container CRC-32 + FNV-1a verification), failing closed on any header, section-length, or 1-bit payload corruption.

### 9.2 Zero-LLM Lossless Hierarchical Summary DAG (`TAG_SUMMARY_DAG = 21`)

- **Deterministic 3-Stage Budget Convergence (`0` Generative LLM Calls)**: Compacts historical dialogue and code-evolution turns strictly within `(tau_soft, tau_hard)` token thresholds measured directly against the active `Tokenizer`:
  1. **Level 1 (Structural Skeleton)**: Retains AST/heading scope (`SpanScopeRecord`), symbol signatures, relational edges, and explicit constraint/correction tokens.
  2. **Level 2 (Salient Signature & SPO)**: Prunes prose wrappers down to high-salience `subject -> predicate/value` triples and function/type signatures whenever Level 1 exceeds `tau_soft`.
  3. **Level 3 (Hard Token-Bounded Slice)**: Enforces deterministic boundary-aligned truncation so the converged rollup satisfies `compacted_tokens <= tau_hard` with mathematical certainty.
- **Reversible `.bsrc` Provenance & Isolated Sub-Context Expansion**: Every summary node stores a 36-byte `LosslessSpanPtr` alongside a `.bproof` Merkle inclusion certificate. Sub-task expansion (`babelea_expand` / `expand_node_isolated`) verifies `verify_bproof_offline` (or light-client $O(k \log N)$ `verify_bproof_excerpt_pages`) and the 8-byte SHA-256 span commitment fail-closed before returning the bit-exact original `.bsrc` UTF-8 excerpt in an isolated sub-context—preventing main-loop context flooding.

### 9.3 Bi-Temporal Epoch CSR & Non-Destructive Sigma MUC Invalidation (`TAG_BITEMPORAL_EPOCH = 22`)

- **Monotonic Interaction Epochs (`ActiveEpochFilter`)**: Tracks temporal state over monotonic interaction epochs `e: u32` via half-open intervals `[valid_from, invalid_at)` (`valid_from <= at_epoch && at_epoch < invalid_at`).
- **Cross-OS Q16.16 Fixed-Point Inertia Decay**: Computes effective survival score $\Omega_{\text{eff}}(\Delta e)$ from static Q16.16 salience $\Omega \in [0, 65536]$ using integer binary exponentiation with inertia modulation $\mu(\Omega) = 1 - \eta \Omega$ (zero IEEE-754 `exp` drift across `x86_64`, `aarch64`, and `wasm32-unknown-unknown`), extending the half-life of explicit architectural constraints and user corrections far beyond low-salience conversational turns.
- **Sigma MUC Non-Destructive Invalidation**: When incoming epoch-`e` facts and active facts form an unsatisfiable functional interval clash or `DifferenceConstraint` negative cycle in `unsat_engine` / `extract_minimal_unsat_core`, contradicted older-epoch (or lower-trust-tier) facts in the verified 1-minimal `MinimalUnsatCore` are **never physically deleted**; instead they transition to `invalid_at = current_epoch` with an attached `[UNSAT #sA vs #sB]` witness trace. Both historical `as_of_epoch` time-travel audits and latest `current_epoch` queries remain simultaneously satisfiable (`SatResult::Sat`).

### 9.4 Pure-Rust 3-bit PolarQuant + 1-bit QJL Subspace Index (`TAG_POLAR_QJL_INDEX = 23`)

- **Data-Oblivious Orthogonal Isotropization**: Applies deterministic `SplitMix64` $\pm 1$ sign flips followed by an $O(D \log D)$ normalized Fast Walsh-Hadamard Transform (FWHT) over power-of-two padded dimension `D`, eliminating codebook training.
- **Zero-Block-Scale 3-bit Recursive Polar Tree**: Converts rotated coordinate pairs recursively into `(radius, angle)` hierarchy levels, storing a single global `f32` vector norm plus $D - 1$ packed 3-bit angles (`[-π, π)` at the leaf level, `[0, π/2]` across non-negative upper levels)—eliminating per-block FP16 normalization constants and achieving `>= 6.5x` memory compression vs. raw FP32 vectors.
- **1-bit QJL `popcnt` Residual Bias Correction**: Projects the Stage-1 reconstruction residual through an independent orthogonal FWHT into `u64`-packed 1-bit signs. Query-time Top-K scanning evaluates `(!(e_word ^ q_word)).count_ones()` (`popcnt`) into a precomputed arcsine lookup table (`0` transcendental calls in the inner scan loop) while filtering candidates through `ActiveEpochFilter`.

### 9.5 3-Tier Prefix-Stable Epoch Packer (`Frozen / EpochWarm / AppendTail`)

- **Three Canonical KV-Cache Tiers (`EpochFrameLayout`)**:
  1. **`Frozen` (`0..frozen_byte_end`)**: System invariants, schema contracts, and `L2+` root anchors. Byte-for-byte immutable across **all turns and all rollover generations**.
  2. **`EpochWarm` (`frozen_byte_end..warm_byte_end`)**: Converged `LosslessSummaryDag` rollup plus canonicalized active CSR facts causally ingested through `current_turn` (excluding only invalidations that occurred at or before `current_turn`). Byte-for-byte immutable across every intra-frame turn within rollover generation `packer_rollover_gen`.
  3. **`AppendTail` (`warm_byte_end..total_byte_len`)**: Strictly append-only intra-frame turn delta frames (`KvMonotonicSessionLedger`). Every non-rollover transition $(t - 1) \to t$ preserves `Frozen + EpochWarm + prior AppendTail` **100.00% byte-identically from byte 0** (`0` intra-epoch KV-cache invalidations).
- **Decoupled Rollover Generation & Biba `L0Staging` Guard**: Only when appending turn `t` would push real tokenized length past `tau_hard` does the packer advance `packer_rollover_gen -> packer_rollover_gen + 1` (used strictly for `[EPOCH_WARM gen=N]` frame identification, completely decoupled from historical timeline epochs) and re-materialize `EpochWarm` from facts and MUC invalidations causally observed through turn `t`. Untrusted or MUC-quarantined `L0Staging` (`TRUST_TIER_L0_UNTRUSTED` / `ColdArchive`) records are physically blocked from promoting into `Frozen` or `EpochWarm`.

### 9.6 `MTP × Babelea` Dual-Drafter Lookahead Tree Grafting (`TAG_SUFFIX_AUTOMATON = 24`)

- **Dual-Drafter Composition (`<= 128` Nodes)**: Combines a model's built-in short-horizon `MtpShortBranch` (`1..=4` tokens + Q8 fixed-point log-probabilities) with Babelea's zero-model `u24` suffix drafter (`ContinuationDraftTree`):
  - **Threshold Fallback**: On high-entropy or novel free-prose steps where corpus suffix support falls below threshold, MTP branches are preserved intact so speculative decoding never regresses below standalone MTP.
  - **MTP Lookahead Concatenation Grafting**: Virtually concatenates the active generation tail with MTP's `1..=2` lookahead tokens (`[prefix_tail.., mtp_0, mtp_1]`), probes the epoch-filtered suffix index, and grafts matching long-range identifier, signature, or schema subtrees directly onto the MTP tip node while automatically deduplicating shared prefix children.
  - **Bi-Temporal & Biba Draft Masking (`0%` Stale Leakage)**: Masks out all MUC-invalidated pre-refactor facts (`invalid_at <= current_epoch`) and Biba `L0Staging` quarantined spans prior to draft tree emission, preventing refactored or deprecated API names from ever entering speculative draft trees.
  - **128-bit Topological Causal Masks & `ModalityPlane` Isolation**: Enforces strict topological node ordering (`parent < node_idx`), emits exact 128-bit ancestor attention masks (`mask(node) == mask(parent) | (1u128 << node_idx)`) compatible with zero-allocation C-ABI verification (`babelea_mtp_graft_propose`), and blocks illegal cross-plane grafting between text BPE (`0x00_0000..=0x0F_FFFF`) and multimodal `u24` VQ planes (`0x10_0000..=0xFF_FFFF`).
  - **4D Deterministic Quality Gate (`infinite_audit`)**: Continuously verified alongside the 7D `sigma-bench` suite across Dimensions `I1` (100-Turn Lossless Compaction & `.bproof` Audit), `I2` (Bi-Temporal Sigma MUC Invalidation & Time-Travel Precision), `I3` (Intra-Epoch Prefix Byte-Identity & Biba `L0Staging` Quarantine), and `I4` (`0%` Stale-Symbol Leakage & $\tau_{\text{graft}} > \max(\tau_{\text{mtp}}, \tau_{\text{suffix}})$).

## 10. SpanMDL Span Retrieval (`src/spanmdl.rs`)

`SpanIndex` is a library-only retriever over raw text, independent of the `.bpack` fact store. It needs no atomization, chunking, word segmentation, or embeddings.

- **Gain**: an order-3 character model prices the query. A range copied from a record saves its bits and pays `1.35 * log2(window) + rarity(df)` for the pointer. Each copy is capped at the information it carries about which record to select, so text found in half of the records carries none.
- **Selection**: greedy over the residual query bits, discounted for sentences that repeat selected text. Nearby turns of the same `(source, session)` corroborate each other.
- **Verdict**: `Grounded`, `Partial`, or `Abstain`, from the share of informative query words that evidence windows attest. The cut rises with corpus size, because larger corpora match unrelated queries by chance more often. A name or identifier that was never recorded always abstains.
- **Budget**: spans are encoded independently with `Tokenizer::encode_fact` and joined by `Tokenizer::delimiter()`. `SpanPack::total_tokens()` is the length of that sequence and never exceeds `budget_tokens`.
- **Verbatim text**: `RetrievedSpan::text` is always the byte-exact slice `bytes` of its record. Only `rendered` may append `[YYYY-MM-DD]` to lines with a relative date.
