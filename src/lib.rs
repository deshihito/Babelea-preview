//! Babelea — a deterministic knowledge layer one level above RAG.
//!
//! Pipeline stages, core types, and contracts from `SPEC.md` (v0.2–v0.6.0):
//! - **Write time**: sentence atomization, normalization, date resolution,
//!   rule-based entity typing, and automatic supersession.
//! - **Query time**: deterministic surprisal retrieval, bridge expansion,
//!   submodular packing, and canonical serialization in token space. The
//!   reader is a replaceable component behind the [`reader::Reader`] trait.
//! - **Babelea Σ (v0.4.0 facade)**: O(N) epistemic diff & zero-retokenize
//!   3-way merge, `< 150us` counterfactual what-if & MUC contradiction
//!   tracing, sub-100us offline Bproof auditing, 7-dimensional deterministic
//!   benchmarking, and MCP/JSON-RPC serving — re-exported at the crate root
//!   and grouped under [`sigma`].

pub mod atomize;
pub mod bpack;
pub mod bsrc_compress;
pub mod bpack_compress;
pub mod bpack_infinite_wire;
#[cfg(not(target_arch = "wasm32"))]
pub mod cli_media;
#[cfg(not(target_arch = "wasm32"))]
pub mod cli_uketori;
pub mod chronoresonance;
pub mod code;
pub mod derive;
pub mod entities;
pub mod fact;
pub mod federated;
pub mod ffi;
pub mod index;
pub mod infinite;
pub mod ingest;
pub mod memory;
pub mod neveremem;
pub mod normalize;
pub mod overlay;
pub mod pack;
pub mod posting_compress;
pub mod reader;
pub mod reasoning;
pub mod repack;
pub mod resolve;
pub mod retrieve;
pub mod serialize;
pub mod serve;
pub mod soa_compress;
pub mod spanmdl;
pub mod store;
pub mod text_norm;
pub mod tokenizer;
pub mod tune;
pub mod uketori;
pub mod web;

// Core high-level re-exports.
pub use bpack::{Bpack, BsrcStore, BuildOptions, Tombstone};
pub use index::Index;
pub use overlay::OverlayEngine;
pub use pack::{Pack, PackConfig};
pub use reader::Reader;
pub use store::Store;
pub use tokenizer::{ModalityPlane, ModalityTokenCodec, NaiveTokenizer, O200kTokenizer, Tokenizer};

/// Curated v0.4.0 Babelea Σ high-level facade.
///
/// Re-exports the primary epistemic diff/merge, counterfactual what-if & MUC,
/// offline Bproof verification, 7D Sigma benchmark, and MCP Sigma RPC APIs
/// from a single stable entry point.
pub mod sigma {
    pub use crate::code::muc_trace::{
        extract_minimal_unsat_core, format_unsat_trace, MinimalUnsatCore, MucStagingGate,
        StagingClassification, WriteTierRoute,
    };
    pub use crate::code::unsat_engine::{
        check_neighborhood_satisfiability, DifferenceConstraint, SatResult, UnsatKind, UnsatWitness,
    };
    pub use crate::code::what_if::{
        analyze_counterfactual_what_if, analyze_counterfactual_what_if_with_tokenizer,
        BlastRadiusReport, CounterfactualWorkspace, DecisionMemoryRecord, HypotheticalChange,
        ImpactedDecisionTurn, ImpactedSpecSpan, ImpactedSymbolSpan, SpecConstraintRecord,
        WhatIfConfig,
    };
    pub use crate::federated::epistemic_diff::{
        diff_bpacks, diff_bpacks_with_tokenizer, EpistemicDiffEngine, EpistemicDiffReport,
        TrustTier,
    };
    pub use crate::federated::epistemic_merge::{
        three_way_merge_epistemic, three_way_merge_epistemic_with_tokenizer, EpistemicBranchInput,
        EpistemicMergeResult, MergeConflictFork, MergeExecutionStats, DISPUTED_BY_TAG,
    };
    pub use crate::serve::bproof::{
        compute_bsrc_merkle_root, verify_bproof_excerpt_pages, verify_bproof_full_source,
        verify_bproof_offline, BproofCertificate, BproofError, BproofHeader, BproofIssueParams,
        BproofRejectReason, BproofSpanInput, BproofVerifyContext, BproofVerifyReport,
        BsrcMerkleTree,
    };
    pub use crate::serve::sigma_bench::{
        run_sigma_benchmark_suite, run_sigma_benchmark_suite_with_tokenizer, SigmaBenchReport,
        SigmaDimensionScore,
    };
    pub use crate::serve::sigma_rpc::{
        handle_sigma_rpc_method, handle_sigma_rpc_method_with, is_sigma_rpc_method,
        sigma_tool_schemas, try_dispatch_sigma_tool, AssociativeCoprocessor, L3AssociativeAdapter,
        NullCoprocessor, SigmaFeatureToggles, DEFAULT_SIGMA_BENCH_SEED,
    };
}

use fact::TokenId;
use pack::pack as run_pack;
use retrieve::candidates_for_query;
use serialize::{serialize, serialize_with_titles};

/// End-to-end query: retrieve -> bridge-expand -> pack -> serialize ->
/// reader. The store snapshot is pinned at entry; if the store changes
/// mid-query the answer is still computed against the pinned version's
/// data, because facts are read through values already selected.
pub fn answer_query<R: Reader, T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    reader: &R,
    query_text: &str,
    cfg: &PackConfig,
) -> String {
    let _snapshot = store.snapshot();
    let query_tokens: Vec<TokenId> = tokenizer.encode_text(query_text);

    // Anchor-weighted seeds plus specificity-scored bridge facts
    // (SPEC §12.5), the shared candidate pipeline.
    let (scored, _seeds) = candidates_for_query(store, index, tokenizer, query_text, &[], 64);

    let packed: Pack = run_pack(store, index, tokenizer, &query_tokens, &scored, cfg);
    let tokens = if cfg.serialize_fact_titles {
        serialize_with_titles(store, &packed, tokenizer.delimiter(), tokenizer)
    } else {
        serialize(store, &packed, tokenizer.delimiter())
    };
    reader.answer(&query_tokens, &tokens)
}
