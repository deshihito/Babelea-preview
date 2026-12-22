//! Phase 15 (v0.5.0) integration tests covering Epic #115 and Sub-Issues #117–#120:
//! - #117: Multi-edge Fact IR, 24B CompactRelationEdge 3-namespace extension,
//!   edge_flags preservation across compile / mmap / 4KiB PagedBpackEdgeView / K-way merge / Tombstone.
//! - #118: Multi-language (Rust, Python, TypeScript, Go) code AST atomizers emitting
//!   typed CodeEdgeKind multigraph edges directly with conservative short-name guards
//!   and zero write-time quadratic transitive closure bloat.
//! - #119: Zero-allocation EdgeFilterMask selective closure & hub degree decay integrated
//!   with Bpack, chase_dp, modal_packer, OverlayEngine, FederatedMount, and retrieve.
//! - #120: O(V + E) visited-bitset reverse epistemic/proof taint closure (diamond DAG +
//!   mutual recursion cycles, < 50 us), MUC trace, What-If blast radius, and O(E) sorted
//!   typed-edge diffing in epistemic_diff.

use std::time::Instant;

use babelea::atomize::span_scope::{scope_flags_to_edge_flags, SCOPE_CONDITIONAL, SCOPE_NEGATED};
use babelea::bpack::{
    compile_to_bytes, merge_bpacks_partitioned_with_tokenizer, write_bpack, Bpack, BuildOptions,
    CompactRelationEdge, PagedBpackEdgeView, Tombstone,
};
use babelea::code::muc_trace::extract_epistemic_muc_trace;
use babelea::code::unsat_engine::{
    compute_epistemic_taint_closure_from_bpack,
};
use babelea::code::what_if::{simulate_epistemic_what_if, simulate_epistemic_what_if_bpack};
use babelea::code::{
    atomize_go, atomize_python, atomize_rust, atomize_typescript, is_ambiguous_short_call_name,
    CodeFactOptions,
};
use babelea::fact::{
    edge_weight_quantized, fnv1a, with_edge_weight, CodeEdgeKind, EdgeDirectionFilter,
    EdgeFilterMask, EdgeNamespace, EpistemicProofEdgeKind, RelationEdge, RelationKind,
    TypedEdgeKind, TypedRelationEdge, EDGE_FLAG_GUARDED, EDGE_FLAG_IS_DIRECT_CALL,
    EDGE_FLAG_IS_TEST_ORIGIN, EDGE_FLAG_IS_TRAIT_IMPL, EDGE_FLAG_TRANSITIVE, EDGE_FLAG_VERIFIED,
};
use babelea::federated::epistemic_diff::{diff_bpack_typed_edges, diff_typed_edges_sorted};
use babelea::federated::{FederatedMount, PackDomain};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::repack::chase_dp::{filtered_bottleneck_dp, ChaseCsrGraph};
use babelea::repack::modal_packer::{pack_filtered_relation_neighborhood, ModalPackerConfig};
use babelea::retrieve::filter_relations_by_mask;
use babelea::store::Store;
use babelea::tokenizer::paged_backing::{
    compute_page_fnv1a_list, PagedCacheBacking, VirtualByteFetcher,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

fn compile_raws(tok: &O200kTokenizer, pack_name: &str, raws: &[RawFact]) -> Vec<u8> {
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_raw_facts(&mut store, &mut index, tok, raws, pack_name, 20000);
    compile_to_bytes(&store, &index, tok, &BuildOptions::default())
}

// ============================================================================
// #117: Multi-edge Fact IR & 24B CompactRelationEdge 3-Namespace Extension
// ============================================================================

#[test]
fn issue_117_wire_size_namespaces_flags_and_legacy_v1_compat() {
    assert_eq!(std::mem::size_of::<CompactRelationEdge>(), 24);

    // Namespace partitioning: 0..=31 Prose, 32..=95 Code, 96..=159 Epistemic.
    assert_eq!(EdgeNamespace::from_rel_kind(0), EdgeNamespace::Prose);
    assert_eq!(
        EdgeNamespace::from_rel_kind(RelationKind::NoIsA.as_u8()),
        EdgeNamespace::Prose
    );
    assert_eq!(
        EdgeNamespace::from_rel_kind(CodeEdgeKind::Calls.as_u8()),
        EdgeNamespace::Code
    );
    assert_eq!(
        EdgeNamespace::from_rel_kind(CodeEdgeKind::TypeRef.as_u8()),
        EdgeNamespace::Code
    );
    assert_eq!(
        EdgeNamespace::from_rel_kind(EpistemicProofEdgeKind::RequiresPremise.as_u8()),
        EdgeNamespace::Epistemic
    );
    assert_eq!(
        EdgeNamespace::from_rel_kind(EpistemicProofEdgeKind::Supersedes.as_u8()),
        EdgeNamespace::Epistemic
    );
    assert_eq!(EdgeNamespace::from_rel_kind(200), EdgeNamespace::Reserved);

    // Exact code assignments.
    assert_eq!(CodeEdgeKind::Calls as u8, 32);
    assert_eq!(CodeEdgeKind::Implements as u8, 33);
    assert_eq!(CodeEdgeKind::HasField as u8, 34);
    assert_eq!(CodeEdgeKind::HasVariant as u8, 35);
    assert_eq!(CodeEdgeKind::Imports as u8, 36);
    assert_eq!(CodeEdgeKind::TestCovers as u8, 37);
    assert_eq!(CodeEdgeKind::TypeRef as u8, 38);

    assert_eq!(EpistemicProofEdgeKind::RequiresPremise as u8, 96);
    assert_eq!(EpistemicProofEdgeKind::Cites as u8, 97);
    assert_eq!(EpistemicProofEdgeKind::Contradicts as u8, 98);
    assert_eq!(EpistemicProofEdgeKind::Taints as u8, 99);
    assert_eq!(EpistemicProofEdgeKind::Supersedes as u8, 100);

    // Roundtrip decode across all 3 namespaces.
    for code in [0u8, 10, 16, 32, 33, 34, 35, 36, 37, 38, 96, 97, 98, 99, 100] {
        let tk = TypedEdgeKind::from_u8(code).expect("valid edge code");
        assert_eq!(tk.as_u8(), code);
    }

    // Quantized 4-bit weight + attribute flags roundtrip.
    let flags = with_edge_weight(EDGE_FLAG_IS_DIRECT_CALL | EDGE_FLAG_VERIFIED, 11);
    assert_eq!(edge_weight_quantized(flags), 11);
    assert_ne!(flags & EDGE_FLAG_IS_DIRECT_CALL, 0);
    assert_ne!(flags & EDGE_FLAG_VERIFIED, 0);
    assert_eq!(edge_weight_quantized(0), 0); // Legacy v1/v2 pad == 0

    // Legacy v1 shard build (edge_flags == 0, rel_kind <= 16) opens cleanly without rebuild.
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[RawFact::plain("Kyoto is located in Japan.", (0, 26))],
        "legacy",
        20000,
    );
    let v1_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let v1_pack = Bpack::from_bytes(v1_bytes).expect("v1 bpack must open");
    let edges = v1_pack.relation_edges("Kyoto");
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].prose_kind(), Some(RelationKind::LocatedIn));
    assert_eq!(edges[0].edge_flags, 0);
}

#[test]
fn issue_117_multi_edge_fact_roundtrip_paged_view_compaction_and_tombstone() {
    let tok = O200kTokenizer::new();

    // Single Fact emitting primary relation + extra_relations + typed_edges across all 3 namespaces.
    let multi_raw = RawFact {
        statement: "TheoremAlpha combines LemmaOne, LemmaTwo, and calls solver::verify.".to_string(),
        source_span: (0, 67),
        aliases: Vec::new(),
        title: Some("proof.rs".to_string()),
        relation: Some(RelationEdge {
            kind: RelationKind::DependsOn,
            subject: "TheoremAlpha".to_string(),
            object: "AxiomBase".to_string(),
            label: None,
        }),
        extra_relations: vec![RelationEdge {
            kind: RelationKind::Requires,
            subject: "TheoremAlpha".to_string(),
            object: "LemmaOne".to_string(),
            label: None,
        }],
        typed_edges: vec![
            TypedRelationEdge::code(
                CodeEdgeKind::Calls,
                "TheoremAlpha",
                "solver::verify",
                EDGE_FLAG_IS_DIRECT_CALL | EDGE_FLAG_VERIFIED,
            ),
            TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::RequiresPremise,
                "TheoremAlpha",
                "LemmaTwo",
                EDGE_FLAG_TRANSITIVE | EDGE_FLAG_VERIFIED,
            ),
        ],
    };
    assert_eq!(multi_raw.all_relations().count(), 2);

    let shard1_bytes = compile_raws(&tok, "p1", &[multi_raw]);
    let shard2_bytes = compile_raws(
        &tok,
        "p2",
        &[RawFact {
            statement: "LemmaTwo cites Paper2026.".to_string(),
            source_span: (0, 25),
            typed_edges: vec![TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::Cites,
                "LemmaTwo",
                "Paper2026",
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        }],
    );

    // 1. Direct memory Bpack read
    let pack1 = Bpack::from_bytes(shard1_bytes.clone()).unwrap();
    let ta_edges = pack1.relation_edges("TheoremAlpha");
    assert_eq!(ta_edges.len(), 4, "single Fact must emit 4 forward edges");
    assert!(ta_edges
        .iter()
        .all(|e| e.fact_dense_id == ta_edges[0].fact_dense_id));
    let call_edge = ta_edges
        .iter()
        .find(|e| e.code_kind() == Some(CodeEdgeKind::Calls))
        .expect("Calls edge present");
    assert_eq!(
        call_edge.edge_flags,
        EDGE_FLAG_IS_DIRECT_CALL | EDGE_FLAG_VERIFIED
    );
    let prem_edge = ta_edges
        .iter()
        .find(|e| e.epistemic_kind() == Some(EpistemicProofEdgeKind::RequiresPremise))
        .expect("RequiresPremise edge present");
    assert_eq!(
        prem_edge.edge_flags,
        EDGE_FLAG_TRANSITIVE | EDGE_FLAG_VERIFIED
    );

    // 2. 4KiB PagedBpackEdgeView (wasm32 compatible paged reader)
    let page_hashes = compute_page_fnv1a_list(&shard1_bytes);
    let fetcher = VirtualByteFetcher::new(shard1_bytes.clone());
    let backing = PagedCacheBacking::with_wasm32_budget(fetcher, page_hashes).unwrap();
    let paged = PagedBpackEdgeView::open(backing).unwrap();
    let paged_edges = paged.relation_edges("TheoremAlpha").unwrap();
    assert_eq!(paged_edges, ta_edges);
    let paged_only_calls = paged
        .relation_edges_by_hash_filtered(
            fnv1a(b"theoremalpha"),
            &EdgeFilterMask::empty(EdgeDirectionFilter::Forward, 1).with_code(CodeEdgeKind::Calls),
        )
        .unwrap();
    assert_eq!(paged_only_calls.len(), 1);
    assert_eq!(paged_only_calls[0].code_kind(), Some(CodeEdgeKind::Calls));

    // 3. Zero-BPE-decode K-way compaction preserving edge_flags and remapping fact_dense_id
    let pack2 = Bpack::from_bytes(shard2_bytes).unwrap();
    let tomb_empty1 = Tombstone::new(pack1.num_facts());
    let tomb_empty2 = Tombstone::new(pack2.num_facts());
    let merged_parts = merge_bpacks_partitioned_with_tokenizer(
        &[(&pack1, Some(&tomb_empty1)), (&pack2, Some(&tomb_empty2))],
        u32::MAX,
        Some(&tok),
        &BuildOptions::default(),
    )
    .unwrap();
    assert_eq!(merged_parts.len(), 1);
    let merged = Bpack::from_bytes(merged_parts.into_iter().next().unwrap()).unwrap();
    let merged_ta = merged.relation_edges("TheoremAlpha");
    assert_eq!(merged_ta.len(), 4);
    assert!(merged_ta.iter().any(|e| {
        e.code_kind() == Some(CodeEdgeKind::Calls)
            && e.edge_flags == (EDGE_FLAG_IS_DIRECT_CALL | EDGE_FLAG_VERIFIED)
    }));
    let merged_l2 = merged.relation_edges("LemmaTwo");
    assert!(merged_l2
        .iter()
        .any(|e| e.epistemic_kind() == Some(EpistemicProofEdgeKind::Cites)));

    // 4. Tombstone check + mmap write/open roundtrip
    let mut tomb_dead = Tombstone::new(merged.num_facts());
    tomb_dead.mark_dead(merged_ta[0].fact_dense_id);
    assert!(merged.has_dead_relation_edge(&tomb_dead));

    let dir = std::env::temp_dir().join(format!("babelea_p15_117_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let bpack_path = dir.join("multi.bpack");
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[RawFact {
            statement: "NodeA calls NodeB.".to_string(),
            source_span: (0, 18),
            typed_edges: vec![TypedRelationEdge::code(
                CodeEdgeKind::Calls,
                "NodeA",
                "NodeB",
                EDGE_FLAG_IS_DIRECT_CALL,
            )],
            ..Default::default()
        }],
        "mmap",
        20000,
    );
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let mmapped = Bpack::open(&bpack_path).unwrap();
    let mm_edges = mmapped.relation_edges("NodeA");
    assert_eq!(mm_edges.len(), 1);
    assert_eq!(mm_edges[0].edge_flags, EDGE_FLAG_IS_DIRECT_CALL);
    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// #118: Multi-Language Code AST Atomizers Emitting Typed Multigraph Edges
// ============================================================================

#[test]
fn issue_118_rust_python_ts_go_emit_typed_code_edges_without_closure_bloat() {
    let tok = O200kTokenizer::new();

    // 1. Rust multi-file fixture
    let rs_files = vec![
        (
            "src/engine.rs".to_string(),
            r#"
use crate::config::RuntimeCfg;

pub trait Executor {
    fn execute(&self);
}

pub struct Runner {
    pub cfg: RuntimeCfg,
}

pub enum RunState {
    Idle,
    Running,
}

impl Executor for Runner {
    fn execute(&self) {
        dispatch_job(&self.cfg);
    }
}

pub fn dispatch_job(cfg: &RuntimeCfg) -> RunState {
    finalize_job(cfg)
}

fn finalize_job(_cfg: &RuntimeCfg) -> RunState {
    RunState::Idle
}
"#
            .to_string(),
        ),
        (
            "src/config.rs".to_string(),
            "pub struct RuntimeCfg { pub max_retries: usize }\n".to_string(),
        ),
        (
            "tests/engine_test.rs".to_string(),
            r#"
#[test]
fn test_dispatch_path() {
    let cfg = RuntimeCfg { max_retries: 3 };
    dispatch_job(&cfg);
}
"#
            .to_string(),
        ),
    ];
    let rs_out = atomize_rust(&rs_files, CodeFactOptions::default());
    let rs_bytes = compile_raws(&tok, "rust_code", &rs_out.raws);
    let rs_pack = Bpack::from_bytes(rs_bytes).unwrap();
    let rs_all = rs_pack.all_relation_edges(None);

    assert!(rs_all.iter().any(|e| e.code_kind() == Some(CodeEdgeKind::Calls)));
    assert!(rs_all
        .iter()
        .any(|e| e.code_kind() == Some(CodeEdgeKind::Implements)
            && (e.edge_flags & EDGE_FLAG_IS_TRAIT_IMPL) != 0));
    assert!(rs_all
        .iter()
        .any(|e| e.code_kind() == Some(CodeEdgeKind::HasField)));
    assert!(rs_all
        .iter()
        .any(|e| e.code_kind() == Some(CodeEdgeKind::HasVariant)));
    assert!(rs_all
        .iter()
        .any(|e| e.code_kind() == Some(CodeEdgeKind::Imports)));
    assert!(rs_all
        .iter()
        .any(|e| e.code_kind() == Some(CodeEdgeKind::TypeRef)));
    assert!(rs_all
        .iter()
        .any(|e| e.code_kind() == Some(CodeEdgeKind::TestCovers)
            && (e.edge_flags & EDGE_FLAG_IS_TEST_ORIGIN) != 0));

    // Verify zero write-time quadratic transitive closure bloat:
    // dispatch_job -> finalize_job (direct), test_dispatch_path -> dispatch_job (direct),
    // NO materialized transitive edge test_dispatch_path -> finalize_job!
    let test_h = fnv1a(b"engine_test::test_dispatch_path");
    let finalize_h = fnv1a(b"engine::finalize_job");
    assert!(
        !rs_pack
            .relation_edges_by_hash(test_h)
            .iter()
            .any(|e| e.dst_entity_hash == finalize_h),
        "Write-time transitive closure must NOT materialize quadratic edges"
    );

    // 2. Python multi-file fixture + ambiguous short-name guard (`get`, `new`, `len`)
    let py_files = vec![
        (
            "service.py".to_string(),
            r#"
from models import OrderPayload

class FastWorker(BaseWorker):
    def process_order(self, payload: OrderPayload):
        validate_order(payload)
        get(payload)

def validate_order(payload: OrderPayload):
    return payload

def get(x):
    return x
"#
            .to_string(),
        ),
        (
            "test_service.py".to_string(),
            r#"
def test_process_order():
    validate_order(None)
"#
            .to_string(),
        ),
    ];
    let py_raws = atomize_python(&py_files);
    let py_edges: Vec<&TypedRelationEdge> =
        py_raws.iter().flat_map(|r| r.typed_edges.iter()).collect();
    assert!(py_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Imports)));
    assert!(py_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Implements)
            && e.subject == "FastWorker"
            && e.object == "BaseWorker"));
    assert!(py_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::TypeRef)
            && e.object == "OrderPayload"));
    assert!(py_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Calls)
            && e.object == "validate_order"));
    assert!(py_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::TestCovers)
            && e.object == "validate_order"
            && (e.edge_flags & EDGE_FLAG_IS_TEST_ORIGIN) != 0));
    assert!(
        !py_edges
            .iter()
            .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Calls) && e.object == "get"),
        "ambiguous short name `get` must be guarded against false call edges"
    );

    // 3. TypeScript fixture
    let ts_files = vec![(
        "router.ts".to_string(),
        r#"
import { RouteTable } from './routes';

export class EdgeRouter implements HttpRouter {
}

export function routeRequest(tbl: RouteTable): RouteResult {
    return resolveRoute(tbl);
}

export function resolveRoute(tbl: RouteTable): RouteResult {
    return tbl;
}
"#
        .to_string(),
    )];
    let ts_raws = atomize_typescript(&ts_files);
    let ts_edges: Vec<&TypedRelationEdge> =
        ts_raws.iter().flat_map(|r| r.typed_edges.iter()).collect();
    assert!(ts_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Imports) && e.object == "./routes"));
    assert!(ts_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Implements)
            && e.subject == "EdgeRouter"
            && e.object == "HttpRouter"));
    assert!(ts_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Calls)
            && e.subject == "routeRequest"
            && e.object == "resolveRoute"));
    assert!(ts_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::TypeRef) && e.object == "RouteTable"));

    // 4. Go fixture
    let go_files = vec![(
        "planner.go".to_string(),
        r#"
import "fmt"

type PlanNode struct {
    Budget TokenBudget
}

func buildPlan(b TokenBudget) PlanNode {
    return refinePlan(b)
}

func refinePlan(b TokenBudget) PlanNode {
    return PlanNode{Budget: b}
}
"#
        .to_string(),
    )];
    let go_raws = atomize_go(&go_files);
    let go_edges: Vec<&TypedRelationEdge> =
        go_raws.iter().flat_map(|r| r.typed_edges.iter()).collect();
    assert!(go_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Imports) && e.object == "fmt"));
    assert!(go_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::HasField)
            && e.subject == "PlanNode"
            && e.object == "PlanNode.Budget"));
    assert!(go_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Calls)
            && e.subject == "buildPlan"
            && e.object == "refinePlan"));
    assert!(go_edges
        .iter()
        .any(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::TypeRef)
            && e.object == "TokenBudget"));

    // Verify ambiguous short-name guard helper and SpanScope -> edge_flags bridge
    assert!(is_ambiguous_short_call_name("new"));
    assert!(is_ambiguous_short_call_name("len"));
    assert!(is_ambiguous_short_call_name("get"));
    assert!(is_ambiguous_short_call_name("from"));
    assert!(!is_ambiguous_short_call_name("dispatch_job"));
    assert_eq!(scope_flags_to_edge_flags(SCOPE_NEGATED), EDGE_FLAG_GUARDED);
    assert_eq!(
        scope_flags_to_edge_flags(SCOPE_CONDITIONAL),
        EDGE_FLAG_GUARDED
    );
    assert_eq!(scope_flags_to_edge_flags(0), 0);
}

// ============================================================================
// #119: EdgeFilterMask Selective Closure & Hub Degree Decay
// ============================================================================

#[test]
fn issue_119_hub_pollution_suppression_across_bpack_chase_modal_overlay_federated() {
    let tok = O200kTokenizer::new();

    // Benchmark fixture: SharedConfig is referenced by 24 noisy tests (TestCovers + IS_TEST_ORIGIN)
    // and only 2 production functions (prod_router -> prod_executor -> SharedConfig).
    let mut raws: Vec<RawFact> = Vec::new();
    raws.push(RawFact {
        statement: "prod_router calls prod_executor for request dispatch.".to_string(),
        source_span: (0, 53),
        title: Some("src/router.rs".to_string()),
        typed_edges: vec![TypedRelationEdge::code(
            CodeEdgeKind::Calls,
            "prod_router",
            "prod_executor",
            EDGE_FLAG_IS_DIRECT_CALL | EDGE_FLAG_VERIFIED,
        )],
        ..Default::default()
    });
    raws.push(RawFact {
        statement: "prod_executor uses SharedConfig fields.".to_string(),
        source_span: (0, 39),
        title: Some("src/executor.rs".to_string()),
        typed_edges: vec![TypedRelationEdge::code(
            CodeEdgeKind::TypeRef,
            "prod_executor",
            "SharedConfig",
            EDGE_FLAG_VERIFIED,
        )],
        ..Default::default()
    });
    for i in 0..24 {
        raws.push(RawFact {
            statement: format!("test_case_{i} covers SharedConfig fixture scenario {i}."),
            source_span: (0, 50),
            title: Some(format!("tests/test_{i}.rs")),
            typed_edges: vec![TypedRelationEdge::code(
                CodeEdgeKind::TestCovers,
                format!("test_case_{i}"),
                "SharedConfig",
                EDGE_FLAG_IS_TEST_ORIGIN | EDGE_FLAG_IS_DIRECT_CALL,
            )],
            ..Default::default()
        });
    }

    let bytes = compile_raws(&tok, "hub_bench", &raws);
    let pack = Bpack::from_bytes(bytes.clone()).unwrap();
    let loc_mask = EdgeFilterMask::code_localization();
    let test_mask = EdgeFilterMask::test_impact();

    // Verify hub degree decay monotonicity: deg=1 > deg=10 > deg=62.
    assert!(EdgeFilterMask::hub_decay_factor(1) > EdgeFilterMask::hub_decay_factor(10));
    assert!(EdgeFilterMask::hub_decay_factor(10) > EdgeFilterMask::hub_decay_factor(62));
    assert!((EdgeFilterMask::hub_decay_factor(0) - 1.0).abs() < 1e-6);
    assert!((EdgeFilterMask::hub_decay_factor(2) - 0.5).abs() < 1e-6);

    // 1. Bpack selective closure from SharedConfig with code_localization() excludes all 24 tests!
    let shared_h = fnv1a(b"sharedconfig");
    let prod_hits = pack.collect_filtered_relation_neighborhood(&[shared_h], &loc_mask, None);
    assert_eq!(prod_hits.len(), 2, "only the 2 production facts must survive");
    for (did, _) in &prod_hits {
        let txt = tok.decode(&pack.fact_tokens(*did));
        assert!(!txt.contains("test_case_"), "test leaked into prod localization: {txt}");
    }

    // 2. test_impact() (reverse TestCovers) finds all 24 covering tests and 0 prod facts!
    let test_hits = pack.collect_filtered_relation_neighborhood(&[shared_h], &test_mask, None);
    assert_eq!(test_hits.len(), 24);
    for (did, _) in &test_hits {
        let txt = tok.decode(&pack.fact_tokens(*did));
        assert!(txt.contains("test_case_"));
    }

    // 3. chase_dp::filtered_bottleneck_dp + ChaseCsrGraph::from_compact_relation_edges_filtered
    let all_edges: Vec<(CompactRelationEdge, f64)> = pack
        .all_relation_edges(None)
        .into_iter()
        .map(|e| (e, 0.2))
        .collect();
    let (filtered_graph, _) =
        ChaseCsrGraph::from_compact_relation_edges_filtered(&all_edges, &loc_mask);
    assert!(filtered_graph.num_edges() < all_edges.len());
    let (dp_cands, _) = filtered_bottleneck_dp(&[shared_h], &all_edges, &loc_mask, None);
    assert_eq!(dp_cands.len(), 2);
    for c in &dp_cands {
        let txt = tok.decode(&pack.fact_tokens(c.fact_dense_id));
        assert!(!txt.contains("test_case_"));
    }

    // 4. modal_packer::pack_filtered_relation_neighborhood packs strictly production path within budget
    let cfg = ModalPackerConfig::with_budget(80);
    let modal_res = pack_filtered_relation_neighborhood(
        &pack,
        &tok,
        "SharedConfig prod_router",
        &["SharedConfig"],
        &loc_mask,
        &cfg,
    );
    assert!(modal_res.total_tokens <= 80);
    assert!(!modal_res.verbatim_fact_ids.is_empty());

    // 5. OverlayEngine::stigmergic_pack_with_mask
    let engine = OverlayEngine::from_bpack(pack);
    let ov_res = engine.stigmergic_pack_with_mask(&tok, &["SharedConfig"], 80, 10, 2, &loc_mask);
    assert!(!ov_res.passthrough);
    assert!(ov_res.total_tokens <= 80);
    assert!(!ov_res.intrinsic_premise.contains("test_case_"));
    assert!(ov_res.intrinsic_premise.contains("prod_executor"));

    // 6. FederatedMount::pack_stigmergic_with_mask
    let mut fed = FederatedMount::new();
    fed.mount(
        "code_shard",
        PackDomain::Code,
        OverlayEngine::from_bpack(Bpack::from_bytes(bytes).unwrap()),
    );
    let fed_res = fed.pack_stigmergic_with_mask(&tok, &["SharedConfig"], 80, 10, 2, &loc_mask);
    assert!(!fed_res.passthrough);
    assert!(fed_res.pack.total_tokens <= 80);
    assert!(!fed_res.intrinsic_premise.contains("test_case_"));
    assert!(fed_res.intrinsic_premise.contains("prod_executor"));

    // 7. retrieve::filter_relations_by_mask
    let raw_edges = engine.shards()[0].bpack.all_relation_edges(None);
    let kept = filter_relations_by_mask(&raw_edges, &loc_mask);
    assert!(kept
        .iter()
        .all(|(e, _)| e.code_kind() != Some(CodeEdgeKind::TestCovers)));
}

// ============================================================================
// #120: Epistemic/Proof Taint Closure, MUC, What-If (< 50 us), & O(E) Edge Diff
// ============================================================================

#[test]
fn issue_120_diamond_dag_mutual_cycle_under_50us_and_epistemic_edge_diff() {
    let tok = O200kTokenizer::new();

    // Build a graph containing:
    // 1. Diamond DAG: Top -> Left -> Root, Top -> Right -> Root (RequiresPremise)
    // 2. Mutual recursion cycle: CycA <-> CycB, CycA -> Root (RequiresPremise)
    // 3. Direct Taints edge: Root --Taints--> DerivedClaim
    // 4. Contradicts edge: AxiomConflict --Contradicts--> Root
    let raws = vec![
        RawFact {
            statement: "Left requires premise Root.".to_string(),
            source_span: (0, 27),
            typed_edges: vec![TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::RequiresPremise,
                "Left",
                "Root",
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        },
        RawFact {
            statement: "Right requires premise Root.".to_string(),
            source_span: (0, 28),
            typed_edges: vec![TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::RequiresPremise,
                "Right",
                "Root",
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        },
        RawFact {
            statement: "Top requires premises Left and Right.".to_string(),
            source_span: (0, 37),
            typed_edges: vec![
                TypedRelationEdge::epistemic(
                    EpistemicProofEdgeKind::RequiresPremise,
                    "Top",
                    "Left",
                    EDGE_FLAG_VERIFIED,
                ),
                TypedRelationEdge::epistemic(
                    EpistemicProofEdgeKind::RequiresPremise,
                    "Top",
                    "Right",
                    EDGE_FLAG_VERIFIED,
                ),
            ],
            ..Default::default()
        },
        RawFact {
            statement: "CycA and CycB mutually require each other and Root.".to_string(),
            source_span: (0, 51),
            typed_edges: vec![
                TypedRelationEdge::epistemic(
                    EpistemicProofEdgeKind::RequiresPremise,
                    "CycA",
                    "Root",
                    EDGE_FLAG_VERIFIED,
                ),
                TypedRelationEdge::epistemic(
                    EpistemicProofEdgeKind::RequiresPremise,
                    "CycA",
                    "CycB",
                    EDGE_FLAG_VERIFIED,
                ),
                TypedRelationEdge::epistemic(
                    EpistemicProofEdgeKind::RequiresPremise,
                    "CycB",
                    "CycA",
                    EDGE_FLAG_VERIFIED,
                ),
            ],
            ..Default::default()
        },
        RawFact {
            statement: "Root taints DerivedClaim and contradicts AxiomConflict.".to_string(),
            source_span: (0, 55),
            typed_edges: vec![
                TypedRelationEdge::epistemic(
                    EpistemicProofEdgeKind::Taints,
                    "Root",
                    "DerivedClaim",
                    EDGE_FLAG_VERIFIED,
                ),
                TypedRelationEdge::epistemic(
                    EpistemicProofEdgeKind::Contradicts,
                    "AxiomConflict",
                    "Root",
                    EDGE_FLAG_VERIFIED,
                ),
            ],
            ..Default::default()
        },
    ];

    let pack_v1 = Bpack::from_bytes(compile_raws(&tok, "ep_v1", &raws)).unwrap();
    let root_h = fnv1a(b"root");
    let left_h = fnv1a(b"left");
    let right_h = fnv1a(b"right");
    let top_h = fnv1a(b"top");
    let cyca_h = fnv1a(b"cyca");
    let cycb_h = fnv1a(b"cycb");
    let derived_h = fnv1a(b"derivedclaim");

    // 1. O(V + E) taint closure: zero double-counting on diamond DAG, cycle terminated cleanly
    let closure = compute_epistemic_taint_closure_from_bpack(&pack_v1, &[root_h], None);
    for expected in [root_h, left_h, right_h, top_h, cyca_h, cycb_h, derived_h] {
        assert_eq!(
            closure
                .tainted_entities
                .iter()
                .filter(|&&h| h == expected)
                .count(),
            1,
            "every tainted node must appear exactly once (no diamond double-counting)"
        );
    }
    assert!(closure.cycles_pruned > 0, "cycle/diamond back-edges must be pruned");
    assert!(!closure.contradiction_fact_ids.is_empty());

    // 2. MUC trace & What-If blast radius
    let edges_v1 = pack_v1.all_relation_edges(None);
    let muc = extract_epistemic_muc_trace(&edges_v1, &[root_h]);
    assert!(!muc.core_fact_ids.is_empty());
    assert_eq!(muc.tainted_entities.len(), 7);

    let blast = simulate_epistemic_what_if_bpack(&pack_v1, &[root_h], None);
    assert_eq!(blast.impacted_entities.len(), 7);
    assert!(!blast.impacted_fact_ids.is_empty());

    // Latency budget check: average over 200 runs must be < 50 us.
    let iters = 200u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = simulate_epistemic_what_if(&edges_v1, &[root_h]);
    }
    let avg_us = (t0.elapsed().as_nanos() as f64) / (iters as f64 * 1000.0);
    assert!(
        avg_us < 50.0,
        "O(V + E) epistemic closure + what-if exceeded 50 us budget: avg {avg_us:.2} us"
    );

    // 3. O(E) sorted typed-edge diffing across two shards (added, removed, flag_changed)
    let raws_v2 = vec![
        // Keep Left -> Root with CHANGED edge_flags (added EDGE_FLAG_GUARDED)
        RawFact {
            statement: "Left premise link to Root under guard.".to_string(),
            source_span: (0, 39),
            typed_edges: vec![TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::RequiresPremise,
                "Left",
                "Root",
                EDGE_FLAG_VERIFIED | EDGE_FLAG_GUARDED,
            )],
            ..Default::default()
        },
        // Remove Right -> Root, Add NewTheorem -> Left (Supersedes)
        RawFact {
            statement: "NewTheorem supersedes OldTheorem.".to_string(),
            source_span: (0, 33),
            typed_edges: vec![TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::Supersedes,
                "NewTheorem",
                "OldTheorem",
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        },
    ];
    let pack_v2 = Bpack::from_bytes(compile_raws(&tok, "ep_v2", &raws_v2)).unwrap();
    let diff = diff_bpack_typed_edges(&pack_v1, &pack_v2);
    assert!(!diff.is_empty());
    assert_eq!(diff.added_edges.len(), 1);
    assert_eq!(
        diff.added_edges[0].epistemic_kind(),
        Some(EpistemicProofEdgeKind::Supersedes)
    );
    assert_eq!(diff.flag_changed_edges.len(), 1);
    assert_eq!(diff.flag_changed_edges[0].old_flags, EDGE_FLAG_VERIFIED);
    assert_eq!(
        diff.flag_changed_edges[0].new_flags,
        EDGE_FLAG_VERIFIED | EDGE_FLAG_GUARDED
    );
    assert!(
        diff.removed_edges.len() >= 6,
        "removed edges from v1 should be detected, got {}",
        diff.removed_edges.len()
    );

    // Direct sorted O(E) diff idempotency check
    let self_diff = diff_typed_edges_sorted(&edges_v1, &edges_v1);
    assert!(self_diff.is_empty());
}

// ============================================================================
// Devin PR #125 Review Regression Tests ([125-1] through [125-8])
// ============================================================================

#[test]
fn devin_125_1_incremental_sync_and_wal_replay_preserve_typed_edges() {
    let tok = O200kTokenizer::default();
    let dir = std::env::temp_dir().join(format!(
        "babelea_devin_125_1_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let bpack_path = dir.join("sync.bpack");
    let tomb_path = dir.join("sync.btomb");
    let wal_path = dir.join("sync.bwal");

    let initial_bytes = compile_raws(
        &tok,
        "code",
        &[RawFact {
            statement: "src/app.rs old fact.".to_string(),
            source_span: (0, 20),
            title: Some("src/app.rs".to_string()),
            ..Default::default()
        }],
    );
    std::fs::write(&bpack_path, &initial_bytes).unwrap();

    let mut engine = OverlayEngine::open_with_wal(&bpack_path, Some(&tomb_path), Some(&wal_path), &tok).unwrap();
    let sync_fact = RawFact {
        statement: "handler invokes validator and requires auth.".to_string(),
        source_span: (0, 44),
        title: Some("src/app.rs".to_string()),
        extra_relations: vec![RelationEdge {
            kind: RelationKind::DependsOn,
            subject: "handler".to_string(),
            object: "auth".to_string(),
            label: Some("precondition".to_string()),
        }],
        typed_edges: vec![
            TypedRelationEdge::code(
                CodeEdgeKind::Calls,
                "handler",
                "validator",
                EDGE_FLAG_IS_DIRECT_CALL | EDGE_FLAG_VERIFIED,
            ),
            TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::RequiresPremise,
                "handler",
                "auth_token",
                EDGE_FLAG_GUARDED | EDGE_FLAG_VERIFIED,
            ),
        ],
        ..Default::default()
    };

    // 1. Incremental sync (`replace_file_facts`) must preserve `extra_relations` & `typed_edges`
    let (removed, inserted) = engine
        .refresh_file_raw_facts(&tok, "src/app.rs", "code", &[sync_fact])
        .unwrap();
    assert_eq!(removed, 1);
    assert_eq!(inserted, 1);

    // 2. Re-open a fresh engine from disk WITHOUT compacting first -> triggers WAL replay!
    drop(engine);
    let mut replayed =
        OverlayEngine::open_with_wal(&bpack_path, Some(&tomb_path), Some(&wal_path), &tok).unwrap();
    replayed.compact_to_path(&tok, &bpack_path).unwrap();

    let compacted = Bpack::from_bytes(std::fs::read(&bpack_path).unwrap()).unwrap();
    let edges = compacted.all_relation_edges(None);
    let handler_h = fnv1a(b"handler");
    let validator_h = fnv1a(b"validator");
    let auth_h = fnv1a(b"auth");
    let auth_token_h = fnv1a(b"auth_token");

    assert!(
        edges.iter().any(|e| {
            e.is_forward()
                && e.src_entity_hash == handler_h
                && e.dst_entity_hash == validator_h
                && e.code_kind() == Some(CodeEdgeKind::Calls)
                && e.edge_flags == (EDGE_FLAG_IS_DIRECT_CALL | EDGE_FLAG_VERIFIED)
        }),
        "incremental sync + WAL replay must preserve typed_edges (Calls), got {edges:?}"
    );
    assert!(
        edges.iter().any(|e| {
            e.is_forward()
                && e.src_entity_hash == handler_h
                && e.dst_entity_hash == auth_token_h
                && e.epistemic_kind() == Some(EpistemicProofEdgeKind::RequiresPremise)
                && e.edge_flags == (EDGE_FLAG_GUARDED | EDGE_FLAG_VERIFIED)
        }),
        "incremental sync + WAL replay must preserve typed_edges (RequiresPremise + flags), got {edges:?}"
    );
    assert!(
        edges.iter().any(|e| {
            e.is_forward()
                && e.src_entity_hash == handler_h
                && e.dst_entity_hash == auth_h
                && e.prose_kind() == Some(RelationKind::DependsOn)
        }),
        "incremental sync + WAL replay must preserve extra_relations (DependsOn), got {edges:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn devin_125_2_three_way_merge_detects_one_sided_edge_flags_update_and_delete_conflict() {
    use babelea::federated::epistemic_merge::{
        three_way_merge_epistemic_with_tokenizer, EpistemicBranchInput,
    };

    let tok = O200kTokenizer::default();
    let make_pack = |flags: u16| -> Bpack {
        let raw = RawFact {
            statement: "Service depends on AuthPolicy.".to_string(),
            source_span: (0, 30),
            typed_edges: vec![TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::RequiresPremise,
                "Service",
                "AuthPolicy",
                flags,
            )],
            ..Default::default()
        };
        Bpack::from_bytes(compile_raws(&tok, "spec", &[raw])).unwrap()
    };

    let base_pack = make_pack(EDGE_FLAG_VERIFIED);
    let updated_pack = make_pack(EDGE_FLAG_VERIFIED | EDGE_FLAG_GUARDED);
    let empty_tomb = Tombstone::new(1);
    let deleted_tomb = {
        let mut t = Tombstone::new(1);
        t.mark_dead(0);
        t
    };

    // Case A: `ours`-only edge_flags update
    let res_ours = three_way_merge_epistemic_with_tokenizer(
        EpistemicBranchInput {
            pack: &base_pack,
            tombstone: Some(&empty_tomb),
            sidecars: None,
            max_peer_trust_tier: None,
        },
        EpistemicBranchInput {
            pack: &updated_pack,
            tombstone: Some(&empty_tomb),
            sidecars: None,
            max_peer_trust_tier: None,
        },
        EpistemicBranchInput {
            pack: &base_pack,
            tombstone: Some(&empty_tomb),
            sidecars: None,
            max_peer_trust_tier: None,
        },
        Some(&tok),
        &BuildOptions::default(),
    )
    .unwrap();
    let merged_ours = Bpack::from_bytes(res_ours.merged_bpack_bytes).unwrap();
    let ours_edges = merged_ours.all_relation_edges(None);
    assert!(
        ours_edges.iter().any(|e| {
            e.is_forward()
                && e.epistemic_kind() == Some(EpistemicProofEdgeKind::RequiresPremise)
                && e.edge_flags == (EDGE_FLAG_VERIFIED | EDGE_FLAG_GUARDED)
        }),
        "ours-only edge_flags update must win over unchanged theirs, got {ours_edges:?}"
    );

    // Case B: `theirs`-only edge_flags update
    let res_theirs = three_way_merge_epistemic_with_tokenizer(
        EpistemicBranchInput {
            pack: &base_pack,
            tombstone: Some(&empty_tomb),
            sidecars: None,
            max_peer_trust_tier: None,
        },
        EpistemicBranchInput {
            pack: &base_pack,
            tombstone: Some(&empty_tomb),
            sidecars: None,
            max_peer_trust_tier: None,
        },
        EpistemicBranchInput {
            pack: &updated_pack,
            tombstone: Some(&empty_tomb),
            sidecars: None,
            max_peer_trust_tier: None,
        },
        Some(&tok),
        &BuildOptions::default(),
    )
    .unwrap();
    let merged_theirs = Bpack::from_bytes(res_theirs.merged_bpack_bytes).unwrap();
    let theirs_edges = merged_theirs.all_relation_edges(None);
    assert!(
        theirs_edges.iter().any(|e| {
            e.is_forward()
                && e.epistemic_kind() == Some(EpistemicProofEdgeKind::RequiresPremise)
                && e.edge_flags == (EDGE_FLAG_VERIFIED | EDGE_FLAG_GUARDED)
        }),
        "theirs-only edge_flags update must win over unchanged ours, got {theirs_edges:?}"
    );

    // Case C: `ours` updates edge_flags vs `theirs` deletes fact -> delete-vs-modify conflict
    let res_conflict = three_way_merge_epistemic_with_tokenizer(
        EpistemicBranchInput {
            pack: &base_pack,
            tombstone: Some(&empty_tomb),
            sidecars: None,
            max_peer_trust_tier: None,
        },
        EpistemicBranchInput {
            pack: &updated_pack,
            tombstone: Some(&empty_tomb),
            sidecars: None,
            max_peer_trust_tier: None,
        },
        EpistemicBranchInput {
            pack: &base_pack,
            tombstone: Some(&deleted_tomb),
            sidecars: None,
            max_peer_trust_tier: None,
        },
        Some(&tok),
        &BuildOptions::default(),
    )
    .unwrap();
    assert_eq!(res_conflict.stats.single_sided_retractions, 0);
    assert!(
        !res_conflict.conflict_forks.is_empty(),
        "edge_flags update vs delete must emit a conflict fork instead of silent retraction"
    );
    let merged_conflict = Bpack::from_bytes(res_conflict.merged_bpack_bytes).unwrap();
    assert!(merged_conflict.all_relation_edges(None).iter().any(|e| {
        e.is_forward()
            && e.epistemic_kind() == Some(EpistemicProofEdgeKind::RequiresPremise)
            && e.edge_flags == (EDGE_FLAG_VERIFIED | EDGE_FLAG_GUARDED)
    }));
}

#[test]
fn devin_125_3_python_and_go_same_name_methods_and_go_receiver_types() {
    use babelea::code::extract_call_edges;

    // Python: CsvParser.parse() -> read_csv() vs JsonParser.parse() -> read_json()
    let py_src = r#"
def read_csv(data):
    return data

def read_json(data):
    return data

class CsvParser:
    def parse(self, data):
        return read_csv(data)

class JsonParser:
    def parse(self, data):
        return read_json(data)
"#;
    let py_raws = atomize_python(&[("parsers.py".to_string(), py_src.to_string())]);
    let py_calls: Vec<(&str, &str)> = py_raws
        .iter()
        .flat_map(|r| r.typed_edges.iter())
        .filter(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Calls))
        .map(|e| (e.subject.as_str(), e.object.as_str()))
        .collect();
    assert!(py_calls.contains(&("CsvParser.parse", "read_csv")), "{py_calls:?}");
    assert!(!py_calls.contains(&("CsvParser.parse", "read_json")), "{py_calls:?}");
    assert!(py_calls.contains(&("JsonParser.parse", "read_json")), "{py_calls:?}");
    assert!(!py_calls.contains(&("JsonParser.parse", "read_csv")), "{py_calls:?}");

    let py_ce = extract_call_edges("parsers.py", py_src, &std::collections::HashSet::new());
    assert!(py_ce.iter().any(|e| e.caller == "CsvParser.parse" && e.callee == "read_csv"));
    assert!(!py_ce.iter().any(|e| e.caller == "CsvParser.parse" && e.callee == "read_json"));
    assert!(py_ce.iter().any(|e| e.caller == "JsonParser.parse" && e.callee == "read_json"));
    assert!(!py_ce.iter().any(|e| e.caller == "JsonParser.parse" && e.callee == "read_csv"));

    // Go: (c *CsvParser) Parse() -> readCsv() vs (j *JsonParser) Parse() -> readJson()
    let go_src = r#"
package parsers

func readCsv(s string) string { return s }
func readJson(s string) string { return s }

func (c *CsvParser) Parse(s string) string {
    return readCsv(s)
}

func (j *JsonParser) Parse(s string) string {
    return readJson(s)
}
"#;
    let go_raws = atomize_go(&[("parsers.go".to_string(), go_src.to_string())]);
    let go_calls: Vec<(&str, &str)> = go_raws
        .iter()
        .flat_map(|r| r.typed_edges.iter())
        .filter(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Calls))
        .map(|e| (e.subject.as_str(), e.object.as_str()))
        .collect();
    assert!(go_calls.contains(&("CsvParser.Parse", "readCsv")), "{go_calls:?}");
    assert!(!go_calls.contains(&("CsvParser.Parse", "readJson")), "{go_calls:?}");
    assert!(go_calls.contains(&("JsonParser.Parse", "readJson")), "{go_calls:?}");
    assert!(!go_calls.contains(&("JsonParser.Parse", "readCsv")), "{go_calls:?}");

    let go_ce = extract_call_edges("parsers.go", go_src, &std::collections::HashSet::new());
    assert!(go_ce.iter().any(|e| e.caller == "CsvParser.Parse" && e.callee == "readCsv"));
    assert!(!go_ce.iter().any(|e| e.caller == "CsvParser.Parse" && e.callee == "readJson"));
    assert!(go_ce.iter().any(|e| e.caller == "JsonParser.Parse" && e.callee == "readJson"));
    assert!(!go_ce.iter().any(|e| e.caller == "JsonParser.Parse" && e.callee == "readCsv"));
}

#[test]
fn devin_125_4_muc_core_strictly_minimal_separated_from_blast_radius() {
    let base = fnv1a(b"base");
    let feat_a = fnv1a(b"featurea");
    let feat_b = fnv1a(b"featureb");
    let policy = fnv1a(b"policy");
    let unrelated = fnv1a(b"unrelated");

    let req = EpistemicProofEdgeKind::RequiresPremise.as_u8();
    let contra = EpistemicProofEdgeKind::Contradicts.as_u8();

    let edges = vec![
        // fact 1: FeatureA --RequiresPremise--> Base
        CompactRelationEdge {
            src_entity_hash: feat_a,
            dst_entity_hash: base,
            fact_dense_id: 1,
            rel_kind: req,
            direction: 0,
            edge_flags: EDGE_FLAG_VERIFIED,
        },
        // fact 2: FeatureA --Contradicts--> Policy
        CompactRelationEdge {
            src_entity_hash: feat_a,
            dst_entity_hash: policy,
            fact_dense_id: 2,
            rel_kind: contra,
            direction: 0,
            edge_flags: EDGE_FLAG_VERIFIED,
        },
        // fact 3: FeatureB --RequiresPremise--> Base (downstream blast radius, NO contradiction)
        CompactRelationEdge {
            src_entity_hash: feat_b,
            dst_entity_hash: base,
            fact_dense_id: 3,
            rel_kind: req,
            direction: 0,
            edge_flags: EDGE_FLAG_VERIFIED,
        },
        // fact 4: Unrelated --Contradicts--> Policy (unrelated contradiction)
        CompactRelationEdge {
            src_entity_hash: unrelated,
            dst_entity_hash: policy,
            fact_dense_id: 4,
            rel_kind: contra,
            direction: 0,
            edge_flags: EDGE_FLAG_VERIFIED,
        },
    ];

    let muc = extract_epistemic_muc_trace(&edges, &[base]);
    assert_eq!(
        muc.core_fact_ids,
        vec![1, 2],
        "MUC core must contain ONLY minimal contradiction witness [1, 2], excluding FeatureB (3) and Unrelated (4)"
    );
    assert!(muc.impacted_fact_ids.contains(&1));
    assert!(muc.impacted_fact_ids.contains(&3));
    assert!(!muc.impacted_fact_ids.contains(&4));

    let blast = simulate_epistemic_what_if(&edges, &[base]);
    assert_eq!(blast.muc_trace.core_fact_ids, vec![1, 2]);
    assert!(blast.impacted_entities.contains(&base));
    assert!(blast.impacted_entities.contains(&feat_a));
    assert!(blast.impacted_entities.contains(&feat_b));
    assert!(!blast.impacted_entities.contains(&unrelated));
    assert!(blast.impacted_fact_ids.contains(&1));
    assert!(blast.impacted_fact_ids.contains(&3));
}

#[test]
fn devin_125_5_taint_closure_mask_allows_forward_taints_and_reverse_requires_premise() {
    let tok = O200kTokenizer::default();
    let raws = vec![
        RawFact {
            statement: "Root taints DerivedClaim.".to_string(),
            source_span: (0, 25),
            typed_edges: vec![TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::Taints,
                "Root",
                "DerivedClaim",
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        },
        RawFact {
            statement: "Dependent requires premise Root.".to_string(),
            source_span: (0, 32),
            typed_edges: vec![TypedRelationEdge::epistemic(
                EpistemicProofEdgeKind::RequiresPremise,
                "Dependent",
                "Root",
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        },
        RawFact {
            statement: "Service depends on Root.".to_string(),
            source_span: (0, 24),
            typed_edges: vec![TypedRelationEdge {
                kind: TypedEdgeKind::Prose(RelationKind::DependsOn),
                subject: "Service".to_string(),
                object: "Root".to_string(),
                label: None,
                edge_flags: EDGE_FLAG_VERIFIED,
            }],
            ..Default::default()
        },
    ];
    let pack = Bpack::from_bytes(compile_raws(&tok, "taint_dir", &raws)).unwrap();
    let mask = EdgeFilterMask::taint_closure();
    let root_h = fnv1a(b"root");
    let derived_h = fnv1a(b"derivedclaim");
    let dep_h = fnv1a(b"dependent");
    let svc_h = fnv1a(b"service");

    let from_root = pack.relation_edges_by_hash_filtered(root_h, &mask);
    assert!(
        from_root.iter().any(|e| {
            e.is_forward()
                && e.epistemic_kind() == Some(EpistemicProofEdgeKind::Taints)
                && e.dst_entity_hash == derived_h
        }),
        "taint_closure() must match forward Root --Taints--> DerivedClaim, got {from_root:?}"
    );
    assert!(
        from_root.iter().any(|e| {
            !e.is_forward()
                && e.epistemic_kind() == Some(EpistemicProofEdgeKind::RequiresPremise)
                && e.dst_entity_hash == dep_h
        }),
        "taint_closure() must match reverse RequiresPremise from Root -> Dependent, got {from_root:?}"
    );
    assert!(
        from_root.iter().any(|e| {
            !e.is_forward()
                && e.prose_kind() == Some(RelationKind::DependsOn)
                && e.dst_entity_hash == svc_h
        }),
        "taint_closure() must match reverse DependsOn from Root -> Service, got {from_root:?}"
    );

    // Must NOT reverse Taints from DerivedClaim back to Root
    let from_derived = pack.relation_edges_by_hash_filtered(derived_h, &mask);
    assert!(
        !from_derived
            .iter()
            .any(|e| e.epistemic_kind() == Some(EpistemicProofEdgeKind::Taints)),
        "taint_closure() must NOT traverse reverse Taints from DerivedClaim, got {from_derived:?}"
    );
}

#[test]
fn devin_125_6_bpack_filtered_closure_deterministic_on_converging_paths() {
    let tok = O200kTokenizer::default();
    let mut raws = vec![
        // Low-degree seed A (deg 1): A -> X
        RawFact {
            statement: "SeedA calls NodeX.".to_string(),
            source_span: (0, 18),
            typed_edges: vec![TypedRelationEdge::code(
                CodeEdgeKind::Calls,
                "SeedA",
                "NodeX",
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        },
        // High-degree seed B (deg 14): B -> X + 13 decoys
        RawFact {
            statement: "SeedB calls NodeX.".to_string(),
            source_span: (0, 18),
            typed_edges: vec![TypedRelationEdge::code(
                CodeEdgeKind::Calls,
                "SeedB",
                "NodeX",
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        },
        // Converging downstream edge: X -> Y
        RawFact {
            statement: "NodeX calls TargetY.".to_string(),
            source_span: (0, 20),
            typed_edges: vec![TypedRelationEdge::code(
                CodeEdgeKind::Calls,
                "NodeX",
                "TargetY",
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        },
    ];
    for i in 0..13 {
        let stmt = format!("SeedB calls Decoy{i}.");
        raws.push(RawFact {
            source_span: (0, stmt.len()),
            statement: stmt,
            typed_edges: vec![TypedRelationEdge::code(
                CodeEdgeKind::Calls,
                "SeedB",
                format!("Decoy{i}"),
                EDGE_FLAG_VERIFIED,
            )],
            ..Default::default()
        });
    }
    let pack = Bpack::from_bytes(compile_raws(&tok, "det_bfs", &raws)).unwrap();
    let mask = EdgeFilterMask::empty(EdgeDirectionFilter::Forward, 2)
        .with_code(CodeEdgeKind::Calls)
        .with_hub_degree_decay(true);
    let a_h = fnv1a(b"seeda");
    let b_h = fnv1a(b"seedb");

    let baseline = pack.collect_filtered_relation_neighborhood(&[a_h, b_h], &mask, None);
    for _ in 0..20 {
        let r1 = pack.collect_filtered_relation_neighborhood(&[a_h, b_h], &mask, None);
        let r2 = pack.collect_filtered_relation_neighborhood(&[b_h, a_h], &mask, None);
        assert_eq!(r1, baseline, "closure must be 100% deterministic across runs");
        assert_eq!(
            r2, baseline,
            "closure must be 100% deterministic regardless of seed order"
        );
    }

    // Verify TargetY fact received score propagated from A (deg 1), not B (deg 14)
    let expected_a_score = EdgeFilterMask::hub_decay_factor(1);
    let expected_x_to_y_min = expected_a_score * 0.85 * EdgeFilterMask::hub_decay_factor(10);
    let y_entry = baseline
        .iter()
        .find(|&&(d, _)| {
            pack.fact_title(d).is_none()
                && pack
                    .all_relation_edges(None)
                    .iter()
                    .any(|e| e.fact_dense_id == d && e.dst_entity_hash == fnv1a(b"targety"))
        })
        .expect("TargetY fact must be reached");
    assert!(
        y_entry.1 >= expected_x_to_y_min,
        "converging node X must propagate max score from low-degree A, got {}",
        y_entry.1
    );
}

#[test]
fn devin_125_7_parallel_edge_deletion_emits_no_spurious_flag_change() {
    let src = fnv1a(b"alpha");
    let dst = fnv1a(b"beta");
    let rk = EpistemicProofEdgeKind::RequiresPremise.as_u8();

    let old_edges = vec![
        CompactRelationEdge {
            src_entity_hash: src,
            dst_entity_hash: dst,
            fact_dense_id: 1,
            rel_kind: rk,
            direction: 0,
            edge_flags: 0,
        },
        CompactRelationEdge {
            src_entity_hash: src,
            dst_entity_hash: dst,
            fact_dense_id: 2,
            rel_kind: rk,
            direction: 0,
            edge_flags: EDGE_FLAG_GUARDED,
        },
    ];
    let new_edges = vec![CompactRelationEdge {
        src_entity_hash: src,
        dst_entity_hash: dst,
        fact_dense_id: 2,
        rel_kind: rk,
        direction: 0,
        edge_flags: EDGE_FLAG_GUARDED,
    }];

    let diff = diff_typed_edges_sorted(&old_edges, &new_edges);
    assert!(
        diff.flag_changed_edges.is_empty(),
        "deleting parallel edge [0] while keeping [GUARDED] must emit 0 flag changes, got {:?}",
        diff.flag_changed_edges
    );
    assert!(diff.added_edges.is_empty());
    assert_eq!(diff.removed_edges.len(), 1);
    assert_eq!(diff.removed_edges[0].edge_flags, 0);
}

#[test]
fn devin_125_8_rust_type_refs_prefer_qualified_paths_and_avoid_ambiguous_bare_matches() {
    let files = vec![
        (
            "src/cache.rs".to_string(),
            "pub struct Config { pub ttl_secs: u64 }\n".to_string(),
        ),
        (
            "src/network.rs".to_string(),
            "pub struct Config { pub port: u16 }\n".to_string(),
        ),
        (
            "src/app.rs".to_string(),
            r#"
pub struct CacheClient {
    pub cfg: cache::Config,
}

pub struct NetClient {
    pub cfg: crate::network::Config,
}

pub struct AmbiguousHolder {
    pub cfg: Config,
}

pub fn build_net(cfg: network::Config) -> NetClient {
    NetClient { cfg }
}
"#
            .to_string(),
        ),
    ];

    let out = atomize_rust(&files, CodeFactOptions::default());
    let type_refs: Vec<(&str, &str, u16)> = out
        .raws
        .iter()
        .flat_map(|r| r.typed_edges.iter())
        .filter(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::TypeRef))
        .map(|e| (e.subject.as_str(), e.object.as_str(), e.edge_flags))
        .collect();

    assert!(
        type_refs
            .iter()
            .any(|&(s, o, f)| s == "app::CacheClient" && o == "cache::Config" && (f & EDGE_FLAG_VERIFIED) != 0),
        "CacheClient must resolve qualified cache::Config as verified: {type_refs:?}"
    );
    assert!(
        !type_refs
            .iter()
            .any(|&(s, o, _)| s == "app::CacheClient" && o == "network::Config"),
        "CacheClient must NOT resolve to network::Config: {type_refs:?}"
    );
    assert!(
        type_refs
            .iter()
            .any(|&(s, o, f)| s == "app::NetClient" && o == "network::Config" && (f & EDGE_FLAG_VERIFIED) != 0),
        "NetClient must resolve crate::network::Config as verified: {type_refs:?}"
    );
    assert!(
        !type_refs.iter().any(|&(s, o, f)| {
            s == "app::AmbiguousHolder"
                && (o == "cache::Config" || o == "network::Config")
                && (f & EDGE_FLAG_VERIFIED) != 0
        }),
        "Ambiguous bare Config must NOT produce a verified cross-module edge: {type_refs:?}"
    );
    assert!(
        type_refs
            .iter()
            .any(|&(s, o, f)| s == "app::build_net" && o == "network::Config" && (f & EDGE_FLAG_VERIFIED) != 0),
        "build_net signature must resolve network::Config as verified: {type_refs:?}"
    );
}

// ============================================================================
// PR #125 Devin Round-2 Regression Tests ([125-R2-1] .. [125-R2-5])
// ============================================================================

#[test]
fn devin_125_r2_1_wal_v3_replay_restores_over_256_aliases_and_over_4096_typed_edges() {
    let tok = O200kTokenizer::default();
    let dir = std::env::temp_dir().join(format!(
        "babelea_devin_125_r2_1_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let bpack_path = dir.join("large_v3.bpack");
    let tomb_path = dir.join("large_v3.btomb");
    let wal_path = dir.join("large_v3.bwal");

    let initial_bytes = compile_raws(
        &tok,
        "code",
        &[RawFact {
            statement: "seed fact.".to_string(),
            source_span: (0, 10),
            title: Some("seed.rs".to_string()),
            ..Default::default()
        }],
    );
    std::fs::write(&bpack_path, &initial_bytes).unwrap();

    let aliases: Vec<(String, String)> = (0..260)
        .map(|i| (format!("Entity{i}"), format!("alias_{i}")))
        .collect();
    let typed_edges: Vec<TypedRelationEdge> = (0..4_097)
        .map(|i| {
            TypedRelationEdge::code(
                CodeEdgeKind::Calls,
                "dispatcher",
                format!("handler_{i}"),
                EDGE_FLAG_IS_DIRECT_CALL | EDGE_FLAG_VERIFIED,
            )
        })
        .collect();

    {
        let mut engine =
            OverlayEngine::open_with_wal(&bpack_path, Some(&tomb_path), Some(&wal_path), &tok)
                .unwrap();
        let big_fact = RawFact {
            statement: "dispatcher fans out to 4097 handlers.".to_string(),
            source_span: (0, 37),
            aliases: aliases.clone(),
            title: Some("dispatch.rs".to_string()),
            typed_edges: typed_edges.clone(),
            ..Default::default()
        };
        let (_, inserted) = engine
            .refresh_file_raw_facts(&tok, "dispatch.rs", "code", &[big_fact])
            .unwrap();
        assert_eq!(inserted, 1);
    }

    // Reopen from WAL V3 and compact to verify all 4,097 typed edges survive intact
    // (no 256-alias offset shift and no 4,096-edge truncation).
    let mut reopened =
        OverlayEngine::open_with_wal(&bpack_path, Some(&tomb_path), Some(&wal_path), &tok).unwrap();
    reopened.compact_to_path(&tok, &bpack_path).unwrap();
    let compacted = Bpack::from_bytes(std::fs::read(&bpack_path).unwrap()).unwrap();
    let forward_calls: Vec<CompactRelationEdge> = compacted
        .all_relation_edges(None)
        .into_iter()
        .filter(|e| e.is_forward() && e.rel_kind == CodeEdgeKind::Calls.as_u8())
        .collect();
    assert_eq!(
        forward_calls.len(),
        4_097,
        "WAL V3 replay must restore all 4,097 typed edges without alias shift or 4096 cap"
    );
    let last_target_hash = fnv1a(b"handler_4096");
    assert!(
        forward_calls.iter().any(|e| e.dst_entity_hash == last_target_hash),
        "4097th typed edge (handler_4096) must be present after WAL V3 replay"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn devin_125_r2_2_rust_super_and_crate_typeref_anchored_scope_resolution() {
    let files = vec![(
        "src/lib.rs".to_string(),
        r#"
pub mod cache {
    pub struct Config {
        pub ttl: u64,
    }
}

pub mod app {
    pub mod cache {
        pub struct Config {
            pub local_flag: bool,
        }
    }

    pub struct Service {
        pub parent_cfg: super::cache::Config,
        pub local_cfg: self::cache::Config,
        pub root_cfg: crate::cache::Config,
        pub missing_cfg: super::nonexistent::Config,
    }

    impl Service {
        pub fn rebuild(&self, cfg: super::cache::Config) -> crate::cache::Config {
            cfg
        }
    }
}
"#
        .to_string(),
    )];

    let out = atomize_rust(&files, CodeFactOptions::default());
    let type_refs: Vec<(&str, &str, u16)> = out
        .raws
        .iter()
        .flat_map(|r| r.typed_edges.iter())
        .filter(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::TypeRef))
        .map(|e| (e.subject.as_str(), e.object.as_str(), e.edge_flags))
        .collect();

    // `super::cache::Config` in `lib::app::Service` resolves to `lib::cache::Config` (verified).
    assert!(
        type_refs.iter().any(|&(s, o, f)| {
            s == "lib::app::Service" && o == "lib::cache::Config" && (f & EDGE_FLAG_VERIFIED) != 0
        }),
        "super::cache::Config must resolve to lib::cache::Config: {type_refs:?}"
    );
    // `self::cache::Config` in `lib::app::Service` resolves to `lib::app::cache::Config` (verified).
    assert!(
        type_refs.iter().any(|&(s, o, f)| {
            s == "lib::app::Service"
                && o == "lib::app::cache::Config"
                && (f & EDGE_FLAG_VERIFIED) != 0
        }),
        "self::cache::Config must resolve to lib::app::cache::Config: {type_refs:?}"
    );
    // Method `Service::rebuild` tracks declaring module `lib::app` separately from owner `Service`.
    assert!(
        type_refs.iter().any(|&(s, o, f)| {
            s == "Service::rebuild" && o == "lib::cache::Config" && (f & EDGE_FLAG_VERIFIED) != 0
        }),
        "Service::rebuild super::cache::Config must resolve to lib::cache::Config: {type_refs:?}"
    );
    assert!(
        !type_refs.iter().any(|&(s, o, _)| {
            s == "Service::rebuild" && o == "lib::app::cache::Config"
        }),
        "Service::rebuild super::cache::Config must NOT resolve to lib::app::cache::Config: {type_refs:?}"
    );
    // Unresolvable anchored path `super::nonexistent::Config` must NOT be marked VERIFIED.
    assert!(
        !type_refs.iter().any(|&(s, o, f)| {
            s == "lib::app::Service"
                && o.contains("nonexistent")
                && (f & EDGE_FLAG_VERIFIED) != 0
        }),
        "unresolvable super::nonexistent::Config must not be marked EDGE_FLAG_VERIFIED: {type_refs:?}"
    );
}

#[test]
fn devin_125_r2_3_go_and_python_method_call_chain_continuity_and_ambiguity_guard() {
    // Go: Run -> Worker.Process -> saveRecord (continuous multi-hop chain)
    let go_src = r#"
package worker

func saveRecord(id string) error { return nil }

func (w *Worker) Process(id string) error {
    return saveRecord(id)
}

func Run(w *Worker) error {
    return w.Process("42")
}

func (a *Alpha) Handle() {}
func (b *Beta) Handle() {}

func AmbiguousCaller(x interface{ Handle() }) {
    x.Handle()
}
"#;
    let go_raws = atomize_go(&[("worker.go".to_string(), go_src.to_string())]);
    let go_calls: Vec<(&str, &str)> = go_raws
        .iter()
        .flat_map(|r| r.typed_edges.iter())
        .filter(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Calls))
        .map(|e| (e.subject.as_str(), e.object.as_str()))
        .collect();

    assert!(
        go_calls.contains(&("Run", "Worker.Process")),
        "Go Run must call qualified Worker.Process: {go_calls:?}"
    );
    assert!(
        go_calls.contains(&("Worker.Process", "saveRecord")),
        "Go Worker.Process must call saveRecord: {go_calls:?}"
    );
    assert!(
        !go_calls
            .iter()
            .any(|&(s, o)| s == "AmbiguousCaller" && (o == "Alpha.Handle" || o == "Beta.Handle")),
        "Ambiguous Go method call must not emit a wrong qualified edge: {go_calls:?}"
    );

    // Python: run -> Worker.process -> save_record AND Worker.start -> self.process() -> Worker.process
    let py_src = r#"
def save_record(item):
    return item

class Worker:
    def process(self, item):
        return save_record(item)

    def start(self, item):
        return self.process(item)

def run(worker, item):
    return worker.process(item)

class Alpha:
    def handle(self):
        return 1

class Beta:
    def handle(self):
        return 2

def dispatch(obj):
    return obj.handle()
"#;
    let py_raws = atomize_python(&[("worker.py".to_string(), py_src.to_string())]);
    let py_calls: Vec<(&str, &str)> = py_raws
        .iter()
        .flat_map(|r| r.typed_edges.iter())
        .filter(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Calls))
        .map(|e| (e.subject.as_str(), e.object.as_str()))
        .collect();

    assert!(
        py_calls.contains(&("run", "Worker.process")),
        "Python run must call qualified Worker.process: {py_calls:?}"
    );
    assert!(
        py_calls.contains(&("Worker.start", "Worker.process")),
        "Python self.process() must resolve to Worker.process: {py_calls:?}"
    );
    assert!(
        py_calls.contains(&("Worker.process", "save_record")),
        "Python Worker.process must call save_record: {py_calls:?}"
    );
    assert!(
        !py_calls
            .iter()
            .any(|&(s, o)| s == "dispatch" && (o == "Alpha.handle" || o == "Beta.handle")),
        "Ambiguous Python method call must not emit a wrong qualified edge: {py_calls:?}"
    );
}

#[test]
fn devin_125_r2_4_go_generic_receiver_pair_kv_parsed_cleanly() {
    let go_src = r#"
package pair

func helper() {}

func (p *Pair[K, V]) Swap() {
    helper()
}
"#;
    let go_raws = atomize_go(&[("pair.go".to_string(), go_src.to_string())]);
    let stmts: Vec<&str> = go_raws.iter().map(|r| r.statement.as_str()).collect();
    assert!(
        stmts.iter().any(|s| s.contains("Go func Pair.Swap")),
        "Go generic receiver (p *Pair[K, V]) Swap() must parse as Pair.Swap: {stmts:?}"
    );
    assert!(
        !stmts.iter().any(|s| s.contains("V].Swap")),
        "Go generic receiver must NOT parse as V].Swap: {stmts:?}"
    );
    let go_calls: Vec<(&str, &str)> = go_raws
        .iter()
        .flat_map(|r| r.typed_edges.iter())
        .filter(|e| e.kind == TypedEdgeKind::Code(CodeEdgeKind::Calls))
        .map(|e| (e.subject.as_str(), e.object.as_str()))
        .collect();
    assert!(
        go_calls.contains(&("Pair.Swap", "helper")),
        "Pair.Swap -> helper edge must use Pair.Swap: {go_calls:?}"
    );
}

#[test]
fn devin_125_r2_5_epistemic_muc_inclusion_minimality_with_multi_edge_facts() {
    let root = fnv1a(b"root");
    let a = fnv1a(b"node_a");
    let b = fnv1a(b"node_b");
    let d = fnv1a(b"node_d");
    let x = fnv1a(b"node_x");

    let req = EpistemicProofEdgeKind::RequiresPremise.as_u8();
    let contra = EpistemicProofEdgeKind::Contradicts.as_u8();

    // Fact 1 emits a 3-hop chain Root -> A -> B -> D (RequiresPremise: dependent -> premise).
    // Fact 2 emits a 1-hop shortcut A -> D so BFS shortest path is Root -(1)-> A -(2)-> D.
    // Fact 3 asserts Contradicts(D, X).
    // Since Fact 1 alone already reaches D from Root, Fact 2 is redundant and must be dropped!
    let edges = vec![
        CompactRelationEdge {
            src_entity_hash: a,
            dst_entity_hash: root,
            fact_dense_id: 1,
            rel_kind: req,
            direction: 0,
            edge_flags: EDGE_FLAG_VERIFIED,
        },
        CompactRelationEdge {
            src_entity_hash: b,
            dst_entity_hash: a,
            fact_dense_id: 1,
            rel_kind: req,
            direction: 0,
            edge_flags: EDGE_FLAG_VERIFIED,
        },
        CompactRelationEdge {
            src_entity_hash: d,
            dst_entity_hash: b,
            fact_dense_id: 1,
            rel_kind: req,
            direction: 0,
            edge_flags: EDGE_FLAG_VERIFIED,
        },
        CompactRelationEdge {
            src_entity_hash: d,
            dst_entity_hash: a,
            fact_dense_id: 2,
            rel_kind: req,
            direction: 0,
            edge_flags: EDGE_FLAG_VERIFIED,
        },
        CompactRelationEdge {
            src_entity_hash: d,
            dst_entity_hash: x,
            fact_dense_id: 3,
            rel_kind: contra,
            direction: 0,
            edge_flags: EDGE_FLAG_VERIFIED,
        },
    ];

    let trace = extract_epistemic_muc_trace(&edges, &[root]);
    assert_eq!(
        trace.core_fact_ids,
        vec![1, 3],
        "inclusion-minimality deletion pass must drop redundant shortcut Fact 2"
    );
}
