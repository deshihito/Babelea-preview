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
