//! Iterative Dinkelbach JCA (Joules per Correct Answer) evidence planner,
//! DAG precedence enforcement, Lost-in-the-Middle edge placement, and
//! deterministic paired bootstrap confidence intervals (`#185 P22-SW5`).
//!
//! Compatible with `#![forbid(unsafe_code)]`, `wasm32-unknown-unknown`, and `0` external crates.

use std::collections::{HashMap, HashSet, VecDeque};

use super::types::*;

/// Execution mode for the Dinkelbach JCA planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannerMode {
    Shadow,
    Active,
}

/// Semantic kind of directed precedence constraint between evidence items.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintKind {
    PremiseBeforeException,
    CauseBeforeEffect,
    TemporalOrder,
}

/// Directed ordering edge requiring `before_id` to appear before `after_id`.
///
/// Identifiers match either `EvidenceCandidate.group.fact_id` or
/// `EvidenceCandidate.group.rev_digest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrecedenceConstraint {
    pub kind: ConstraintKind,
    pub before_id: String,
    pub after_id: String,
}

/// Hardware energy, latency, and quality cost model for Dinkelbach JCA planning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostModel {
    pub prefill_setup_ms: f64,
    pub ms_per_prefill_token: f64,
    pub joules_per_prefill_token: f64,
    pub expected_decode_ms: f64,
    pub expected_decode_joules: f64,
    pub base_quality: f64,
    pub min_quality_floor: f64,
    pub middle_anchor_quality_penalty: f64,
    pub max_p95_latency_ms: f64,
    pub kv_block_size_tokens: usize,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            prefill_setup_ms: 4.0,
            ms_per_prefill_token: 0.15,
            joules_per_prefill_token: 0.035,
            expected_decode_ms: 40.0,
            expected_decode_joules: 8.0,
            base_quality: 0.92,
            min_quality_floor: 0.88,
            middle_anchor_quality_penalty: 0.12,
            max_p95_latency_ms: 500.0,
            kv_block_size_tokens: 16,
        }
    }
}

/// Computes Joules per Correct Answer (JCA).
///
/// Returns `f64::INFINITY` when `correct_answers == 0`.
#[inline]
pub fn compute_jca(total_joules: f64, correct_answers: usize) -> f64 {
    if correct_answers == 0 {
        f64::INFINITY
    } else {
        total_joules / (correct_answers as f64)
    }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Computes a deterministic 95% `(lo, hi)` bootstrap confidence interval for JCA
/// using SplitMix64 resampling over `(joules, correct_answers)` sample pairs.
pub fn paired_bootstrap_jca_ci(
    samples: &[(f64, usize)],
    iterations: usize,
    seed: u64,
) -> (f64, f64) {
    if samples.is_empty() || iterations == 0 {
        return (f64::INFINITY, f64::INFINITY);
    }
    let n = samples.len();
    let mut rng = seed;
    let mut estimates = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let mut total_j = 0.0_f64;
        let mut total_c = 0_usize;
        for _ in 0..n {
            let idx = (splitmix64_next(&mut rng) as usize) % n;
            total_j += samples[idx].0;
            total_c = total_c.saturating_add(samples[idx].1);
        }
        estimates.push(compute_jca(total_j, total_c));
    }
    estimates.sort_by(|a, b| a.total_cmp(b));
    let lo_idx = (((iterations as f64) * 0.025).floor() as usize).min(iterations - 1);
    let hi_idx = (((iterations as f64) * 0.975).ceil() as usize)
        .saturating_sub(1)
        .min(iterations - 1);
    (estimates[lo_idx], estimates[hi_idx])
}

/// Estimates prefill token cost for a candidate atomic fact group.
fn estimate_candidate_tokens(c: &EvidenceCandidate) -> usize {
    let g = &c.group;
    let bytes = g.entity.len()
        + g.attribute.len()
        + g.value.len()
        + g.unit.len()
        + g.exception.len()
        + g.provenance_uri.len()
        + 16;
    bytes.div_ceil(4).max(1)
}

fn eval_energy(order: &[usize], tokens: &[usize], cost: &CostModel) -> f64 {
    let total_tokens: usize = order.iter().map(|&i| tokens[i]).sum();
    let effective_tokens = if cost.kv_block_size_tokens > 0 {
        let bs = cost.kv_block_size_tokens;
        total_tokens.div_ceil(bs) * bs
    } else {
        total_tokens
    };
    (effective_tokens as f64) * cost.joules_per_prefill_token + cost.expected_decode_joules
}

fn eval_quality(order: &[usize], candidates: &[EvidenceCandidate], cost: &CostModel) -> f64 {
    let n = order.len();
    let base = if cost.base_quality.is_finite() {
        cost.base_quality
    } else {
        1.0
    };
    let mut q = base.clamp(0.0, 1.0);
    if n >= 3 {
        let penalty = if cost.middle_anchor_quality_penalty.is_finite() {
            cost.middle_anchor_quality_penalty.max(0.0)
        } else {
            0.0
        };
        for (pos, &idx) in order.iter().enumerate() {
            if pos > 0 && pos + 1 < n && candidates[idx].critical_edge_anchor {
                q -= penalty;
            }
        }
    }
    if !q.is_finite() {
        return 0.01;
    }
    q.clamp(0.01, 1.0)
}

/// Compares two candidates for front placement given current Dinkelbach `lambda`.
/// Returns ordering where `Ordering::Less` means `a` is preferred before `b`.
fn cmp_front_priority(
    a: usize,
    b: usize,
    candidates: &[EvidenceCandidate],
    tokens: &[usize],
    cost: &CostModel,
    lambda: f64,
) -> std::cmp::Ordering {
    let ca = &candidates[a];
    let cb = &candidates[b];
    let score_a = (tokens[a] as f64) * cost.joules_per_prefill_token - lambda * ca.utility;
    let score_b = (tokens[b] as f64) * cost.joules_per_prefill_token - lambda * cb.utility;
    score_a
        .total_cmp(&score_b)
        .then_with(|| ca.valid_from.cmp(&cb.valid_from))
        .then_with(|| ca.group.fact_id.cmp(&cb.group.fact_id))
        .then_with(|| a.cmp(&b))
}

/// Compares two anchor candidates for trailing-edge placement.
fn cmp_back_priority(
    a: usize,
    b: usize,
    candidates: &[EvidenceCandidate],
    tokens: &[usize],
    cost: &CostModel,
    lambda: f64,
) -> std::cmp::Ordering {
    let ca = &candidates[a];
    let cb = &candidates[b];
    let score_a = (tokens[a] as f64) * cost.joules_per_prefill_token - lambda * ca.utility;
    let score_b = (tokens[b] as f64) * cost.joules_per_prefill_token - lambda * cb.utility;
    score_a
        .total_cmp(&score_b)
        .then_with(|| cb.valid_from.cmp(&ca.valid_from))
        .then_with(|| ca.group.fact_id.cmp(&cb.group.fact_id))
        .then_with(|| a.cmp(&b))
}

/// Double-ended topological scheduler that respects all DAG edges and places
/// `critical_edge_anchor` items at leading or trailing edge positions whenever
/// precedence permits (Lost-in-the-Middle avoidance).
fn schedule_with_lambda(
    candidates: &[EvidenceCandidate],
    adj: &[Vec<usize>],
    rev_adj: &[Vec<usize>],
    tokens: &[usize],
    cost: &CostModel,
    lambda: f64,
) -> Vec<usize> {
    let n = candidates.len();
    let mut indeg: Vec<usize> = rev_adj.iter().map(|v| v.len()).collect();
    let mut outdeg: Vec<usize> = adj.iter().map(|v| v.len()).collect();
    let mut placed = vec![false; n];
    let mut front: Vec<usize> = Vec::with_capacity(n);
    let mut back: Vec<usize> = Vec::with_capacity(n);
    let mut place_anchor_back_next = false;

    let place_front = |u: usize,
                       placed: &mut [bool],
                       indeg: &mut [usize],
                       outdeg: &mut [usize],
                       front: &mut Vec<usize>| {
        placed[u] = true;
        front.push(u);
        for &v in &adj[u] {
            if !placed[v] {
                indeg[v] = indeg[v].saturating_sub(1);
            }
        }
        for &p in &rev_adj[u] {
            if !placed[p] {
                outdeg[p] = outdeg[p].saturating_sub(1);
            }
        }
    };

    let place_back = |u: usize,
                      placed: &mut [bool],
                      indeg: &mut [usize],
                      outdeg: &mut [usize],
                      back: &mut Vec<usize>| {
        placed[u] = true;
        back.push(u);
        for &p in &rev_adj[u] {
            if !placed[p] {
                outdeg[p] = outdeg[p].saturating_sub(1);
            }
        }
        for &v in &adj[u] {
            if !placed[v] {
                indeg[v] = indeg[v].saturating_sub(1);
            }
        }
    };

    for _ in 0..n {
        let mut front_anchors: Vec<usize> = Vec::new();
        let mut back_anchors: Vec<usize> = Vec::new();
        let mut front_regular: Vec<usize> = Vec::new();

        for i in 0..n {
            if placed[i] {
                continue;
            }
            if candidates[i].critical_edge_anchor {
                if indeg[i] == 0 {
                    front_anchors.push(i);
                }
                if outdeg[i] == 0 {
                    back_anchors.push(i);
                }
            }
            if indeg[i] == 0 {
                front_regular.push(i);
            }
        }

        if !front_anchors.is_empty() || !back_anchors.is_empty() {
            front_anchors.sort_by(|&a, &b| cmp_front_priority(a, b, candidates, tokens, cost, lambda));
            back_anchors.sort_by(|&a, &b| cmp_back_priority(a, b, candidates, tokens, cost, lambda));

            let chosen_back = if back_anchors.is_empty() {
                false
            } else if front_anchors.is_empty() {
                true
            } else {
                // Alternate front/back placement so multiple unconstrained anchors
                // occupy both the leading and trailing edges first.
                place_anchor_back_next
            };

            if chosen_back {
                let u = back_anchors[0];
                place_back(u, &mut placed, &mut indeg, &mut outdeg, &mut back);
                place_anchor_back_next = false;
            } else {
                let u = front_anchors[0];
                place_front(u, &mut placed, &mut indeg, &mut outdeg, &mut front);
                place_anchor_back_next = true;
            }
            continue;
        }

        front_regular.sort_by(|&a, &b| cmp_front_priority(a, b, candidates, tokens, cost, lambda));
        let u = front_regular[0];
        place_front(u, &mut placed, &mut indeg, &mut outdeg, &mut front);
    }

    back.reverse();
    front.extend(back);
    front
}

/// Orders evidence candidates using iterative Dinkelbach fractional optimization
/// (`min (E(pi) - lambda * q(pi))`, up to 10 iterations, `1e-9` tolerance),
/// enforcing explicit and implicit DAG precedence constraints and placing
/// `critical_edge_anchor` items at leading/trailing edges whenever precedence permits.
///
/// Implicit edges added automatically:
/// - `PremiseBeforeException`: `base_fact_id -> exception_fact_id` when
///   `group.mandatory_exception_of_fact` matches another candidate's `fact_id`.
/// - `dep -> dependent` for each digest in `group.depends_on_revs` matching
///   another candidate's `rev_digest` (or `fact_id` fallback).
///
/// Returns `Err("ErrUnsatisfiablePrecedence: cyclic precedence constraint")` if the
/// combined constraint graph contains any directed cycle (including self-loops).
pub fn order_candidates_dinkelbach_jca(
    candidates: &[EvidenceCandidate],
    constraints: &[PrecedenceConstraint],
    cost: &CostModel,
) -> Result<Vec<EvidenceCandidate>, &'static str> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let n = candidates.len();
    let mut by_fact_id: HashMap<&str, Vec<usize>> = HashMap::with_capacity(n);
    let mut by_rev_digest: HashMap<&str, Vec<usize>> = HashMap::with_capacity(n);

    for (i, c) in candidates.iter().enumerate() {
        if !c.group.fact_id.is_empty() {
            by_fact_id.entry(c.group.fact_id.as_str()).or_default().push(i);
        }
        if !c.group.rev_digest.is_empty() {
            by_rev_digest
                .entry(c.group.rev_digest.as_str())
                .or_default()
                .push(i);
        }
    }

    let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    let mut add_edge = |u: usize, v: usize| {
        if seen_edges.insert((u, v)) {
            adj[u].push(v);
            rev_adj[v].push(u);
        }
    };

    // Implicit edges from atomic fact group metadata.
    for (i, c) in candidates.iter().enumerate() {
        let base_id = c.group.mandatory_exception_of_fact.trim();
        if !base_id.is_empty() {
            if let Some(bases) = by_fact_id.get(base_id) {
                for &u in bases {
                    add_edge(u, i);
                }
            }
        }
        for dep in &c.group.depends_on_revs {
            let dep_key = dep.trim();
            if dep_key.is_empty() {
                continue;
            }
            if let Some(deps) = by_rev_digest.get(dep_key) {
                for &u in deps {
                    add_edge(u, i);
                }
            } else if let Some(deps) = by_fact_id.get(dep_key) {
                for &u in deps {
                    add_edge(u, i);
                }
            }
        }
    }

    // Explicit constraints matching either fact_id or rev_digest.
    for c in constraints {
        let before_key = c.before_id.trim();
        let after_key = c.after_id.trim();
        if before_key.is_empty() || after_key.is_empty() {
            continue;
        }
        let mut befores: Vec<usize> = Vec::new();
        if let Some(v) = by_fact_id.get(before_key) {
            befores.extend_from_slice(v);
        }
        if let Some(v) = by_rev_digest.get(before_key) {
            for &idx in v {
                if !befores.contains(&idx) {
                    befores.push(idx);
                }
            }
        }
        let mut afters: Vec<usize> = Vec::new();
        if let Some(v) = by_fact_id.get(after_key) {
            afters.extend_from_slice(v);
        }
        if let Some(v) = by_rev_digest.get(after_key) {
            for &idx in v {
                if !afters.contains(&idx) {
                    afters.push(idx);
                }
            }
        }
        for &u in &befores {
            for &v in &afters {
                add_edge(u, v);
            }
        }
    }

    // Kahn topological check to fail closed on any directed cycle.
    let mut indeg: Vec<usize> = rev_adj.iter().map(|v| v.len()).collect();
    let mut queue: VecDeque<usize> = VecDeque::new();
    for (i, &deg) in indeg.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }
    let mut visited = 0usize;
    while let Some(u) = queue.pop_front() {
        visited += 1;
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if visited != n {
        return Err("ErrUnsatisfiablePrecedence: cyclic precedence constraint");
    }

    let tokens: Vec<usize> = candidates.iter().map(estimate_candidate_tokens).collect();

    // Iterative Dinkelbach fractional optimization: min (E(pi) - lambda * q(pi))
    let mut best_order = schedule_with_lambda(candidates, &adj, &rev_adj, &tokens, cost, 0.0);
    let init_e = eval_energy(&best_order, &tokens, cost);
    let init_q = eval_quality(&best_order, candidates, cost);
    let mut lambda = if init_q > 0.0 {
        init_e / init_q
    } else {
        f64::INFINITY
    };
    let mut best_ratio = lambda;

    const MAX_DINKELBACH_ITERS: usize = 10;
    const TOL: f64 = 1e-9;

    for _ in 0..MAX_DINKELBACH_ITERS {
        let candidate_order =
            schedule_with_lambda(candidates, &adj, &rev_adj, &tokens, cost, lambda);
        let e = eval_energy(&candidate_order, &tokens, cost);
        let q = eval_quality(&candidate_order, candidates, cost);
        let next_lambda = if q > 0.0 { e / q } else { f64::INFINITY };
        let residual = e - lambda * q;

        if next_lambda <= best_ratio {
            best_ratio = next_lambda;
            best_order = candidate_order;
        }
        if (next_lambda - lambda).abs() <= TOL || residual.abs() <= TOL {
            break;
        }
        lambda = next_lambda;
    }

    Ok(best_order.into_iter().map(|i| candidates[i].clone()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_candidate(
        fact_id: &str,
        rev_digest: &str,
        utility: f64,
        valid_from: i64,
        critical_edge_anchor: bool,
        mandatory_exception_of_fact: &str,
        depends_on_revs: Vec<&str>,
    ) -> EvidenceCandidate {
        EvidenceCandidate {
            group: AtomicFactGroup {
                fact_id: fact_id.to_string(),
                rev_digest: rev_digest.to_string(),
                entity: "ent".to_string(),
                attribute: "attr".to_string(),
                value: format!("val_{fact_id}"),
                unit: String::new(),
                polarity: Polarity::Affirmative,
                exception: String::new(),
                provenance_uri: "doc://test".to_string(),
                provenance_rev: "r1".to_string(),
                byte_span: [0, 10],
                depends_on_revs: depends_on_revs.into_iter().map(str::to_string).collect(),
                mandatory_exception_of_fact: mandatory_exception_of_fact.to_string(),
                mandatory: !mandatory_exception_of_fact.is_empty(),
            },
            utility,
            valid_from,
            critical_edge_anchor,
        }
    }

    #[test]
    fn cost_model_defaults_match_uketori() {
        let cm = CostModel::default();
        assert_eq!(cm.prefill_setup_ms, 4.0);
        assert_eq!(cm.ms_per_prefill_token, 0.15);
        assert_eq!(cm.joules_per_prefill_token, 0.035);
        assert_eq!(cm.expected_decode_ms, 40.0);
        assert_eq!(cm.expected_decode_joules, 8.0);
        assert_eq!(cm.base_quality, 0.92);
        assert_eq!(cm.min_quality_floor, 0.88);
        assert_eq!(cm.middle_anchor_quality_penalty, 0.12);
        assert_eq!(cm.max_p95_latency_ms, 500.0);
        assert_eq!(cm.kv_block_size_tokens, 16);
    }

    #[test]
    fn compute_jca_zero_correct_is_inf() {
        assert!(compute_jca(10.0, 0).is_infinite());
        assert!(compute_jca(10.0, 0).is_sign_positive());
        assert!((compute_jca(15.0, 3) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn paired_bootstrap_jca_ci_is_deterministic() {
        let samples = vec![(10.0, 1), (12.0, 1), (8.0, 1), (14.0, 1), (11.0, 1)];
        let ci1 = paired_bootstrap_jca_ci(&samples, 1000, 42);
        let ci2 = paired_bootstrap_jca_ci(&samples, 1000, 42);
        assert_eq!(ci1, ci2);
        assert!(ci1.0 <= ci1.1);
        assert!(ci1.0 >= 8.0 && ci1.1 <= 14.0);

        let empty_ci = paired_bootstrap_jca_ci(&[], 100, 7);
        assert!(empty_ci.0.is_infinite() && empty_ci.1.is_infinite());
    }

    #[test]
    fn cycle_rejection_explicit_and_implicit() {
        let a = mk_candidate("fA", "revA", 1.0, 10, false, "", vec![]);
        let b = mk_candidate("fB", "revB", 1.0, 20, false, "", vec![]);
        let c = mk_candidate("fC", "revC", 1.0, 30, false, "", vec![]);
        let constraints = vec![
            PrecedenceConstraint {
                kind: ConstraintKind::CauseBeforeEffect,
                before_id: "fA".to_string(),
                after_id: "revB".to_string(),
            },
            PrecedenceConstraint {
                kind: ConstraintKind::TemporalOrder,
                before_id: "fB".to_string(),
                after_id: "fC".to_string(),
            },
            PrecedenceConstraint {
                kind: ConstraintKind::PremiseBeforeException,
                before_id: "revC".to_string(),
                after_id: "fA".to_string(),
            },
        ];
        let err = order_candidates_dinkelbach_jca(&[a, b, c], &constraints, &CostModel::default())
            .unwrap_err();
        assert_eq!(err, "ErrUnsatisfiablePrecedence: cyclic precedence constraint");

        // Self-cycle via implicit mandatory_exception_of_fact
        let self_loop = mk_candidate("fSelf", "revSelf", 1.0, 1, false, "fSelf", vec![]);
        let err2 = order_candidates_dinkelbach_jca(&[self_loop], &[], &CostModel::default())
            .unwrap_err();
        assert_eq!(err2, "ErrUnsatisfiablePrecedence: cyclic precedence constraint");
    }

    #[test]
    fn premise_before_exception_and_depends_on_revs_ordering() {
        let exc = mk_candidate("fExc", "revExc", 10.0, 1, true, "fBase", vec![]);
        let base = mk_candidate("fBase", "revBase", 1.0, 10, false, "", vec![]);
        let dep_child = mk_candidate("fChild", "revChild", 5.0, 2, false, "", vec!["revBase"]);
        let ordered = order_candidates_dinkelbach_jca(
            &[exc, base, dep_child],
            &[],
            &CostModel::default(),
        )
        .unwrap();
        let pos = |id: &str| ordered.iter().position(|c| c.group.fact_id == id).unwrap();
        assert!(pos("fBase") < pos("fExc"));
        assert!(pos("fBase") < pos("fChild"));
    }

    #[test]
    fn critical_edge_anchors_placed_at_edges() {
        let mid1 = mk_candidate("fM1", "rM1", 5.0, 1, false, "", vec![]);
        let a1 = mk_candidate("fA1", "rA1", 2.0, 2, true, "", vec![]);
        let mid2 = mk_candidate("fM2", "rM2", 4.0, 3, false, "", vec![]);
        let a2 = mk_candidate("fA2", "rA2", 3.0, 4, true, "", vec![]);

        let ordered = order_candidates_dinkelbach_jca(
            &[mid1, a1, mid2, a2],
            &[],
            &CostModel::default(),
        )
        .unwrap();
        assert_eq!(ordered.len(), 4);
        assert!(ordered[0].critical_edge_anchor);
        assert!(ordered[3].critical_edge_anchor);
        assert!(!ordered[1].critical_edge_anchor);
        assert!(!ordered[2].critical_edge_anchor);
    }

    #[test]
    fn constrained_exception_anchor_placed_at_trailing_edge() {
        let base = mk_candidate("fBase", "rBase", 1.0, 1, false, "", vec![]);
        let m1 = mk_candidate("fM1", "rM1", 1.0, 2, false, "", vec![]);
        let m2 = mk_candidate("fM2", "rM2", 1.0, 3, false, "", vec![]);
        let exc = mk_candidate("fExc", "rExc", 2.0, 4, true, "fBase", vec![]);

        let ordered = order_candidates_dinkelbach_jca(
            &[base, m1, m2, exc],
            &[],
            &CostModel::default(),
        )
        .unwrap();
        let pos = |id: &str| ordered.iter().position(|c| c.group.fact_id == id).unwrap();
        assert!(pos("fBase") < pos("fExc"));
        assert_eq!(pos("fExc"), ordered.len() - 1);
    }
}
