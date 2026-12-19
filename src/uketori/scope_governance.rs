//! Phase 22 (`#183 P22-SW3`): Cross-scope governance (`CrossScopeWithholdBase`),
//! scope-isolated transition-free `SnapshotStatsCache`, and adaptive `BinaryFuse8Filter`.
//!
//! Zero external crates; compatible with `#![forbid(unsafe_code)]` and `wasm32-unknown-unknown`.

use std::collections::{BTreeMap, BTreeSet};

use super::types::*;

/// Minimum vocabulary size before adaptive `BinaryFuse8Filter` construction is considered.
pub const MIN_FILTER_VOCAB: usize = 4096;

/// Resolves latest `seq` revision per `(scope, fact_id)` covering
/// `valid_from <= valid_at && valid_at < valid_to`, dropping `OpKind::Retract`,
/// and enforces transitive fixed-point `CrossScopeWithholdBase`:
///
/// - If an active `OpKind::Assert` revision `E` has `!E.event.mandatory_exception_of_fact.is_empty()`
///   targeting `B.event.fact_id`, AND (`!allowed_scopes.contains(&E.event.scope.as_str())` OR
///   `E.event.permission_epoch < live_scope_epoch`), withhold `B` silently (and transitively any
///   fact depending on `B` or having `B` as a mandatory exception).
/// - Output is strictly filtered to `allowed_scopes` with `permission_epoch >= live_scope_epoch`.
pub fn filter_cross_scope_visible_revisions(
    revs: &[FactRevision],
    allowed_scopes: &[&str],
    valid_at: i64,
    live_scope_epoch: u64,
) -> Vec<FactRevision> {
    let mut latest: BTreeMap<(&str, &str), &FactRevision> = BTreeMap::new();
    for rev in revs {
        if rev.event.valid_from <= valid_at && valid_at < rev.event.valid_to {
            let key = (rev.event.scope.as_str(), rev.event.fact_id.as_str());
            match latest.get(&key) {
                Some(cur) if (rev.seq, rev.record_index) < (cur.seq, cur.record_index) => {}
                _ => {
                    latest.insert(key, rev);
                }
            }
        }
    }

    let active: Vec<&FactRevision> = latest
        .into_values()
        .filter(|rev| rev.event.op == OpKind::Assert)
        .collect();

    let allowed_set: BTreeSet<&str> = allowed_scopes.iter().copied().collect();
    let is_unauthorized = |rev: &FactRevision| -> bool {
        !allowed_set.contains(rev.event.scope.as_str())
            || rev.event.permission_epoch < live_scope_epoch
    };

    let mut withheld_fact_ids: BTreeSet<&str> = BTreeSet::new();
    let mut withheld_digests: BTreeSet<&str> = BTreeSet::new();

    for rev in &active {
        if is_unauthorized(rev) {
            insert_rev_digests_changed(rev, &mut withheld_digests);
            if !rev.event.mandatory_exception_of_fact.is_empty() {
                withheld_fact_ids.insert(rev.event.mandatory_exception_of_fact.as_str());
            }
        }
    }

    // Transitive fixed-point propagation for withheld base facts and dependents.
    loop {
        let mut changed = false;
        for rev in &active {
            let fid = rev.event.fact_id.as_str();
            let already_withheld = withheld_fact_ids.contains(fid);

            let dep_withheld = rev.event.depends_on_revs.iter().any(|dep| {
                let d = dep.as_str();
                withheld_digests.contains(d) || withheld_fact_ids.contains(d)
            });
            let exc_of_withheld = !rev.event.mandatory_exception_of_fact.is_empty()
                && withheld_fact_ids.contains(rev.event.mandatory_exception_of_fact.as_str());

            if already_withheld {
                if insert_rev_digests_changed(rev, &mut withheld_digests) {
                    changed = true;
                }
            } else if dep_withheld || exc_of_withheld {
                withheld_fact_ids.insert(fid);
                insert_rev_digests_changed(rev, &mut withheld_digests);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    active
        .into_iter()
        .filter(|rev| {
            !is_unauthorized(rev)
                && !withheld_fact_ids.contains(rev.event.fact_id.as_str())
                && !withheld_digests.contains(rev.rev_digest())
        })
        .cloned()
        .collect()
}

fn insert_rev_digests_changed<'a>(rev: &'a FactRevision, out: &mut BTreeSet<&'a str>) -> bool {
    let mut changed = false;
    if !rev.scoped_bundle_digest.is_empty() && out.insert(rev.scoped_bundle_digest.as_str()) {
        changed = true;
    }
    if !rev.canonical_fact_digest.is_empty() && out.insert(rev.canonical_fact_digest.as_str()) {
        changed = true;
    }
    if !rev.raw_digest.is_empty() && out.insert(rev.raw_digest.as_str()) {
        changed = true;
    }
    changed
}

/// Scope-isolated statistics over a transition-free valid-time interval `[prev_boundary, next_boundary)`.
#[derive(Clone, Debug, PartialEq)]
pub struct ScopedIntervalStats {
    pub scope: String,
    pub interval: [i64; 2],
    pub doc_count: usize,
    pub avg_doc_len: f64,
    pub term_df: BTreeMap<String, usize>,
}

/// Cache of scope-isolated, transition-free valid-time interval statistics.
///
/// Keyed strictly by `(scope, prev_boundary, next_boundary, live_scope_epoch)` where boundaries
/// are derived solely from committed `{valid_from, valid_to}` endpoints within `scope`.
#[derive(Clone, Debug, Default)]
pub struct SnapshotStatsCache {
    entries: BTreeMap<(String, i64, i64, u64), ScopedIntervalStats>,
}

impl SnapshotStatsCache {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    pub fn cache_entries(&self) -> usize {
        self.entries.len()
    }

    /// Computes or retrieves cached statistics strictly within `scope` at `valid_at`.
    /// Out-of-scope revisions have zero influence on `doc_count`, `avg_doc_len`, `term_df`, or `interval`.
    pub fn compute_for_scope(
        &mut self,
        revs: &[FactRevision],
        scope: &str,
        valid_at: i64,
        live_scope_epoch: u64,
    ) -> ScopedIntervalStats {
        let mut prev_boundary = i64::MIN;
        let mut next_boundary = i64::MAX;
        let mut scope_fp = 0xcbf2_9ce4_8422_2325_u64;

        // Collect transition boundaries strictly from revisions belonging to `scope`.
        for rev in revs {
            if rev.event.scope != scope {
                continue;
            }
            // Fast word-level mix of in-scope revision identity & temporal metadata.
            scope_fp = scope_fp.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ rev.seq;
            scope_fp = scope_fp.rotate_left(13) ^ (rev.record_index as u64);
            scope_fp = scope_fp.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (rev.event.valid_from as u64);
            scope_fp = scope_fp.rotate_left(17) ^ (rev.event.valid_to as u64);
            scope_fp = scope_fp.wrapping_mul(0x94d0_49bb_1331_11eb)
                ^ rev.event.permission_epoch
                ^ ((rev.event.op as u64) << 56);
            for &endpoint in &[rev.event.valid_from, rev.event.valid_to] {
                if endpoint <= valid_at && endpoint > prev_boundary {
                    prev_boundary = endpoint;
                } else if endpoint > valid_at && endpoint < next_boundary {
                    next_boundary = endpoint;
                }
            }
        }

        let key_epoch = scope_fp ^ live_scope_epoch.rotate_left(17);
        let cache_key = (scope.to_string(), prev_boundary, next_boundary, key_epoch);
        if let Some(cached) = self.entries.get(&cache_key) {
            return cached.clone();
        }

        // Resolve latest seq per fact_id strictly within `scope`.
        let mut latest: BTreeMap<&str, &FactRevision> = BTreeMap::new();
        for rev in revs {
            if rev.event.scope != scope {
                continue;
            }
            if rev.event.valid_from <= valid_at && valid_at < rev.event.valid_to {
                let fid = rev.event.fact_id.as_str();
                match latest.get(fid) {
                    Some(cur) if (rev.seq, rev.record_index) < (cur.seq, cur.record_index) => {}
                    _ => {
                        latest.insert(fid, rev);
                    }
                }
            }
        }

        let mut doc_count = 0usize;
        let mut total_tokens = 0usize;
        let mut term_df: BTreeMap<String, usize> = BTreeMap::new();

        for rev in latest.into_values() {
            if rev.event.op != OpKind::Assert || rev.event.permission_epoch < live_scope_epoch {
                continue;
            }
            doc_count += 1;
            let tokens = tokenize_event(&rev.event);
            total_tokens += tokens.len();

            let mut seen_in_doc: BTreeSet<String> = BTreeSet::new();
            for tok in tokens {
                seen_in_doc.insert(tok);
            }
            for tok in seen_in_doc {
                *term_df.entry(tok).or_insert(0) += 1;
            }
        }

        let avg_doc_len = if doc_count == 0 {
            0.0
        } else {
            total_tokens as f64 / doc_count as f64
        };

        let stats = ScopedIntervalStats {
            scope: scope.to_string(),
            interval: [prev_boundary, next_boundary],
            doc_count,
            avg_doc_len,
            term_df,
        };
        self.entries.insert(cache_key, stats.clone());
        stats
    }
}

fn tokenize_event(event: &FactEvent) -> Vec<String> {
    let mut out = Vec::new();
    for field in [
        event.entity.as_str(),
        event.attribute.as_str(),
        event.value.as_str(),
        event.unit.as_str(),
        event.exception.as_str(),
    ] {
        for tok in field
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| !s.is_empty())
        {
            out.push(tok.to_ascii_lowercase());
        }
    }
    out
}

/// Break-even policy for constructing an adaptive `BinaryFuse8Filter`:
/// `(1 - pi) * (1 - f) * C_lookup > C_filter + C_build / Q`.
///
/// Returns `false` when `vocab_size < MIN_FILTER_VOCAB` or `query_budget_q == 0`.
pub fn should_build_binary_fuse8(vocab_size: usize, query_budget_q: usize) -> bool {
    if vocab_size < MIN_FILTER_VOCAB || query_budget_q == 0 {
        return false;
    }
    let pi = 0.10_f64;
    let f = 1.0_f64 / 256.0_f64;
    let c_lookup = (vocab_size as f64).log2().max(1.0);
    let c_filter = 1.0_f64;
    let c_build = 16.0_f64;

    let lhs = (1.0 - pi) * (1.0 - f) * c_lookup;
    let rhs = c_filter + c_build / (query_budget_q as f64);
    lhs > rhs
}

/// Deterministic 3-wise Binary Fuse 8-bit fingerprint filter.
///
/// Guarantees `0` false negatives for inserted keys and `< 1%` empirical FPR (~`1/256`).
#[derive(Clone, Debug)]
pub struct BinaryFuse8Filter {
    seed: u64,
    segment_length: usize,
    segment_length_mask: usize,
    segment_count_length: usize,
    fingerprints: Vec<u8>,
}

impl BinaryFuse8Filter {
    /// Builds a `BinaryFuse8Filter` over `keys` with deterministic SplitMix64 seed retries.
    pub fn build(keys: &[u64]) -> Result<Self, &'static str> {
        let mut unique_keys = keys.to_vec();
        unique_keys.sort_unstable();
        unique_keys.dedup();

        let n = unique_keys.len();
        if n == 0 {
            return Ok(Self {
                seed: 0,
                segment_length: 1,
                segment_length_mask: 0,
                segment_count_length: 0,
                fingerprints: Vec::new(),
            });
        }

        let arity = 3usize;
        let segment_length = calculate_segment_length(arity, n);
        let segment_length_mask = segment_length - 1;
        let size_factor = calculate_size_factor(arity, n);
        let capacity = if n <= 1 {
            0
        } else {
            (size_factor * n as f64).round() as usize
        };
        let init_segment_count = capacity.div_ceil(segment_length).max(arity);
        let mut array_length = init_segment_count * segment_length;
        let mut segment_count = array_length.div_ceil(segment_length);
        if segment_count < arity {
            segment_count = arity;
        }
        array_length = segment_count * segment_length;
        let segment_count_length = (segment_count - (arity - 1)) * segment_length;

        let max_attempts = 100u64;
        let mut seed_state = 0x9E37_79B9_7F4A_7C15_u64;

        let mut t2count = vec![0u8; array_length];
        let mut t2hash = vec![0u64; array_length];
        let mut alone = Vec::with_capacity(array_length);
        let mut reverse_order = vec![0u64; n];
        let mut reverse_h = vec![0u8; n];

        for attempt in 0..max_attempts {
            seed_state = splitmix64(seed_state.wrapping_add(attempt.wrapping_add(1)));
            let seed = seed_state;

            t2count.fill(0);
            t2hash.fill(0);
            alone.clear();

            for &key in &unique_keys {
                let hash = mix64(key.wrapping_add(seed));
                let (h0, h1, h2) =
                    hash_indices(hash, segment_length, segment_length_mask, segment_count_length);
                t2count[h0] = t2count[h0].saturating_add(1);
                t2count[h1] = t2count[h1].saturating_add(1);
                t2count[h2] = t2count[h2].saturating_add(1);
                t2hash[h0] ^= hash;
                t2hash[h1] ^= hash;
                t2hash[h2] ^= hash;
            }

            // Detect byte count overflow on extraordinarily hot slots.
            let mut overflowed = false;
            for &c in &t2count {
                if c == 0 {
                    continue;
                }
                if c >= 250 {
                    overflowed = true;
                    break;
                }
            }
            if overflowed {
                continue;
            }

            for (i, &cnt) in t2count.iter().enumerate().take(array_length) {
                if cnt == 1 {
                    alone.push(i);
                }
            }

            let mut stack_size = 0usize;
            while let Some(i) = alone.pop() {
                if t2count[i] != 1 {
                    continue;
                }
                let hash = t2hash[i];
                let (h0, h1, h2) =
                    hash_indices(hash, segment_length, segment_length_mask, segment_count_length);
                let found = if i == h0 {
                    0u8
                } else if i == h1 {
                    1u8
                } else {
                    2u8
                };

                reverse_order[stack_size] = hash;
                reverse_h[stack_size] = found;
                stack_size += 1;

                t2count[h0] -= 1;
                t2hash[h0] ^= hash;
                if t2count[h0] == 1 {
                    alone.push(h0);
                }

                t2count[h1] -= 1;
                t2hash[h1] ^= hash;
                if t2count[h1] == 1 {
                    alone.push(h1);
                }

                t2count[h2] -= 1;
                t2hash[h2] ^= hash;
                if t2count[h2] == 1 {
                    alone.push(h2);
                }
            }

            if stack_size == n {
                let mut fingerprints = vec![0u8; array_length];
                for idx in (0..n).rev() {
                    let hash = reverse_order[idx];
                    let found = reverse_h[idx];
                    let fp = fingerprint(hash);
                    let (h0, h1, h2) = hash_indices(
                        hash,
                        segment_length,
                        segment_length_mask,
                        segment_count_length,
                    );
                    let target = match found {
                        0 => {
                            fingerprints[h0] = fp ^ fingerprints[h1] ^ fingerprints[h2];
                            h0
                        }
                        1 => {
                            fingerprints[h1] = fp ^ fingerprints[h0] ^ fingerprints[h2];
                            h1
                        }
                        _ => {
                            fingerprints[h2] = fp ^ fingerprints[h0] ^ fingerprints[h1];
                            h2
                        }
                    };
                    let _ = target;
                }

                return Ok(Self {
                    seed,
                    segment_length,
                    segment_length_mask,
                    segment_count_length,
                    fingerprints,
                });
            }
        }

        Err("failed to construct BinaryFuse8Filter within deterministic seed retry budget")
    }

    /// Returns `true` if `key` may be in the set (0 false negatives guaranteed).
    #[inline]
    pub fn may_contain(&self, key: u64) -> bool {
        if self.fingerprints.is_empty() {
            return false;
        }
        let hash = mix64(key.wrapping_add(self.seed));
        let (h0, h1, h2) = hash_indices(
            hash,
            self.segment_length,
            self.segment_length_mask,
            self.segment_count_length,
        );
        let fp = fingerprint(hash);
        fp == (self.fingerprints[h0] ^ self.fingerprints[h1] ^ self.fingerprints[h2])
    }

    /// Returns the number of 8-bit fingerprint slots stored in the filter.
    #[inline]
    pub fn fingerprint_len(&self) -> usize {
        self.fingerprints.len()
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn mix64(mut key: u64) -> u64 {
    key = key.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    key ^= key >> 32;
    key = key.wrapping_mul(0x94D0_49BB_1331_11EB);
    key ^= key >> 32;
    key
}

#[inline]
fn fingerprint(hash: u64) -> u8 {
    (hash ^ (hash >> 32)) as u8
}

#[inline]
fn hash_indices(
    hash: u64,
    segment_length: usize,
    segment_length_mask: usize,
    segment_count_length: usize,
) -> (usize, usize, usize) {
    let hi = ((hash as u128 * segment_count_length as u128) >> 64) as usize;
    let h0 = hi;
    let h1 = (h0 + segment_length) ^ (((hash >> 18) as usize) & segment_length_mask);
    let h2 = (h0 + 2 * segment_length) ^ ((hash as usize) & segment_length_mask);
    (h0, h1, h2)
}

fn calculate_segment_length(arity: usize, size: usize) -> usize {
    if size == 0 {
        return 4;
    }
    let power = if arity == 3 {
        let v = (size as f64).ln() / 3.33_f64.ln() + 2.25;
        v.floor().max(1.0) as u32
    } else {
        let v = (size as f64).ln() / 2.91_f64.ln() - 0.5;
        v.floor().max(1.0) as u32
    };
    1usize << power.min(18)
}

fn calculate_size_factor(arity: usize, size: usize) -> f64 {
    if arity == 3 {
        let base = 0.875 + 0.25 * (1_000_000_f64).ln() / (size.max(2) as f64).ln();
        base.max(1.125)
    } else {
        let base = 0.77 + 0.305 * (600_000_f64).ln() / (size.max(2) as f64).ln();
        base.max(1.075)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn make_rev(
        seq: u64,
        record_index: usize,
        scope: &str,
        fact_id: &str,
        op: OpKind,
        permission_epoch: u64,
        valid_from: i64,
        valid_to: i64,
    ) -> FactRevision {
        let event = FactEvent {
            fact_id: fact_id.to_string(),
            op,
            entity: format!("ent_{fact_id}"),
            attribute: "attr".to_string(),
            value: format!("val_{fact_id}"),
            scope: scope.to_string(),
            permission_epoch,
            valid_from,
            valid_to,
            ..FactEvent::default()
        };

        FactRevision {
            seq,
            record_index,
            event,
            raw_digest: format!("raw_{scope}_{fact_id}_{seq}"),
            canonical_fact_digest: format!("canon_{scope}_{fact_id}_{seq}"),
            scoped_bundle_digest: format!("rev_{scope}_{fact_id}_{seq}"),
        }
    }

    #[test]
    fn cross_scope_withhold_base_transitive_fixed_point() {
        let base = make_rev(1, 0, "public", "base_fact", OpKind::Assert, 5, 0, 100);
        let mut unauth_exc = make_rev(2, 1, "secret", "exc_fact", OpKind::Assert, 5, 0, 100);
        unauth_exc.event.mandatory_exception_of_fact = "base_fact".to_string();

        // Dependent fact referencing base_fact by digest.
        let mut dep_fact = make_rev(3, 2, "public", "dep_fact", OpKind::Assert, 5, 0, 100);
        dep_fact.event.depends_on_revs.push(base.scoped_bundle_digest.clone());

        // Second-hop dependent referencing dep_fact by fact_id.
        let mut dep2_fact = make_rev(4, 3, "public", "dep2_fact", OpKind::Assert, 5, 0, 100);
        dep2_fact.event.depends_on_revs.push("dep_fact".to_string());

        // Mandatory exception targeting dep_fact.
        let mut exc_of_dep = make_rev(5, 4, "public", "exc_of_dep", OpKind::Assert, 5, 0, 100);
        exc_of_dep.event.mandatory_exception_of_fact = "dep_fact".to_string();

        // Unrelated authorized fact must survive.
        let unrelated = make_rev(6, 5, "public", "unrelated", OpKind::Assert, 5, 0, 100);

        let all = vec![base, unauth_exc, dep_fact, dep2_fact, exc_of_dep, unrelated];
        let visible = filter_cross_scope_visible_revisions(&all, &["public"], 50, 5);
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].event.fact_id, "unrelated");
    }

    #[test]
    fn cross_scope_withhold_base_stale_epoch_and_retract() {
        let base = make_rev(1, 0, "tenant_a", "f_base", OpKind::Assert, 10, 0, 100);
        let mut stale_exc = make_rev(2, 1, "tenant_a", "f_exc", OpKind::Assert, 9, 0, 100);
        stale_exc.event.mandatory_exception_of_fact = "f_base".to_string();

        let retracted_v1 = make_rev(3, 2, "tenant_a", "f_ret", OpKind::Assert, 10, 0, 100);
        let retracted_v2 = make_rev(4, 3, "tenant_a", "f_ret", OpKind::Retract, 10, 0, 100);

        let keep = make_rev(5, 4, "tenant_a", "f_keep", OpKind::Assert, 10, 0, 100);

        let visible = filter_cross_scope_visible_revisions(
            &[base, stale_exc, retracted_v1, retracted_v2, keep],
            &["tenant_a"],
            50,
            10,
        );
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].event.fact_id, "f_keep");
    }

    #[test]
    fn snapshot_stats_cache_zero_cross_tenant_leakage() {
        let mut a1 = make_rev(1, 0, "tenant_a", "a1", OpKind::Assert, 2, 10, 50);
        a1.event.value = "alpha beta".to_string();
        let mut a2 = make_rev(2, 1, "tenant_a", "a2", OpKind::Assert, 2, 20, 80);
        a2.event.value = "beta gamma".to_string();

        let mut cache_clean = SnapshotStatsCache::new();
        let stats_clean = cache_clean.compute_for_scope(&[a1.clone(), a2.clone()], "tenant_a", 25, 2);
        assert_eq!(stats_clean.interval, [20, 50]);
        assert_eq!(stats_clean.doc_count, 2);
        assert_eq!(cache_clean.cache_entries(), 1);

        // Cache hit inside same transition-free interval [20, 50).
        let stats_hit = cache_clean.compute_for_scope(&[a1.clone(), a2.clone()], "tenant_a", 49, 2);
        assert_eq!(stats_hit, stats_clean);
        assert_eq!(cache_clean.cache_entries(), 1);

        // Inject out-of-scope tenant_b revisions with interior endpoints and shared terms.
        let mut b1 = make_rev(3, 2, "tenant_b", "b1", OpKind::Assert, 2, 22, 30);
        b1.event.value = "beta secret_token".to_string();
        let mut b2 = make_rev(4, 3, "tenant_b", "b2", OpKind::Assert, 2, 24, 28);
        b2.event.value = "alpha beta gamma".to_string();

        let mut cache_mixed = SnapshotStatsCache::new();
        let stats_mixed = cache_mixed.compute_for_scope(&[a1, a2, b1, b2], "tenant_a", 25, 2);

        assert_eq!(stats_mixed.interval, stats_clean.interval);
        assert_eq!(stats_mixed.doc_count, stats_clean.doc_count);
        assert_eq!(stats_mixed.avg_doc_len, stats_clean.avg_doc_len);
        assert_eq!(stats_mixed.term_df, stats_clean.term_df);
        assert!(!stats_mixed.term_df.contains_key("secret_token"));
    }

    #[test]
    fn binary_fuse8_breakeven_policy() {
        assert!(!should_build_binary_fuse8(1_000, 100));
        assert!(!should_build_binary_fuse8(MIN_FILTER_VOCAB - 1, 1_000));
        assert!(!should_build_binary_fuse8(10_000, 0));
        assert!(!should_build_binary_fuse8(10_000, 1));
        assert!(should_build_binary_fuse8(MIN_FILTER_VOCAB, 100));
        assert!(should_build_binary_fuse8(10_000, 100));
        assert!(should_build_binary_fuse8(100_000, 100));
    }

    #[test]
    fn binary_fuse8_zero_fn_and_low_fpr_10k_and_empty() {
        let empty = BinaryFuse8Filter::build(&[]).expect("empty filter");
        assert_eq!(empty.fingerprint_len(), 0);
        assert!(!empty.may_contain(42));

        let n = 10_000usize;
        let keys: Vec<u64> = (0..n as u64).map(|i| splitmix64(i + 1)).collect();
        let filter = BinaryFuse8Filter::build(&keys).expect("10k filter build");
        assert!(filter.fingerprint_len() >= n);

        // 0 false negatives.
        for &k in &keys {
            assert!(filter.may_contain(k), "false negative for key {k}");
        }

        // Empirical FPR strictly < 1% over 50k disjoint probes.
        let probes = 50_000usize;
        let mut false_positives = 0usize;
        for i in 0..probes as u64 {
            let probe = splitmix64(10_000_000 + i);
            if filter.may_contain(probe) {
                false_positives += 1;
            }
        }
        let fpr = false_positives as f64 / probes as f64;
        assert!(
            fpr < 0.01,
            "empirical FPR {fpr:.5} exceeded 1% ({false_positives}/{probes})"
        );
    }
}
