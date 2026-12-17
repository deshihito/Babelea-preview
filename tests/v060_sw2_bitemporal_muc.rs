//! Integration & adversarial test suite for Phase 20 SW2 (#156):
//! Bi-Temporal Epoch CSR (`TAG_BITEMPORAL_EPOCH = 22`), Q16.16 fixed-point survival
//! inertia decay, and Babelea Sigma `unsat_engine` / `muc_trace` non-destructive
//! auto-invalidation.

use babelea::code::bitemporal_muc::{
    compute_inertia_mu_q16, compute_survival_omega_q16, decode_bitemporal_epoch_section,
    effective_half_life_q16, encode_bitemporal_epoch_section, epoch_var_key,
    evaluate_decayed_omega_q16, pow2_neg_q16, ActiveEpochFilter, BiTemporalCodecError,
    BiTemporalEpochTable, BiTemporalError, BiTemporalWindow, DecayConfig, EpochFactInput,
    InvalidationReceipt, OperationalCues, SurvivalSignals, TrustTier, VictimSelectionPolicy,
    BITEMPORAL_MAGIC, BITEMPORAL_WIRE_VERSION, EPOCH_ACTIVE, Q16_ONE, TAG_BITEMPORAL_EPOCH,
};
use babelea::code::constraint_atoms::{ConstraintOp, UnitDimension};
use babelea::code::unsat_engine::DifferenceConstraint;
use babelea::ingest::media_deflate::crc32;

fn resign_crc32(buf: &mut [u8]) {
    let payload_end = buf.len() - 4;
    let c = crc32(&buf[..payload_end]);
    buf[payload_end..].copy_from_slice(&c.to_le_bytes());
}

#[test]
fn multi_epoch_spec_mutation_numeric_update_and_refactor_timetravel() {
    let mut table = BiTemporalEpochTable::new();

    let subj_rpc = 0x1111_2222;
    let prop_timeout = 1u16;
    let prop_batch_limit = 2u16;

    let subj_symbol = 0x3333_4444;
    let prop_signature_hash = 10u16;
    let prop_async_enabled = 11u16;

    let subj_bystander = 0x7777_8888;
    let prop_port = 99u16;

    // Epoch 1: Initial architecture spec + bystander fact
    let e1_outcomes = table
        .ingest_epoch_batch(
            1,
            &[
                EpochFactInput::new(100)
                    .with_trust_tier(TrustTier::L2)
                    .with_cues(OperationalCues::CONSTRAINT)
                    .with_numeric_eq(subj_rpc, prop_timeout, UnitDimension::DurationSec, 30.0),
                EpochFactInput::new(101)
                    .with_trust_tier(TrustTier::L2)
                    .with_cues(OperationalCues::CONSTRAINT)
                    .with_numeric_range(
                        subj_rpc,
                        prop_batch_limit,
                        ConstraintOp::Le,
                        UnitDimension::Dimensionless,
                        f32::NEG_INFINITY,
                        64.0,
                    ),
                EpochFactInput::new(102)
                    .with_trust_tier(TrustTier::L1)
                    .with_key_value(subj_symbol, prop_signature_hash, 0xAAAA_0001),
                EpochFactInput::new(103)
                    .with_trust_tier(TrustTier::L1)
                    .with_cues(OperationalCues::PREFERENCE)
                    .with_polarity(subj_symbol, prop_async_enabled, false),
                EpochFactInput::new(104)
                    .with_trust_tier(TrustTier::L3)
                    .with_cues(OperationalCues::CONSTRAINT)
                    .with_numeric_eq(
                        subj_bystander,
                        prop_port,
                        UnitDimension::Dimensionless,
                        8080.0,
                    ),
            ],
        )
        .unwrap();
    assert!(e1_outcomes.iter().all(|o| o.receipts.is_empty()));
    assert!(table.verify_active_satisfiability_at(1).is_sat());

    // Epoch 3: Compatible refinement (`batch_limit >= 16`, compatible with `<= 64`)
    // and identical KV corroboration (`0xAAAA_0001`) -> zero invalidations!
    let e3_outcomes = table
        .ingest_epoch_batch(
            3,
            &[
                EpochFactInput::new(200)
                    .with_trust_tier(TrustTier::L2)
                    .with_cues(OperationalCues::CONSTRAINT)
                    .with_numeric_range(
                        subj_rpc,
                        prop_batch_limit,
                        ConstraintOp::Ge,
                        UnitDimension::Dimensionless,
                        16.0,
                        f32::INFINITY,
                    ),
                EpochFactInput::new(201)
                    .with_trust_tier(TrustTier::L2)
                    .with_key_value(subj_symbol, prop_signature_hash, 0xAAAA_0001),
            ],
        )
        .unwrap();
    assert!(e3_outcomes.iter().all(|o| o.receipts.is_empty()));
    assert_eq!(
        table.active_dense_ids_at(3),
        vec![100, 101, 102, 103, 104, 200, 201]
    );

    // Epoch 5: Numeric spec update (`timeout == 12s` supersedes #100; `batch_limit == 128`
    // supersedes #101 `<= 64` while keeping #200 `>= 16`!)
    let out_timeout = table
        .ingest_fact(
            5,
            EpochFactInput::new(300)
                .with_trust_tier(TrustTier::L2)
                .with_cues(OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE)
                .with_numeric_eq(subj_rpc, prop_timeout, UnitDimension::DurationSec, 12.0),
        )
        .unwrap();
    assert_eq!(
        out_timeout.receipts,
        vec![InvalidationReceipt {
            victim_id: 100,
            killer_id: 300,
            epoch: 5,
            muc_fact_ids: vec![100, 300],
        }]
    );

    let out_batch = table
        .ingest_fact(
            5,
            EpochFactInput::new(301)
                .with_trust_tier(TrustTier::L2)
                .with_cues(OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE)
                .with_numeric_eq(
                    subj_rpc,
                    prop_batch_limit,
                    UnitDimension::Dimensionless,
                    128.0,
                ),
        )
        .unwrap();
    assert_eq!(
        out_batch.receipts,
        vec![InvalidationReceipt {
            victim_id: 101,
            killer_id: 301,
            epoch: 5,
            muc_fact_ids: vec![101, 301],
        }]
    );

    // Epoch 8: Code refactor changes signature hash (differing ONLY in upper 16 bits:
    // `0xBBBB_0001` vs `0xAAAA_0001`, superseding BOTH #102 and #201!) and flips polarity
    // (`async_enabled == true`, superseding #103).
    let out_sig = table
        .ingest_fact(
            8,
            EpochFactInput::new(400)
                .with_trust_tier(TrustTier::L2)
                .with_cues(OperationalCues::CORRECTION)
                .with_key_value(subj_symbol, prop_signature_hash, 0xBBBB_0001),
        )
        .unwrap();
    assert_eq!(out_sig.receipts.len(), 2);
    assert_eq!(out_sig.receipts[0].victim_id, 102);
    assert_eq!(out_sig.receipts[0].killer_id, 400);
    assert_eq!(out_sig.receipts[1].victim_id, 201);
    assert_eq!(out_sig.receipts[1].killer_id, 400);

    let out_pol = table
        .ingest_fact(
            8,
            EpochFactInput::new(401)
                .with_trust_tier(TrustTier::L2)
                .with_cues(OperationalCues::STATE_OVERRIDE)
                .with_polarity(subj_symbol, prop_async_enabled, true),
        )
        .unwrap();
    assert_eq!(
        out_pol.receipts,
        vec![InvalidationReceipt {
            victim_id: 103,
            killer_id: 401,
            epoch: 8,
            muc_fact_ids: vec![103, 401],
        }]
    );

    // Epoch 11: Second timeout update (`timeout == 5s`, superseding #300 -> chain 100 -> 300 -> 500)
    let out_timeout2 = table
        .ingest_fact(
            11,
            EpochFactInput::new(500)
                .with_trust_tier(TrustTier::L3)
                .with_cues(OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE)
                .with_numeric_eq(subj_rpc, prop_timeout, UnitDimension::DurationSec, 5.0),
        )
        .unwrap();
    assert_eq!(out_timeout2.receipts[0].victim_id, 300);
    assert_eq!(table.supersession_chain(100), vec![100, 300, 500]);

    // Zero physical deletions: all 12 historical + current facts remain stored!
    assert_eq!(table.len(), 12);
    assert_eq!(table.row(104).unwrap().invalid_at, EPOCH_ACTIVE);

    // Audit exact time-travel snapshots across both Table and CSR representations!
    let csr = table.build_csr();
    assert_eq!(csr.facts_activated_at_epoch(1), &[100, 101, 102, 103, 104]);
    assert_eq!(csr.facts_invalidated_at_epoch(5), &[100, 101]);
    assert_eq!(csr.facts_invalidated_at_epoch(8), &[102, 103, 201]);
    assert_eq!(csr.facts_invalidated_at_epoch(11), &[300]);

    let expected_snapshots: &[(u32, &[u32])] = &[
        (0, &[]),
        (1, &[100, 101, 102, 103, 104]),
        (2, &[100, 101, 102, 103, 104]),
        (3, &[100, 101, 102, 103, 104, 200, 201]),
        (4, &[100, 101, 102, 103, 104, 200, 201]),
        (5, &[102, 103, 104, 200, 201, 300, 301]),
        (7, &[102, 103, 104, 200, 201, 300, 301]),
        (8, &[104, 200, 300, 301, 400, 401]),
        (10, &[104, 200, 300, 301, 400, 401]),
        (11, &[104, 200, 301, 400, 401, 500]),
        (50, &[104, 200, 301, 400, 401, 500]),
    ];

    for &(epoch, expected) in expected_snapshots {
        assert_eq!(
            table.active_dense_ids_at(epoch),
            expected,
            "table snapshot mismatch at epoch {epoch}"
        );
        assert_eq!(
            csr.active_dense_ids_at(epoch),
            expected,
            "CSR snapshot mismatch at epoch {epoch}"
        );
        assert!(
            table.verify_active_satisfiability_at(epoch).is_sat(),
            "active facts at epoch {epoch} must be formally SAT"
        );
    }

    // 2D bi-temporal audit: at valid_epoch=6, if we only knew history up to ingested_epoch=4,
    // fact #100 was not yet known to be invalidated (invalidated at e=5), whereas by
    // observed_ingested_epoch=5 it is known invalidated!
    assert!(table.is_bitemporally_visible_at(100, 4, 4));
    assert!(table.is_bitemporally_visible_at(100, 6, 4));
    assert!(!table.is_bitemporally_visible_at(100, 6, 5));
    assert!(table.is_bitemporally_visible_at(100, 4, 11));
}

#[test]
fn sigma_difference_constraint_3way_muc_preserves_innocent_premises() {
    let v_a = epoch_var_key(0x1001, 1);
    let v_b = epoch_var_key(0x1002, 1);
    let v_c = epoch_var_key(0x1003, 1);
    let v_d = epoch_var_key(0x1004, 1);

    // Policy 1: OlderEpochFirst (default)
    let mut table = BiTemporalEpochTable::new();
    // Epoch 1: x_A - x_B <= -10 (dense_id = 11, L3) and innocent connected edge x_D - x_A <= 5 (dense_id = 12)
    table
        .ingest_fact(
            1,
            EpochFactInput::new(11)
                .with_trust_tier(TrustTier::L3)
                .with_diff(DifferenceConstraint::unbounded(11, v_a, v_b, -10.0)),
        )
        .unwrap();
    table
        .ingest_fact(
            1,
            EpochFactInput::new(12)
                .with_trust_tier(TrustTier::L0)
                .with_diff(DifferenceConstraint::unbounded(12, v_d, v_a, 5.0)),
        )
        .unwrap();
    // Epoch 2: x_B - x_C <= -10 (dense_id = 22, L0)
    table
        .ingest_fact(
            2,
            EpochFactInput::new(22)
                .with_trust_tier(TrustTier::L0)
                .with_diff(DifferenceConstraint::unbounded(22, v_b, v_c, -10.0)),
        )
        .unwrap();

    // Epoch 4: x_C - x_A <= 15 (dense_id = 33, L2) -> completes negative cycle (-10 - 10 + 15 = -5 < 0)!
    // True 1-minimal MUC is [11, 22, 33] (12 is connected to v_A, yet NOT part of the negative cycle!).
    let outcome = table
        .ingest_fact(
            4,
            EpochFactInput::new(33)
                .with_trust_tier(TrustTier::L2)
                .with_diff(DifferenceConstraint::unbounded(33, v_c, v_a, 15.0)),
        )
        .unwrap();

    // Exactly ONE victim (#11, oldest epoch=1) is invalidated to break the 3-edge MUC!
    assert_eq!(outcome.receipts.len(), 1);
    assert_eq!(
        outcome.receipts[0],
        InvalidationReceipt {
            victim_id: 11,
            killer_id: 33,
            epoch: 4,
            muc_fact_ids: vec![11, 22, 33],
        }
    );
    assert_eq!(
        outcome.receipts[0].format_muc_trace(),
        "[UNSAT #s11 vs #s22 vs #s33]"
    );
    assert_eq!(table.active_dense_ids_at(4), vec![12, 22, 33]);
    assert!(table.verify_active_satisfiability_at(4).is_sat());

    // Policy 2: LowerTrustFirst -> picks #22 (TrustTier::L0 at epoch 2) instead of #11 (TrustTier::L3 at epoch 1)!
    let mut trust_table = BiTemporalEpochTable::with_config(
        DecayConfig::default(),
        VictimSelectionPolicy::LowerTrustFirst,
    )
    .unwrap();
    trust_table
        .ingest_fact(
            1,
            EpochFactInput::new(11)
                .with_trust_tier(TrustTier::L3)
                .with_diff(DifferenceConstraint::unbounded(11, v_a, v_b, -10.0)),
        )
        .unwrap();
    trust_table
        .ingest_fact(
            2,
            EpochFactInput::new(22)
                .with_trust_tier(TrustTier::L0)
                .with_diff(DifferenceConstraint::unbounded(22, v_b, v_c, -10.0)),
        )
        .unwrap();
    let trust_out = trust_table
        .ingest_fact(
            4,
            EpochFactInput::new(33)
                .with_trust_tier(TrustTier::L2)
                .with_diff(DifferenceConstraint::unbounded(33, v_c, v_a, 15.0)),
        )
        .unwrap();
    assert_eq!(trust_out.receipts.len(), 1);
    assert_eq!(trust_out.receipts[0].victim_id, 22);
    assert_eq!(trust_out.receipts[0].killer_id, 33);
    assert_eq!(trust_table.active_dense_ids_at(4), vec![11, 33]);
    assert!(trust_table.verify_active_satisfiability_at(4).is_sat());

    // Policy 3: StrictBiba -> incoming L0 assertion attempting to contradict active L3 invariant is rejected!
    let mut biba_table = BiTemporalEpochTable::with_config(
        DecayConfig::default(),
        VictimSelectionPolicy::StrictBiba,
    )
    .unwrap();
    biba_table
        .ingest_fact(
            1,
            EpochFactInput::new(1)
                .with_trust_tier(TrustTier::L3)
                .with_polarity(0x9999, 1, true),
        )
        .unwrap();
    let biba_out = biba_table
        .ingest_fact(
            2,
            EpochFactInput::new(2)
                .with_trust_tier(TrustTier::L0)
                .with_polarity(0x9999, 1, false),
        )
        .unwrap();
    assert_eq!(biba_out.receipts.len(), 1);
    assert_eq!(biba_out.receipts[0].victim_id, 2);
    assert_eq!(biba_out.receipts[0].killer_id, 1);
    assert_eq!(biba_table.active_dense_ids_at(2), vec![1]);
}

#[test]
fn tie_breaking_self_unsat_and_large_neighborhood_beyond_256_atoms() {
    let mut table = BiTemporalEpochTable::new();

    // Populate 300 independent active facts (> MAX_NEIGHBORHOOD_ATOMS = 256) so neighborhood
    // pruning and component-wise SAT verification are exercised above the 256-atom micro-solver window.
    for i in 0..300u32 {
        table
            .ingest_fact(
                1,
                EpochFactInput::new(1_000 + i).with_numeric_eq(
                    0x20000 + i,
                    1,
                    UnitDimension::Dimensionless,
                    i as f32,
                ),
            )
            .unwrap();
    }
    assert_eq!(table.len(), 300);
    assert!(table.verify_active_satisfiability_at(1).is_sat());

    // Add two same-epoch, same-trust facts forming a 3-way point squeeze when combined with a 3rd fact:
    // #50 (`x <= 10`, epoch 2, L1) and #40 (`x >= 10`, epoch 2, L1) -> SAT (`x == 10`).
    let squeeze_subj = 0xDEAD_BEEF;
    table
        .ingest_fact(
            2,
            EpochFactInput::new(50)
                .with_trust_tier(TrustTier::L1)
                .with_numeric_range(
                    squeeze_subj,
                    1,
                    ConstraintOp::Le,
                    UnitDimension::Dimensionless,
                    f32::NEG_INFINITY,
                    10.0,
                ),
        )
        .unwrap();
    table
        .ingest_fact(
            2,
            EpochFactInput::new(40)
                .with_trust_tier(TrustTier::L1)
                .with_numeric_range(
                    squeeze_subj,
                    1,
                    ConstraintOp::Ge,
                    UnitDimension::Dimensionless,
                    10.0,
                    f32::INFINITY,
                ),
        )
        .unwrap();
    assert!(table.verify_active_satisfiability_at(2).is_sat());

    // Epoch 3: #60 asserts `x != 10` -> 3-atom MUC [40, 50, 60]. Both 40 and 50 share epoch=2 and L1,
    // so lowest dense_id (#40) MUST be picked deterministically!
    let squeeze_out = table
        .ingest_fact(
            3,
            EpochFactInput::new(60)
                .with_trust_tier(TrustTier::L1)
                .with_numeric_range(
                    squeeze_subj,
                    1,
                    ConstraintOp::Ne,
                    UnitDimension::Dimensionless,
                    10.0,
                    10.0,
                ),
        )
        .unwrap();
    assert_eq!(squeeze_out.receipts.len(), 1);
    assert_eq!(squeeze_out.receipts[0].muc_fact_ids, vec![40, 50, 60]);
    assert_eq!(squeeze_out.receipts[0].victim_id, 40);
    assert!(table.is_active_at(50, 3));
    assert!(!table.is_active_at(40, 3));
    assert!(table.verify_active_satisfiability_at(3).is_sat());

    // Self-contradictory incoming fact (`x >= 20` and `x <= 5` on the same dense_id #77)
    // is auto-invalidated immediately (`[3, 3)`) without poisoning active facts!
    let self_unsat = table
        .ingest_fact(
            3,
            EpochFactInput::new(77)
                .with_numeric_range(
                    squeeze_subj,
                    2,
                    ConstraintOp::Ge,
                    UnitDimension::Dimensionless,
                    20.0,
                    f32::INFINITY,
                )
                .with_numeric_range(
                    squeeze_subj,
                    2,
                    ConstraintOp::Le,
                    UnitDimension::Dimensionless,
                    f32::NEG_INFINITY,
                    5.0,
                ),
        )
        .unwrap();
    assert_eq!(self_unsat.receipts.len(), 1);
    assert_eq!(self_unsat.receipts[0].victim_id, 77);
    assert_eq!(self_unsat.receipts[0].muc_fact_ids, vec![77]);
    assert!(!table.is_active_at(77, 3));
    assert!(table.verify_active_satisfiability_at(3).is_sat());
}

#[test]
fn q16_fixed_point_survival_ordering_boundedness_and_bit_exact_golden_vectors() {
    let cfg = DecayConfig::default(); // base_half_life_epochs = 16, eta_q16 = 32_768

    let sig_cold =
        SurvivalSignals::from_token_counts(2, 20, OperationalCues::NONE, TrustTier::ColdArchive);
    let sig_l0 =
        SurvivalSignals::from_token_counts(6, 20, OperationalCues::PREFERENCE, TrustTier::L0);
    let sig_l2 = SurvivalSignals::from_token_counts(
        14,
        20,
        OperationalCues::CONSTRAINT | OperationalCues::CORRECTION,
        TrustTier::L2,
    );
    let sig_l3 = SurvivalSignals::from_token_counts(
        20,
        20,
        OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE,
        TrustTier::L3,
    );

    let o_cold = compute_survival_omega_q16(&sig_cold);
    let o_l0 = compute_survival_omega_q16(&sig_l0);
    let o_l2 = compute_survival_omega_q16(&sig_l2);
    let o_l3 = compute_survival_omega_q16(&sig_l3);

    // Strict static score ordering and [0, 65536] boundedness
    assert!(o_cold < o_l0 && o_l0 < o_l2 && o_l2 < o_l3);
    assert!(o_l3 <= Q16_ONE);

    // Inertia mu ordering: higher Omega -> lower decay rate mu -> longer half-life
    let mu_cold = compute_inertia_mu_q16(o_cold, cfg.eta_q16);
    let mu_l0 = compute_inertia_mu_q16(o_l0, cfg.eta_q16);
    let mu_l2 = compute_inertia_mu_q16(o_l2, cfg.eta_q16);
    let mu_l3 = compute_inertia_mu_q16(o_l3, cfg.eta_q16);
    assert!(mu_cold > mu_l0 && mu_l0 > mu_l2 && mu_l2 > mu_l3);
    assert!(mu_l3 > 0);

    // Half-life extension check (~1.5x-2.0x between high-scoring and low-scoring entries)
    let hl_cold = effective_half_life_q16(o_cold, cfg);
    let hl_l2 = effective_half_life_q16(o_l2, cfg);
    let hl_l3 = effective_half_life_q16(o_l3, cfg);
    let ratio_l2_vs_cold_q16 = (hl_l2 << 16) / hl_cold;
    let ratio_l3_vs_cold_q16 = (hl_l3 << 16) / hl_cold;
    assert!(
        (98_304..=131_072).contains(&ratio_l2_vs_cold_q16),
        "L2 vs ColdArchive half-life ratio should lie in [1.5x, 2.0x], got {ratio_l2_vs_cold_q16}/65536"
    );
    assert!(
        (98_304..=131_072).contains(&ratio_l3_vs_cold_q16),
        "L3 vs ColdArchive half-life ratio should lie in [1.5x, 2.0x], got {ratio_l3_vs_cold_q16}/65536"
    );

    // Cross-OS / WASM32 bit-exact golden regression vectors (pure integer arithmetic)
    assert_eq!(o_cold, 4_751);
    assert_eq!(o_l3, 65_536);
    assert_eq!(pow2_neg_q16(0), 65_536);
    assert_eq!(pow2_neg_q16(16_384), 55_109); // 2^(-0.25)
    assert_eq!(pow2_neg_q16(32_768), 46_341); // 2^(-0.50)
    assert_eq!(pow2_neg_q16(49_152), 38_968); // 2^(-0.75)
    assert_eq!(pow2_neg_q16(65_536), 32_768); // 2^(-1.00)
    assert_eq!(evaluate_decayed_omega_q16(65_536, 16, cfg), 46_341);
    assert_eq!(evaluate_decayed_omega_q16(65_536, 32, cfg), 32_768);

    // Table ranking & post-invalidation zeroing
    let mut table = BiTemporalEpochTable::new();
    table
        .ingest_fact(10, EpochFactInput::new(1).with_signals(sig_cold))
        .unwrap();
    table
        .ingest_fact(10, EpochFactInput::new(2).with_signals(sig_l3))
        .unwrap();

    let ranked = table.ranked_active_at(26);
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].0, 2); // High-inertia fact ranks first
    assert_eq!(ranked[1].0, 1);
    assert_eq!(table.effective_survival_q16(2, 9), 0); // before valid_from=10 -> 0
    assert_eq!(table.effective_survival_q16(2, 5_000), 0); // decays cleanly to 0 (no immortality)
}

#[test]
fn corrupt_binary_wire_fail_closed_rejection_and_ledger_error_guards() {
    // 1. Ledger input validation guards
    assert_eq!(
        DecayConfig::try_new(0, 10_000),
        Err(BiTemporalError::InvalidDecayConfig {
            base_half_life_epochs: 0,
            eta_q16: 10_000
        })
    );
    assert_eq!(
        DecayConfig::try_new(16, Q16_ONE),
        Err(BiTemporalError::InvalidDecayConfig {
            base_half_life_epochs: 16,
            eta_q16: Q16_ONE
        })
    );
    assert!(matches!(
        BiTemporalWindow::closed(9, 4),
        Err(BiTemporalError::InvertedValidityWindow {
            valid_from: 9,
            invalid_at: 4
        })
    ));

    let mut table = BiTemporalEpochTable::new();
    table
        .ingest_fact(
            2,
            EpochFactInput::new(10)
                .with_trust_tier(TrustTier::L3)
                .with_cues(OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE)
                .with_info_density_q16(Q16_ONE)
                .with_polarity(0xABCD, 1, true),
        )
        .unwrap();
    // Duplicate dense_id rejected
    assert_eq!(
        table.ingest_fact(2, EpochFactInput::new(10)),
        Err(BiTemporalError::DuplicateDenseId { dense_id: 10 })
    );
    // Non-monotonic epoch rejected
    assert_eq!(
        table.ingest_fact(1, EpochFactInput::new(11)),
        Err(BiTemporalError::NonMonotonicEpoch {
            latest_epoch: 2,
            attempted_epoch: 1
        })
    );
    // Reserved EPOCH_ACTIVE sentinel rejected
    assert_eq!(
        table.ingest_fact(EPOCH_ACTIVE, EpochFactInput::new(11)),
        Err(BiTemporalError::ReservedSentinelEpoch {
            epoch: EPOCH_ACTIVE
        })
    );

    // Trigger an MUC receipt at epoch 5 so the wire buffer contains rows + CSR receipts.
    table
        .ingest_fact(
            5,
            EpochFactInput::new(20)
                .with_trust_tier(TrustTier::L3)
                .with_polarity(0xABCD, 1, false),
        )
        .unwrap();

    let valid_wire = encode_bitemporal_epoch_section(&table);
    let roundtrip = decode_bitemporal_epoch_section(&valid_wire).unwrap();
    assert_eq!(roundtrip.rows(), table.rows());
    assert_eq!(roundtrip.receipts(), table.receipts());
    assert_eq!(roundtrip.row(10).unwrap().survival_omega_q16, Q16_ONE);

    // 2. Truncation at EVERY byte prefix 0..valid_wire.len() must fail closed without panicking
    for cut in 0..valid_wire.len() {
        assert!(
            decode_bitemporal_epoch_section(&valid_wire[..cut]).is_err(),
            "truncation at {cut} bytes unexpectedly succeeded"
        );
    }

    // 3. Single-byte bit-flip across EVERY byte position must fail closed without panicking
    for pos in 0..valid_wire.len() {
        let mut flipped = valid_wire.clone();
        flipped[pos] ^= 0x01;
        assert!(
            decode_bitemporal_epoch_section(&flipped).is_err(),
            "bit flip at byte {pos} unexpectedly succeeded"
        );
    }

    // 4. Bad magic, bad version, unknown flags, unexpected section tag
    let mut bad_magic = valid_wire.clone();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    resign_crc32(&mut bad_magic);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_magic),
        Err(BiTemporalCodecError::BadMagic(*b"NOPE"))
    );

    let mut bad_ver = valid_wire.clone();
    bad_ver[4..6].copy_from_slice(&(BITEMPORAL_WIRE_VERSION + 1).to_le_bytes());
    resign_crc32(&mut bad_ver);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_ver),
        Err(BiTemporalCodecError::UnsupportedVersion(
            BITEMPORAL_WIRE_VERSION + 1
        ))
    );

    let mut bad_flags = valid_wire.clone();
    bad_flags[6..8].copy_from_slice(&1u16.to_le_bytes());
    resign_crc32(&mut bad_flags);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_flags),
        Err(BiTemporalCodecError::UnknownHeaderFlags(1))
    );

    let mut bad_tag = valid_wire.clone();
    bad_tag[8..12].copy_from_slice(&(TAG_BITEMPORAL_EPOCH + 1).to_le_bytes());
    resign_crc32(&mut bad_tag);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_tag),
        Err(BiTemporalCodecError::UnexpectedTag(TAG_BITEMPORAL_EPOCH + 1))
    );

    // 5. Crafted CRC-valid semantic invariant violations:
    // 5a. valid_from > invalid_at on row 0 (offset 32: dense_id, +4 ingested, +8 valid_from, +12 invalid_at)
    let mut inverted = valid_wire.clone();
    inverted[32 + 8..32 + 12].copy_from_slice(&5u32.to_le_bytes()); // valid_from = 5
    inverted[32 + 12..32 + 16].copy_from_slice(&3u32.to_le_bytes()); // invalid_at = 3 (< 5!)
    resign_crc32(&mut inverted);
    assert_eq!(
        decode_bitemporal_epoch_section(&inverted),
        Err(BiTemporalCodecError::InvertedValidityWindow {
            dense_id: 10,
            valid_from: 5,
            invalid_at: 3,
        })
    );

    // 5b. survival_omega_q16 > 65536 (17-bit field set to 65537)
    let mut bad_omega = valid_wire.clone();
    bad_omega[32 + 20..32 + 24].copy_from_slice(&65_537u32.to_le_bytes());
    resign_crc32(&mut bad_omega);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_omega),
        Err(BiTemporalCodecError::OmegaOutOfRange {
            dense_id: 10,
            omega_q16: 65_537,
        })
    );

    // 5c. Active row (row 1 at offset 32 + 24 = 56) illegally carrying superseded_by != u32::MAX
    let mut active_with_sup = valid_wire.clone();
    active_with_sup[56 + 16..56 + 20].copy_from_slice(&99u32.to_le_bytes());
    resign_crc32(&mut active_with_sup);
    assert_eq!(
        decode_bitemporal_epoch_section(&active_with_sup),
        Err(BiTemporalCodecError::ActiveRowHasSuperseder {
            dense_id: 20,
            superseded_by: 99,
        })
    );

    // 5d. Duplicate dense_id across row 0 and row 1
    let mut dup_id = valid_wire.clone();
    dup_id[56..60].copy_from_slice(&10u32.to_le_bytes());
    resign_crc32(&mut dup_id);
    assert_eq!(
        decode_bitemporal_epoch_section(&dup_id),
        Err(BiTemporalCodecError::DuplicateDenseId { dense_id: 10 })
    );

    // 5e. Crafted OOM header attack (`num_rows = u32::MAX`) with valid CRC32 must fail closed cleanly
    let mut oom_bomb = Vec::new();
    oom_bomb.extend_from_slice(&BITEMPORAL_MAGIC);
    oom_bomb.extend_from_slice(&BITEMPORAL_WIRE_VERSION.to_le_bytes());
    oom_bomb.extend_from_slice(&0u16.to_le_bytes());
    oom_bomb.extend_from_slice(&TAG_BITEMPORAL_EPOCH.to_le_bytes());
    oom_bomb.extend_from_slice(&u32::MAX.to_le_bytes()); // num_rows = 4,294,967,295
    oom_bomb.extend_from_slice(&0u32.to_le_bytes());
    oom_bomb.extend_from_slice(&1u32.to_le_bytes());
    oom_bomb.extend_from_slice(&16u32.to_le_bytes());
    oom_bomb.extend_from_slice(&32_768u32.to_le_bytes());
    oom_bomb.extend_from_slice(&0u32.to_le_bytes()); // 1 CSR offset
    oom_bomb.extend_from_slice(&0u32.to_le_bytes()); // placeholder CRC
    resign_crc32(&mut oom_bomb);
    assert!(decode_bitemporal_epoch_section(&oom_bomb).is_err());

    // 5f. Trailing garbage byte with recomputed CRC32 must fail LengthMismatch
    let mut trailing = valid_wire.clone();
    let insert_pos = trailing.len() - 4;
    trailing.insert(insert_pos, 0xAA);
    resign_crc32(&mut trailing);
    assert!(matches!(
        decode_bitemporal_epoch_section(&trailing),
        Err(BiTemporalCodecError::LengthMismatch { .. })
    ));
}

#[test]
fn future_scheduled_and_retroactive_bitemporal_epochs_reconcile_cleanly() {
    let mut table = BiTemporalEpochTable::new();
    let subj = 0x5555_6666;
    let prop = 3u16;

    // Ingested at epoch 2 with retroactive valid_from = 0
    table
        .ingest_fact(
            2,
            EpochFactInput::new(10)
                .with_valid_from(0)
                .with_trust_tier(TrustTier::L1)
                .with_key_value(subj, prop, 0x0000_0001),
        )
        .unwrap();

    // Valid-time query sees #10 active at epoch 1, while 2D bi-temporal query knows it was
    // NOT yet ingested at observed_ingested_epoch = 1!
    assert!(table.is_active_at(10, 1));
    assert!(!table.is_bitemporally_visible_at(10, 1, 1));
    assert!(table.is_bitemporally_visible_at(10, 1, 2));

    // Ingested at epoch 2, scheduled for future valid_from = 6 (contradicts #10 once epoch >= 6!)
    let scheduled = table
        .ingest_fact(
            2,
            EpochFactInput::new(20)
                .with_valid_from(6)
                .with_trust_tier(TrustTier::L2)
                .with_key_value(subj, prop, 0x0000_0002),
        )
        .unwrap();
    // Not active yet at epoch 2 -> #10 remains active through epochs 2..=5!
    assert!(scheduled.receipts.is_empty());
    assert_eq!(table.active_dense_ids_at(5), vec![10]);

    // Advancing to epoch 7 via a new unrelated ingestion triggers auto-reconciliation at epoch 6!
    table
        .ingest_fact(
            7,
            EpochFactInput::new(30).with_polarity(0x8888_9999, 1, true),
        )
        .unwrap();

    assert_eq!(table.row(10).unwrap().invalid_at, 6);
    assert_eq!(table.row(10).unwrap().superseded_by, Some(20));
    assert_eq!(table.active_dense_ids_at(5), vec![10]);
    assert_eq!(table.active_dense_ids_at(6), vec![20]);
    assert_eq!(table.active_dense_ids_at(7), vec![20, 30]);

    let csr = table.build_csr();
    assert_eq!(csr.receipt_muc_slice(0), Some(&[10u32, 20u32][..]));
    assert_eq!(csr.receipt_muc_slice(99), None);
}

#[test]
fn wire_decoder_rejects_crafted_csr_offset_epoch_and_receipt_anomalies() {
    let mut table = BiTemporalEpochTable::new();
    table
        .ingest_fact(1, EpochFactInput::new(1).with_polarity(0x1234, 1, true))
        .unwrap();
    table
        .ingest_fact(3, EpochFactInput::new(2).with_polarity(0x1234, 1, false))
        .unwrap();
    let valid_wire = table.encode_wire();

    // 1. Header DecayConfig with base_half_life_epochs == 0 (offset 24..28)
    let mut zero_hl = valid_wire.clone();
    zero_hl[24..28].copy_from_slice(&0u32.to_le_bytes());
    resign_crc32(&mut zero_hl);
    assert!(matches!(
        decode_bitemporal_epoch_section(&zero_hl),
        Err(BiTemporalCodecError::InvalidDecayConfig {
            base_half_life_epochs: 0,
            ..
        })
    ));

    // 2. Row ingested_epoch > header latest_epoch (row 0 ingested_epoch at offset 32 + 4 = 36)
    let mut future_ingest = valid_wire.clone();
    future_ingest[36..40].copy_from_slice(&99u32.to_le_bytes());
    resign_crc32(&mut future_ingest);
    assert_eq!(
        decode_bitemporal_epoch_section(&future_ingest),
        Err(BiTemporalCodecError::EpochExceedsHeaderLatest {
            dense_id: 1,
            epoch: 99,
            latest_epoch: 3,
        })
    );

    // 3. Non-zero initial receipt CSR offset (2 rows = 48 bytes -> offsets_start = 32 + 48 = 80)
    let mut bad_csr_start = valid_wire.clone();
    bad_csr_start[80..84].copy_from_slice(&1u32.to_le_bytes());
    resign_crc32(&mut bad_csr_start);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_csr_start),
        Err(BiTemporalCodecError::InvalidCsrOffsets)
    );

    // 4. Receipt referencing unknown victim_id (receipt_hdr_start = 80 + 8 = 88)
    let mut bad_victim = valid_wire.clone();
    bad_victim[88..92].copy_from_slice(&999u32.to_le_bytes());
    resign_crc32(&mut bad_victim);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_victim),
        Err(BiTemporalCodecError::InvalidReceipt { receipt_index: 0 })
    );
}
