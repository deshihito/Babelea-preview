//! Dedicated verification suite for Issue #157 (Phase 20 SW3):
//! Zero-dependency Pure Rust 3-bit `PolarQuant` + 1-bit `QJL` compressed vector/subspace index
//! and `TAG_POLAR_QJL_INDEX = 23` wire codec.

use babelea::reasoning::polar_qjl::{
    crc32_ieee, fwht_inplace, padded_power_of_two_dim, PolarQjlConfig, PolarQjlError,
    PolarQjlIndex, SplitMix64, StructuredOrthogonalRotation, DEFAULT_POLAR_QJL_SEED,
    MAX_POLAR_QJL_DIM, TAG_POLAR_QJL_INDEX,
};

/// Deterministic normal(0, 1) sample via Box-Muller over [`SplitMix64`].
fn next_gaussian(rng: &mut SplitMix64) -> f32 {
    // Map two 53-bit uniforms strictly into `(0, 1)`.
    let u1 = (((rng.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
    let u2 = (((rng.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32
}

/// Builds a realistic 600-vector anisotropic topic-subspace + heavy-outlier dataset (`d` dims)
/// plus 60 queries. Injects severe coordinate-aligned outlier spikes (15x-20x) and variable L2
/// norms (`0.5x..2.8x`) to stress-test structured FWHT isotropization and 1-bit QJL residual correction.
fn generate_outlier_subspace_dataset(
    dim: usize,
    num_topics: usize,
    docs_per_topic: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut rng = SplitMix64::new(seed);
    let mut topics = Vec::with_capacity(num_topics);
    for _ in 0..num_topics {
        let mut t = Vec::with_capacity(dim);
        for j in 0..dim {
            // Anisotropic power-law decay + severe outlier channels.
            let decay = 1.0 / ((1 + (j % 32)) as f32).powf(0.45);
            let mut v = next_gaussian(&mut rng) * 1.8 * decay;
            if j == 0 {
                v *= 18.0;
            } else if j == 5 % dim {
                v *= 13.0;
            } else if j == 19 % dim {
                v *= 11.0;
            } else if j == 63 % dim {
                v *= 9.5;
            }
            t.push(v);
        }
        topics.push(t);
    }

    let mut docs = Vec::with_capacity(num_topics * docs_per_topic);
    for topic in &topics {
        for _ in 0..docs_per_topic {
            let norm_scale = 0.55 + ((rng.next_u64() & 0xFFFF) as f32 / 65535.0) * 2.25;
            let mut doc = Vec::with_capacity(dim);
            for (j, &tv) in topic.iter().enumerate() {
                let noise_sigma = if j == 0 { 1.4 } else { 0.42 };
                doc.push((tv + next_gaussian(&mut rng) * noise_sigma) * norm_scale);
            }
            docs.push(doc);
        }
    }

    let mut queries = Vec::with_capacity(num_topics);
    for topic in &topics {
        let mut q = Vec::with_capacity(dim);
        for (j, &tv) in topic.iter().enumerate() {
            let noise_sigma = if j == 0 { 1.1 } else { 0.36 };
            q.push(tv + next_gaussian(&mut rng) * noise_sigma);
        }
        queries.push(q);
    }

    (docs, queries)
}

fn exact_top_k(docs: &[Vec<f32>], query: &[f32], k: usize) -> Vec<u32> {
    let mut scored: Vec<(u32, f32)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| (i as u32, dot_f32(query, d)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.into_iter().take(k).map(|(id, _)| id).collect()
}

#[test]
fn tag_constant_and_compression_ratios_exceed_6x_and_10x() {
    assert_eq!(TAG_POLAR_QJL_INDEX, 23);

    for dim in [128usize, 256, 512] {
        let (docs, _) = generate_outlier_subspace_dataset(dim, 50, 12, 0x1570_0000 + dim as u64);
        assert_eq!(docs.len(), 600);

        // 1. Default 3-bit PolarQuant + 1-bit QJL (~4 bits/dim + 1 global L2 norm -> > 7.3x vs FP32)
        let idx_default =
            PolarQjlIndex::build(dim, &docs, PolarQjlConfig::default()).expect("build default");
        let ratio_default = idx_default.compression_ratio_vs_fp32();
        let wire_ratio_default =
            (idx_default.raw_fp32_bytes() as f64) / (idx_default.to_bytes().len() as f64);
        assert!(
            ratio_default >= 7.0 && wire_ratio_default >= 6.0,
            "dim={dim} default 3-bit PolarQuant+QJL expected >=6x compression, got mem={ratio_default:.2}x wire={wire_ratio_default:.2}x"
        );

        // 2. Turbo 3.0-bit total mode (2-bit PolarQuant + 1-bit QJL -> > 9.4x at d=128, > 10x at d=256,512)
        let idx_turbo =
            PolarQjlIndex::build(dim, &docs, PolarQjlConfig::turbo_3bit()).expect("build turbo");
        let ratio_turbo = idx_turbo.compression_ratio_vs_fp32();
        let wire_ratio_turbo =
            (idx_turbo.raw_fp32_bytes() as f64) / (idx_turbo.to_bytes().len() as f64);
        assert!(
            ratio_turbo >= 9.4 && wire_ratio_turbo >= 9.4,
            "dim={dim} turbo 3-bit total expected >=9.4x compression, got mem={ratio_turbo:.2}x wire={wire_ratio_turbo:.2}x"
        );
        if dim >= 256 {
            assert!(
                ratio_turbo > 10.0,
                "dim={dim} turbo 3-bit total expected >10.0x memory compression vs FP32, got {ratio_turbo:.3}x"
            );
        }
    }
}

#[test]
fn recall_at_10_and_qjl_rmse_bias_reduction_across_128_256_512_with_heavy_outliers() {
    for dim in [128usize, 256, 512] {
        let (docs, queries) =
            generate_outlier_subspace_dataset(dim, 60, 10, 0xABCD_0157 + dim as u64);
        assert_eq!(docs.len(), 600);
        assert_eq!(queries.len(), 60);

        for (mode_name, cfg) in [
            ("polar3_qjl1", PolarQjlConfig::polar3_qjl1()),
            ("turbo_3bit", PolarQjlConfig::turbo_3bit()),
        ] {
            let idx = PolarQjlIndex::build(dim, &docs, cfg).expect("build index");

            let mut se_polar_sum = 0.0f64;
            let mut se_full_sum = 0.0f64;
            let mut abs_bias_polar_sum = 0.0f64;
            let mut abs_bias_full_sum = 0.0f64;
            let mut pair_count = 0usize;
            let mut recall_hits = 0usize;
            let mut recall_total = 0usize;

            for q in &queries {
                let gt_top10 = exact_top_k(&docs, q, 10);
                let pred_top10 = idx.search_top_k(q, 10);
                assert_eq!(pred_top10.len(), 10);

                for &(pred_id, _) in &pred_top10 {
                    if gt_top10.contains(&pred_id) {
                        recall_hits += 1;
                    }
                }
                recall_total += 10;

                // Evaluate inner-product RMSE and query-conditional bias over top-30 & sampled candidates.
                let mut q_err_polar = 0.0f64;
                let mut q_err_full = 0.0f64;
                let mut q_cnt = 0usize;
                for &doc_id in gt_top10.iter().chain([0u32, 77, 193, 311, 489, 599].iter()) {
                    let i = doc_id as usize;
                    let exact = f64::from(dot_f32(q, &docs[i]));
                    let est_polar =
                        f64::from(idx.estimate_polar_only_inner_product(q, i).unwrap());
                    let est_full = f64::from(idx.estimate_inner_product(q, i).unwrap());

                    let ep = est_polar - exact;
                    let ef = est_full - exact;
                    se_polar_sum += ep * ep;
                    se_full_sum += ef * ef;
                    q_err_polar += ep;
                    q_err_full += ef;
                    pair_count += 1;
                    q_cnt += 1;
                }
                abs_bias_polar_sum += (q_err_polar / (q_cnt as f64)).abs();
                abs_bias_full_sum += (q_err_full / (q_cnt as f64)).abs();
            }

            let recall_at_10 = (recall_hits as f64) / (recall_total as f64);
            let rmse_polar = (se_polar_sum / (pair_count as f64)).sqrt();
            let rmse_full = (se_full_sum / (pair_count as f64)).sqrt();
            let mean_abs_bias_polar = abs_bias_polar_sum / (queries.len() as f64);
            let mean_abs_bias_full = abs_bias_full_sum / (queries.len() as f64);

            assert!(
                recall_at_10 >= 0.90,
                "dim={dim} mode={mode_name}: expected Recall@10 >= 0.90, got {recall_at_10:.4}"
            );
            assert!(
                rmse_full < rmse_polar * 0.80,
                "dim={dim} mode={mode_name}: expected QJL to cut RMSE significantly, got polar={rmse_polar:.4} vs full={rmse_full:.4}"
            );
            assert!(
                mean_abs_bias_full < mean_abs_bias_polar,
                "dim={dim} mode={mode_name}: expected QJL to reduce inner-product bias, got polar={mean_abs_bias_polar:.4} vs full={mean_abs_bias_full:.4}"
            );
        }
    }
}

#[test]
fn qjl_asymmetric_estimator_is_unbiased_across_independent_seeds() {
    // Fix an anisotropic outlier vector `x` and aligned query `q`, then average the PolarQuant-only
    // vs PolarQuant + 1-bit QJL estimate across 128 independent seeds to verify mathematical unbiasedness.
    let dim = 256;
    let mut rng = SplitMix64::new(0x5EED_CAFE);
    let mut x = vec![0.0f32; dim];
    let mut q = vec![0.0f32; dim];
    for j in 0..dim {
        let base = next_gaussian(&mut rng);
        x[j] = base;
        q[j] = 0.8 * base + 0.6 * next_gaussian(&mut rng);
    }
    // Extreme outlier spike on coordinate 0
    x[0] = 45.0;
    q[0] = 38.0;

    let true_ip = f64::from(dot_f32(&q, &x));
    let mut sum_polar_only = 0.0f64;
    let mut sum_qjl_popcnt = 0.0f64;
    let mut sum_qjl_exact = 0.0f64;
    let trials = 128usize;

    for t in 0..trials {
        let cfg = PolarQjlConfig::turbo_3bit().with_seed(0x1000_0000 + (t as u64) * 7919);
        let idx = PolarQjlIndex::build(dim, &[x.as_slice()], cfg).unwrap();
        sum_polar_only += f64::from(idx.estimate_polar_only_inner_product(&q, 0).unwrap());
        sum_qjl_popcnt += f64::from(idx.estimate_inner_product(&q, 0).unwrap());
        sum_qjl_exact += f64::from(idx.estimate_inner_product_exact_qjl(&q, 0).unwrap());
    }

    let mean_polar_only = sum_polar_only / (trials as f64);
    let mean_qjl_popcnt = sum_qjl_popcnt / (trials as f64);
    let mean_qjl_exact = sum_qjl_exact / (trials as f64);

    let rel_bias_polar = ((mean_polar_only - true_ip) / true_ip).abs();
    let rel_bias_qjl = ((mean_qjl_popcnt - true_ip) / true_ip).abs();
    let rel_bias_exact = ((mean_qjl_exact - true_ip) / true_ip).abs();

    assert!(
        rel_bias_qjl < 0.02 && rel_bias_exact < 0.02,
        "expected QJL estimator relative bias < 2%, got popcnt={rel_bias_qjl:.4} exact={rel_bias_exact:.4} (true={true_ip:.2}, polar_only={mean_polar_only:.2}, qjl={mean_qjl_popcnt:.2})"
    );
    assert!(
        rel_bias_qjl < rel_bias_polar * 0.25,
        "expected QJL bias ({rel_bias_qjl:.4}) << PolarQuant-only bias ({rel_bias_polar:.4})"
    );
}

#[test]
fn non_power_of_two_dimensions_custom_ids_tie_breaking_and_zero_vectors() {
    for dim in [1usize, 2, 3, 7, 19, 96, 300, 4096] {
        let p = padded_power_of_two_dim(dim).unwrap();
        assert!(p.is_power_of_two() && p >= 2 && p >= dim && p <= MAX_POLAR_QJL_DIM);
    }
    assert_eq!(
        padded_power_of_two_dim(0),
        Err(PolarQjlError::InvalidDimension(0))
    );
    assert_eq!(
        padded_power_of_two_dim(4097),
        Err(PolarQjlError::InvalidDimension(4097))
    );

    // Non-power-of-two dim = 96 with custom IDs, duplicate vectors (deterministic tie-break!), and a zero vector.
    let dim = 96;
    let v_a: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.21).cos() * 3.0).collect();
    let v_zero = vec![0.0f32; dim];
    let v_b: Vec<f32> = (0..dim).map(|i| -((i as f32) * 0.21).cos() * 3.0).collect();

    let ids = [42u32, 100, 7, 19];
    let vecs = [v_a.clone(), v_zero.clone(), v_a.clone(), v_b];
    let mut idx =
        PolarQjlIndex::build_with_ids(dim, &ids, &vecs, PolarQjlConfig::default()).unwrap();
    idx.insert_with_id(3, &v_a).unwrap();

    // All three identical copies of `v_a` have custom IDs 42, 7, and 3 -> tie-break MUST order `3, 7, 42`!
    let top = idx.search_top_k(&v_a, 5);
    assert_eq!(top.len(), 5);
    assert_eq!(top[0].0, 3);
    assert_eq!(top[1].0, 7);
    assert_eq!(top[2].0, 42);
    assert_eq!(top[0].1.to_bits(), top[1].1.to_bits());
    assert_eq!(top[1].1.to_bits(), top[2].1.to_bits());
    assert_eq!(top[3].0, 100); // zero vector scores 0.0 > negative v_b
    assert_eq!(top[3].1, 0.0);
    assert_eq!(top[4].0, 19);

    // Zero vector reconstruction & Hamming helper check
    assert_eq!(idx.reconstruct_vector(1).unwrap(), v_zero);
    let rec_a = idx.reconstruct_vector(0).unwrap();
    assert_eq!(rec_a.len(), dim);
    let cos_rec = dot_f32(&v_a, &rec_a)
        / (dot_f32(&v_a, &v_a).sqrt() * dot_f32(&rec_a, &rec_a).sqrt());
    assert!(cos_rec > 0.94, "expected high reconstruction cosine, got {cos_rec}");

    let prep = idx.prepare_query(&v_a).unwrap();
    let ham = idx.qjl_hamming_matches_popcnt(&prep, 0).unwrap();
    assert!(ham <= idx.padded_dim() as u32);

    // Validation errors on NaN, Inf, wrong dim, invalid angle_bits
    assert_eq!(
        PolarQjlIndex::new(32, PolarQjlConfig::default().with_angle_bits(5)),
        Err(PolarQjlError::InvalidAngleBits(5))
    );
    assert_eq!(
        idx.insert(&[1.0, 2.0]),
        Err(PolarQjlError::DimensionMismatch {
            expected: 96,
            actual: 2
        })
    );
    let mut bad_nan = vec![1.0f32; dim];
    bad_nan[10] = f32::NAN;
    assert_eq!(idx.insert(&bad_nan), Err(PolarQjlError::NonFiniteValue));
    let mut bad_inf = vec![1.0f32; dim];
    bad_inf[0] = f32::INFINITY;
    assert_eq!(
        idx.try_search_top_k(&bad_inf, 3),
        Err(PolarQjlError::NonFiniteValue)
    );
}

#[test]
fn wire_roundtrip_and_adversarial_fail_closed_corruption_suite() {
    let dim = 19; // non-power-of-two -> padded_dim = 32 (< 64, exercising both polar and QJL tail bit masks!)
    let (docs, queries) = generate_outlier_subspace_dataset(dim, 8, 4, DEFAULT_POLAR_QJL_SEED);
    let custom_ids: Vec<u32> = (0..docs.len() as u32).map(|i| 1000 + i * 3).collect();

    for cfg in [
        PolarQjlConfig::polar3_qjl1(),
        PolarQjlConfig::turbo_3bit(),
        PolarQjlConfig::polar3_qjl1().with_qjl(false),
    ] {
        let idx = PolarQjlIndex::build_with_ids(dim, &custom_ids, &docs, cfg).unwrap();
        let wire = idx.to_bytes();
        let decoded = PolarQjlIndex::from_bytes(&wire).expect("valid wire roundtrip");
        assert_eq!(idx, decoded);
        assert_eq!(wire, decoded.to_bytes());

        for q in &queries {
            assert_eq!(idx.search_top_k(q, 5), decoded.search_top_k(q, 5));
        }

        // 1. Every truncated prefix must fail closed without panicking.
        for cut in 0..wire.len() {
            assert!(
                PolarQjlIndex::from_bytes(&wire[..cut]).is_err(),
                "prefix len {cut} must fail closed"
            );
        }

        // 2. Trailing garbage byte must fail closed.
        let mut with_trailing = wire.clone();
        with_trailing.push(0xAA);
        assert!(matches!(
            PolarQjlIndex::from_bytes(&with_trailing),
            Err(PolarQjlError::LengthMismatch { .. })
        ));

        // 3. Single-bit flip at every byte across header, payload, and CRC trailer must fail closed.
        for pos in 0..wire.len() {
            let mut flipped = wire.clone();
            flipped[pos] ^= 0x01;
            assert!(
                PolarQjlIndex::from_bytes(&flipped).is_err(),
                "bit flip at byte {pos} must fail closed"
            );
        }
    }

    // Helper that re-computes valid CRC-32 trailer over tampered header/payload bytes to verify
    // structural & semantic validation gates behind CRC-32.
    let resign_crc = |buf: &mut [u8]| {
        let n = buf.len();
        let crc = crc32_ieee(&buf[..n - 4]);
        buf[n - 4..].copy_from_slice(&crc.to_le_bytes());
    };

    let base_idx =
        PolarQjlIndex::build(dim, &docs[..4], PolarQjlConfig::turbo_3bit()).unwrap();
    let base_wire = base_idx.to_bytes();

    // 4. Bad magic
    let mut bad_magic = base_wire.clone();
    bad_magic[0..4].copy_from_slice(b"XXXX");
    resign_crc(&mut bad_magic);
    assert_eq!(
        PolarQjlIndex::from_bytes(&bad_magic),
        Err(PolarQjlError::InvalidMagic)
    );

    // 5. Unsupported version
    let mut bad_ver = base_wire.clone();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    resign_crc(&mut bad_ver);
    assert_eq!(
        PolarQjlIndex::from_bytes(&bad_ver),
        Err(PolarQjlError::UnsupportedVersion(99))
    );

    // 6. Wrong section tag (!= 23)
    let mut bad_tag = base_wire.clone();
    bad_tag[8..12].copy_from_slice(&16u32.to_le_bytes());
    resign_crc(&mut bad_tag);
    assert_eq!(
        PolarQjlIndex::from_bytes(&bad_tag),
        Err(PolarQjlError::UnexpectedTag(16))
    );

    // 7. Adversarial OOM bomb: `num_vectors = u32::MAX` inside a small buffer must reject before allocation!
    let mut oom_bomb = base_wire.clone();
    oom_bomb[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    resign_crc(&mut oom_bomb);
    assert!(PolarQjlIndex::from_bytes(&oom_bomb).is_err());

    // 8. Invalid padded_dim mismatch
    let mut bad_pdim = base_wire.clone();
    bad_pdim[18..20].copy_from_slice(&64u16.to_le_bytes());
    resign_crc(&mut bad_pdim);
    assert!(matches!(
        PolarQjlIndex::from_bytes(&bad_pdim),
        Err(PolarQjlError::InvalidHeader(_))
    ));

    // 9. Invalid angle_bits & unknown flags & non-zero reserved
    let mut bad_abits = base_wire.clone();
    bad_abits[20] = 4;
    resign_crc(&mut bad_abits);
    assert_eq!(
        PolarQjlIndex::from_bytes(&bad_abits),
        Err(PolarQjlError::InvalidAngleBits(4))
    );

    let mut bad_flags = base_wire.clone();
    bad_flags[21] |= 0x80;
    resign_crc(&mut bad_flags);
    assert!(matches!(
        PolarQjlIndex::from_bytes(&bad_flags),
        Err(PolarQjlError::InvalidFlags(_))
    ));

    let mut bad_res = base_wire.clone();
    bad_res[22..24].copy_from_slice(&1u16.to_le_bytes());
    resign_crc(&mut bad_res);
    assert!(matches!(
        PolarQjlIndex::from_bytes(&bad_res),
        Err(PolarQjlError::InvalidHeader(_))
    ));

    // 10. Re-CRC'd negative / NaN vector norm in payload
    let mut bad_norm = base_wire.clone();
    bad_norm[40..44].copy_from_slice(&(-1.5f32).to_le_bytes());
    resign_crc(&mut bad_norm);
    assert!(matches!(
        PolarQjlIndex::from_bytes(&bad_norm),
        Err(PolarQjlError::CorruptPayload(_))
    ));

    let mut nan_norm = base_wire.clone();
    nan_norm[40..44].copy_from_slice(&f32::NAN.to_le_bytes());
    resign_crc(&mut nan_norm);
    assert!(matches!(
        PolarQjlIndex::from_bytes(&nan_norm),
        Err(PolarQjlError::CorruptPayload(_))
    ));

    // 11. Re-CRC'd non-zero trailing padding bits in polar_words (`2 * (32 - 1) = 62` valid bits -> bit 63 is padding!)
    let polar_offset = 40 + 4 * 4 + 4 * 2;
    let mut bad_polar_pad = base_wire.clone();
    let mut w0 = u64::from_le_bytes(bad_polar_pad[polar_offset..polar_offset + 8].try_into().unwrap());
    w0 |= 1u64 << 63;
    bad_polar_pad[polar_offset..polar_offset + 8].copy_from_slice(&w0.to_le_bytes());
    resign_crc(&mut bad_polar_pad);
    assert!(matches!(
        PolarQjlIndex::from_bytes(&bad_polar_pad),
        Err(PolarQjlError::CorruptPayload(_))
    ));

    // 12. Re-CRC'd non-zero trailing padding bits in qjl_words (`D = 32` valid bits -> bit 63 is padding!)
    let qjl_offset = polar_offset + 4 * 8;
    let mut bad_qjl_pad = base_wire.clone();
    let mut qw0 = u64::from_le_bytes(bad_qjl_pad[qjl_offset..qjl_offset + 8].try_into().unwrap());
    qw0 |= 1u64 << 63;
    bad_qjl_pad[qjl_offset..qjl_offset + 8].copy_from_slice(&qw0.to_le_bytes());
    resign_crc(&mut bad_qjl_pad);
    assert!(matches!(
        PolarQjlIndex::from_bytes(&bad_qjl_pad),
        Err(PolarQjlError::CorruptPayload(_))
    ));

    // Confirm FWHT involution property `H_D(H_D(x)) == D * x` directly.
    let mut fw = vec![1.0f32, -2.0, 3.5, 0.25, -1.5, 4.0, -0.75, 2.25];
    let orig_fw = fw.clone();
    fwht_inplace(&mut fw);
    fwht_inplace(&mut fw);
    for (a, b) in orig_fw.iter().zip(fw.iter()) {
        assert!((*a * 8.0 - *b).abs() < 1e-5);
    }
    let rot = StructuredOrthogonalRotation::new(19, 12345).unwrap();
    assert_eq!(rot.orig_dim(), 19);
    assert_eq!(rot.padded_dim(), 32);
}

#[test]
fn low_dim_1d_and_2d_axis_aligned_qjl_unbiased_across_256_seeds_on_exact_and_topk_paths() {
    let seeds = 256usize;
    #[derive(Clone, Copy)]
    struct LowDimCase<'a> {
        name: &'a str,
        dim: usize,
        x: &'a [f32],
        q: &'a [f32],
        true_ip: f64,
    }
    let cases = [
        LowDimCase { name: "1d_pos_pos", dim: 1, x: &[1.0], q: &[1.0], true_ip: 1.0 },
        LowDimCase { name: "1d_pos_neg", dim: 1, x: &[1.0], q: &[-1.0], true_ip: -1.0 },
        LowDimCase { name: "2d_e0_e0", dim: 2, x: &[1.0, 0.0], q: &[1.0, 0.0], true_ip: 1.0 },
        LowDimCase { name: "2d_e1_e1", dim: 2, x: &[0.0, 1.0], q: &[0.0, 1.0], true_ip: 1.0 },
        LowDimCase { name: "2d_e0_e1", dim: 2, x: &[1.0, 0.0], q: &[0.0, 1.0], true_ip: 0.0 },
        LowDimCase { name: "3d_e0_e0", dim: 3, x: &[1.0, 0.0, 0.0], q: &[1.0, 0.0, 0.0], true_ip: 1.0 },
        LowDimCase { name: "4d_e0_e0", dim: 4, x: &[1.0, 0.0, 0.0, 0.0], q: &[1.0, 0.0, 0.0, 0.0], true_ip: 1.0 },
    ];

    for (mode_name, base_cfg) in [
        ("polar3_qjl1", PolarQjlConfig::polar3_qjl1()),
        ("turbo_3bit", PolarQjlConfig::turbo_3bit()),
    ] {
        for LowDimCase { name: case_name, dim, x, q, true_ip } in cases {
            let mut sum_exact = 0.0f64;
            let mut sum_popcnt = 0.0f64;
            let mut sum_topk = 0.0f64;
            let mut max_bitplane_quant_diff = 0.0f64;

            for s in 0..seeds {
                let seed = DEFAULT_POLAR_QJL_SEED
                    .wrapping_add((s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let idx = PolarQjlIndex::build(dim, &[x], base_cfg.with_seed(seed))
                    .expect("build low-dim index");

                let est_exact = f64::from(idx.estimate_inner_product_exact_qjl(q, 0).unwrap());
                let est_popcnt = f64::from(idx.estimate_inner_product(q, 0).unwrap());
                let hits = idx.search_top_k(q, 1);
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].0, 0);
                let est_topk = f64::from(hits[0].1);

                // Top-K path and direct bit-plane estimator must agree bit-for-bit.
                assert_eq!(hits[0].1.to_bits(), (est_popcnt as f32).to_bits());

                let q_diff = (est_popcnt - est_exact).abs();
                if q_diff > max_bitplane_quant_diff {
                    max_bitplane_quant_diff = q_diff;
                }

                sum_exact += est_exact;
                sum_popcnt += est_popcnt;
                sum_topk += est_topk;
            }

            let mean_exact = sum_exact / (seeds as f64);
            let mean_popcnt = sum_popcnt / (seeds as f64);
            let mean_topk = sum_topk / (seeds as f64);

            assert!(
                (mean_exact - true_ip).abs() <= 0.03,
                "mode={mode_name} case={case_name}: exact QJL mean {mean_exact:.5} deviated > 0.03 from {true_ip:.4}"
            );
            assert!(
                (mean_popcnt - true_ip).abs() <= 0.03,
                "mode={mode_name} case={case_name}: popcnt QJL mean {mean_popcnt:.5} deviated > 0.03 from {true_ip:.4}"
            );
            assert!(
                (mean_topk - true_ip).abs() <= 0.03,
                "mode={mode_name} case={case_name}: search_top_k QJL mean {mean_topk:.5} deviated > 0.03 from {true_ip:.4}"
            );
            assert!(
                max_bitplane_quant_diff <= 0.01,
                "mode={mode_name} case={case_name}: 8-bit query quantization error {max_bitplane_quant_diff:.5} > 0.01"
            );
        }
    }
}

#[test]
fn doc_id_u32_max_auto_increment_fails_closed_without_mutating_state() {
    let dim = 4;
    let v0 = [1.0f32, -0.5, 0.25, 2.0];
    let v1 = [-0.25f32, 1.5, -0.75, 0.5];

    // 1. Explicit `insert_with_id(u32::MAX, ...)` followed by auto-numbered `insert`
    let mut idx = PolarQjlIndex::new(dim, PolarQjlConfig::default()).unwrap();
    // Failed explicit insert with `u32::MAX` (invalid vector) must NOT poison `next_auto_id`!
    assert_eq!(
        idx.insert_with_id(u32::MAX, &[f32::NAN, 0.0, 0.0, 0.0]),
        Err(PolarQjlError::NonFiniteValue)
    );
    assert_eq!(idx.len(), 0);
    assert_eq!(idx.insert(&v0), Ok(0));
    assert_eq!(idx.len(), 1);

    // Insert `u32::MAX - 1`, verify one auto-numbered `insert` reaches `u32::MAX`, and the next fails closed!
    idx.insert_with_id(u32::MAX - 1, &v0).unwrap();
    assert_eq!(idx.len(), 2);
    assert_eq!(idx.insert(&v0), Ok(u32::MAX));
    assert_eq!(idx.len(), 3);
    assert_eq!(idx.doc_id(2), Some(u32::MAX));

    let snapshot_bytes = idx.to_bytes();
    assert_eq!(idx.insert(&v1), Err(PolarQjlError::DocIdOverflow));
    assert_eq!(idx.len(), 3, "failed auto-insert must not modify row count");
    assert_eq!(
        idx.to_bytes(),
        snapshot_bytes,
        "failed auto-insert must leave serialized index untouched"
    );

    // 2. Deserialized index containing `u32::MAX` must also fail closed on auto-numbered `insert`
    let mut decoded = PolarQjlIndex::from_bytes(&snapshot_bytes).unwrap();
    assert_eq!(decoded.insert(&v1), Err(PolarQjlError::DocIdOverflow));
    assert_eq!(decoded.len(), 3);

    // 3. `build_with_ids` containing `u32::MAX` must also fail closed on subsequent `insert`
    let mut built_max = PolarQjlIndex::build_with_ids(
        dim,
        &[u32::MAX],
        &[v0.as_slice()],
        PolarQjlConfig::turbo_3bit(),
    )
    .unwrap();
    assert_eq!(built_max.len(), 1);
    assert_eq!(built_max.doc_id(0), Some(u32::MAX));
    assert_eq!(built_max.insert(&v1), Err(PolarQjlError::DocIdOverflow));
    assert_eq!(built_max.len(), 1);
}

#[test]
fn adversarial_nan_inf_overflow_zero_vectors_and_wire_bounds() {
    let dim = 8;
    let normal = [1.0f32, -2.0, 0.5, 3.0, -1.5, 0.25, 0.75, -0.5];
    let zero_pos = [0.0f32; 8];
    let zero_neg = [-0.0f32; 8];
    let subnormal = [1.0e-40f32, -1.0e-40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let huge_single_axis = [3.0e38f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    // 1. Finite components whose L2 norm overflows `f32::MAX` (`sqrt(2) * 3e38 > 3.4028e38`)
    let l2_overflow = [3.0e38f32, 3.0e38, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut nan_vec = normal;
    nan_vec[3] = f32::NAN;
    let mut pos_inf_vec = normal;
    pos_inf_vec[5] = f32::INFINITY;
    let mut neg_inf_vec = normal;
    neg_inf_vec[7] = f32::NEG_INFINITY;

    for bad in [&nan_vec, &pos_inf_vec, &neg_inf_vec, &l2_overflow] {
        assert_eq!(
            PolarQjlIndex::build(dim, &[bad.as_slice()], PolarQjlConfig::default()),
            Err(PolarQjlError::NonFiniteValue)
        );
    }

    let idx = PolarQjlIndex::build(
        dim,
        &[
            normal.as_slice(),
            zero_pos.as_slice(),
            zero_neg.as_slice(),
            subnormal.as_slice(),
            huge_single_axis.as_slice(),
        ],
        PolarQjlConfig::default(),
    )
    .expect("build index with zero, subnormal, and near-f32::MAX single-axis vectors");
    assert_eq!(idx.len(), 5);

    // 2. Query rejections for NaN, +Inf, -Inf, and L2-norm overflow
    for bad_q in [&nan_vec, &pos_inf_vec, &neg_inf_vec, &l2_overflow] {
        assert_eq!(
            idx.prepare_query(bad_q).unwrap_err(),
            PolarQjlError::NonFiniteValue
        );
        assert_eq!(
            idx.estimate_inner_product(bad_q, 0),
            Err(PolarQjlError::NonFiniteValue)
        );
        assert_eq!(
            idx.estimate_polar_only_inner_product(bad_q, 0),
            Err(PolarQjlError::NonFiniteValue)
        );
        assert_eq!(
            idx.estimate_inner_product_exact_qjl(bad_q, 0),
            Err(PolarQjlError::NonFiniteValue)
        );
        assert_eq!(
            idx.try_search_top_k(bad_q, 3),
            Err(PolarQjlError::NonFiniteValue)
        );
        assert!(idx.search_top_k(bad_q, 3).is_empty());
    }

    // 3. Zero-vector inner products (indexed zero, query zero, `-0.0`, and zero-vs-zero) must be canonical `+0.0`
    for zq in [&zero_pos, &zero_neg] {
        for row in 0..idx.len() {
            let e1 = idx.estimate_inner_product(zq, row).unwrap();
            let e2 = idx.estimate_polar_only_inner_product(zq, row).unwrap();
            let e3 = idx.estimate_inner_product_exact_qjl(zq, row).unwrap();
            assert_eq!(e1.to_bits(), 0.0f32.to_bits());
            assert_eq!(e2.to_bits(), 0.0f32.to_bits());
            assert_eq!(e3.to_bits(), 0.0f32.to_bits());
        }
        let hits = idx.search_top_k(zq, 5);
        assert_eq!(hits.len(), 5);
        for (expected_id, (got_id, score)) in (0..5u32).zip(hits) {
            assert_eq!(got_id, expected_id);
            assert_eq!(score.to_bits(), 0.0f32.to_bits());
        }
    }
    for zero_row in [1usize, 2] {
        assert_eq!(idx.vector_norm(zero_row), Some(0.0));
        assert_eq!(idx.residual_norm(zero_row), Some(0.0));
        assert_eq!(
            idx.estimate_inner_product(&normal, zero_row).unwrap().to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(
            idx.estimate_inner_product_exact_qjl(&normal, zero_row)
                .unwrap()
                .to_bits(),
            0.0f32.to_bits()
        );
    }

    // 4. Subnormal and near-f32::MAX vectors produce finite, non-NaN reconstructions and inner products
    for row in [3usize, 4] {
        let rec = idx.reconstruct_vector(row).unwrap();
        assert!(rec.iter().all(|v| v.is_finite()));
        assert!(idx.estimate_inner_product(&normal, row).unwrap().is_finite());
        assert!(idx
            .estimate_inner_product_exact_qjl(&normal, row)
            .unwrap()
            .is_finite());
    }
    assert!(idx
        .estimate_inner_product(&subnormal, 0)
        .unwrap()
        .is_finite());
    assert!(idx
        .estimate_inner_product(&huge_single_axis, 0)
        .unwrap()
        .is_finite());

    // 5. Wire roundtrip + rejection of non-canonical `-0.0f32` (`0x8000_0000`) norm and 32-bit overflow counts
    let wire = idx.to_bytes();
    let rt = PolarQjlIndex::from_bytes(&wire).unwrap();
    assert_eq!(idx, rt);

    let resign_crc = |buf: &mut [u8]| {
        let n = buf.len();
        let crc = crc32_ieee(&buf[..n - 4]);
        buf[n - 4..].copy_from_slice(&crc.to_le_bytes());
    };

    // Row 1 is a zero vector; tampering its norm from `+0.0` to `-0.0` (`0x8000_0000`) must be rejected
    let mut neg_zero_wire = wire.clone();
    neg_zero_wire[44..48].copy_from_slice(&(-0.0f32).to_le_bytes());
    resign_crc(&mut neg_zero_wire);
    assert!(matches!(
        PolarQjlIndex::from_bytes(&neg_zero_wire),
        Err(PolarQjlError::CorruptPayload(_))
    ));

    // Boundary vector counts that wrap 32-bit `usize` byte multiplications (`* 4`, `* 8`) fail closed
    for adv_count in [(u32::MAX / 8) + 1, (u32::MAX / 4) + 1, u32::MAX] {
        let mut adv_wire = wire.clone();
        adv_wire[12..16].copy_from_slice(&adv_count.to_le_bytes());
        resign_crc(&mut adv_wire);
        assert!(PolarQjlIndex::from_bytes(&adv_wire).is_err());
    }
}
