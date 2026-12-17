use babelea::posting_compress::{
    intersect_cursors, DeltaVarintCursor, DeltaVarintPostings, EliasFanoSeq, FrontCodedDict,
    PostingCompressError, BLOCK_SIZE, DEFAULT_RESTART_INTERVAL,
};

fn naive_intersect(lists: &[&[u32]]) -> Vec<u32> {
    if lists.is_empty() {
        return Vec::new();
    }
    let mut current: Vec<u32> = lists[0].to_vec();
    for &list in &lists[1..] {
        current.retain(|doc| list.binary_search(doc).is_ok());
    }
    current
}

fn make_dense_postings(n: usize) -> (Vec<u32>, Vec<u16>) {
    let mut docs = Vec::with_capacity(n);
    let mut tfs = Vec::with_capacity(n);
    let mut cur = 0u32;
    for i in 0..n {
        if i > 0 {
            // Gaps 1..=4 (dense distribution)
            cur += 1 + ((i as u32).wrapping_mul(2654435761) % 4);
        }
        docs.push(cur);
        // Realistic term frequencies 1..=15
        let tf = if i % 5 == 0 {
            1 + ((i % 15) as u16)
        } else {
            1
        };
        tfs.push(tf);
    }
    (docs, tfs)
}

fn make_sparse_postings(n: usize) -> (Vec<u32>, Vec<u16>) {
    let mut docs = Vec::with_capacity(n);
    let mut tfs = Vec::with_capacity(n);
    let mut cur = 17u32;
    for i in 0..n {
        if i > 0 {
            // Wide gaps 50..=5000 (sparse distribution)
            cur += 50 + ((i as u32).wrapping_mul(1103515245) % 4951);
        }
        docs.push(cur);
        let tf = ((i as u16).wrapping_mul(37) % 300) + 1;
        tfs.push(tf);
    }
    (docs, tfs)
}

#[test]
fn delta_varint_roundtrip_boundary_sizes_and_determinism() {
    let sizes = [0usize, 1, 2, 127, 128, 129, 255, 256, 257, 10_000, 12_345];
    for &n in &sizes {
        let (docs, tfs) = make_dense_postings(n);
        let encoded_a = DeltaVarintPostings::encode(&docs, &tfs).expect("encode dense");
        let encoded_b = DeltaVarintPostings::encode(&docs, &tfs).expect("encode deterministic");
        assert_eq!(encoded_a, encoded_b, "encoding must be deterministic (n={n})");

        let postings = DeltaVarintPostings::from_bytes(encoded_a.clone()).expect("from_bytes");
        assert_eq!(postings.len(), n);
        assert_eq!(postings.is_empty(), n == 0);
        assert_eq!(postings.num_blocks(), n.div_ceil(BLOCK_SIZE));

        let (dec_docs, dec_tfs) = postings.decode_all().expect("decode_all");
        assert_eq!(dec_docs, docs, "dense docs roundtrip mismatch (n={n})");
        assert_eq!(dec_tfs, tfs, "dense tfs roundtrip mismatch (n={n})");

        // Verify cursor sequential iteration matches exactly.
        let via_cursor: Vec<(u32, u16)> = postings.cursor().collect();
        let expected: Vec<(u32, u16)> = docs.iter().copied().zip(tfs.iter().copied()).collect();
        assert_eq!(via_cursor, expected, "cursor iteration mismatch (n={n})");

        // Verify per-block skip metadata matches exact block maxima.
        for b in 0..postings.num_blocks() {
            let skip = postings.skip_entry(b).expect("skip entry");
            let start = b * BLOCK_SIZE;
            let end = (start + BLOCK_SIZE).min(n);
            assert_eq!(skip.max_doc_id, docs[end - 1]);
            assert_eq!(skip.max_tf, *tfs[start..end].iter().max().unwrap());
        }
        assert!(postings.skip_entry(postings.num_blocks()).is_none());
    }
}

#[test]
fn delta_varint_sparse_and_extreme_values() {
    // Sparse distribution across 10,000+ entries
    let (docs, tfs) = make_sparse_postings(10_500);
    let postings = DeltaVarintPostings::build(&docs, &tfs).expect("build sparse");
    let (dec_docs, dec_tfs) = postings.decode_all().expect("decode sparse");
    assert_eq!(dec_docs, docs);
    assert_eq!(dec_tfs, tfs);

    // Extreme u32 / u16 boundary values
    let extreme_docs = vec![0, 1, 127, 128, 16_383, 16_384, u32::MAX / 2, u32::MAX - 1, u32::MAX];
    let extreme_tfs = vec![0, 1, 2, 3, 15, 16, 255, 4096, u16::MAX];
    let postings = DeltaVarintPostings::build(&extreme_docs, &extreme_tfs).expect("build extreme");
    let (dec_docs, dec_tfs) = postings.decode_all().expect("decode extreme");
    assert_eq!(dec_docs, extreme_docs);
    assert_eq!(dec_tfs, extreme_tfs);
}

#[test]
fn delta_varint_advance_to_and_multi_list_intersection_equivalence() {
    // Build 4 posting lists with overlapping and non-overlapping blocks across > 10,000 doc IDs.
    let list_a_docs: Vec<u32> = (0..12_000).map(|i| i * 2).collect();
    let list_a_tfs: Vec<u16> = (0..12_000).map(|i| ((i % 7) + 1) as u16).collect();

    let list_b_docs: Vec<u32> = (0..8_000).map(|i| i * 3).collect();
    let list_b_tfs: Vec<u16> = vec![1; 8_000];

    let list_c_docs: Vec<u32> = (0..4_800).map(|i| i * 5).collect();
    let list_c_tfs: Vec<u16> = (0..4_800).map(|i| ((i % 12) + 1) as u16).collect();

    let list_d_docs: Vec<u32> = (0..3_500).map(|i| i * 7 + 14).collect();
    let list_d_tfs: Vec<u16> = (0..3_500).map(|i| ((i % 3) + 1) as u16).collect();

    let pa = DeltaVarintPostings::build(&list_a_docs, &list_a_tfs).unwrap();
    let pb = DeltaVarintPostings::build(&list_b_docs, &list_b_tfs).unwrap();
    let pc = DeltaVarintPostings::build(&list_c_docs, &list_c_tfs).unwrap();
    let pd = DeltaVarintPostings::build(&list_d_docs, &list_d_tfs).unwrap();

    // Direct advance_to equivalence on single cursor with jumps inside and across blocks.
    let mut cursor = pa.cursor();
    let targets = [0, 1, 2, 2, 254, 255, 256, 257, 1000, 1000, 5001, 23_998, 23_999, 100_000];
    for &t in &targets {
        let got = cursor.advance_to(t);
        let expected = list_a_docs
            .iter()
            .position(|&d| d >= t)
            .map(|idx| (list_a_docs[idx], list_a_tfs[idx]));
        assert_eq!(got, expected, "advance_to({t}) mismatch");
    }
    assert_eq!(cursor.next(), None);

    // 2-way intersection
    let mut cursors2 = [pa.cursor(), pb.cursor()];
    let got2 = intersect_cursors(&mut cursors2);
    let exp2 = naive_intersect(&[&list_a_docs, &list_b_docs]);
    assert_eq!(got2, exp2);
    assert!(!got2.is_empty());

    // 3-way intersection
    let mut cursors3 = [pa.cursor(), pb.cursor(), pc.cursor()];
    let got3 = intersect_cursors(&mut cursors3);
    let exp3 = naive_intersect(&[&list_a_docs, &list_b_docs, &list_c_docs]);
    assert_eq!(got3, exp3);
    assert!(!got3.is_empty());

    // 4-way intersection
    let mut cursors4 = [pa.cursor(), pb.cursor(), pc.cursor(), pd.cursor()];
    let got4 = intersect_cursors(&mut cursors4);
    let exp4 = naive_intersect(&[&list_a_docs, &list_b_docs, &list_c_docs, &list_d_docs]);
    assert_eq!(got4, exp4);
    assert!(!got4.is_empty());

    // Disjoint intersection
    let odd_docs: Vec<u32> = (0..500).map(|i| i * 2 + 1).collect();
    let odd_tfs = vec![1u16; 500];
    let p_odd = DeltaVarintPostings::build(&odd_docs, &odd_tfs).unwrap();
    let mut disjoint = [pa.cursor(), p_odd.cursor()];
    assert!(intersect_cursors(&mut disjoint).is_empty());

    // Empty list intersection
    let p_empty = DeltaVarintPostings::build(&[], &[]).unwrap();
    let mut with_empty = [pa.cursor(), p_empty.cursor()];
    assert!(intersect_cursors(&mut with_empty).is_empty());
}

#[test]
fn elias_fano_roundtrip_random_access_and_next_geq() {
    let sizes = [0usize, 1, 2, 63, 64, 65, 127, 128, 129, 10_000];
    for &n in &sizes {
        // Dense strictly increasing
        let (dense, _) = make_dense_postings(n);
        let ef = EliasFanoSeq::build(&dense).expect("ef dense build");
        assert_eq!(ef.len(), n);
        assert_eq!(ef.is_empty(), n == 0);
        let bytes = ef.to_bytes();
        let ef2 = EliasFanoSeq::from_bytes(&bytes).expect("ef dense from_bytes");
        assert_eq!(ef, ef2);
        assert_eq!(ef2.to_vec(), dense);

        for (i, &val) in dense.iter().enumerate() {
            assert_eq!(ef2.get(i), Some(val), "ef get({i}) mismatch (n={n})");
        }
        assert_eq!(ef2.get(n), None);

        // Probe next_geq across exact hits, gaps, 0, and past-universe.
        if n > 0 {
            assert_eq!(ef2.next_geq(0), Some((0, dense[0])));
            let step = (n / 37).max(1);
            for i in (0..n).step_by(step) {
                let v = dense[i];
                assert_eq!(ef2.next_geq(v), Some((i, v)));
                if v > 0 {
                    let probe = v - 1;
                    let exp_idx = dense.partition_point(|&x| x < probe);
                    assert_eq!(ef2.next_geq(probe), Some((exp_idx, dense[exp_idx])));
                }
            }
            if dense[n - 1] < u32::MAX {
                assert_eq!(ef2.next_geq(dense[n - 1] + 1), None);
            }
        } else {
            assert_eq!(ef2.next_geq(0), None);
        }
    }

    // Sparse distribution (10,000 entries)
    let (sparse, _) = make_sparse_postings(10_000);
    let ef_sparse = EliasFanoSeq::build(&sparse).expect("ef sparse build");
    let ef_sparse_rt = EliasFanoSeq::from_bytes(&ef_sparse.to_bytes()).expect("ef sparse rt");
    assert_eq!(ef_sparse_rt.to_vec(), sparse);
    for idx in [0, 1, 63, 64, 65, 511, 512, 4999, 9999] {
        assert_eq!(ef_sparse_rt.get(idx), Some(sparse[idx]));
        assert_eq!(ef_sparse_rt.next_geq(sparse[idx]), Some((idx, sparse[idx])));
    }

    // Monotone non-decreasing with duplicates and extreme u32::MAX
    let with_dups = vec![0, 0, 5, 5, 5, 100, 100, 1_000_000, u32::MAX, u32::MAX];
    let ef_dups = EliasFanoSeq::build(&with_dups).expect("ef dups");
    let ef_dups_rt = EliasFanoSeq::from_bytes(&ef_dups.to_bytes()).expect("ef dups rt");
    assert_eq!(ef_dups_rt.to_vec(), with_dups);
    assert_eq!(ef_dups_rt.next_geq(5), Some((2, 5)));
    assert_eq!(ef_dups_rt.next_geq(6), Some((5, 100)));
    assert_eq!(ef_dups_rt.next_geq(u32::MAX), Some((8, u32::MAX)));
}

#[test]
fn front_coded_dict_lookup_get_and_serialization_equivalence() {
    // Empty dict
    let empty = FrontCodedDict::build::<&[u8]>(&[], DEFAULT_RESTART_INTERVAL).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.lookup(b"a"), None);
    assert_eq!(empty.get(0), None);
    assert_eq!(FrontCodedDict::from_bytes(&empty.to_bytes()).unwrap(), empty);

    // Realistic sorted dictionary with shared prefixes (e.g. paths/tokens/terms)
    let mut keys: Vec<Vec<u8>> = Vec::new();
    let prefixes = [
        "babelea::bpack::block_",
        "babelea::index::posting_",
        "babelea::memory::episode_",
        "babelea::overlay::delta_",
        "babelea::retrieve::wand_",
        "entity:org/google/research_",
        "token:utf8/prefix_",
    ];
    for p in &prefixes {
        for i in 0..300 {
            keys.push(format!("{p}{i:04}").into_bytes());
        }
    }
    // Also include empty key and binary bytes
    keys.push(Vec::new());
    keys.push(vec![0x00, 0x01, 0xFF]);
    keys.push(vec![0xFF, 0xFE, 0xFD]);
    keys.sort();
    keys.dedup();

    for &interval in &[1usize, 4, 16, 64] {
        let dict = FrontCodedDict::build(&keys, interval).expect("build dict");
        assert_eq!(dict.len(), keys.len());
        assert_eq!(dict.restart_interval(), interval);

        let raw_bytes = dict.to_bytes();
        let rt = FrontCodedDict::from_bytes(&raw_bytes).expect("dict from_bytes");
        assert_eq!(rt, dict);

        for (i, k) in keys.iter().enumerate() {
            assert_eq!(rt.lookup(k), Some(i as u32), "lookup failed at {i}");
            assert_eq!(rt.get(i as u32).as_deref(), Some(k.as_slice()));
        }
        assert_eq!(rt.get(keys.len() as u32), None);

        // Missing keys: before first, between blocks, inside blocks, after last
        assert_eq!(rt.lookup(b"babelea::bpack::block_0000_extra"), None);
        assert_eq!(rt.lookup(b"babelea::index::posting_9999"), None);
        assert_eq!(rt.lookup(b"zzz_not_present"), None);
        assert_eq!(rt.lookup(&[0xFF, 0xFF, 0xFF]), None);
    }
}

#[test]
fn corruption_and_non_monotone_rejection() {
    // 1. DeltaVarintPostings input validation
    assert!(matches!(
        DeltaVarintPostings::encode(&[1, 2], &[1]),
        Err(PostingCompressError::LengthMismatch { .. })
    ));
    assert!(matches!(
        DeltaVarintPostings::encode(&[1, 5, 5], &[1, 1, 1]),
        Err(PostingCompressError::NotStrictlyIncreasing { index: 2, .. })
    ));
    assert!(matches!(
        DeltaVarintPostings::encode(&[10, 5], &[1, 1]),
        Err(PostingCompressError::NotStrictlyIncreasing { index: 1, .. })
    ));

    // DeltaVarintPostings binary corruption
    let (docs, tfs) = make_dense_postings(300);
    let valid_dvpl = DeltaVarintPostings::encode(&docs, &tfs).unwrap();

    // Truncated at every header/skip/payload prefix
    assert!(DeltaVarintPostings::from_bytes(valid_dvpl[..4].to_vec()).is_err());
    assert!(DeltaVarintPostings::from_bytes(valid_dvpl[..valid_dvpl.len() - 1].to_vec()).is_err());
    assert!(DeltaVarintCursor::from_bytes(&valid_dvpl[..valid_dvpl.len() - 5]).is_err());

    // Trailing byte
    let mut trailing = valid_dvpl.clone();
    trailing.push(0x00);
    assert!(DeltaVarintPostings::from_bytes(trailing).is_err());

    // Bad magic & version
    let mut bad_magic = valid_dvpl.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        DeltaVarintPostings::from_bytes(bad_magic),
        Err(PostingCompressError::InvalidMagic)
    );
    let mut bad_ver = valid_dvpl.clone();
    bad_ver[4] = 99;
    assert_eq!(
        DeltaVarintPostings::from_bytes(bad_ver),
        Err(PostingCompressError::UnsupportedVersion(99))
    );

    // Flipped payload byte
    let mut corrupt_payload = valid_dvpl.clone();
    let mid = corrupt_payload.len() - 10;
    corrupt_payload[mid] ^= 0x55;
    assert!(DeltaVarintPostings::from_bytes(corrupt_payload).is_err());

    // 2. EliasFanoSeq non-monotone & corruption rejection
    assert!(matches!(
        EliasFanoSeq::build(&[1, 2, 10, 9]),
        Err(PostingCompressError::NotMonotone { index: 3, .. })
    ));

    let ef = EliasFanoSeq::build(&docs).unwrap();
    let valid_ef = ef.to_bytes();
    assert!(EliasFanoSeq::from_bytes(&valid_ef[..8]).is_err());
    assert!(EliasFanoSeq::from_bytes(&valid_ef[..valid_ef.len() - 1]).is_err());

    let mut ef_trailing = valid_ef.clone();
    ef_trailing.push(0);
    assert!(EliasFanoSeq::from_bytes(&ef_trailing).is_err());

    let mut ef_bad_magic = valid_ef.clone();
    ef_bad_magic[1] ^= 0x01;
    assert_eq!(
        EliasFanoSeq::from_bytes(&ef_bad_magic),
        Err(PostingCompressError::InvalidMagic)
    );

    // Flipping a bit in high_bits changes popcount -> rejected
    let mut ef_corrupt_high = valid_ef.clone();
    let last_idx = ef_corrupt_high.len() - 1;
    ef_corrupt_high[last_idx] ^= 0x01;
    assert!(EliasFanoSeq::from_bytes(&ef_corrupt_high).is_err());

    // 3. FrontCodedDict unsorted / duplicate / invalid interval / corruption rejection
    assert_eq!(
        FrontCodedDict::build(&["a", "b"], 0),
        Err(PostingCompressError::InvalidRestartInterval)
    );
    assert!(matches!(
        FrontCodedDict::build(&["a", "a"], 16),
        Err(PostingCompressError::NotStrictlySorted { index: 1 })
    ));
    assert!(matches!(
        FrontCodedDict::build(&["b", "a"], 16),
        Err(PostingCompressError::NotStrictlySorted { index: 1 })
    ));

    let dict = FrontCodedDict::build(&["alpha", "alpine", "beta", "gamma"], 2).unwrap();
    let valid_dict = dict.to_bytes();
    assert!(FrontCodedDict::from_bytes(&valid_dict[..6]).is_err());
    assert!(FrontCodedDict::from_bytes(&valid_dict[..valid_dict.len() - 1]).is_err());
    let mut dict_trailing = valid_dict.clone();
    dict_trailing.push(0x42);
    assert!(FrontCodedDict::from_bytes(&dict_trailing).is_err());
}

#[test]
fn compression_ratio_at_least_3x_vs_raw_postings() {
    // 20,000 dense postings: raw size = 20,000 * (4 + 2) = 120,000 bytes
    let n = 20_000usize;
    let (dense_docs, dense_tfs) = make_dense_postings(n);
    let raw_posting_bytes = n * (std::mem::size_of::<u32>() + std::mem::size_of::<u16>());

    let dvpl_bytes = DeltaVarintPostings::encode(&dense_docs, &dense_tfs).unwrap();
    let dvpl_ratio = (raw_posting_bytes as f64) / (dvpl_bytes.len() as f64);

    // Also measure uniform tf=1 postings (typical inverted index tail)
    let unit_tfs = vec![1u16; n];
    let dvpl_unit_bytes = DeltaVarintPostings::encode(&dense_docs, &unit_tfs).unwrap();
    let dvpl_unit_ratio = (raw_posting_bytes as f64) / (dvpl_unit_bytes.len() as f64);

    // Elias-Fano on dense doc_ids (raw u32 = 80,000 bytes)
    let raw_doc_bytes = n * std::mem::size_of::<u32>();
    let ef_dense = EliasFanoSeq::build(&dense_docs).unwrap();
    let ef_dense_bytes = ef_dense.to_bytes();
    let ef_dense_ratio = (raw_doc_bytes as f64) / (ef_dense_bytes.len() as f64);

    // Front-coded dictionary on 2,100 structured keys
    let mut keys: Vec<Vec<u8>> = Vec::new();
    for p in [
        "babelea::bpack::block_",
        "babelea::index::posting_",
        "babelea::memory::episode_",
        "babelea::overlay::delta_",
        "babelea::retrieve::wand_",
        "entity:org/google/research_",
        "token:utf8/prefix_",
    ] {
        for i in 0..300 {
            keys.push(format!("{p}{i:04}").into_bytes());
        }
    }
    keys.sort();
    let raw_dict_bytes: usize = keys.iter().map(|k| k.len() + 4).sum();
    let dict = FrontCodedDict::build(&keys, DEFAULT_RESTART_INTERVAL).unwrap();
    let dict_bytes = dict.to_bytes();
    let dict_ratio = (raw_dict_bytes as f64) / (dict_bytes.len() as f64);

    eprintln!(
        "MEASURED_RATIOS: dvpl_mixed={dvpl_ratio:.2}x ({} -> {} B), dvpl_unit_tf={dvpl_unit_ratio:.2}x ({} -> {} B), ef_dense={ef_dense_ratio:.2}x ({} -> {} B), fcdt={dict_ratio:.2}x ({} -> {} B)",
        raw_posting_bytes,
        dvpl_bytes.len(),
        raw_posting_bytes,
        dvpl_unit_bytes.len(),
        raw_doc_bytes,
        ef_dense_bytes.len(),
        raw_dict_bytes,
        dict_bytes.len(),
    );

    assert!(
        dvpl_ratio >= 3.0,
        "Expected >= 3.0x compression for mixed-TF DeltaVarintPostings, got {dvpl_ratio:.2}x"
    );
    assert!(
        dvpl_unit_ratio >= 5.0,
        "Expected >= 5.0x compression for unit-TF DeltaVarintPostings, got {dvpl_unit_ratio:.2}x"
    );
    assert!(
        ef_dense_ratio >= 6.0,
        "Expected >= 6.0x compression for dense EliasFanoSeq vs raw u32, got {ef_dense_ratio:.2}x"
    );
    assert!(
        dict_ratio >= 3.0,
        "Expected >= 3.0x compression for FrontCodedDict, got {dict_ratio:.2}x"
    );
}
