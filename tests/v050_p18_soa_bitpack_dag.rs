use babelea::bpack::FactMetaV2;
use babelea::soa_compress::{
    bit_word_index_and_offset, crc32_ieee, packed_word_count, trailing_used_bits_in_last_byte,
    BitPackedU32, BitPackedU64, CompressedCsrDag, CsrEdge, DeltaBitPackedU32, DeltaBitPackedU64,
    FactMetaRecord, SoaError, SoaFactMetaTable, DELTA_BLOCK_SIZE,
};

/// Simple deterministic xorshift64* PRNG for reproducible test vectors.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

fn re_crc(mut buf: Vec<u8>) -> Vec<u8> {
    let n = buf.len();
    let crc = crc32_ieee(&buf[..n - 4]);
    buf[n - 4..].copy_from_slice(&crc.to_le_bytes());
    buf
}

#[test]
fn bitpacked_u32_all_required_widths_roundtrip() {
    let widths: &[u8] = &[0, 1, 3, 7, 8, 15, 16, 24, 31, 32];
    let mut rng = Rng::new(0xBEEF_CAFE_1234_5678);

    for &w in widths {
        let max_val: u32 = if w == 0 {
            0
        } else if w == 32 {
            u32::MAX
        } else {
            (1u32 << w) - 1
        };

        // Include boundary values (0 and max_val) plus 137 pseudo-random entries
        // so bit positions cross multiple 64-bit word boundaries.
        let mut values = Vec::with_capacity(139);
        values.push(0);
        values.push(max_val);
        for _ in 0..137 {
            let v = if w == 0 {
                0
            } else if w == 32 {
                rng.next_u64() as u32
            } else {
                (rng.next_u64() as u32) & max_val
            };
            values.push(v);
        }

        let packed = BitPackedU32::from_slice(&values);
        assert_eq!(packed.bit_width(), w, "width mismatch for w={w}");
        assert_eq!(packed.len(), values.len());
        assert_eq!(packed.min_val(), 0);
        for (i, &expected) in values.iter().enumerate() {
            assert_eq!(packed.get(i), Some(expected), "w={w}, idx={i}");
        }
        assert_eq!(packed.get(values.len()), None);

        // Deterministic binary round-trip
        let bytes_a = packed.to_bytes();
        let bytes_b = packed.to_bytes();
        assert_eq!(bytes_a, bytes_b, "non-deterministic serialization for w={w}");

        let decoded = BitPackedU32::from_bytes(&bytes_a).expect("decode must succeed");
        assert_eq!(decoded, packed);
        assert_eq!(decoded.to_vec(), values);
    }
}

#[test]
fn bitpacked_u64_all_required_widths_roundtrip() {
    let widths: &[u8] = &[0, 1, 3, 7, 8, 15, 16, 24, 31, 32, 64];
    let mut rng = Rng::new(0xDEAD_BEEF_9988_7766);

    for &w in widths {
        let max_val: u64 = if w == 0 {
            0
        } else if w == 64 {
            u64::MAX
        } else {
            (1u64 << w) - 1
        };

        let mut values = Vec::with_capacity(139);
        values.push(0);
        values.push(max_val);
        for _ in 0..137 {
            let v = if w == 0 {
                0
            } else if w == 64 {
                rng.next_u64()
            } else {
                rng.next_u64() & max_val
            };
            values.push(v);
        }

        let packed = BitPackedU64::from_slice(&values);
        assert_eq!(packed.bit_width(), w, "width mismatch for w={w}");
        assert_eq!(packed.len(), values.len());
        for (i, &expected) in values.iter().enumerate() {
            assert_eq!(packed.get(i), Some(expected), "w={w}, idx={i}");
        }
        assert_eq!(packed.get(values.len()), None);

        let bytes = packed.to_bytes();
        let decoded = BitPackedU64::from_bytes(&bytes).expect("decode must succeed");
        assert_eq!(decoded, packed);
        assert_eq!(decoded.to_vec(), values);
    }
}

#[test]
fn bitpacked_frame_of_reference_and_empty_edge_cases() {
    // Empty arrays
    let empty32 = BitPackedU32::from_slice(&[]);
    assert!(empty32.is_empty());
    assert_eq!(empty32.bit_width(), 0);
    assert_eq!(empty32.get(0), None);
    assert_eq!(BitPackedU32::from_bytes(&empty32.to_bytes()).unwrap(), empty32);

    let empty64 = BitPackedU64::from_slice(&[]);
    assert!(empty64.is_empty());
    assert_eq!(empty64.get(0), None);
    assert_eq!(BitPackedU64::from_bytes(&empty64.to_bytes()).unwrap(), empty64);

    // Non-zero Frame-of-Reference: all values near 10_000_000_000 -> w = 3 bits
    let base: u64 = 10_000_000_000;
    let vals: Vec<u64> = (0..100).map(|i| base + (i % 8)).collect();
    let packed = BitPackedU64::from_slice(&vals);
    assert_eq!(packed.min_val(), base);
    assert_eq!(packed.bit_width(), 3);
    assert_eq!(packed.payload_byte_len(), (100 * 3usize).div_ceil(8));
    assert_eq!(packed.to_vec(), vals);
    assert_eq!(BitPackedU64::from_bytes(&packed.to_bytes()).unwrap(), packed);

    // Constant non-zero values -> w = 0, payload = 0 bytes
    let consts = vec![0xABCD_1234u32; 512];
    let p_const = BitPackedU32::from_slice(&consts);
    assert_eq!(p_const.bit_width(), 0);
    assert_eq!(p_const.payload_byte_len(), 0);
    assert_eq!(p_const.get(255), Some(0xABCD_1234));
    assert_eq!(BitPackedU32::from_bytes(&p_const.to_bytes()).unwrap(), p_const);
}

#[test]
fn delta_bitpacked_monotone_and_fallback_roundtrip() {
    // Stride-1 monotone across multiple 32-element blocks -> delta bit_width == 0
    let seq: Vec<u64> = (10_000..10_200).collect();
    let d64 = DeltaBitPackedU64::from_slice(&seq);
    assert!(d64.is_delta_encoded());
    assert_eq!(d64.bit_width(), 0);
    for (i, &v) in seq.iter().enumerate() {
        assert_eq!(d64.get(i), Some(v));
    }
    assert_eq!(d64.get(seq.len()), None);
    assert_eq!(DeltaBitPackedU64::from_bytes(&d64.to_bytes()).unwrap(), d64);

    // Variable monotone u32 across exact block boundaries (0, 31, 32, 33, 63, 64, 65)
    let mut acc = 100u32;
    let mut offsets = Vec::with_capacity(100);
    for i in 0..100u32 {
        offsets.push(acc);
        acc += (i % 17) + 3;
    }
    let d32 = DeltaBitPackedU32::from_slice(&offsets);
    assert!(d32.is_delta_encoded());
    assert!(d32.bit_width() <= 5);
    assert_eq!(d32.to_vec(), offsets);
    assert_eq!(DeltaBitPackedU32::from_bytes(&d32.to_bytes()).unwrap(), d32);

    // Non-monotone automatically falls back to Direct FoR bitpack
    let unsorted = vec![500u32, 100, 420, 101, 505];
    let d_fallback = DeltaBitPackedU32::from_slice(&unsorted);
    assert!(!d_fallback.is_delta_encoded());
    assert_eq!(d_fallback.to_vec(), unsorted);
    assert_eq!(
        DeltaBitPackedU32::from_bytes(&d_fallback.to_bytes()).unwrap(),
        d_fallback
    );
}

fn build_realistic_records(n: usize) -> Vec<FactMetaRecord> {
    let mut rng = Rng::new(0x050_1804_2026);
    let mut records = Vec::with_capacity(n);
    let mut token_offset: u32 = 0;
    let mut bsrc_offset: u64 = 0;
    for i in 0..n {
        let token_len = 8 + (rng.next_u64() % 56) as u16;
        let bsrc_len = 40 + (rng.next_u64() % 210) as u32;
        let kind_flags = (rng.next_u64() % 16) as u16;
        let taint_flags = (rng.next_u64() % 4) as u8;
        let role = (rng.next_u64() % 6) as u8;
        let source_pack_id = (rng.next_u64() % 8) as u32;
        let valid_from_day = 19_500 + (rng.next_u64() % 900) as i32;
        let valid_until_day = i32::MAX; // open validity bound

        records.push(FactMetaRecord {
            fact_id: 1_000_000 + i as u64,
            token_offset,
            token_len,
            bsrc_offset,
            bsrc_len,
            kind_flags,
            taint_flags,
            role,
            source_pack_id,
            valid_from_day,
            valid_until_day,
        });

        token_offset += token_len as u32;
        bsrc_offset += bsrc_len as u64;
    }
    records
}

fn build_realistic_dag(num_nodes: usize) -> Vec<Vec<CsrEdge>> {
    let mut rng = Rng::new(0x050_1804_DAC1);
    let mut adj: Vec<Vec<CsrEdge>> = vec![Vec::new(); num_nodes];
    for (u, row) in adj.iter_mut().enumerate() {
        let degree = if u == 0 {
            0
        } else {
            1 + (rng.next_u64() % 5) as usize
        };
        let mut targets = Vec::with_capacity(degree);
        for _ in 0..degree {
            // Premise edges mostly reference nearby earlier facts (DAG locality)
            let span = (u as u64).min(64);
            let back = 1 + (rng.next_u64() % span);
            let target = (u as u64 - back) as u32;
            targets.push(target);
        }
        targets.sort_unstable();
        for target in targets {
            let kind_flags = (rng.next_u64() % 8) as u16;
            row.push(CsrEdge { target, kind_flags });
        }
    }
    adj
}

#[test]
fn soa_fact_meta_table_random_access_equivalence_and_edge_cases() {
    // Empty table
    let empty = SoaFactMetaTable::from_records(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.get(0), None);
    let empty_dec = SoaFactMetaTable::from_bytes(&empty.to_bytes()).unwrap();
    assert_eq!(empty_dec, empty);

    // Extreme values & non-monotone IDs + negative/sentinel days
    let extreme = vec![
        FactMetaRecord {
            fact_id: u64::MAX,
            token_offset: 500,
            token_len: u16::MAX,
            bsrc_offset: 9_000_000_000,
            bsrc_len: u32::MAX,
            kind_flags: u16::MAX,
            taint_flags: u8::MAX,
            role: u8::MAX,
            source_pack_id: u32::MAX,
            valid_from_day: i32::MIN,
            valid_until_day: i32::MAX,
        },
        FactMetaRecord {
            fact_id: 0,
            token_offset: 0,
            token_len: 0,
            bsrc_offset: 0,
            bsrc_len: 0,
            kind_flags: 0,
            taint_flags: 0,
            role: 0,
            source_pack_id: 0,
            valid_from_day: -12_345,
            valid_until_day: 0,
        },
    ];
    let ext_tbl = SoaFactMetaTable::from_records(&extreme);
    let ext_dec = SoaFactMetaTable::from_bytes(&ext_tbl.to_bytes()).unwrap();
    assert_eq!(ext_dec.to_vec(), extreme);

    // Realistic 1,024-record table with random-order O(1) lookup checks
    let records = build_realistic_records(1024);
    let table = SoaFactMetaTable::from_records(&records);
    assert_eq!(table.len(), records.len());

    let bytes1 = table.to_bytes();
    let bytes2 = table.to_bytes();
    assert_eq!(bytes1, bytes2, "SoA serialization must be 100% deterministic");

    let decoded = SoaFactMetaTable::from_bytes(&bytes1).unwrap();
    assert_eq!(decoded.len(), records.len());
    assert_eq!(decoded.get(records.len()), None);

    let mut rng = Rng::new(0x1122_3344_5566_7788);
    for _ in 0..2048 {
        let idx = (rng.next_u64() as usize) % records.len();
        assert_eq!(decoded.get(idx), Some(records[idx]), "mismatch at idx={idx}");
    }
    assert_eq!(decoded.to_vec(), records);
}

#[test]
fn compressed_csr_dag_random_access_equivalence_and_multigraph() {
    // Empty graph
    let empty = CompressedCsrDag::from_adjacency(&[]);
    assert_eq!(empty.num_nodes(), 0);
    assert_eq!(empty.num_edges(), 0);
    assert_eq!(empty.neighbors(0), None);
    assert_eq!(CompressedCsrDag::from_bytes(&empty.to_bytes()).unwrap(), empty);

    // Multi-graph with isolated nodes, parallel edges, unsorted targets, and u32::MAX target
    let multi_adj = vec![
        vec![],
        vec![
            CsrEdge { target: 0, kind_flags: 1 },
            CsrEdge { target: 0, kind_flags: 7 }, // parallel edge
            CsrEdge { target: u32::MAX, kind_flags: 0xFFFF },
        ],
        vec![],
        vec![
            CsrEdge { target: 100, kind_flags: 2 },
            CsrEdge { target: 1, kind_flags: 3 },
            CsrEdge { target: 50, kind_flags: 4 },
        ],
    ];
    let multi = CompressedCsrDag::from_adjacency(&multi_adj);
    let multi_dec = CompressedCsrDag::from_bytes(&multi.to_bytes()).unwrap();
    for (u, expected) in multi_adj.iter().enumerate() {
        assert_eq!(multi_dec.out_degree(u as u32), Some(expected.len()));
        assert_eq!(multi_dec.neighbors(u as u32).as_deref(), Some(expected.as_slice()));
    }
    assert_eq!(multi_dec.neighbors(4), None);

    // from_edges rejects out-of-range source node
    assert_eq!(
        CompressedCsrDag::from_edges(3, &[(3, 0, 1)]),
        Err(SoaError::ValueOutOfRange("edge source node_id"))
    );

    // Realistic 1,024-node premise DAG random-access equivalence
    let adj = build_realistic_dag(1024);
    let dag = CompressedCsrDag::from_adjacency(&adj);
    let bytes1 = dag.to_bytes();
    let bytes2 = dag.to_bytes();
    assert_eq!(bytes1, bytes2, "CSR serialization must be 100% deterministic");

    let decoded = CompressedCsrDag::from_bytes(&bytes1).unwrap();
    assert_eq!(decoded.num_nodes(), adj.len());
    assert_eq!(decoded.num_edges(), adj.iter().map(Vec::len).sum::<usize>());

    let mut rng = Rng::new(0x99AA_BBCC_DDEE_FF00);
    for _ in 0..2048 {
        let u = (rng.next_u64() as usize) % adj.len();
        assert_eq!(decoded.out_degree(u as u32), Some(adj[u].len()));
        assert_eq!(decoded.neighbors(u as u32), Some(adj[u].clone()));
    }
}

#[test]
fn corruption_and_truncation_rejected_fail_closed() {
    let bp32 = BitPackedU32::from_slice(&[10, 15, 22, 31, 40]).to_bytes();
    let bp64 = BitPackedU64::from_slice(&[100, 200, 300, 400]).to_bytes();
    let soa = SoaFactMetaTable::from_records(&build_realistic_records(64)).to_bytes();
    let csr = CompressedCsrDag::from_adjacency(&build_realistic_dag(64)).to_bytes();

    // 1. Truncation on every prefix length
    for cut in 0..bp32.len() {
        assert!(BitPackedU32::from_bytes(&bp32[..cut]).is_err());
    }
    for cut in 0..bp64.len() {
        assert!(BitPackedU64::from_bytes(&bp64[..cut]).is_err());
    }
    for cut in [0, 4, 8, 9, soa.len() / 2, soa.len() - 1] {
        assert!(SoaFactMetaTable::from_bytes(&soa[..cut]).is_err());
    }
    for cut in [0, 4, 8, 9, csr.len() / 2, csr.len() - 1] {
        assert!(CompressedCsrDag::from_bytes(&csr[..cut]).is_err());
    }

    // 2. Trailing garbage bytes rejected
    let mut with_extra = soa.clone();
    with_extra.push(0x00);
    assert!(SoaFactMetaTable::from_bytes(&with_extra).is_err());

    // 3. Single-bit flip in header, payload, and CRC32 rejected
    for &idx in &[0, 4, 6, soa.len() / 2, soa.len() - 1] {
        let mut bad = soa.clone();
        bad[idx] ^= 0x01;
        assert!(SoaFactMetaTable::from_bytes(&bad).is_err());
    }
    for &idx in &[0, 4, 6, csr.len() / 2, csr.len() - 1] {
        let mut bad = csr.clone();
        bad[idx] ^= 0x80;
        assert!(CompressedCsrDag::from_bytes(&bad).is_err());
    }

    // 4. Crafted valid-CRC32 invalid bit_width (> 32 for BP32, > 64 for BP64)
    let mut bad_w32 = bp32.clone();
    // Layout: [0..4] magic, [4] ver, [5] len varint (5), [6..10] min_val, [10] bit_width
    bad_w32[10] = 33;
    assert_eq!(
        BitPackedU32::from_bytes(&re_crc(bad_w32)),
        Err(SoaError::InvalidBitWidth { width: 33, max: 32 })
    );

    let mut bad_w64 = bp64.clone();
    // Layout: [0..4] magic, [4] ver, [5] len varint (4), [6..14] min_val, [14] bit_width
    bad_w64[14] = 65;
    assert_eq!(
        BitPackedU64::from_bytes(&re_crc(bad_w64)),
        Err(SoaError::InvalidBitWidth { width: 65, max: 64 })
    );

    // 5. Crafted valid-CRC32 non-zero padding bits in packed payload
    let mut bad_pad = BitPackedU32::from_slice(&[0, 1, 2]).to_bytes();
    // 3 elements * 2 bits = 6 bits -> top 2 bits of payload byte must be 0
    let payload_byte_idx = bad_pad.len() - 5;
    bad_pad[payload_byte_idx] |= 0x80;
    assert_eq!(
        BitPackedU32::from_bytes(&re_crc(bad_pad)),
        Err(SoaError::CorruptData("non-zero trailing padding bits"))
    );

    // 6. Crafted valid-CRC32 unsupported version
    let mut bad_ver = csr.clone();
    bad_ver[4] = 99;
    assert_eq!(
        CompressedCsrDag::from_bytes(&re_crc(bad_ver)),
        Err(SoaError::UnsupportedVersion(99))
    );
}

#[test]
fn compression_ratio_exceeds_2_5x_vs_aos_fact_meta_v2_and_uncompressed_csr() {
    // Sanity-check FactMetaV2 AoS size baseline is 64 bytes.
    assert_eq!(std::mem::size_of::<FactMetaV2>(), 64);

    let n = 4096usize;
    let records = build_realistic_records(n);
    let adj = build_realistic_dag(n);
    let total_edges: usize = adj.iter().map(Vec::len).sum();

    let soa = SoaFactMetaTable::from_records(&records);
    let soa_bytes = soa.to_bytes();

    let dag = CompressedCsrDag::from_adjacency(&adj);
    let dag_bytes = dag.to_bytes();

    // Uncompressed baselines:
    // - AoS FactMetaV2: 64 bytes/record
    // - Uncompressed CSR: (N + 1) * 4B row_offsets + E * (4B target + 2B kind_flags)
    let aos_raw_bytes = n * std::mem::size_of::<FactMetaV2>();
    let csr_raw_bytes = (n + 1) * 4 + total_edges * (4 + 2);
    let combined_raw_bytes = aos_raw_bytes + csr_raw_bytes;
    let combined_compressed_bytes = soa_bytes.len() + dag_bytes.len();

    let soa_ratio = aos_raw_bytes as f64 / soa_bytes.len() as f64;
    let csr_ratio = csr_raw_bytes as f64 / dag_bytes.len() as f64;
    let combined_ratio = combined_raw_bytes as f64 / combined_compressed_bytes as f64;

    eprintln!(
        "SoA FactMeta (N={n}): raw={}B -> compressed={}B ({:.2}x), bit_widths={:?}",
        aos_raw_bytes,
        soa_bytes.len(),
        soa_ratio,
        soa.column_bit_widths()
    );
    eprintln!(
        "CSR DAG (N={n}, E={total_edges}): raw={}B -> compressed={}B ({:.2}x)",
        csr_raw_bytes,
        dag_bytes.len(),
        csr_ratio
    );
    eprintln!(
        "Combined: raw={}B -> compressed={}B ({:.2}x)",
        combined_raw_bytes, combined_compressed_bytes, combined_ratio
    );

    assert!(
        soa_ratio >= 2.5,
        "SoA compression ratio {soa_ratio:.2}x < 2.5x"
    );
    assert!(
        csr_ratio >= 2.5,
        "CSR DAG compression ratio {csr_ratio:.2}x < 2.5x"
    );
    assert!(
        combined_ratio >= 2.5,
        "Combined compression ratio {combined_ratio:.2}x < 2.5x"
    );
}


/// Helper to strip the 5-byte header (magic + version) and 4-byte trailing CRC32
/// from a serialized `BitPackedU32` / `BitPackedU64` so we can assemble crafted
/// valid-CRC32 `DB32` / `DB64` payloads for adversarial tests.
fn strip_envelope(bytes: &[u8]) -> &[u8] {
    &bytes[5..bytes.len() - 4]
}

fn push_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn wrap_envelope(magic: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + payload.len() + 4);
    out.extend_from_slice(magic);
    out.push(1u8);
    out.extend_from_slice(payload);
    let crc = crc32_ieee(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

#[test]
fn regression_149_1_bit_index_helpers_above_2_pow_32_bits() {
    // Above 2^32 bits (> 512 MiB): len * bit_width overflows 32-bit usize on wasm32,
    // but u64/u128 bit-position arithmetic must remain exact.
    let len_512mib_plus = (1u64 << 27) + 1; // 134_217_729 elements * 32 bits = 2^32 + 32 bits
    assert_eq!(
        packed_word_count(len_512mib_plus, 32).unwrap(),
        ((1u64 << 26) + 1) as usize
    );

    let len_odd = (1u64 << 28) + 3; // 268_435_459 * 23 = 6_174_015_557 bits (> 2^32)
    let expected_words = ((len_odd as u128 * 23).div_ceil(64)) as usize;
    assert_eq!(packed_word_count(len_odd, 23).unwrap(), expected_words);

    // Exact 2^32-bit boundary and above
    assert_eq!(
        bit_word_index_and_offset(1u64 << 27, 32).unwrap(),
        ((1u64 << 26) as usize, 0)
    );
    let idx_large = 200_000_000u64;
    let bit_pos_large = (idx_large as u128) * 33; // 6_600_000_000 > u32::MAX
    assert_eq!(
        bit_word_index_and_offset(idx_large, 33).unwrap(),
        ((bit_pos_large / 64) as usize, (bit_pos_large % 64) as u32)
    );

    // Trailing padding bit remainder never multiplies total bits in usize
    for &(len, bw) in &[
        (0u64, 0u8),
        (len_512mib_plus, 32),
        (len_odd, 23),
        ((1u64 << 30) + 5, 7),
        (u64::MAX, 63),
    ] {
        let expected = (((len as u128) * (bw as u128)) % 8) as u8;
        assert_eq!(
            trailing_used_bits_in_last_byte(len, bw),
            expected,
            "mismatch for len={len}, bw={bw}"
        );
    }
}

#[test]
fn regression_149_2_bitpacked_u32_and_u64_min_plus_delta_overflow_rejected() {
    // --- BitPackedU32 ---
    // Start from a valid BitPackedU32 with deltas [0, 3, 1] (bit_width = 2) and min_val = 0,
    // then patch min_val to u32::MAX - 2 so min_val + 3 overflows u32::MAX, with valid CRC32.
    let mut bp32_overflow = BitPackedU32::from_slice(&[0, 3, 1]).to_bytes();
    // Layout: [0..4] BP32, [4] ver, [5] len=3, [6..10] min_val, [10] bit_width=2, [11..] packed
    bp32_overflow[6..10].copy_from_slice(&(u32::MAX - 2).to_le_bytes());
    assert_eq!(
        BitPackedU32::from_bytes(&re_crc(bp32_overflow)),
        Err(SoaError::CorruptData(
            "BitPackedU32 min_val + delta overflow"
        ))
    );

    // Boundary check: min_val = u32::MAX - 2 with deltas [0, 2, 1] hits u32::MAX exactly -> OK.
    let mut bp32_exact_max = BitPackedU32::from_slice(&[0, 2, 1]).to_bytes();
    bp32_exact_max[6..10].copy_from_slice(&(u32::MAX - 2).to_le_bytes());
    let dec32 = BitPackedU32::from_bytes(&re_crc(bp32_exact_max)).expect("exact u32::MAX must pass");
    assert_eq!(dec32.to_vec(), vec![u32::MAX - 2, u32::MAX, u32::MAX - 1]);

    // --- BitPackedU64 ---
    // Start from deltas [0, 6, 1] (bit_width = 3) and patch min_val to u64::MAX - 5 -> overflow.
    let mut bp64_overflow = BitPackedU64::from_slice(&[0, 6, 1]).to_bytes();
    // Layout: [0..4] BP64, [4] ver, [5] len=3, [6..14] min_val, [14] bit_width=3, [15..] packed
    bp64_overflow[6..14].copy_from_slice(&(u64::MAX - 5).to_le_bytes());
    assert_eq!(
        BitPackedU64::from_bytes(&re_crc(bp64_overflow)),
        Err(SoaError::CorruptData(
            "BitPackedU64 min_val + delta overflow"
        ))
    );

    // Boundary check: min_val = u64::MAX - 5 with deltas [0, 5, 1] hits u64::MAX exactly -> OK.
    let mut bp64_exact_max = BitPackedU64::from_slice(&[0, 5, 1]).to_bytes();
    bp64_exact_max[6..14].copy_from_slice(&(u64::MAX - 5).to_le_bytes());
    let dec64 = BitPackedU64::from_bytes(&re_crc(bp64_exact_max)).expect("exact u64::MAX must pass");
    assert_eq!(dec64.to_vec(), vec![u64::MAX - 5, u64::MAX, u64::MAX - 4]);
}

#[test]
fn regression_149_3_delta_u32_and_u64_overflow_and_non_monotone_rejected() {
    // 1. DeltaBitPackedU32 intra-block overflow (variable deltas, bit_width > 0)
    {
        let bases = BitPackedU32::from_slice(&[u32::MAX - 4]).to_bytes();
        let deltas = BitPackedU32::from_slice(&[1, 2, 3]).to_bytes(); // sum = 6 > 4
        let mut payload = vec![1u8]; // mode = MonotoneDelta
        push_varint_u64(4, &mut payload);
        payload.extend_from_slice(strip_envelope(&bases));
        payload.extend_from_slice(strip_envelope(&deltas));
        let frame = wrap_envelope(b"DB32", &payload);
        assert_eq!(
            DeltaBitPackedU32::from_bytes(&frame),
            Err(SoaError::CorruptData(
                "DeltaBitPackedU32 intra-block overflow"
            ))
        );
    }

    // 2. DeltaBitPackedU32 intra-block overflow (constant deltas, bit_width == 0)
    {
        let bases = BitPackedU32::from_slice(&[u32::MAX - 2]).to_bytes();
        let deltas = BitPackedU32::from_slice(&[1, 1, 1]).to_bytes(); // sum = 3 > 2
        let mut payload = vec![1u8];
        push_varint_u64(4, &mut payload);
        payload.extend_from_slice(strip_envelope(&bases));
        payload.extend_from_slice(strip_envelope(&deltas));
        let frame = wrap_envelope(b"DB32", &payload);
        assert_eq!(
            DeltaBitPackedU32::from_bytes(&frame),
            Err(SoaError::CorruptData(
                "DeltaBitPackedU32 intra-block overflow"
            ))
        );
    }

    // 3. DeltaBitPackedU32 cross-block non-monotonicity (block 0 ends at 131 > block 1 base 120)
    {
        let len = DELTA_BLOCK_SIZE + 1; // 2 blocks: 31 deltas in block 0, 0 in block 1
        let bases = BitPackedU32::from_slice(&[100, 120]).to_bytes();
        let deltas = BitPackedU32::from_slice(&[1u32; DELTA_BLOCK_SIZE - 1]).to_bytes();
        let mut payload = vec![1u8];
        push_varint_u64(len as u64, &mut payload);
        payload.extend_from_slice(strip_envelope(&bases));
        payload.extend_from_slice(strip_envelope(&deltas));
        let frame = wrap_envelope(b"DB32", &payload);
        assert_eq!(
            DeltaBitPackedU32::from_bytes(&frame),
            Err(SoaError::CorruptData(
                "DeltaBitPackedU32 non-monotone block boundary"
            ))
        );
    }

    // 4. DeltaBitPackedU32 cross-block non-monotonicity with identical bases (bit_width == 0 fast path)
    {
        let len = DELTA_BLOCK_SIZE + 1;
        let bases = BitPackedU32::from_slice(&[100, 100]).to_bytes();
        let deltas = BitPackedU32::from_slice(&[1u32; DELTA_BLOCK_SIZE - 1]).to_bytes();
        let mut payload = vec![1u8];
        push_varint_u64(len as u64, &mut payload);
        payload.extend_from_slice(strip_envelope(&bases));
        payload.extend_from_slice(strip_envelope(&deltas));
        let frame = wrap_envelope(b"DB32", &payload);
        assert_eq!(
            DeltaBitPackedU32::from_bytes(&frame),
            Err(SoaError::CorruptData(
                "DeltaBitPackedU32 non-monotone block boundary"
            ))
        );
    }

    // 5. DeltaBitPackedU64 intra-block overflow (variable deltas)
    {
        let bases = BitPackedU64::from_slice(&[u64::MAX - 4]).to_bytes();
        let deltas = BitPackedU64::from_slice(&[1, 2, 3]).to_bytes();
        let mut payload = vec![1u8];
        push_varint_u64(4, &mut payload);
        payload.extend_from_slice(strip_envelope(&bases));
        payload.extend_from_slice(strip_envelope(&deltas));
        let frame = wrap_envelope(b"DB64", &payload);
        assert_eq!(
            DeltaBitPackedU64::from_bytes(&frame),
            Err(SoaError::CorruptData(
                "DeltaBitPackedU64 intra-block overflow"
            ))
        );
    }

    // 6. DeltaBitPackedU64 cross-block non-monotonicity (block 0 ends at 1_000_031 > 1_000_020)
    {
        let len = DELTA_BLOCK_SIZE + 1;
        let bases = BitPackedU64::from_slice(&[1_000_000, 1_000_020]).to_bytes();
        let deltas = BitPackedU64::from_slice(&[1u64; DELTA_BLOCK_SIZE - 1]).to_bytes();
        let mut payload = vec![1u8];
        push_varint_u64(len as u64, &mut payload);
        payload.extend_from_slice(strip_envelope(&bases));
        payload.extend_from_slice(strip_envelope(&deltas));
        let frame = wrap_envelope(b"DB64", &payload);
        assert_eq!(
            DeltaBitPackedU64::from_bytes(&frame),
            Err(SoaError::CorruptData(
                "DeltaBitPackedU64 non-monotone block boundary"
            ))
        );
    }
}

#[test]
fn adversarial_crafted_headers_fail_closed_without_oom_or_dos() {
    // 1. Huge num_nodes in from_edges fails closed instead of OOM-panicking
    assert_eq!(
        CompressedCsrDag::from_edges(usize::MAX, &[]),
        Err(SoaError::CorruptData("num_nodes allocation failed"))
    );

    // 2. Crafted valid-CRC32 BP32 claiming len = u64::MAX with bit_width = 1 fails closed
    {
        let mut payload = Vec::new();
        push_varint_u64(u64::MAX, &mut payload);
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.push(1u8); // bit_width = 1
        let frame = wrap_envelope(b"BP32", &payload);
        assert!(BitPackedU32::from_bytes(&frame).is_err());
    }

    // 3. Crafted tiny DB32 with len = 1_000_000_000 and bit_width = 0 non-monotone deltas
    //    must reject in O(1) without spinning 1B iterations.
    {
        let len: u64 = 1_000_000_000;
        let expected_blocks = len.div_ceil(DELTA_BLOCK_SIZE as u64);
        let expected_deltas = len - expected_blocks;
        let mut payload = vec![1u8]; // mode = MonotoneDelta
        push_varint_u64(len, &mut payload);
        // block_bases: len = expected_blocks, min_val = 0, bit_width = 0
        push_varint_u64(expected_blocks, &mut payload);
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.push(0u8);
        // deltas: len = expected_deltas, min_val = 1, bit_width = 0
        push_varint_u64(expected_deltas, &mut payload);
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.push(0u8);
        let frame = wrap_envelope(b"DB32", &payload);
        assert_eq!(
            DeltaBitPackedU32::from_bytes(&frame),
            Err(SoaError::CorruptData(
                "DeltaBitPackedU32 non-monotone block boundary"
            ))
        );
    }
}
