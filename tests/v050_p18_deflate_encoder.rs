//! Integration tests for `babelea::ingest::media_deflate_enc`
//! (Worker 1, Issue #142: zero-dependency deterministic RFC 1951 Deflate &
//! RFC 1950 Zlib encoder).

use babelea::ingest::media_deflate_enc::{
    adler32, crc32, deflate_raw, deflate_raw_with_config, deflate_zlib, deflate_zlib_with_config,
    inflate_raw, inflate_zlib, DeflateConfig, DeflateError,
};

/// Deterministic SplitMix64 PRNG for reproducible incompressible byte streams.
fn deterministic_random_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        for b in z.to_le_bytes() {
            if out.len() == len {
                break;
            }
            out.push(b);
        }
    }
    out
}

/// Builds a realistic repetitive Markdown + LaTeX + English technical document.
fn sample_markdown_latex_doc() -> Vec<u8> {
    let section = r#"# Babelea Deterministic Knowledge Layer — Technical Specification

## Section 1: Invariant Guarantees and Epistemic Provenance

Every fact ingested into the deterministic knowledge layer is normalized,
tokenized into canonical token space, and indexed with strict provenance
metadata. The retrieval pipeline computes deterministic surprisal scores
over token neighborhoods without relying on stochastic sampling or external
network services.

```latex
\begin{equation}
  S(f \mid Q) = -\sum_{t \in T(f) \cap T(Q)} \log_2 P_{\text{corpus}}(t)
  + \lambda \cdot \mathrm{BridgeScore}(f, Q)
\end{equation}
```

### Subsection 1.1: RFC 1951 / RFC 1950 Framing Rules

- Compression method `CM = 8` (Deflate) with 32 KiB sliding window (`CINFO = 7`).
- Fixed Huffman coding (`BTYPE = 01`) with deterministic LZ77 hash chains.
- Automatic fallback to uncompressed stored blocks (`BTYPE = 00`) whenever
  a block is incompressible so output never exceeds stored-block overhead.
- Trailing big-endian Adler-32 checksum verified on every Zlib inflate call.

| Parameter | Default | Description |
| :--- | ---: | :--- |
| `max_chain_len` | 64 | Maximum hash-chain entries inspected per byte |
| `min_match` | 3 | Minimum LZ77 back-reference length in bytes |
| `max_block_bytes` | 65535 | Maximum uncompressed bytes per Deflate block |

"#;

    let mut doc = String::with_capacity(section.len() * 24);
    for i in 1..=24 {
        doc.push_str(&format!("<!-- Chapter {i:02} -->\n"));
        doc.push_str(section);
    }
    doc.into_bytes()
}

/// Builds a realistic UTF-8 Japanese + bilingual Markdown document.
fn sample_japanese_utf8_doc() -> Vec<u8> {
    let paragraph = concat!(
        "## バベレア決定論的知識レイヤー仕様書（日本語版）\n",
        "バベレア（Babelea）は、外部クレート依存ゼロ・完全決定論的な知識グラフおよび",
        "圧縮ストレージ層を提供します。日本語テキスト（ひらがな・カタカナ・漢字）や",
        "絵文字（🔍📦✅）を含む任意の UTF-8 バイト列を、ビット単位で厳密に往復圧縮・展開できます。\n",
        "スライドウィンドウ長は 32,768 バイト、最小一致長は 3 バイト、最大一致長は 258 バイトです。\n\n"
    );
    let mut out = String::with_capacity(paragraph.len() * 30);
    for i in 1..=30 {
        out.push_str(&format!("第{i}節: "));
        out.push_str(paragraph);
    }
    out.into_bytes()
}

fn assert_round_trip(data: &[u8], label: &str) {
    let max_out = data.len().saturating_add(1024);

    let raw = deflate_raw(data);
    let decoded_raw = inflate_raw(&raw, max_out)
        .unwrap_or_else(|e| panic!("inflate_raw failed for {label}: {e}"));
    assert_eq!(
        decoded_raw, data,
        "raw round-trip mismatch for {label} (len={})",
        data.len()
    );

    let zlib = deflate_zlib(data);
    let decoded_zlib = inflate_zlib(&zlib, max_out)
        .unwrap_or_else(|e| panic!("inflate_zlib failed for {label}: {e}"));
    assert_eq!(
        decoded_zlib, data,
        "zlib round-trip mismatch for {label} (len={})",
        data.len()
    );
}

#[test]
fn round_trip_empty_and_single_byte_inputs() {
    assert_round_trip(b"", "empty");

    for b in 0u8..=255 {
        assert_round_trip(&[b], &format!("single_byte_{b:#04x}"));
    }
}

#[test]
fn round_trip_boundary_sizes() {
    let sizes = [
        2, 3, 4, 5, 15, 16, 255, 256, 257, 258, 259, 1024, 4096, 32_767, 32_768, 32_769, 65_534,
        65_535, 65_536, 65_537, 131_072, 150_000,
    ];

    for &size in &sizes {
        // Structured repeating pattern with varying offsets to exercise
        // cross-block and 32 KiB window boundary back-references.
        let mut buf = Vec::with_capacity(size);
        let pattern = b"Babelea-RFC1951-boundary-check-0123456789abcdef\n";
        while buf.len() < size {
            let rem = size - buf.len();
            let take = rem.min(pattern.len());
            buf.extend_from_slice(&pattern[..take]);
        }
        assert_round_trip(&buf, &format!("boundary_pattern_{size}"));
    }
}

#[test]
fn round_trip_overlapping_rle_runs() {
    // Distance 1, 2, 3, and 7 overlapping matches across >64 KiB.
    let all_zeros = vec![0u8; 100_000];
    assert_round_trip(&all_zeros, "rle_zeros_100k");

    let raw_zeros = deflate_raw(&all_zeros);
    let ratio = raw_zeros.len() as f64 / all_zeros.len() as f64;
    println!("[ratio] rle_zeros_100k: input={}B raw={}B ({ratio:.4}x)", all_zeros.len(), raw_zeros.len());
    assert!(
        ratio < 0.02,
        "expected extreme compression on 100 KiB zeros, got ratio {ratio:.4}"
    );

    let mut period2 = Vec::with_capacity(70_000);
    for i in 0..70_000 {
        period2.push(if i % 2 == 0 { 0xAA } else { 0x55 });
    }
    assert_round_trip(&period2, "rle_period2_70k");

    let mut period3 = Vec::with_capacity(70_000);
    for i in 0..70_000 {
        period3.push(b"XYZ"[i % 3]);
    }
    assert_round_trip(&period3, "rle_period3_70k");
}

#[test]
fn round_trip_utf8_japanese_and_compression_ratio() {
    let data = sample_japanese_utf8_doc();
    assert_round_trip(&data, "utf8_japanese_doc");

    let raw = deflate_raw(&data);
    let zlib = deflate_zlib(&data);
    let raw_ratio = raw.len() as f64 / data.len() as f64;
    let zlib_ratio = zlib.len() as f64 / data.len() as f64;
    println!("[ratio] utf8_japanese_doc: input={}B raw={}B ({raw_ratio:.4}x) zlib={}B ({zlib_ratio:.4}x)", data.len(), raw.len(), zlib.len());

    assert!(
        raw_ratio <= 0.45,
        "expected raw ratio <= 0.45 on repetitive UTF-8/Japanese doc, got {raw_ratio:.4} ({} -> {})",
        data.len(),
        raw.len()
    );
    assert!(
        zlib_ratio <= 0.45,
        "expected zlib ratio <= 0.45 on repetitive UTF-8/Japanese doc, got {zlib_ratio:.4} ({} -> {})",
        data.len(),
        zlib.len()
    );
}

#[test]
fn round_trip_markdown_latex_doc_and_compression_ratio() {
    let data = sample_markdown_latex_doc();
    assert_round_trip(&data, "markdown_latex_doc");

    let raw = deflate_raw(&data);
    let zlib = deflate_zlib(&data);
    let raw_ratio = raw.len() as f64 / data.len() as f64;
    let zlib_ratio = zlib.len() as f64 / data.len() as f64;
    println!("[ratio] markdown_latex_doc: input={}B raw={}B ({raw_ratio:.4}x) zlib={}B ({zlib_ratio:.4}x)", data.len(), raw.len(), zlib.len());

    assert!(
        raw_ratio <= 0.45,
        "expected raw ratio <= 0.45 on Markdown/LaTeX doc, got {raw_ratio:.4} ({} -> {})",
        data.len(),
        raw.len()
    );
    assert!(
        zlib_ratio <= 0.45,
        "expected zlib ratio <= 0.45 on Markdown/LaTeX doc, got {zlib_ratio:.4} ({} -> {})",
        data.len(),
        zlib.len()
    );
}

#[test]
fn incompressible_random_data_falls_back_to_stored_blocks() {
    let sizes = [64, 1024, 16_384, 65_535, 65_536, 140_000];
    for &size in &sizes {
        let data = deterministic_random_bytes(size, 0xCAFE_BABE_1234_5678 ^ size as u64);
        assert_round_trip(&data, &format!("random_{size}"));

        let num_blocks = size.div_ceil(usize::from(u16::MAX));
        let max_raw_len = size + num_blocks * 5;
        let max_zlib_len = max_raw_len + 6; // 2-byte header + 4-byte Adler-32 trailer

        let raw = deflate_raw(&data);
        let zlib = deflate_zlib(&data);

        assert!(
            raw.len() <= max_raw_len,
            "raw deflate expanded incompressible random data ({size} B) beyond stored-block bound: got {}, max {max_raw_len}",
            raw.len()
        );
        assert!(
            zlib.len() <= max_zlib_len,
            "zlib deflate expanded incompressible random data ({size} B) beyond stored-block bound: got {}, max {max_zlib_len}",
            zlib.len()
        );
    }
}

#[test]
fn mixed_compressible_and_incompressible_multi_block_alignment() {
    // Alternates incompressible and compressible 4 KiB blocks so Fixed Huffman
    // and Stored blocks transition at arbitrary bit offsets.
    let cfg = DeflateConfig {
        max_chain_len: 64,
        min_match: 3,
        max_block_bytes: 4096,
    };

    let mut payload = Vec::new();
    payload.extend_from_slice(&deterministic_random_bytes(4096, 0x1111_2222));
    payload.extend_from_slice(&vec![b'Z'; 4096]);
    payload.extend_from_slice(&deterministic_random_bytes(4096, 0x3333_4444));
    payload.extend_from_slice(&sample_markdown_latex_doc()[..4096]);
    payload.extend_from_slice(&deterministic_random_bytes(1337, 0x5555_6666));

    let raw = deflate_raw_with_config(&payload, &cfg);
    let dec_raw = inflate_raw(&raw, payload.len()).expect("mixed raw inflate");
    assert_eq!(dec_raw, payload);

    let zlib = deflate_zlib_with_config(&payload, &cfg);
    let dec_zlib = inflate_zlib(&zlib, payload.len()).expect("mixed zlib inflate");
    assert_eq!(dec_zlib, payload);
}

#[test]
fn determinism_two_runs_produce_identical_bytes() {
    let inputs: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("markdown_latex", sample_markdown_latex_doc()),
        ("japanese_utf8", sample_japanese_utf8_doc()),
        ("random_70k", deterministic_random_bytes(70_000, 0xDEAD_BEEF)),
    ];

    for (name, data) in inputs {
        let raw_a = deflate_raw(&data);
        let raw_b = deflate_raw(&data);
        assert_eq!(raw_a, raw_b, "non-deterministic deflate_raw output on {name}");

        let zlib_a = deflate_zlib(&data);
        let zlib_b = deflate_zlib(&data);
        assert_eq!(
            zlib_a, zlib_b,
            "non-deterministic deflate_zlib output on {name}"
        );
    }
}

#[test]
fn custom_deflate_configs_round_trip_and_clamp_safely() {
    let data = sample_markdown_latex_doc();
    let configs = [
        DeflateConfig::default(),
        DeflateConfig {
            max_chain_len: 0,
            min_match: 3,
            max_block_bytes: 8192,
        },
        DeflateConfig {
            max_chain_len: 8,
            min_match: 0, // clamped to 3
            max_block_bytes: 0, // clamped to 1
        },
        DeflateConfig {
            max_chain_len: 128,
            min_match: 6,
            max_block_bytes: 16_384,
        },
        DeflateConfig {
            max_chain_len: 32,
            min_match: 500, // clamped to 258
            max_block_bytes: 200_000, // clamped to 65_535
        },
    ];

    for (idx, cfg) in configs.iter().enumerate() {
        // Use a smaller slice when max_block_bytes == 0 (clamped to 1) so the test stays fast.
        let slice = if cfg.max_block_bytes == 0 {
            &data[..512]
        } else {
            &data[..]
        };

        let raw = deflate_raw_with_config(slice, cfg);
        let dec_raw = inflate_raw(&raw, slice.len())
            .unwrap_or_else(|e| panic!("config[{idx}] raw inflate failed: {e}"));
        assert_eq!(dec_raw, slice, "config[{idx}] raw round-trip mismatch");

        let zlib = deflate_zlib_with_config(slice, cfg);
        let dec_zlib = inflate_zlib(&zlib, slice.len())
            .unwrap_or_else(|e| panic!("config[{idx}] zlib inflate failed: {e}"));
        assert_eq!(dec_zlib, slice, "config[{idx}] zlib round-trip mismatch");
    }
}

#[test]
fn reused_checksums_and_zlib_trailer_validation() {
    let data = b"The quick brown fox jumps over the lazy dog";
    assert_eq!(crc32(data), 0x414F_A339);
    assert_eq!(adler32(data), 0x5BDC_0FDA);

    let mut zlib = deflate_zlib(data);
    let last = zlib.len() - 1;
    zlib[last] ^= 0x01; // corrupt Adler-32 trailer
    let err = inflate_zlib(&zlib, data.len()).expect_err("corrupted trailer must fail");
    assert!(
        matches!(err, DeflateError::ChecksumMismatch { .. }),
        "expected ChecksumMismatch, got {err:?}"
    );
}
