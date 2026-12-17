//! Phase 11 (v0.4.0) CLI & MCP integration tests.
//!
//! Covers:
//! - Issue #80: `babelea diff` and `babelea merge`

use babelea::serve::parse_json;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn babelea_bin() -> &'static str {
    env!("CARGO_BIN_EXE_babelea")
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "babelea_v040_p11_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(babelea_bin())
        .args(args)
        .output()
        .expect("spawn babelea binary")
}

fn export_txt_to_bpack(dir: &Path, name: &str, content: &str) -> PathBuf {
    let txt_path = dir.join(format!("{name}.txt"));
    let pack_path = dir.join(format!("{name}.bpack"));
    std::fs::write(&txt_path, content).expect("write input txt");
    let out = run_cli(&[
        "export",
        txt_path.to_str().unwrap(),
        pack_path.to_str().unwrap(),
        "--pack",
        "spec",
    ]);
    assert!(
        out.status.success(),
        "babelea export failed for {name}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    pack_path
}

#[test]
fn cli_help_lists_diff_and_merge() {
    let out = run_cli(&["--help"]);
    assert!(out.status.success(), "babelea --help should exit 0");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("babelea diff <old.bpack> <new.bpack> [--json]"),
        "help must list diff subcommand, got:\n{stdout}"
    );
    assert!(
        stdout.contains("babelea merge <base.bpack> <ours.bpack> <theirs.bpack> -o <out.bpack> [--json]"),
        "help must list merge subcommand, got:\n{stdout}"
    );
}

#[test]
fn cli_diff_outputs_markdown_and_json_for_changes() {
    let dir = temp_dir("diff_basic");
    let old_pack = export_txt_to_bpack(
        &dir,
        "old",
        "Gateway timeout is 30 seconds.\nAlpha service runs in Tokyo.\nLegacy queue is enabled.\n",
    );
    let new_pack = export_txt_to_bpack(
        &dir,
        "new",
        "Gateway timeout is 45 seconds.\nAlpha service runs in Tokyo.\nBeta cache uses Redis.\n",
    );

    // Markdown output
    let md_out = run_cli(&[
        "diff",
        old_pack.to_str().unwrap(),
        new_pack.to_str().unwrap(),
    ]);
    assert!(
        md_out.status.success(),
        "babelea diff failed: {}",
        String::from_utf8_lossy(&md_out.stderr)
    );
    let md_text = String::from_utf8_lossy(&md_out.stdout);
    assert!(
        md_text.contains("# Epistemic Diff Report"),
        "expected markdown header, got:\n{md_text}"
    );
    assert!(
        md_text.contains("ValueAndTemporalShifts") && md_text.contains("AddedFacts"),
        "expected diff sections, got:\n{md_text}"
    );

    // JSON output
    let json_out = run_cli(&[
        "diff",
        old_pack.to_str().unwrap(),
        new_pack.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        json_out.status.success(),
        "babelea diff --json failed: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let json_str = String::from_utf8_lossy(&json_out.stdout);
    let parsed = parse_json(json_str.trim()).expect("diff --json must emit valid JSON");

    let stats = parsed.get("stats").expect("stats object");
    assert_eq!(
        stats.get("unchanged_live_facts").and_then(|v| v.as_f64()),
        Some(1.0),
        "Alpha service fact should be unchanged"
    );
    let added = parsed
        .get("added_facts")
        .and_then(|v| v.as_arr())
        .expect("added_facts array");
    let shifts = parsed
        .get("value_and_temporal_shifts")
        .and_then(|v| v.as_arr())
        .expect("value_and_temporal_shifts array");
    let retracted = parsed
        .get("retracted_facts")
        .and_then(|v| v.as_arr())
        .expect("retracted_facts array");
    assert!(!added.is_empty(), "expected at least one added fact");
    assert!(!retracted.is_empty(), "expected at least one retracted fact");
    assert!(
        !shifts.is_empty(),
        "expected numeric shift for Gateway timeout 30 -> 45, json={json_str}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_merge_clean_three_way_is_zero_retokenize_and_readable_by_inspect_and_query_pack() {
    let dir = temp_dir("merge_clean");
    let base_pack = export_txt_to_bpack(
        &dir,
        "base",
        "Core router listens on port 8080.\nAuth service validates JWT tokens.\n",
    );
    let ours_pack = export_txt_to_bpack(
        &dir,
        "ours",
        "Core router listens on port 8080.\nAuth service validates JWT tokens.\nBilling service runs in Osaka.\n",
    );
    let theirs_pack = export_txt_to_bpack(
        &dir,
        "theirs",
        "Core router listens on port 8080.\nAuth service validates JWT tokens.\nSearch service indexes Rust crates.\n",
    );
    let merged_path = dir.join("merged.bpack");

    let merge_out = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        merged_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        merge_out.status.success(),
        "babelea merge failed: {}",
        String::from_utf8_lossy(&merge_out.stderr)
    );
    assert!(merged_path.is_file(), "merged .bpack must be written");

    let json_str = String::from_utf8_lossy(&merge_out.stdout);
    let parsed = parse_json(json_str.trim()).expect("merge --json must emit valid JSON");
    assert_eq!(
        parsed.get("has_conflicts").and_then(|v| v.as_bool()),
        Some(false)
    );
    let stats = parsed.get("stats").expect("stats object");
    assert_eq!(
        stats.get("bpe_reencodes_performed").and_then(|v| v.as_f64()),
        Some(0.0),
        "3-way merge must perform 0 BPE re-encodes"
    );
    assert_eq!(
        stats.get("merged_live_facts").and_then(|v| v.as_f64()),
        Some(4.0),
        "merged pack should contain 2 base + 1 ours + 1 theirs = 4 facts"
    );

    // Verify with `babelea inspect`
    let inspect_out = run_cli(&["inspect", merged_path.to_str().unwrap()]);
    assert!(
        inspect_out.status.success(),
        "babelea inspect failed on merged pack: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let inspect_txt = String::from_utf8_lossy(&inspect_out.stdout);
    assert!(
        inspect_txt.contains("num_facts: 4"),
        "expected num_facts: 4 in inspect output, got:\n{inspect_txt}"
    );

    // Verify with `babelea query-pack` for both branch additions
    let q_ours = run_cli(&[
        "query-pack",
        merged_path.to_str().unwrap(),
        "Where does Billing service run?",
        "--show-pack",
    ]);
    assert!(q_ours.status.success(), "query-pack (ours) failed");
    assert!(
        String::from_utf8_lossy(&q_ours.stdout).contains("Osaka"),
        "merged pack must answer ours branch fact"
    );

    let q_theirs = run_cli(&[
        "query-pack",
        merged_path.to_str().unwrap(),
        "What does Search service index?",
        "--show-pack",
    ]);
    assert!(q_theirs.status.success(), "query-pack (theirs) failed");
    assert!(
        String::from_utf8_lossy(&q_theirs.stdout).contains("Rust"),
        "merged pack must answer theirs branch fact"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_merge_conflict_reports_deterministic_disputed_by_fork() {
    let dir = temp_dir("merge_conflict");
    let base_pack = export_txt_to_bpack(
        &dir,
        "base",
        "Gateway rate limit is 100 requests.\nCluster region is Osaka.\n",
    );
    let ours_pack = export_txt_to_bpack(
        &dir,
        "ours",
        "Gateway rate limit is 250 requests.\nCluster region is Osaka.\n",
    );
    let theirs_pack = export_txt_to_bpack(
        &dir,
        "theirs",
        "Gateway rate limit is 500 requests.\nCluster region is Osaka.\n",
    );
    let out_a = dir.join("conflict_a.bpack");
    let out_b = dir.join("conflict_b.bpack");

    let run_a = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        out_a.to_str().unwrap(),
        "--json",
    ]);
    let run_b = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        out_b.to_str().unwrap(),
        "--json",
    ]);
    assert!(run_a.status.success() && run_b.status.success());
    assert_eq!(
        run_a.stdout, run_b.stdout,
        "conflict JSON report must be bit-for-bit deterministic"
    );

    let json_str = String::from_utf8_lossy(&run_a.stdout);
    let parsed = parse_json(json_str.trim()).expect("valid JSON");
    assert_eq!(
        parsed.get("has_conflicts").and_then(|v| v.as_bool()),
        Some(true),
        "divergent numeric updates must produce a conflict fork, json={json_str}"
    );
    let forks = parsed
        .get("conflict_forks")
        .and_then(|v| v.as_arr())
        .expect("conflict_forks array");
    assert_eq!(forks.len(), 1);
    assert_eq!(
        forks[0].get("disputed_tag").and_then(|v| v.as_str()),
        Some("DISPUTED_BY")
    );

    // Markdown mode also prints DISPUTED_BY
    let md_run = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        out_a.to_str().unwrap(),
    ]);
    assert!(md_run.status.success());
    let md_txt = String::from_utf8_lossy(&md_run.stdout);
    assert!(
        md_txt.contains("DISPUTED_BY"),
        "markdown merge report must surface DISPUTED_BY, got:\n{md_txt}"
    );

    // Output pack is still valid and inspectable
    let inspect = run_cli(&["inspect", out_a.to_str().unwrap()]);
    assert!(inspect.status.success());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_diff_and_merge_reject_disjoint_pack_names_by_default_and_allow_opt_in() {
    let dir = temp_dir("disjoint_packs");
    let base_txt = dir.join("base.txt");
    let ours_txt = dir.join("ours.txt");
    let theirs_txt = dir.join("theirs.txt");
    std::fs::write(&base_txt, "Router timeout is 30 seconds.\nAlpha node is active.\n").unwrap();
    std::fs::write(&ours_txt, "Alpha node is active.\n").unwrap();
    std::fs::write(&theirs_txt, "Router timeout is 30 seconds.\nAlpha node is active.\n").unwrap();

    // Export WITHOUT --pack so each file gets its own path as pack name.
    let base_pack = dir.join("base.bpack");
    let ours_pack = dir.join("ours.bpack");
    let theirs_pack = dir.join("theirs.bpack");
    for (src, dst) in [
        (&base_txt, &base_pack),
        (&ours_txt, &ours_pack),
        (&theirs_txt, &theirs_pack),
    ] {
        let out = run_cli(&["export", src.to_str().unwrap(), dst.to_str().unwrap()]);
        assert!(out.status.success());
    }

    // Default diff must fail with exit 1 because packs share no pack names.
    let diff_fail = run_cli(&[
        "diff",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
    ]);
    assert_eq!(diff_fail.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&diff_fail.stderr).contains("--allow-disjoint-packs"),
        "stderr should mention --allow-disjoint-packs"
    );

    // Explicit opt-in succeeds.
    let diff_ok = run_cli(&[
        "diff",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        "--allow-disjoint-packs",
        "--json",
    ]);
    assert!(diff_ok.status.success());

    // Default merge must fail with exit 1.
    let merged = dir.join("merged.bpack");
    let merge_fail = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        merged.to_str().unwrap(),
    ]);
    assert_eq!(merge_fail.status.code(), Some(1));
    assert!(!merged.exists(), "failed merge must not create output file");

    // Opt-in merge succeeds.
    let merge_ok = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        merged.to_str().unwrap(),
        "--allow-disjoint-packs",
    ]);
    assert!(merge_ok.status.success());
    assert!(merged.is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_merge_detects_delete_vs_search_alias_update_conflict_and_preserves_update() {
    let dir = temp_dir("delete_vs_alias_conflict");
    let base_bfacts = dir.join("base.bfacts");
    let ours_bfacts = dir.join("ours.bfacts");
    let theirs_bfacts = dir.join("theirs.bfacts");

    std::fs::write(
        &base_bfacts,
        "net\tRouter\t0\t32\tCore router listens on port 8080.\trouter::core router\n\
         net\tAuth\t33\t67\tAuth service validates JWT tokens.\tauth::jwt auth\n",
    )
    .unwrap();
    // `ours` deletes the Router fact.
    std::fs::write(
        &ours_bfacts,
        "net\tAuth\t33\t67\tAuth service validates JWT tokens.\tauth::jwt auth\n",
    )
    .unwrap();
    // `theirs` keeps the Router fact with identical body/title (same FactId) but updates its search alias.
    std::fs::write(
        &theirs_bfacts,
        "net\tRouter\t0\t32\tCore router listens on port 8080.\trouter::edge router\n\
         net\tAuth\t33\t67\tAuth service validates JWT tokens.\tauth::jwt auth\n",
    )
    .unwrap();

    let base_pack = dir.join("base.bpack");
    let ours_pack = dir.join("ours.bpack");
    let theirs_pack = dir.join("theirs.bpack");
    for (src, dst) in [
        (&base_bfacts, &base_pack),
        (&ours_bfacts, &ours_pack),
        (&theirs_bfacts, &theirs_pack),
    ] {
        let out = run_cli(&[
            "export",
            src.to_str().unwrap(),
            dst.to_str().unwrap(),
            "--pack",
            "net",
        ]);
        assert!(
            out.status.success(),
            "export failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let merged_path = dir.join("merged.bpack");
    let merge_out = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        merged_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        merge_out.status.success(),
        "merge failed: {}",
        String::from_utf8_lossy(&merge_out.stderr)
    );
    let json_str = String::from_utf8_lossy(&merge_out.stdout);
    let parsed = parse_json(json_str.trim()).expect("valid JSON");
    assert_eq!(
        parsed.get("has_conflicts").and_then(|v| v.as_bool()),
        Some(true),
        "delete vs search-alias update must raise a conflict fork, json={json_str}"
    );
    let stats = parsed.get("stats").expect("stats");
    assert_eq!(
        stats.get("merged_live_facts").and_then(|v| v.as_f64()),
        Some(2.0),
        "updated Router fact must be preserved until adjudication"
    );

    // The preserved fact should be discoverable via its updated alias `edge router`.
    let qp = run_cli(&[
        "query-pack",
        merged_path.to_str().unwrap(),
        "edge router",
        "--show-pack",
    ]);
    assert!(qp.status.success());
    let qp_out = String::from_utf8_lossy(&qp.stdout);
    assert!(
        qp_out.contains("8080"),
        "merged pack should retain Router fact searchable by updated alias, got:\n{qp_out}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_diff_and_merge_respect_pack_tokenizer_cl100k_naive_and_reject_mismatch() {
    use babelea::bpack::{write_bpack, BuildOptions};
    use babelea::index::Index;
    use babelea::ingest::{ingest_raw_facts, RawFact};
    use babelea::store::Store;
    use babelea::tokenizer::{NaiveTokenizer, PluggableBpeTokenizer};

    let dir = temp_dir("tokenizer_verify");

    let build_with_naive = |path: &Path, text: &str| {
        let mut store = Store::new();
        let mut index = Index::new();
        let raw = vec![RawFact {
            statement: text.to_string(),
            title: None,
            aliases: Vec::new(),
            source_span: (0, text.len()),
            ..Default::default()
        }];
        ingest_raw_facts(&mut store, &mut index, &NaiveTokenizer, &raw, "spec", 20260101);
        write_bpack(path, &store, &index, &NaiveTokenizer, &BuildOptions::default()).unwrap();
    };

    let naive_pack = dir.join("naive.bpack");
    let naive_old = dir.join("naive_old.bpack");
    build_with_naive(&naive_old, "Gateway timeout is 30 seconds.");
    build_with_naive(&naive_pack, "Gateway timeout is 45 seconds.");

    // Mismatched tokenizers (O200k vs Naive) must fail with exit 1 under all feature sets.
    let o200k_pack = export_txt_to_bpack(&dir, "o200k", "Gateway timeout is 30 seconds.\n");
    let diff_o200k_mismatch = run_cli(&[
        "diff",
        o200k_pack.to_str().unwrap(),
        naive_pack.to_str().unwrap(),
    ]);
    assert_eq!(diff_o200k_mismatch.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&diff_o200k_mismatch.stderr).contains("tokenizer mismatch"),
        "stderr should report tokenizer mismatch"
    );

    // When cl100k_base is available (`--features tiktoken` or installed `.bvocab`), verify
    // cl100k_base decoding and cl100k_base vs Naive mismatch rejection too.
    if let Ok(cl100k) = PluggableBpeTokenizer::cl100k_base() {
        let build_with_cl100k = |path: &Path, text: &str| {
            let mut store = Store::new();
            let mut index = Index::new();
            let raw = vec![RawFact {
                statement: text.to_string(),
                title: None,
                aliases: Vec::new(),
                source_span: (0, text.len()),
                ..Default::default()
            }];
            ingest_raw_facts(&mut store, &mut index, &cl100k, &raw, "spec", 20260101);
            write_bpack(path, &store, &index, &cl100k, &BuildOptions::default()).unwrap();
        };
        let cl_old = dir.join("cl_old.bpack");
        let cl_new = dir.join("cl_new.bpack");
        build_with_cl100k(&cl_old, "Gateway timeout is 30 seconds.");
        build_with_cl100k(&cl_new, "Gateway timeout is 45 seconds.");

        let diff_cl = run_cli(&[
            "diff",
            cl_old.to_str().unwrap(),
            cl_new.to_str().unwrap(),
            "--json",
        ]);
        assert!(
            diff_cl.status.success(),
            "cl100k diff failed: {}",
            String::from_utf8_lossy(&diff_cl.stderr)
        );
        let cl_json = String::from_utf8_lossy(&diff_cl.stdout);
        assert!(
            cl_json.contains("Gateway") && cl_json.contains("45"),
            "cl100k_base diff must decode with cl100k_base, got:\n{cl_json}"
        );

        let diff_mismatch = run_cli(&[
            "diff",
            cl_old.to_str().unwrap(),
            naive_pack.to_str().unwrap(),
        ]);
        assert_eq!(diff_mismatch.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&diff_mismatch.stderr).contains("tokenizer mismatch"),
            "stderr should report tokenizer mismatch"
        );
    }

    // Naive vs Naive uses decode-free path (no `<tok:` placeholders).
    let diff_naive = run_cli(&[
        "diff",
        naive_old.to_str().unwrap(),
        naive_pack.to_str().unwrap(),
        "--json",
    ]);
    assert!(diff_naive.status.success());
    let naive_json = String::from_utf8_lossy(&diff_naive.stdout);
    assert!(
        !naive_json.contains("<tok:"),
        "naive diff must use decode-free path without <tok:> placeholders, got:\n{naive_json}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_merge_overwrites_existing_output_atomically_without_leaving_tmp_files() {
    let dir = temp_dir("atomic_overwrite");
    let base_pack = export_txt_to_bpack(&dir, "base", "Alpha service runs in Tokyo.\n");
    let ours_pack = export_txt_to_bpack(
        &dir,
        "ours",
        "Alpha service runs in Tokyo.\nBeta service runs in Osaka.\n",
    );
    let theirs_pack = export_txt_to_bpack(
        &dir,
        "theirs",
        "Alpha service runs in Tokyo.\nGamma service runs in Kyoto.\n",
    );
    let merged_path = dir.join("merged.bpack");

    // First write + keep an open mmap reader to verify atomic inode replacement.
    let first = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        merged_path.to_str().unwrap(),
    ]);
    assert!(first.status.success());
    let old_reader = babelea::bpack::Bpack::open(&merged_path).expect("open first merged pack");
    assert_eq!(old_reader.num_facts(), 3);

    // Overwrite existing output path atomically.
    let second = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        merged_path.to_str().unwrap(),
    ]);
    assert!(second.status.success());
    // Old mmap reader remains valid (inode preserved), and no .tmp.* files remain.
    assert_eq!(old_reader.num_facts(), 3);
    let tmp_files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(tmp_files.is_empty(), "no stray .tmp files should remain");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_help_lists_what_if() {
    let out = run_cli(&["--help"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("babelea what-if <file.bpack> --change <expr|signature>"),
        "help must list what-if subcommand, got:\n{stdout}"
    );
}

#[test]
fn cli_what_if_spec_contradiction_returns_muc_and_is_strictly_read_only() {
    let dir = temp_dir("what_if_spec");
    let pack = export_txt_to_bpack(
        &dir,
        "spec",
        "valve max_pressure <= 10 MPa.\nvalve min_pressure >= 2 MPa.\n",
    );
    let bytes_before = std::fs::read(&pack).expect("read bpack bytes before");

    // JSON output with contradicting counterfactual spec change
    let out_json = run_cli(&[
        "what-if",
        pack.to_str().unwrap(),
        "--change",
        "valve max_pressure >= 15 MPa",
        "--json",
    ]);
    assert!(
        out_json.status.success(),
        "babelea what-if --json failed: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_str = String::from_utf8_lossy(&out_json.stdout);
    let parsed = parse_json(json_str.trim()).expect("what-if --json must emit valid JSON");
    assert_eq!(
        parsed.get("has_violations").and_then(|v| v.as_bool()),
        Some(true),
        "contradicting pressure bound must trigger MUC violation, json={json_str}"
    );
    let mucs = parsed
        .get("violated_mucs")
        .and_then(|v| v.as_arr())
        .expect("violated_mucs array");
    assert!(!mucs.is_empty(), "expected at least one MUC");
    assert_eq!(
        mucs[0].get("verified_minimal").and_then(|v| v.as_bool()),
        Some(true),
        "MUC must be verified minimal"
    );
    let trace = mucs[0]
        .get("trace")
        .and_then(|v| v.as_str())
        .expect("trace string");
    assert!(
        trace.starts_with("[UNSAT "),
        "expected [UNSAT ...] trace, got {trace}"
    );

    // Markdown output
    let out_md = run_cli(&[
        "what-if",
        pack.to_str().unwrap(),
        "--change",
        "valve max_pressure >= 15 MPa",
    ]);
    assert!(out_md.status.success());
    let md_txt = String::from_utf8_lossy(&out_md.stdout);
    assert!(
        md_txt.contains("# Counterfactual What-If Report") && md_txt.contains("[UNSAT "),
        "expected markdown report with UNSAT trace, got:\n{md_txt}"
    );

    // Verify strictly read-only on `<file.bpack>`
    let bytes_after = std::fs::read(&pack).expect("read bpack bytes after");
    assert_eq!(
        bytes_before, bytes_after,
        "babelea what-if must never modify the input .bpack file"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_what_if_signature_mutation_computes_transitive_blast_radius() {
    let dir = temp_dir("what_if_sig");
    let repo_dir = dir.join("repo");
    std::fs::create_dir_all(repo_dir.join("src")).unwrap();
    std::fs::write(
        repo_dir.join("src/valve.rs"),
        "pub fn check_pressure(p: f64) -> bool { p <= 10.0 }\n\
         pub fn handle_valve(p: f64) -> bool { check_pressure(p) }\n\
         #[test]\n\
         fn test_valve_pressure() { assert!(handle_valve(5.0)); }\n",
    )
    .unwrap();

    let pack_path = dir.join("repo.bpack");
    let sync_out = run_cli(&[
        "sync",
        repo_dir.to_str().unwrap(),
        pack_path.to_str().unwrap(),
    ]);
    assert!(
        sync_out.status.success(),
        "babelea sync failed: {}",
        String::from_utf8_lossy(&sync_out.stderr)
    );
    let bytes_before = std::fs::read(&pack_path).unwrap();

    let out = run_cli(&[
        "what-if",
        pack_path.to_str().unwrap(),
        "--change",
        "pub fn check_pressure(p: f64, unit: u8) -> bool",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "babelea what-if signature mutation failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json_str = String::from_utf8_lossy(&out.stdout);
    let parsed = parse_json(json_str.trim()).expect("valid JSON");
    assert_eq!(
        parsed
            .get("signature_breaking_change")
            .and_then(|v| v.as_bool()),
        Some(true),
        "adding a parameter must be flagged as signature_breaking_change, json={json_str}"
    );
    let syms = parsed
        .get("affected_symbols")
        .and_then(|v| v.as_arr())
        .expect("affected_symbols array");
    let names: Vec<&str> = syms
        .iter()
        .filter_map(|s| s.get("qualified").and_then(|v| v.as_str()))
        .collect();
    assert!(
        names.iter().any(|n| n.contains("check_pressure")),
        "expected check_pressure in affected_symbols, got {names:?}"
    );
    assert!(
        names.iter().any(|n| n.contains("handle_valve")),
        "expected caller handle_valve in affected_symbols, got {names:?}"
    );

    let bytes_after = std::fs::read(&pack_path).unwrap();
    assert_eq!(bytes_before, bytes_after);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_what_if_bare_call_edge_does_not_shadow_qualified_rust_definition() {
    let dir = temp_dir("what_if_bare_shadow");
    let src_dir = dir.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::write(
        src_dir.join("valve.rs"),
        "pub fn check_pressure(p: f64) -> bool {\n    p <= 10.0\n}\n\n\
         pub fn handle_valve(p: f64) -> bool {\n    check_pressure(p)\n}\n",
    )
    .unwrap();
    let pack_path = dir.join("code.bpack");
    assert!(run_cli(&["sync", src_dir.to_str().unwrap(), pack_path.to_str().unwrap()]).status.success());

    let same_sig = run_cli(&[
        "what-if",
        pack_path.to_str().unwrap(),
        "--change",
        "pub fn check_pressure(p: f64) -> bool",
        "--json",
    ]);
    assert!(same_sig.status.success());
    let same_json = String::from_utf8_lossy(&same_sig.stdout);
    let parsed_same = parse_json(same_json.trim()).expect("valid JSON");
    assert_eq!(
        parsed_same.get("signature_breaking_change").and_then(|v| v.as_bool()),
        Some(false),
        "identical signature must not be flagged as breaking, json={same_json}"
    );

    let breaking = run_cli(&[
        "what-if",
        pack_path.to_str().unwrap(),
        "--change",
        "pub fn check_pressure(p: f64, unit: u8) -> bool",
        "--json",
    ]);
    assert!(breaking.status.success());
    let brk_json = String::from_utf8_lossy(&breaking.stdout);
    assert!(brk_json.contains("valve::check_pressure") && brk_json.contains("handle_valve"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_what_if_preserves_dotted_spec_identifier_from_txt_export_and_detects_muc() {
    let dir = temp_dir("what_if_dotted_spec");
    let spec_pack = export_txt_to_bpack(
        &dir,
        "spec",
        "valve.max_pressure <= 10 MPa.\nBackup pump stays idle.\n",
    );

    let out = run_cli(&[
        "what-if",
        spec_pack.to_str().unwrap(),
        "--change",
        "valve.max_pressure >= 15 MPa",
        "--json",
    ]);
    assert!(out.status.success());
    let json_str = String::from_utf8_lossy(&out.stdout);
    let parsed = parse_json(json_str.trim()).expect("valid JSON");
    assert_eq!(parsed.get("has_violations").and_then(|v| v.as_bool()), Some(true));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_what_if_handles_over_512_symbols_with_subgraph_selection_and_rejects_overflow() {
    let dir = temp_dir("what_if_over_512");
    let src_dir = dir.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();

    let mut code = String::new();
    for i in 0..560 {
        code.push_str(&format!("pub fn aaa_filler_{i:04}(x: i32) -> i32 {{ x + 1 }}\n"));
    }
    code.push_str("pub fn zzz_target_600(x: i32) -> i32 { x * 2 }\n");
    code.push_str("pub fn zzz_caller_600(x: i32) -> i32 { zzz_target_600(x) }\n");
    std::fs::write(src_dir.join("big.rs"), &code).unwrap();

    let big_pack = dir.join("big.bpack");
    assert!(run_cli(&["sync", src_dir.to_str().unwrap(), big_pack.to_str().unwrap()]).status.success());

    let ok = run_cli(&[
        "what-if",
        big_pack.to_str().unwrap(),
        "--change",
        "pub fn zzz_target_600(x: i32, y: i32) -> i32",
        "--json",
    ]);
    assert!(ok.status.success());
    let ok_json = String::from_utf8_lossy(&ok.stdout);
    assert!(ok_json.contains("zzz_target_600") && ok_json.contains("zzz_caller_600"));

    let chain_dir = dir.join("chain_src");
    std::fs::create_dir_all(&chain_dir).unwrap();
    let mut chain = String::from("pub fn chain_0000(x: i32) -> i32 { x }\n");
    for i in 1..530 {
        chain.push_str(&format!(
            "pub fn chain_{i:04}(x: i32) -> i32 {{ chain_{:04}(x) }}\n",
            i - 1
        ));
    }
    std::fs::write(chain_dir.join("chain.rs"), &chain).unwrap();
    let chain_pack = dir.join("chain.bpack");
    assert!(run_cli(&["sync", chain_dir.to_str().unwrap(), chain_pack.to_str().unwrap()]).status.success());

    let overflow = run_cli(&[
        "what-if",
        chain_pack.to_str().unwrap(),
        "--change",
        "pub fn chain_0000(x: i32, y: i32) -> i32",
        "--json",
    ]);
    assert_eq!(overflow.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&overflow.stderr).contains("512-symbol"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_what_if_analyzes_standalone_python_function_without_call_edges_and_stays_read_only() {
    let dir = temp_dir("what_if_python_readonly");
    let src_dir = dir.join("py_src");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::write(src_dir.join("calc.py"), "def compute(x):\n    return x * 2\n").unwrap();
    let pack_path = dir.join("py.bpack");
    assert!(run_cli(&["sync", src_dir.to_str().unwrap(), pack_path.to_str().unwrap()]).status.success());

    let before_bytes = std::fs::read(&pack_path).unwrap();
    let before_entries: usize = std::fs::read_dir(&dir).unwrap().count();

    let out = run_cli(&[
        "what-if",
        pack_path.to_str().unwrap(),
        "--change",
        "def compute(x, y):",
        "--json",
    ]);
    assert!(out.status.success());
    let json_str = String::from_utf8_lossy(&out.stdout);
    let parsed = parse_json(json_str.trim()).expect("valid JSON");
    assert_eq!(parsed.get("signature_breaking_change").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(std::fs::read(&pack_path).unwrap(), before_bytes);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), before_entries);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_help_lists_verify_proof_and_sigma_bench() {
    let out = run_cli(&["--help"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("babelea verify-proof <proof.bproof> --bsrc <file.bsrc>"),
        "help must list verify-proof, got:\n{stdout}"
    );
    assert!(
        stdout.contains("babelea sigma-bench [--seed N] [--json]"),
        "help must list sigma-bench, got:\n{stdout}"
    );
}

#[test]
fn cli_verify_proof_valid_exits_zero_and_tamper_or_revoked_exits_nonzero() {
    use babelea::bpack::{write_bpack, Bpack, BuildOptions, Tombstone};
    use babelea::index::Index;
    use babelea::ingest::{ingest_raw_facts, RawFact};
    use babelea::serve::bproof::{
        BproofCertificate, BproofIssueParams, BproofSpanInput, BsrcMerkleTree,
        TRUST_TIER_L2_VERIFIED,
    };
    use babelea::store::Store;
    use babelea::tokenizer::NaiveTokenizer;

    let dir = temp_dir("verify_proof");
    let source_text = "Osaka datacenter maintains 99.99% uptime under SLA-2026.\n";
    let bsrc_path = dir.join("source.bsrc");
    std::fs::write(&bsrc_path, source_text.as_bytes()).unwrap();

    // Build a matching .bpack with exact source_span so --bpack verification succeeds
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();
    let raws = vec![RawFact {
        statement: source_text.trim().to_string(),
        source_span: (0, source_text.len()),
        aliases: Vec::new(),
        title: Some("sla.md".to_string()),
        ..Default::default()
    }];
    ingest_raw_facts(&mut store, &mut index, &tok, &raws, "sla", 20400);
    let bpack_path = dir.join("sla.bpack");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let opened = Bpack::open(&bpack_path).unwrap();
    let fact_id = opened.fact_meta_v2(0).unwrap().fact_id_hash;

    let tree = BsrcMerkleTree::build(source_text.as_bytes());
    let cert = BproofCertificate::issue(
        &tree,
        BproofIssueParams::default(),
        &[BproofSpanInput {
            fact_id,
            byte_start: 0,
            byte_len: source_text.len(),
            trust_tier: TRUST_TIER_L2_VERIFIED,
        }],
    )
    .unwrap();
    let proof_bytes = cert.to_bytes();
    let proof_path = dir.join("sla.bproof");
    std::fs::write(&proof_path, &proof_bytes).unwrap();

    // 1. Valid proof without --bpack -> exit 0
    let ok_out = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        ok_out.status.success(),
        "valid proof must exit 0: stdout={} stderr={}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_json = parse_json(String::from_utf8_lossy(&ok_out.stdout).trim()).unwrap();
    assert_eq!(ok_json.get("valid").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        ok_json.get("verified_spans").and_then(|v| v.as_f64()),
        Some(1.0)
    );

    // 2. Valid proof WITH --bpack -> exit 0
    let ok_bpack = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--bpack",
        bpack_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        ok_bpack.status.success(),
        "valid proof with --bpack must exit 0: {}",
        String::from_utf8_lossy(&ok_bpack.stdout)
    );

    // 3. 1-bit tamper on .bsrc -> non-zero exit + reject_reason
    let tampered_bsrc = dir.join("tampered.bsrc");
    let mut bad_src = source_text.as_bytes().to_vec();
    bad_src[0] ^= 0x01;
    std::fs::write(&tampered_bsrc, &bad_src).unwrap();
    let tamper_src_out = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        tampered_bsrc.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        !tamper_src_out.status.success(),
        "1-bit tampered .bsrc must exit non-zero"
    );
    let tamper_src_json =
        parse_json(String::from_utf8_lossy(&tamper_src_out.stdout).trim()).unwrap();
    assert_eq!(
        tamper_src_json.get("valid").and_then(|v| v.as_bool()),
        Some(false)
    );
    assert!(
        tamper_src_json
            .get("reject_reason")
            .and_then(|v| v.as_str())
            .is_some(),
        "must report reject_reason on tampered .bsrc"
    );

    // 4. 1-bit tamper on .bproof -> non-zero exit + reject_reason
    let tampered_proof = dir.join("tampered.bproof");
    let mut bad_proof = proof_bytes.clone();
    let last = bad_proof.len() - 1;
    bad_proof[last] ^= 0x01;
    std::fs::write(&tampered_proof, &bad_proof).unwrap();
    let tamper_proof_out = run_cli(&[
        "verify-proof",
        tampered_proof.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        !tamper_proof_out.status.success(),
        "1-bit tampered .bproof must exit non-zero"
    );
    let tamper_proof_json =
        parse_json(String::from_utf8_lossy(&tamper_proof_out.stdout).trim()).unwrap();
    assert_eq!(
        tamper_proof_json.get("valid").and_then(|v| v.as_bool()),
        Some(false)
    );

    // 5. Revoked (tombstoned) fact in --bpack -> non-zero exit + reject_reason
    let tomb_path = dir.join("sla.bpack.btomb");
    let mut tomb = Tombstone::new(opened.num_facts());
    tomb.mark_dead(0);
    tomb.save_to_path(&tomb_path).unwrap();
    let revoked_out = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--bpack",
        bpack_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        !revoked_out.status.success(),
        "revoked/tombstoned fact in --bpack must exit non-zero"
    );
    let revoked_json = parse_json(String::from_utf8_lossy(&revoked_out.stdout).trim()).unwrap();
    assert_eq!(
        revoked_json.get("valid").and_then(|v| v.as_bool()),
        Some(false)
    );
    assert!(
        revoked_json
            .get("reject_reason")
            .and_then(|v| v.as_str())
            .is_some(),
        "must report reject_reason on revoked proof"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_sigma_bench_outputs_markdown_and_deterministic_json() {
    let md_out = run_cli(&["sigma-bench", "--seed", "20261216"]);
    assert!(
        md_out.status.success(),
        "babelea sigma-bench failed: {}",
        String::from_utf8_lossy(&md_out.stderr)
    );
    let md_txt = String::from_utf8_lossy(&md_out.stdout);
    assert!(
        md_txt.contains("Babelea Sigma 7D Benchmark Report") && md_txt.contains("| 7 |"),
        "expected 7D markdown table, got:\n{md_txt}"
    );

    let json_a = run_cli(&["sigma-bench", "--seed", "20261216", "--json"]);
    let json_b = run_cli(&["sigma-bench", "--seed", "20261216", "--json"]);
    assert!(json_a.status.success() && json_b.status.success());

    let parsed_a = parse_json(String::from_utf8_lossy(&json_a.stdout).trim()).unwrap();
    let parsed_b = parse_json(String::from_utf8_lossy(&json_b.stdout).trim()).unwrap();
    assert_eq!(
        parsed_a.get("num_dimensions").and_then(|v| v.as_f64()),
        Some(7.0)
    );
    assert_eq!(
        parsed_a.get("corpus_digest_hex"),
        parsed_b.get("corpus_digest_hex"),
        "sigma-bench corpus digest must be deterministic for the same seed"
    );
    assert_eq!(
        parsed_a.get("seed").and_then(|v| v.as_f64()),
        Some(20261216.0)
    );
}

#[test]
fn cli_verify_proof_accepts_canonical_bsrc_store_and_detects_out_of_span_tampering() {
    use babelea::bpack::BsrcStore;
    use babelea::serve::bproof::{
        BproofCertificate, BproofIssueParams, BproofSpanInput, BsrcMerkleTree,
        TRUST_TIER_L2_VERIFIED,
    };

    let dir = temp_dir("verify_canonical_bsrc");
    // Make source > 8 KiB (multiple 4 KiB Merkle pages) so page 1 is outside the proven span on page 0.
    let mut source_text = String::from("SLA uptime guarantee is 99.95%.\n");
    while source_text.len() < 9000 {
        source_text.push_str("Padding clause for second merkle page integrity audit.\n");
    }

    // Write canonical BSRC_MAGIC-prefixed `.bsrc` via BsrcStore::write.
    let canonical_bsrc = dir.join("store.bsrc");
    BsrcStore::write(&canonical_bsrc, &source_text).expect("write canonical bsrc");

    // Issue certificate against payload bytes (matching MCP `sigma_rpc`).
    let tree = BsrcMerkleTree::build(source_text.as_bytes());
    let span_len = "SLA uptime guarantee is 99.95%.".len();
    let cert = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            manifest_gen: 7,
            as_of_day: 20400,
            ..BproofIssueParams::default()
        },
        &[BproofSpanInput {
            fact_id: 0xDEAD_BEEF_0000_0001,
            byte_start: 0,
            byte_len: span_len,
            trust_tier: TRUST_TIER_L2_VERIFIED,
        }],
    )
    .expect("build cert");
    let proof_path = dir.join("cert.bproof");
    std::fs::write(&proof_path, cert.to_bytes()).unwrap();

    // 1. Canonical `.bsrc` must verify valid (exit 0) and emit commitment_digest.
    let ok = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        canonical_bsrc.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        ok.status.success(),
        "canonical .bsrc must verify valid, stdout={}, stderr={}",
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );
    let ok_json = String::from_utf8_lossy(&ok.stdout);
    let parsed = parse_json(ok_json.trim()).expect("valid JSON");
    assert_eq!(parsed.get("valid").and_then(|v| v.as_bool()), Some(true));
    let commit_hex = parsed
        .get("commitment_digest")
        .and_then(|v| v.as_str())
        .expect("commitment_digest in JSON")
        .to_string();
    assert_eq!(commit_hex.len(), 64);

    // 2. Tampering with a page OUTSIDE the proven span (byte ~9000) must fail under default full_source_audit.
    let mut tampered_text = source_text.clone();
    let tail_pos = tampered_text.len() - 10;
    tampered_text.replace_range(tail_pos..tail_pos + 5, "XXXXX");
    let tampered_bsrc = dir.join("tampered.bsrc");
    BsrcStore::write(&tampered_bsrc, &tampered_text).expect("write tampered canonical bsrc");

    let fail_tamper = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        tampered_bsrc.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        fail_tamper.status.code(),
        Some(1),
        "out-of-span page tampering must be rejected by default full_source_audit"
    );

    // 3. External commitment / manifest_gen / as_of_day pinning catches tampered certificate attributes.
    let pin_ok = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        canonical_bsrc.to_str().unwrap(),
        "--expected-commitment",
        &commit_hex,
        "--expected-manifest-gen",
        "7",
        "--as-of-day",
        "20400",
    ]);
    assert!(pin_ok.status.success());

    let pin_bad_gen = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        canonical_bsrc.to_str().unwrap(),
        "--expected-manifest-gen",
        "99",
    ]);
    assert_eq!(pin_bad_gen.status.code(), Some(1));

    let pin_bad_commit = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        canonical_bsrc.to_str().unwrap(),
        "--expected-commitment",
        "0000000000000000000000000000000000000000000000000000000000000000",
    ]);
    assert_eq!(pin_bad_commit.status.code(), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_verify_proof_tombstone_validation_and_readonly_dir_without_lock_files() {
    use babelea::bpack::{Bpack, Tombstone};
    use babelea::serve::bproof::{
        BproofCertificate, BproofIssueParams, BproofSpanInput, BsrcMerkleTree,
        TRUST_TIER_L2_VERIFIED,
    };
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("verify_tomb_readonly");
    let src_text = "Router SLA latency <= 15 ms.\n";
    let pack_path = export_txt_to_bpack(&dir, "sla", src_text);
    let bsrc_path = dir.join("sla.bsrc");
    std::fs::write(&bsrc_path, src_text).unwrap();

    let pack = Bpack::open(&pack_path).expect("open pack");
    let fid = pack.fact_meta_v2(0).expect("meta 0").fact_id_hash;
    let (span_s, span_e) = pack.fact_span(0).expect("span 0");

    let tree = BsrcMerkleTree::build(src_text.as_bytes());
    let cert = BproofCertificate::issue(
        &tree,
        BproofIssueParams::default(),
        &[BproofSpanInput {
            fact_id: fid,
            byte_start: span_s,
            byte_len: span_e - span_s,
            trust_tier: TRUST_TIER_L2_VERIFIED,
        }],
    )
    .expect("build cert");
    let proof_path = dir.join("sla.bproof");
    std::fs::write(&proof_path, cert.to_bytes()).unwrap();

    let mut tomb = Tombstone::new(pack.num_facts());
    tomb.mark_dead(0);
    let tomb_path = dir.join("sla.btomb");
    tomb.save_to_path(&tomb_path).unwrap();

    // 1. `--tombstone` without `--bpack` must fail (exit 2).
    let no_bpack = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--tombstone",
        tomb_path.to_str().unwrap(),
    ]);
    assert_eq!(no_bpack.status.code(), Some(2));

    // 2. Explicit `--tombstone` pointing to missing file must fail (exit 1).
    let missing_tomb = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--bpack",
        pack_path.to_str().unwrap(),
        "--tombstone",
        dir.join("does_not_exist.btomb").to_str().unwrap(),
    ]);
    assert_eq!(missing_tomb.status.code(), Some(1));

    // 3. Copy artifacts to a read-only directory (0555) and verify both live & revoked paths without `.lock` writes!
    let ro_dir = dir.join("ro_mount");
    std::fs::create_dir_all(&ro_dir).unwrap();
    let ro_pack = ro_dir.join("sla.bpack");
    let ro_bsrc = ro_dir.join("sla.bsrc");
    let ro_proof = ro_dir.join("sla.bproof");
    let ro_tomb_live = ro_dir.join("empty.btomb");
    let ro_tomb_revoked = ro_dir.join("revoked.btomb");
    std::fs::copy(&pack_path, &ro_pack).unwrap();
    std::fs::copy(&bsrc_path, &ro_bsrc).unwrap();
    std::fs::copy(&proof_path, &ro_proof).unwrap();
    Tombstone::new(pack.num_facts()).save_to_path(&ro_tomb_live).unwrap();
    std::fs::copy(&tomb_path, &ro_tomb_revoked).unwrap();

    #[cfg(unix)]
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();

    let live_ro = run_cli(&[
        "verify-proof",
        ro_proof.to_str().unwrap(),
        "--bsrc",
        ro_bsrc.to_str().unwrap(),
        "--bpack",
        ro_pack.to_str().unwrap(),
        "--tombstone",
        ro_tomb_live.to_str().unwrap(),
    ]);
    let revoked_ro = run_cli(&[
        "verify-proof",
        ro_proof.to_str().unwrap(),
        "--bsrc",
        ro_bsrc.to_str().unwrap(),
        "--bpack",
        ro_pack.to_str().unwrap(),
        "--tombstone",
        ro_tomb_revoked.to_str().unwrap(),
        "--json",
    ]);

    #[cfg(unix)]
    let _ = std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755));

    assert!(
        live_ro.status.success(),
        "read-only mount verification must succeed without creating .lock, stderr={}",
        String::from_utf8_lossy(&live_ro.stderr)
    );
    assert_eq!(
        revoked_ro.status.code(),
        Some(1),
        "revoked fact on read-only mount must be rejected"
    );
    assert!(
        String::from_utf8_lossy(&revoked_ro.stdout).contains("fact_revoked"),
        "expected fact_revoked in JSON output, got:\n{}",
        String::from_utf8_lossy(&revoked_ro.stdout)
    );
    assert!(
        !ro_dir.join("sla.bpack.lock").exists(),
        "verify-proof must never create .lock files"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_tools_list_preserves_16_baseline_and_exposes_sigma_tools_via_tools_call() {
    use babelea::serve::{handle_rpc_line, JsonVal};
    use babelea::{BuildOptions, Index, NaiveTokenizer, OverlayEngine, Store};

    let dir = temp_dir("mcp_sigma");
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();
    let stmt = "Osaka cluster runs Babelea v0.4.0 Sigma.";
    let ids = babelea::ingest::ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[babelea::ingest::RawFact {
            statement: stmt.to_string(),
            source_span: (0, stmt.len()),
            aliases: Vec::new(),
            title: Some("cluster.md".to_string()),
            ..Default::default()
        }],
        "infra",
        20_800,
    );
    let bpack_path = dir.join("cluster.bpack");
    babelea::bpack::write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default())
        .unwrap();

    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();

    // 1. tools/list returns 16 baseline + 4 Sigma = 20 tools
    let list_resp = handle_rpc_line(
        &mut engine,
        &tok,
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
    )
    .expect("tools/list response");
    let list_json = parse_json(&list_resp).unwrap();
    let tools = list_json
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(JsonVal::as_arr)
        .expect("tools array");
    assert!(tools.len() >= 20, "expected at least 16 baseline + 4 Sigma tools, got {}", tools.len());

    let names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(JsonVal::as_str))
        .collect();
    assert_eq!(names[0], "babelea_query");
    assert_eq!(names[15], "babelea_stats");
    assert_eq!(
        &names[16..20],
        &[
            "babelea_issue_proof",
            "babelea_verify_proof",
            "babelea_sigma_capabilities",
            "babelea_sigma_bench",
        ]
    );

    // 2. Call babelea_sigma_capabilities via standard MCP tools/call
    let cap_resp = handle_rpc_line(
        &mut engine,
        &tok,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_sigma_capabilities","arguments":{}}}"#,
    )
    .expect("capabilities response");
    let cap_json = parse_json(&cap_resp).unwrap();
    assert_eq!(
        cap_json
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert!(
        cap_json
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .is_some(),
        "tools/call must return structuredContent for babelea_sigma_capabilities"
    );

    // 3. Call babelea_issue_proof and babelea_verify_proof roundtrip via MCP tools/call
    let issue_req = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"babelea_issue_proof","arguments":{{"bsrc_text":"{stmt}","fact_ids":["{}"]}}}}}}"#,
        ids[0]
    );
    let issue_resp = handle_rpc_line(&mut engine, &tok, &issue_req).expect("issue_proof resp");
    let issue_json = parse_json(&issue_resp).unwrap();
    assert_eq!(
        issue_json
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(false),
        "babelea_issue_proof failed: {issue_resp}"
    );
    let cert_hex = issue_json
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|s| s.get("certificate_hex"))
        .and_then(JsonVal::as_str)
        .expect("certificate_hex in structuredContent");

    let verify_req = format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"babelea_verify_proof","arguments":{{"certificate_hex":"{cert_hex}","bsrc_text":"{stmt}"}}}}}}"#
    );
    let verify_resp = handle_rpc_line(&mut engine, &tok, &verify_req).expect("verify_proof resp");
    let verify_json = parse_json(&verify_resp).unwrap();
    assert_eq!(
        verify_json
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        verify_json
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|s| s.get("valid"))
            .and_then(|v| v.as_bool()),
        Some(true),
        "MCP tools/call verify_proof must validate issued certificate: {verify_resp}"
    );

    // 4. Call babelea_sigma_bench via standard MCP tools/call
    let bench_resp = handle_rpc_line(
        &mut engine,
        &tok,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"babelea_sigma_bench","arguments":{"seed":20261216}}}"#,
    )
    .expect("sigma_bench resp");
    let bench_json = parse_json(&bench_resp).unwrap();
    assert_eq!(
        bench_json
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        bench_json
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|s| s.get("num_dimensions"))
            .and_then(|v| v.as_f64()),
        Some(7.0)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lib_v040_sigma_facade_reexports_are_accessible() {
    let schemas = babelea::sigma::sigma_tool_schemas();
    assert_eq!(schemas.len(), 4);
    assert!(babelea::sigma::is_sigma_rpc_method("babelea_sigma_bench"));
    assert!(babelea::sigma::is_sigma_rpc_method("babelea/sigma_bench"));
    assert_eq!(babelea::sigma::DEFAULT_SIGMA_BENCH_SEED, 0x516A_2026);
    assert_eq!(babelea::sigma::DISPUTED_BY_TAG, "DISPUTED_BY");

    let ws = babelea::sigma::CounterfactualWorkspace::new();
    assert_eq!(ws.symbol_count(), 0);
}
