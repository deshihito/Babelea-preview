//! Phase 17 (`#131`): Zero-dependency MCP / JSON-RPC 2.0 multimodal tools with
//! strict bound-directory path confinement, `.bsrc` (`BSRM`) media span metadata
//! inspection, cross-modal WAND / `.bfmi` search, and offline `.bproof` Merkle
//! verification.
//!
//! Exposed JSON-RPC / MCP handlers:
//! - `babelea_ingest_media` / `babelea/ingest_media`
//! - `babelea_query_media` / `babelea/query_media`
//! - `babelea_get_media_meta` / `babelea/get_media_meta`

use super::bproof::{
    hash256, hex_decode, hex_encode, hex_encode_32, verify_bproof_offline, BproofCertificate,
    BproofIssueParams, BproofSpanInput, BproofVerifyContext, BsrcMerkleTree,
    TRUST_TIER_L1_CORROBORATED,
};
use super::infinite_rpc::open_confined_pack_context;
use super::{
    current_utc_day, normalize_for_compare, obj, parse_optional_day_arg, read_file_capped,
    tool_schema, JsonVal, MAX_BPROOF_FILE_BYTES, MAX_TOP_K,
};
use crate::atomize::bfmi::BfmiIndex;
use crate::bpack::{
    compile_to_bytes, merge_bpacks, write_atomic_bytes, write_bpack, Bpack, BsrcStore,
    BuildOptions, FLAG_SPAN_LEN_OVERFLOW,
};
use crate::fact::{Fact, FactId, FactKind, SourceRef, TokenBlock, TokenId};
use crate::index::Index;
use crate::ingest::media_png::{png_to_visual_tokens_with_max_pixels, PNG_SIGNATURE};
use crate::ingest::media_raster::raster_to_visual_tokens_with_max_pixels;
use crate::ingest::media_wav::{decode_wav_with_options, WavDecodeOptions};
use crate::ingest::vq_ndjson::parse_vq_ndjson_stream;
use crate::overlay::OverlayEngine;
use crate::store::Store;
use crate::tokenizer::acoustic_rvq::encode_pcm_stream;
use crate::tokenizer::multimodal::{
    encode_bsrc_media_anchor, encode_rgb_image_patches, ModalityPlane, BSRC_MEDIA_REF,
    EXTERNAL_VQ_BASE, EXTERNAL_VQ_DEFAULT_SLOTS, EXT_VQ_END, EXT_VQ_START, MODALITY_SENTINEL,
    U24_TOKEN_MAX,
};
use crate::tokenizer::Tokenizer;
use std::path::{Component, Path, PathBuf};

/// Maximum decoded binary media payload accepted via JSON-RPC (`4 MiB`).
pub const MAX_MEDIA_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

/// Maximum UTF-8 caption length accepted by `babelea_ingest_media` / `babelea_query_media`.
pub const MAX_MEDIA_CAPTION_BYTES: usize = 8_192;

/// Maximum number of VQ / multimodal query or ingest tokens accepted in one RPC call.
pub const MAX_MEDIA_VQ_TOKENS: usize = 16_384;

/// Maximum image width or height accepted by `image_rgb` payloads.
pub const MAX_MEDIA_IMAGE_DIM: usize = 1024;

/// Maximum image pixel count (`1920 * 1080 = 2_073_600` pixels) accepted by MCP image decoders
/// (`png`, `bmp`, `ppm`) before inflating or allocating pixel buffers.
pub const MAX_RPC_IMAGE_PIXELS: u64 = 1920 * 1080;

/// Maximum total query tokens allowed for image modalities (`png`, `bmp`, `ppm`, `image_rgb`,
/// or `auto` detected as image) in `babelea_query_media`, matching Full-HD (~32,536 tokens)
/// with caption headroom while remaining strictly within `.bpack`'s 65,535-token record cap.
pub const MAX_RPC_IMAGE_TOKENS: usize = 40_960;

/// Maximum `top_k` returned by `babelea_query_media`.
pub const MAX_MEDIA_TOP_K: usize = 256;

/// Default PCM frame length (samples) for `audio_pcm` tokenization.
pub const DEFAULT_AUDIO_FRAME_LEN: usize = 256;

/// Default PCM hop length (samples) for `audio_pcm` tokenization.
pub const DEFAULT_AUDIO_HOP_LEN: usize = 128;

/// Minimum PCM frame length (samples) accepted for `audio_pcm` tokenization.
pub const MIN_AUDIO_FRAME_LEN: usize = 16;

/// Maximum PCM frame length (samples) accepted for `audio_pcm` tokenization.
pub const MAX_AUDIO_FRAME_LEN: usize = 4_096;

/// Minimum PCM hop length (samples) accepted for `audio_pcm` tokenization.
pub const MIN_AUDIO_HOP_LEN: usize = 16;

/// Maximum number of PCM frames generated in a single `audio_pcm` RPC call.
pub const MAX_PCM_FRAMES: usize = 4_096;

/// Maximum `.bsrc` span size eligible for optional SHA-256 digest computation in `babelea_get_media_meta`.
const MAX_META_DIGEST_BYTES: usize = 64 * 1024 * 1024;

/// Return JSON-RPC / MCP tool schemas for the 3 Phase 17 multimodal tools.
pub fn media_tool_schemas() -> Vec<JsonVal> {
    vec![
        tool_schema(
            "babelea_ingest_media",
            "Ingest multimodal media (auto, image_rgb, png, bmp, ppm, wav, audio_pcm, vq_tokens, or vq_ndjson) with optional caption and BSRM .bsrc raw media storage into a confined .bpack v2 shard.",
            vec![
                (
                    "pack_path",
                    "string",
                    "Optional .bpack path confined under the server's bound directory (defaults to bound .bpack).",
                ),
                (
                    "modality",
                    "string",
                    "Media modality: 'auto', 'image_rgb', 'png', 'bmp', 'ppm', 'wav', 'audio_pcm', 'vq_tokens', or 'vq_ndjson'.",
                ),
                (
                    "caption",
                    "string",
                    "Optional UTF-8 text caption interleaved before multimodal tokens.",
                ),
                (
                    "payload_hex",
                    "string",
                    "Hex-encoded raw RGB bytes (image_rgb) or LE i16 PCM bytes (audio_pcm).",
                ),
                (
                    "payload_base64",
                    "string",
                    "Base64-encoded raw RGB bytes (image_rgb) or LE i16 PCM bytes (audio_pcm).",
                ),
                (
                    "tokens",
                    "array",
                    "Array of u24 multimodal token IDs or raw 16-bit VQ codebook indices (for vq_tokens).",
                ),
                (
                    "pcm_samples",
                    "array",
                    "Optional array of signed 16-bit PCM samples (for audio_pcm).",
                ),
                ("width", "integer", "Image width in pixels (required for image_rgb)."),
                ("height", "integer", "Image height in pixels (required for image_rgb)."),
                (
                    "vq_slot",
                    "integer",
                    "Optional external VQ slot index 0..80 (default 0) when mapping raw 16-bit VQ codes.",
                ),
                (
                    "store_bsrc",
                    "boolean",
                    "When true, store raw binary media in a confined BSRM .bsrc sidecar and emit media anchor tokens.",
                ),
                (
                    "bsrc_path",
                    "string",
                    "Optional confined .bsrc filename (implies store_bsrc=true).",
                ),
                (
                    "build_bfmi",
                    "boolean",
                    "When true, also write a sibling .bfmi u24 BWT index alongside the .bpack shard.",
                ),
            ],
            &["modality"],
        ),
        tool_schema(
            "babelea_query_media",
            "Execute cross-modal Block-Max WAND or .bfmi BWT subsequence search over a confined .bpack v2 shard with optional .bproof Merkle digest verification.",
            vec![
                (
                    "pack_path",
                    "string",
                    "Optional .bpack path confined under the server's bound directory (defaults to bound .bpack).",
                ),
                (
                    "query_tokens",
                    "array",
                    "Optional array of u24 multimodal/text query token IDs.",
                ),
                (
                    "modality",
                    "string",
                    "Optional query payload modality: 'auto', 'image_rgb', 'png', 'bmp', 'ppm', 'wav', 'audio_pcm', 'vq_tokens', or 'vq_ndjson'.",
                ),
                ("caption", "string", "Optional UTF-8 cross-modal query text."),
                ("payload_hex", "string", "Optional hex-encoded query media payload."),
                ("payload_base64", "string", "Optional base64-encoded query media payload."),
                ("tokens", "array", "Optional VQ token array for query payload."),
                ("pcm_samples", "array", "Optional signed i16 PCM samples for query payload."),
                ("width", "integer", "Image width for image_rgb query payload."),
                ("height", "integer", "Image height for image_rgb query payload."),
                (
                    "mode",
                    "string",
                    "Search engine mode: 'wand' (default) or 'bfmi'.",
                ),
                (
                    "plane_filter",
                    "string",
                    "Optional modality plane filter: 'all', 'text', 'visual', 'audio', 'geometry', or 'vq'.",
                ),
                ("top_k", "integer", "Maximum hits to return (default 10, max 256)."),
                (
                    "include_bproof",
                    "boolean",
                    "When true, issue and offline-verify a .bproof Merkle digest over matched .bsrc spans.",
                ),
                (
                    "bproof_path",
                    "string",
                    "Optional confined .bproof certificate path to verify offline against confined .bsrc.",
                ),
                (
                    "bsrc_path",
                    "string",
                    "Optional confined .bsrc sidecar path for .bproof verification.",
                ),
            ],
            &[],
        ),
        tool_schema(
            "babelea_get_media_meta",
            "Inspect .bpack v2 and BSRM .bsrc media span metadata (is_binary_media, 64-bit byte offset/length, TAG_EXT_SPAN_LEN safety, anchors) for a fact_dense_id without dumping raw binary bytes.",
            vec![
                (
                    "pack_path",
                    "string",
                    "Optional .bpack path confined under the server's bound directory (defaults to bound .bpack).",
                ),
                (
                    "bsrc_path",
                    "string",
                    "Optional confined .bsrc sidecar path (defaults to sibling <pack>.bsrc).",
                ),
                (
                    "fact_dense_id",
                    "integer",
                    "Zero-based dense fact ID inside the target .bpack shard.",
                ),
            ],
            &["fact_dense_id"],
        ),
    ]
}

/// Whether `method` names one of the Phase 17 multimodal JSON-RPC / MCP methods.
pub fn is_media_rpc_method(method: &str) -> bool {
    matches!(
        method,
        "babelea_ingest_media"
            | "babelea/ingest_media"
            | "babelea_query_media"
            | "babelea/query_media"
            | "babelea_get_media_meta"
            | "babelea/get_media_meta"
    )
}

/// Dispatch helper returning `None` when `method` is not a Phase 17 multimodal tool.
pub fn try_dispatch_media_tool<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    method: &str,
    args: &JsonVal,
) -> Option<Result<JsonVal, String>> {
    if !is_media_rpc_method(method) {
        return None;
    }
    Some(handle_media_rpc_method(engine, tokenizer, method, args))
}

/// Handle a Phase 17 multimodal JSON-RPC / MCP method using the bound directory
/// of `engine` as the strict path-confinement root.
pub fn handle_media_rpc_method<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let bound_root = resolve_engine_bound_root(engine)?;
    handle_media_rpc_method_in_root(engine, tokenizer, &bound_root, method, args)
}

/// Handle a Phase 17 multimodal JSON-RPC / MCP method confined under an explicit `allowed_root`.
pub fn handle_media_rpc_method_in_root<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    allowed_root: &Path,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    match method {
        "babelea_ingest_media" | "babelea/ingest_media" => {
            handle_ingest_media(engine, tokenizer, allowed_root, args)
        }
        "babelea_query_media" | "babelea/query_media" => {
            handle_query_media(engine, tokenizer, allowed_root, args)
        }
        "babelea_get_media_meta" | "babelea/get_media_meta" => {
            handle_get_media_meta(engine, allowed_root, args)
        }
        other => Err(format!("unknown multimodal RPC method '{other}'")),
    }
}

// ---------------------------------------------------------------------------
// Strict path confinement helpers
// ---------------------------------------------------------------------------

fn contains_traversal_or_nul(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\0') {
        return true;
    }
    Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
}

fn resolve_engine_bound_root(engine: &OverlayEngine) -> Result<PathBuf, String> {
    let Some(bound_bpack) = engine.bpack_path() else {
        return Err(
            "server is not bound to a .bpack path; refusing unbound multimodal filesystem access"
                .to_string(),
        );
    };
    let bound_abs = normalize_for_compare(bound_bpack)
        .ok_or_else(|| "unable to canonicalize bound .bpack path".to_string())?;
    let Some(parent) = bound_abs.parent() else {
        return Err("bound .bpack path has no parent directory".to_string());
    };
    normalize_for_compare(parent)
        .ok_or_else(|| "unable to canonicalize server bound directory".to_string())
}

fn reject_symlink_in_chain(path: &Path, root: &Path, field_name: &str) -> Result<(), String> {
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p == root {
            break;
        }
        if let Ok(meta) = std::fs::symlink_metadata(p) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "refusing '{field_name}': symlink paths are forbidden"
                ));
            }
            if normalize_for_compare(p).as_deref() == Some(root) {
                break;
            }
        }
        cur = p.parent();
    }
    Ok(())
}

/// Resolve and strictly confine `raw_path` beneath `allowed_root`, rejecting
/// `..` traversal, NUL bytes, symlinks, paths outside `allowed_root`, and
/// mismatched file extensions.
pub fn resolve_confined_media_path(
    allowed_root: &Path,
    raw_path: &str,
    field_name: &str,
    expected_ext: &str,
) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if contains_traversal_or_nul(trimmed) {
        return Err(format!(
            "refusing '{field_name}': path traversal or empty path is forbidden"
        ));
    }
    let root = normalize_for_compare(allowed_root)
        .ok_or_else(|| "unable to canonicalize allowed root directory".to_string())?;
    let candidate = if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        root.join(trimmed)
    };

    reject_symlink_in_chain(&candidate, &root, field_name)?;

    let normalized = normalize_for_compare(&candidate)
        .ok_or_else(|| format!("refusing '{field_name}': unable to normalize target path"))?;
    if !normalized.starts_with(&root) || normalized == root {
        return Err(format!(
            "refusing '{field_name}' outside allowed root ({})",
            root.display()
        ));
    }

    reject_symlink_in_chain(&normalized, &root, field_name)?;

    let ext_ok = normalized
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(expected_ext));
    if !ext_ok {
        return Err(format!(
            "refusing '{field_name}': expected '.{expected_ext}' extension"
        ));
    }
    Ok(normalized)
}

fn resolve_bound_pack_path(engine: &OverlayEngine, allowed_root: &Path) -> Result<PathBuf, String> {
    let Some(bound) = engine.bpack_path() else {
        return Err("missing 'pack_path' and server is not bound to a .bpack".to_string());
    };
    let bound_abs = normalize_for_compare(bound)
        .ok_or_else(|| "unable to canonicalize bound .bpack path".to_string())?;
    let raw = bound_abs.to_string_lossy();
    resolve_confined_media_path(allowed_root, &raw, "pack_path", "bpack")
}

fn resolve_pack_path(
    engine: &OverlayEngine,
    allowed_root: &Path,
    args: &JsonVal,
) -> Result<PathBuf, String> {
    if let Some(raw_val) = args.get("pack_path") {
        if !matches!(raw_val, JsonVal::Null) {
            let raw = raw_val
                .as_str()
                .ok_or_else(|| "field 'pack_path' must be a string".to_string())?;
            return resolve_confined_media_path(allowed_root, raw, "pack_path", "bpack");
        }
    }
    resolve_bound_pack_path(engine, allowed_root)
}

fn resolve_writable_pack_path(
    engine: &OverlayEngine,
    allowed_root: &Path,
    args: &JsonVal,
) -> Result<PathBuf, String> {
    let bound_pack = resolve_bound_pack_path(engine, allowed_root)?;
    let requested = resolve_pack_path(engine, allowed_root, args)?;
    if requested != bound_pack {
        let bound_name = bound_pack
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("bound.bpack");
        return Err(format!(
            "refusing 'pack_path': babelea_ingest_media may only write to the server's bound writable .bpack ('{bound_name}')"
        ));
    }
    if let Ok(meta) = std::fs::metadata(&bound_pack) {
        if meta.permissions().readonly() {
            return Err("refusing write to read-only bound .bpack".to_string());
        }
    }
    Ok(bound_pack)
}

fn resolve_canonical_bsrc_path(
    allowed_root: &Path,
    pack_path: &Path,
    args: &JsonVal,
) -> Result<(PathBuf, bool), String> {
    let canonical_raw = pack_path.with_extension("bsrc");
    let canonical = resolve_confined_media_path(
        allowed_root,
        &canonical_raw.to_string_lossy(),
        "bsrc_path",
        "bsrc",
    )?;
    if let Some(raw_val) = args.get("bsrc_path") {
        if !matches!(raw_val, JsonVal::Null) {
            let raw = raw_val
                .as_str()
                .ok_or_else(|| "field 'bsrc_path' must be a string".to_string())?;
            let requested = resolve_confined_media_path(allowed_root, raw, "bsrc_path", "bsrc")?;
            if requested != canonical {
                let expected_name = canonical
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("<pack>.bsrc");
                return Err(format!(
                    "refusing conflicting 'bsrc_path': pack is bound to canonical sidecar '{expected_name}'"
                ));
            }
            return Ok((canonical, true));
        }
    }
    Ok((canonical, false))
}

fn resolve_optional_canonical_bsrc_path(
    allowed_root: &Path,
    pack_path: &Path,
    args: &JsonVal,
) -> Result<Option<PathBuf>, String> {
    let (canonical, explicit) = resolve_canonical_bsrc_path(allowed_root, pack_path, args)?;
    if explicit || canonical.is_file() {
        Ok(Some(canonical))
    } else {
        Ok(None)
    }
}

fn resolve_optional_sidecar_path(
    allowed_root: &Path,
    pack_path: &Path,
    args: &JsonVal,
    field_name: &str,
    ext: &str,
) -> Result<Option<PathBuf>, String> {
    if let Some(raw_val) = args.get(field_name) {
        if !matches!(raw_val, JsonVal::Null) {
            let raw = raw_val
                .as_str()
                .ok_or_else(|| format!("field '{field_name}' must be a string"))?;
            let path = resolve_confined_media_path(allowed_root, raw, field_name, ext)?;
            return Ok(Some(path));
        }
    }
    let default_sidecar = pack_path.with_extension(ext);
    let root = normalize_for_compare(allowed_root)
        .ok_or_else(|| "unable to canonicalize allowed root directory".to_string())?;
    reject_symlink_in_chain(&default_sidecar, &root, field_name)?;
    if default_sidecar.is_file() {
        let raw = default_sidecar.to_string_lossy();
        let confined = resolve_confined_media_path(allowed_root, &raw, field_name, ext)?;
        return Ok(Some(confined));
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Zero-dependency bounded hex & base64 decoders + payload parsing
// ---------------------------------------------------------------------------

fn decode_hex_bounded(s: &str, max_bytes: usize, field: &str) -> Result<Vec<u8>, String> {
    let trimmed = s.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if stripped.len() > max_bytes.saturating_mul(2) {
        return Err(format!(
            "'{field}' exceeds maximum payload limit of {max_bytes} bytes"
        ));
    }
    hex_decode(stripped).map_err(|e| format!("invalid '{field}': {e}"))
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

/// Strict zero-dependency base64 decoder enforcing `max_bytes` before allocation.
pub fn decode_base64_bounded(s: &str, max_bytes: usize, field: &str) -> Result<Vec<u8>, String> {
    let cleaned: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    if cleaned.len() % 4 != 0 {
        return Err(format!(
            "invalid '{field}': base64 length must be a multiple of 4"
        ));
    }
    let pad = cleaned.iter().rev().take(2).filter(|&&b| b == b'=').count();
    let estimated = (cleaned.len() / 4) * 3 - pad;
    if estimated > max_bytes {
        return Err(format!(
            "'{field}' exceeds maximum payload limit of {max_bytes} bytes"
        ));
    }
    let mut out = Vec::with_capacity(estimated);
    for (chunk_idx, chunk) in cleaned.chunks_exact(4).enumerate() {
        let is_last = (chunk_idx + 1) * 4 == cleaned.len();
        let v0 = b64_val(chunk[0])
            .ok_or_else(|| format!("invalid '{field}': illegal base64 character"))?;
        let v1 = b64_val(chunk[1])
            .ok_or_else(|| format!("invalid '{field}': illegal base64 character"))?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        if (pad2 || pad3) && !is_last {
            return Err(format!("invalid '{field}': unexpected base64 padding"));
        }
        if pad2 && !pad3 {
            return Err(format!("invalid '{field}': malformed base64 padding"));
        }
        out.push((v0 << 2) | (v1 >> 4));
        if !pad2 {
            let v2 = b64_val(chunk[2])
                .ok_or_else(|| format!("invalid '{field}': illegal base64 character"))?;
            out.push((v1 << 4) | (v2 >> 2));
            if !pad3 {
                let v3 = b64_val(chunk[3])
                    .ok_or_else(|| format!("invalid '{field}': illegal base64 character"))?;
                out.push((v2 << 6) | v3);
            }
        }
    }
    Ok(out)
}

fn decode_binary_payload(args: &JsonVal) -> Result<Option<Vec<u8>>, String> {
    if let Some(v) = args.get("payload_hex") {
        if !matches!(v, JsonVal::Null) {
            let s = v
                .as_str()
                .ok_or_else(|| "field 'payload_hex' must be a string".to_string())?;
            return Ok(Some(decode_hex_bounded(
                s,
                MAX_MEDIA_PAYLOAD_BYTES,
                "payload_hex",
            )?));
        }
    }
    if let Some(v) = args.get("payload_base64") {
        if !matches!(v, JsonVal::Null) {
            let s = v
                .as_str()
                .ok_or_else(|| "field 'payload_base64' must be a string".to_string())?;
            return Ok(Some(decode_base64_bounded(
                s,
                MAX_MEDIA_PAYLOAD_BYTES,
                "payload_base64",
            )?));
        }
    }
    if let Some(v) = args.get("payload") {
        if !matches!(v, JsonVal::Null) {
            let s = v
                .as_str()
                .ok_or_else(|| "field 'payload' must be a string".to_string())?;
            let enc = args
                .get("encoding")
                .and_then(JsonVal::as_str)
                .unwrap_or("base64");
            if enc.eq_ignore_ascii_case("hex") {
                return Ok(Some(decode_hex_bounded(
                    s,
                    MAX_MEDIA_PAYLOAD_BYTES,
                    "payload",
                )?));
            }
            if enc.eq_ignore_ascii_case("base64") {
                return Ok(Some(decode_base64_bounded(
                    s,
                    MAX_MEDIA_PAYLOAD_BYTES,
                    "payload",
                )?));
            }
            return Err(format!(
                "invalid 'encoding' '{enc}': expected 'hex' or 'base64'"
            ));
        }
    }
    Ok(None)
}

fn parse_bool_field(args: &JsonVal, field: &str, default: bool) -> Result<bool, String> {
    let Some(v) = args.get(field) else {
        return Ok(default);
    };
    if matches!(v, JsonVal::Null) {
        return Ok(default);
    }
    v.as_bool()
        .ok_or_else(|| format!("invalid '{field}': expected boolean"))
}

fn parse_optional_usize_field(
    args: &JsonVal,
    primary: &str,
    alias: &str,
    default: usize,
) -> Result<usize, String> {
    let (field_name, val) = if let Some(v) = args.get(primary) {
        (primary, v)
    } else if let Some(v) = args.get(alias) {
        (alias, v)
    } else {
        return Ok(default);
    };
    if matches!(val, JsonVal::Null) {
        return Ok(default);
    }
    val.as_usize()
        .ok_or_else(|| format!("invalid '{field_name}': expected non-negative integer"))
}

fn parse_u32_token_array(val: &JsonVal, field: &str) -> Result<Vec<TokenId>, String> {
    let arr = val
        .as_arr()
        .ok_or_else(|| format!("field '{field}' must be an array of integers"))?;
    if arr.is_empty() {
        return Err(format!("field '{field}' must be non-empty"));
    }
    if arr.len() > MAX_MEDIA_VQ_TOKENS {
        return Err(format!(
            "field '{field}' length {} exceeds limit of {MAX_MEDIA_VQ_TOKENS}",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let raw = item
            .as_u64()
            .ok_or_else(|| format!("invalid '{field}[{idx}]': expected unsigned integer"))?;
        let tok = u32::try_from(raw)
            .map_err(|_| format!("invalid '{field}[{idx}]': token {raw} exceeds u32"))?;
        if tok > U24_TOKEN_MAX || tok == MODALITY_SENTINEL {
            return Err(format!(
                "invalid '{field}[{idx}]': token 0x{tok:X} is outside valid u24 range 0..=0xFF_FFFE"
            ));
        }
        out.push(tok);
    }
    Ok(out)
}

fn parse_pcm_samples_array(val: &JsonVal) -> Result<Vec<i16>, String> {
    let arr = val.as_arr().ok_or_else(|| {
        "field 'pcm_samples' must be an array of signed 16-bit integers".to_string()
    })?;
    if arr.is_empty() {
        return Err("field 'pcm_samples' must be non-empty".to_string());
    }
    let max_samples = MAX_MEDIA_PAYLOAD_BYTES / 2;
    if arr.len() > max_samples {
        return Err(format!(
            "field 'pcm_samples' length {} exceeds limit of {max_samples} samples",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(f) = item.as_f64() else {
            return Err(format!("invalid 'pcm_samples[{idx}]': expected integer"));
        };
        if !f.is_finite() || f.fract() != 0.0 || f < (i16::MIN as f64) || f > (i16::MAX as f64) {
            return Err(format!(
                "invalid 'pcm_samples[{idx}]': value {f} outside i16 range"
            ));
        }
        out.push(f as i16);
    }
    Ok(out)
}

struct EncodedModalityPayload {
    tokens: Vec<TokenId>,
    raw_bytes: Vec<u8>,
    modality_code: u8,
    resolved_modality: &'static str,
}

fn decode_ndjson_text(args: &JsonVal) -> Result<Option<String>, String> {
    for key in ["ndjson", "payload_text"] {
        if let Some(v) = args.get(key) {
            if !matches!(v, JsonVal::Null) {
                let s = v
                    .as_str()
                    .ok_or_else(|| format!("field '{key}' must be a string"))?;
                if s.len() > MAX_MEDIA_PAYLOAD_BYTES {
                    return Err(format!(
                        "'{key}' exceeds maximum payload limit of {MAX_MEDIA_PAYLOAD_BYTES} bytes"
                    ));
                }
                return Ok(Some(s.to_string()));
            }
        }
    }
    if let Some(raw) = decode_binary_payload(args)? {
        let s = String::from_utf8(raw)
            .map_err(|_| "vq_ndjson payload must be valid UTF-8 text".to_string())?;
        return Ok(Some(s));
    }
    Ok(None)
}

fn parse_and_validate_audio_window(args: &JsonVal, label: &str) -> Result<(usize, usize), String> {
    let frame_len =
        parse_optional_usize_field(args, "frame_len", "frame_samples", DEFAULT_AUDIO_FRAME_LEN)?;
    let hop_len =
        parse_optional_usize_field(args, "hop_len", "hop_samples", DEFAULT_AUDIO_HOP_LEN)?;
    if !(MIN_AUDIO_FRAME_LEN..=MAX_AUDIO_FRAME_LEN).contains(&frame_len) {
        return Err(format!(
            "{label} 'frame_len'/'frame_samples' ({frame_len}) must be in {MIN_AUDIO_FRAME_LEN}..={MAX_AUDIO_FRAME_LEN}"
        ));
    }
    let min_hop = (frame_len / 8).max(MIN_AUDIO_HOP_LEN);
    if hop_len < min_hop || hop_len > MAX_AUDIO_FRAME_LEN {
        return Err(format!(
            "{label} 'hop_len'/'hop_samples' ({hop_len}) must be in {min_hop}..={MAX_AUDIO_FRAME_LEN}"
        ));
    }
    Ok((frame_len, hop_len))
}

/// Candidate classifier for VQ NDJSON streams: valid UTF-8 whose first
/// non-whitespace byte is `{` and contains `"encoder"` or `"codes"`.
/// Once classified as VQ NDJSON, parse/validation errors propagate fail-closed
/// instead of silently falling back to raw `s16le` PCM.
fn looks_like_vq_ndjson(text: &str) -> bool {
    let trimmed = text.trim_start();
    trimmed.starts_with('{')
}

fn encode_modality_payload<T: Tokenizer>(
    modality: &str,
    tokenizer: &T,
    args: &JsonVal,
) -> Result<EncodedModalityPayload, String> {
    match modality {
        "image_rgb" => {
            let width = args
                .get("width")
                .and_then(JsonVal::as_usize)
                .ok_or_else(|| "modality 'image_rgb' requires integer 'width'".to_string())?;
            let height = args
                .get("height")
                .and_then(JsonVal::as_usize)
                .ok_or_else(|| "modality 'image_rgb' requires integer 'height'".to_string())?;
            if width == 0 || height == 0 || width > MAX_MEDIA_IMAGE_DIM || height > MAX_MEDIA_IMAGE_DIM {
                return Err(format!(
                    "image dimensions ({width}x{height}) must be within 1..={MAX_MEDIA_IMAGE_DIM}"
                ));
            }
            let expected_bytes = width
                .checked_mul(height)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| "image dimension byte-size overflow".to_string())?;
            if expected_bytes > MAX_MEDIA_PAYLOAD_BYTES {
                return Err(format!(
                    "image_rgb byte size {expected_bytes} exceeds limit of {MAX_MEDIA_PAYLOAD_BYTES}"
                ));
            }
            let raw_bytes = decode_binary_payload(args)?.ok_or_else(|| {
                "modality 'image_rgb' requires 'payload_hex', 'payload_base64', or 'payload'"
                    .to_string()
            })?;
            if raw_bytes.len() != expected_bytes {
                return Err(format!(
                    "image_rgb payload length {} does not match width*height*3 ({expected_bytes})",
                    raw_bytes.len()
                ));
            }
            let tokens = encode_rgb_image_patches(&raw_bytes, width, height);
            Ok(EncodedModalityPayload {
                tokens,
                raw_bytes,
                modality_code: 1,
                resolved_modality: "image_rgb",
            })
        }
        "audio_pcm" => {
            let frame_len = parse_optional_usize_field(
                args,
                "frame_len",
                "frame_samples",
                DEFAULT_AUDIO_FRAME_LEN,
            )?;
            let hop_len = parse_optional_usize_field(
                args,
                "hop_len",
                "hop_samples",
                DEFAULT_AUDIO_HOP_LEN,
            )?;
            if !(MIN_AUDIO_FRAME_LEN..=MAX_AUDIO_FRAME_LEN).contains(&frame_len) {
                return Err(format!(
                    "audio_pcm 'frame_len'/'frame_samples' ({frame_len}) must be in {MIN_AUDIO_FRAME_LEN}..={MAX_AUDIO_FRAME_LEN}"
                ));
            }
            let min_hop = (frame_len / 8).max(MIN_AUDIO_HOP_LEN);
            if hop_len < min_hop || hop_len > MAX_AUDIO_FRAME_LEN {
                return Err(format!(
                    "audio_pcm 'hop_len'/'hop_samples' ({hop_len}) must be in {min_hop}..={MAX_AUDIO_FRAME_LEN}"
                ));
            }
            let (samples, raw_bytes) = if let Some(arr_val) = args.get("pcm_samples") {
                if !matches!(arr_val, JsonVal::Null) {
                    let s = parse_pcm_samples_array(arr_val)?;
                    let mut raw = Vec::with_capacity(s.len() * 2);
                    for &sample in &s {
                        raw.extend_from_slice(&sample.to_le_bytes());
                    }
                    (s, raw)
                } else {
                    return Err("field 'pcm_samples' cannot be null".to_string());
                }
            } else {
                let raw = decode_binary_payload(args)?.ok_or_else(|| {
                    "modality 'audio_pcm' requires 'pcm_samples', 'payload_hex', or 'payload_base64'"
                        .to_string()
                })?;
                if raw.is_empty() || raw.len() % 2 != 0 {
                    return Err(
                        "audio_pcm payload must be a non-empty even number of LE i16 bytes"
                            .to_string(),
                    );
                }
                let mut s = Vec::with_capacity(raw.len() / 2);
                for chunk in raw.chunks_exact(2) {
                    s.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                }
                (s, raw)
            };
            let estimated_frames = exact_pcm_frame_count(samples.len(), frame_len, hop_len);
            if estimated_frames > MAX_PCM_FRAMES {
                return Err(format!(
                    "audio_pcm generated frame count {estimated_frames} exceeds maximum limit of {MAX_PCM_FRAMES}"
                ));
            }
            let tokens = encode_pcm_stream(&samples, frame_len, hop_len);
            Ok(EncodedModalityPayload {
                tokens,
                raw_bytes,
                modality_code: 2,
                resolved_modality: "audio_pcm",
            })
        }
        "vq_tokens" => {
            let tok_val = args
                .get("tokens")
                .or_else(|| args.get("vq_tokens"))
                .or_else(|| args.get("payload_tokens"))
                .ok_or_else(|| {
                    "modality 'vq_tokens' requires integer array 'tokens'".to_string()
                })?;
            let raw_toks = parse_u32_token_array(tok_val, "tokens")?;
            let vq_slot = args.get("vq_slot").and_then(JsonVal::as_u64).unwrap_or(0);
            if vq_slot >= EXTERNAL_VQ_DEFAULT_SLOTS as u64 {
                return Err(format!(
                    "invalid 'vq_slot' {vq_slot}: must be in 0..{EXTERNAL_VQ_DEFAULT_SLOTS}"
                ));
            }
            let slot_base = EXTERNAL_VQ_BASE + (vq_slot as u32) * 65_536;
            let mut framed = Vec::with_capacity(raw_toks.len() + 2);
            let already_framed =
                raw_toks.first() == Some(&EXT_VQ_START) && raw_toks.last() == Some(&EXT_VQ_END);
            if !already_framed {
                framed.push(EXT_VQ_START);
            }
            for &t in &raw_toks {
                if t < 65_536 {
                    framed.push(slot_base + t);
                } else {
                    framed.push(t);
                }
            }
            if !already_framed {
                framed.push(EXT_VQ_END);
            }
            let raw_bytes = match decode_binary_payload(args)? {
                Some(b) => b,
                None => {
                    let mut raw = Vec::with_capacity(framed.len() * 3);
                    for &t in &framed {
                        raw.push((t & 0xFF) as u8);
                        raw.push(((t >> 8) & 0xFF) as u8);
                        raw.push(((t >> 16) & 0xFF) as u8);
                    }
                    raw
                }
            };
            Ok(EncodedModalityPayload {
                tokens: framed,
                raw_bytes,
                modality_code: 4,
                resolved_modality: "vq_tokens",
            })
        }
        "png" => {
            let raw_bytes = decode_binary_payload(args)?.ok_or_else(|| {
                "modality 'png' requires 'payload_hex', 'payload_base64', or 'payload'".to_string()
            })?;
            let tokens = png_to_visual_tokens_with_max_pixels(&raw_bytes, MAX_RPC_IMAGE_PIXELS)
                .map_err(|e| format!("PNG decode failed: {e}"))?;
            Ok(EncodedModalityPayload {
                tokens,
                raw_bytes,
                modality_code: 1,
                resolved_modality: "png",
            })
        }
        "bmp" => {
            let raw_bytes = decode_binary_payload(args)?.ok_or_else(|| {
                "modality 'bmp' requires 'payload_hex', 'payload_base64', or 'payload'".to_string()
            })?;
            if raw_bytes.len() < 2 || &raw_bytes[0..2] != b"BM" {
                return Err("BMP payload must start with 'BM' magic bytes".to_string());
            }
            let tokens = raster_to_visual_tokens_with_max_pixels(&raw_bytes, MAX_RPC_IMAGE_PIXELS)
                .map_err(|e| format!("BMP decode failed: {e}"))?;
            Ok(EncodedModalityPayload {
                tokens,
                raw_bytes,
                modality_code: 1,
                resolved_modality: "bmp",
            })
        }
        "ppm" | "pgm" => {
            let raw_bytes = decode_binary_payload(args)?.ok_or_else(|| {
                "modality 'ppm' requires 'payload_hex', 'payload_base64', or 'payload'".to_string()
            })?;
            if raw_bytes.len() < 2 || (&raw_bytes[0..2] != b"P6" && &raw_bytes[0..2] != b"P5") {
                return Err("PPM/PGM payload must start with 'P6' or 'P5' magic bytes".to_string());
            }
            let tokens = raster_to_visual_tokens_with_max_pixels(&raw_bytes, MAX_RPC_IMAGE_PIXELS)
                .map_err(|e| format!("PPM/PGM decode failed: {e}"))?;
            Ok(EncodedModalityPayload {
                tokens,
                raw_bytes,
                modality_code: 1,
                resolved_modality: "ppm",
            })
        }
        "wav" => {
            let (frame_len, hop_len) = parse_and_validate_audio_window(args, "wav")?;
            let raw_bytes = decode_binary_payload(args)?.ok_or_else(|| {
                "modality 'wav' requires 'payload_hex', 'payload_base64', or 'payload'".to_string()
            })?;
            // Enforce the same PCM frame-count DoS bound as `audio_pcm` before tokenization.
            let max_samples = MAX_PCM_FRAMES
                .saturating_mul(hop_len)
                .saturating_add(frame_len)
                .saturating_add(1);
            let decoded = decode_wav_with_options(
                &raw_bytes,
                WavDecodeOptions {
                    max_samples,
                    ..WavDecodeOptions::default()
                },
            )
            .map_err(|e| format!("WAV decode failed: {e}"))?;
            let estimated_frames = exact_pcm_frame_count(decoded.samples.len(), frame_len, hop_len);
            if estimated_frames > MAX_PCM_FRAMES {
                return Err(format!(
                    "wav generated frame count {estimated_frames} exceeds maximum limit of {MAX_PCM_FRAMES}"
                ));
            }
            let tokens = encode_pcm_stream(&decoded.samples, frame_len, hop_len);
            Ok(EncodedModalityPayload {
                tokens,
                raw_bytes,
                modality_code: 2,
                resolved_modality: "wav",
            })
        }
        "vq_ndjson" => {
            let text = decode_ndjson_text(args)?.ok_or_else(|| {
                "modality 'vq_ndjson' requires 'ndjson', 'payload_text', 'payload_base64', or 'payload_hex'"
                    .to_string()
            })?;
            let records = parse_vq_ndjson_stream(&text, tokenizer)
                .map_err(|e| format!("VQ NDJSON parse failed: {e}"))?;
            if records.is_empty() {
                return Err("vq_ndjson payload contained no records".to_string());
            }
            let mut tokens = Vec::new();
            for rec in records {
                if tokens.len().saturating_add(rec.block.tokens.len()) > MAX_MEDIA_VQ_TOKENS {
                    return Err(format!(
                        "vq_ndjson total token count exceeds maximum limit of {MAX_MEDIA_VQ_TOKENS}"
                    ));
                }
                tokens.extend_from_slice(&rec.block.tokens);
            }
            Ok(EncodedModalityPayload {
                tokens,
                raw_bytes: text.into_bytes(),
                modality_code: 4,
                resolved_modality: "vq_ndjson",
            })
        }
        "auto" => {
            if args
                .get("ndjson")
                .or_else(|| args.get("payload_text"))
                .is_some_and(|v| !matches!(v, JsonVal::Null))
            {
                return encode_modality_payload("vq_ndjson", tokenizer, args);
            }
            if let Some(raw_bytes) = decode_binary_payload(args)? {
                if raw_bytes.len() >= PNG_SIGNATURE.len() && raw_bytes[..8] == PNG_SIGNATURE {
                    return encode_modality_payload("png", tokenizer, args);
                }
                if raw_bytes.len() >= 12
                    && &raw_bytes[0..4] == b"RIFF"
                    && &raw_bytes[8..12] == b"WAVE"
                {
                    return encode_modality_payload("wav", tokenizer, args);
                }
                if raw_bytes.len() >= 2 && &raw_bytes[0..2] == b"BM" {
                    return encode_modality_payload("bmp", tokenizer, args);
                }
                if raw_bytes.len() >= 2
                    && (&raw_bytes[0..2] == b"P6" || &raw_bytes[0..2] == b"P5")
                {
                    return encode_modality_payload("ppm", tokenizer, args);
                }
                if let Ok(text) = std::str::from_utf8(&raw_bytes) {
                    if looks_like_vq_ndjson(text) {
                        return encode_modality_payload("vq_ndjson", tokenizer, args);
                    }
                }
                if args.get("width").is_some() && args.get("height").is_some() {
                    return encode_modality_payload("image_rgb", tokenizer, args);
                }
                if !raw_bytes.is_empty() && raw_bytes.len() % 2 == 0 {
                    return encode_modality_payload("audio_pcm", tokenizer, args);
                }
                return Err(
                    "could not auto-detect media modality from payload; specify explicit 'modality'"
                        .to_string(),
                );
            }
            if args
                .get("pcm_samples")
                .is_some_and(|v| !matches!(v, JsonVal::Null))
            {
                return encode_modality_payload("audio_pcm", tokenizer, args);
            }
            if args
                .get("tokens")
                .or_else(|| args.get("vq_tokens"))
                .or_else(|| args.get("payload_tokens"))
                .is_some_and(|v| !matches!(v, JsonVal::Null))
            {
                return encode_modality_payload("vq_tokens", tokenizer, args);
            }
            Err(
                "modality 'auto' requires a binary payload, 'ndjson'/'payload_text', 'pcm_samples', or 'tokens'"
                    .to_string(),
            )
        }
        other => Err(format!(
            "unsupported modality '{other}': expected 'auto', 'image_rgb', 'png', 'bmp', 'ppm', 'wav', 'audio_pcm', 'vq_tokens', or 'vq_ndjson'"
        )),
    }
}

fn plane_name(plane: ModalityPlane) -> &'static str {
    match plane {
        ModalityPlane::TextBpe => "text_bpe",
        ModalityPlane::VisualSpatial => "visual_spatial",
        ModalityPlane::AudioRvq => "audio_rvq",
        ModalityPlane::GeometryTimeSeries => "geometry_time_series",
        ModalityPlane::ExternalVqSlots => "external_vq_slots",
        ModalityPlane::FramingMediaAnchor => "framing_media_anchor",
    }
}

fn parse_plane_filter(args: &JsonVal) -> Result<Option<ModalityPlane>, String> {
    let Some(v) = args.get("plane_filter") else {
        return Ok(None);
    };
    if matches!(v, JsonVal::Null) {
        return Ok(None);
    }
    let s = v
        .as_str()
        .ok_or_else(|| "field 'plane_filter' must be a string".to_string())?;
    match s.to_ascii_lowercase().as_str() {
        "all" | "" => Ok(None),
        "text" | "text_bpe" => Ok(Some(ModalityPlane::TextBpe)),
        "visual" | "visual_spatial" | "image" | "image_rgb" | "png" | "bmp" | "ppm" => {
            Ok(Some(ModalityPlane::VisualSpatial))
        }
        "audio" | "audio_rvq" | "audio_pcm" | "wav" => Ok(Some(ModalityPlane::AudioRvq)),
        "geometry" | "geometry_time_series" | "timeseries" => {
            Ok(Some(ModalityPlane::GeometryTimeSeries))
        }
        "vq" | "vq_tokens" | "vq_ndjson" | "external_vq_slots" => {
            Ok(Some(ModalityPlane::ExternalVqSlots))
        }
        other => Err(format!(
            "invalid 'plane_filter' '{other}': expected all|text|visual|audio|geometry|vq"
        )),
    }
}

fn collect_modality_tags(tokens: &[TokenId]) -> Vec<JsonVal> {
    let mut seen = [false; 6];
    let mut out = Vec::new();
    for &t in tokens {
        if let Some(plane) = ModalityPlane::classify(t) {
            let idx = plane as usize;
            if idx < seen.len() && !seen[idx] {
                seen[idx] = true;
                out.push(JsonVal::Str(plane_name(plane).to_string()));
            }
        }
    }
    out
}

/// Compute the exact number of PCM frames produced by [`encode_pcm_stream`].
fn exact_pcm_frame_count(num_samples: usize, frame_len: usize, hop_len: usize) -> usize {
    if num_samples == 0 {
        return 0;
    }
    let flen = frame_len.max(1);
    let hop = hop_len.max(1);
    if num_samples <= flen {
        1
    } else if hop > flen {
        num_samples.div_ceil(hop)
    } else {
        (num_samples - flen).div_ceil(hop) + 1
    }
}

fn deterministic_media_fact_id(
    nonce: u64,
    modality: &str,
    caption: &str,
    tokens: &[TokenId],
) -> FactId {
    let mut buf = Vec::with_capacity(16 + modality.len() + caption.len() + tokens.len() * 4);
    buf.extend_from_slice(&nonce.to_le_bytes());
    buf.extend_from_slice(modality.as_bytes());
    buf.push(0);
    buf.extend_from_slice(caption.as_bytes());
    buf.push(0);
    for &t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    let digest = hash256(&buf);
    let raw = u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);
    if raw == 0 {
        1
    } else {
        raw
    }
}

fn max_fact_id_in_bpack(pack: &Bpack) -> FactId {
    let mut max_id = 0u64;
    for d in 0..pack.num_facts() {
        if let Some(meta) = pack.fact_meta_v2(d) {
            if meta.fact_id_hash > max_id {
                max_id = meta.fact_id_hash;
            }
        }
    }
    max_id
}

fn max_fact_id_in_engine(engine: &OverlayEngine) -> FactId {
    let mut max_id = 0u64;
    for sh in engine.shards() {
        max_id = max_id.max(max_fact_id_in_bpack(&sh.bpack));
    }
    for fact in engine.delta_store().all_facts() {
        max_id = max_id.max(fact.id);
    }
    max_id
}

fn fact_id_exists(
    candidate: FactId,
    existing_pack: Option<&Bpack>,
    engine: &OverlayEngine,
) -> bool {
    if let Some(pack) = existing_pack {
        if pack.contains_fact_id(candidate) {
            return true;
        }
    }
    for sh in engine.shards() {
        if sh.bpack.contains_fact_id(candidate) {
            return true;
        }
    }
    engine.delta_store().get(candidate).is_some()
}

/// Allocate a strictly monotonic, collision-free `FactId` greater than every
/// existing fact ID in the pack, overlay shards, delta store, and pre-compaction
/// tombstoned facts (with a deterministic hash fallback only if `max_id == u64::MAX`).
fn allocate_media_fact_id(
    pre_compact_max_id: FactId,
    existing_pack: Option<&Bpack>,
    engine: &OverlayEngine,
    modality: &str,
    caption: &str,
    tokens: &[TokenId],
) -> FactId {
    let _ = pre_compact_max_id;
    let mut nonce = 0u64;
    loop {
        let candidate = deterministic_media_fact_id(nonce, modality, caption, tokens);
        if candidate != 0 && !fact_id_exists(candidate, existing_pack, engine) {
            return candidate;
        }
        nonce = nonce.wrapping_add(1);
    }
}

// ---------------------------------------------------------------------------
// 1. babelea_ingest_media
// ---------------------------------------------------------------------------

fn handle_ingest_media<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    allowed_root: &Path,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let pack_path = resolve_writable_pack_path(engine, allowed_root, args)?;
    let modality = args
        .get("modality")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing required string field 'modality'".to_string())?;
    let caption = match args.get("caption") {
        None | Some(JsonVal::Null) => "",
        Some(v) => v
            .as_str()
            .ok_or_else(|| "field 'caption' must be a string".to_string())?,
    };
    if caption.len() > MAX_MEDIA_CAPTION_BYTES {
        return Err(format!(
            "caption length {} exceeds limit of {MAX_MEDIA_CAPTION_BYTES} bytes",
            caption.len()
        ));
    }

    let encoded = encode_modality_payload(modality, tokenizer, args)?;
    let mut fact_tokens = Vec::new();
    if !caption.is_empty() {
        let cap_toks = tokenizer.encode_text(caption);
        for &t in &cap_toks {
            if t == MODALITY_SENTINEL {
                return Err("caption contains reserved u24 modality sentinel 0xFF_FFFF".to_string());
            }
        }
        fact_tokens.extend_from_slice(&cap_toks);
    }
    fact_tokens.extend_from_slice(&encoded.tokens);
    if fact_tokens.len() > u16::MAX as usize {
        return Err(format!(
            "assembled media record has {} tokens, exceeding .bpack single-record limit of {} tokens",
            fact_tokens.len(),
            u16::MAX
        ));
    }

    let (canonical_bsrc_path, explicit_bsrc_provided) =
        resolve_canonical_bsrc_path(allowed_root, &pack_path, args)?;
    let store_bsrc = parse_bool_field(args, "store_bsrc", explicit_bsrc_provided)?;
    let build_bfmi = parse_bool_field(args, "build_bfmi", false)?;

    // Validate the sibling .bfmi path (confinement + symlink rejection) and scalar args
    // BEFORE compacting the overlay or mutating .bsrc / .bpack on disk.
    let bfmi_path = pack_path.with_extension("bfmi");
    let raw_bfmi = bfmi_path.to_string_lossy();
    let confined_bfmi = resolve_confined_media_path(allowed_root, &raw_bfmi, "bfmi_path", "bfmi")?;

    let day64 = parse_optional_day_arg(args, "as_of_day")?.unwrap_or_else(current_utc_day);
    let recorded_at =
        i32::try_from(day64).map_err(|_| format!("'as_of_day' {day64} exceeds i32 bounds"))?;
    let explicit_fact_id = match args.get("fact_id") {
        None | Some(JsonVal::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .ok_or_else(|| "invalid 'fact_id': expected unsigned 64-bit integer".to_string())?,
        ),
    };

    // Synchronize OverlayEngine and flush any WAL-less in-memory delta facts, memory turns,
    // or pending tombstones into the bound .bpack before merging the new media shard so
    // neither in-memory facts are lost nor tombstone bitmaps become misaligned.
    let engine_anchor = engine
        .bpack_path()
        .ok_or_else(|| "server is not bound to a .bpack path".to_string())?
        .to_path_buf();
    engine
        .sync_external_changes(tokenizer)
        .map_err(|e| format!("failed to synchronize overlay state before media ingest: {e}"))?;
    let pre_compact_max_id = max_fact_id_in_engine(engine);
    let pre_stats = engine.stats();
    if pre_stats.delta_facts > 0
        || pre_stats.base_dead > 0
        || pre_stats.memory_turns > 0
        || engine.num_shards() > 1
    {
        engine
            .compact_to_path(tokenizer, &engine_anchor)
            .map_err(|e| format!("failed to compact overlay state before media ingest: {e}"))?;
    }

    let existing_pack = if pack_path.is_file() {
        Some(Bpack::open(&pack_path).map_err(|e| format!("failed to open existing .bpack: {e}"))?)
    } else {
        None
    };
    let existing_facts = existing_pack.as_ref().map_or(0, Bpack::num_facts);

    let bsrc_anchor = if store_bsrc {
        Some(encode_bsrc_media_anchor(existing_facts))
    } else {
        None
    };
    let bsrc_extra_tokens = match bsrc_anchor {
        Some(Some(_)) => 2,
        Some(None) => 1,
        None => 0,
    };
    let total_assembled_tokens = fact_tokens.len().saturating_add(bsrc_extra_tokens);
    if total_assembled_tokens > u16::MAX as usize {
        return Err(format!(
            "assembled media record has {total_assembled_tokens} tokens, exceeding .bpack single-record limit of {} tokens",
            u16::MAX
        ));
    }

    let (source_span, bsrc_merkle_root_hex) = if store_bsrc {
        let bsrc_path = canonical_bsrc_path;
        let mut combined = if bsrc_path.is_file() {
            let prev = BsrcStore::open(&bsrc_path)
                .map_err(|e| format!("failed to open existing .bsrc: {e}"))?;
            if !prev.is_binary_media() {
                return Err(
                    "existing .bsrc sidecar is UTF-8 text (BSRC), refusing to overwrite with BSRM media"
                        .to_string(),
                );
            }
            prev.raw_bytes().to_vec()
        } else {
            Vec::new()
        };
        let span_start = combined.len();
        combined.extend_from_slice(&encoded.raw_bytes);
        let span_end = combined.len();
        BsrcStore::write_media(&bsrc_path, &combined)
            .map_err(|e| format!("failed to write BSRM .bsrc: {e}"))?;

        fact_tokens.push(BSRC_MEDIA_REF);
        if let Some(Some(anchor)) = bsrc_anchor {
            fact_tokens.push(anchor);
        }
        let root_hex = hex_encode_32(&BsrcMerkleTree::build(&combined).root());
        ((span_start, span_end), Some(root_hex))
    } else {
        ((0, 0), None)
    };

    let fact_id = explicit_fact_id.unwrap_or_else(|| {
        allocate_media_fact_id(
            pre_compact_max_id,
            existing_pack.as_ref(),
            engine,
            encoded.resolved_modality,
            caption,
            &fact_tokens,
        )
    });
    let num_ingested_tokens = fact_tokens.len();

    let fact = Fact {
        id: fact_id,
        surface_tokens: fact_tokens.clone(),
        block: TokenBlock {
            tokens: fact_tokens,
        },
        entities: Vec::new(),
        kind: FactKind::Event,
        valid_from: None,
        valid_to: None,
        validity_explicit: false,
        recorded_at: recorded_at as i64,
        supersedes: None,
        superseded_by: None,
        subject: None,
        predicate: None,
        source: SourceRef {
            pack: format!("media_{}", encoded.resolved_modality),
            span: source_span,
            title: (!caption.is_empty()).then(|| caption.to_string()),
        },
        folded_tokens: Vec::new(),
        predicate_token_seqs: Vec::new(),
        predicate_ids: Vec::new(),
        relation: None,
        extra_relations: Vec::new(),
        typed_edges: Vec::new(),
        derived_from: Vec::new(),
        word_hashes: Vec::new(),
        derivation_depth: 0,
    };

    let mut store = Store::new();
    let mut index = Index::new();
    index.add(&fact);
    store.insert(fact);

    let build_opts = BuildOptions::default();
    if let Some(prev_pack) = existing_pack {
        let new_bytes = compile_to_bytes(&store, &index, tokenizer, &build_opts);
        let new_shard = Bpack::from_bytes(new_bytes)
            .map_err(|e| format!("failed to open newly compiled media shard: {e}"))?;
        merge_bpacks(
            &[(&prev_pack, None), (&new_shard, None)],
            &pack_path,
            &build_opts,
        )
        .map_err(|e| format!("failed to merge media shard into .bpack: {e}"))?;
    } else {
        if let Some(parent) = pack_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to prepare pack directory: {e}"))?;
        }
        write_bpack(&pack_path, &store, &index, tokenizer, &build_opts)
            .map_err(|e| format!("failed to write .bpack v2 shard: {e}"))?;
    }

    let final_pack =
        Bpack::open(&pack_path).map_err(|e| format!("failed to verify written .bpack: {e}"))?;

    // Reload the merged .bpack into OverlayEngine immediately so in-memory shard handles
    // and tombstone bitmaps remain synchronized with the updated pack on disk.
    engine
        .sync_external_changes(tokenizer)
        .map_err(|e| format!("failed to reload overlay engine after media ingest: {e}"))?;

    if build_bfmi {
        let bfmi_bytes = BfmiIndex::compile_from_bpack_u24_arena(&final_pack);
        write_atomic_bytes(&confined_bfmi, &bfmi_bytes)
            .map_err(|e| format!("failed to write sibling .bfmi: {e}"))?;
    } else if confined_bfmi.is_file() {
        std::fs::remove_file(&confined_bfmi)
            .map_err(|e| format!("failed to invalidate stale sibling .bfmi: {e}"))?;
    }

    let bsrc_span_json = if store_bsrc {
        obj(vec![
            ("start", JsonVal::UInt(source_span.0 as u64)),
            ("end", JsonVal::UInt(source_span.1 as u64)),
            (
                "byte_len",
                JsonVal::UInt((source_span.1.saturating_sub(source_span.0)) as u64),
            ),
        ])
    } else {
        JsonVal::Null
    };

    Ok(obj(vec![
        (
            "pack_path",
            JsonVal::Str(
                pack_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("media.bpack")
                    .to_string(),
            ),
        ),
        ("fact_id", JsonVal::Str(fact_id.to_string())),
        (
            "modality",
            JsonVal::Str(encoded.resolved_modality.to_string()),
        ),
        ("modality_code", JsonVal::UInt(encoded.modality_code as u64)),
        ("num_facts", JsonVal::UInt(final_pack.num_facts() as u64)),
        ("num_tokens", JsonVal::UInt(num_ingested_tokens as u64)),
        (
            "total_arena_bytes",
            JsonVal::UInt(final_pack.token_arena_byte_len() as u64),
        ),
        ("u24_arena", JsonVal::Bool(final_pack.is_u24_arena())),
        ("bsrc_stored", JsonVal::Bool(store_bsrc)),
        ("bsrc_span", bsrc_span_json),
        (
            "bsrc_merkle_root_hex",
            match bsrc_merkle_root_hex {
                Some(h) => JsonVal::Str(h),
                None => JsonVal::Null,
            },
        ),
    ]))
}

// ---------------------------------------------------------------------------
// 2. babelea_query_media
// ---------------------------------------------------------------------------

fn build_query_tokens<T: Tokenizer>(
    tokenizer: &T,
    args: &JsonVal,
) -> Result<(Vec<TokenId>, u8), String> {
    let mut query_tokens = Vec::new();
    let mut modality_code = 0u8;
    let mut is_image_query = false;

    if let Some(cap_val) = args.get("caption").or_else(|| args.get("query_text")) {
        if !matches!(cap_val, JsonVal::Null) {
            let s = cap_val
                .as_str()
                .ok_or_else(|| "field 'caption'/'query_text' must be a string".to_string())?;
            if s.len() > MAX_MEDIA_CAPTION_BYTES {
                return Err(format!(
                    "query caption length {} exceeds limit of {MAX_MEDIA_CAPTION_BYTES} bytes",
                    s.len()
                ));
            }
            if !s.is_empty() {
                query_tokens.extend_from_slice(&tokenizer.encode_text(s));
            }
        }
    }

    if let Some(mod_val) = args.get("modality") {
        if !matches!(mod_val, JsonVal::Null) {
            let modality = mod_val
                .as_str()
                .ok_or_else(|| "field 'modality' must be a string".to_string())?;
            let encoded = encode_modality_payload(modality, tokenizer, args)?;
            modality_code = encoded.modality_code;
            is_image_query = matches!(
                encoded.resolved_modality,
                "png" | "bmp" | "ppm" | "image_rgb"
            );
            query_tokens.extend_from_slice(&encoded.tokens);
        }
    } else if let Some(tok_val) = args.get("query_tokens").or_else(|| args.get("tokens")) {
        if !matches!(tok_val, JsonVal::Null) {
            let toks = parse_u32_token_array(tok_val, "query_tokens")?;
            query_tokens.extend_from_slice(&toks);
        }
    }

    if query_tokens.is_empty() {
        return Err(
            "missing query input: provide 'query_tokens', 'modality' + payload, or 'caption'"
                .to_string(),
        );
    }
    let max_query_tokens = if is_image_query {
        MAX_RPC_IMAGE_TOKENS
    } else {
        MAX_MEDIA_VQ_TOKENS
    };
    if query_tokens.len() > max_query_tokens {
        return Err(format!(
            "total query tokens {} exceeds limit of {max_query_tokens}",
            query_tokens.len()
        ));
    }
    Ok((query_tokens, modality_code))
}

fn validate_bfmi_against_bpack(bfmi: &BfmiIndex, pack: &Bpack) -> Result<(), String> {
    let expected_facts = pack.num_facts();
    let actual_spans = bfmi.header().num_spans;
    if actual_spans != expected_facts {
        return Err(format!(
            "stale .bfmi index: span count {actual_spans} does not match .bpack fact count {expected_facts}"
        ));
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut total_bytes: u64 = 0;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        total_bytes = total_bytes.saturating_add(bytes.len() as u64);
    };
    for d in 0..expected_facts {
        if d > 0 {
            feed(&[0xFF, 0xFF, 0xFF]);
        }
        for tok in pack.fact_tokens(d) {
            let clamped = tok & 0x00FF_FFFF;
            feed(&[
                (clamped & 0xFF) as u8,
                ((clamped >> 8) & 0xFF) as u8,
                ((clamped >> 16) & 0xFF) as u8,
            ]);
        }
    }
    if bfmi.bsrc_text_len() != total_bytes || bfmi.bsrc_fnv1a() != hash {
        return Err(format!(
            "stale or mismatched .bfmi index: fingerprint (len={}, fnv1a=0x{:016x}) does not match .bpack u24 arena (len={}, fnv1a=0x{:016x})",
            bfmi.bsrc_text_len(),
            bfmi.bsrc_fnv1a(),
            total_bytes,
            hash
        ));
    }
    Ok(())
}

fn handle_query_media<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    allowed_root: &Path,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let pack_path = resolve_pack_path(engine, allowed_root, args)?;
    let pack_ctx = open_confined_pack_context(engine, allowed_root, &pack_path)?;
    let pack = &pack_ctx.pack;

    let (query_tokens, modality_code) = build_query_tokens(tokenizer, args)?;
    let mode = args
        .get("mode")
        .and_then(JsonVal::as_str)
        .unwrap_or("wand")
        .to_ascii_lowercase();
    if mode != "wand" && mode != "bfmi" {
        return Err(format!(
            "invalid 'mode' '{mode}': expected 'wand' or 'bfmi'"
        ));
    }
    let plane_filter = parse_plane_filter(args)?;
    let raw_top_k = args.get("top_k").and_then(JsonVal::as_usize).unwrap_or(10);
    let top_k = raw_top_k.clamp(1, MAX_MEDIA_TOP_K.min(MAX_TOP_K));

    let mut ranked_hits: Vec<(u32, f64)> = if mode == "wand" {
        let (hits, _stats) = pack.search_cross_modal_wand(
            &query_tokens,
            plane_filter,
            None,
            Some(&pack_ctx.tombstone),
            top_k,
        );
        hits.into_iter().map(|h| (h.dense_id, h.score)).collect()
    } else {
        let bfmi = if let Some(bfmi_path) =
            resolve_optional_sidecar_path(allowed_root, &pack_path, args, "bfmi_path", "bfmi")?
        {
            let bytes = std::fs::read(&bfmi_path)
                .map_err(|e| format!("failed to read confined .bfmi: {e}"))?;
            let loaded = BfmiIndex::from_bytes(bytes).map_err(|e| format!("invalid .bfmi: {e}"))?;
            validate_bfmi_against_bpack(&loaded, pack)?;
            loaded
        } else {
            let bytes = BfmiIndex::compile_from_bpack_u24_arena(pack);
            BfmiIndex::from_bytes(bytes).map_err(|e| format!("failed to compile .bfmi: {e}"))?
        };

        let wanted = top_k.saturating_add(pack_ctx.tombstone.dead_count());
        let mut dense_ids = bfmi.locate_u24_subsequence(&query_tokens, wanted);
        if dense_ids.is_empty() {
            let content_only: Vec<TokenId> = query_tokens
                .iter()
                .copied()
                .filter(|&t| {
                    !ModalityPlane::is_framing_or_anchor(t) && !ModalityPlane::is_sentinel(t)
                })
                .collect();
            if !content_only.is_empty() {
                dense_ids = bfmi.locate_u24_subsequence(&content_only, wanted);
            }
        }
        dense_ids.retain(|&d| !pack_ctx.tombstone.is_dead(d));
        dense_ids
            .into_iter()
            .take(top_k)
            .enumerate()
            .map(|(rank, d)| (d, 1.0 / ((rank + 1) as f64)))
            .collect()
    };
    ranked_hits.retain(|&(d, _)| !pack_ctx.is_revoked(engine, d));

    let mut hits_json = Vec::with_capacity(ranked_hits.len());
    let mut bproof_span_inputs = Vec::new();
    for &(dense_id, score) in &ranked_hits {
        let fact_toks = pack.fact_tokens(dense_id);
        let meta = pack.fact_meta_v2(dense_id);
        let fact_id = meta.map_or(dense_id as u64, |m| m.fact_id_hash);
        let span = pack.fact_span(dense_id);
        let anchors = pack.fact_media_anchors(dense_id);

        if let Some((start, end)) = span {
            let len = end.saturating_sub(start);
            if len > 0 {
                bproof_span_inputs.push(BproofSpanInput {
                    fact_id,
                    byte_start: start,
                    byte_len: len,
                    trust_tier: pack_ctx.live_tier_u8(engine, dense_id),
                });
            }
        }

        hits_json.push(obj(vec![
            ("dense_id", JsonVal::UInt(dense_id as u64)),
            ("fact_id", JsonVal::Str(fact_id.to_string())),
            ("score", JsonVal::Num((score * 10000.0).round() / 10000.0)),
            ("num_tokens", JsonVal::UInt(fact_toks.len() as u64)),
            (
                "modality_tags",
                JsonVal::Arr(collect_modality_tags(&fact_toks)),
            ),
            ("has_media_anchors", JsonVal::Bool(!anchors.is_empty())),
            ("has_bsrc_span", JsonVal::Bool(span.is_some())),
            (
                "bsrc_byte_offset",
                match span {
                    Some((s, _)) => JsonVal::UInt(s as u64),
                    None => JsonVal::Null,
                },
            ),
            (
                "bsrc_byte_len",
                match span {
                    Some((s, e)) => JsonVal::UInt((e.saturating_sub(s)) as u64),
                    None => JsonVal::Null,
                },
            ),
        ]));
    }

    let include_bproof = parse_bool_field(args, "include_bproof", false)?;
    let has_explicit_bproof = args
        .get("bproof_path")
        .is_some_and(|v| !matches!(v, JsonVal::Null))
        || args
            .get("certificate_hex")
            .is_some_and(|v| !matches!(v, JsonVal::Null));

    // Always reject conflicting bsrc_path overrides even when include_bproof is false.
    let canonical_bsrc_opt = resolve_optional_canonical_bsrc_path(allowed_root, &pack_path, args)?;

    let mut bproof_skipped_spans: Vec<JsonVal> = Vec::new();
    let mut bproof_note: Option<String> = None;

    let bproof_json = if include_bproof || has_explicit_bproof {
        let bsrc_bytes = if let Some(bp) = canonical_bsrc_opt {
            let store =
                BsrcStore::open(&bp).map_err(|e| format!("failed to open confined .bsrc: {e}"))?;
            store.raw_bytes().to_vec()
        } else if has_explicit_bproof {
            return Err("missing confined .bsrc sidecar required to verify .bproof".to_string());
        } else {
            Vec::new()
        };

        let cert_opt: Option<BproofCertificate> = if let Some(cert_hex_val) =
            args.get("certificate_hex")
        {
            if !matches!(cert_hex_val, JsonVal::Null) {
                let s = cert_hex_val
                    .as_str()
                    .ok_or_else(|| "field 'certificate_hex' must be a string".to_string())?;
                let raw = decode_hex_bounded(s, MAX_MEDIA_PAYLOAD_BYTES, "certificate_hex")?;
                Some(
                    BproofCertificate::from_bytes(&raw)
                        .map_err(|e| format!("invalid BproofCertificate: {e}"))?,
                )
            } else {
                return Err("field 'certificate_hex' cannot be null".to_string());
            }
        } else if let Some(bp_val) = args.get("bproof_path") {
            if !matches!(bp_val, JsonVal::Null) {
                let s = bp_val
                    .as_str()
                    .ok_or_else(|| "field 'bproof_path' must be a string".to_string())?;
                let p = resolve_confined_media_path(allowed_root, s, "bproof_path", "bproof")?;
                let raw = read_file_capped(&p, MAX_BPROOF_FILE_BYTES, "confined .bproof")?;
                Some(
                    BproofCertificate::from_bytes(&raw)
                        .map_err(|e| format!("invalid .bproof certificate: {e}"))?,
                )
            } else {
                return Err("field 'bproof_path' cannot be null".to_string());
            }
        } else {
            let mut provable_spans = Vec::new();
            for s in bproof_span_inputs {
                if s.byte_len > usize::from(u16::MAX) {
                    bproof_skipped_spans.push(obj(vec![
                        ("fact_id", JsonVal::Str(s.fact_id.to_string())),
                        ("byte_start", JsonVal::UInt(s.byte_start as u64)),
                        ("byte_len", JsonVal::UInt(s.byte_len as u64)),
                        (
                            "reason",
                            JsonVal::Str("span_exceeds_bproof_u16_max".to_string()),
                        ),
                    ]));
                    continue;
                }
                let in_bounds = s
                    .byte_start
                    .checked_add(s.byte_len)
                    .is_some_and(|end| end <= bsrc_bytes.len());
                if !in_bounds {
                    bproof_skipped_spans.push(obj(vec![
                        ("fact_id", JsonVal::Str(s.fact_id.to_string())),
                        ("byte_start", JsonVal::UInt(s.byte_start as u64)),
                        ("byte_len", JsonVal::UInt(s.byte_len as u64)),
                        (
                            "reason",
                            JsonVal::Str("span_out_of_bsrc_bounds".to_string()),
                        ),
                    ]));
                    continue;
                }
                if s.trust_tier < TRUST_TIER_L1_CORROBORATED {
                    bproof_skipped_spans.push(obj(vec![
                        ("fact_id", JsonVal::Str(s.fact_id.to_string())),
                        ("byte_start", JsonVal::UInt(s.byte_start as u64)),
                        ("byte_len", JsonVal::UInt(s.byte_len as u64)),
                        ("reason", JsonVal::Str("trust_tier_below_l1".to_string())),
                    ]));
                    continue;
                }
                provable_spans.push(s);
            }

            if provable_spans.is_empty() {
                bproof_note = Some(if ranked_hits.is_empty() {
                    "omitted .bproof: no search hits to prove".to_string()
                } else if !bproof_skipped_spans.is_empty() {
                    format!(
                            "omitted .bproof: {} hit span(s) skipped (exceeds .bproof u16::MAX=65535 byte limit or .bsrc bounds, or is held below L1)",
                            bproof_skipped_spans.len()
                        )
                } else {
                    "omitted .bproof: no hits have provable .bsrc spans".to_string()
                });
                None
            } else {
                if !bproof_skipped_spans.is_empty() {
                    bproof_note = Some(format!(
                            "skipped {} unprovable span(s) exceeding .bproof u16::MAX=65535 byte limit or .bsrc bounds, or held below L1",
                            bproof_skipped_spans.len()
                        ));
                }
                let tree = BsrcMerkleTree::build(&bsrc_bytes);
                let day64 =
                    parse_optional_day_arg(args, "as_of_day")?.unwrap_or_else(current_utc_day);
                let as_of_day = i32::try_from(day64)
                    .map_err(|_| format!("'as_of_day' {day64} exceeds i32 bounds"))?;
                Some(
                    BproofCertificate::issue(
                        &tree,
                        BproofIssueParams {
                            manifest_gen: engine.manifest_generation(),
                            as_of_day,
                            modality: modality_code,
                            conformal_alpha_q8: 13,
                            min_trust_tier: TRUST_TIER_L1_CORROBORATED,
                            unsat_checked: true,
                        },
                        &provable_spans,
                    )
                    .map_err(|e| format!("failed to issue media .bproof: {e}"))?,
                )
            }
        };

        if let Some(cert) = cert_opt {
            let mut revoked = Vec::new();
            let mut live_tiers: Vec<(FactId, u8)> = Vec::new();
            let mut fact_spans = Vec::new();
            for sp in &cert.spans {
                let Some(d) = pack.find_dense_id(sp.fact_id) else {
                    fact_spans.push((sp.fact_id, u32::MAX, 0));
                    continue;
                };
                if pack_ctx.is_revoked(engine, d) {
                    revoked.push(sp.fact_id);
                }
                live_tiers
                    .push((sp.fact_id, pack_ctx.live_tier_u8(engine, d).min(sp.trust_tier)));
                let span = pack.fact_span(d).and_then(|(s, e)| {
                    Some((u32::try_from(s).ok()?, u16::try_from(e.checked_sub(s)?).ok()?))
                });
                let (start, len) = span.unwrap_or((u32::MAX, 0));
                fact_spans.push((sp.fact_id, start, len));
            }
            let ctx = BproofVerifyContext {
                expected_merkle_root: None,
                expected_commitment_digest: None,
                expected_manifest_gen: None,
                required_as_of_day: None,
                required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
                require_unsat_checked: false,
                max_conformal_alpha_q8: None,
                engine: None,
                revoked_fact_ids: &revoked,
                live_trust_tiers: &live_tiers,
                expected_fact_spans: &fact_spans,
                enforce_bitemporal_window: false,
                enforce_valid_window: false,
                full_source_audit: true,
            };
            let report = verify_bproof_offline(&cert, &bsrc_bytes, &ctx);
            let cert_raw = cert.to_bytes();

            obj(vec![
                ("valid", JsonVal::Bool(report.valid)),
                (
                    "failure_code",
                    match &report.reject_reason {
                        Some(r) => JsonVal::Str(r.code().to_string()),
                        None => JsonVal::Null,
                    },
                ),
                (
                    "verified_spans",
                    JsonVal::UInt(report.verified_spans as u64),
                ),
                (
                    "within_100us_sla",
                    JsonVal::Bool(report.elapsed_us() < 100.0),
                ),
                (
                    "digest_hex",
                    JsonVal::Str(hex_encode_32(&cert.commitment_digest())),
                ),
                (
                    "merkle_root_hex",
                    JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
                ),
                ("certificate_hex", JsonVal::Str(hex_encode(&cert_raw))),
            ])
        } else {
            JsonVal::Null
        }
    } else {
        JsonVal::Null
    };

    Ok(obj(vec![
        ("mode", JsonVal::Str(mode)),
        ("pack_num_facts", JsonVal::UInt(pack.num_facts() as u64)),
        ("u24_arena", JsonVal::Bool(pack.is_u24_arena())),
        (
            "query_token_count",
            JsonVal::UInt(query_tokens.len() as u64),
        ),
        ("hit_count", JsonVal::UInt(hits_json.len() as u64)),
        ("hits", JsonVal::Arr(hits_json)),
        ("bproof", bproof_json),
        ("bproof_skipped_spans", JsonVal::Arr(bproof_skipped_spans)),
        (
            "bproof_note",
            match bproof_note {
                Some(n) => JsonVal::Str(n),
                None => JsonVal::Null,
            },
        ),
    ]))
}

// ---------------------------------------------------------------------------
// 3. babelea_get_media_meta
// ---------------------------------------------------------------------------

fn handle_get_media_meta(
    engine: &OverlayEngine,
    allowed_root: &Path,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let pack_path = resolve_pack_path(engine, allowed_root, args)?;
    let pack = Bpack::open(&pack_path).map_err(|e| format!("failed to open .bpack: {e}"))?;

    let dense_id_u64 = args
        .get("fact_dense_id")
        .and_then(JsonVal::as_u64)
        .ok_or_else(|| "missing required unsigned integer field 'fact_dense_id'".to_string())?;
    let dense_id = u32::try_from(dense_id_u64)
        .map_err(|_| format!("'fact_dense_id' {dense_id_u64} exceeds u32 bounds"))?;
    if dense_id >= pack.num_facts() {
        return Err(format!(
            "fact_dense_id {dense_id} out of bounds (pack has {} facts)",
            pack.num_facts()
        ));
    }

    let meta = pack
        .fact_meta_v2(dense_id)
        .ok_or_else(|| format!("missing FactMetaV2 for fact_dense_id {dense_id}"))?;
    let has_ext_span_len_flag = (meta.kind_flags & FLAG_SPAN_LEN_OVERFLOW) != 0;
    let resolved_span = pack.fact_span(dense_id);

    let (byte_offset, byte_len, ext_span_len_64, span_len_safe_64bit) = match resolved_span {
        Some((start, end)) => {
            let len = (end.saturating_sub(start)) as u64;
            (
                Some(start as u64),
                Some(len),
                has_ext_span_len_flag || len > 0x00FF_FFFF,
                true,
            )
        }
        None => {
            // Fail-closed: if FLAG_SPAN_LEN_OVERFLOW is set without a resolvable TAG_EXT_SPAN_LEN,
            // report unsafe rather than truncating to 24 bits.
            (None, None, has_ext_span_len_flag, !has_ext_span_len_flag)
        }
    };

    let bsrc_path = resolve_optional_canonical_bsrc_path(allowed_root, &pack_path, args)?;
    let (bsrc_present, is_binary_media, bsrc_magic, bsrc_total_bytes, span_resolvable, span_sha256) =
        if let Some(bp) = bsrc_path {
            let bsrc =
                BsrcStore::open(&bp).map_err(|e| format!("failed to open confined .bsrc: {e}"))?;
            let is_bin = bsrc.is_binary_media();
            let magic_str = if is_bin { "BSRM" } else { "BSRC" };
            let total_len = bsrc.raw_bytes().len() as u64;
            let span_bytes = pack.resolve_media_span(dense_id, &bsrc);
            let digest = span_bytes
                .filter(|b| b.len() <= MAX_META_DIGEST_BYTES)
                .map(|b| hex_encode_32(&hash256(b)));
            (
                true,
                is_bin,
                Some(magic_str),
                Some(total_len),
                span_bytes.is_some(),
                digest,
            )
        } else {
            (false, false, None, None, false, None)
        };

    let anchors = pack.fact_media_anchors(dense_id);
    let anchors_json: Vec<JsonVal> = anchors
        .iter()
        .map(|a| {
            obj(vec![
                ("token_offset", JsonVal::UInt(a.token_offset as u64)),
                ("anchor_token", JsonVal::UInt(a.anchor_token as u64)),
                (
                    "media_index",
                    match a.media_index {
                        Some(idx) => JsonVal::UInt(idx as u64),
                        None => JsonVal::Null,
                    },
                ),
            ])
        })
        .collect();
    let fact_toks = pack.fact_tokens(dense_id);

    Ok(obj(vec![
        ("fact_dense_id", JsonVal::UInt(dense_id as u64)),
        ("fact_id", JsonVal::Str(meta.fact_id_hash.to_string())),
        ("u24_arena", JsonVal::Bool(pack.is_u24_arena())),
        ("bsrc_present", JsonVal::Bool(bsrc_present)),
        ("is_binary_media", JsonVal::Bool(is_binary_media)),
        (
            "bsrc_magic",
            match bsrc_magic {
                Some(m) => JsonVal::Str(m.to_string()),
                None => JsonVal::Null,
            },
        ),
        (
            "bsrc_total_bytes",
            match bsrc_total_bytes {
                Some(n) => JsonVal::UInt(n),
                None => JsonVal::Null,
            },
        ),
        ("has_span", JsonVal::Bool(resolved_span.is_some())),
        (
            "byte_offset",
            match byte_offset {
                Some(o) => JsonVal::UInt(o),
                None => JsonVal::Null,
            },
        ),
        (
            "byte_len",
            match byte_len {
                Some(l) => JsonVal::UInt(l),
                None => JsonVal::Null,
            },
        ),
        ("ext_span_len_64", JsonVal::Bool(ext_span_len_64)),
        ("span_len_safe_64bit", JsonVal::Bool(span_len_safe_64bit)),
        ("span_resolvable", JsonVal::Bool(span_resolvable)),
        (
            "span_sha256_hex",
            match span_sha256 {
                Some(h) => JsonVal::Str(h),
                None => JsonVal::Null,
            },
        ),
        (
            "num_media_anchors",
            JsonVal::UInt(anchors_json.len() as u64),
        ),
        ("media_anchors", JsonVal::Arr(anchors_json)),
        ("num_tokens", JsonVal::UInt(fact_toks.len() as u64)),
        (
            "modality_tags",
            JsonVal::Arr(collect_modality_tags(&fact_toks)),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decoder_handles_padding_and_size_bounds() {
        assert_eq!(
            decode_base64_bounded("SGVsbG8=", 16, "test").unwrap(),
            b"Hello"
        );
        assert_eq!(
            decode_base64_bounded("AQIDBA==", 16, "test").unwrap(),
            vec![1, 2, 3, 4]
        );
        assert!(decode_base64_bounded("SGVsbG8=", 3, "test").is_err());
        assert!(decode_base64_bounded("not_valid!", 32, "test").is_err());
    }

    #[test]
    fn media_tool_schemas_exposes_three_tools() {
        let schemas = media_tool_schemas();
        assert_eq!(schemas.len(), 3);
        let names: Vec<&str> = schemas
            .iter()
            .filter_map(|s| s.get("name").and_then(JsonVal::as_str))
            .collect();
        assert_eq!(
            names,
            vec![
                "babelea_ingest_media",
                "babelea_query_media",
                "babelea_get_media_meta"
            ]
        );
    }
}
