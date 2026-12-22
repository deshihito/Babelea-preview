<p align="center">
  <img src="assets/babelea-icon.svg" alt="Babelea" width="128" height="128" />
</p>

<h1 align="center">Babelea Preview</h1>

<p align="center">
  <strong>Next-generation RAG for LLM agents (Preview)</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://crates.io/crates/babelea"><img src="https://img.shields.io/crates/v/babelea.svg" alt="crates.io" /></a>
  <a href="https://docs.rs/babelea"><img src="https://docs.rs/babelea/badge.svg" alt="docs.rs" /></a>
  <a href="https://github.com/deshihito/Babelea-preview/actions/workflows/ci.yml"><img src="https://github.com/deshihito/Babelea-preview/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

<p align="center"><strong>English</strong> | <a href="README.ja.md">日本語</a></p>

---

Babelea Preview is the preview fork of [Babelea](https://github.com/Babelea/Babelea), a next-generation RAG system and a revolutionary architecture in itself. New work lands here first. As of v0.6.0 it includes everything on the mainline.

## Why this product?

- **No embedding models at all**
- **Overwhelming accuracy** More than 2x the performance of BM25 at 1/300 the tokens
- **Overwhelming architecture** Scales to roughly 412 trillion characters, RAG search under 1ms, overwhelming cost performance
- **Lossless long-context memory** Bi-temporal history, a prefix-stable KV-cache layout, and deterministic compaction that restores the original text byte for byte
- **Multimodal ingestion** PNG, PPM/BMP, WAV, and motion-vector video tokens in the same knowledge file, with optional FFmpeg input

## How do we install it?

```bash
cargo install --git https://github.com/deshihito/Babelea-preview   # CLI / MCP server
cargo add babelea --git https://github.com/deshihito/Babelea-preview   # Rust library
```

Babelea requires Rust 1.85 or later. The default build uses a built-in tokenizer and has no external crate dependencies. For exact OpenAI `o200k_base` token IDs, point `BABELEA_BVOCAB_PATH` at `o200k_base.bvocab` or enable the optional `tiktoken-rs` dependency with `--features tiktoken`.

For the stable release, use `cargo install babelea` from the mainline.

## Where this product?

- Native integration with harnesses: CLI, MCP, Rust library, Hermes Agent, Claude Code, Codex, T3 code, and more
- Data storage that lives on a local SSD/HDD, ideal for local LLMs and secure environments
- Boosts coding agent performance, overwhelmingly easier to implement than conventional RAG, and improves LLM speed and cache-hit accuracy

## How to use it

### Try it from the CLI

```bash
echo "Prod moved to Tokyo region in December." > notes.txt
echo "The staging environment runs in Osaka." >> notes.txt

# Compile notes into a memory file
babelea export notes.txt knowledge.bpack --pack notes

# Ask.
babelea query-pack knowledge.bpack "What region is prod in?" --budget 256 --show-pack
# -> Prod moved to Tokyo region in December.
```

### As an MCP server

Point your MCP client at the same file. The server exposes [21 tools](docs/SPEC.md#7-mcp--json-rpc-20-server-babelea-serve) for retrieval, memory, web search, and proof verification.

```json
{
  "mcpServers": {
    "babelea": {
      "command": "babelea",
      "args": ["serve", "~/.babelea/memory.bpack",
               "--wal", "~/.babelea/memory.bwal",
               "--auto-compact", "2048"]
    }
  }
}
```

Ready-made setups for Hermes Agent and Claude Code (hooks included) are in [`integrations/`](integrations/README.md).

### As project knowledge

```bash
babelea sync ./src project_code.bpack
babelea query-pack project_code.bpack "Which worker handles batch jobs?" --budget 256 --show-pack
```

### As a Rust library

```rust
use babelea::memory::{MemoryConfig, MemoryIndex};
use babelea::tokenizer::O200kTokenizer;

let tok = O200kTokenizer::new();
let mut mem = MemoryIndex::new();
mem.add_turn(&tok, "s1", "t1", 19800, "Alice: I started learning pottery last week.");
mem.add_turn(&tok, "s2", "t2", 19807, "Bob: How is the ceramic mug coming along?");

let pack = mem.retrieve_and_pack(&tok, "What hobby did Alice pick up?", &MemoryConfig::default());
assert!(pack.total_tokens <= 500);
```

## Benchmarks

Project-reported **evidence-turn / session recall** at a 500-token `o200k_base` budget (`examples/mem_retrieval_bench.rs`; external TSV datasets not bundled in this repository; measures gold evidence coverage in the packed context rather than end-to-end LLM QA accuracy):

| Benchmark | TURN | MEAN | SESSION |
|---|---:|---:|---:|
| LoCoMo (1,978 questions) | 88.1% | 91.6% | 96.4% |
| LongMemEval-S (479 questions) | 96.9% | 97.9% | 98.2% |

For an in-repo reproducible synthetic check, run `babelea sigma-bench`.

## Status

The current release is [v0.6.0](CHANGELOG.md#060---2026-12-22). See [Unreleased](CHANGELOG.md#unreleased) for subsequent changes on `main`.

## Docs

- [Specification](docs/SPEC.md) — formats, pipeline, and contracts in detail
- [Integrations](integrations/README.md) — Hermes Agent, Claude Code, and MCP setup
- [API reference](https://docs.rs/babelea)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Super Thanks

- [@sahenjp](https://github.com/sahenjp)
- [@GrEarl](https://github.com/GrEarl)

## License

[MIT](LICENSE)
