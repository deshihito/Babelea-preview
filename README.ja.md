<p align="center">
  <img src="assets/babelea-icon.svg" alt="Babelea" width="128" height="128" />
</p>

<h1 align="center">Babelea Preview</h1>

<p align="center">
  <strong>LLMエージェントのための次世代RAG（Preview）</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://crates.io/crates/babelea"><img src="https://img.shields.io/crates/v/babelea.svg" alt="crates.io" /></a>
  <a href="https://docs.rs/babelea"><img src="https://docs.rs/babelea/badge.svg" alt="docs.rs" /></a>
  <a href="https://github.com/deshihito/Babelea-preview/actions/workflows/ci.yml"><img src="https://github.com/deshihito/Babelea-preview/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

<p align="center"><a href="README.md">English</a> | <strong>日本語</strong></p>

---

Babelea Previewは、[Babelea](https://github.com/Babelea/Babelea)のPreviewフォークであり、次世代のRAGシステムであり、革新的なアーキテクチャそのものです。新機能は先にこちらへ入ります。v0.6.0 時点で本家の変更をすべて含みます。

## Why this product?

- **embeddingモデルを一切使用しない** 
- **圧倒的な精度** BM25よりも300分の1軽いトークンで2倍以上の性能
- **圧倒的なアーキテクチャ** 約412兆文字まで対応でき、RAGのサーチは1msを切る、圧倒的なコストパフォーマンス
- **長いコンテキストを失わない記憶** 二重時制の履歴、プレフィックスが変わらない KV キャッシュ配置、原文を1バイト単位で復元できる決定的な圧縮
- **マルチモーダル取り込み** PNG、PPM/BMP、WAV、動画の動きベクトルを同じ知識ファイルに格納。FFmpeg からの入力にも任意で対応

## How do we install it?

```bash
cargo install --git https://github.com/deshihito/Babelea-preview   # CLI / MCPサーバー
cargo add babelea --git https://github.com/deshihito/Babelea-preview   # Rustライブラリ
```

Rust 1.85 以降が必要です。既定のビルドは内蔵トークナイザーを使い、外部クレートに依存しません。OpenAI の `o200k_base` と同じトークン ID を使うには、`BABELEA_BVOCAB_PATH` に `o200k_base.bvocab` のパスを指定するか、`--features tiktoken` でオプションの `tiktoken-rs` を有効にします。

安定版は本家の `cargo install babelea` を使います。

## Where this product?

- CLI,MCP,Rustライブラリ,Hermes Agent,Claude Code,Codex,T3 codeなどのハーネスのネイティブな連携
- ローカルのSSD,HDDで保存可能なデータストレージであり、ローカルLLMやセキュアな環境に最適
- コーディングエージェントの性能向上、従来のRAGより圧倒的に実装しやすく、LLMの速度やキャッシュヒットの精度向上


## 使い方

### CLIで試す

```bash
echo "Prod moved to Tokyo region in December." > notes.txt
echo "The staging environment runs in Osaka." >> notes.txt

# ノートをメモリファイルへコンパイルする
babelea export notes.txt knowledge.bpack --pack notes

# 質問する。
babelea query-pack knowledge.bpack "What region is prod in?" --budget 256 --show-pack
# -> Prod moved to Tokyo region in December.
```

### MCPサーバーとして

MCP クライアントに同じファイルを指定します。検索、記憶の管理、Web 検索、証明の検証などに使える [21 個のツール](docs/SPEC.md#7-mcp--json-rpc-20-server-babelea-serve) があります。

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

Hermes AgentとClaude Code向けの既製セットアップ（フック込み）は [`integrations/`](integrations/README.md) 。

### プロジェクト知識として

```bash
babelea sync ./src project_code.bpack
babelea query-pack project_code.bpack "Which worker handles batch jobs?" --budget 256 --show-pack
```

### Rustライブラリとして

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

## ベンチマーク

以下はプロジェクト報告による、500 トークン（`o200k_base`）予算における **根拠ターン／セッション再現率（Evidence Recall）** です（ハーネスは `examples/mem_retrieval_bench.rs`、外部 TSV データセットはリポジトリ未同梱。LLM の最終回答正答率ではなく、パック内に正解根拠ターンが含まれた割合を測定しています）。

| ベンチマーク | TURN | MEAN | SESSION |
|---|---:|---:|---:|
| LoCoMo（1,978問） | 88.1% | 91.6% | 96.4% |
| LongMemEval-S（479問） | 96.9% | 97.9% | 98.2% |

リポジトリ内で直接再現可能な合成ベンチマークは `babelea sigma-bench` で実行できます。

## 状態

現在のリリースは [v0.6.0](CHANGELOG.md#060---2026-12-22) です。その後の `main` の変更は [Unreleased](CHANGELOG.md#unreleased) に掲載しています。

## ドキュメント

- [仕様](docs/SPEC.md) — フォーマット、パイプライン、契約の詳細
- [連携](integrations/README.md) — Hermes Agent、Claude Code、MCPのセットアップ
- [APIリファレンス](https://docs.rs/babelea)
- [変更履歴](CHANGELOG.md) · [貢献](CONTRIBUTING.md) · [セキュリティ](SECURITY.md)

## Super Thanks

- [@sahenjp](https://github.com/sahenjp)
- [@GrEarl](https://github.com/GrEarl)

## ライセンス

[MIT](LICENSE)
