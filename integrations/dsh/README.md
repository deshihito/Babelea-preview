# Babelea MCP Integration for DeepSeek Harness (`dsh` / `rdsh`)

Mount **Babelea** (`babelea serve`) as a local stdio MCP server inside DeepSeek Harness (`dsh` / `rdsh`) via Cordis configuration. Babelea runs with `0` neural weights, `0` helper-LLM calls, and sub-millisecond `mmap` `.bpack` + `.bwal` storage, while sharing the exact same `~/.babelea/` store with Hermes Agent, Claude Code, Codex CLI, and Cursor.

## Quick Setup

1. **Install `babelea`** (single static Rust binary):

```bash
cargo install --git https://github.com/Babelea/Babelea
```

2. **Apply the Cordis patch**:

Copy [`cordis.patch.yml`](cordis.patch.yml) into your DeepSeek Harness config directory (or merge its `mcp_servers.babelea` block into your existing `cordis.yml`), replacing `/path/to/.babelea` with your absolute home path (for example `/home/you/.babelea` or `/Users/you/.babelea`):

```bash
mkdir -p ~/.babelea
sed "s|/path/to/.babelea|${HOME}/.babelea|g" integrations/dsh/cordis.patch.yml > ~/.dsh/cordis.patch.yml
```

3. **Optional: Mount read-only code or knowledge `.bpack` shards**:

Uncomment the `--mount` lines in `cordis.patch.yml` (repeatable) to attach read-only `.bpack` shards built via `babelea sync` or `babelea export`:

```yaml
      - --mount
      - code:project=/home/you/.babelea/project_code.bpack
```

## Available MCP Capabilities

Once mounted in `dsh` / `rdsh`, the agent automatically receives Babelea's stdio MCP tools, including:

- **`babelea_query` (with `session_id`)**: Enables Phase 6B monotonic KV-prefix lock and Tail Δ-Frame delivery by default (`kv_delta: true`), returning Turn-1 prefix lock metrics (`prefix_byte_identical`, `prefix_retention_ratio`, `suppressed_duplicate_tokens`).
- **`babelea_session_turn`**: Session-scoped pre-turn recall with KV-delta observability metadata.
- **`babelea_upsert` (with optional `trust_tier`)**: Enforces Phase 6A Biba trust tiers (`L0Untrusted`, `L1Corroborated`, `L2Verified`, `L3Sovereign`) and `IngestGate` quarantine (`0%` `L0 -> L2/L3` overwrites).
- **`babelea_reason` / `babelea_stigmergy` / `babelea_stats` / `babelea_tombstone` / `babelea_compact`**: Deterministic reasoning, multi-shard search, store inspection, tombstoning, and WAL compaction.

## Verification

Verify the local stdio MCP server starts cleanly before launching `dsh` / `rdsh`:

```bash
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"dsh-check","version":"0.1"}}}\n' \
  | babelea serve "${HOME}/.babelea/memory.bpack" \
      --tombstone "${HOME}/.babelea/memory.btomb" \
      --wal "${HOME}/.babelea/memory.bwal" \
      --auto-compact 2048 \
      --mem-repo "${HOME}/.babelea/mem_repo"
```

You should receive a JSON-RPC `initialize` response containing `serverInfo.name = "babelea"`.
