# Agent Integrations (Hermes Agent, Claude Code, Codex CLI, Cursor, MCP)

Babelea operates as a **shared, zero-GPU, sub-millisecond cognitive memory layer** across your personal and coding agents, and Babelea automatically initializes an empty `.bpack` via `babelea serve` and `babelea hook` on first run with no manual export step.

## 1. Hermes Agent (`MemoryProvider` Plugin — Automatic Pre-Turn Recall & Capture)

The [`integrations/hermes/README.md`](hermes/README.md) guide covers setup and configuration.

```bash
cargo install --git https://github.com/Babelea/Babelea
hermes plugins install Babelea/Babelea#integrations/hermes --enable
hermes config set memory.provider babelea
```

## 2. Claude Code (`UserPromptSubmit` / `Stop` / `PreCompact` Hooks + MCP)

Copy the hook and MCP entries from [`integrations/claude-code/settings.example.json`](claude-code/settings.example.json) into `~/.claude/settings.json` (replacing `~` with your home directory path if your shell disables tilde expansion in JSON commands):

- **`UserPromptSubmit` (`babelea hook prefetch`)**: Injects unlabeled pre-existing memory before each turn when matched, and outputs **0 bytes** on unmatched prompts so normal coding behavior is untouched.
- **`Stop` & `PreCompact` (`babelea hook ingest`)**: Captures durable facts and episodic turns automatically with bi-temporal auto-supersession.
- **`PreCompact` (`babelea uketori precompact-notify`)**: Invalidates `L4_CONTEXT_PRESENT` omission for the compacted project workspace via `$CLAUDE_PROJECT_DIR` and project-root discovery (configure `mcpServers` in each project's `.mcp.json` / `.claude/settings.json` or set per-project `BABELEA_UKETORI_WORKSPACE` when launching `babelea serve` outside the project root).

## 3. Codex CLI / Cursor / Cline / Windsurf / Goose (Standard stdio MCP)

Point any MCP-compatible agent at the same `~/.babelea/memory.bpack` file, so decisions and facts learned in Hermes Agent or Claude Code are immediately available everywhere:

```json
{
  "mcpServers": {
    "babelea": {
      "command": "babelea",
      "args": [
        "serve",
        "/path/to/.babelea/memory.bpack",
        "--tombstone",
        "/path/to/.babelea/memory.btomb",
        "--wal",
        "/path/to/.babelea/memory.bwal",
        "--auto-compact",
        "2048",
        "--mem-repo",
        "/path/to/.babelea/mem_repo"
      ]
    }
  }
}
```

## 4. DeepSeek Harness (`dsh` / `rdsh` — Local stdio MCP via Cordis)

Mount `babelea serve` cleanly as a local stdio MCP server using [`integrations/dsh/cordis.patch.yml`](dsh/cordis.patch.yml) and [`integrations/dsh/README.md`](dsh/README.md), sharing the same `~/.babelea/` store and read-only `.bpack` mounts across agents.
