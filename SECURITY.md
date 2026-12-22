# Security Policy

## Supported Versions

Security fixes are applied to the latest `main` branch and released in the next minor or patch version.

| Version | Supported |
| --- | --- |
| `0.6.x` / `main` | Yes |
| Earlier releases | Upgrade to the latest `0.6.x` release |

## Security Boundaries & Threat Model

Babelea operates on local binary artifacts (`.bpack`, `.bsrc`, `.btomb`, `.bwal`, `.bmem`, `.bmanifest`), local Markdown memory repositories (`neveremem`), and newline-delimited JSON-RPC 2.0 / MCP stdio streams (`babelea serve`).

Key invariants we treat as security boundaries:

- **MCP path confinement**: `babelea serve` only writes `.bpack` compaction targets matching its bound `.bpack` path and only accesses Neveremem repositories matching its bound `--mem-repo` directory. Symlinked targets and path traversals are rejected.
- **Untrusted input safety**: Corrupted `.bpack` / `.bmem` / `.bwal` files, malformed JSON-RPC frames, oversized stdio lines, and deeply nested JSON payloads must return bounded errors without panicking, exhausting memory, or invoking undefined behavior.
- **Trust isolation** applies to live writes and compacted shards. Default searches exclude staging and archival facts. The `BMAN v3` manifest records each shard’s trust tier.
- **Web cache directory**: the cache makes its own directory private to the user. It leaves the permissions of a directory that holds other files alone, and refuses one that other users can write to.
- **Network access** is limited to explicit web operations such as `babelea_web_search`, which contact a local RustXNG service. That service may forward queries to external search engines.

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, use GitHub's **Private Vulnerability Reporting** ("Security" tab -> "Report a vulnerability" on `Babelea/Babelea`) with:

- A description of the vulnerability and its impact.
- Minimal reproduction steps or proof-of-concept input.
- Affected version/commit hash and OS/architecture.

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with the reporter.
