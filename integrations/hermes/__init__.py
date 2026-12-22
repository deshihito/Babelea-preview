"""Babelea native MemoryProvider plugin for Nous Research's Hermes Agent.

Zero external Python dependencies (100% stdlib, satisfying Hermes's sidecar survival
contract across `hermes update`). Spawns a profile-isolated `babelea serve` stdio
daemon per provider instance (`#140058` multiplexing contract) and maps Hermes's
memory lifecycle hooks directly onto Babelea's cognitive memory engine:

- `prefetch(query)` -> `babelea_session_turn` / `babelea_stigmergy`:
  injects unlabeled pre-existing memory prose (`EpistemicMode::Intrinsic` /
  `KnownUnknownBoundary`) when matched, and returns `""` (`RecallStatus = None`)
  whenever `passthrough: true` so unrelated prompts run with 100% normal LLM behavior.
- `sync_turn(user, assistant)` -> serialized background worker writing episodic
  turns (`babelea_memory_append`) and delta facts (`babelea_upsert`) with zero
  helper-LLM or embedding API calls.
- `on_pre_compress(messages)` -> idempotent Pre-Compress Checkpoint API v2
  (`pre_compress_checkpoint_api_version = 2`) ensuring zero fact loss on compaction.
- `on_memory_write(...)` -> mirrors built-in `MEMORY.md` / `USER.md` writes with
  bi-temporal auto-supersession (`babelea_upsert`).
"""

from __future__ import annotations

import contextvars
import dataclasses
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import Future, wait
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Bind to Hermes Agent's upstream `agent.memory_provider` when running inside Hermes,
# with a clean stdlib fallback so standalone tests and CLI diagnostics work anywhere.
try:
    from agent.memory_provider import (  # type: ignore[import-not-found]
        PRE_COMPRESS_CHECKPOINT_API_VERSION,
        MemoryProvider,
        RecallStatus,
        is_trivial_prompt,
        spawn_context_thread,
    )
except ImportError:
    PRE_COMPRESS_CHECKPOINT_API_VERSION = 2

    @dataclasses.dataclass(frozen=True)
    class RecallStatus:  # type: ignore[no-redef]
        provider_label: str
        count: int
        glyph: str = "🧠"

    _TRIVIAL_RE = re.compile(
        r"^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|"
        r"hi|hey|hello|yo|sup|continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k)"
        r"[\s!?.:;,\"'~()\[\]{}<>*&^%$#@!+=`]*$",
        re.IGNORECASE,
    )

    def is_trivial_prompt(text: Optional[str]) -> bool:
        stripped = (text or "").strip()
        if not stripped or stripped.startswith("/"):
            return True
        return bool(_TRIVIAL_RE.match(stripped))

    def spawn_context_thread(
        target: Callable[..., Any],
        *,
        name: str,
        daemon: bool = True,
        args: tuple = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> threading.Thread:
        ctx = contextvars.copy_context()
        return threading.Thread(
            target=lambda *a, **kw: ctx.run(target, *a, **kw),
            args=args,
            kwargs=kwargs or {},
            name=name,
            daemon=daemon,
        )

    class MemoryProvider(ABC):  # type: ignore[no-redef]
        pre_compress_checkpoint_api_version = 1

        @property
        @abstractmethod
        def name(self) -> str: ...

        @abstractmethod
        def is_available(self) -> bool: ...

        @abstractmethod
        def initialize(self, session_id: str, **kwargs: Any) -> None: ...

        @abstractmethod
        def get_tool_schemas(self) -> List[Dict[str, Any]]: ...


def _current_utc_day() -> int:
    return int(time.time() // 86400)


def _expand_mount_spec(spec: str) -> str:
    s = spec.strip()
    if "=" not in s:
        return s
    lhs, rhs = s.split("=", 1)
    expanded_rhs = str(Path(rhs.strip()).expanduser())
    return f"{lhs.strip()}={expanded_rhs}"


_TRUST_TIER_ALIASES: Dict[str, str] = {
    "l0": "L0Untrusted",
    "0": "L0Untrusted",
    "untrusted": "L0Untrusted",
    "l0untrusted": "L0Untrusted",
    "l0_untrusted": "L0Untrusted",
    "l1": "L1Corroborated",
    "1": "L1Corroborated",
    "corroborated": "L1Corroborated",
    "l1corroborated": "L1Corroborated",
    "l1_corroborated": "L1Corroborated",
    "l2": "L2Verified",
    "2": "L2Verified",
    "verified": "L2Verified",
    "l2verified": "L2Verified",
    "l2_verified": "L2Verified",
    "l3": "L3Sovereign",
    "3": "L3Sovereign",
    "sovereign": "L3Sovereign",
    "l3sovereign": "L3Sovereign",
    "l3_sovereign": "L3Sovereign",
}


def _parse_bool_toggle(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off", ""):
            return False
        return default
    return bool(value)


_TRUST_TIER_RANK: Dict[str, int] = {
    "L0Untrusted": 0,
    "L1Corroborated": 1,
    "L2Verified": 2,
    "L3Sovereign": 3,
}


def _normalize_trust_tier(value: Any, default: str = "L2Verified") -> str:
    if value is None:
        return default
    key = str(value).strip().lower().replace("-", "_")
    return _TRUST_TIER_ALIASES.get(key, default)


def _clamp_trust_tier(tier: Any, ceiling: str = "L1Corroborated") -> str:
    norm_tier = _normalize_trust_tier(tier, "L0Untrusted")
    norm_ceiling = _normalize_trust_tier(ceiling, "L1Corroborated")
    if _TRUST_TIER_RANK.get(norm_tier, 0) > _TRUST_TIER_RANK.get(norm_ceiling, 1):
        return norm_ceiling
    return norm_tier


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                if item.get("type") == "text" or "text" in item:
                    txt = item.get("text")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
        return "\n".join(parts)
    return ""


def _norm_slot_text(s: str) -> str:
    return " ".join(s.strip().split())


def _is_windows() -> bool:
    return os.name == "nt"


def resolve_babelea_binary(
    configured_bin: Optional[str] = None,
    hermes_home: Optional[Path] = None,
) -> Optional[str]:
    """Locate the `babelea` executable without network I/O."""
    is_nt = _is_windows()
    exe_names = ("babelea.exe", "babelea") if is_nt else ("babelea",)
    candidates: List[Path] = []
    if configured_bin:
        cfg_path = Path(configured_bin).expanduser()
        candidates.append(cfg_path)
        if is_nt and cfg_path.suffix.lower() != ".exe":
            candidates.append(Path(f"{cfg_path}.exe"))
    env_bin = os.environ.get("BABELEA_BIN", "").strip()
    if env_bin:
        env_path = Path(env_bin).expanduser()
        candidates.append(env_path)
        if is_nt and env_path.suffix.lower() != ".exe":
            candidates.append(Path(f"{env_path}.exe"))
    if hermes_home is not None:
        for exe in exe_names:
            candidates.append(hermes_home / "babelea" / "bin" / exe)
    for exe in exe_names:
        candidates.append(Path.home() / ".cargo" / "bin" / exe)
    for exe in exe_names:
        candidates.append(Path.home() / ".local" / "bin" / exe)

    for cand in candidates:
        if cand.is_file() and (is_nt or os.access(cand, os.X_OK)):
            return str(cand)

    for exe in exe_names:
        which_hit = shutil.which(exe)
        if which_hit:
            return which_hit
    return None


def load_provider_config(hermes_home: Path) -> Dict[str, Any]:
    cfg_path = hermes_home / "babelea.json"
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class _BabeleaRpcClient:
    """Thread-safe persistent JSON-RPC 2.0 stdio client over `babelea serve`."""

    def __init__(
        self,
        binary: str,
        bpack_path: Path,
        tomb_path: Path,
        wal_path: Path,
        mem_repo_dir: Path,
        auto_compact: int = 2048,
        mounts: Optional[List[str]] = None,
        stderr_log: Optional[Path] = None,
    ) -> None:
        self._binary = binary
        self._bpack_path = bpack_path
        self._tomb_path = tomb_path
        self._wal_path = wal_path
        self._mem_repo_dir = mem_repo_dir
        self._auto_compact = max(0, int(auto_compact))
        self._mounts = [_expand_mount_spec(m) for m in (mounts or []) if str(m).strip()]
        self._stderr_log = stderr_log or (bpack_path.parent / "serve.log")
        self._lock = threading.RLock()
        self._req_id = 0
        self._proc: Optional[subprocess.Popen[str]] = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._bpack_path.parent.mkdir(parents=True, exist_ok=True)
        self._mem_repo_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            self._binary,
            "serve",
            str(self._bpack_path),
            "--tombstone",
            str(self._tomb_path),
            "--wal",
            str(self._wal_path),
            "--auto-compact",
            str(self._auto_compact),
            "--mem-repo",
            str(self._mem_repo_dir),
        ]
        for m in self._mounts:
            if m.strip():
                cmd.extend(["--mount", m.strip()])
        stderr_fh = None
        try:
            self._stderr_log.parent.mkdir(parents=True, exist_ok=True)
            stderr_fh = open(self._stderr_log, "a", encoding="utf-8")
        except OSError:
            stderr_fh = None
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_fh if stderr_fh is not None else subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        finally:
            if stderr_fh is not None:
                stderr_fh.close()
        return self._proc

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._req_id += 1
            req = {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
            payload = json.dumps(req, ensure_ascii=False) + "\n"
            line = ""
            for attempt in range(2):
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                except (BrokenPipeError, OSError):
                    line = ""
                if line:
                    break
                self.close()
                if attempt == 1:
                    raise RuntimeError(
                        f"babelea serve exited unexpectedly on {tool_name} (see {self._stderr_log})"
                    )

            resp = json.loads(line)
            if "error" in resp:
                raise RuntimeError(f"babelea RPC error: {resp['error']}")
            result = resp.get("result", {})
            if result.get("isError"):
                content = result.get("content", [])
                msg = content[0].get("text", "tool error") if content else "tool error"
                raise RuntimeError(f"babelea tool error ({tool_name}): {msg}")
            sc = result.get("structuredContent")
            return sc if isinstance(sc, dict) else {}

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                proc = self._proc
                self._proc = None
                try:
                    if proc.stdin:
                        proc.stdin.close()
                    proc.wait(timeout=3.0)
                except Exception:
                    proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
                finally:
                    if proc.stdout:
                        try:
                            proc.stdout.close()
                        except Exception:
                            pass


class BabeleaMemoryProvider(MemoryProvider):
    """Profile-isolated Babelea cognitive memory provider for Hermes Agent."""

    pre_compress_checkpoint_api_version = PRE_COMPRESS_CHECKPOINT_API_VERSION

    def __init__(self) -> None:
        self._session_id: str = "default"
        self._hermes_home: Optional[Path] = None
        self._store_dir: Optional[Path] = None
        self._agent_context: str = "primary"
        self._budget_tokens: int = 256
        self._mounts: List[str] = []
        self._prefetch_mode: str = "auto"
        self._stigmergy_max_waves: int = 3
        self._recall_mounts: bool = True
        self._kv_delta_mode: bool = True
        self._delta_budget_tokens: Optional[int] = None
        self._trust_tier: str = "L2Verified"
        self._ingest_trust_tier: str = "L0Untrusted"
        self._tool_trust_tier_ceiling: str = "L1Corroborated"
        self._allow_tool_pin_core: bool = False
        self._bproof_audit: bool = False
        self._last_kv_metrics: Optional[Dict[str, Any]] = None
        self._client: Optional[_BabeleaRpcClient] = None
        self._sync_queue: queue.Queue[Optional[Tuple[str, str, str]]] = queue.Queue()
        self._sync_worker: Optional[threading.Thread] = None
        self._sync_lock = threading.Lock()
        self._prefetch_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._prefetches: Dict[
            Tuple[str, str], Future[Tuple[str, Optional[RecallStatus]]]
        ] = {}
        self._last_recall_status: Optional[RecallStatus] = None
        self._checkpoint_digests: set[str] = set()
        self._archived_msg_digests: set[str] = set()
        self._turn_counter: int = 0

    @property
    def name(self) -> str:
        return "babelea"

    def is_available(self) -> bool:
        home_env = os.environ.get("HERMES_HOME", "").strip()
        home = Path(home_env).expanduser() if home_env else (Path.home() / ".hermes")
        cfg = load_provider_config(home)
        return resolve_babelea_binary(cfg.get("binary_path"), home) is not None

    def unavailable_reason(self) -> str:
        return (
            "Babelea binary not found. Install with "
            "`cargo install --git https://github.com/Babelea/Babelea` "
            "(or set `BABELEA_BIN` / `binary_path` in `$HERMES_HOME/babelea.json`)."
        )

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        # Close any previously running daemon cleanly if re-initialized.
        if self._client is not None:
            self.shutdown()

        raw_home = kwargs.get("hermes_home") or os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")
        self._hermes_home = Path(str(raw_home)).expanduser()
        self._session_id = session_id or "default"
        self._agent_context = str(kwargs.get("agent_context") or "primary")

        cfg = load_provider_config(self._hermes_home)
        raw_store = str(cfg.get("store_dir") or "").strip()
        # Defaults strictly to `$HERMES_HOME/babelea` for per-profile isolation; users who
        # explicitly want cross-agent sharing with Claude Code / Cursor can set `store_dir`.
        self._store_dir = (
            Path(raw_store).expanduser() if raw_store else (self._hermes_home / "babelea")
        )
        raw_budget = cfg.get("budget_tokens")
        self._budget_tokens = 256 if raw_budget is None else max(0, int(raw_budget))
        raw_mounts = cfg.get("mounts") or []
        if isinstance(raw_mounts, str):
            self._mounts = [_expand_mount_spec(m) for m in raw_mounts.split(",") if m.strip()]
        elif isinstance(raw_mounts, list):
            self._mounts = [_expand_mount_spec(str(m)) for m in raw_mounts if str(m).strip()]
        else:
            self._mounts = []

        raw_mode = str(cfg.get("prefetch_mode") or "auto").strip().lower()
        self._prefetch_mode = (
            raw_mode
            if raw_mode in ("auto", "session_turn", "stigmergy", "kv_delta")
            else "auto"
        )
        raw_waves = cfg.get("stigmergy_max_waves")
        try:
            waves_val = 3 if raw_waves is None else int(raw_waves)
        except (TypeError, ValueError):
            waves_val = 3
        self._stigmergy_max_waves = max(1, min(5, waves_val))
        self._recall_mounts = _parse_bool_toggle(cfg.get("recall_mounts"), True)
        self._kv_delta_mode = _parse_bool_toggle(cfg.get("kv_delta_mode"), True)
        raw_delta_budget = cfg.get("delta_budget_tokens")
        if raw_delta_budget is None or isinstance(raw_delta_budget, bool):
            self._delta_budget_tokens = None
        else:
            try:
                parsed_delta = int(raw_delta_budget)
                self._delta_budget_tokens = parsed_delta if parsed_delta > 0 else None
            except (TypeError, ValueError):
                self._delta_budget_tokens = None
        self._trust_tier = _normalize_trust_tier(cfg.get("trust_tier"), "L2Verified")
        self._ingest_trust_tier = _normalize_trust_tier(
            cfg.get("ingest_trust_tier"), "L0Untrusted"
        )
        self._tool_trust_tier_ceiling = _normalize_trust_tier(
            cfg.get("tool_trust_tier_ceiling"), "L1Corroborated"
        )
        self._allow_tool_pin_core = _parse_bool_toggle(
            cfg.get("allow_tool_pin_core"), False
        )
        self._bproof_audit = _parse_bool_toggle(cfg.get("bproof_audit"), False)
        self._last_kv_metrics = None

        binary = resolve_babelea_binary(cfg.get("binary_path"), self._hermes_home)
        if not binary:
            raise RuntimeError(self.unavailable_reason())

        raw_auto_compact = cfg.get("auto_compact")
        auto_compact = 2048 if raw_auto_compact is None else max(0, int(raw_auto_compact))

        client = _BabeleaRpcClient(
            binary=binary,
            bpack_path=self._store_dir / "memory.bpack",
            tomb_path=self._store_dir / "memory.btomb",
            wal_path=self._store_dir / "memory.bwal",
            mem_repo_dir=self._store_dir / "mem_repo",
            auto_compact=auto_compact,
            mounts=self._mounts,
            stderr_log=self._store_dir / "serve.log",
        )
        self._client = client
        # Eagerly verify/auto-init store on startup (`babelea serve` auto-creates empty .bpack)
        client.call_tool("babelea_stats", {})

    def system_prompt_block(self) -> str:
        # Unlabeled pre-existing memories arrive dynamically via `prefetch()`; no static prompt bloat.
        return ""

    def _compute_recall(self, query: str, sid: str) -> Tuple[str, Optional[RecallStatus]]:
        client = self._client
        if client is None or is_trivial_prompt(query) or self._budget_tokens <= 0:
            return "", None

        parts: List[str] = []
        fact_count = 0

        # Split the configured budget between neveremem (<= 1/3) and main overlay recall
        # so combined output strictly stays within `self._budget_tokens`.
        nv_budget = self._budget_tokens // 3
        nv_used = 0
        nv: Dict[str, Any] = {}
        core_fused = ""
        if nv_budget > 0:
            nv = client.call_tool(
                "babelea_neveremem_inject",
                {"query": query, "budget_tokens": nv_budget},
            )
            nv_grounded = nv.get("grounded_items")
            has_nv_hit = isinstance(nv_grounded, list) and len(nv_grounded) > 0
            core_fused = str(nv.get("core_fused") or "").strip()
            if has_nv_hit or core_fused:
                raw_used = int(nv.get("used_tokens") or 0)
                if raw_used <= 0 and core_fused:
                    raw_used = max(1, len(core_fused.split()))
                nv_used = min(nv_budget, raw_used)
        else:
            nv_grounded = []
            has_nv_hit = False

        main_budget = max(0, self._budget_tokens - nv_used)
        if main_budget > 0:
            use_kv_delta = self._prefetch_mode == "kv_delta" and self._kv_delta_mode
            use_stigmergy = (
                self._prefetch_mode == "stigmergy"
                or (self._prefetch_mode == "auto" and bool(self._mounts))
            )
            if use_kv_delta:
                q_args: Dict[str, Any] = {
                    "query": query,
                    "budget_tokens": main_budget,
                    "session_id": sid,
                    "kv_delta": True,
                }
                if self._delta_budget_tokens is not None:
                    q_args["delta_budget_tokens"] = min(main_budget, self._delta_budget_tokens)
                kv_res = client.call_tool("babelea_query", q_args)
                kv_turn = int(kv_res.get("turn") or 0)
                self._last_kv_metrics = {
                    "kv_delta_mode": bool(kv_res.get("kv_delta_mode", True)),
                    "turn": kv_turn,
                    "prefix_byte_identical": bool(kv_res.get("prefix_byte_identical", True)),
                    "prefix_retention_ratio": float(kv_res.get("prefix_retention_ratio") or 1.0),
                    "prefix_text": str(kv_res.get("prefix_text") or ""),
                    "prefix_tokens": int(kv_res.get("prefix_tokens") or 0),
                    "tail_delta_text": str(kv_res.get("tail_delta_text") or ""),
                    "delta_tokens": int(kv_res.get("delta_tokens") or 0),
                    "suppressed_duplicate_tokens": int(
                        kv_res.get("suppressed_duplicate_tokens") or 0
                    ),
                    "suppressed_duplicate_facts": int(
                        kv_res.get("suppressed_duplicate_facts") or 0
                    ),
                    "total_suppressed_duplicate_tokens": int(
                        kv_res.get("total_suppressed_duplicate_tokens") or 0
                    ),
                }
                emitted = str(kv_res.get("pack_text") or "").strip()
                if emitted:
                    parts.append(emitted)
                    hits = kv_res.get("hits")
                    fact_count += len(hits) if isinstance(hits, list) and hits else 1
            elif use_stigmergy:
                stig = client.call_tool(
                    "babelea_stigmergy",
                    {
                        "query": query,
                        "budget_tokens": main_budget,
                        "max_waves": self._stigmergy_max_waves,
                    },
                )
                if not stig.get("passthrough", True):
                    prem = str(stig.get("intrinsic_premise") or "").strip()
                    if prem:
                        parts.append(prem)
                        slots = stig.get("slots")
                        fact_count += len(slots) if isinstance(slots, list) else 1
            else:
                turn = client.call_tool(
                    "babelea_session_turn",
                    {
                        "session_id": sid,
                        "query": query,
                        "budget_tokens": main_budget,
                        "kv_delta": self._kv_delta_mode,
                    },
                )
                if self._kv_delta_mode and "kv_delta_mode" in turn:
                    self._last_kv_metrics = {
                        "kv_delta_mode": bool(turn.get("kv_delta_mode", False)),
                        "turn": int(turn.get("kv_turn") or 0),
                        "prefix_byte_identical": bool(turn.get("prefix_byte_identical", True)),
                        "prefix_retention_ratio": float(
                            turn.get("prefix_retention_ratio") or 1.0
                        ),
                        "prefix_text": str(turn.get("kv_prefix_text") or ""),
                        "prefix_tokens": int(turn.get("kv_prefix_tokens") or 0),
                        "tail_delta_text": str(turn.get("tail_delta_text") or ""),
                        "delta_tokens": int(turn.get("delta_tokens") or 0),
                        "suppressed_duplicate_tokens": int(
                            turn.get("suppressed_duplicate_tokens") or 0
                        ),
                        "suppressed_duplicate_facts": int(
                            turn.get("suppressed_duplicate_facts") or 0
                        ),
                        "total_suppressed_duplicate_tokens": int(
                            turn.get("total_suppressed_duplicate_tokens") or 0
                        ),
                    }
                if not turn.get("passthrough", True):
                    prem = str(turn.get("premise_text") or "").strip()
                    if prem:
                        parts.append(prem)
                        kf = turn.get("known_facts")
                        fact_count += len(kf) if isinstance(kf, list) and kf else 1

        if parts or has_nv_hit:
            if core_fused and core_fused not in " ".join(parts):
                parts.append(core_fused)
        if has_nv_hit:
            for item in nv_grounded:
                s = str(item).strip()
                if s and s not in " ".join(parts):
                    parts.append(s)
                    fact_count += 1

        if not parts:
            return "", None

        joined = " ".join(parts)
        return joined, RecallStatus(provider_label="babelea", count=fact_count)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        sid = session_id or self._session_id
        if is_trivial_prompt(query) or self._client is None:
            self._last_recall_status = None
            return ""

        key = (sid, query)
        with self._prefetch_lock:
            future = self._prefetches.get(key)
            owner = future is None
            if future is None:
                future = self._prefetches[key] = Future()

        try:
            if owner:
                self._run_prefetch(key, future)
            text, status = future.result()
            self._last_recall_status = status
            return text
        except Exception as exc:
            logger.warning("Babelea prefetch failed: %s", exc)
            self._last_recall_status = None
            return ""
        finally:
            with self._prefetch_lock:
                if self._prefetches.get(key) is future:
                    del self._prefetches[key]

    def _run_prefetch(
        self, key: Tuple[str, str], future: Future[Tuple[str, Optional[RecallStatus]]]
    ) -> None:
        sid, query = key
        try:
            future.set_result(self._compute_recall(query, sid))
        except Exception as exc:
            future.set_exception(exc)

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        sid = session_id or self._session_id
        if is_trivial_prompt(query) or self._client is None:
            return

        key = (sid, query)
        with self._prefetch_lock:
            # Bound speculative work without evicting an undelivered KV frame.
            if key in self._prefetches or len(self._prefetches) >= 16:
                return
            future = self._prefetches[key] = Future()

        try:
            spawn_context_thread(
                lambda: self._run_prefetch(key, future), name="babelea-prefetch"
            ).start()
        except Exception as exc:
            future.set_exception(exc)

    def recall_status(self) -> Optional[RecallStatus]:
        return self._last_recall_status

    def kv_metrics(self) -> Optional[Dict[str, Any]]:
        return dict(self._last_kv_metrics) if self._last_kv_metrics is not None else None

    def _ingest_turn_sync(self, sid: str, user_content: str, assistant_content: str) -> None:
        client = self._client
        if client is None:
            return
        with self._state_lock:
            self._turn_counter += 1
            turn_num = self._turn_counter
        turn_id = f"{sid}-t{turn_num}"
        u_clean = _extract_message_text(user_content)
        a_clean = _extract_message_text(assistant_content)
        combined = "\n".join(p for p in (u_clean, a_clean) if p)
        if not combined:
            return
        # Validate user content through quarantine + Biba gate BEFORE persisting to .bmem
        if u_clean and not is_trivial_prompt(u_clean) and not u_clean.endswith(("?", "？")):
            up = client.call_tool(
                "babelea_upsert",
                {
                    "text": u_clean[:4000],
                    "pack": "hermes",
                    "auto_supersede": len(u_clean) <= 500,
                    "trust_tier": self._ingest_trust_tier,
                },
            )
            if bool(up.get("quarantined_directive", False)) or bool(
                up.get("disputed_fork", False)
            ):
                logger.warning(
                    "Babelea _ingest_turn_sync blocked turn %s: quarantined or disputed",
                    turn_id,
                )
                return
        client.call_tool(
            "babelea_memory_append",
            {
                "session_id": sid,
                "turn_id": turn_id,
                "day": _current_utc_day(),
                "text": combined[:4000],
            },
        )

    def _ensure_sync_worker_locked(self) -> None:
        if self._sync_worker is not None and self._sync_worker.is_alive():
            return
        q = self._sync_queue

        def _worker() -> None:
            while True:
                item = q.get()
                try:
                    if item is None:
                        return
                    sid, u_content, a_content = item
                    try:
                        self._ingest_turn_sync(sid, u_content, a_content)
                    except Exception as exc:
                        logger.warning("Babelea sync_turn failed: %s", exc)
                finally:
                    q.task_done()

        self._sync_worker = spawn_context_thread(_worker, name="babelea-sync-worker")
        self._sync_worker.start()

    def _drain_sync_worker(self, *, timeout: float = 5.0) -> None:
        with self._sync_lock:
            worker = self._sync_worker
            if worker is None or not worker.is_alive():
                self._sync_worker = None
                return
            self._sync_queue.put(None)
            self._sync_worker = None
        worker.join(timeout=timeout)

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        turn_author: Optional[Dict[str, Any]] = None,
    ) -> None:
        del messages, turn_author
        if self._client is None or self._agent_context != "primary":
            return
        sid = session_id or self._session_id
        with self._sync_lock:
            self._ensure_sync_worker_locked()
            self._sync_queue.put((sid, user_content, assistant_content))

    def on_pre_compress(
        self,
        messages: List[Dict[str, Any]],
        *,
        require_checkpoint: bool = False,
    ) -> str:
        """Idempotent Pre-Compress Checkpoint API v2: durably archives transcript evidence."""
        client = self._client
        if client is None:
            if require_checkpoint:
                raise RuntimeError("Babelea client is not initialized for pre-compress checkpoint")
            return ""

        text_rows: List[Tuple[str, str]] = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            if role not in ("user", "assistant"):
                continue
            txt = _extract_message_text(m.get("content"))
            if txt:
                text_rows.append((role, txt))

        if not text_rows:
            return "babelea-checkpoint:empty"

        payload = "\n".join(f"{r}: {t}" for r, t in text_rows)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        with self._state_lock:
            if digest in self._checkpoint_digests:
                return f"babelea-checkpoint:{digest[:12]}"

        try:
            today_day = _current_utc_day()
            new_user_rows: List[str] = []
            for role, txt in text_rows:
                row = f"{role}: {txt}"
                msg_hash = hashlib.sha256(row.encode("utf-8")).hexdigest()[:16]
                with self._state_lock:
                    already = msg_hash in self._archived_msg_digests
                if already:
                    continue
                if role == "user":
                    up = client.call_tool(
                        "babelea_upsert",
                        {
                            "text": txt[:4000],
                            "pack": "hermes",
                            "auto_supersede": False,
                            "trust_tier": self._ingest_trust_tier,
                        },
                    )
                    if bool(up.get("quarantined_directive", False)):
                        logger.warning(
                            "Babelea on_pre_compress skipped quarantined user turn %s",
                            msg_hash,
                        )
                        with self._state_lock:
                            self._archived_msg_digests.add(msg_hash)
                        continue
                client.call_tool(
                    "babelea_memory_append",
                    {
                        "session_id": self._session_id,
                        "turn_id": f"ckpt-{msg_hash}",
                        "day": today_day,
                        "text": row[:2000],
                    },
                )
                with self._state_lock:
                    self._archived_msg_digests.add(msg_hash)
                if role == "user":
                    new_user_rows.append(txt)

            # Only quarantine-cleared user utterances enter Neveremem, never force-pinned to Core.
            batch: List[str] = []
            batch_len = 0
            for u in new_user_rows:
                if batch and batch_len + len(u) + 1 > 4000:
                    client.call_tool(
                        "babelea_neveremem_ingest",
                        {"text": "\n".join(batch), "force_core": False, "pin": False},
                    )
                    batch = []
                    batch_len = 0
                batch.append(u[:4000])
                batch_len += len(batch[-1]) + 1
            if batch:
                client.call_tool(
                    "babelea_neveremem_ingest",
                    {"text": "\n".join(batch), "force_core": False, "pin": False},
                )

            with self._state_lock:
                self._checkpoint_digests.add(digest)
            return f"babelea-checkpoint:{digest[:12]}"
        except Exception:
            if require_checkpoint:
                raise
            logger.warning("Babelea on_pre_compress best-effort checkpoint failed", exc_info=True)
            return ""

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        client = self._client
        if client is None:
            return
        prev = ""
        if isinstance(metadata, dict):
            prev = str(metadata.get("previous_content") or "").strip()
        def _tombstone_prev() -> None:
            if not prev:
                return
            q = client.call_tool("babelea_query", {"query": prev, "top_k": 4})
            for h in q.get("hits") or []:
                if isinstance(h, dict) and str(h.get("text") or "").strip() == prev:
                    fid = h.get("fact_id")
                    if isinstance(fid, int) or (isinstance(fid, str) and fid.isdigit()):
                        client.call_tool("babelea_tombstone", {"fact_id": str(fid)})

        try:
            if action == "remove":
                _tombstone_prev()
                return
            if action in ("add", "replace") and (content or "").strip():
                new_text = content.strip()
                tier = _clamp_trust_tier(self._trust_tier, self._tool_trust_tier_ceiling)
                up = client.call_tool(
                    "babelea_upsert",
                    {
                        "text": new_text,
                        "pack": target or "memory",
                        "auto_supersede": True,
                        "trust_tier": tier,
                    },
                )
                quarantined = bool(up.get("quarantined_directive", False))
                disputed = bool(up.get("disputed_fork", False))
                fact_ids = up.get("fact_ids", [])
                saved = isinstance(fact_ids, list) and len(fact_ids) > 0
                if quarantined or disputed or not saved:
                    logger.warning(
                        "Babelea on_memory_write rejected (%s): quarantined=%s disputed=%s saved=%s",
                        target,
                        quarantined,
                        disputed,
                        saved,
                    )
                    return
                if action == "replace":
                    _tombstone_prev()
                if target == "user":
                    allow_pin = bool(self._allow_tool_pin_core)
                    client.call_tool(
                        "babelea_neveremem_ingest",
                        {"text": new_text, "force_core": allow_pin, "pin": allow_pin},
                    )
        except Exception as exc:
            logger.debug("Babelea on_memory_write mirror skipped: %s", exc)

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        del parent_session_id, kwargs
        self._session_id = new_session_id or self._session_id
        if reset or rewound:
            with self._prefetch_lock:
                self._prefetches.clear()
            self._last_recall_status = None
            self._last_kv_metrics = None

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        del messages
        self._drain_sync_worker(timeout=5.0)

    def shutdown(self) -> None:
        self._drain_sync_worker(timeout=5.0)
        with self._prefetch_lock:
            pending = list(self._prefetches.values())
            self._prefetches.clear()
        wait(pending, timeout=1.0)
        client = self._client
        self._client = None
        if client is not None:
            client.close()

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "babelea_remember",
                "description": (
                    "Store a durable fact, project decision, or user preference in Babelea with "
                    "automatic contradiction supersession and calendar date normalization."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Atomic statement or fact to remember.",
                        },
                        "trust_tier": {
                            "type": "string",
                            "enum": [
                                "L0Untrusted",
                                "L1Corroborated",
                            ],
                            "description": (
                                "Optional Biba trust tier for agent-submitted facts "
                                "(restricted to L0Untrusted or L1Corroborated; clamped server-side)."
                            ),
                        },
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "babelea_recall",
                "description": (
                    "Search Babelea's deterministic knowledge pack and episodic conversation "
                    "history (supports Katakana<->English phonetics, 2-3 hop chains, and date/sum ops)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Question or search topic."},
                        "budget_tokens": {
                            "type": "integer",
                            "description": "Exact token budget (default 256).",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "babelea_forget",
                "description": "Tombstone an outdated fact in Babelea by its fact_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": {
                            "type": "string",
                            "description": "64-bit FactId (decimal string or integer) returned by babelea_recall or babelea_remember.",
                        }
                    },
                    "required": ["fact_id"],
                },
            },
        ]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs: Any) -> str:
        del kwargs
        client = self._client
        if client is None:
            return json.dumps({"error": "Babelea provider not initialized"}, ensure_ascii=False)

        if tool_name == "babelea_remember":
            text = str(args.get("text") or "").strip()
            if not text:
                return json.dumps({"error": "missing 'text'"}, ensure_ascii=False)
            pin_core = bool(args.get("pin_core", False)) and bool(self._allow_tool_pin_core)
            requested_tier = _normalize_trust_tier(args.get("trust_tier"), self._trust_tier)
            tier = _clamp_trust_tier(requested_tier, self._tool_trust_tier_ceiling)
            up = client.call_tool(
                "babelea_upsert",
                {
                    "text": text,
                    "pack": "hermes",
                    "auto_supersede": True,
                    "trust_tier": tier,
                },
            )
            quarantined = bool(up.get("quarantined_directive", False))
            disputed = bool(up.get("disputed_fork", False))
            fact_ids = up.get("fact_ids", [])
            saved = isinstance(fact_ids, list) and len(fact_ids) > 0
            if quarantined or disputed or not saved:
                nv: Dict[str, Any] = {}
            else:
                nv = client.call_tool(
                    "babelea_neveremem_ingest",
                    {"text": text, "force_core": pin_core, "pin": pin_core},
                )
            return json.dumps(
                {
                    "ok": (not quarantined) and saved,
                    "trust_tier": str(up.get("trust_tier") or tier),
                    "fact_ids": fact_ids,
                    "superseded_ids": up.get("superseded_ids", []),
                    "protected_ids": up.get("protected_ids", []),
                    "quarantined_directive": quarantined,
                    "disputed_fork": disputed,
                    "memory_ids": nv.get("created_ids", []) + nv.get("updated_ids", []),
                },
                ensure_ascii=False,
            )

        if tool_name == "babelea_recall":
            query = str(args.get("query") or "").strip()
            raw_budget = args.get("budget_tokens")
            if raw_budget is None:
                budget = self._budget_tokens
            elif isinstance(raw_budget, bool):
                return json.dumps(
                    {"error": f"invalid 'budget_tokens': {raw_budget!r}"},
                    ensure_ascii=False,
                )
            else:
                try:
                    budget = max(0, int(raw_budget))
                except (TypeError, ValueError):
                    return json.dumps(
                        {"error": f"invalid 'budget_tokens': {raw_budget!r}"},
                        ensure_ascii=False,
                    )

            if budget == 0:
                return json.dumps(
                    {
                        "passthrough": True,
                        "epistemic_mode": "silent",
                        "intrinsic_premise": "",
                        "best_synthesis": None,
                        "fact_ids": [],
                        "hits": [],
                        "episodic_pack": "",
                    },
                    ensure_ascii=False,
                )

            use_mounts = bool(self._mounts and self._recall_mounts and query)
            # Pre-allocate budget between primary `babelea_reason` and `babelea_stigmergy`
            # when peer mounts are active so primary hits cannot starve mounted shards.
            reason_budget = max(1, (budget + 1) // 2) if use_mounts else budget
            reason = client.call_tool(
                "babelea_reason",
                {"query": query, "budget_tokens": reason_budget},
            )
            ep_budget = min(budget, max(1, budget // 2))
            ep = client.call_tool(
                "babelea_memory_pack",
                {
                    "query": query,
                    "query_day": _current_utc_day(),
                    "budget_tokens": ep_budget,
                },
            )
            hits: List[Dict[str, Any]] = [
                h for h in (reason.get("hits") or []) if isinstance(h, dict)
            ]
            fact_ids = [
                str(h["fact_id"])
                for h in hits
                if h.get("fact_id") is not None
            ]
            passthrough = bool(reason.get("passthrough", True))
            epistemic_mode = str(reason.get("epistemic_mode") or "silent")
            premise_parts: List[str] = []
            base_prem = str(reason.get("intrinsic_premise") or "").strip()
            if base_prem:
                premise_parts.append(base_prem)

            # When read-only peer `.bpack` packs are mounted, also search across mounted shards
            # so `babelea_recall` stays consistent with `prefetch()`.
            mounted_slots: List[str] = []
            reason_used = 0 if passthrough else max(0, int(reason.get("total_tokens") or 0))
            stig_budget = max(0, budget - min(reason_budget, reason_used))
            if use_mounts and stig_budget > 0:
                stig = client.call_tool(
                    "babelea_stigmergy",
                    {
                        "query": query,
                        "budget_tokens": stig_budget,
                        "max_waves": self._stigmergy_max_waves,
                    },
                )
                if not stig.get("passthrough", True):
                    passthrough = False
                    if epistemic_mode == "silent":
                        epistemic_mode = "intrinsic"
                    stig_prem = str(stig.get("intrinsic_premise") or "").strip()
                    if stig_prem and stig_prem not in " ".join(premise_parts):
                        premise_parts.append(stig_prem)
                    existing_norm_texts = {
                        _norm_slot_text(str(h.get("text") or "")) for h in hits
                    }
                    activated = stig.get("activated_shards")
                    active_shards = [
                        str(a.get("shard") or "").strip()
                        for a in (activated if isinstance(activated, list) else [])
                        if isinstance(a, dict) and str(a.get("shard") or "").strip()
                    ]
                    mount_shards = [s for s in active_shards if s != "primary"]
                    raw_slots = stig.get("slots")
                    if isinstance(raw_slots, list):
                        for slot in raw_slots:
                            if isinstance(slot, dict):
                                s_txt = str(slot.get("text") or "").strip()
                                slot_shard = str(slot.get("shard") or "").strip()
                            else:
                                s_txt = str(slot).strip()
                                slot_shard = ""
                            if not s_txt:
                                continue
                            norm_txt = _norm_slot_text(s_txt)
                            if slot_shard:
                                source_label = "primary" if slot_shard == "primary" else slot_shard
                            elif not mount_shards:
                                source_label = "primary"
                            elif len(mount_shards) == 1:
                                source_label = mount_shards[0]
                            else:
                                source_label = "mount"

                            if source_label != "primary":
                                mounted_slots.append(s_txt)
                            if norm_txt not in existing_norm_texts:
                                hits.append({"source": source_label, "text": s_txt})
                                existing_norm_texts.add(norm_txt)

            out_payload: Dict[str, Any] = {
                "passthrough": passthrough,
                "epistemic_mode": epistemic_mode,
                "intrinsic_premise": " ".join(premise_parts),
                "best_synthesis": reason.get("best_synthesis"),
                "fact_ids": fact_ids,
                "hits": hits,
                "episodic_pack": ep.get("pack_text", ""),
            }
            if mounted_slots:
                out_payload["mounted_slots"] = mounted_slots
            if self._bproof_audit:
                out_payload["bproof_audit"] = {
                    "enabled": True,
                    "trust_tier": self._trust_tier,
                    "kv_delta_mode": self._kv_delta_mode,
                    "kv_metrics": self.kv_metrics(),
                    "fact_ids": fact_ids,
                }
            return json.dumps(out_payload, ensure_ascii=False)

        if tool_name == "babelea_forget":
            raw_fid = args.get("fact_id")
            if raw_fid is None or isinstance(raw_fid, bool):
                return json.dumps({"error": "missing or invalid 'fact_id'"}, ensure_ascii=False)
            fid_str = str(raw_fid).strip()
            if not fid_str.isdigit():
                return json.dumps(
                    {"error": f"invalid 'fact_id': {raw_fid!r}"}, ensure_ascii=False
                )
            res = client.call_tool("babelea_tombstone", {"fact_id": fid_str})
            return json.dumps(res, ensure_ascii=False)

        raise NotImplementedError(f"Provider {self.name} does not handle tool {tool_name}")

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": "budget_tokens",
                "description": "Exact token budget for automatic per-turn memory prefetch",
                "type": "integer",
                "default": 256,
            },
            {
                "key": "store_dir",
                "description": (
                    "Optional shared Babelea directory (e.g. ~/.babelea to share memory with "
                    "Claude Code / Codex / Cursor; leave blank for profile-isolated $HERMES_HOME/babelea)"
                ),
                "type": "text",
                "default": "",
            },
            {
                "key": "prefetch_mode",
                "description": "Automatic prefetch routing: 'auto' (default), 'session_turn', or 'stigmergy'",
                "type": "text",
                "default": "auto",
            },
            {
                "key": "stigmergy_max_waves",
                "description": "Maximum Stigmergy relay waves (1-5, default 3; set 1 for single-wave)",
                "type": "integer",
                "default": 3,
            },
            {
                "key": "recall_mounts",
                "description": "Include mounted read-only .bpack shards in babelea_recall tool calls",
                "type": "boolean",
                "default": True,
            },
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        home = Path(hermes_home).expanduser()
        existing = load_provider_config(home)
        for k, v in values.items():
            if v is None:
                existing.pop(k, None)
            else:
                existing[k] = v
        atomic_write_json(home / "babelea.json", existing)


def register(ctx: Any) -> None:
    """Hermes Agent memory plugin discovery entry point (`#140058`: fresh instance per load)."""
    ctx.register_memory_provider(BabeleaMemoryProvider())
