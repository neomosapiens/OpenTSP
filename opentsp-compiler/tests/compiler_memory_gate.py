"""Dual-acceptance memory gate for native OpenTSP compiler CLI tools.

Policy:
  - Release build tool: enforce exact virtual-address hard cap RLIMIT_AS = 512 MiB
    (512 * 1024**2 bytes) on each direct child invocation.
  - ASan/UBSan-instrumented build tool: ALWAYS execute BOTH:
      1. The verified non-instrumented Release companion under exact RLIMIT_AS = 512 MiB.
      2. The ASan/UBSan tool on identical input, args, cwd, and env (without RLIMIT_AS),
         requiring kernel wait4() peak RSS (ru_maxrss) <= 512 MiB (524288 KiB).
    Both runs are independently validated for strict UTF-8, zero NUL bytes, zero sanitizer
    or unraisable diagnostics (case-insensitive across stderr and text stdout), zero
    unexpected signals, positive wait4() ru_maxrss, caller-supplied validate() assertions
    (including negative diagnostics), immutable binary/file-arg SHA-256 digests, and exact
    returncode/stdout agreement.
  - No limit larger than 512 MiB is accepted through this helper.
  - No (path, mtime_ns, size) caching: hashes and instrumentation queries read fresh bytes.
  - Missing, non-executable, same-realpath, same-content, wrong-dir, or instrumented Release
    companions fail closed; genuine sanitizer runs require both ASan and UBSan families.
  - Failed instrumentation queries (ldd/nm) or unresolved shared libraries fail loudly.
  - Release-only environments do NOT require a companion.
"""
from __future__ import annotations

import errno
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import resource
import stat
import subprocess
import tempfile
import threading
from typing import Callable, Mapping, Optional, Sequence

MEMORY_LIMIT_BYTES = 512 * 1024 * 1024
MEMORY_LIMIT_KIB = 512 * 1024  # 524288 KiB
_MAX_FILE_ARG_HASH_BYTES = 64 * 1024 * 1024

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_INVOCATION_SEQ = itertools.count(1)
_STATE_LOCK = threading.Lock()
_REPETITION_COUNTS: dict[tuple[str, str, str], int] = {}
# Content-addressed memoization ONLY: keyed by freshly computed full SHA-256 of the binary
# plus loader env (LD_LIBRARY_PATH, LD_PRELOAD). Never keyed by (path, mtime_ns, size).
_ROLE_CACHE: dict[tuple[str, str, str], dict] = {}
_ROLE_CACHE_HITS = 0
_ROLE_CACHE_MISSES = 0

# Strict case-insensitive diagnostic patterns. Bare prose mentions (e.g. "AddressSanitizer contract check passed")
# are intentionally excluded so legitimate test descriptions do not trigger false positives.
_SANITIZER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sanitizer_banner",
        re.compile(
            r"\b(?:ERROR|WARNING|SUMMARY|FATAL)\s*:\s*"
            r"(?:AddressSanitizer|LeakSanitizer|UndefinedBehaviorSanitizer|ASan|LSan|UBSan)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sanitizer_detail",
        re.compile(
            r"\b(?:AddressSanitizer|LeakSanitizer|UndefinedBehaviorSanitizer)\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "sanitizer_short_fatal",
        re.compile(
            r"\b(?:ASan|LSan|UBSan)\s*:\s*(?:DEADLYSIGNAL|failed|internal|check failed)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sanitizer_pid_banner",
        re.compile(
            r"==\d+==\s*(?:ERROR|WARNING|ABORTING|HINT)\s*:.*?(?:sanitizer|leak|asan|lsan|ubsan)",
            re.IGNORECASE,
        ),
    ),
    (
        "runtime_error",
        re.compile(r"\bruntime error\s*:", re.IGNORECASE),
    ),
)

_UNRAISABLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "python_unraisable",
        re.compile(r"\bException ignored in(?:\s+atexit\s+callback\b|\s*:)", re.IGNORECASE),
    ),
    (
        "python_unraisable_calling",
        re.compile(r"\bException ignored while calling\b", re.IGNORECASE),
    ),
)

_RELEVANT_ENV_KEYS = (
    "ASAN_OPTIONS",
    "UBSAN_OPTIONS",
    "LSAN_OPTIONS",
    "TSPC_CHECK_MODE",
    "TSPC_CHECK_TRAP",
    "TSPC_CHECK_FAULT",
    "TSPC_IR1_OBSERVATIONS",
    "TSPC_RELEASE_BIN_DIR",
    "TSPC_EXPECTED_RELEASE_SHA256",
    "TSPC_EXPECTED_SAN_SHA256",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
)


def _canonical_sha256(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_hex64(value: str, name: str) -> str:
    normalized = value.strip().lower()
    if not _HEX64_RE.match(normalized):
        raise ValueError(f"{name} must be a 64-char lowercase hex SHA-256 digest, got {value!r}")
    return normalized


def sha256_file(path: Path | str) -> str:
    """Compute fresh SHA-256 directly from file contents (no mtime/size cache)."""
    real = os.path.realpath(path)
    h = hashlib.sha256()
    with open(real, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_tool_query(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"instrumentation query failed to execute {cmd}: {exc}") from exc
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", errors="replace").strip()[:240]
        raise RuntimeError(f"instrumentation query {cmd} exited with {p.returncode}: {err}")
    try:
        return p.stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"instrumentation query {cmd} emitted invalid UTF-8: {exc}") from exc


def _parse_ldd(ldd_out: str, real: str) -> dict:
    asan_lib: Optional[str] = None
    ubsan_lib: Optional[str] = None
    unresolved: list[str] = []
    for raw in ldd_out.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "=> not found" in line:
            unresolved.append(line)
            continue
        if "=>" in line:
            lhs, rhs = line.split("=>", 1)
            candidate = rhs.strip().split()[0] if rhs.strip() else ""
            if "libasan.so" in lhs:
                if not candidate or candidate == "not" or not os.path.isfile(candidate):
                    raise RuntimeError(f"unresolved libasan dependency for {real}: {line}")
                asan_lib = os.path.realpath(candidate)
            elif "libubsan.so" in lhs:
                if not candidate or candidate == "not" or not os.path.isfile(candidate):
                    raise RuntimeError(f"unresolved libubsan dependency for {real}: {line}")
                ubsan_lib = os.path.realpath(candidate)
    if unresolved:
        raise RuntimeError(f"unresolved shared library dependencies for {real}: {unresolved}")
    return {"asan_runtime": asan_lib, "ubsan_runtime": ubsan_lib, "unresolved_libs": unresolved}


def reset_role_cache() -> None:
    """Clear content-addressed ldd/nm role memoization and counters."""
    global _ROLE_CACHE_HITS, _ROLE_CACHE_MISSES
    with _STATE_LOCK:
        _ROLE_CACHE.clear()
        _ROLE_CACHE_HITS = 0
        _ROLE_CACHE_MISSES = 0


def role_cache_stats() -> dict[str, int]:
    """Return hit/miss/entry counts for content-addressed ldd/nm memoization."""
    with _STATE_LOCK:
        return {"entries": len(_ROLE_CACHE), "hits": _ROLE_CACHE_HITS, "misses": _ROLE_CACHE_MISSES}


def inspect_binary(binary_path: Path | str, *, env: Optional[Mapping[str, str]] = None) -> dict:
    """Freshly hash binary_path and return ASan/UBSan role provenance (memoized strictly by full SHA-256 + loader env)."""
    global _ROLE_CACHE_HITS, _ROLE_CACHE_MISSES
    env_map = os.environ if env is None else env
    real = os.path.realpath(binary_path)
    digest = sha256_file(real)
    cache_key = (digest, env_map.get("LD_LIBRARY_PATH", ""), env_map.get("LD_PRELOAD", ""))
    with _STATE_LOCK:
        cached = _ROLE_CACHE.get(cache_key)
        if cached is not None:
            _ROLE_CACHE_HITS += 1
            base = dict(cached)
            base["unresolved_libs"] = list(cached["unresolved_libs"])
            base["role_cache_hit"] = True
            return {
                "tool_path": str(binary_path),
                "tool_realpath": real,
                "tool_name": Path(real).name,
                "tool_realpath_sha256": _sha256_bytes(real.encode("utf-8")),
                "tool_sha256": digest,
                **base,
            }
    ldd_out = _run_tool_query(["ldd", real])
    ldd_info = _parse_ldd(ldd_out, real)
    nm_out = _run_tool_query(["nm", "-D", real])
    has_asan_symbols = "__asan_init" in nm_out
    has_ubsan_symbols = "__ubsan_handle_" in nm_out
    if not nm_out.strip():
        nm_static = _run_tool_query(["nm", real])
        has_asan_symbols = has_asan_symbols or ("__asan_init" in nm_static)
        has_ubsan_symbols = has_ubsan_symbols or ("__ubsan_handle_" in nm_static)
    has_asan = (ldd_info["asan_runtime"] is not None) or has_asan_symbols
    has_ubsan = (ldd_info["ubsan_runtime"] is not None) or has_ubsan_symbols
    role_data = {
        "asan_runtime": ldd_info["asan_runtime"],
        "ubsan_runtime": ldd_info["ubsan_runtime"],
        "has_asan_symbols": has_asan_symbols,
        "has_ubsan_symbols": has_ubsan_symbols,
        "has_asan": has_asan,
        "has_ubsan": has_ubsan,
        "unresolved_libs": list(ldd_info["unresolved_libs"]),
        "instrumented": has_asan or has_ubsan,
        "dual_sanitizers_complete": has_asan and has_ubsan,
    }
    with _STATE_LOCK:
        _ROLE_CACHE[cache_key] = role_data
        _ROLE_CACHE_MISSES += 1
    out = dict(role_data)
    out["unresolved_libs"] = list(role_data["unresolved_libs"])
    out["role_cache_hit"] = False
    return {
        "tool_path": str(binary_path),
        "tool_realpath": real,
        "tool_name": Path(real).name,
        "tool_realpath_sha256": _sha256_bytes(real.encode("utf-8")),
        "tool_sha256": digest,
        **out,
    }


def find_asan_runtime(binary_path: Path | str) -> Optional[str]:
    """Return resolved libasan shared library path linked by binary_path, if any (fresh query)."""
    real = os.path.realpath(binary_path)
    return _parse_ldd(_run_tool_query(["ldd", real]), real)["asan_runtime"]


def is_asan_instrumented(binary_path: Path | str) -> bool:
    """Detect ASan/UBSan instrumentation via fresh ldd and symbol queries (fail loudly on error)."""
    return bool(inspect_binary(binary_path)["instrumented"])


def build_ld_preload(
    binary_path: Path | str,
    interposer_path: Path | str,
    base_env: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Build env with sanitizer runtime FIRST in LD_PRELOAD when binary_path is ASan-instrumented."""
    env = dict(os.environ if base_env is None else base_env)
    interposer = str(Path(interposer_path).resolve())
    parts: list[str] = []
    info = inspect_binary(binary_path)
    if info["instrumented"]:
        asan_lib = info["asan_runtime"]
        if not asan_lib:
            raise RuntimeError(
                f"binary {info['tool_realpath']} is sanitizer-instrumented but no libasan.so path was found via ldd"
            )
        parts.append(asan_lib)
    parts.append(interposer)
    existing = env.get("LD_PRELOAD", "").strip()
    if existing:
        for item in existing.split(":"):
            item = item.strip()
            if item and item not in parts:
                parts.append(item)
    env["LD_PRELOAD"] = ":".join(parts)
    return env


def _resolve_release_companion_info(
    san_tool_path: Path | str,
    env: Optional[Mapping[str, str]] = None,
    *,
    san_info: Optional[dict] = None,
    expected_release_sha256: Optional[str] = None,
) -> tuple[Path, dict]:
    """Resolve and fail-closed validate the non-instrumented Release companion binary and provenance."""
    san_real = Path(os.path.realpath(san_tool_path))
    env_map = os.environ if env is None else env
    override = env_map.get("TSPC_RELEASE_BIN_DIR", "").strip()
    override_used = bool(override)
    if override_used:
        override_dir = Path(override)
        if not override_dir.is_dir():
            raise RuntimeError(
                f"missing or non-executable release companion for {san_real}: "
                f"TSPC_RELEASE_BIN_DIR={override} is not a directory"
            )
        override_dir_real = Path(os.path.realpath(override_dir))
        if override_dir_real == san_real.parent:
            raise RuntimeError(
                f"forged TSPC_RELEASE_BIN_DIR={override} resolves to sanitizer binary directory {san_real.parent}"
            )
        candidate = override_dir_real / san_real.name
        origin = f"TSPC_RELEASE_BIN_DIR={override}"
    else:
        # Supported isolated sibling build layout: <root>/{san,release}/bin/<tool>
        if san_real.parent.name != "bin":
            raise RuntimeError(
                f"cannot auto-discover release companion for {san_real} (parent is not 'bin'); "
                f"set TSPC_RELEASE_BIN_DIR"
            )
        override_dir_real = san_real.parent.parent.parent / "release" / "bin"
        candidate = override_dir_real / san_real.name
        origin = f"auto-discovered sibling {candidate.parent}"

    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise RuntimeError(f"missing or non-executable release companion for {san_real} at {candidate} ({origin})")
    rel_real = Path(os.path.realpath(candidate))
    if rel_real == san_real:
        raise RuntimeError(
            f"release companion for {san_real} resolves to the same binary ({rel_real}) ({origin})"
        )

    rel_info = inspect_binary(rel_real, env=env_map)
    if rel_info["instrumented"]:
        raise RuntimeError(
            f"release companion for {san_real} at {rel_real} ({origin}) is sanitizer-instrumented "
            f"(has_asan={rel_info['has_asan']}, has_ubsan={rel_info['has_ubsan']}); "
            f"a non-instrumented Release binary is required"
        )
    if san_info is None:
        san_info = inspect_binary(san_real, env=env_map)
    if rel_info["tool_sha256"] == san_info["tool_sha256"]:
        raise RuntimeError(
            f"release companion for {san_real} at {rel_real} ({origin}) has identical SHA-256 "
            f"{rel_info['tool_sha256']} to the sanitizer binary"
        )
    pin = expected_release_sha256 or env_map.get("TSPC_EXPECTED_RELEASE_SHA256", "").strip()
    if pin:
        pin = _validate_hex64(pin, "expected_release_sha256")
        if rel_info["tool_sha256"] != pin:
            raise RuntimeError(
                f"release companion SHA-256 mismatch for {rel_real}: "
                f"got {rel_info['tool_sha256']}, expected {pin}"
            )
    rel_info.update(
        {
            "tool_path": str(candidate),
            "override_used": override_used,
            "companion_origin": origin,
            "override_dir_realpath": str(override_dir_real),
            "tool_realpath_basename_matches": rel_real.name == san_real.name,
            "expected_sha256_checked": bool(pin),
        }
    )
    return rel_real, rel_info


def resolve_release_companion(san_tool_path: Path | str, env: Optional[Mapping[str, str]] = None) -> Path:
    """Resolve and fail-closed validate the non-instrumented Release companion binary."""
    rel_real, _ = _resolve_release_companion_info(san_tool_path, env=env)
    return rel_real


def _make_rlimit_as(limit_bytes: int):
    def _apply():
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))

    return _apply


def _snapshot_file_args(argv_tail: Sequence[str], cwd_real: str) -> list[dict]:
    entries: list[dict] = []
    for idx, raw in enumerate(argv_tail):
        if not raw or raw.startswith("-"):
            continue
        p = Path(raw)
        if not p.is_absolute():
            p = Path(cwd_real) / p
        try:
            if not p.is_file():
                continue
            real = os.path.realpath(p)
            st = os.stat(real)
        except OSError:
            continue
        entry: dict = {
            "arg_index": idx,
            "arg": raw,
            "realpath": real,
            "size_bytes": int(st.st_size),
        }
        if st.st_size <= _MAX_FILE_ARG_HASH_BYTES:
            entry["sha256"] = sha256_file(real)
        else:
            entry["sha256"] = None
            entry["sha256_skipped"] = "size_exceeds_64MiB"
        entries.append(entry)
    return entries


def _exec_wait4(
    cmd: Sequence[str],
    *,
    input_bytes: Optional[bytes] = None,
    cwd: Optional[str | Path] = None,
    env: Optional[Mapping[str, str]] = None,
    rlimit_as_bytes: Optional[int] = None,
) -> tuple[subprocess.CompletedProcess, int]:
    """Execute a single direct child with distinct stdout/stderr files and exact os.wait4 ru_maxrss KiB."""
    str_cmd = [str(c) for c in cmd]
    with tempfile.TemporaryFile(mode="w+b") as f_out, tempfile.TemporaryFile(mode="w+b") as f_err:
        f_in = None
        try:
            if input_bytes is not None:
                f_in = tempfile.TemporaryFile(mode="w+b")
                f_in.write(input_bytes)
                f_in.seek(0)
            preexec = _make_rlimit_as(rlimit_as_bytes) if rlimit_as_bytes is not None else None
            proc = subprocess.Popen(
                str_cmd,
                stdin=f_in if f_in is not None else subprocess.DEVNULL,
                stdout=f_out,
                stderr=f_err,
                cwd=str(cwd) if cwd is not None else None,
                env=dict(env) if env is not None else None,
                preexec_fn=preexec,
            )
            _, status, rusage = os.wait4(proc.pid, 0)
            rc = os.waitstatus_to_exitcode(status)
            # Mark waited on Popen so __del__ does not warn or wait again.
            proc.returncode = rc
        finally:
            if f_in is not None:
                f_in.close()
        f_out.seek(0)
        f_err.seek(0)
        out = f_out.read()
        err = f_err.read()
    peak_rss_kib = int(rusage.ru_maxrss)
    return subprocess.CompletedProcess(str_cmd, rc, stdout=out, stderr=err), peak_rss_kib


def _scan_text_diagnostics(text: str) -> tuple[Optional[str], Optional[str]]:
    san_hit: Optional[str] = None
    for name, pat in _SANITIZER_PATTERNS:
        m = pat.search(text)
        if m:
            san_hit = f"{name}:{m.group(0)}"
            break
    unr_hit: Optional[str] = None
    for name, pat in _UNRAISABLE_PATTERNS:
        m = pat.search(text)
        if m:
            unr_hit = f"{name}:{m.group(0)}"
            break
    return san_hit, unr_hit


def _check_process_hygiene(
    proc: subprocess.CompletedProcess,
    peak_rss_kib: int,
    tag: str,
    role: str,
    *,
    binary_stdout: bool = False,
) -> dict:
    """Enforce strict wait4 RSS, signal, NUL, UTF-8, sanitizer, and unraisable checks on a single child."""
    if peak_rss_kib <= 0:
        raise AssertionError(
            f"memory gate [{tag}/{role}] non-positive wait4 ru_maxrss={peak_rss_kib} KiB"
        )
    if proc.returncode < 0:
        raise AssertionError(
            f"memory gate [{tag}/{role}] terminated by unexpected signal {proc.returncode}"
        )
    nul_out = 0 if binary_stdout else proc.stdout.count(b"\x00")
    nul_err = proc.stderr.count(b"\x00")
    if nul_out or nul_err:
        raise AssertionError(
            f"memory gate [{tag}/{role}] NUL bytes in output (stdout={nul_out}, stderr={nul_err})"
        )
    out_text: Optional[str] = None
    if not binary_stdout:
        try:
            out_text = proc.stdout.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise AssertionError(f"memory gate [{tag}/{role}] invalid UTF-8 on stdout: {exc}") from exc
    try:
        err_text = proc.stderr.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise AssertionError(f"memory gate [{tag}/{role}] invalid UTF-8 on stderr: {exc}") from exc

    err_san, err_unr = _scan_text_diagnostics(err_text)
    if err_san is not None:
        raise AssertionError(
            f"memory gate [{tag}/{role}] sanitizer fatal on stderr ({err_san}): {err_text[:512]}"
        )
    if err_unr is not None:
        raise AssertionError(
            f"memory gate [{tag}/{role}] unraisable diagnostic on stderr ({err_unr}): {err_text[:512]}"
        )
    if out_text is not None:
        out_san, out_unr = _scan_text_diagnostics(out_text)
        if out_san is not None:
            raise AssertionError(
                f"memory gate [{tag}/{role}] sanitizer fatal on stdout ({out_san}): {out_text[:512]}"
            )
        if out_unr is not None:
            raise AssertionError(
                f"memory gate [{tag}/{role}] unraisable diagnostic on stdout ({out_unr}): {out_text[:512]}"
            )

    return {
        "utf8_ok": True,
        "stdout_mode": "binary" if binary_stdout else "utf8",
        "nul_bytes": 0,
        "sanitizer_fatal": None,
        "unraisable_detected": None,
        "signal": None,
        "wait4_authoritative": True,
        "stdout_sha256": _sha256_bytes(proc.stdout),
        "stderr_sha256": _sha256_bytes(proc.stderr),
    }


def _run_validator(
    validate: Optional[Callable[[subprocess.CompletedProcess], None]],
    proc: subprocess.CompletedProcess,
    tag: str,
    role: str,
) -> bool:
    if validate is None:
        return False
    try:
        validate(proc)
    except Exception as exc:
        raise AssertionError(f"memory gate [{tag}/{role}] validation failed: {exc}") from exc
    return True


def _next_ids(case_id: str, argv_logical_sha: str, input_id: str) -> tuple[str, int]:
    with _STATE_LOCK:
        seq = next(_INVOCATION_SEQ)
        rep_key = (case_id, argv_logical_sha, input_id)
        rep = _REPETITION_COUNTS.get(rep_key, 0)
        _REPETITION_COUNTS[rep_key] = rep + 1
    return f"{case_id}#{seq}", rep


def _build_logical_argv_and_input_id(
    argv_tail: Sequence[str],
    file_args: Sequence[dict],
    input_sha: Optional[str],
    input_bytes: int,
) -> tuple[list[str], str, list[dict], str]:
    """Produce deterministic redacted argv tokens, file_arg IDs, and input_id with zero raw private paths."""
    by_idx = {e["arg_index"]: e for e in file_args}
    logical: list[str] = []
    file_ids: list[dict] = []
    for idx, raw in enumerate(argv_tail):
        if idx in by_idx:
            fe = by_idx[idx]
            fid = fe["sha256"] if fe.get("sha256") else f"size:{fe['size_bytes']}"
            name = Path(fe["realpath"]).name
            logical.append(f"<file:{name}:{fid[:12]}>")
            item = {
                "arg_index": idx,
                "name": name,
                "size_bytes": fe["size_bytes"],
                "sha256": fe.get("sha256"),
            }
            if "sha256_skipped" in fe:
                item["sha256_skipped"] = fe["sha256_skipped"]
            file_ids.append(item)
        elif raw.startswith("/") or raw.startswith("\\"):
            # Redact non-file absolute paths (e.g. temp dirs / roots) while keeping deterministic hash.
            logical.append(f"<abs:{_sha256_bytes(raw.encode('utf-8'))[:12]}>")
        else:
            logical.append(raw)
    argv_logical_sha = _canonical_sha256(logical)
    input_id = _canonical_sha256(
        {"stdin_sha256": input_sha, "stdin_bytes": input_bytes, "file_arg_ids": file_ids}
    )
    return logical, argv_logical_sha, file_ids, input_id


def _stream_range_sha256(fd: int, offset: int, length: int) -> str:
    h = hashlib.sha256()
    remaining = length
    pos = offset
    while remaining > 0:
        chunk = os.pread(fd, min(1 << 20, remaining), pos)
        if not chunk:
            break
        h.update(chunk)
        pos += len(chunk)
        remaining -= len(chunk)
    if remaining != 0:
        raise ValueError(f"short read while hashing range [{offset}, {offset + length}): missing {remaining} bytes")
    return h.hexdigest()


def _seek_data_extents_digest(fd: int, start: int, end: int) -> tuple[str, str, int]:
    """Hash a potentially huge sparse range [start, end) without materializing holes.

    Uses SEEK_DATA/SEEK_HOLE when available; falls back to bounded chunk streaming otherwise.
    Returns (mode, canonical_sha256, extent_count).
    """
    length = end - start
    if length <= _MAX_FILE_ARG_HASH_BYTES:
        return "full_stream", _stream_range_sha256(fd, start, length), 1 if length > 0 else 0
    if not (hasattr(os, "SEEK_DATA") and hasattr(os, "SEEK_HOLE")):
        return "full_stream_no_seek_data", _stream_range_sha256(fd, start, length), 1
    extents: list[dict] = []
    pos = start
    try:
        while pos < end:
            try:
                data_start = os.lseek(fd, pos, os.SEEK_DATA)
            except OSError as exc:
                if exc.errno == errno.ENXIO:
                    break
                raise
            if data_start >= end:
                break
            if data_start < pos:
                data_start = pos
            try:
                hole_start = os.lseek(fd, data_start, os.SEEK_HOLE)
            except OSError as exc:
                if exc.errno == errno.ENXIO:
                    hole_start = end
                else:
                    raise
            seg_end = min(hole_start, end)
            if seg_end > data_start:
                seg_len = seg_end - data_start
                extents.append(
                    {
                        "offset": data_start - start,
                        "length": seg_len,
                        "sha256": _stream_range_sha256(fd, data_start, seg_len),
                    }
                )
            pos = seg_end
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            return "full_stream_fallback", _stream_range_sha256(fd, start, length), 1
        raise
    payload = {"mode": "seek_data_extents_v1", "length": length, "extents": extents}
    return "seek_data_extents_v1", _canonical_sha256(payload), len(extents)


_INT64_MAX = (1 << 63) - 1


def _is_strict_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _open_dir_nofollow(dir_path: str | Path) -> tuple[int, os.stat_result]:
    """Open a directory with O_NOFOLLOW (rejecting symlink leaves) and return (fd, fstat)."""
    p = Path(dir_path)
    if ".." in p.parts:
        raise ValueError(f"directory path must not contain '..' traversal: {p.name}")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"directory must not be a symlink: {p.name}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"expected directory: {p.name}")
        return fd, st
    except Exception:
        os.close(fd)
        raise


def _open_rel_file_nofollow(root_fd: int, rel_path: str) -> tuple[int, os.stat_result, str]:
    """Walk lexical components relative to root_fd using O_NOFOLLOW on every segment and return (fd, fstat, rel_posix)."""
    parts = Path(rel_path).parts
    if not parts or any(pt in ("", ".", "..") for pt in parts):
        raise ValueError(f"invalid relative fixture path: {rel_path!r}")
    if Path(rel_path).is_absolute():
        raise ValueError(f"fixture path must be relative to root_fd: {rel_path!r}")
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.dup(root_fd)
    try:
        for seg in parts[:-1]:
            try:
                nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError(f"external fixture path contains symlink directory component: {seg!r}") from exc
                raise
            os.close(cur_fd)
            cur_fd = nxt_fd
        try:
            leaf_fd = os.open(parts[-1], file_flags, dir_fd=cur_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"external fixture must not be a symlink: {parts[-1]!r}") from exc
            raise
    finally:
        os.close(cur_fd)
    try:
        st = os.fstat(leaf_fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"external fixture must be a regular file: {rel_path!r}")
        return leaf_fd, st, "/".join(parts)
    except Exception:
        os.close(leaf_fd)
        raise


def _snapshot_closed_dir_inventory(
    root_dir: str | Path,
    *,
    expected_dir_files: Optional[Sequence[str]] = None,
    allow_hardlinks: bool = False,
) -> tuple[dict, int, os.stat_result]:
    """Capture closed, symlink-free, hardlink-checked directory inventory via dir_fd."""
    root_fd, root_st = _open_dir_nofollow(root_dir)
    try:
        names = sorted(os.listdir(root_fd))
        entries: list[dict] = []
        seen_inodes: dict[tuple[int, int], str] = {}
        file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        for nm in names:
            if nm in (".", ".."):
                continue
            lst = os.lstat(nm, dir_fd=root_fd)
            if stat.S_ISLNK(lst.st_mode):
                raise ValueError(f"unexpected symlink in closed fixture root: {nm!r}")
            if not stat.S_ISREG(lst.st_mode):
                raise ValueError(f"unexpected non-regular entry in closed fixture root: {nm!r}")
            fd = os.open(nm, file_flags, dir_fd=root_fd)
            try:
                fst = os.fstat(fd)
            finally:
                os.close(fd)
            if not allow_hardlinks and fst.st_nlink != 1:
                raise ValueError(f"unexpected hardlink alias (nlink={fst.st_nlink}) in closed fixture root: {nm!r}")
            id_key = (int(fst.st_dev), int(fst.st_ino))
            if id_key in seen_inodes:
                raise ValueError(
                    f"accidental inode alias between {seen_inodes[id_key]!r} and {nm!r} in closed fixture root"
                )
            seen_inodes[id_key] = nm
            entries.append(
                {
                    "name": nm,
                    "size_bytes": int(fst.st_size),
                    "nlink": int(fst.st_nlink),
                    "inode_id": _sha256_bytes(f"{fst.st_dev}:{fst.st_ino}".encode("utf-8"))[:16],
                }
            )
        if expected_dir_files is not None:
            exp_sorted = sorted(expected_dir_files)
            if len(exp_sorted) != len(set(exp_sorted)):
                raise ValueError(f"duplicate entry in expected_dir_files: {exp_sorted!r}")
            if names != exp_sorted:
                raise ValueError(
                    f"closed fixture directory inventory mismatch: got {names!r}, expected {exp_sorted!r}"
                )
        inv = {
            "closed_verified": expected_dir_files is not None,
            "root_inode_id": _sha256_bytes(f"{root_st.st_dev}:{root_st.st_ino}".encode("utf-8"))[:16],
            "expected_files": sorted(expected_dir_files) if expected_dir_files is not None else None,
            "actual_files": names,
            "entries": entries,
        }
        return inv, root_fd, root_st
    except Exception:
        os.close(root_fd)
        raise


def _snapshot_external_fixtures(
    fixtures: Optional[Sequence[Mapping]],
    *,
    root_dir: Optional[str | Path] = None,
    allow_hardlinks: bool = False,
) -> list[dict]:
    """Snapshot explicitly declared external fixture files (closed, symlink-free, O(allocated) sparse-safe).

    Implements Storage.cpp:423-446 slice-relative request validation with overflow-safe int64 bounds
    BEFORE any physical read of the selected range. Never scans arbitrary directories or leaks raw
    private paths. Checks lexical components before resolution, opens relative to root_fd with
    O_NOFOLLOW, verifies fstat metadata (dev/ino/nlink), rejects hardlink/inode aliases across
    distinct filenames (while permitting multi-slice sharing of the same declared file), and
    rejects duplicate identical declarations. Preserves invalid descriptor strings verbatim.
    """
    if not fixtures:
        return []
    root_fd: Optional[int] = None
    root_path_obj: Optional[Path] = None
    if root_dir is not None:
        root_fd, _ = _open_dir_nofollow(root_dir)
        root_path_obj = Path(root_dir)

    out: list[dict] = []
    seen_decl_keys: set[tuple] = set()
    inode_to_file: dict[tuple[int, int], str] = {}
    try:
        for entry in fixtures:
            raw_path = Path(entry["path"])
            if ".." in raw_path.parts:
                raise ValueError(f"external fixture path must not contain '..' traversal: {raw_path.name}")
            if root_fd is not None and root_path_obj is not None:
                # Lexical relative check BEFORE any realpath resolution.
                if raw_path.is_absolute():
                    try:
                        rel_path = str(raw_path.relative_to(root_path_obj))
                    except ValueError as exc:
                        raise ValueError(f"external fixture escapes external_root_dir: {raw_path.name}") from exc
                else:
                    rel_path = str(raw_path)
                fd, st, rel_name = _open_rel_file_nofollow(root_fd, rel_path)
            else:
                lst = os.lstat(raw_path)
                if stat.S_ISLNK(lst.st_mode):
                    raise ValueError(f"external fixture must not be a symlink: {raw_path.name}")
                if not stat.S_ISREG(lst.st_mode):
                    raise ValueError(f"external fixture must be a regular file: {raw_path.name}")
                fd = os.open(str(raw_path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        raise ValueError(f"external fixture must be a regular file: {raw_path.name}")
                except Exception:
                    os.close(fd)
                    raise
                rel_name = raw_path.name

            try:
                if not allow_hardlinks and st.st_nlink != 1:
                    raise ValueError(f"external fixture must not have hardlink alias (nlink={st.st_nlink}): {rel_name}")
                ino_key = (int(st.st_dev), int(st.st_ino))
                if ino_key in inode_to_file and inode_to_file[ino_key] != rel_name:
                    raise ValueError(
                        f"accidental inode alias between {inode_to_file[ino_key]!r} and {rel_name!r}"
                    )
                inode_to_file[ino_key] = rel_name

                decl_key = (
                    rel_name,
                    str(entry.get("manifest_offset")),
                    str(entry.get("manifest_length")),
                    str(entry.get("rel_offset")),
                    str(entry.get("rel_length")),
                    str(entry.get("slice_offset")),
                    str(entry.get("slice_length")),
                    entry.get("source_ordinal"),
                    entry.get("semantic_tag"),
                )
                if decl_key in seen_decl_keys:
                    raise ValueError(f"duplicate external fixture declaration for {rel_name!r}")
                seen_decl_keys.add(decl_key)

                size_bytes = int(st.st_size)
                whole_mode, whole_sha, whole_extents = _seek_data_extents_digest(fd, 0, size_bytes)
                rec: dict = {
                    "name": entry.get("name") or rel_name,
                    "base_rel_name": rel_name,
                    "size_bytes": size_bytes,
                    "nlink": int(st.st_nlink),
                    "inode_id": _sha256_bytes(f"{st.st_dev}:{st.st_ino}".encode("utf-8"))[:16],
                    "whole_digest_mode": whole_mode,
                    "whole_sha256": whole_sha,
                    "whole_extent_count": whole_extents,
                    "is_symlink": False,
                }
                for opt_k in ("source_ordinal", "semantic_tag", "descriptor_raw", "descriptor_status"):
                    if opt_k in entry and entry[opt_k] is not None:
                        rec[opt_k] = entry[opt_k]

                has_manifest = ("manifest_offset" in entry) or ("manifest_length" in entry)
                if has_manifest:
                    m_off = entry.get("manifest_offset")
                    m_len = entry.get("manifest_length")
                    rec["manifest_offset"] = m_off
                    rec["manifest_length"] = m_len
                    explicit_status = entry.get("descriptor_status")
                    if explicit_status is not None and explicit_status != "valid":
                        rec["manifest_span_valid"] = False
                        rec["manifest_span_oob"] = explicit_status == "truncated_beyond_file"
                        rec["manifest_span_digest_mode"] = None
                        rec["manifest_span_sha256"] = None
                        rec["manifest_span_extent_count"] = 0
                        m_valid = False
                    elif not (_is_strict_int(m_off) and _is_strict_int(m_len)):
                        rec["manifest_span_valid"] = False
                        rec["manifest_span_oob"] = False
                        rec["manifest_span_digest_mode"] = None
                        rec["manifest_span_sha256"] = None
                        rec["manifest_span_extent_count"] = 0
                        rec.setdefault("descriptor_status", "invalid_offset_syntax_or_negative")
                        m_valid = False
                    elif m_off < 0 or m_len < 0:
                        rec["manifest_span_valid"] = False
                        rec["manifest_span_oob"] = False
                        rec["manifest_span_digest_mode"] = None
                        rec["manifest_span_sha256"] = None
                        rec["manifest_span_extent_count"] = 0
                        rec.setdefault("descriptor_status", "invalid_offset_syntax_or_negative")
                        m_valid = False
                    elif m_off > _INT64_MAX or m_len > _INT64_MAX or m_off > _INT64_MAX - m_len:
                        rec["manifest_span_valid"] = False
                        rec["manifest_span_oob"] = False
                        rec["manifest_span_digest_mode"] = None
                        rec["manifest_span_sha256"] = None
                        rec["manifest_span_extent_count"] = 0
                        rec.setdefault("descriptor_status", "invalid_span_overflow_i64")
                        m_valid = False
                    elif m_off + m_len > size_bytes:
                        rec["manifest_span_valid"] = False
                        rec["manifest_span_oob"] = True
                        rec["manifest_span_digest_mode"] = None
                        rec["manifest_span_sha256"] = None
                        rec["manifest_span_extent_count"] = 0
                        rec.setdefault("descriptor_status", "truncated_beyond_file")
                        m_valid = False
                    else:
                        mmode, msha, mext = _seek_data_extents_digest(fd, m_off, m_off + m_len)
                        rec["manifest_span_valid"] = True
                        rec["manifest_span_oob"] = False
                        rec["manifest_span_digest_mode"] = mmode
                        rec["manifest_span_sha256"] = msha
                        rec["manifest_span_extent_count"] = mext
                        rec.setdefault("descriptor_status", "valid")
                        m_valid = True

                    if ("rel_offset" in entry) or ("rel_length" in entry):
                        r_off = entry.get("rel_offset")
                        r_len = entry.get("rel_length")
                        rec["rel_offset"] = r_off
                        rec["rel_length"] = r_len
                        if not m_valid:
                            rec["request_valid"] = False
                            rec["request_status"] = "invalid_manifest_span"
                            rec["physical_offset"] = None
                            rec["physical_length"] = None
                            rec["selected_digest_mode"] = None
                            rec["selected_sha256"] = None
                            rec["selected_extent_count"] = 0
                        elif not (_is_strict_int(r_off) and _is_strict_int(r_len)) or r_off < 0 or r_len < 0:
                            rec["request_valid"] = False
                            rec["request_status"] = "invalid_request_overflow_or_negative"
                            rec["physical_offset"] = None
                            rec["physical_length"] = None
                            rec["selected_digest_mode"] = None
                            rec["selected_sha256"] = None
                            rec["selected_extent_count"] = 0
                        elif r_off > m_len or r_len > m_len - r_off:
                            rec["request_valid"] = False
                            rec["request_status"] = "invalid_outside_manifest_slice"
                            rec["physical_offset"] = None
                            rec["physical_length"] = None
                            rec["selected_digest_mode"] = None
                            rec["selected_sha256"] = None
                            rec["selected_extent_count"] = 0
                        else:
                            phys_off = m_off + r_off
                            smode, ssha, sext = _seek_data_extents_digest(fd, phys_off, phys_off + r_len)
                            rec["request_valid"] = True
                            rec["request_status"] = "valid"
                            rec["physical_offset"] = phys_off
                            rec["physical_length"] = r_len
                            rec["selected_digest_mode"] = smode
                            rec["selected_sha256"] = ssha
                            rec["selected_extent_count"] = sext
                else:
                    slice_off = entry.get("slice_offset")
                    slice_len = entry.get("slice_length")
                    if slice_off is not None and slice_len is not None:
                        if not (_is_strict_int(slice_off) and _is_strict_int(slice_len)) or slice_off < 0 or slice_len < 0:
                            raise ValueError(f"invalid slice bounds ({slice_off!r}, {slice_len!r}) for {rec['name']}")
                        rec["slice_offset"] = slice_off
                        rec["slice_length"] = slice_len
                        if slice_off > _INT64_MAX - slice_len or slice_off + slice_len > size_bytes:
                            rec["slice_oob"] = True
                            rec["slice_digest_mode"] = None
                            rec["slice_sha256"] = None
                            rec["slice_extent_count"] = 0
                        else:
                            smode, ssha, sext = _seek_data_extents_digest(fd, slice_off, slice_off + slice_len)
                            rec["slice_oob"] = False
                            rec["slice_digest_mode"] = smode
                            rec["slice_sha256"] = ssha
                            rec["slice_extent_count"] = sext

                orig = entry.get("original_snapshot")
                if isinstance(orig, Mapping):
                    o_whole = orig.get("whole_sha256")
                    rec["original_whole_sha256"] = o_whole
                    rec["whole_changed_vs_original"] = (o_whole is not None and o_whole != rec["whole_sha256"])
                    if "manifest_span_sha256" in orig:
                        o_mspan = orig.get("manifest_span_sha256")
                        rec["original_manifest_span_sha256"] = o_mspan
                        rec["manifest_span_changed_vs_original"] = (
                            o_mspan is not None and rec.get("manifest_span_sha256") != o_mspan
                        )
                    if "selected_sha256" in orig:
                        o_sel = orig.get("selected_sha256")
                        rec["original_selected_sha256"] = o_sel
                        rec["selected_changed_vs_original"] = (
                            o_sel is not None and rec.get("selected_sha256") != o_sel
                        )
                    elif rec.get("request_valid") is True and rec.get("physical_offset") is not None and "selected_sha256_fn" in orig:
                        rec["original_selected_sha256"] = orig["selected_sha256_fn"](rec["physical_offset"], rec["physical_length"])
            finally:
                os.close(fd)
            out.append(rec)
    finally:
        if root_fd is not None:
            os.close(root_fd)
    return out


def _check_relative_root_tokens(
    argv_tail: Sequence[str],
    cwd_real: str,
    external_root_dir: Optional[str | Path],
    *,
    expected_root_token: Optional[str] = None,
    root_arg_index: Optional[int] = None,
    expected_model_arg_index: Optional[int] = None,
) -> list[dict]:
    """Fail-closed validate argv directory or model-parent binding to external_root_dir using dir_fd + O_NOFOLLOW."""
    if external_root_dir is None:
        if expected_root_token is not None or expected_model_arg_index is not None:
            raise ValueError("expected_root_token/expected_model_arg_index require external_root_dir")
        return []
    root_fd, root_st = _open_dir_nofollow(external_root_dir)
    cwd_fd, _ = _open_dir_nofollow(cwd_real)
    checks: list[dict] = []
    try:
        root_key = (int(root_st.st_dev), int(root_st.st_ino))
        if expected_root_token is not None:
            if ".." in Path(expected_root_token).parts:
                raise ValueError(f"expected_root_token must not contain '..': {expected_root_token!r}")
            idx = 0 if root_arg_index is None else root_arg_index
            if idx < 0 or idx >= len(argv_tail):
                raise ValueError(f"root_arg_index {idx} out of range for argv_tail len={len(argv_tail)}")
            tok = argv_tail[idx]
            if tok != expected_root_token:
                raise ValueError(f"argv[{idx}] token {tok!r} != expected_root_token {expected_root_token!r}")
            if ".." in Path(tok).parts:
                raise ValueError(f"relative argv token escapes cwd: {tok!r}")
            cand_fd, cand_st = _open_dir_nofollow(Path(cwd_real) / tok)
            try:
                cand_key = (int(cand_st.st_dev), int(cand_st.st_ino))
            finally:
                os.close(cand_fd)
            if cand_key != root_key:
                raise ValueError(
                    f"root binding mismatch: argv[{idx}]={tok!r} under cwd does not match external_root_dir inode"
                )
            checks.append({
                "kind": "root_dir",
                "arg_index": idx,
                "token": tok,
                "matches_external_root": True,
                "is_symlink": False,
                "root_inode_id": _sha256_bytes(f"{root_st.st_dev}:{root_st.st_ino}".encode("utf-8"))[:16],
            })
        elif expected_model_arg_index is not None:
            idx = expected_model_arg_index
            if idx < 0 or idx >= len(argv_tail):
                raise ValueError(f"expected_model_arg_index {idx} out of range for argv_tail len={len(argv_tail)}")
            model_raw = Path(argv_tail[idx])
            if ".." in model_raw.parts:
                raise ValueError(f"model path must not contain '..': {model_raw.name}")
            mp_fd, mp_st = _open_dir_nofollow(model_raw.parent)
            try:
                mp_key = (int(mp_st.st_dev), int(mp_st.st_ino))
            finally:
                os.close(mp_fd)
            if mp_key != root_key:
                raise ValueError("model parent directory inode does not match external_root_dir inode")
            m_fd, m_st, m_rel = _open_rel_file_nofollow(root_fd, model_raw.name)
            os.close(m_fd)
            checks.append({
                "kind": "model_parent",
                "arg_index": idx,
                "model_name": m_rel,
                "matches_external_root": True,
                "is_symlink": False,
                "model_inode_id": _sha256_bytes(f"{m_st.st_dev}:{m_st.st_ino}".encode("utf-8"))[:16],
            })
        else:
            # No unbound optional root silently accepted: if any '.' or relative token exists, verify match.
            matched = False
            for idx, tok in enumerate(argv_tail):
                if tok.startswith("/") or tok.startswith("\\") or tok.startswith("-"):
                    continue
                if ".." in Path(tok).parts:
                    raise ValueError(f"relative argv token escapes cwd: {tok!r}")
                cand = Path(cwd_real) / tok
                if os.path.lexists(cand):
                    lst = os.lstat(cand)
                    if stat.S_ISLNK(lst.st_mode):
                        raise ValueError(f"relative argv token resolves to symlink: {tok!r}")
                    if stat.S_ISDIR(lst.st_mode):
                        cand_fd, cand_st = _open_dir_nofollow(cand)
                        try:
                            if (int(cand_st.st_dev), int(cand_st.st_ino)) == root_key:
                                checks.append({
                                    "kind": "root_dir",
                                    "arg_index": idx,
                                    "token": tok,
                                    "matches_external_root": True,
                                    "is_symlink": False,
                                })
                                matched = True
                        finally:
                            os.close(cand_fd)
            if not matched:
                raise ValueError(
                    "external_root_dir supplied without matching root token or expected_model_arg_index"
                )
    finally:
        os.close(root_fd)
        os.close(cwd_fd)
    return checks


# Explicit versioned typed projection for cross-invocation stable external fixture identity.
# Excludes ONLY the ephemeral per-instance filesystem allocation identifier ("inode_id");
# every other descriptor, span, request, original/mutation, and link-count field is retained.
_STABLE_EXTERNAL_FIXTURE_PROJECTION_VERSION = "external_fixture_logical_v1"
_STABLE_EXTERNAL_FIXTURE_FIELDS = (
    "name",
    "base_rel_name",
    "size_bytes",
    "nlink",
    "whole_digest_mode",
    "whole_sha256",
    "whole_extent_count",
    "is_symlink",
    "source_ordinal",
    "semantic_tag",
    "descriptor_raw",
    "descriptor_status",
    "manifest_offset",
    "manifest_length",
    "manifest_span_valid",
    "manifest_span_oob",
    "manifest_span_digest_mode",
    "manifest_span_sha256",
    "manifest_span_extent_count",
    "rel_offset",
    "rel_length",
    "request_valid",
    "request_status",
    "physical_offset",
    "physical_length",
    "selected_digest_mode",
    "selected_sha256",
    "selected_extent_count",
    "slice_offset",
    "slice_length",
    "slice_oob",
    "slice_digest_mode",
    "slice_sha256",
    "slice_extent_count",
    "original_whole_sha256",
    "whole_changed_vs_original",
    "original_manifest_span_sha256",
    "manifest_span_changed_vs_original",
    "original_selected_sha256",
    "selected_changed_vs_original",
)
_KNOWN_EXTERNAL_FIXTURE_KEYS = frozenset(_STABLE_EXTERNAL_FIXTURE_FIELDS) | {"inode_id"}


def _stable_external_fixture_view(rec: Mapping) -> dict:
    """Build the typed cross-run stable projection of one external fixture record.

    Requires 'inode_id' to be present (for intra-invocation physical provenance), rejects any
    unrecognized key loudly (no silent stripping), and excludes ONLY 'inode_id'.
    """
    ino = rec.get("inode_id")
    if not isinstance(ino, str) or not ino:
        raise ValueError("external fixture record missing required physical 'inode_id'")
    unknown = sorted(set(rec.keys()) - _KNOWN_EXTERNAL_FIXTURE_KEYS)
    if unknown:
        raise ValueError(f"external fixture record contains unknown keys not in typed projection: {unknown}")
    proj: dict = {"projection_version": _STABLE_EXTERNAL_FIXTURE_PROJECTION_VERSION}
    for k in _STABLE_EXTERNAL_FIXTURE_FIELDS:
        if k in rec:
            proj[k] = rec[k]
    return proj


def _external_context_id(fixtures: Sequence[Mapping]) -> Optional[str]:
    """Cross-invocation stable content/descriptor/span identity (excludes only ephemeral inode_id)."""
    if not fixtures:
        return None
    return _canonical_sha256([_stable_external_fixture_view(e) for e in fixtures])


def _external_physical_id(fixtures: Sequence[Mapping]) -> Optional[str]:
    """Intra-invocation physical provenance digest (includes inode_id; detects inode-only swaps)."""
    if not fixtures:
        return None
    for e in fixtures:
        ino = e.get("inode_id")
        if not isinstance(ino, str) or not ino:
            raise ValueError("external fixture record missing required physical 'inode_id'")
    return _canonical_sha256(list(fixtures))


def _invocation_key(
    case_id: str,
    repetition_index: int,
    tool_name: str,
    argv_logical_sha: str,
    input_id: str,
) -> str:
    return _canonical_sha256(
        {
            "case_id": case_id,
            "repetition_index": repetition_index,
            "tool_name": tool_name,
            "argv_logical_sha256": argv_logical_sha,
            "input_id": input_id,
        }
    )


def publish_record(rec: Mapping) -> dict:
    """Return a deterministic, raw-private-path-free view of a gate record suitable for published ledgers."""

    def _pub_leg(leg: Mapping) -> dict:
        return {
            "tool_name": leg.get("tool_name") or Path(str(leg.get("tool_realpath") or leg.get("tool_path") or "")).name,
            "tool_sha256": leg.get("tool_sha256"),
            "tool_sha256_post": leg.get("tool_sha256_post"),
            "tool_immutable": leg.get("tool_immutable"),
            "tool_realpath_sha256": leg.get("tool_realpath_sha256"),
            "instrumented": leg.get("instrumented"),
            "has_asan": leg.get("has_asan"),
            "has_ubsan": leg.get("has_ubsan"),
            "dual_sanitizers_complete": leg.get("dual_sanitizers_complete"),
            "unresolved_libs": leg.get("unresolved_libs", []),
            "override_used": leg.get("override_used", False),
            "expected_sha256_checked": leg.get("expected_sha256_checked", False),
            "role_cache_hit": leg.get("role_cache_hit"),
            "argv_logical": leg.get("argv_logical"),
            "argv_logical_sha256": leg.get("argv_logical_sha256"),
            "input_id": leg.get("input_id"),
            "input_sha256": leg.get("input_sha256"),
            "input_bytes": leg.get("input_bytes"),
            "file_arg_ids": leg.get("file_arg_ids"),
            "file_args_immutable": leg.get("file_args_immutable"),
            "external_context_id": leg.get("external_context_id"),
            "external_physical_id": leg.get("external_physical_id"),
            "external_fixtures": leg.get("external_fixtures"),
            "external_fixtures_immutable": leg.get("external_fixtures_immutable"),
            "dir_inventory": leg.get("dir_inventory"),
            "dir_inventory_immutable": leg.get("dir_inventory_immutable"),
            "relative_root_checks": leg.get("relative_root_checks"),
            "exec_is_absolute": leg.get("exec_is_absolute"),
            "cwd_id": leg.get("cwd_id"),
            "env_sha256": leg.get("env_sha256"),
            "requested_limit_bytes": leg.get("requested_limit_bytes"),
            "requested_limit_kib": leg.get("requested_limit_kib"),
            "rlimit_as_bytes": leg.get("rlimit_as_bytes"),
            "rlimit_as_enforced": leg.get("rlimit_as_enforced"),
            "peak_rss_kib": leg.get("peak_rss_kib"),
            "rss_limit_kib": leg.get("rss_limit_kib"),
            "rss_ok": leg.get("rss_ok"),
            "wait4_authoritative": leg.get("wait4_authoritative"),
            "returncode": leg.get("returncode"),
            "stdout_bytes": leg.get("stdout_bytes"),
            "stdout_sha256": leg.get("stdout_sha256"),
            "stderr_bytes": leg.get("stderr_bytes"),
            "stderr_sha256": leg.get("stderr_sha256"),
            "stdout_mode": leg.get("stdout_mode"),
            "utf8_ok": leg.get("utf8_ok"),
            "nul_bytes": leg.get("nul_bytes"),
            "sanitizer_fatal": leg.get("sanitizer_fatal"),
            "unraisable_detected": leg.get("unraisable_detected"),
            "signal": leg.get("signal"),
            "validated": leg.get("validated"),
        }

    out = {
        "invocation_id": rec.get("invocation_id"),
        "invocation_key": rec.get("invocation_key"),
        "case_id": rec.get("case_id"),
        "repetition_index": rec.get("repetition_index"),
        "label": rec.get("label"),
        "mode": rec.get("mode"),
        "argv_logical": rec.get("argv_logical"),
        "argv_logical_sha256": rec.get("argv_logical_sha256"),
        "input_id": rec.get("input_id"),
        "external_context_id": rec.get("external_context_id"),
        "external_physical_id": rec.get("external_physical_id"),
    }
    if rec.get("mode") == "dual_asan_rss_and_release_rlimit_as":
        out["release_companion"] = _pub_leg(rec["release_companion"])
        out["asan_run"] = _pub_leg(rec["asan_run"])
        out["pairing"] = dict(rec.get("pairing") or {})
    else:
        out.update(_pub_leg(rec))
    return out


def _describe_env(env: Optional[Mapping[str, str]]) -> tuple[str, dict[str, Optional[str]]]:
    effective = dict(os.environ if env is None else env)
    relevant = {k: effective.get(k) for k in _RELEVANT_ENV_KEYS if k in effective}
    return _canonical_sha256(effective), relevant


def run_with_memory_gate(
    cmd: Sequence[str],
    *,
    input: Optional[bytes] = None,
    cwd: Optional[str | Path] = None,
    env: Optional[Mapping[str, str]] = None,
    limit_bytes: int = MEMORY_LIMIT_BYTES,
    record_list: Optional[list[dict]] = None,
    label: Optional[str] = None,
    case_id: Optional[str] = None,
    validate: Optional[Callable[[subprocess.CompletedProcess], None]] = None,
    binary_stdout: bool = False,
    require_both_sanitizers: bool = True,
    expected_release_sha256: Optional[str] = None,
    expected_san_sha256: Optional[str] = None,
    external_fixtures: Optional[Sequence[Mapping]] = None,
    external_root_dir: Optional[str | Path] = None,
    expected_root_token: Optional[str] = None,
    root_arg_index: Optional[int] = None,
    expected_model_arg_index: Optional[int] = None,
    expected_dir_files: Optional[Sequence[str]] = None,
    allow_hardlinks: bool = False,
) -> subprocess.CompletedProcess:
    """Run cmd under the approved dual-acceptance memory gate and record proof metadata."""
    if limit_bytes <= 0:
        raise ValueError(f"limit_bytes must be positive, got {limit_bytes}")
    if limit_bytes > MEMORY_LIMIT_BYTES:
        raise ValueError(
            f"limit_bytes {limit_bytes} exceeds approved ceiling {MEMORY_LIMIT_BYTES}"
        )
    limit_kib = limit_bytes // 1024
    str_cmd = [str(c) for c in cmd]
    argv_tail = str_cmd[1:]
    argv_tail_sha = _canonical_sha256(argv_tail)
    cwd_real = os.path.realpath(str(cwd) if cwd is not None else os.getcwd())
    env_map = os.environ if env is None else env
    env_sha, relevant_env = _describe_env(env_map)
    input_sha = _sha256_bytes(input) if input is not None else None
    input_bytes = len(input) if input is not None else 0

    tool = Path(str_cmd[0])
    exec_is_absolute = tool.is_absolute()
    if not exec_is_absolute:
        raise ValueError(f"executable path must be absolute to prevent cwd-relative ambiguity: {str_cmd[0]!r}")
    tool_info = inspect_binary(tool, env=env_map)
    exec_cmd = [tool_info["tool_realpath"], *argv_tail]
    tag = label or tool.name
    eff_case_id = case_id or tag
    cwd_id = _sha256_bytes(cwd_real.encode("utf-8"))
    files_pre_init = _snapshot_file_args(argv_tail, cwd_real)
    dir_inv_init: Optional[dict] = None
    if external_root_dir is not None:
        dir_inv_init, _rfd, _ = _snapshot_closed_dir_inventory(
            external_root_dir, expected_dir_files=expected_dir_files, allow_hardlinks=allow_hardlinks
        )
        os.close(_rfd)
    ext_pre_init = _snapshot_external_fixtures(
        external_fixtures, root_dir=external_root_dir, allow_hardlinks=allow_hardlinks
    )
    ext_context_id = _external_context_id(ext_pre_init)
    ext_physical_id = _external_physical_id(ext_pre_init)
    rel_root_checks = _check_relative_root_tokens(
        argv_tail,
        cwd_real,
        external_root_dir,
        expected_root_token=expected_root_token,
        root_arg_index=root_arg_index,
        expected_model_arg_index=expected_model_arg_index,
    )
    argv_logical, argv_logical_sha, file_arg_ids, input_id = _build_logical_argv_and_input_id(
        argv_tail, files_pre_init, input_sha, input_bytes
    )
    invocation_id, repetition_index = _next_ids(eff_case_id, argv_logical_sha, input_id)
    inv_key = _invocation_key(eff_case_id, repetition_index, tool_info["tool_name"], argv_logical_sha, input_id)

    if not tool_info["instrumented"]:
        rel_pin = expected_release_sha256 or env_map.get("TSPC_EXPECTED_RELEASE_SHA256", "").strip()
        if rel_pin:
            rel_pin = _validate_hex64(rel_pin, "expected_release_sha256")
            if tool_info["tool_sha256"] != rel_pin:
                raise RuntimeError(
                    f"release tool SHA-256 mismatch for {tool_info['tool_realpath']}: "
                    f"got {tool_info['tool_sha256']}, expected {rel_pin}"
                )
        files_pre = files_pre_init
        proc, peak_rss_kib = _exec_wait4(
            exec_cmd, input_bytes=input, cwd=cwd_real, env=env_map, rlimit_as_bytes=limit_bytes
        )
        tool_sha_post = sha256_file(tool_info["tool_realpath"])
        tool_immutable = tool_sha_post == tool_info["tool_sha256"]
        files_post = _snapshot_file_args(argv_tail, cwd_real)
        files_immutable = files_pre == files_post
        ext_post = _snapshot_external_fixtures(
            external_fixtures, root_dir=external_root_dir, allow_hardlinks=allow_hardlinks
        )
        ext_immutable = ext_pre_init == ext_post
        dir_inv_immutable = True
        if external_root_dir is not None:
            dir_inv_post, _rfd2, _ = _snapshot_closed_dir_inventory(
                external_root_dir, expected_dir_files=expected_dir_files, allow_hardlinks=allow_hardlinks
            )
            os.close(_rfd2)
            dir_inv_immutable = dir_inv_init == dir_inv_post
        if not tool_immutable:
            raise AssertionError(
                f"memory gate [{tag}/release] binary mutated during execution: "
                f"pre={tool_info['tool_sha256']} post={tool_sha_post}"
            )
        if not files_immutable:
            raise AssertionError(f"memory gate [{tag}/release] file argument(s) mutated during execution")
        if not ext_immutable:
            raise AssertionError(f"memory gate [{tag}/release] external fixture(s) mutated during execution")
        if not dir_inv_immutable:
            raise AssertionError(f"memory gate [{tag}/release] fixture directory inventory changed during execution")
        hygiene = _check_process_hygiene(proc, peak_rss_kib, tag, "release", binary_stdout=binary_stdout)
        validated = _run_validator(validate, proc, tag, "release")
        rec = {
            "invocation_id": invocation_id,
            "invocation_key": inv_key,
            "case_id": eff_case_id,
            "repetition_index": repetition_index,
            "label": tag,
            "mode": "release",
            **tool_info,
            "tool_sha256_post": tool_sha_post,
            "tool_immutable": tool_immutable,
            "expected_sha256_checked": bool(rel_pin),
            "argv": str_cmd,
            "argv_tail_sha256": argv_tail_sha,
            "argv_logical": argv_logical,
            "argv_logical_sha256": argv_logical_sha,
            "cwd_realpath": cwd_real,
            "cwd_id": cwd_id,
            "env_sha256": env_sha,
            "relevant_env": relevant_env,
            "input_id": input_id,
            "input_sha256": input_sha,
            "input_bytes": input_bytes,
            "file_args": files_pre,
            "file_arg_ids": file_arg_ids,
            "file_args_immutable": files_immutable,
            "external_context_id": ext_context_id,
            "external_physical_id": ext_physical_id,
            "external_fixtures": ext_pre_init,
            "external_fixtures_immutable": ext_immutable,
            "dir_inventory": dir_inv_init,
            "dir_inventory_immutable": dir_inv_immutable,
            "relative_root_checks": rel_root_checks,
            "exec_is_absolute": exec_is_absolute,
            "requested_limit_bytes": limit_bytes,
            "requested_limit_kib": limit_kib,
            "rlimit_as_bytes": limit_bytes,
            "rlimit_as_enforced": True,
            "peak_rss_kib": peak_rss_kib,
            "rss_limit_kib": limit_kib,
            "rss_ok": peak_rss_kib <= limit_kib,
            "returncode": proc.returncode,
            "stdout_bytes": len(proc.stdout),
            "stderr_bytes": len(proc.stderr),
            "validated": validated,
            **hygiene,
        }
        if record_list is not None:
            record_list.append(rec)
        proc.memory_gate = rec  # type: ignore[attr-defined]
        return proc

    # Instrumented build: require both ASan and UBSan when genuine, fail-closed companion discovery + dual execution.
    if require_both_sanitizers and not tool_info["dual_sanitizers_complete"]:
        raise RuntimeError(
            f"sanitizer tool {tool_info['tool_realpath']} is missing required sanitizer family "
            f"(has_asan={tool_info['has_asan']}, has_ubsan={tool_info['has_ubsan']}); "
            f"both ASan and UBSan are required"
        )
    san_pin = expected_san_sha256 or env_map.get("TSPC_EXPECTED_SAN_SHA256", "").strip()
    if san_pin:
        san_pin = _validate_hex64(san_pin, "expected_san_sha256")
        if tool_info["tool_sha256"] != san_pin:
            raise RuntimeError(
                f"sanitizer tool SHA-256 mismatch for {tool_info['tool_realpath']}: "
                f"got {tool_info['tool_sha256']}, expected {san_pin}"
            )

    rel_tool, rel_info = _resolve_release_companion_info(
        tool, env=env_map, san_info=tool_info, expected_release_sha256=expected_release_sha256
    )
    rel_cmd = [rel_info["tool_realpath"], *argv_tail]

    files_pre_rel = _snapshot_file_args(argv_tail, cwd_real)
    ext_pre_rel = _snapshot_external_fixtures(
        external_fixtures, root_dir=external_root_dir, allow_hardlinks=allow_hardlinks
    )
    rel_proc, rel_rss_kib = _exec_wait4(
        rel_cmd, input_bytes=input, cwd=cwd_real, env=env_map, rlimit_as_bytes=limit_bytes
    )
    rel_sha_post = sha256_file(rel_info["tool_realpath"])
    files_post_rel = _snapshot_file_args(argv_tail, cwd_real)
    ext_post_rel = _snapshot_external_fixtures(
        external_fixtures, root_dir=external_root_dir, allow_hardlinks=allow_hardlinks
    )

    files_pre_san = _snapshot_file_args(argv_tail, cwd_real)
    ext_pre_san = _snapshot_external_fixtures(
        external_fixtures, root_dir=external_root_dir, allow_hardlinks=allow_hardlinks
    )
    san_proc, san_rss_kib = _exec_wait4(
        exec_cmd, input_bytes=input, cwd=cwd_real, env=env_map, rlimit_as_bytes=None
    )
    san_sha_post = sha256_file(tool_info["tool_realpath"])
    files_post_san = _snapshot_file_args(argv_tail, cwd_real)
    ext_post_san = _snapshot_external_fixtures(
        external_fixtures, root_dir=external_root_dir, allow_hardlinks=allow_hardlinks
    )

    rel_tool_immutable = rel_sha_post == rel_info["tool_sha256"]
    san_tool_immutable = san_sha_post == tool_info["tool_sha256"]
    files_immutable_rel = files_pre_rel == files_post_rel
    files_immutable_san = files_pre_san == files_post_san
    file_args_match = (files_pre_rel == files_pre_san) and files_immutable_rel and files_immutable_san
    ext_immutable_rel = ext_pre_rel == ext_post_rel
    ext_immutable_san = ext_pre_san == ext_post_san
    ext_match = (ext_pre_init == ext_pre_rel == ext_pre_san) and ext_immutable_rel and ext_immutable_san
    dir_inv_immutable_both = True
    if external_root_dir is not None:
        dir_inv_post_dual, _rfd3, _ = _snapshot_closed_dir_inventory(
            external_root_dir, expected_dir_files=expected_dir_files, allow_hardlinks=allow_hardlinks
        )
        os.close(_rfd3)
        dir_inv_immutable_both = dir_inv_init == dir_inv_post_dual
    ext_ctx_rel = _external_context_id(ext_pre_rel)
    ext_ctx_san = _external_context_id(ext_pre_san)
    ext_phys_rel = _external_physical_id(ext_pre_rel)
    ext_phys_san = _external_physical_id(ext_pre_san)

    rss_ok = san_rss_kib <= limit_kib
    rec = {
        "invocation_id": invocation_id,
        "invocation_key": inv_key,
        "case_id": eff_case_id,
        "repetition_index": repetition_index,
        "label": tag,
        "mode": "dual_asan_rss_and_release_rlimit_as",
        "argv_logical": argv_logical,
        "argv_logical_sha256": argv_logical_sha,
        "input_id": input_id,
        "external_context_id": ext_ctx_san,
        "external_physical_id": ext_phys_san,
        "release_companion": {
            **rel_info,
            "tool_sha256_post": rel_sha_post,
            "tool_immutable": rel_tool_immutable,
            "argv": rel_cmd,
            "argv_tail_sha256": argv_tail_sha,
            "argv_logical": argv_logical,
            "argv_logical_sha256": argv_logical_sha,
            "cwd_realpath": cwd_real,
            "cwd_id": cwd_id,
            "env_sha256": env_sha,
            "relevant_env": relevant_env,
            "input_id": input_id,
            "input_sha256": input_sha,
            "input_bytes": input_bytes,
            "file_args": files_pre_rel,
            "file_arg_ids": file_arg_ids,
            "file_args_immutable": files_immutable_rel,
            "external_context_id": ext_ctx_rel,
            "external_physical_id": ext_phys_rel,
            "external_fixtures": ext_pre_rel,
            "external_fixtures_immutable": ext_immutable_rel,
            "dir_inventory": dir_inv_init,
            "dir_inventory_immutable": dir_inv_immutable_both,
            "relative_root_checks": rel_root_checks,
            "exec_is_absolute": True,
            "requested_limit_bytes": limit_bytes,
            "requested_limit_kib": limit_kib,
            "rlimit_as_bytes": limit_bytes,
            "rlimit_as_enforced": True,
            "peak_rss_kib": rel_rss_kib,
            "rss_limit_kib": limit_kib,
            "rss_ok": rel_rss_kib <= limit_kib,
            "returncode": rel_proc.returncode,
            "stdout_bytes": len(rel_proc.stdout),
            "stderr_bytes": len(rel_proc.stderr),
            "validated": False,
        },
        "asan_run": {
            **tool_info,
            "tool_sha256_post": san_sha_post,
            "tool_immutable": san_tool_immutable,
            "expected_sha256_checked": bool(san_pin),
            "argv": str_cmd,
            "argv_tail_sha256": argv_tail_sha,
            "argv_logical": argv_logical,
            "argv_logical_sha256": argv_logical_sha,
            "cwd_realpath": cwd_real,
            "cwd_id": cwd_id,
            "env_sha256": env_sha,
            "relevant_env": relevant_env,
            "input_id": input_id,
            "input_sha256": input_sha,
            "input_bytes": input_bytes,
            "file_args": files_pre_san,
            "file_arg_ids": file_arg_ids,
            "file_args_immutable": files_immutable_san,
            "external_context_id": ext_ctx_san,
            "external_physical_id": ext_phys_san,
            "external_fixtures": ext_pre_san,
            "external_fixtures_immutable": ext_immutable_san,
            "dir_inventory": dir_inv_init,
            "dir_inventory_immutable": dir_inv_immutable_both,
            "relative_root_checks": rel_root_checks,
            "exec_is_absolute": exec_is_absolute,
            "requested_limit_bytes": limit_bytes,
            "requested_limit_kib": limit_kib,
            "rlimit_as_bytes": None,
            "rlimit_as_enforced": False,
            "peak_rss_kib": san_rss_kib,
            "rss_limit_kib": limit_kib,
            "rss_ok": rss_ok,
            "returncode": san_proc.returncode,
            "stdout_bytes": len(san_proc.stdout),
            "stderr_bytes": len(san_proc.stderr),
            "validated": False,
        },
        "pairing": {
            "argv_tail_match": True,
            "cwd_match": True,
            "env_match": True,
            "input_match": True,
            "file_args_match": file_args_match,
            "external_fixtures_match": ext_match,
            "distinct_tool_realpath": rel_info["tool_realpath"] != tool_info["tool_realpath"],
            "distinct_tool_sha256": rel_info["tool_sha256"] != tool_info["tool_sha256"],
            "tool_immutable_both": rel_tool_immutable and san_tool_immutable,
            "returncode_match": rel_proc.returncode == san_proc.returncode,
            "stdout_match": rel_proc.stdout == san_proc.stdout,
            "stderr_match": rel_proc.stderr == san_proc.stderr,
            "both_validated": False,
            "paired_ok": False,
        },
    }
    if record_list is not None:
        record_list.append(rec)
    san_proc.memory_gate = rec  # type: ignore[attr-defined]

    if not rel_tool_immutable:
        raise AssertionError(
            f"memory gate [{tag}/release_companion] binary mutated during execution: "
            f"pre={rel_info['tool_sha256']} post={rel_sha_post}"
        )
    if not san_tool_immutable:
        raise AssertionError(
            f"memory gate [{tag}/asan_run] binary mutated during execution: "
            f"pre={tool_info['tool_sha256']} post={san_sha_post}"
        )
    if not file_args_match:
        raise AssertionError(
            f"memory gate [{tag}] file arguments mutated or mismatched between release_companion and asan_run"
        )
    if not ext_match:
        raise AssertionError(
            f"memory gate [{tag}] external fixtures mutated or mismatched between release_companion and asan_run"
        )

    # Strict independent hygiene on BOTH processes (before any returncode/content checks).
    rel_hygiene = _check_process_hygiene(rel_proc, rel_rss_kib, tag, "release_companion", binary_stdout=binary_stdout)
    san_hygiene = _check_process_hygiene(san_proc, san_rss_kib, tag, "asan_run", binary_stdout=binary_stdout)
    rec["release_companion"].update(rel_hygiene)
    rec["asan_run"].update(san_hygiene)

    if not rss_ok:
        raise AssertionError(
            f"memory gate [{tag}] ASan peak RSS {san_rss_kib} KiB exceeded limit {limit_kib} KiB "
            f"(tool={tool_info['tool_realpath']})"
        )
    if rel_proc.returncode != san_proc.returncode:
        raise AssertionError(
            f"memory gate [{tag}] returncode mismatch: release({rel_tool}) rc={rel_proc.returncode} "
            f"vs asan({tool}) rc={san_proc.returncode}; "
            f"rel_err={rel_proc.stderr.decode('utf-8', errors='strict')[:240]!r}; "
            f"san_err={san_proc.stderr.decode('utf-8', errors='strict')[:240]!r}"
        )
    if rel_proc.stdout != san_proc.stdout:
        raise AssertionError(
            f"memory gate [{tag}] stdout mismatch (rc={rel_proc.returncode}): "
            f"release({rel_tool}) ({len(rel_proc.stdout)}B) vs asan({tool}) ({len(san_proc.stdout)}B)"
        )

    # Independent caller-supplied assertions on BOTH Release companion and ASan run.
    rel_val = _run_validator(validate, rel_proc, tag, "release_companion")
    san_val = _run_validator(validate, san_proc, tag, "asan_run")
    rec["release_companion"]["validated"] = rel_val
    rec["asan_run"]["validated"] = san_val
    rec["pairing"]["both_validated"] = rel_val and san_val
    rec["pairing"]["paired_ok"] = bool(
        rec["pairing"]["file_args_match"]
        and rec["pairing"]["external_fixtures_match"]
        and rec["pairing"]["distinct_tool_realpath"]
        and rec["pairing"]["distinct_tool_sha256"]
        and rec["pairing"]["tool_immutable_both"]
        and rec["pairing"]["returncode_match"]
        and rec["pairing"]["stdout_match"]
        and rss_ok
        and (rel_val == san_val)
    )
    return san_proc


def verify_gate_records(
    records: Sequence[Mapping],
    *,
    expected_count: Optional[int] = None,
    expected_invocation_keys: Optional[Sequence[str]] = None,
    require_dual: bool = False,
    require_validated: bool = True,
    max_limit_bytes: int = MEMORY_LIMIT_BYTES,
) -> dict:
    """Validate a closed list of gate records by exact invocation keys (never collapsing repeated labels)."""
    if not records:
        raise AssertionError("memory gate verification rejected empty record list")
    if expected_count is not None and len(records) != expected_count:
        raise AssertionError(f"memory gate count mismatch: got {len(records)}, expected {expected_count}")
    seen_ids: set[str] = set()
    seen_keys: list[str] = []
    for i, r in enumerate(records):
        inv_id = r.get("invocation_id")
        if not isinstance(inv_id, str) or not inv_id:
            raise AssertionError(f"record[{i}] missing invocation_id")
        if inv_id in seen_ids:
            raise AssertionError(f"duplicate invocation_id {inv_id!r}")
        seen_ids.add(inv_id)
        inv_key = r.get("invocation_key")
        if inv_key is not None:
            if not isinstance(inv_key, str) or not _HEX64_RE.match(inv_key):
                raise AssertionError(f"record[{i}] invalid invocation_key {inv_key!r}")
            if inv_key in seen_keys:
                raise AssertionError(f"duplicate invocation_key {inv_key!r}")
            seen_keys.append(inv_key)
        elif expected_invocation_keys is not None:
            raise AssertionError(f"record[{i}] ({inv_id}) missing invocation_key")
        mode = r.get("mode")
        if require_dual and mode != "dual_asan_rss_and_release_rlimit_as":
            raise AssertionError(f"record[{i}] ({inv_id}) expected dual mode, got {mode!r}")
        if mode == "dual_asan_rss_and_release_rlimit_as":
            rel = r.get("release_companion") or {}
            san = r.get("asan_run") or {}
            pair = r.get("pairing") or {}
            if rel.get("instrumented") is not False:
                raise AssertionError(f"record[{i}] release_companion must not be instrumented")
            if san.get("instrumented") is not True or not san.get("dual_sanitizers_complete"):
                raise AssertionError(f"record[{i}] asan_run missing complete ASan+UBSan provenance")
            if rel.get("rlimit_as_bytes") != max_limit_bytes or not rel.get("rlimit_as_enforced"):
                raise AssertionError(f"record[{i}] release_companion missing exact {max_limit_bytes} RLIMIT_AS")
            if san.get("rlimit_as_bytes") is not None:
                raise AssertionError(f"record[{i}] asan_run must not apply RLIMIT_AS")
            if not san.get("wait4_authoritative") or not rel.get("wait4_authoritative"):
                raise AssertionError(f"record[{i}] missing authoritative wait4 flag")
            if not san.get("rss_ok") or san.get("peak_rss_kib", 0) <= 0 or san["peak_rss_kib"] > max_limit_bytes // 1024:
                raise AssertionError(f"record[{i}] asan_run RSS out of bounds: {san.get('peak_rss_kib')}")
            if not pair.get("paired_ok") or not pair.get("distinct_tool_sha256") or not pair.get("tool_immutable_both"):
                raise AssertionError(f"record[{i}] pairing check failed: {pair}")
            if "external_fixtures_match" in pair and pair.get("external_fixtures_match") is not True:
                raise AssertionError(f"record[{i}] external_fixtures_match failed: {pair}")
            if "external_fixtures_immutable" in rel and rel.get("external_fixtures_immutable") is not True:
                raise AssertionError(f"record[{i}] release_companion external fixture immutability failed")
            if "external_fixtures_immutable" in san and san.get("external_fixtures_immutable") is not True:
                raise AssertionError(f"record[{i}] asan_run external fixture immutability failed")
            if (
                rel.get("external_context_id") != san.get("external_context_id")
                or r.get("external_context_id") != san.get("external_context_id")
            ):
                raise AssertionError(f"record[{i}] external_context_id mismatch across outer/release_companion/asan_run")
            if (
                rel.get("external_physical_id") != san.get("external_physical_id")
                or r.get("external_physical_id") != san.get("external_physical_id")
            ):
                raise AssertionError(f"record[{i}] external_physical_id mismatch across outer/release_companion/asan_run")
            if rel.get("external_fixtures") != san.get("external_fixtures"):
                raise AssertionError(f"record[{i}] external_fixtures mismatch between release_companion and asan_run")
            if require_validated and not (rel.get("validated") and san.get("validated")):
                raise AssertionError(f"record[{i}] missing independent validation on both legs")
        elif mode == "release":
            if r.get("instrumented") is not False:
                raise AssertionError(f"record[{i}] release record marked instrumented")
            if r.get("rlimit_as_bytes") != max_limit_bytes or not r.get("rlimit_as_enforced"):
                raise AssertionError(f"record[{i}] release record missing exact {max_limit_bytes} RLIMIT_AS")
            if not r.get("wait4_authoritative") or r.get("peak_rss_kib", 0) <= 0:
                raise AssertionError(f"record[{i}] release record missing authoritative wait4 RSS")
            if "external_fixtures_immutable" in r and r.get("external_fixtures_immutable") is not True:
                raise AssertionError(f"record[{i}] release external fixture immutability failed")
            if require_validated and not r.get("validated"):
                raise AssertionError(f"record[{i}] release record not validated")
        else:
            raise AssertionError(f"record[{i}] unknown mode {mode!r}")
    if expected_invocation_keys is not None:
        exp_list = list(expected_invocation_keys)
        if not exp_list:
            raise AssertionError("expected_invocation_keys must be non-empty")
        if sorted(seen_keys) != sorted(exp_list):
            missing = sorted(set(exp_list) - set(seen_keys))
            extra = sorted(set(seen_keys) - set(exp_list))
            raise AssertionError(f"invocation_key set mismatch: missing={missing[:5]} extra={extra[:5]}")
    return {
        "count": len(records),
        "unique_invocation_ids": len(seen_ids),
        "invocation_keys": seen_keys,
        "ok": True,
    }
