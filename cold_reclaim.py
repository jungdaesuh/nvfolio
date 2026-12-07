#!/usr/bin/env python3
"""Safe cgroup v2 proactive cold-process offloader for idle tmux scopes.

Excludes active compute, high-PSI scopes, and caller/ancestor scopes, holds an
exclusive user flock, and writes <=64 MiB chunks with live re-checks per chunk.
"""
from __future__ import annotations

import argparse, contextlib, dataclasses, errno, fcntl, fnmatch, json, math, os, stat, sys, time, warnings
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

TASK_COMM_MAX_BYTES = 15  # Linux TASK_COMM_LEN (16) minus NUL terminator.
_GLOB_CHARS = frozenset("*?[")

DEFAULT_PROTECTED_COMMS = frozenset({
    "julia", "python", "python3", "python3.*", "mpirun",
    "cargo", "rustc", "gcc", "g++", "cc1", "cc1plus", "clang", "ninja", "make",
    "nvcc", "vllm", "llama-server", "bench_memtier", "test_memtier", "nvfoliod",
})


def _truncate_comm_bytes(name: str, max_bytes: int = TASK_COMM_MAX_BYTES) -> str:
    """Truncate a process name to at most Linux TASK_COMM_LEN - 1 (15) UTF-8 bytes."""
    raw = name.encode("utf-8")
    if len(raw) <= max_bytes:
        return name
    return raw[:max_bytes].decode("utf-8", errors="replace")


def _normalize_protected_entry(entry: str) -> str:
    """Normalize a --protect / NVFOLIO_PROTECT_COMMS entry to Linux 15-byte /proc/<pid>/comm length.

    Non-glob entries are UTF-8 byte-truncated to 15 bytes so long binary names match kernel comm.
    Glob patterns (containing '*', '?', or '[') are preserved verbatim unless their literal prefix
    before the first wildcard already exceeds 15 UTF-8 bytes, in which case that prefix is truncated.
    """
    first_glob = min((idx for idx, ch in enumerate(entry) if ch in _GLOB_CHARS), default=-1)
    if first_glob == -1:
        return _truncate_comm_bytes(entry)
    prefix = entry[:first_glob]
    if len(prefix.encode("utf-8")) > TASK_COMM_MAX_BYTES:
        return _truncate_comm_bytes(prefix)
    return entry


def resolve_protected_comms(
    extra_comms: Iterable[str] = (),
    *,
    env_var: str = "NVFOLIO_PROTECT_COMMS",
    base: Iterable[str] = DEFAULT_PROTECTED_COMMS,
) -> frozenset[str]:
    """Merge default protected process comms with NVFOLIO_PROTECT_COMMS and CLI --protect entries."""
    merged = {_normalize_protected_entry(b) for b in base if b}
    raw_env = os.environ.get(env_var, "")
    for item in (*raw_env.split(","), *(tok for arg in extra_comms for tok in arg.split(","))):
        cleaned = item.strip()
        if cleaned:
            merged.add(_normalize_protected_entry(cleaned))
    return frozenset(merged)
MIB, GIB, PAGE_SIZE, MIN_RECLAIM_BYTES = 1024**2, 1024**3, 4096, 16 * 1024**2
MAX_CHUNK_MIB, MAX_SAMPLE_SEC = 64.0, 60.0
DEFAULT_IDLE_CPU_PCT, DEFAULT_MIN_ANON_MIB, DEFAULT_KEEP_WARM_MIB = 0.5, 128.0, 96.0
DEFAULT_MAX_RECLAIM_GIB, DEFAULT_MIN_SWAP_FREE_GIB, DEFAULT_CHUNK_MIB, DEFAULT_MAX_PSI_AVG10 = 2.5, 3.0, 64.0, 1.0
DEFAULT_MAX_SCOPE_RECLAIM_PCT, DEFAULT_REFAULT_BOUNCE_PCT = 100.0, 25.0
DEFAULT_BASE_BACKOFF_SEC, DEFAULT_MAX_BACKOFF_SEC, DEFAULT_REFAULT_WINDOW_SEC = 600.0, 21600.0, 1800.0
_MAX_PERSISTENT_SCOPE_FDS = 256


class ReclaimLockError(BlockingIOError):
    """Another cold_reclaim instance holds the exclusive reclaim lock."""


class DiscoveryError(OSError):
    """Cgroup app.slice discovery failed (missing, unreadable, or symlinked)."""


MemSnapshot = dataclasses.make_dataclass("MemSnapshot", [
    ("mem_total_bytes", int), ("mem_available_bytes", int), ("swap_total_bytes", int),
    ("swap_free_bytes", int), ("psi_some_avg10", float)], frozen=True)
ScopeInfo = dataclasses.make_dataclass("ScopeInfo", [
    ("name", str), ("path", Path), ("mem_current_bytes", int), ("anon_bytes", int),
    ("swap_current_bytes", int), ("cpu_pct", float), ("comms", tuple[str, ...]), ("is_self", bool),
    ("psi_some_avg10", float, 0.0), ("cpu_usage_usec", int | None, None), ("cpu_sample_mono", float | None, None),
    ("refault_anon_pages", int, 0), ("zswpin_pages", int, 0), ("stat_sampled", bool, True)], frozen=True)
ReclaimPlanItem = dataclasses.make_dataclass("ReclaimPlanItem", [("scope", ScopeInfo), ("request_bytes", int)], frozen=True)
ReclaimResult = dataclasses.make_dataclass("ReclaimResult", [
    ("scope_name", str), ("requested_bytes", int), ("mem_before_bytes", int), ("mem_after_bytes", int),
    ("swap_before_bytes", int), ("swap_after_bytes", int), ("status", str), ("eagain_chunks", int, 0)], frozen=True)


def _finite_nonneg(v: object) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0


def _check_float(name: str, val: float, *, allow_zero: bool = True, max_val: float | None = None) -> float:
    if not _finite_nonneg(val) or (not allow_zero and val <= 0.0) or (max_val is not None and val > max_val):
        raise ValueError(f"{name} out of bounds: {val!r}")
    return float(val)


def _scaled_bytes(name: str, val: float, scale: int, *, allow_zero: bool = True, max_val: float | None = None) -> int:
    scaled = _check_float(name, val, allow_zero=allow_zero, max_val=max_val) * scale
    if not math.isfinite(scaled):
        raise ValueError(f"{name} overflows finite bytes: {val!r}")
    return int(scaled)


def _align(n: int) -> int:
    return (max(0, n) // PAGE_SIZE) * PAGE_SIZE


def _nonneg_int(raw: str, label: str) -> int:
    if (v := int(raw)) < 0:
        raise ValueError(f"{label} must be non-negative, got {v}")
    return v


def _validate_psi_field(val: object, label: str) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or math.isnan(val) or val < 0.0:
        raise ValueError(f"{label} must be non-negative float (or +inf sentinel), got {val!r}")


def _validate_scope(sc: ScopeInfo) -> None:
    """Validate all ScopeInfo fields (reject bool, wrong type, NaN, negative, and non-sentinel Inf)."""
    if not isinstance(sc.is_self, bool):
        raise ValueError(f"scope.is_self must be bool, got {sc.is_self!r}")
    if not isinstance(sc.stat_sampled, bool):
        raise ValueError(f"scope.stat_sampled must be bool, got {sc.stat_sampled!r}")
    for k in ("mem_current_bytes", "anon_bytes", "swap_current_bytes", "refault_anon_pages", "zswpin_pages"):
        v = getattr(sc, k)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"scope.{k} must be non-negative int, got {v!r}")
    if not _finite_nonneg(sc.cpu_pct):
        raise ValueError(f"scope.cpu_pct must be finite non-negative float, got {sc.cpu_pct!r}")
    _validate_psi_field(sc.psi_some_avg10, "scope.psi_some_avg10")
    if sc.cpu_usage_usec is not None and (isinstance(sc.cpu_usage_usec, bool) or not isinstance(sc.cpu_usage_usec, int) or sc.cpu_usage_usec < 0):
        raise ValueError(f"scope.cpu_usage_usec must be non-negative int or None, got {sc.cpu_usage_usec!r}")
    if sc.cpu_sample_mono is not None and not _finite_nonneg(sc.cpu_sample_mono):
        raise ValueError(f"scope.cpu_sample_mono must be finite non-negative float or None, got {sc.cpu_sample_mono!r}")


def _open_child_dir_fd(parent_fd: int, name: str, full_path: Path) -> int:
    """Open one direct child directory of parent_fd with O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW."""
    if "/" in name or name in ("", ".", ".."):
        raise OSError(errno.ELOOP, "invalid directory entry", str(full_path))
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent_fd)
    except NotADirectoryError:
        try:
            if stat.S_ISLNK(os.lstat(name, dir_fd=parent_fd).st_mode):
                raise OSError(errno.ELOOP, "symlink forbidden", str(full_path))
        except FileNotFoundError:
            pass
        raise


@contextlib.contextmanager
def _dir_fd(path: Path, base_fd: int | None = None) -> Iterator[int]:
    """Open directory verifying every component with O_NOFOLLOW (blocks symlinks & '..')."""
    if ".." in path.parts:
        raise OSError(errno.ELOOP, "parent traversal forbidden", str(path))
    parts = path.parts if base_fd is not None else (path if path.is_absolute() else Path(os.getcwd()) / path).parts[1:]
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC) if base_fd is None else os.dup(base_fd)
    try:
        for part in (p for p in parts if p not in ("", ".", "/")):
            nxt = _open_child_dir_fd(fd, part, path)
            os.close(fd)
            fd = nxt
        yield fd
    finally:
        os.close(fd)


def _read_nofollow(target: int | Path, name: str | None = None, *, optional: bool = False) -> str | None:
    try:
        if isinstance(target, Path):
            with _dir_fd(target.parent) as dfd:
                return _read_nofollow(dfd, target.name, optional=optional)
        fd = os.open(name or "", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=target)
        try:
            fh = os.fdopen(fd, "r", encoding="utf-8", errors="replace")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            return fh.read()
    except FileNotFoundError:
        if not optional:
            raise
        return None


def _kv_int(text: str, key: str) -> int | None:
    prefix = f"{key} "
    for ln in text.splitlines():
        if ln.startswith(prefix):
            toks = ln.split()
            if len(toks) != 2:
                raise ValueError(f"{key} expected '<key> <int>', got {ln!r}")
            return _nonneg_int(toks[1], key)
    return None


def _write_reclaim_nofollow(scope_dir: Path, payload: bytes) -> None:
    """Write memory.reclaim refusing parent/leaf symlinks and guarding zero-byte writes."""
    with _dir_fd(scope_dir) as dfd:
        fd = os.open("memory.reclaim", os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dfd)
        try:
            view, written = memoryview(payload), 0
            while written < len(payload):
                if (n := os.write(fd, view[written:])) <= 0:
                    raise OSError(errno.EIO, "zero-byte write to memory.reclaim")
                written += n
        finally:
            os.close(fd)


@contextlib.contextmanager
def _reclaim_lock(lock_path: Path | None) -> Iterator[None]:
    if lock_path is None:
        run_dir = Path(f"/run/user/{os.getuid()}")
        base = run_dir if (not run_dir.is_symlink() and run_dir.is_dir() and os.access(run_dir, os.W_OK)) else Path.home() / ".cache"
        base.mkdir(parents=True, exist_ok=True)
        lock_path = base / "cold_reclaim.lock"
    with _dir_fd(lock_path.parent) as dfd:
        fd = os.open(lock_path.name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=dfd)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ReclaimLockError(errno.EWOULDBLOCK, f"lock held: {lock_path}") from exc
        yield
    finally:
        os.close(fd)


def parse_meminfo(text: str) -> tuple[int, int, int, int]:
    """Return (mem_total, mem_available, swap_total, swap_free) bytes; reject missing/negative/bad-unit values."""
    req, fields = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"), {}
    for k, sep, rest in (ln.partition(":") for ln in text.splitlines()):
        if sep and k in req:
            if k in fields:
                raise ValueError(f"meminfo duplicate key: {k}")
            toks = rest.split()
            if len(toks) != 2 or toks[1] != "kB":
                raise ValueError(f"meminfo {k} expected '<int> kB', got {rest!r}")
            fields[k] = _nonneg_int(toks[0], k) * 1024
    if miss := [k for k in req if k not in fields]:
        raise ValueError(f"meminfo missing required keys: {miss}")
    return fields["MemTotal"], fields["MemAvailable"], fields["SwapTotal"], fields["SwapFree"]


def parse_psi_some_avg10(text: str, default: float = 0.0) -> float:
    """Parse PSI `some avg10=<float>` in [0, 100] safely without raising on malformed values."""
    for ln in (l for l in text.splitlines() if l.startswith("some ")):
        for tok in (t for t in ln.split() if t.startswith("avg10=")):
            try:
                v = float(tok[6:])
                return (0.0 if v == 0.0 else v) if math.isfinite(v) and 0.0 <= v <= 100.0 else default
            except ValueError:
                return default
    return default


def _missing_psi_value(label: str, allow_no_psi: bool) -> float:
    if allow_no_psi:
        warnings.warn(f"{label} missing; allow_no_psi=True treating PSI as 0.0", RuntimeWarning, stacklevel=3)
        return 0.0
    return math.inf


def read_mem_snapshot(
    meminfo_path: Path = Path("/proc/meminfo"),
    psi_path: Path = Path("/proc/pressure/memory"),
    *,
    allow_no_psi: bool = False,
) -> MemSnapshot:
    mt, ma, st, sf = parse_meminfo(_read_nofollow(meminfo_path) or "")
    psi_txt = _read_nofollow(psi_path, optional=True)
    psi_val = parse_psi_some_avg10(psi_txt, default=math.inf) if psi_txt is not None else _missing_psi_value(str(psi_path), allow_no_psi)
    return MemSnapshot(mt, ma, st, sf, psi_val)


def read_self_cgroup_path(self_cgroup_path: Path = Path("/proc/self/cgroup")) -> str | None:
    """Return full unified cgroup v2 (`0::`) path (handling hybrid v1+v2 hosts)."""
    actual = Path(f"/proc/{os.getpid()}/cgroup") if self_cgroup_path == Path("/proc/self/cgroup") else self_cgroup_path
    rows = [ln.strip().split(":", 2) for ln in (_read_nofollow(actual) or "").splitlines()]
    return next((r[2] for r in rows if len(r) == 3 and r[0] == "0" and r[1] == "" and r[2]), None) or next((r[2] for r in rows if len(r) == 3 and r[2]), None)


def read_self_cgroup_name(self_cgroup_path: Path = Path("/proc/self/cgroup")) -> str | None:
    """Return enclosing tmux-spawn-*.scope ancestor (or leaf name) for caller's cgroup."""
    cg = read_self_cgroup_path(self_cgroup_path)
    return next((p for p in reversed(Path(cg).parts) if p.startswith("tmux-spawn-") and p.endswith(".scope")), Path(cg).name or None) if cg else None


def _is_protected(comm: str, protected: frozenset[str]) -> bool:
    comm_trunc = _truncate_comm_bytes(comm)
    if comm in protected or comm_trunc in protected:
        return True
    if "python3" in protected and comm.startswith("python3."):
        return True
    for raw_pat in protected:
        pat = _normalize_protected_entry(raw_pat)
        if any(ch in pat for ch in _GLOB_CHARS):
            if fnmatch.fnmatchcase(comm, pat) or fnmatch.fnmatchcase(comm_trunc, pat):
                return True
        elif comm == pat or comm_trunc == pat:
            return True
    return False


def _read_scope_comms(
    dfd: int, proc_root: Path, proc_fd_getter: Callable[[], int] | None = None,
) -> tuple[str, ...]:
    """Collect sorted process comms across a scope dir and its nested sub-cgroups (symlink-free)."""
    pids: set[str] = set()

    def _walk(cur_fd: int, depth: int = 0) -> None:
        if depth > 16:
            raise OSError(errno.ELOOP, "cgroup nesting depth exceeded")
        with os.scandir(cur_fd) as it:
            for entry in it:
                name = entry.name
                if entry.is_symlink():
                    raise OSError(errno.ELOOP, f"symlink forbidden in cgroup: {name}")
                if name == "cgroup.procs" and entry.is_file(follow_symlinks=False):
                    pids.update(t for t in (_read_nofollow(cur_fd, name) or "").split() if t.isdigit())
                elif entry.is_dir(follow_symlinks=False):
                    sub = _open_child_dir_fd(cur_fd, name, Path(name))
                    try:
                        _walk(sub, depth + 1)
                    finally:
                        os.close(sub)

    _walk(dfd)
    comms: set[str] = set()
    if pids:
        def _scan_pids(pfd: int) -> None:
            for pid in pids:
                with contextlib.suppress(FileNotFoundError, ProcessLookupError):
                    pdir = _open_child_dir_fd(pfd, pid, proc_root / pid)
                    try:
                        comms.add((_read_nofollow(pdir, "comm") or "").strip())
                    finally:
                        os.close(pdir)

        if proc_fd_getter is not None:
            _scan_pids(proc_fd_getter())
        else:
            with _dir_fd(proc_root) as pfd:
                _scan_pids(pfd)
    return tuple(sorted(comms))


def _read_scope_refault_pages(stat_txt: str) -> tuple[int, int]:
    """Extract (workingset_refault_anon, zswpin) 4 KiB page counters from cgroup v2 memory.stat."""
    refault = _kv_int(stat_txt, "workingset_refault_anon")
    zswpin = _kv_int(stat_txt, "zswpin")
    return (0 if refault is None else refault), (0 if zswpin is None else zswpin)


def _probe_scope_at(
    dfd: int, proc_root: Path, *, want_anon: bool = False, allow_no_psi: bool = False,
    proc_fd_getter: Callable[[], int] | None = None,
) -> tuple[int, int, int, float, tuple[str, ...], int | None, int, int]:
    mem = _nonneg_int((_read_nofollow(dfd, "memory.current") or "").strip(), "memory.current")
    stat_txt = (_read_nofollow(dfd, "memory.stat") or "") if want_anon else ""
    anon_v = _kv_int(stat_txt, "anon") if want_anon else 0
    anon = 0 if anon_v is None else anon_v
    refault_p, zswpin_p = _read_scope_refault_pages(stat_txt) if want_anon else (0, 0)
    swap = _nonneg_int((_read_nofollow(dfd, "memory.swap.current") or "").strip(), "memory.swap.current")
    psi_txt, cpu_txt = _read_nofollow(dfd, "memory.pressure", optional=True), _read_nofollow(dfd, "cpu.stat", optional=True)
    psi = parse_psi_some_avg10(psi_txt, default=math.inf) if psi_txt is not None else _missing_psi_value("memory.pressure", allow_no_psi)
    cpu_usec = _kv_int(cpu_txt, "usage_usec") if cpu_txt is not None else None
    comms = _read_scope_comms(dfd, proc_root, proc_fd_getter)
    return mem, anon, swap, psi, comms, cpu_usec, refault_p, zswpin_p


def discover_tmux_scopes(
    app_slice_dir: Path, sample_sec: float = 1.5, self_scope_name: str | None = None,
    proc_root: Path = Path("/proc"), *, allow_no_psi: bool = False,
    keep_warm_mib: float | None = None,
    protected_comms: Iterable[str] | None = None,
) -> list[ScopeInfo]:
    """Discover real (non-symlink) tmux-spawn-*.scope cgroups and measure CPU% + PSI.

    Opens each scope directory once with O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW. When
    keep_warm_mib or protected_comms is explicitly provided (as in main()),
    pre-filters self, <= keep_warm_mib, and protected scopes before sleeping sample_sec;
    when both are omitted (None), performs full telemetry probing for backward compatibility.
    """
    _check_float("sample_sec", sample_sec, allow_zero=False, max_val=MAX_SAMPLE_SEC)
    keep_warm_b = _scaled_bytes("keep_warm_mib", keep_warm_mib, MIB) if keep_warm_mib is not None else None
    protected = frozenset(protected_comms) if protected_comms is not None else frozenset()
    prefilter_enabled = (keep_warm_b is not None) or (protected_comms is not None)
    self_parts = Path(self_scope_name).parts if self_scope_name else ()
    try:
        with contextlib.ExitStack() as stack:
            afd = stack.enter_context(_dir_fd(app_slice_dir))
            entries = sorted(n for n in os.listdir(afd) if n.startswith("tmux-spawn-") and n.endswith(".scope"))
            if not entries:
                return []

            proc_fd_box: list[int | None] = [None]

            def _get_proc_fd() -> int:
                if proc_fd_box[0] is None:
                    proc_fd_box[0] = stack.enter_context(_dir_fd(proc_root))
                return proc_fd_box[0]

            prefiltered: list[ScopeInfo] = []
            candidates: list[tuple[str, int, float]] = []
            cand_fds: dict[str, int] = {}
            probe_errors = 0
            try:
                for name in entries:
                    scope_path = app_slice_dir / name
                    sfd: int | None = None
                    try:
                        sfd = _open_child_dir_fd(afd, name, scope_path)
                        is_self = name in self_parts
                        if prefilter_enabled:
                            mem = _nonneg_int((_read_nofollow(sfd, "memory.current") or "").strip(), "memory.current")
                            if is_self or (keep_warm_b is not None and mem <= keep_warm_b):
                                prefiltered.append(ScopeInfo(name, scope_path, mem, 0, 0, 0.0, (), is_self, 0.0, None, None, 0, 0, False))
                                continue
                            if protected:
                                comms = _read_scope_comms(sfd, proc_root, _get_proc_fd)
                                if any(_is_protected(c, protected) for c in comms):
                                    prefiltered.append(ScopeInfo(name, scope_path, mem, 0, 0, 0.0, comms, False, 0.0, None, None, 0, 0, False))
                                    continue
                        u0 = _kv_int(_read_nofollow(sfd, "cpu.stat") or "", "usage_usec")
                        if u0 is None:
                            probe_errors += 1
                            continue
                        u0_mono = time.monotonic()
                        if len(cand_fds) < _MAX_PERSISTENT_SCOPE_FDS:
                            cand_fds[name] = sfd
                            sfd = None  # Ownership transferred to cand_fds
                        candidates.append((name, u0, u0_mono))
                    except (FileNotFoundError, ProcessLookupError, ValueError):
                        probe_errors += 1
                    except OSError as exc:
                        if exc.errno in (errno.ENOENT, errno.ESRCH):
                            probe_errors += 1
                        else:
                            raise DiscoveryError(
                                exc.errno,
                                f"failed to probe tmux scope {scope_path}: {exc.strerror or exc}",
                                str(scope_path),
                            ) from exc
                    finally:
                        if sfd is not None:
                            os.close(sfd)

                if not candidates:
                    if prefiltered:
                        return prefiltered
                    raise DiscoveryError(
                        errno.EIO,
                        f"all {len(entries)} tmux scope(s) in {app_slice_dir} failed to probe ({probe_errors} errors)",
                        str(app_slice_dir),
                    )

                time.sleep(sample_sec)
                t1 = time.monotonic()
                sampled: list[ScopeInfo] = []
                for name, before_u, u0_mono in candidates:
                    scope_path = app_slice_dir / name
                    sfd = cand_fds.pop(name, None)
                    try:
                        if sfd is None:
                            sfd = _open_child_dir_fd(afd, name, scope_path)
                        mem, anon, swap, psi, comms, cpu_a, refault_p, zswpin_p = _probe_scope_at(
                            sfd, proc_root, want_anon=True, allow_no_psi=allow_no_psi,
                            proc_fd_getter=_get_proc_fd,
                        )
                        if cpu_a is None:
                            probe_errors += 1
                        else:
                            elapsed_u = max((t1 - u0_mono) * 1_000_000.0, 1.0)
                            cpu_pct = max(0.0, (cpu_a - before_u) / elapsed_u * 100.0)
                            sampled.append(ScopeInfo(name, scope_path, mem, anon, swap, cpu_pct, comms, name in self_parts, psi, cpu_a, t1, refault_p, zswpin_p))
                    except (FileNotFoundError, ProcessLookupError, ValueError):
                        probe_errors += 1
                    except OSError as exc:
                        if exc.errno in (errno.ENOENT, errno.ESRCH):
                            probe_errors += 1
                        else:
                            raise DiscoveryError(
                                exc.errno,
                                f"failed to probe tmux scope {scope_path}: {exc.strerror or exc}",
                                str(scope_path),
                            ) from exc
                    finally:
                        if sfd is not None:
                            os.close(sfd)

                infos = sorted([*prefiltered, *sampled], key=lambda s: s.name)
                if not infos and probe_errors > 0:
                    raise DiscoveryError(
                        errno.EIO,
                        f"all {len(entries)} tmux scope(s) in {app_slice_dir} failed to probe ({probe_errors} errors)",
                        str(app_slice_dir),
                    )
                return infos
            finally:
                for leftover_fd in cand_fds.values():
                    with contextlib.suppress(OSError):
                        os.close(leftover_fd)
                cand_fds.clear()
    except DiscoveryError:
        raise
    except OSError as exc:
        raise DiscoveryError(exc.errno, f"cannot open cgroup slice {app_slice_dir}: {exc.strerror or exc}", str(app_slice_dir)) from exc


def should_trigger_reclaim(
    mem_snapshot: MemSnapshot,
    *,
    trigger_mem_avail_pct: float | None = None,
    trigger_host_psi_avg10: float | None = None,
) -> bool:
    """Return True when reclaim is needed under optional MemAvailable% / host PSI triggers.

    When both thresholds are None, preserves legacy always-evaluate behavior.
    """
    if trigger_mem_avail_pct is not None:
        _check_float("trigger_mem_avail_pct", trigger_mem_avail_pct, max_val=100.0)
    if trigger_host_psi_avg10 is not None:
        _check_float("trigger_host_psi_avg10", trigger_host_psi_avg10, max_val=100.0)
    if trigger_mem_avail_pct is None and trigger_host_psi_avg10 is None:
        return True
    mem_triggered = False
    if trigger_mem_avail_pct is not None:
        avail_pct = (mem_snapshot.mem_available_bytes * 100.0 / mem_snapshot.mem_total_bytes) if mem_snapshot.mem_total_bytes > 0 else 0.0
        mem_triggered = avail_pct < trigger_mem_avail_pct
    psi_triggered = (
        trigger_host_psi_avg10 is not None
        and _finite_nonneg(mem_snapshot.psi_some_avg10)
        and mem_snapshot.psi_some_avg10 >= trigger_host_psi_avg10
    )
    return mem_triggered or psi_triggered


def load_refault_state(state_path: Path) -> dict[str, dict[str, float | int]]:
    """Load persisted per-scope refault/backoff JSON state (refusing symlinks; empty dict on ENOENT)."""
    raw = _read_nofollow(state_path, optional=True)
    if raw is None or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    scopes_obj = data.get("scopes", data)
    if not isinstance(scopes_obj, dict):
        return {}
    cleaned: dict[str, dict[str, float | int]] = {}
    for k, v in scopes_obj.items():
        if isinstance(k, str) and isinstance(v, dict):
            entry: dict[str, float | int] = {}
            for fld in ("reclaimed_bytes", "refault_anon_pages", "zswpin_pages", "backoff_runs"):
                val = v.get(fld, 0)
                if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                    entry[fld] = val
                else:
                    entry[fld] = 0
            for fld in ("ts", "backoff_until_ts"):
                val = v.get(fld, 0.0)
                if _finite_nonneg(val):
                    entry[fld] = float(val)
                else:
                    entry[fld] = 0.0
            cleaned[k] = entry
    return cleaned


def save_refault_state(state_path: Path, state: dict[str, dict[str, float | int]]) -> None:
    """Atomically persist per-scope refault/backoff JSON state (symlink-safe temp+fsync+replace)."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"version": 1, "scopes": state}, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    with _dir_fd(state_path.parent) as dfd:
        try:
            st = os.lstat(state_path.name, dir_fd=dfd)
            if stat.S_ISLNK(st.st_mode):
                raise OSError(errno.ELOOP, f"refusing symlink state file: {state_path}")
        except FileNotFoundError:
            pass
        tmp_name = f".{state_path.name}.tmp.{os.getpid()}.{time.monotonic_ns()}"
        fd = os.open(tmp_name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=dfd)
        try:
            view, written = memoryview(payload), 0
            while written < len(payload):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError(errno.EIO, "zero-byte write to state file")
                written += n
            os.fsync(fd)
        except Exception:
            os.close(fd)
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dfd)
            raise
        os.close(fd)
        os.replace(tmp_name, state_path.name, src_dir_fd=dfd, dst_dir_fd=dfd)
        os.fsync(dfd)


def evaluate_refault_backoff(
    scopes: Sequence[ScopeInfo],
    prev_state: dict[str, dict[str, float | int]],
    *,
    now_ts: float | None = None,
    refault_bounce_pct: float = DEFAULT_REFAULT_BOUNCE_PCT,
    base_backoff_sec: float = DEFAULT_BASE_BACKOFF_SEC,
    max_backoff_sec: float = DEFAULT_MAX_BACKOFF_SEC,
    refault_window_sec: float = DEFAULT_REFAULT_WINDOW_SEC,
) -> tuple[frozenset[str], dict[str, dict[str, float | int]]]:
    """Identify scopes currently in backoff or bouncing refaults >= refault_bounce_pct and update state."""
    _check_float("refault_bounce_pct", refault_bounce_pct, allow_zero=False, max_val=100.0)
    _check_float("base_backoff_sec", base_backoff_sec, allow_zero=False)
    _check_float("max_backoff_sec", max_backoff_sec, allow_zero=False)
    if base_backoff_sec > max_backoff_sec:
        raise ValueError(f"base_backoff_sec ({base_backoff_sec}) must be <= max_backoff_sec ({max_backoff_sec})")
    _check_float("refault_window_sec", refault_window_sec, allow_zero=False)
    now = time.time() if now_ts is None else _check_float("now_ts", now_ts)
    for sc in scopes:
        _validate_scope(sc)
    updated: dict[str, dict[str, float | int]] = {k: dict(v) for k, v in prev_state.items()}
    # Clamp backward wall-clock jumps (e.g., NTP step) across ALL tracked entries (including exited scopes)
    # so no persisted cooldown can remain unbounded past now + max_backoff_sec.
    for entry in updated.values():
        until_ts = float(entry.get("backoff_until_ts", 0.0))
        if until_ts > now + max_backoff_sec:
            entry["backoff_until_ts"] = now + max_backoff_sec
    skipped: set[str] = set()
    for sc in scopes:
        entry = updated.get(sc.name)
        if not entry:
            continue
        until_ts = float(entry.get("backoff_until_ts", 0.0))
        if until_ts > now:
            skipped.add(sc.name)
            continue
        if not sc.stat_sampled:
            # Prefiltered scopes did not read memory.stat; preserve prior refault baseline untouched.
            continue
        rec_b = int(entry.get("reclaimed_bytes", 0))
        prev_ts = float(entry.get("ts", 0.0))
        if rec_b > 0 and prev_ts > 0.0 and (now - prev_ts) > refault_window_sec:
            # Stale reclaim record (e.g., after long idle period above need-gate): expire without penalizing.
            entry["reclaimed_bytes"] = 0
            entry["backoff_runs"] = 0
            entry["backoff_until_ts"] = 0.0
            entry["refault_anon_pages"] = sc.refault_anon_pages
            entry["zswpin_pages"] = sc.zswpin_pages
            entry["ts"] = now
            continue
        if rec_b > 0:
            d_refault = max(0, sc.refault_anon_pages - int(entry.get("refault_anon_pages", 0)))
            d_zswpin = max(0, sc.zswpin_pages - int(entry.get("zswpin_pages", 0)))
            # Use max rather than sum because zswap refaults can increment both counters.
            bounced_b = max(d_refault, d_zswpin) * PAGE_SIZE
            if bounced_b > 0 and bounced_b * 100.0 >= rec_b * refault_bounce_pct:
                runs = min(int(entry.get("backoff_runs", 0)) + 1, 6)
                cooldown = min(base_backoff_sec * (2.0 ** (runs - 1)), max_backoff_sec)
                entry["backoff_runs"] = runs
                entry["backoff_until_ts"] = now + cooldown
                entry["reclaimed_bytes"] = 0
                entry["refault_anon_pages"] = sc.refault_anon_pages
                entry["zswpin_pages"] = sc.zswpin_pages
                entry["ts"] = now
                skipped.add(sc.name)
            else:
                entry["backoff_runs"] = 0
                entry["backoff_until_ts"] = 0.0
    return frozenset(skipped), updated


def build_reclaim_plan(
    scopes: Sequence[ScopeInfo], mem_snapshot: MemSnapshot, *,
    idle_cpu_pct: float = DEFAULT_IDLE_CPU_PCT, min_anon_mib: float = DEFAULT_MIN_ANON_MIB,
    keep_warm_mib: float = DEFAULT_KEEP_WARM_MIB, max_reclaim_gib: float = DEFAULT_MAX_RECLAIM_GIB,
    min_swap_free_gib: float = DEFAULT_MIN_SWAP_FREE_GIB, max_psi_avg10: float = DEFAULT_MAX_PSI_AVG10,
    max_host_psi_avg10: float | None = None, protected_comms: Iterable[str] = DEFAULT_PROTECTED_COMMS,
    trigger_mem_avail_pct: float | None = None, trigger_host_psi_avg10: float | None = None,
    max_scope_reclaim_pct: float = DEFAULT_MAX_SCOPE_RECLAIM_PCT,
    backoff_scopes: Iterable[str] = (),
) -> tuple[list[ReclaimPlanItem], int]:
    """Compute a bounded, >=16 MiB-floored reclaim plan respecting need, refault backoff, swap, warm, PSI, and protection gates."""
    idle_cpu_pct, max_psi_avg10 = _check_float("idle_cpu_pct", idle_cpu_pct), _check_float("max_psi_avg10", max_psi_avg10, max_val=100.0)
    host_psi_cap = max_psi_avg10 if max_host_psi_avg10 is None else _check_float("max_host_psi_avg10", max_host_psi_avg10, max_val=100.0)
    scope_pct = _check_float("max_scope_reclaim_pct", max_scope_reclaim_pct, allow_zero=False, max_val=100.0)
    min_anon_b, keep_warm_b = _scaled_bytes("min_anon_mib", min_anon_mib, MIB), _scaled_bytes("keep_warm_mib", keep_warm_mib, MIB)
    max_reclaim_b, min_swap_b = _scaled_bytes("max_reclaim_gib", max_reclaim_gib, GIB), _scaled_bytes("min_swap_free_gib", min_swap_free_gib, GIB)
    for k in ("mem_total_bytes", "mem_available_bytes", "swap_total_bytes", "swap_free_bytes"):
        if isinstance(v := getattr(mem_snapshot, k), bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{k} must be non-negative int, got {v!r}")
    _validate_psi_field(mem_snapshot.psi_some_avg10, "mem_snapshot.psi_some_avg10")
    for sc in scopes:
        _validate_scope(sc)
    protected, backed_off = frozenset(protected_comms), frozenset(backoff_scopes)
    swap_hr = max(0, mem_snapshot.swap_free_bytes - min_swap_b)
    if not should_trigger_reclaim(mem_snapshot, trigger_mem_avail_pct=trigger_mem_avail_pct, trigger_host_psi_avg10=trigger_host_psi_avg10):
        return [], swap_hr
    if not _finite_nonneg(mem_snapshot.psi_some_avg10) or mem_snapshot.psi_some_avg10 >= host_psi_cap:
        return [], swap_hr
    remaining, plan = min(max_reclaim_b, swap_hr), []
    for sc in sorted((s for s in scopes if not s.is_self and s.name not in backed_off
                      and _finite_nonneg(s.cpu_pct) and s.cpu_pct <= idle_cpu_pct
                      and _finite_nonneg(s.psi_some_avg10) and s.psi_some_avg10 < max_psi_avg10
                      and not any(_is_protected(c, protected) for c in s.comms)
                      and s.anon_bytes >= min_anon_b and s.mem_current_bytes > keep_warm_b), key=lambda s: s.anon_bytes, reverse=True):
        if remaining < MIN_RECLAIM_BYTES:
            break
        raw_cap = _align(min(sc.anon_bytes, sc.mem_current_bytes) - keep_warm_b)
        if scope_pct < 100.0:
            raw_cap = min(raw_cap, _align(int(sc.anon_bytes * (scope_pct / 100.0))))
        if (req := _align(min(raw_cap, remaining))) >= MIN_RECLAIM_BYTES:
            plan.append(ReclaimPlanItem(sc, req))
            remaining -= req
    return plan, swap_hr


def execute_reclaim_plan(
    plan: Sequence[ReclaimPlanItem], *,
    min_swap_free_gib: float = DEFAULT_MIN_SWAP_FREE_GIB, keep_warm_mib: float = DEFAULT_KEEP_WARM_MIB,
    idle_cpu_pct: float = DEFAULT_IDLE_CPU_PCT, max_psi_avg10: float = DEFAULT_MAX_PSI_AVG10,
    max_host_psi_avg10: float | None = None, chunk_mib: float = DEFAULT_CHUNK_MIB,
    protected_comms: Iterable[str] = DEFAULT_PROTECTED_COMMS,
    meminfo_path: Path = Path("/proc/meminfo"), psi_path: Path = Path("/proc/pressure/memory"),
    proc_root: Path = Path("/proc"), lock_path: Path | None = None, allow_no_psi: bool = False,
    _lock_held: bool = False,
) -> list[ReclaimResult]:
    """Execute planned memory.reclaim writes under exclusive flock in <=64 MiB live-checked chunks."""
    min_swap_b, keep_warm_b = _scaled_bytes("min_swap_free_gib", min_swap_free_gib, GIB), _scaled_bytes("keep_warm_mib", keep_warm_mib, MIB)
    idle_cpu_pct, max_psi_avg10 = _check_float("idle_cpu_pct", idle_cpu_pct), _check_float("max_psi_avg10", max_psi_avg10, max_val=100.0)
    host_psi_cap = max_psi_avg10 if max_host_psi_avg10 is None else _check_float("max_host_psi_avg10", max_host_psi_avg10, max_val=100.0)
    if (chunk_b := _align(_scaled_bytes("chunk_mib", chunk_mib, MIB, allow_zero=False, max_val=MAX_CHUNK_MIB))) < PAGE_SIZE:
        raise ValueError(f"chunk_mib too small (< 1 page): {chunk_mib!r}")
    for item in plan:
        _validate_scope(item.scope)
        if isinstance(item.request_bytes, bool) or not isinstance(item.request_bytes, int) or item.request_bytes < 0:
            raise ValueError(f"request_bytes must be non-negative int, got {item.request_bytes!r}")
    protected, results = frozenset(protected_comms), []
    if not plan:
        return results
    with (contextlib.nullcontext() if _lock_held else _reclaim_lock(lock_path)):
        for item in plan:
            sc, prev_cpu, prev_mono = item.scope, item.scope.cpu_usage_usec, item.scope.cpu_sample_mono
            mem_b: int | None = None
            swap_b = mem_a = swap_a = written = eagain_chunks = 0
            rem = _align(item.request_bytes)
            status = "reclaimed" if rem > 0 else "skipped_empty"
            while rem > 0:
                try:
                    snap = read_mem_snapshot(meminfo_path, psi_path, allow_no_psi=allow_no_psi)
                    with _dir_fd(sc.path) as sfd:
                        mem_now, _, swap_now, live_psi, live_comms, cpu_now, _, _ = _probe_scope_at(sfd, proc_root, allow_no_psi=allow_no_psi)
                except (OSError, ValueError) as exc:
                    status = f"error:{getattr(exc, 'errno', 'val')}"
                    break
                if mem_b is None:
                    mem_b, swap_b = mem_now, swap_now
                mem_a, swap_a, now_m, live_cpu = mem_now, swap_now, time.monotonic(), 0.0
                if cpu_now is not None:
                    if prev_cpu is not None or prev_mono is not None:
                        if prev_cpu is None or prev_cpu < 0 or not _finite_nonneg(prev_mono):
                            live_cpu = math.inf
                        else:
                            live_cpu = max(0, cpu_now - prev_cpu) / max((now_m - prev_mono) * 1_000_000.0, 1.0) * 100.0
                    if math.isfinite(live_cpu):
                        prev_cpu, prev_mono = cpu_now, now_m
                swap_hr, warm_hr = _align(snap.swap_free_bytes - min_swap_b), _align(mem_now - keep_warm_b)
                reason = ("swap_floor" if swap_hr <= 0
                          else "host_psi" if not _finite_nonneg(snap.psi_some_avg10) or snap.psi_some_avg10 >= host_psi_cap
                          else "protected" if sc.is_self or any(_is_protected(c, protected) for c in (*sc.comms, *live_comms))
                          else "unknown_cpu" if cpu_now is None
                          else "active_cpu" if not _finite_nonneg(sc.cpu_pct) or sc.cpu_pct > idle_cpu_pct or not _finite_nonneg(live_cpu) or live_cpu > idle_cpu_pct
                          else "psi" if not _finite_nonneg(sc.psi_some_avg10) or sc.psi_some_avg10 >= max_psi_avg10 or not _finite_nonneg(live_psi) or live_psi >= max_psi_avg10
                          else "warm_floor" if warm_hr <= 0 else None)
                if reason:
                    status = f"{'stopped' if written else 'skipped'}_{reason}"
                    break
                rem = _align(min(rem, swap_hr, warm_hr))
                chunk = min(rem, chunk_b)
                try:
                    _write_reclaim_nofollow(sc.path, f"{chunk}\n".encode("ascii"))
                    written, rem = written + chunk, rem - chunk
                except OSError as exc:
                    if exc.errno == errno.EAGAIN:
                        eagain_chunks += 1
                        status = "partial_reclaim"
                    else:
                        status = f"error:{exc.errno}"
                    break
            if written or eagain_chunks:
                try:
                    with _dir_fd(sc.path) as sfd:
                        mem_a = _nonneg_int((_read_nofollow(sfd, "memory.current") or "").strip(), "memory.current")
                        swap_a = _nonneg_int((_read_nofollow(sfd, "memory.swap.current") or "").strip(), "memory.swap.current")
                except (OSError, ValueError):
                    status = f"{status}_probe_error"
            if mem_b is None:
                mem_b, mem_a, swap_b, swap_a = sc.mem_current_bytes, sc.mem_current_bytes, sc.swap_current_bytes, sc.swap_current_bytes
            results.append(ReclaimResult(sc.name, written, mem_b, mem_a, swap_b, swap_a, status, eagain_chunks))
    return results


def _json_snap(snap: MemSnapshot) -> dict[str, object]:
    d = dataclasses.asdict(snap)
    if not math.isfinite(snap.psi_some_avg10):
        d["psi_some_avg10"] = None
    return d


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Safe cgroup v2 proactive cold-process offloader.")
    m = p.add_mutually_exclusive_group()
    m.add_argument("--dry-run", action="store_true", help="Plan without writing memory.reclaim (default).")
    m.add_argument("--apply", action="store_true", help="Write chunked requests to memory.reclaim.")
    for flag, default, desc in (
        ("--sample-sec", 1.5, "CPU window (s, <=60)."), ("--idle-cpu-pct", DEFAULT_IDLE_CPU_PCT, "Max CPU%%."),
        ("--min-anon-mib", DEFAULT_MIN_ANON_MIB, "Min anon MiB."), ("--keep-warm-mib", DEFAULT_KEEP_WARM_MIB, "Warm MiB floor."),
        ("--max-reclaim-gib", DEFAULT_MAX_RECLAIM_GIB, "Cap GiB/run."), ("--min-swap-free-gib", DEFAULT_MIN_SWAP_FREE_GIB, "SwapFree GiB floor."),
        ("--chunk-mib", DEFAULT_CHUNK_MIB, "Max MiB/write (<=64)."), ("--max-psi-avg10", DEFAULT_MAX_PSI_AVG10, "Max per-cgroup PSI avg10%%."),
    ):
        p.add_argument(flag, type=float, default=default, help=desc)
    p.add_argument("--max-host-psi-avg10", type=float, default=None, help="Max host PSI avg10%% (default: --max-psi-avg10).")
    p.add_argument("--trigger-mem-avail-pct", type=float, default=None, help="Need gate: skip reclaim unless MemAvailable < PCT%% of MemTotal.")
    p.add_argument("--trigger-host-psi-avg10", type=float, default=None, help="Need gate: also trigger reclaim when host PSI avg10 >= PCT%%.")
    p.add_argument("--max-scope-reclaim-pct", type=float, default=DEFAULT_MAX_SCOPE_RECLAIM_PCT, help="Cap each scope request to PCT%% of its anon memory (default: 100).")
    p.add_argument("--state-file", type=Path, default=None, help="JSON state file for per-scope refault backoff tracking.")
    p.add_argument("--refault-bounce-pct", type=float, default=DEFAULT_REFAULT_BOUNCE_PCT, help="Max(refault, zswpin) bounce threshold %% triggering exponential backoff (default: 25).")
    p.add_argument("--base-backoff-sec", type=float, default=DEFAULT_BASE_BACKOFF_SEC, help="Initial backoff duration in seconds on refault bounce (default: 600).")
    p.add_argument("--max-backoff-sec", type=float, default=DEFAULT_MAX_BACKOFF_SEC, help="Maximum backoff duration in seconds (default: 21600).")
    p.add_argument("--refault-window-sec", type=float, default=DEFAULT_REFAULT_WINDOW_SEC, help="Max age (s) of a prior reclaim record before expiring stale refaults (default: 1800).")
    p.add_argument("--allow-no-psi", action="store_true", help="Allow missing memory.pressure (treated as 0.0 with warning).")
    p.add_argument("--protect", action="append", default=[], metavar="COMM", help="Additional process comm(s) to protect (repeatable or comma-separated; also reads NVFOLIO_PROTECT_COMMS).")
    p.add_argument("--lock-file", type=Path, default=None, help="Exclusive flock file path.")
    p.add_argument("--json", action="store_true", help="Emit structured JSON summary.")
    a = p.parse_args(argv)
    mode_label = "apply" if a.apply else "dry_run"

    def _emit_cli_error(exc: Exception, *, scopes_scanned: int = 0, scopes_planned: int = 0) -> int:
        print(f"ERROR: {exc}", file=sys.stderr)
        if a.json:
            err_payload: dict[str, object] = {
                "mode": mode_label,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "scopes_scanned": scopes_scanned,
                "scopes_planned": scopes_planned,
            }
            if isinstance(exc, OSError) and exc.errno is not None:
                err_payload["errno"] = exc.errno
            print(json.dumps(err_payload, indent=2, allow_nan=False))
        return 2

    try:
        _check_float("sample_sec", a.sample_sec, allow_zero=False, max_val=MAX_SAMPLE_SEC)
        if _align(_scaled_bytes("chunk_mib", a.chunk_mib, MIB, allow_zero=False, max_val=MAX_CHUNK_MIB)) < PAGE_SIZE:
            raise ValueError(f"chunk_mib too small (< 1 page): {a.chunk_mib!r}")
        _check_float("idle_cpu_pct", a.idle_cpu_pct)
        _check_float("max_psi_avg10", a.max_psi_avg10, max_val=100.0)
        if a.max_host_psi_avg10 is not None:
            _check_float("max_host_psi_avg10", a.max_host_psi_avg10, max_val=100.0)
        if a.trigger_mem_avail_pct is not None:
            _check_float("trigger_mem_avail_pct", a.trigger_mem_avail_pct, max_val=100.0)
        if a.trigger_host_psi_avg10 is not None:
            _check_float("trigger_host_psi_avg10", a.trigger_host_psi_avg10, max_val=100.0)
        _check_float("max_scope_reclaim_pct", a.max_scope_reclaim_pct, allow_zero=False, max_val=100.0)
        _check_float("refault_bounce_pct", a.refault_bounce_pct, allow_zero=False, max_val=100.0)
        _check_float("base_backoff_sec", a.base_backoff_sec, allow_zero=False)
        _check_float("max_backoff_sec", a.max_backoff_sec, allow_zero=False)
        if a.base_backoff_sec > a.max_backoff_sec:
            raise ValueError(f"base_backoff_sec ({a.base_backoff_sec}) must be <= max_backoff_sec ({a.max_backoff_sec})")
        _check_float("refault_window_sec", a.refault_window_sec, allow_zero=False)
        _scaled_bytes("min_anon_mib", a.min_anon_mib, MIB)
        _scaled_bytes("keep_warm_mib", a.keep_warm_mib, MIB)
        _scaled_bytes("max_reclaim_gib", a.max_reclaim_gib, GIB)
        _scaled_bytes("min_swap_free_gib", a.min_swap_free_gib, GIB)
    except ValueError as exc:
        if a.json:
            return _emit_cli_error(exc)
        raise
    uid = os.getuid()
    app_slice = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice")
    protected = resolve_protected_comms(a.protect)
    shared = dict(
        idle_cpu_pct=a.idle_cpu_pct, keep_warm_mib=a.keep_warm_mib, min_swap_free_gib=a.min_swap_free_gib,
        max_psi_avg10=a.max_psi_avg10, max_host_psi_avg10=a.max_host_psi_avg10, protected_comms=protected,
    )
    skip_reason: str | None = None
    backed_off: frozenset[str] = frozenset()
    refault_state: dict[str, dict[str, float | int]] = {}
    scopes: list[ScopeInfo] = []
    plan: list[ReclaimPlanItem] = []
    results: list[ReclaimResult] = []
    locked = False
    t0 = time.monotonic()
    try:
        before = read_mem_snapshot(allow_no_psi=a.allow_no_psi)
        triggered = should_trigger_reclaim(
            before,
            trigger_mem_avail_pct=a.trigger_mem_avail_pct,
            trigger_host_psi_avg10=a.trigger_host_psi_avg10,
        )
    except (OSError, ValueError) as exc:
        if a.json:
            return _emit_cli_error(exc)
        raise

    swap_hr = max(0, before.swap_free_bytes - _scaled_bytes("min_swap_free_gib", a.min_swap_free_gib, GIB))
    if not triggered:
        skip_reason = "mem_available_above_trigger"
        try:
            plan, swap_hr = build_reclaim_plan(
                scopes, before, min_anon_mib=a.min_anon_mib, max_reclaim_gib=a.max_reclaim_gib,
                trigger_mem_avail_pct=a.trigger_mem_avail_pct, trigger_host_psi_avg10=a.trigger_host_psi_avg10,
                max_scope_reclaim_pct=a.max_scope_reclaim_pct, backoff_scopes=backed_off, **shared,
            )
        except ValueError as exc:
            if a.json:
                return _emit_cli_error(exc, scopes_scanned=len(scopes))
            raise
    else:
        # Hold ONE exclusive lock across discover -> load_state -> evaluate -> plan -> execute -> post-probe -> save_state
        # whenever --apply persists refault state, eliminating split-lock and unlocked read-modify-write races.
        hold_outer_lock = bool(a.apply and a.state_file is not None)
        with contextlib.ExitStack() as lock_stack:
            if hold_outer_lock:
                try:
                    lock_stack.enter_context(_reclaim_lock(a.lock_file))
                except ReclaimLockError:
                    locked = True
                except OSError as exc:
                    return _emit_cli_error(exc, scopes_scanned=0, scopes_planned=0)
            if not locked:
                try:
                    scopes = discover_tmux_scopes(
                        app_slice, sample_sec=a.sample_sec, self_scope_name=read_self_cgroup_path(),
                        allow_no_psi=a.allow_no_psi, keep_warm_mib=a.keep_warm_mib, protected_comms=protected,
                    )
                    if a.state_file is not None:
                        prev_state = load_refault_state(a.state_file)
                        backed_off, refault_state = evaluate_refault_backoff(
                            scopes, prev_state,
                            refault_bounce_pct=a.refault_bounce_pct,
                            base_backoff_sec=a.base_backoff_sec,
                            max_backoff_sec=a.max_backoff_sec,
                            refault_window_sec=a.refault_window_sec,
                        )
                except DiscoveryError as exc:
                    return _emit_cli_error(exc)
                except (OSError, ValueError) as exc:
                    if a.json:
                        return _emit_cli_error(exc)
                    raise
                try:
                    plan, swap_hr = build_reclaim_plan(
                        scopes, before, min_anon_mib=a.min_anon_mib, max_reclaim_gib=a.max_reclaim_gib,
                        trigger_mem_avail_pct=a.trigger_mem_avail_pct, trigger_host_psi_avg10=a.trigger_host_psi_avg10,
                        max_scope_reclaim_pct=a.max_scope_reclaim_pct, backoff_scopes=backed_off, **shared,
                    )
                except ValueError as exc:
                    if a.json:
                        return _emit_cli_error(exc, scopes_scanned=len(scopes))
                    raise
                if a.apply and not plan and not a.allow_no_psi:
                    if not math.isfinite(before.psi_some_avg10):
                        print(
                            "WARNING: host memory PSI is unavailable; --apply skipped all scopes "
                            "(pass --allow-no-psi to override missing PSI).",
                            file=sys.stderr,
                        )
                    elif scopes and any(not math.isfinite(sc.psi_some_avg10) for sc in scopes):
                        missing_psi_n = sum(1 for sc in scopes if not math.isfinite(sc.psi_some_avg10))
                        print(
                            f"WARNING: memory PSI unavailable for {missing_psi_n}/{len(scopes)} scope(s); "
                            "--apply skipped all scopes (pass --allow-no-psi to override missing PSI).",
                            file=sys.stderr,
                        )
                t0 = time.monotonic()
                if a.apply and plan:
                    try:
                        if hold_outer_lock:
                            results = execute_reclaim_plan(
                                plan, chunk_mib=a.chunk_mib, lock_path=a.lock_file,
                                allow_no_psi=a.allow_no_psi, _lock_held=True, **shared,
                            )
                        else:
                            results = execute_reclaim_plan(
                                plan, chunk_mib=a.chunk_mib, lock_path=a.lock_file,
                                allow_no_psi=a.allow_no_psi, **shared,
                            )
                    except ReclaimLockError:
                        locked = True
                    except (OSError, ValueError) as exc:
                        if a.json or isinstance(exc, OSError):
                            return _emit_cli_error(exc, scopes_scanned=len(scopes), scopes_planned=len(plan))
                        raise
                if hold_outer_lock and a.state_file is not None and not locked:
                    now_post = time.time()
                    scope_map = {sc.name: sc for sc in scopes}
                    for res in results:
                        freed_b = max(0, res.mem_before_bytes - res.mem_after_bytes)
                        if freed_b > 0 and res.scope_name in scope_map:
                            sc = scope_map[res.scope_name]
                            ref_p, zsw_p = sc.refault_anon_pages, sc.zswpin_pages
                            with contextlib.suppress(OSError, ValueError):
                                with _dir_fd(sc.path) as sfd:
                                    ref_p, zsw_p = _read_scope_refault_pages(_read_nofollow(sfd, "memory.stat") or "")
                            prev_runs = int(refault_state.get(res.scope_name, {}).get("backoff_runs", 0))
                            refault_state[res.scope_name] = {
                                "ts": now_post,
                                "reclaimed_bytes": freed_b,
                                "refault_anon_pages": ref_p,
                                "zswpin_pages": zsw_p,
                                "backoff_runs": prev_runs,
                                "backoff_until_ts": 0.0,
                            }
                    live_names = set(scope_map.keys())
                    refault_state = {
                        k: v for k, v in refault_state.items()
                        if k in live_names or float(v.get("backoff_until_ts", 0.0)) > now_post
                    }
                    try:
                        save_refault_state(a.state_file, refault_state)
                    except OSError as exc:
                        print(f"WARNING: failed to save refault state {a.state_file}: {exc}", file=sys.stderr)
    try:
        elapsed, after = time.monotonic() - t0, read_mem_snapshot(allow_no_psi=a.allow_no_psi)
    except (OSError, ValueError) as exc:
        if a.json:
            return _emit_cli_error(exc, scopes_scanned=len(scopes), scopes_planned=len(plan))
        raise
    planned_mib = sum(it.request_bytes for it in plan) / MIB
    scope_freed_mib = sum(max(0, r.mem_before_bytes - r.mem_after_bytes) for r in results) / MIB
    host_avail_delta_mib = (after.mem_available_bytes - before.mem_available_bytes) / MIB
    swapped_mib = sum(r.swap_after_bytes - r.swap_before_bytes for r in results) / MIB
    hard_errs = [r for r in results if r.status.startswith("error:") or r.status.endswith("_probe_error")]
    payload = {
        "mode": "apply" if a.apply else "dry_run", "locked": locked, "skip_reason": skip_reason,
        "backed_off_scopes": sorted(backed_off), "scopes_scanned": len(scopes), "scopes_planned": len(plan),
        "swap_headroom_mib": round(swap_hr / MIB, 1), "planned_reclaim_mib": round(planned_mib, 1),
        "scope_ram_freed_mib": round(scope_freed_mib, 1), "actual_ram_freed_mib": round(scope_freed_mib, 1),
        "host_mem_available_delta_mib": round(host_avail_delta_mib, 1),
        "actual_swap_added_mib": round(swapped_mib, 1), "hard_error_count": len(hard_errs),
        "elapsed_sec": round(elapsed, 3), "before": _json_snap(before), "after": _json_snap(after),
        "plan": [{"scope": it.scope.name, "comms": list(it.scope.comms), "cpu_pct": round(it.scope.cpu_pct, 3),
                  "psi_some_avg10": round(it.scope.psi_some_avg10, 3), "anon_mib": round(it.scope.anon_bytes / MIB, 1),
                  "request_mib": round(it.request_bytes / MIB, 1)} for it in plan],
        "results": [dataclasses.asdict(r) for r in results],
    }
    if a.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(f"[{payload['mode']}] scanned={len(scopes)} planned={len(plan)} swap_headroom={payload['swap_headroom_mib']:.1f} MiB planned_reclaim={payload['planned_reclaim_mib']:.1f} MiB" + (" LOCKED" if locked else ""))
        print(f"  MemAvailable: {before.mem_available_bytes/GIB:.2f} GiB -> {after.mem_available_bytes/GIB:.2f} GiB ({host_avail_delta_mib:+.1f} MiB) | SwapFree: {before.swap_free_bytes/GIB:.2f} GiB -> {after.swap_free_bytes/GIB:.2f} GiB | PSI avg10: {before.psi_some_avg10:.2f} -> {after.psi_some_avg10:.2f}")
        if a.apply and not locked:
            print(f"  Scope RAM freed: {scope_freed_mib:.1f} MiB | Host MemAvailable delta: {host_avail_delta_mib:+.1f} MiB (swap delta: {swapped_mib:+.1f} MiB, errors={len(hard_errs)}) in {elapsed:.2f}s")
        for it in plan[:10]:
            print(f"    {it.scope.name}: anon={it.scope.anon_bytes/MIB:.0f}MiB cpu={it.scope.cpu_pct:.2f}% psi={it.scope.psi_some_avg10:.2f}% req={it.request_bytes/MIB:.0f}MiB comms={','.join(it.scope.comms)}")
    return 1 if (hard_errs or locked) else 0


if __name__ == "__main__":
    raise SystemExit(main())
