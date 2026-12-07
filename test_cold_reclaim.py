#!/usr/bin/env python3
"""Unit, boundary, security, stateful-fuzzer, and multiprocessing tests for cold_reclaim.py.

Runs cleanly under both `python3 -m unittest` and `python3 -O -m unittest` (zero bare asserts).
"""
from __future__ import annotations

import errno
import io
import json
import math
import multiprocessing
import os
import random
import re
import shlex
import subprocess
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from unittest import mock

import cold_reclaim as cr


def _make_scope(
    name: str,
    anon_mib: int,
    mem_mib: int | None = None,
    cpu_pct: float = 0.05,
    comms: tuple[str, ...] = ("agy", "zsh"),
    is_self: bool = False,
    path: Path | None = None,
    psi_some_avg10: float = 0.0,
    cpu_usage_usec: int | None = None,
    cpu_sample_mono: float | None = None,
) -> cr.ScopeInfo:
    return cr.ScopeInfo(
        name=name,
        path=path or Path(f"/fake/{name}"),
        mem_current_bytes=(mem_mib if mem_mib is not None else anon_mib + 32) * cr.MIB,
        anon_bytes=anon_mib * cr.MIB,
        swap_current_bytes=100 * cr.MIB,
        cpu_pct=cpu_pct,
        comms=comms,
        is_self=is_self,
        psi_some_avg10=psi_some_avg10,
        cpu_usage_usec=cpu_usage_usec,
        cpu_sample_mono=cpu_sample_mono,
    )


def _snap(swap_free_gib: float, psi: float = 0.0) -> cr.MemSnapshot:
    return cr.MemSnapshot(
        mem_total_bytes=122 * cr.GIB,
        mem_available_bytes=24 * cr.GIB,
        swap_total_bytes=64 * cr.GIB,
        swap_free_bytes=int(swap_free_gib * cr.GIB),
        psi_some_avg10=psi,
    )


def _write_meminfo_atomic(path: Path, swap_free_bytes: int, swap_total_bytes: int = 64 * cr.GIB) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(
        f"MemTotal: {122 * cr.GIB // 1024} kB\n"
        f"MemAvailable: {24 * cr.GIB // 1024} kB\n"
        f"SwapTotal: {swap_total_bytes // 1024} kB\n"
        f"SwapFree: {swap_free_bytes // 1024} kB\n"
    )
    os.replace(tmp, path)


def _populate_scope(
    scope_dir: Path,
    *,
    mem_bytes: int,
    anon_bytes: int | None = None,
    swap_bytes: int = 0,
    psi_text: str = "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
    cpu_usec: int = 1000,
    pids: tuple[int, ...] = (),
) -> None:
    scope_dir.mkdir(parents=True, exist_ok=True)
    (scope_dir / "memory.current").write_text(f"{mem_bytes}\n")
    (scope_dir / "memory.stat").write_text(f"anon {mem_bytes if anon_bytes is None else anon_bytes}\n")
    (scope_dir / "memory.swap.current").write_text(f"{swap_bytes}\n")
    (scope_dir / "memory.pressure").write_text(psi_text)
    (scope_dir / "cpu.stat").write_text(f"usage_usec {cpu_usec}\n")
    (scope_dir / "cgroup.procs").write_text("\n".join(str(p) for p in pids) + ("\n" if pids else ""))
    (scope_dir / "memory.reclaim").write_text("")


def _dual_reclaim_worker(
    worker_id: int,
    scope_path_str: str,
    meminfo_path_str: str,
    psi_path_str: str,
    proc_root_str: str,
    lock_path_str: str,
    request_bytes: int,
    barrier: object,
    shared_swap_free: object,
    shared_total_reclaimed: object,
    out_q: object,
) -> None:
    """Real subprocess worker synchronized on multiprocessing.Barrier for CE-9 flock proof."""
    scope_path = Path(scope_path_str)
    meminfo_path = Path(meminfo_path_str)
    psi_path = Path(psi_path_str)
    proc_root = Path(proc_root_str)
    lock_path = Path(lock_path_str)
    orig_write = cr._write_reclaim_nofollow

    def _sim_write(sd: Path, payload: bytes) -> None:
        orig_write(sd, payload)
        chunk = int(payload.decode("ascii").strip())
        with shared_swap_free.get_lock():
            shared_swap_free.value -= chunk
            new_sf = shared_swap_free.value
            _write_meminfo_atomic(meminfo_path, max(0, new_sf))
        with shared_total_reclaimed.get_lock():
            shared_total_reclaimed.value += chunk
        cur = int((sd / "memory.current").read_text().strip())
        (sd / "memory.current").write_text(f"{max(0, cur - chunk)}\n")
        time.sleep(0.004)  # Hold flock across chunks so sibling genuinely collides.

    sc = _make_scope(scope_path.name, anon_mib=2048, mem_mib=2100, path=scope_path)
    plan = [cr.ReclaimPlanItem(scope=sc, request_bytes=request_bytes)]
    barrier.wait(timeout=10.0)
    with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_sim_write):
        try:
            res = cr.execute_reclaim_plan(
                plan,
                min_swap_free_gib=3.0,
                keep_warm_mib=96.0,
                chunk_mib=64.0,
                meminfo_path=meminfo_path,
                psi_path=psi_path,
                proc_root=proc_root,
                lock_path=lock_path,
            )
            out_q.put((worker_id, "ok", sum(r.requested_bytes for r in res), [r.status for r in res]))
        except cr.ReclaimLockError:
            out_q.put((worker_id, "locked", 0, ["locked"]))


class ColdReclaimTests(unittest.TestCase):
    # --- Baseline regression tests (preserved intact) ---

    def test_refuses_when_swap_below_safety_floor(self) -> None:
        scopes = [_make_scope("tmux-spawn-1.scope", anon_mib=800)]
        plan, headroom = cr.build_reclaim_plan(
            scopes, _snap(swap_free_gib=2.5), min_swap_free_gib=3.0, max_reclaim_gib=4.0
        )
        self.assertEqual(headroom, 0)
        self.assertEqual(plan, [])

    def test_respects_swap_headroom_and_max_reclaim_caps(self) -> None:
        scopes = [
            _make_scope("tmux-spawn-a.scope", anon_mib=2000),
            _make_scope("tmux-spawn-b.scope", anon_mib=1500),
        ]
        plan, headroom = cr.build_reclaim_plan(
            scopes, _snap(swap_free_gib=4.0), min_swap_free_gib=3.0, max_reclaim_gib=3.0, keep_warm_mib=100.0
        )
        self.assertEqual(headroom, 1 * cr.GIB)
        self.assertEqual(sum(it.request_bytes for it in plan), 1 * cr.GIB)
        self.assertEqual(plan[0].scope.name, "tmux-spawn-a.scope")

    def test_excludes_self_active_and_protected_compute(self) -> None:
        scopes = [
            _make_scope("tmux-spawn-self.scope", anon_mib=900, is_self=True),
            _make_scope("tmux-spawn-active.scope", anon_mib=900, cpu_pct=1.2),
            _make_scope("tmux-spawn-compute.scope", anon_mib=900, comms=("agy", "julia")),
            _make_scope("tmux-spawn-daemon.scope", anon_mib=900, comms=("nvfoliod",)),
            _make_scope("tmux-spawn-custom.scope", anon_mib=900, comms=("solver.x",)),
            _make_scope("tmux-spawn-cold.scope", anon_mib=500, comms=("agy", "zsh")),
        ]
        # Default list protects julia & nvfoliod; custom --protect / NVFOLIO_PROTECT_COMMS protects solver.x.
        with mock.patch.dict(os.environ, {"NVFOLIO_PROTECT_COMMS": "solver.x"}, clear=False):
            prot = cr.resolve_protected_comms(["extra_app,worker_*"])
        self.assertIn("solver.x", prot)
        self.assertIn("extra_app", prot)
        self.assertIn("worker_*", prot)
        plan, _ = cr.build_reclaim_plan(scopes, _snap(swap_free_gib=10.0), keep_warm_mib=100.0, protected_comms=prot)
        self.assertEqual([it.scope.name for it in plan], ["tmux-spawn-cold.scope"])
        self.assertEqual(plan[0].request_bytes, 400 * cr.MIB)

    def test_rejects_bool_negative_nan_and_inf_values(self) -> None:
        for bad in (True, False, -1.0, float("nan"), float("inf"), float("-inf")):
            if bad is False:
                # False is bool and MUST be rejected even though int(False) == 0.
                pass
            with self.assertRaises(ValueError):
                cr.build_reclaim_plan([], _snap(10.0), idle_cpu_pct=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                cr.build_reclaim_plan([], _snap(10.0), max_reclaim_gib=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                cr.build_reclaim_plan([], _snap(10.0), min_swap_free_gib=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                cr.build_reclaim_plan([], _snap(10.0), max_psi_avg10=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                cr.execute_reclaim_plan([], chunk_mib=bad)  # type: ignore[arg-type]
        for bad_pos in (0.0, -0.5, float("nan"), float("inf"), True, False):
            with self.assertRaises(ValueError):
                cr.discover_tmux_scopes(Path("/nonexistent"), sample_sec=bad_pos)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cr.execute_reclaim_plan([], chunk_mib=65.0)
        with self.assertRaises(ValueError):
            cr.execute_reclaim_plan([], chunk_mib=0.0001)  # < 1 page

    def test_parse_meminfo_psi_and_hybrid_self_cgroup(self) -> None:
        text = "MemTotal:       1000 kB\nMemAvailable:    400 kB\nSwapTotal:       500 kB\nSwapFree:        250 kB\n"
        self.assertEqual(cr.parse_meminfo(text), (1000 * 1024, 400 * 1024, 500 * 1024, 250 * 1024))
        self.assertAlmostEqual(cr.parse_psi_some_avg10("some avg10=1.25 avg60=0.50 avg300=0.10 total=99\n"), 1.25)
        with self.assertRaises(ValueError):
            cr.parse_meminfo("MemTotal: 1000 kB\n")

        with tempfile.TemporaryDirectory() as td:
            cg = Path(td) / "cgroup"
            cg.write_text("12:cpuset:/\n11:memory:/user.slice\n0::/user.slice/tmux-spawn-42.scope\n")
            self.assertEqual(cr.read_self_cgroup_name(cg), "tmux-spawn-42.scope")

    def test_execute_clamps_live_swap_and_warm_floors_and_preserves_eagain_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = root / "tmux-spawn-1.scope"
            s1.mkdir()
            (s1 / "memory.current").write_text(str(300 * cr.MIB))
            (s1 / "memory.swap.current").write_text(str(120 * cr.MIB))
            (s1 / "memory.pressure").write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            (s1 / "cpu.stat").write_text("usage_usec 1000\n")
            (s1 / "memory.reclaim").write_text("")
            meminfo = root / "meminfo"
            _write_meminfo_atomic(meminfo, 3 * cr.GIB + 64 * cr.MIB, 60 * cr.GIB)
            psi = root / "psi"
            psi.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            lock = root / "reclaim.lock"

            sc = _make_scope("tmux-spawn-1.scope", anon_mib=600, mem_mib=700, path=s1)
            plan = [cr.ReclaimPlanItem(scope=sc, request_bytes=500 * cr.MIB)]
            res = cr.execute_reclaim_plan(
                plan, min_swap_free_gib=3.0, keep_warm_mib=96.0, meminfo_path=meminfo, psi_path=psi, lock_path=lock
            )
            self.assertEqual(res[0].status, "reclaimed")
            self.assertEqual(res[0].requested_bytes, 64 * cr.MIB)
            self.assertEqual(res[0].eagain_chunks, 0)
            self.assertEqual((s1 / "memory.reclaim").read_text().strip(), str(64 * cr.MIB))

            _write_meminfo_atomic(meminfo, 20 * cr.GIB, 60 * cr.GIB)
            (s1 / "memory.current").write_text(str(120 * cr.MIB))
            res_warm = cr.execute_reclaim_plan(
                plan, min_swap_free_gib=3.0, keep_warm_mib=96.0, meminfo_path=meminfo, psi_path=psi, lock_path=lock
            )
            self.assertEqual(res_warm[0].requested_bytes, 24 * cr.MIB)

            # Chunk-1 EAGAIN: must NOT add failed chunk to requested_bytes; tracks eagain_chunks=1 and re-probes actual delta.
            def _eagain_chunk1(sd: Path, _payload: bytes) -> None:
                (sd / "memory.current").write_text(str(112 * cr.MIB))
                (sd / "memory.swap.current").write_text(str(128 * cr.MIB))
                raise OSError(errno.EAGAIN, "EAGAIN")

            with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_eagain_chunk1):
                res_ea = cr.execute_reclaim_plan(
                    plan, min_swap_free_gib=3.0, keep_warm_mib=96.0, meminfo_path=meminfo, psi_path=psi, lock_path=lock
                )
                self.assertEqual(res_ea[0].status, "partial_reclaim")
                self.assertEqual(res_ea[0].requested_bytes, 0)
                self.assertEqual(res_ea[0].eagain_chunks, 1)
                self.assertEqual(res_ea[0].mem_before_bytes, 120 * cr.MIB)
                self.assertEqual(res_ea[0].mem_after_bytes, 112 * cr.MIB)
                self.assertEqual(res_ea[0].swap_after_bytes, 128 * cr.MIB)

            # Chunk-2 EAGAIN: chunk 1 (64 MiB) succeeds, chunk 2 partially reclaims 10 MiB before EAGAIN.
            (s1 / "memory.current").write_text(str(300 * cr.MIB))
            (s1 / "memory.swap.current").write_text(str(100 * cr.MIB))
            calls = [0]

            def _eagain_chunk2(sd: Path, payload: bytes) -> None:
                calls[0] += 1
                if calls[0] == 1:
                    c = int(payload.decode("ascii").strip())
                    (sd / "memory.current").write_text(str(300 * cr.MIB - c))
                    (sd / "memory.swap.current").write_text(str(100 * cr.MIB + c))
                    return
                (sd / "memory.current").write_text(str((300 - 64 - 10) * cr.MIB))
                (sd / "memory.swap.current").write_text(str((100 + 64 + 10) * cr.MIB))
                raise OSError(errno.EAGAIN, "EAGAIN on chunk 2")

            with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_eagain_chunk2):
                res_ea2 = cr.execute_reclaim_plan(
                    [cr.ReclaimPlanItem(sc, 200 * cr.MIB)],
                    min_swap_free_gib=3.0, keep_warm_mib=96.0, meminfo_path=meminfo, psi_path=psi, lock_path=lock,
                )
            self.assertEqual(res_ea2[0].status, "partial_reclaim")
            self.assertEqual(res_ea2[0].requested_bytes, 64 * cr.MIB)
            self.assertEqual(res_ea2[0].eagain_chunks, 1)
            self.assertEqual(res_ea2[0].mem_before_bytes, 300 * cr.MIB)
            self.assertEqual(res_ea2[0].mem_after_bytes, 226 * cr.MIB)
            self.assertEqual(res_ea2[0].swap_after_bytes, 174 * cr.MIB)

    def test_rejects_symlink_scope_and_symlink_reclaim_target(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            victim = root / "victim.txt"
            victim.write_text("do_not_overwrite")

            s_bad = root / "tmux-spawn-sym.scope"
            s_bad.mkdir()
            (s_bad / "memory.current").write_text(str(500 * cr.MIB))
            (s_bad / "memory.swap.current").write_text("0")
            os.symlink(victim, s_bad / "memory.reclaim")

            meminfo = root / "meminfo"
            _write_meminfo_atomic(meminfo, 20 * cr.GIB, 60 * cr.GIB)
            psi = root / "psi"
            psi.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")

            sc = _make_scope("tmux-spawn-sym.scope", anon_mib=400, mem_mib=500, path=s_bad)
            plan = [cr.ReclaimPlanItem(scope=sc, request_bytes=100 * cr.MIB)]
            res = cr.execute_reclaim_plan(
                plan, min_swap_free_gib=3.0, meminfo_path=meminfo, psi_path=psi, lock_path=root / "lock"
            )
            self.assertEqual(res[0].status, f"error:{errno.ELOOP}")
            self.assertEqual(victim.read_text(), "do_not_overwrite")

    # --- CE-9 & CE-10 & TMO PSI targeted regressions ---

    def test_ce10_ancestor_is_self_and_nested_cgroup_protected_python3_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = root / "app.slice"
            proc = root / "proc"
            app.mkdir()
            proc.mkdir()

            cg = root / "self_cgroup"
            cg.write_text("0::/user.slice/user-1000.slice/app.slice/tmux-spawn-42.scope/child.scope/leaf\n")
            self.assertEqual(cr.read_self_cgroup_name(cg), "tmux-spawn-42.scope")
            full_self = cr.read_self_cgroup_path(cg)
            self.assertEqual(full_self, "/user.slice/user-1000.slice/app.slice/tmux-spawn-42.scope/child.scope/leaf")

            # Scope 42 is an ancestor of caller -> must be marked is_self=True.
            s_self = app / "tmux-spawn-42.scope"
            _populate_scope(s_self, mem_bytes=600 * cr.MIB, anon_bytes=550 * cr.MIB, pids=(101,))
            (proc / "101").mkdir()
            (proc / "101" / "comm").write_text("zsh\n")

            # Scope 99 has benign top-level zsh, but nested child sub-cgroup running python3.12!
            s_nested = app / "tmux-spawn-99.scope"
            _populate_scope(s_nested, mem_bytes=600 * cr.MIB, anon_bytes=550 * cr.MIB, pids=(102,))
            nested = s_nested / "worker.sub" / "deep"
            nested.mkdir(parents=True)
            (nested / "cgroup.procs").write_text("103\n")
            (proc / "102").mkdir()
            (proc / "102" / "comm").write_text("zsh\n")
            (proc / "103").mkdir()
            (proc / "103" / "comm").write_text("python3.12\n")

            # Scope 77 is genuinely idle cold scope.
            s_cold = app / "tmux-spawn-77.scope"
            _populate_scope(s_cold, mem_bytes=500 * cr.MIB, anon_bytes=450 * cr.MIB, pids=(104,))
            (proc / "104").mkdir()
            (proc / "104" / "comm").write_text("agy\n")

            scopes = cr.discover_tmux_scopes(app, sample_sec=0.01, self_scope_name=full_self, proc_root=proc)
            by_name = {s.name: s for s in scopes}
            self.assertTrue(by_name["tmux-spawn-42.scope"].is_self)
            self.assertIn("python3.12", by_name["tmux-spawn-99.scope"].comms)
            self.assertFalse(by_name["tmux-spawn-77.scope"].is_self)

            plan, _ = cr.build_reclaim_plan(scopes, _snap(swap_free_gib=10.0), keep_warm_mib=96.0)
            self.assertEqual([it.scope.name for it in plan], ["tmux-spawn-77.scope"])

    def test_ce10_negative_meminfo_malformed_psi_16mib_floor_and_zero_write(self) -> None:
        # Negative, non-finite, bad-unit, and duplicate meminfo entries must raise ValueError.
        for bad_sf in ("-100 kB", "nan kB", "inf kB", "bad kB", "4096 MB", "4096 kB junk", "4096", ""):
            bad_txt = f"MemTotal: 1000 kB\nMemAvailable: 500 kB\nSwapTotal: 500 kB\nSwapFree: {bad_sf}\n"
            with self.assertRaises(ValueError, msg=f"SwapFree={bad_sf!r} must raise"):
                cr.parse_meminfo(bad_txt)
        with self.assertRaises(ValueError):
            cr.parse_meminfo("MemTotal: 1000 kB\nMemAvailable: 500 kB\nSwapTotal: 500 kB\nSwapFree: 250 kB\nSwapFree: 999 kB\n")
        with self.assertRaises(ValueError):
            cr.build_reclaim_plan([], cr.MemSnapshot(100, 50, 50, -1, 0.0))
        with self.assertRaises(ValueError):
            cr.build_reclaim_plan([], cr.MemSnapshot(100, 50, 50, True, 0.0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cr.build_reclaim_plan([], _snap(10.0), max_psi_avg10=100.1)
        with self.assertRaises(ValueError):
            cr.execute_reclaim_plan([cr.ReclaimPlanItem(_make_scope("tmux-spawn-b.scope", 200), True)])  # type: ignore[arg-type]

        # Malformed or out-of-range (>100%) PSI never raises uncaught ValueError.
        for bad_psi in ("some avg10=bad avg60=0.0\n", "some avg10=nan\n", "some avg10=inf\n", "some avg10=-2.0\n", "some avg10=150.0\n", "junk"):
            self.assertEqual(cr.parse_psi_some_avg10(bad_psi), 0.0)
            self.assertTrue(math.isinf(cr.parse_psi_some_avg10(bad_psi, default=math.inf)))

        # >= 16 MiB minimum reclaim request floor (CE-10.5): never emit 4096 B tail request!
        s1 = _make_scope("tmux-spawn-1.scope", anon_mib=400, mem_mib=450)  # reclaimable = 304 MiB
        s2 = _make_scope("tmux-spawn-2.scope", anon_mib=300, mem_mib=350)  # reclaimable = 204 MiB
        snap_tail = cr.MemSnapshot(
            122 * cr.GIB, 24 * cr.GIB, 64 * cr.GIB, 3 * cr.GIB + 304 * cr.MIB + cr.PAGE_SIZE, 0.0
        )
        plan, _ = cr.build_reclaim_plan([s1, s2], snap_tail, keep_warm_mib=96.0, min_swap_free_gib=3.0)
        self.assertEqual([(it.scope.name, it.request_bytes) for it in plan], [("tmux-spawn-1.scope", 304 * cr.MIB)])
        for it in plan:
            self.assertGreaterEqual(it.request_bytes, 16 * cr.MIB)

        # os.write == 0 must raise OSError(EIO) instead of spinning forever (CE-10.6).
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "tmux-spawn-1.scope"
            _populate_scope(sd, mem_bytes=300 * cr.MIB)
            with mock.patch.object(os, "write", return_value=0):
                with self.assertRaises(OSError) as cm:
                    cr._write_reclaim_nofollow(sd, b"67108864\n")
                self.assertEqual(cm.exception.errno, errno.EIO)

    def test_ce10_parent_symlink_dotdot_read_symlink_and_lock_symlink_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_parent = root / "real_app"
            real_scope = real_parent / "tmux-spawn-1.scope"
            _populate_scope(real_scope, mem_bytes=400 * cr.MIB)
            sym_parent = root / "sym_app"
            os.symlink(real_parent, sym_parent)

            meminfo = root / "meminfo"
            _write_meminfo_atomic(meminfo, 20 * cr.GIB, 60 * cr.GIB)
            psi = root / "psi"
            psi.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            lock = root / "reclaim.lock"

            # 1) Parent-directory symlink must fail with ELOOP (even though leaf is real!).
            sc_parent_sym = _make_scope("tmux-spawn-1.scope", anon_mib=350, mem_mib=400, path=sym_parent / "tmux-spawn-1.scope")
            res = cr.execute_reclaim_plan(
                [cr.ReclaimPlanItem(sc_parent_sym, 64 * cr.MIB)],
                meminfo_path=meminfo, psi_path=psi, lock_path=lock,
            )
            self.assertEqual(res[0].status, f"error:{errno.ELOOP}")
            self.assertEqual(res[0].requested_bytes, 0)
            with self.assertRaises(cr.DiscoveryError) as cm_disc:
                cr.discover_tmux_scopes(sym_parent, sample_sec=0.01)
            self.assertEqual(cm_disc.exception.errno, errno.ELOOP)

            # 2) symlink/.. traversal must fail with ELOOP.
            dotdot_path = sym_parent / ".." / "real_app" / "tmux-spawn-1.scope"
            sc_dotdot = _make_scope("tmux-spawn-1.scope", anon_mib=350, mem_mib=400, path=dotdot_path)
            res_dd = cr.execute_reclaim_plan(
                [cr.ReclaimPlanItem(sc_dotdot, 64 * cr.MIB)],
                meminfo_path=meminfo, psi_path=psi, lock_path=lock,
            )
            self.assertEqual(res_dd[0].status, f"error:{errno.ELOOP}")

            # 3) Symlinked read file (memory.current) must fail with ELOOP (CE-10.6 O_NOFOLLOW on reads).
            s_read_sym = root / "tmux-spawn-readsym.scope"
            _populate_scope(s_read_sym, mem_bytes=400 * cr.MIB)
            decoy = root / "decoy_mem"
            decoy.write_text(f"{400 * cr.MIB}\n")
            (s_read_sym / "memory.current").unlink()
            os.symlink(decoy, s_read_sym / "memory.current")
            sc_rs = _make_scope("tmux-spawn-readsym.scope", anon_mib=350, mem_mib=400, path=s_read_sym)
            res_rs = cr.execute_reclaim_plan(
                [cr.ReclaimPlanItem(sc_rs, 64 * cr.MIB)],
                meminfo_path=meminfo, psi_path=psi, lock_path=lock,
            )
            self.assertEqual(res_rs[0].status, f"error:{errno.ELOOP}")
            self.assertEqual(res_rs[0].requested_bytes, 0)

            # 4) Symlinked lock file must raise OSError(ELOOP) before any write.
            sym_lock = root / "sym.lock"
            os.symlink(decoy, sym_lock)
            sc_ok = _make_scope("tmux-spawn-1.scope", anon_mib=350, mem_mib=400, path=real_scope)
            with self.assertRaises(OSError) as cm:
                cr.execute_reclaim_plan(
                    [cr.ReclaimPlanItem(sc_ok, 64 * cr.MIB)],
                    meminfo_path=meminfo, psi_path=psi, lock_path=sym_lock,
                )
            self.assertEqual(cm.exception.errno, errno.ELOOP)

    def test_ce9_chunking_and_mid_scope_live_recheck_aborts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = root / "proc"
            proc.mkdir()
            (proc / "501").mkdir()
            (proc / "501" / "comm").write_text("zsh\n")
            (proc / "502").mkdir()
            (proc / "502" / "comm").write_text("julia\n")
            meminfo = root / "meminfo"
            psi = root / "psi"
            psi.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            lock = root / "reclaim.lock"

            # Case A: 200 MiB request splits into [64, 64, 64, 8] MiB chunks.
            sd = root / "tmux-spawn-chunks.scope"
            _populate_scope(sd, mem_bytes=400 * cr.MIB, pids=(501,))
            _write_meminfo_atomic(meminfo, 20 * cr.GIB)
            chunks_seen: list[int] = []
            orig_write = cr._write_reclaim_nofollow

            def _record_write(p: Path, data: bytes) -> None:
                orig_write(p, data)
                c = int(data.decode("ascii").strip())
                chunks_seen.append(c)
                cur = int((p / "memory.current").read_text().strip())
                (p / "memory.current").write_text(f"{cur - c}\n")

            sc = _make_scope("tmux-spawn-chunks.scope", anon_mib=350, mem_mib=400, path=sd, cpu_usage_usec=1000, cpu_sample_mono=time.monotonic())
            with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_record_write):
                res = cr.execute_reclaim_plan(
                    [cr.ReclaimPlanItem(sc, 200 * cr.MIB)],
                    meminfo_path=meminfo, psi_path=psi, proc_root=proc, lock_path=lock,
                )
            self.assertEqual(chunks_seen, [64 * cr.MIB, 64 * cr.MIB, 64 * cr.MIB, 8 * cr.MIB])
            self.assertEqual(res[0].status, "reclaimed")
            self.assertEqual(res[0].requested_bytes, 200 * cr.MIB)

            # Case B: Newly spawned nested `julia`, CPU spike, and PSI spike each halt BEFORE chunk 2.
            for label, trigger, expected_status in (
                ("protected", lambda p: (p / "sub").mkdir() or (p / "sub" / "cgroup.procs").write_text("502\n"), "stopped_protected"),
                ("cpu", lambda p: (p / "cpu.stat").write_text("usage_usec 9999999\n"), "stopped_active_cpu"),
                ("psi", lambda p: (p / "memory.pressure").write_text("some avg10=1.25 avg60=0.50 total=10\n"), "stopped_psi"),
                ("bad_psi", lambda p: (p / "memory.pressure").write_text("some avg10=bad avg60=0.50 total=10\n"), "stopped_psi"),
            ):
                s_case = root / f"tmux-spawn-{label}.scope"
                _populate_scope(s_case, mem_bytes=400 * cr.MIB, pids=(501,), cpu_usec=1000)
                writes = []

                def _hook(p: Path, data: bytes, fn=trigger, w=writes) -> None:
                    orig_write(p, data)
                    c = int(data.decode("ascii").strip())
                    w.append(c)
                    (p / "memory.current").write_text(f"{int((p / 'memory.current').read_text()) - c}\n")
                    fn(p)

                sc_c = _make_scope(s_case.name, anon_mib=350, mem_mib=400, path=s_case, cpu_usage_usec=1000, cpu_sample_mono=time.monotonic())
                with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_hook):
                    r = cr.execute_reclaim_plan(
                        [cr.ReclaimPlanItem(sc_c, 200 * cr.MIB)],
                        meminfo_path=meminfo, psi_path=psi, proc_root=proc, lock_path=lock,
                    )
                self.assertEqual(len(writes), 1, f"{label}: must stop after chunk 1")
                self.assertEqual(r[0].status, expected_status, f"{label}: wrong status")
                self.assertEqual(r[0].requested_bytes, 64 * cr.MIB)

    def test_ce10_kv_int_malformed_empty_psi_nan_mono_and_float_overflow(self) -> None:
        # Repro 1: malformed cpu.stat / memory.stat ("anon \n", "usage_usec \n") must raise ValueError, never IndexError!
        for bad_kv, key in (("anon \n", "anon"), ("usage_usec \n", "usage_usec"), ("anon 4096 extra\n", "anon")):
            with self.assertRaises(ValueError, msg=f"{bad_kv!r} must raise ValueError, not IndexError"):
                cr._kv_int(bad_kv, key)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = root / "app.slice"
            proc = root / "proc"
            app.mkdir()
            proc.mkdir()
            meminfo = root / "meminfo"
            _write_meminfo_atomic(meminfo, 20 * cr.GIB)
            psi = root / "psi"
            psi.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            lock = root / "reclaim.lock"

            # Scope with malformed cpu.stat ("usage_usec \n") -> discover skips cleanly, execute fails closed ("error:val").
            s_bad_cpu = app / "tmux-spawn-badcpu.scope"
            _populate_scope(s_bad_cpu, mem_bytes=400 * cr.MIB)
            (s_bad_cpu / "cpu.stat").write_text("usage_usec \n")
            # Scope with existing 0-byte memory.pressure -> fail-closed (psi=inf, skipped_psi, 0 written)!
            s_empty_psi = app / "tmux-spawn-emptypsi.scope"
            _populate_scope(s_empty_psi, mem_bytes=400 * cr.MIB, psi_text="")
            # Scope with valid config for hostile ScopeInfo cpu_sample_mono tests.
            s_good = app / "tmux-spawn-good.scope"
            _populate_scope(s_good, mem_bytes=400 * cr.MIB)

            discovered = cr.discover_tmux_scopes(app, sample_sec=0.01, proc_root=proc)
            by_name = {s.name: s for s in discovered}
            self.assertNotIn("tmux-spawn-badcpu.scope", by_name)
            self.assertTrue(math.isinf(by_name["tmux-spawn-emptypsi.scope"].psi_some_avg10))
            plan_d, _ = cr.build_reclaim_plan(discovered, _snap(20.0))
            self.assertEqual([it.scope.name for it in plan_d], ["tmux-spawn-good.scope"])

            # Executor: malformed cpu.stat -> error:val, 0 written.
            sc_bad = _make_scope("tmux-spawn-badcpu.scope", anon_mib=350, mem_mib=400, path=s_bad_cpu)
            r_bad = cr.execute_reclaim_plan([cr.ReclaimPlanItem(sc_bad, 64 * cr.MIB)], meminfo_path=meminfo, psi_path=psi, proc_root=proc, lock_path=lock)
            self.assertEqual(r_bad[0].status, "error:val")
            self.assertEqual(r_bad[0].requested_bytes, 0)

            # Executor: existing 0-byte and whitespace-only memory.pressure -> skipped_psi, 0 written.
            for empty_txt in ("", "   \n"):
                (s_empty_psi / "memory.pressure").write_text(empty_txt)
                sc_ep = _make_scope("tmux-spawn-emptypsi.scope", anon_mib=350, mem_mib=400, path=s_empty_psi)
                r_ep = cr.execute_reclaim_plan([cr.ReclaimPlanItem(sc_ep, 64 * cr.MIB)], meminfo_path=meminfo, psi_path=psi, proc_root=proc, lock_path=lock)
                self.assertEqual(r_ep[0].status, "skipped_psi")
                self.assertEqual(r_ep[0].requested_bytes, 0)

            # Repro 2: corrupt cpu_sample_mono / cpu_usage_usec (NaN, Inf, -1, bool) -> raise ValueError upfront!
            for bad_u, bad_m in (
                (1000, float("nan")),
                (1000, float("inf")),
                (1000, -1.0),
                (1000, True),
                (True, 1.0),
                (-5, 1.0),
            ):
                sc_hm = _make_scope(
                    "tmux-spawn-good.scope", anon_mib=350, mem_mib=400, path=s_good,
                    cpu_usage_usec=bad_u, cpu_sample_mono=bad_m,  # type: ignore[arg-type]
                )
                with self.assertRaises(ValueError, msg=f"corrupt ({bad_u!r}, {bad_m!r}) must raise ValueError in plan"):
                    cr.build_reclaim_plan([sc_hm], _snap(20.0))
                with self.assertRaises(ValueError, msg=f"corrupt ({bad_u!r}, {bad_m!r}) must raise ValueError in exec"):
                    cr.execute_reclaim_plan([cr.ReclaimPlanItem(sc_hm, 64 * cr.MIB)], meminfo_path=meminfo, psi_path=psi, proc_root=proc, lock_path=lock)

            # Half-set (one None, one valid) -> fail closed skipped_active_cpu with 0 written!
            for half_u, half_m in ((1000, None), (None, 1.0)):
                sc_half = _make_scope(
                    "tmux-spawn-good.scope", anon_mib=350, mem_mib=400, path=s_good,
                    cpu_usage_usec=half_u, cpu_sample_mono=half_m,
                )
                r_half = cr.execute_reclaim_plan([cr.ReclaimPlanItem(sc_half, 64 * cr.MIB)], meminfo_path=meminfo, psi_path=psi, proc_root=proc, lock_path=lock)
                self.assertEqual(r_half[0].status, "skipped_active_cpu", f"half-set ({half_u!r}, {half_m!r}) must fail closed")
                self.assertEqual(r_half[0].requested_bytes, 0)

        # Advisory 1: 1e308 overflow must raise ValueError (not OverflowError).
        for kw in (
            {"max_reclaim_gib": 1e308},
            {"min_swap_free_gib": 1e308},
            {"min_anon_mib": 1e308},
            {"keep_warm_mib": 1e308},
        ):
            with self.assertRaises(ValueError, msg=f"{kw} must raise ValueError, not OverflowError"):
                cr.build_reclaim_plan([], _snap(10.0), **kw)
        with self.assertRaises(ValueError):
            cr.execute_reclaim_plan([], min_swap_free_gib=1e308)
        with self.assertRaises(ValueError):
            cr.execute_reclaim_plan([], keep_warm_mib=1e308)

    def _build_swap_migration_sandbox(
        self,
        root: Path,
        script: Path,
        *,
        dev_name: str = "nvme9n1p2",
        partuuid: str = "11111111-2222-3333-4444-555555555555",
        lsblk_mnt: str = "",
        lsblk_fstype: str = "",
        swap_active: bool = False,
    ) -> tuple[Path, dict[str, str]]:
        """Create a host-independent dry-run sandbox for swap migration scripts (zero live block-device assumptions)."""
        sys_block = root / "sys_block"
        holders = sys_block / dev_name / "holders"
        holders.mkdir(parents=True, exist_ok=True)
        (sys_block / dev_name / "size").write_text(f"{64 * 1024 * 1024 * 2}\n")  # 64 GiB in 512B sectors
        fake_bin = root / "fake_bin"
        fake_bin.mkdir(parents=True, exist_ok=True)
        dev_path = f"/dev/{dev_name}"
        part_link = f"/dev/disk/by-partuuid/{partuuid}"

        def _mkbin(name: str, body: str) -> None:
            p = fake_bin / name
            p.write_text("#!/usr/bin/env bash\n" + body + "\n")
            p.chmod(0o755)

        _mkbin("findmnt", "exit 1")
        _mkbin("lsblk", f'echo \'TYPE="part" FSTYPE="{lsblk_fstype}" MOUNTPOINTS="{lsblk_mnt}"\'')
        _mkbin("blkid", f'if [[ -n "{lsblk_fstype}" ]]; then echo "{lsblk_fstype}"; exit 0; fi; exit 2')
        _mkbin("modinfo", "exit 0")
        _mkbin("df", "echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'\necho '/dev/root 500000000 100000000 200000000 50% /'")
        _mkbin("sysctl", 'if [[ "${1:-}" == "-n" && "${2:-}" == "vm.compaction_proactiveness" ]]; then echo 0; else exit 0; fi')
        _mkbin("swapon", "echo 'NAME TYPE SIZE USED PRIO'\necho '/swapfile file 34359738368 1073741824 10'")
        _mkbin("systemctl", "exit 0")
        _mkbin(
            "readlink",
            f'if [[ "${{1:-}}" == "-f" && "${{2:-}}" == "{part_link}" ]]; then echo "{dev_path}"; exit 0; fi\n'
            f'exec /usr/bin/readlink "$@"',
        )

        # Copy script and shared helper library into sandbox, overriding only _is_block_dev / zram0 sysfs checks.
        def _patch_src(text: str) -> str:
            p = text.replace(
                "_is_block_dev() {\n    [[ -b \"$1\" ]]\n}",
                f'_is_block_dev() {{ [[ "$1" == "{part_link}" || "$1" == "{dev_path}" ]]; }}',
            )
            p = p.replace(
                "verify_zram0_backing_dev() {",
                "verify_zram0_backing_dev() {\n    return 0",
            )
            if swap_active:
                p = p.replace(
                    "is_swap_active() {",
                    f'is_swap_active() {{\n    if [[ "$1" == "{dev_path}" ]]; then return 0; fi',
                )
            return p

        lib_sh = script.parent / "lib_swap_migration.sh"
        sb_lib = root / lib_sh.name
        sb_lib.write_text(_patch_src(lib_sh.read_text()))
        sb_lib.chmod(0o644)

        sb_script = root / script.name
        sb_script.write_text(_patch_src(script.read_text()))
        sb_script.chmod(0o755)

        env = os.environ.copy()
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '/usr/bin:/bin')}"
        env["SYS_BLOCK_ROOT"] = str(sys_block)
        return sb_script, env

    def test_swap_migration_shell_helpers_other_swap_free_and_backup_validation(self) -> None:
        """Read-only unit verification of swap migration shell helpers against temp fixtures (zero host mutations)."""
        ops_dir = Path(__file__).resolve().parent / "ops" / "swap-migration"
        apply_sh = ops_dir / "apply_swap_migration.sh"
        rollback_sh = ops_dir / "rollback_swap_migration.sh"
        test_uuid = "11111111-2222-3333-4444-555555555555"

        # 0) CLI validation: missing or malformed --partuuid must fail closed with exit 2.
        for script in (apply_sh, rollback_sh):
            p_missing = subprocess.run(["bash", str(script), "--dry-run"], capture_output=True, text=True)
            self.assertEqual(p_missing.returncode, 2, f"{script.name} must require --partuuid")
            p_bad = subprocess.run(["bash", str(script), "--partuuid", "../bad;id", "--dry-run"], capture_output=True, text=True)
            self.assertEqual(p_bad.returncode, 2, f"{script.name} must reject malformed --partuuid")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Verify apply_swap_migration.sh --dry-run enforces all B4/B5/M13 safety invariants (host-independent).
            sb_apply, env_apply = self._build_swap_migration_sandbox(root, apply_sh, partuuid=test_uuid)
            sb_backup_root = root / "backups"
            p_dry = subprocess.run(
                ["bash", str(sb_apply), "--partuuid", test_uuid, "--backup-root", str(sb_backup_root), "--dry-run"],
                capture_output=True, text=True, env=env_apply, check=True,
            )
            self.assertIn(
                r"Before=swap.target swapfile.swap dev-disk-by\x2dpartuuid-11111111\x2d2222\x2d3333\x2d4444\x2d555555555555.swap",
                p_dry.stdout,
            )
            self.assertIn("printf %s N > /sys/module/zswap/parameters/enabled", p_dry.stdout)
            self.assertIn("printf N > /sys/module/zswap/parameters/enabled", p_dry.stdout)
            idx_swapoff = p_dry.stdout.find("swapoff -- /swapfile")
            idx_stop_sf = p_dry.stdout.find("systemctl stop swapfile.swap")
            idx_rm = p_dry.stdout.find("rm -f /swapfile")
            self.assertGreater(idx_swapoff, -1, "apply dry-run missing swapoff -- /swapfile")
            self.assertGreater(idx_stop_sf, idx_swapoff, "systemctl stop swapfile.swap must appear after swapoff -- /swapfile")
            self.assertGreater(idx_rm, idx_stop_sf, "rm -f /swapfile must appear after systemctl stop swapfile.swap")
            self.assertIn("verify_raw_partition_safe(/dev/nvme9n1p2, allow_swap=0)", p_dry.stdout)
            self.assertIn("[DRY-RUN] headroom check (/dev/zram0):", p_dry.stdout)
            self.assertIn("MemAvailable=", p_dry.stdout)
            self.assertIn("host_psi_avg10=", p_dry.stdout)
            self.assertIn(f"{sb_backup_root}/original", p_dry.stdout)
            self.assertIn(f"{sb_backup_root}/latest", p_dry.stdout)
            self.assertIn("try-restart earlyoom.service", p_dry.stdout)
            self.assertIn("Priority=10", p_dry.stdout)

            # 1b) Verify rollback_swap_migration.sh --dry-run runs Step 0..5 cleanly AND previews Step 3 swapoff (DS-Sys R4 Adv 1).
            sb_rb, env_rb = self._build_swap_migration_sandbox(
                root / "rb", rollback_sh, partuuid=test_uuid, lsblk_mnt="[SWAP]", lsblk_fstype="swap", swap_active=True
            )
            p_rb = subprocess.run(
                ["bash", str(sb_rb), "--partuuid", test_uuid, "--backup-root", str(sb_backup_root), "--dry-run"],
                capture_output=True, text=True, env=env_rb, check=True,
            )
            self.assertIn("Step 0: Pre-flight Validation", p_rb.stdout)
            idx_rb_zram = p_rb.stdout.find("Step 2: State-Driven NVMe Partition / zram0 Restoration")
            idx_rb_stage = p_rb.stdout.find("Step 3: Clean Up Leftover Apply Staging Swapfile")
            self.assertGreater(idx_rb_zram, -1, "rollback dry-run missing Step 2 zram0 restoration")
            self.assertGreater(idx_rb_stage, idx_rb_zram, "zram0 restoration must precede apply stage swap cleanup")
            self.assertIn("try-restart earlyoom.service", p_rb.stdout)
            idx_rb_swapoff = p_rb.stdout.find("[DRY-RUN] swapoff -- /dev/nvme9n1p2")
            idx_rb_disable_nvme = p_rb.stdout.find(
                r"[DRY-RUN] systemctl disable --now dev-disk-by\x2dpartuuid-11111111\x2d2222\x2d3333\x2d4444\x2d555555555555.swap"
            )
            idx_rb_wipefs = p_rb.stdout.find("[DRY-RUN] wipefs -a /dev/disk/by-partuuid/")
            self.assertGreater(idx_rb_swapoff, -1, "rollback dry-run Step 2 must preview swapoff before wipefs")
            self.assertGreater(
                idx_rb_disable_nvme, idx_rb_swapoff,
                "systemctl disable --now on NVMe swap unit must appear after swapoff in rollback dry-run",
            )
            self.assertGreater(idx_rb_wipefs, idx_rb_disable_nvme, "wipefs must appear after disable --now in rollback dry-run")
            idx_rb_step4 = p_rb.stdout.find("Step 4: Restore ")
            self.assertGreater(idx_rb_step4, -1, "rollback dry-run missing Step 4")
            step4_out = p_rb.stdout[idx_rb_step4:]
            idx_rb_sf_swapoff = step4_out.find("[DRY-RUN] swapoff -- /swapfile\n")
            idx_rb_sf_stop = step4_out.find("[DRY-RUN] systemctl stop swapfile.swap\n")
            idx_rb_sf_rm = step4_out.find("[DRY-RUN] rm -f /swapfile\n")
            self.assertGreater(idx_rb_sf_swapoff, -1, "rollback dry-run Step 4 missing swapoff -- /swapfile")
            self.assertGreater(
                idx_rb_sf_stop, idx_rb_sf_swapoff,
                "rollback dry-run Step 4 must stop swapfile.swap after swapoff -- /swapfile",
            )
            self.assertGreater(
                idx_rb_sf_rm, idx_rb_sf_stop,
                "rollback dry-run Step 4 must rm -f /swapfile after stopping swapfile.swap",
            )

            # 2) Verify is_swap_active, other_swap_free_kib, swap_used_kib, mem_available_kib, and read_host_psi_avg10.
            fake_swaps = root / "swaps"
            fake_swaps.write_text(
                "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
                f"/dev/nvme9n1p2                          partition\t{64*1048576}\t{15*1048576}\t10\n"
                f"/swapfile                               file\t\t{64*1048576}\t{60*1048576}\t10\n"
            )
            good_psi = root / "psi_ok"
            good_psi.write_text("some avg10=1.25 avg60=0.50 avg300=0.10 total=99\n")
            bad_psi = root / "psi_bad"
            bad_psi.write_text("some avg10=NaN total=0\n")
            lib_sh = ops_dir / "lib_swap_migration.sh"
            for script in (apply_sh, rollback_sh):
                self.assertIn('source "${SCRIPT_DIR}/lib_swap_migration.sh"', script.read_text())
            probe = subprocess.run(
                [
                    "bash", "-c",
                    f"source '{lib_sh}'; "
                    f"is_swap_active /swapfile {fake_swaps} && a=1 || a=0; "
                    f"is_swap_active /swapfile.stage {fake_swaps} && b=1 || b=0; "
                    f"p_ok=$(read_host_psi_avg10 {good_psi}); "
                    f"read_host_psi_avg10 {bad_psi} >/dev/null && pb=0 || pb=1; "
                    f"read_host_psi_avg10 {root / 'no_psi'} >/dev/null && pm=0 || pm=1; "
                    f"echo \"$(other_swap_free_kib /dev/nvme9n1p2 {fake_swaps}) $(swap_used_kib /dev/nvme9n1p2 {fake_swaps}) $(other_swap_free_kib /swapfile {fake_swaps}) $a $b $p_ok $pb $pm\"",
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(probe.stdout.strip(), f"{4*1048576} {15*1048576} {49*1048576} 1 0 1.25 1 1")

            # 3) Verify rollback validate_backup_file rejects missing, empty, symlink, and /dev/null.
            ok_file = root / "ok.conf"
            ok_file.write_text("[zram0]\n")
            empty_file = root / "empty.conf"
            empty_file.write_text("")
            sym_null = root / "null.conf"
            os.symlink("/dev/null", sym_null)
            sym_ok = root / "sym.conf"
            os.symlink(ok_file, sym_ok)
            for path, want_rc in ((ok_file, 0), (empty_file, 1), (sym_null, 1), (sym_ok, 1), (root / "missing.conf", 1)):
                p_val = subprocess.run(
                    [
                        "bash", "-c",
                        f"source '{lib_sh}'; validate_backup_file '{path}'",
                    ],
                    capture_output=True, text=True,
                )
                self.assertEqual(p_val.returncode, want_rc, f"validate_backup_file({path}) unexpected rc={p_val.returncode}")

            # 4) Verify B5 verify_raw_partition_safe unconditionally using mocked SYS_BLOCK_ROOT (DS-Sys R4 Adv 2).
            mock_sys = root / "mock_sys"
            (mock_sys / "nvme9n1p2" / "holders").mkdir(parents=True)
            helper_def = f"MODE=dry-run; SYS_BLOCK_ROOT='{mock_sys}'; source '{lib_sh}'; "
            p_notblk = subprocess.run(["bash", "-c", helper_def + f"verify_raw_partition_safe '{ok_file}' 0"], capture_output=True, text=True)
            self.assertNotEqual(p_notblk.returncode, 0)

            mock_ok = (
                helper_def
                + "_is_block_dev() { return 0; }; is_swap_active() { return 1; }; "
                + "findmnt() { return 1; }; "
                + "lsblk() { echo 'TYPE=\"part\" FSTYPE=\"\" MOUNTPOINTS=\"\"'; }; "
                + "blkid() { return 2; }; "
            )
            p_ok_dev = subprocess.run(["bash", "-c", mock_ok + "verify_raw_partition_safe /dev/nvme9n1p2 0"], capture_output=True, text=True)
            self.assertEqual(p_ok_dev.returncode, 0, p_ok_dev.stderr)
            # Active holder -> MUST fail closed!
            (mock_sys / "nvme9n1p2" / "holders" / "dm-0").write_text("")
            p_holder = subprocess.run(["bash", "-c", mock_ok + "verify_raw_partition_safe /dev/nvme9n1p2 0"], capture_output=True, text=True)
            self.assertNotEqual(p_holder.returncode, 0)
            (mock_sys / "nvme9n1p2" / "holders" / "dm-0").unlink()
            # findmnt rc=2 -> MUST fail closed!
            p_fm2 = subprocess.run(["bash", "-c", mock_ok + "findmnt() { return 2; }; verify_raw_partition_safe /dev/nvme9n1p2 0"], capture_output=True, text=True)
            self.assertNotEqual(p_fm2.returncode, 0)
            # Mounted (findmnt rc=0) -> MUST fail closed!
            p_mnt = subprocess.run(["bash", "-c", mock_ok + "findmnt() { return 0; }; verify_raw_partition_safe /dev/nvme9n1p2 0"], capture_output=True, text=True)
            self.assertNotEqual(p_mnt.returncode, 0)
            # lsblk LVM2_member -> MUST fail closed!
            p_lvm = subprocess.run(
                ["bash", "-c", mock_ok + "lsblk() { echo 'TYPE=\"part\" FSTYPE=\"LVM2_member\" MOUNTPOINTS=\"\"'; }; verify_raw_partition_safe /dev/nvme9n1p2 0"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_lvm.returncode, 0)
            # blkid crypto_LUKS -> MUST fail closed!
            p_luks = subprocess.run(
                ["bash", "-c", mock_ok + "blkid() { echo 'crypto_LUKS'; return 0; }; verify_raw_partition_safe /dev/nvme9n1p2 0"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_luks.returncode, 0)

    def test_tmo_per_cgroup_psi_cap_configurable(self) -> None:
        scopes = [
            _make_scope("tmux-spawn-ok.scope", anon_mib=400, psi_some_avg10=0.99),
            _make_scope("tmux-spawn-edge.scope", anon_mib=400, psi_some_avg10=1.0),
            _make_scope("tmux-spawn-high.scope", anon_mib=400, psi_some_avg10=2.4),
            _make_scope("tmux-spawn-inf.scope", anon_mib=400, psi_some_avg10=math.inf),
        ]
        plan_default, _ = cr.build_reclaim_plan(scopes, _snap(10.0))
        self.assertEqual([it.scope.name for it in plan_default], ["tmux-spawn-ok.scope"])
        plan_relaxed, _ = cr.build_reclaim_plan(scopes, _snap(10.0), max_psi_avg10=2.5)
        self.assertEqual(
            sorted(it.scope.name for it in plan_relaxed),
            ["tmux-spawn-edge.scope", "tmux-spawn-high.scope", "tmux-spawn-ok.scope"],
        )
        # NaN psi_some_avg10 on ScopeInfo must raise ValueError rather than silently passing.
        with self.assertRaises(ValueError):
            cr.build_reclaim_plan([_make_scope("tmux-spawn-nan.scope", anon_mib=400, psi_some_avg10=float("nan"))], _snap(10.0))

    # --- Fix-track C1: M14, M15, Host PSI, and Minors ---

    def test_m14_discovery_error_on_missing_unreadable_or_symlink_slice(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Missing slice -> DiscoveryError(ENOENT).
            with self.assertRaises(cr.DiscoveryError) as cm_miss:
                cr.discover_tmux_scopes(root / "no_such_slice", sample_sec=0.01)
            self.assertEqual(cm_miss.exception.errno, errno.ENOENT)

            # 2) Unreadable slice (chmod 000, non-root) -> DiscoveryError(EACCES).
            if os.geteuid() != 0:
                locked_dir = root / "unreadable.slice"
                locked_dir.mkdir(mode=0o700)
                os.chmod(locked_dir, 0o000)
                try:
                    with self.assertRaises(cr.DiscoveryError) as cm_perm:
                        cr.discover_tmux_scopes(locked_dir, sample_sec=0.01)
                    self.assertEqual(cm_perm.exception.errno, errno.EACCES)
                finally:
                    os.chmod(locked_dir, 0o700)

            # 3) Readable empty slice -> [] (no error).
            empty_dir = root / "empty.slice"
            empty_dir.mkdir()
            self.assertEqual(cr.discover_tmux_scopes(empty_dir, sample_sec=0.01), [])

            # 4) main() logs error to stderr, returns exit code 2, and emits valid JSON {"error": ...} under --json.
            for extra_args in ([], ["--json"]):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with (
                    mock.patch.object(cr, "read_mem_snapshot", return_value=_snap(10.0)),
                    mock.patch.object(cr, "read_self_cgroup_path", return_value="/user.slice/tmux-spawn-self.scope"),
                    mock.patch.object(cr, "discover_tmux_scopes", side_effect=cr.DiscoveryError(errno.ENOENT, "cannot open cgroup slice")),
                    mock.patch("sys.stdout", out_buf),
                    mock.patch("sys.stderr", err_buf),
                ):
                    rc = cr.main(["--dry-run", "--sample-sec", "0.01", *extra_args])
                self.assertEqual(rc, 2)
                self.assertIn("cannot open cgroup slice", err_buf.getvalue())
                if "--json" in extra_args:
                    payload = json.loads(out_buf.getvalue())
                    self.assertIn("cannot open cgroup slice", payload["error"])
                    self.assertEqual(payload["scopes_planned"], 0)

            # 5) main() with 0 matching scopes in a readable slice still exits 0.
            out_ok = io.StringIO()
            with (
                mock.patch.object(cr, "read_mem_snapshot", return_value=_snap(10.0)),
                mock.patch.object(cr, "read_self_cgroup_path", return_value="/user.slice/tmux-spawn-self.scope"),
                mock.patch.object(cr, "discover_tmux_scopes", return_value=[]),
                mock.patch("sys.stdout", out_ok),
            ):
                self.assertEqual(cr.main(["--dry-run", "--sample-sec", "0.01"]), 0)

    def test_m15_missing_psi_and_missing_usage_usec_fail_closed_and_allow_no_psi(self) -> None:
        self.assertIsNone(cr._kv_int("nr_periods 10\nnr_throttled 0\n", "usage_usec"))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app, proc = root / "app.slice", root / "proc"
            app.mkdir()
            proc.mkdir()
            meminfo, psi_host, lock = root / "meminfo", root / "psi_host", root / "reclaim.lock"
            _write_meminfo_atomic(meminfo, 20 * cr.GIB)
            psi_host.write_text("some avg10=0.05 avg60=0.02 avg300=0.01 total=10\n")

            # Scope A: missing memory.pressure file entirely.
            s_nopsi = app / "tmux-spawn-nopsi.scope"
            _populate_scope(s_nopsi, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            (s_nopsi / "memory.pressure").unlink()

            # Scope B: corrupt memory.pressure file (must fail closed EVEN with allow_no_psi=True!).
            s_badpsi = app / "tmux-spawn-badpsi.scope"
            _populate_scope(s_badpsi, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB, psi_text="corrupt\n")

            # Scope C: cpu.stat exists but lacks usage_usec key.
            s_nocpu_key = app / "tmux-spawn-nousec.scope"
            _populate_scope(s_nocpu_key, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            (s_nocpu_key / "cpu.stat").write_text("nr_periods 10\nnr_throttled 0\n")

            # Scope D: cpu.stat missing completely.
            s_nocpu_file = app / "tmux-spawn-nocpufile.scope"
            _populate_scope(s_nocpu_file, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            (s_nocpu_file / "cpu.stat").unlink()

            # Default discovery (allow_no_psi=False): missing PSI -> inf; missing cpu/usage_usec -> omitted!
            disc_def = cr.discover_tmux_scopes(app, sample_sec=0.01, proc_root=proc)
            by_def = {s.name: s for s in disc_def}
            self.assertNotIn("tmux-spawn-nousec.scope", by_def)
            self.assertNotIn("tmux-spawn-nocpufile.scope", by_def)
            self.assertTrue(math.isinf(by_def["tmux-spawn-nopsi.scope"].psi_some_avg10))
            self.assertTrue(math.isinf(by_def["tmux-spawn-badpsi.scope"].psi_some_avg10))
            plan_def, _ = cr.build_reclaim_plan(disc_def, _snap(20.0))
            self.assertEqual(plan_def, [])

            # Discovery with allow_no_psi=True: emits RuntimeWarning for missing PSI -> 0.0, but corrupt PSI STILL inf!
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                disc_allow = cr.discover_tmux_scopes(app, sample_sec=0.01, proc_root=proc, allow_no_psi=True)
            self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught), "allow_no_psi must emit RuntimeWarning")
            by_allow = {s.name: s for s in disc_allow}
            self.assertEqual(by_allow["tmux-spawn-nopsi.scope"].psi_some_avg10, 0.0)
            self.assertTrue(math.isinf(by_allow["tmux-spawn-badpsi.scope"].psi_some_avg10))
            plan_allow, _ = cr.build_reclaim_plan(disc_allow, _snap(20.0))
            self.assertEqual([it.scope.name for it in plan_allow], ["tmux-spawn-nopsi.scope"])

            # Executor default (allow_no_psi=False): missing memory.pressure -> skipped_psi, 0 written.
            sc_nopsi = _make_scope("tmux-spawn-nopsi.scope", anon_mib=350, mem_mib=400, path=s_nopsi)
            r_nopsi = cr.execute_reclaim_plan([cr.ReclaimPlanItem(sc_nopsi, 64 * cr.MIB)], meminfo_path=meminfo, psi_path=psi_host, proc_root=proc, lock_path=lock)
            self.assertEqual(r_nopsi[0].status, "skipped_psi")
            self.assertEqual(r_nopsi[0].requested_bytes, 0)

            # Executor with allow_no_psi=True: missing memory.pressure succeeds with warning; corrupt STILL skipped_psi!
            with warnings.catch_warnings(record=True) as caught_ex:
                warnings.simplefilter("always")
                r_allow = cr.execute_reclaim_plan(
                    [cr.ReclaimPlanItem(sc_nopsi, 64 * cr.MIB)],
                    meminfo_path=meminfo, psi_path=psi_host, proc_root=proc, lock_path=lock, allow_no_psi=True,
                )
            self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught_ex))
            self.assertEqual(r_allow[0].status, "reclaimed")
            self.assertEqual(r_allow[0].requested_bytes, 64 * cr.MIB)

            sc_badpsi = _make_scope("tmux-spawn-badpsi.scope", anon_mib=350, mem_mib=400, path=s_badpsi)
            r_badpsi = cr.execute_reclaim_plan(
                [cr.ReclaimPlanItem(sc_badpsi, 64 * cr.MIB)],
                meminfo_path=meminfo, psi_path=psi_host, proc_root=proc, lock_path=lock, allow_no_psi=True,
            )
            self.assertEqual(r_badpsi[0].status, "skipped_psi")
            self.assertEqual(r_badpsi[0].requested_bytes, 0)

            # Executor: missing cpu.stat or missing usage_usec -> skipped_unknown_cpu, 0 written.
            for s_path in (s_nocpu_key, s_nocpu_file):
                sc_nc = _make_scope(s_path.name, anon_mib=350, mem_mib=400, path=s_path)
                r_nc = cr.execute_reclaim_plan([cr.ReclaimPlanItem(sc_nc, 64 * cr.MIB)], meminfo_path=meminfo, psi_path=psi_host, proc_root=proc, lock_path=lock)
                self.assertEqual(r_nc[0].status, "skipped_unknown_cpu")
                self.assertEqual(r_nc[0].requested_bytes, 0)

            # Mid-scope usage_usec disappearance after chunk 1 -> stopped_unknown_cpu before chunk 2!
            s_mid = app / "tmux-spawn-midcpu.scope"
            _populate_scope(s_mid, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            orig_w = cr._write_reclaim_nofollow

            def _drop_usec(p: Path, data: bytes) -> None:
                orig_w(p, data)
                (p / "memory.current").write_text(str(336 * cr.MIB))
                (p / "cpu.stat").write_text("nr_periods 99\n")

            sc_mid = _make_scope(s_mid.name, anon_mib=350, mem_mib=400, path=s_mid)
            with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_drop_usec):
                r_mid = cr.execute_reclaim_plan([cr.ReclaimPlanItem(sc_mid, 128 * cr.MIB)], meminfo_path=meminfo, psi_path=psi_host, proc_root=proc, lock_path=lock)
            self.assertEqual(r_mid[0].status, "stopped_unknown_cpu")
            self.assertEqual(r_mid[0].requested_bytes, 64 * cr.MIB)

    def test_host_psi_gate_planning_and_execution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meminfo, psi_host, lock = root / "meminfo", root / "psi_host", root / "reclaim.lock"
            proc = root / "proc"
            proc.mkdir()
            _write_meminfo_atomic(meminfo, 20 * cr.GIB)

            # read_mem_snapshot fail-closed on missing/corrupt host PSI; allow_no_psi=True overrides missing only.
            snap_miss = cr.read_mem_snapshot(meminfo, psi_host)
            self.assertTrue(math.isinf(snap_miss.psi_some_avg10))
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter("always")
                snap_allow = cr.read_mem_snapshot(meminfo, psi_host, allow_no_psi=True)
            self.assertEqual(snap_allow.psi_some_avg10, 0.0)
            self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in cw))
            psi_host.write_text("corrupt_host_psi\n")
            self.assertTrue(math.isinf(cr.read_mem_snapshot(meminfo, psi_host, allow_no_psi=True).psi_some_avg10))

            # Planning: host PSI >= max_host_psi_avg10 returns empty plan even when scope PSI is 0.0.
            s1 = root / "tmux-spawn-hpsi.scope"
            _populate_scope(s1, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            sc = _make_scope(s1.name, anon_mib=350, mem_mib=400, path=s1, psi_some_avg10=0.2)
            plan_blocked, hr = cr.build_reclaim_plan([sc], _snap(20.0, psi=1.5), max_psi_avg10=1.0)
            self.assertEqual(plan_blocked, [])
            self.assertGreater(hr, 0)
            # Independent max_host_psi_avg10=2.0 allows reclaim when host PSI is 1.5 and scope PSI is 0.2.
            plan_ok, _ = cr.build_reclaim_plan([sc], _snap(20.0, psi=1.5), max_psi_avg10=1.0, max_host_psi_avg10=2.0)
            self.assertEqual([it.scope.name for it in plan_ok], [s1.name])

            # Execution: high host PSI -> skipped_host_psi; independent cap allows; mid-chunk spike -> stopped_host_psi.
            psi_host.write_text("some avg10=1.50 avg60=0.50 total=10\n")
            r_blk = cr.execute_reclaim_plan([cr.ReclaimPlanItem(sc, 64 * cr.MIB)], meminfo_path=meminfo, psi_path=psi_host, proc_root=proc, lock_path=lock, max_psi_avg10=1.0)
            self.assertEqual(r_blk[0].status, "skipped_host_psi")
            self.assertEqual(r_blk[0].requested_bytes, 0)

            orig_w = cr._write_reclaim_nofollow

            def _spike_host_psi(p: Path, data: bytes) -> None:
                orig_w(p, data)
                (p / "memory.current").write_text(str(336 * cr.MIB))
                psi_host.write_text("some avg10=2.50 avg60=0.50 total=20\n")

            with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_spike_host_psi):
                r_mid = cr.execute_reclaim_plan(
                    [cr.ReclaimPlanItem(sc, 128 * cr.MIB)],
                    meminfo_path=meminfo, psi_path=psi_host, proc_root=proc, lock_path=lock,
                    max_psi_avg10=1.0, max_host_psi_avg10=2.0,
                )
            self.assertEqual(r_mid[0].status, "stopped_host_psi")
            self.assertEqual(r_mid[0].requested_bytes, 64 * cr.MIB)

    def test_c1_minors_sample_sec_cap_scope_validation_fd_leak_and_signed_delta(self) -> None:
        # 1) sample_sec > 60.0 rejected cleanly in both API and CLI.
        for bad_sec in (60.001, 61.0, 3600.0):
            with self.assertRaises(ValueError):
                cr.discover_tmux_scopes(Path("/nonexistent"), sample_sec=bad_sec)
        with self.assertRaises(ValueError):
            cr.main(["--dry-run", "--sample-sec", "60.1"])
        self.assertEqual(cr._check_float("sample_sec", 60.0, allow_zero=False, max_val=cr.MAX_SAMPLE_SEC), 60.0)

        # 2) Validate all ScopeInfo & MemSnapshot fields in both build_reclaim_plan & execute_reclaim_plan.
        bad_scopes = [
            cr.ScopeInfo("s", Path("/fake/s"), True, 100, 0, 0.0, (), False, 0.0),  # type: ignore[arg-type]
            cr.ScopeInfo("s", Path("/fake/s"), -1, 100, 0, 0.0, (), False, 0.0),
            cr.ScopeInfo("s", Path("/fake/s"), 100, False, 0, 0.0, (), False, 0.0),  # type: ignore[arg-type]
            cr.ScopeInfo("s", Path("/fake/s"), 100, -5, 0, 0.0, (), False, 0.0),
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, -1, 0.0, (), False, 0.0),
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, True, 0.0, (), False, 0.0),  # type: ignore[arg-type]
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, 0, True, (), False, 0.0),  # type: ignore[arg-type]
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, 0, -0.1, (), False, 0.0),
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, 0, float("nan"), (), False, 0.0),
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, 0, float("inf"), (), False, 0.0),
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, 0, 0.0, (), False, True),  # type: ignore[arg-type]
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, 0, 0.0, (), False, -0.1),
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, 0, 0.0, (), False, float("nan")),
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, 0, 0.0, (), False, float("-inf")),
            cr.ScopeInfo("s", Path("/fake/s"), 100, 100, 0, 0.0, (), 1, 0.0),  # type: ignore[arg-type]
        ]
        for bad_sc in bad_scopes:
            with self.assertRaises(ValueError, msg=f"build_reclaim_plan must reject {bad_sc!r}"):
                cr.build_reclaim_plan([bad_sc], _snap(10.0))
            with self.assertRaises(ValueError, msg=f"execute_reclaim_plan must reject {bad_sc!r}"):
                cr.execute_reclaim_plan([cr.ReclaimPlanItem(bad_sc, 64 * cr.MIB)])
        for bad_snap_psi in (True, -0.5, float("nan"), float("-inf")):
            with self.assertRaises(ValueError):
                cr.build_reclaim_plan([], cr.MemSnapshot(100, 50, 50, 50, bad_snap_psi))  # type: ignore[arg-type]

        # 3) Raw fd leak guard when os.fdopen fails inside _read_nofollow.
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sample.txt"
            f.write_text("hello\n")
            closed_fds: list[int] = []
            opened_fds: list[int] = []
            real_open, real_close = os.open, os.close

            def _track_open(*args: object, **kwargs: object) -> int:
                fd = real_open(*args, **kwargs)  # type: ignore[arg-type]
                if args and args[0] == "sample.txt":
                    opened_fds.append(fd)
                return fd

            def _track_close(fd: int) -> None:
                closed_fds.append(fd)
                real_close(fd)

            with (
                mock.patch.object(os, "open", side_effect=_track_open),
                mock.patch.object(os, "close", side_effect=_track_close),
                mock.patch.object(os, "fdopen", side_effect=RuntimeError("simulated fdopen failure")),
            ):
                with self.assertRaises(RuntimeError):
                    cr._read_nofollow(f)
            self.assertEqual(len(opened_fds), 1)
            self.assertIn(opened_fds[0], closed_fds, "raw fd leaked when os.fdopen raised!")

            # 4) Signed swap delta formatting (negative swap delta must print '-10.0 MiB', never '+-10.0') + JSON fields.
            sc = _make_scope("tmux-spawn-1.scope", anon_mib=300, path=Path(td) / "s1")
            snap_before = cr.MemSnapshot(122 * cr.GIB, 24 * cr.GIB, 64 * cr.GIB, 10 * cr.GIB, 0.1)
            snap_after = cr.MemSnapshot(122 * cr.GIB, 24 * cr.GIB - 20 * cr.MIB, 64 * cr.GIB, 10 * cr.GIB, math.inf)
            fake_res = [cr.ReclaimResult("tmux-spawn-1.scope", 64 * cr.MIB, 300 * cr.MIB, 250 * cr.MIB, 100 * cr.MIB, 90 * cr.MIB, "reclaimed", 0)]
            txt_buf, json_buf = io.StringIO(), io.StringIO()
            for use_json, buf in ((False, txt_buf), (True, json_buf)):
                args = ["--apply", "--sample-sec", "0.01", *(["--json"] if use_json else [])]
                with (
                    mock.patch.object(cr, "read_mem_snapshot", side_effect=[snap_before, snap_after]),
                    mock.patch.object(cr, "read_self_cgroup_path", return_value="/user.slice/tmux-spawn-self.scope"),
                    mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc]),
                    mock.patch.object(cr, "execute_reclaim_plan", return_value=fake_res),
                    mock.patch("sys.stdout", buf),
                ):
                    self.assertEqual(cr.main(args), 0)
            out_txt = txt_buf.getvalue()
            self.assertIn("swap delta: -10.0 MiB", out_txt)
            self.assertNotIn("+-", out_txt)
            self.assertIn("Scope RAM freed: 50.0 MiB", out_txt)
            self.assertIn("Host MemAvailable delta: -20.0 MiB", out_txt)
            out_json = json.loads(json_buf.getvalue())
            self.assertEqual(out_json["scope_ram_freed_mib"], 50.0)
            self.assertEqual(out_json["actual_ram_freed_mib"], 50.0)
            self.assertEqual(out_json["host_mem_available_delta_mib"], -20.0)
            self.assertEqual(out_json["actual_swap_added_mib"], -10.0)
            self.assertIsNone(out_json["after"]["psi_some_avg10"])

    # --- R2 Fix-Track C1: All-failed discovery, final probe error, Wave 1B trap/state.env/adoption ---

    def test_r2_all_scopes_failed_discovery_error_and_final_probe_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app, proc = root / "app.slice", root / "proc"
            app.mkdir()
            proc.mkdir()
            meminfo, psi_host, lock = root / "meminfo", root / "psi_host", root / "reclaim.lock"
            _write_meminfo_atomic(meminfo, 20 * cr.GIB)
            psi_host.write_text("some avg10=0.05 avg60=0.02 avg300=0.01 total=10\n")

            # 1) Pass-1 all-scopes failed (both scopes lack usage_usec) -> DiscoveryError(EIO) -> main() exit 2!
            for idx in (1, 2):
                sd = app / f"tmux-spawn-bad{idx}.scope"
                _populate_scope(sd, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
                (sd / "cpu.stat").write_text("nr_periods 5\n")
            with self.assertRaises(cr.DiscoveryError) as cm_p1:
                cr.discover_tmux_scopes(app, sample_sec=0.01, proc_root=proc)
            self.assertEqual(cm_p1.exception.errno, errno.EIO)
            self.assertIn("all 2 tmux scope(s)", str(cm_p1.exception))

            out_buf, err_buf = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(cr, "read_mem_snapshot", return_value=_snap(10.0)),
                mock.patch.object(cr, "read_self_cgroup_path", return_value="/user.slice/tmux-spawn-self.scope"),
                mock.patch.object(cr, "discover_tmux_scopes", side_effect=cm_p1.exception),
                mock.patch("sys.stdout", out_buf),
                mock.patch("sys.stderr", err_buf),
            ):
                rc = cr.main(["--dry-run", "--json", "--sample-sec", "0.01"])
            self.assertEqual(rc, 2)
            self.assertIn("all 2 tmux scope(s)", err_buf.getvalue())
            self.assertIn("all 2 tmux scope(s)", json.loads(out_buf.getvalue())["error"])

            # 2) Pass-2 all-scopes failed (scope passes pass-1 cpu.stat, fails pass-2 probe) -> DiscoveryError(EIO)!
            app_p2 = root / "app_p2.slice"
            app_p2.mkdir()
            s_p2 = app_p2 / "tmux-spawn-p2.scope"
            _populate_scope(s_p2, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)

            def _break_pass2(_sec: float) -> None:
                (s_p2 / "memory.current").unlink()

            with mock.patch.object(cr.time, "sleep", side_effect=_break_pass2):
                with self.assertRaises(cr.DiscoveryError) as cm_p2:
                    cr.discover_tmux_scopes(app_p2, sample_sec=0.01, proc_root=proc)
            self.assertEqual(cm_p2.exception.errno, errno.EIO)
            self.assertIn("all 1 tmux scope(s)", str(cm_p2.exception))

            # 3) Readable empty slice still returns [] cleanly (no false DiscoveryError).
            empty_slice = root / "empty.slice"
            empty_slice.mkdir()
            self.assertEqual(cr.discover_tmux_scopes(empty_slice, sample_sec=0.01, proc_root=proc), [])

            # 4) Post-reclaim final probe failure -> status becomes '*_probe_error', never silent 'reclaimed'!
            s_pf = root / "tmux-spawn-probeerr.scope"
            _populate_scope(s_pf, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            sc_pf = _make_scope(s_pf.name, anon_mib=350, mem_mib=400, path=s_pf)
            orig_w = cr._write_reclaim_nofollow

            def _write_then_break_probe(p: Path, data: bytes) -> None:
                orig_w(p, data)
                (p / "memory.current").unlink()

            with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_write_then_break_probe):
                r_pf = cr.execute_reclaim_plan(
                    [cr.ReclaimPlanItem(sc_pf, 64 * cr.MIB)],
                    meminfo_path=meminfo, psi_path=psi_host, proc_root=proc, lock_path=lock,
                )
            self.assertEqual(r_pf[0].status, "reclaimed_probe_error")
            self.assertEqual(r_pf[0].requested_bytes, 64 * cr.MIB)

            # EAGAIN + broken final probe -> 'partial_reclaim_probe_error'.
            _populate_scope(s_pf, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)

            def _eagain_then_break_probe(p: Path, _data: bytes) -> None:
                (p / "memory.swap.current").write_text("not_an_int\n")
                raise OSError(errno.EAGAIN, "EAGAIN")

            with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_eagain_then_break_probe):
                r_ea_pf = cr.execute_reclaim_plan(
                    [cr.ReclaimPlanItem(sc_pf, 64 * cr.MIB)],
                    meminfo_path=meminfo, psi_path=psi_host, proc_root=proc, lock_path=lock,
                )
            self.assertEqual(r_ea_pf[0].status, "partial_reclaim_probe_error")
            self.assertEqual(r_ea_pf[0].requested_bytes, 0)
            self.assertEqual(r_ea_pf[0].eagain_chunks, 1)

    def test_r2_swap_migration_trap_state_env_and_rollback_adoption(self) -> None:
        """Isolated unit tests for trap ordering, state.env parsing, and rollback staging adoption."""
        ops_dir = Path(__file__).resolve().parent / "ops" / "swap-migration"
        apply_sh = ops_dir / "apply_swap_migration.sh"
        rollback_sh = ops_dir / "rollback_swap_migration.sh"
        test_uuid = "11111111-2222-3333-4444-555555555555"

        # 1) Verify STAGE_SWAP_CREATED=1 precedes fallocate in apply, and ROLLBACK_STAGE_CREATED=1 precedes fallocate in rollback.
        apply_src = apply_sh.read_text()
        self.assertLess(
            apply_src.index("STAGE_SWAP_CREATED=1"),
            apply_src.index('run_cmd fallocate -l "${STAGE_SIZE_GIB}G" "$STAGE_SWAP"'),
            "STAGE_SWAP_CREATED=1 must be set BEFORE fallocate",
        )
        rb_src = rollback_sh.read_text()
        self.assertLess(
            rb_src.index("ROLLBACK_STAGE_CREATED=1"),
            rb_src.index('run_cmd fallocate -l "${STAGE_SIZE_GIB}G" "$STAGE_SWAP"'),
            "ROLLBACK_STAGE_CREATED=1 must be set BEFORE fallocate",
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 2) Verify apply --dry-run writes state.env, cp -L, and net projected headroom check.
            sb_apply, env_apply = self._build_swap_migration_sandbox(root / "ap", apply_sh, partuuid=test_uuid)
            p_dry = subprocess.run(
                ["bash", str(sb_apply), "--partuuid", test_uuid, "--dry-run"],
                capture_output=True, text=True, env=env_apply, check=True,
            )
            self.assertIn("cp -L --preserve=mode,timestamps", p_dry.stdout)
            self.assertIn("state.env <<EOF", p_dry.stdout)
            for key in ("PRE_ZSWAP_ENABLED=", "PRE_MTHP_64K_ENABLED=", "PRE_SWAPFILE_UNIT_EXISTED=", "PRE_ZRAM_WB_TIMER_ACTIVE="):
                self.assertIn(key, p_dry.stdout)
            self.assertIn("net_proj_other_free=", p_dry.stdout)

            # 3) Test apply_swap_migration.sh cleanup_on_abort removes partially created inactive STAGE_SWAP on fallocate failure.
            lib_sh = ops_dir / "lib_swap_migration.sh"
            partial_stage = root / "stage.partial"
            p_apply_trap = subprocess.run(
                [
                    "bash", "-c",
                    f"set -euo pipefail; "
                    f"MODE=execute; APPLY_SUCCEEDED=0; STAGE_SWAP_CREATED=0; CLEANUP_TEMP_FILES=(); "
                    f"STAGE_SWAP='{partial_stage}'; SCRIPT_DIR='{ops_dir}'; NVME0_PARTUUID='{test_uuid}'; "
                    f"source '{lib_sh}'; "
                    f"eval \"$(sed -n '/^cleanup_on_abort()/,/^}}/p' {apply_sh})\"; "
                    f"is_swap_active() {{ return 1; }}; "
                    f"trap cleanup_on_abort EXIT; "
                    f"STAGE_SWAP_CREATED=1; echo partial > \"$STAGE_SWAP\"; exit 1",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(p_apply_trap.returncode, 1)
            self.assertFalse(partial_stage.exists(), "apply cleanup_on_abort failed to unlink partial stage file!")
            self.assertIn(f"rollback_swap_migration.sh --partuuid {test_uuid} --execute", p_apply_trap.stderr)

            # 4) Test rollback_swap_migration.sh cleanup_on_abort:
            rb_partial = root / "rb.partial"
            p_rb_trap_a = subprocess.run(
                [
                    "bash", "-c",
                    f"set -euo pipefail; MODE=execute; ROLLBACK_SUCCEEDED=0; ROLLBACK_STAGE_CREATED=1; "
                    f"STAGE_SWAP='{rb_partial}'; SCRIPT_DIR='{ops_dir}'; BACKUP_DIR='{root}'; NVME0_PARTUUID='{test_uuid}'; "
                    f"source '{lib_sh}'; "
                    f"eval \"$(sed -n '/^cleanup_on_abort()/,/^}}/p' {rollback_sh})\"; "
                    f"is_swap_active() {{ return 1; }}; "
                    f"trap cleanup_on_abort EXIT; echo partial > \"$STAGE_SWAP\"; exit 1",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(p_rb_trap_a.returncode, 1)
            self.assertFalse(rb_partial.exists(), "rollback cleanup_on_abort failed to unlink partial inactive stage!")

            rb_active = root / "rb.active"
            rb_active.write_text("active_populated")
            p_rb_trap_b = subprocess.run(
                [
                    "bash", "-c",
                    f"set -euo pipefail; MODE=execute; ROLLBACK_SUCCEEDED=0; ROLLBACK_STAGE_CREATED=1; "
                    f"STAGE_SWAP='{rb_active}'; SCRIPT_DIR='{ops_dir}'; BACKUP_DIR='{root}'; NVME0_PARTUUID='{test_uuid}'; "
                    f"source '{lib_sh}'; "
                    f"eval \"$(sed -n '/^cleanup_on_abort()/,/^}}/p' {rollback_sh})\"; "
                    f"is_swap_active() {{ return 0; }}; swap_used_kib() {{ echo 1048576; }}; check_evac_headroom_live() {{ return 1; }}; "
                    f"trap cleanup_on_abort EXIT; exit 1",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(p_rb_trap_b.returncode, 1)
            self.assertTrue(rb_active.exists(), "rollback cleanup_on_abort must NOT unlink active swapfile!")
            self.assertIn("safe to retry rollback", p_rb_trap_b.stderr)

            rb_adopted = root / "rb.adopted"
            rb_adopted.write_text("adopted_stage")
            p_rb_trap_c = subprocess.run(
                [
                    "bash", "-c",
                    f"set -euo pipefail; MODE=execute; ROLLBACK_SUCCEEDED=0; ROLLBACK_STAGE_CREATED=0; "
                    f"STAGE_SWAP='{rb_adopted}'; SCRIPT_DIR='{ops_dir}'; BACKUP_DIR='{root}'; NVME0_PARTUUID='{test_uuid}'; "
                    f"source '{lib_sh}'; "
                    f"eval \"$(sed -n '/^cleanup_on_abort()/,/^}}/p' {rollback_sh})\"; "
                    f"trap cleanup_on_abort EXIT; exit 1",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(p_rb_trap_c.returncode, 1)
            self.assertTrue(rb_adopted.exists(), "rollback cleanup_on_abort must NOT delete adopted stage!")

            # 5) Test read_state_env_key parses safely (NO shell execution!) & read_bracketed_token parses mTHP tokens.
            state_env = root / "state.env"
            pwn_marker = root / "pwned"
            state_env.write_text(
                f"PRE_ZSWAP_ENABLED=Y\n"
                f"PRE_MTHP_64K_ENABLED=madvise\n"
                f"PRE_SWAPFILE_UNIT_EXISTED=0\n"
                f"PRE_ZRAM_WB_TIMER_ACTIVE=1\n"
                f"EVIL=$(touch {pwn_marker})\n"
            )
            p_env = subprocess.run(
                [
                    "bash", "-c",
                    f"source '{lib_sh}'; "
                    f"echo \"$(read_state_env_key '{state_env}' PRE_ZSWAP_ENABLED N) "
                    f"$(read_state_env_key '{state_env}' PRE_MTHP_64K_ENABLED never) "
                    f"$(read_state_env_key '{state_env}' PRE_SWAPFILE_UNIT_EXISTED 1) "
                    f"$(read_state_env_key '{state_env}' PRE_ZRAM_WB_TIMER_ACTIVE 0) "
                    f"$(read_state_env_key '{root / 'missing.env'}' PRE_ZSWAP_ENABLED N)\"; "
                    f"read_state_env_key '{state_env}' EVIL fallback >/dev/null",
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(p_env.stdout.strip(), "Y madvise 0 1 N")
            self.assertFalse(pwn_marker.exists(), "read_state_env_key executed shell command!")

            mthp_f = root / "mthp_enabled"
            mthp_f.write_text("always inherit [madvise] never\n")
            p_tok = subprocess.run(
                [
                    "bash", "-c",
                    f"source '{lib_sh}'; read_bracketed_token '{mthp_f}'",
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(p_tok.stdout.strip(), "madvise")

            # 6) End-to-end rollback_swap_migration.sh --dry-run --backup-dir proof for state.env restore & injection rejection.
            sb_rb, env_rb = self._build_swap_migration_sandbox(root / "rb2", rollback_sh, partuuid=test_uuid)
            bk_custom = root / "bk_custom"
            bk_custom.mkdir()
            (bk_custom / "state.env").write_text(
                "PRE_ZSWAP_ENABLED=Y\nPRE_MTHP_64K_ENABLED=madvise\nPRE_SWAPFILE_UNIT_EXISTED=0\nPRE_ZRAM_WB_TIMER_ACTIVE=1\n"
            )
            p_rb_custom = subprocess.run(
                ["bash", str(sb_rb), "--partuuid", test_uuid, "--dry-run", "--backup-dir", str(bk_custom)],
                capture_output=True, text=True, env=env_rb, check=True,
            )
            self.assertIn("printf %s madvise > /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled", p_rb_custom.stdout)
            self.assertIn("printf %s Y > /sys/module/zswap/parameters/enabled", p_rb_custom.stdout)
            self.assertIn("rm -f /etc/systemd/system/swapfile.swap", p_rb_custom.stdout)
            self.assertIn("systemctl start zram-writeback.timer", p_rb_custom.stdout)

            bk_evil = root / "bk_evil"
            bk_evil.mkdir()
            (bk_evil / "state.env").write_text(f"PRE_ZSWAP_ENABLED=$(touch {pwn_marker})\n")
            p_rb_evil = subprocess.run(
                ["bash", str(sb_rb), "--partuuid", test_uuid, "--dry-run", "--backup-dir", str(bk_evil)],
                capture_output=True, text=True, env=env_rb,
            )
            self.assertNotEqual(p_rb_evil.returncode, 0, "invalid PRE_ZSWAP_ENABLED must fail closed")
            self.assertFalse(pwn_marker.exists(), "rollback_swap_migration.sh must never execute state.env content!")

            # 7) Isolated Step-0 staging adoption vs inactive-orphan cleanup vs symlink rejection.
            rb_step0_lines = [
                ln for ln in rb_src.splitlines()
                if "# Handle pre-existing rollback staging file cleanly" in ln
            ]
            self.assertEqual(len(rb_step0_lines), 1)
            step0_block = rb_src.split("# Handle pre-existing rollback staging file cleanly (no retry self-lockout).\n", 1)[1].split("\n\ncompaction=", 1)[0]
            active_f = root / "adopt_active"
            active_f.write_text("x")
            p_adopt = subprocess.run(
                [
                    "bash", "-c",
                    f"set -euo pipefail; STAGE_SWAP='{active_f}'; stage_swap_active=0; ROLLBACK_STAGE_CREATED=1; orphan_rollback_stage=0; "
                    f"is_swap_active() {{ return 0; }}; "
                    f"{step0_block}\n"
                    f"echo \"$stage_swap_active $ROLLBACK_STAGE_CREATED $orphan_rollback_stage\"",
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(p_adopt.stdout.strip().splitlines()[-1], "1 0 0")

            orphan_f = root / "orphan_inactive"
            orphan_f.write_text("x")
            p_orphan = subprocess.run(
                [
                    "bash", "-c",
                    f"set -euo pipefail; STAGE_SWAP='{orphan_f}'; stage_swap_active=0; ROLLBACK_STAGE_CREATED=0; orphan_rollback_stage=0; "
                    f"is_swap_active() {{ return 1; }}; "
                    f"{step0_block}\n"
                    f"echo \"$stage_swap_active $ROLLBACK_STAGE_CREATED $orphan_rollback_stage\"",
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(p_orphan.stdout.strip().splitlines()[-1], "0 0 1")

            sym_stage = root / "sym_stage"
            os.symlink(orphan_f, sym_stage)
            p_sym_stage = subprocess.run(
                [
                    "bash", "-c",
                    f"set -euo pipefail; STAGE_SWAP='{sym_stage}'; stage_swap_active=0; ROLLBACK_STAGE_CREATED=0; orphan_rollback_stage=0; "
                    f"is_swap_active() {{ return 1; }}; "
                    f"{step0_block}",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_sym_stage.returncode, 0, "symlinked STAGE_SWAP must fail closed")

    # --- R3 Fix: Fable M-2 (active swap [SWAP] mountpoint in rollback Step 0), Minor 4, Minor 5 + DS-Sys R4 Adv 2/3/4 ---

    def test_r3_rollback_active_swap_mountpoint_and_cold_reclaim_probe_error_exit(self) -> None:
        ops_dir = Path(__file__).resolve().parent / "ops" / "swap-migration"
        apply_sh = ops_dir / "apply_swap_migration.sh"
        rollback_sh = ops_dir / "rollback_swap_migration.sh"
        plan_md = (ops_dir / "PLAN.md").read_text()

        # 1) Verify rollback call-site discipline: Step 0 passes allow_active_swap=1, Step 3 pre-wipefs passes 0.
        rb_src = rollback_sh.read_text()
        self.assertIn('verify_partition_unmounted_no_holders "$nvme0_real" 1', rb_src)
        self.assertIn('verify_partition_unmounted_no_holders "$nvme0_real" 0', rb_src)
        self.assertLess(
            rb_src.index('verify_partition_unmounted_no_holders "$nvme0_real" 1'),
            rb_src.index('verify_partition_unmounted_no_holders "$nvme0_real" 0'),
        )

        # 2) DS-Sys R4 Adv 3 & 4: assert tools directly inside lib_swap_migration.sh + script call sites AND test stripped PATH.
        lib_sh = ops_dir / "lib_swap_migration.sh"
        lib_src = lib_sh.read_text()
        apply_src = apply_sh.read_text()
        apply_req_line = next((ln for ln in apply_src.splitlines() if ln.strip().startswith("require_tools")), "")
        self.assertTrue(apply_req_line, "apply script must call require_tools")
        self.assertIn("\nrequire_tools\n", rb_src, "rollback script must call require_tools")
        for tool in ("date", "mkdir", "modinfo", "zramctl", "modprobe", "sysctl", "df"):
            self.assertTrue(
                f" {tool} " in f" {lib_src} " or f" {tool} " in f" {apply_req_line} ",
                f"apply require_tools missing {tool}",
            )
        for tool in ("zramctl", "modprobe", "sysctl", "df", "wipefs", "blkid", "findmnt"):
            self.assertIn(tool, lib_src, f"rollback require_tools missing {tool}")
        p_missing_tool = subprocess.run(
            ["bash", "-c", f"source '{lib_sh}'\nPATH=/nonexistent\n{apply_req_line}"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(p_missing_tool.returncode, 0, "require_tools must fail when required tools are missing")
        self.assertIn("modinfo", p_missing_tool.stderr)

        self.assertIn("systemctl try-restart earlyoom.service", plan_md)
        self.assertNotIn("systemctl restart earlyoom.service", plan_md)
        self.assertIn("do NOT re-run", plan_md)
        self.assertIn("Remove the leading '#'", plan_md)

        # 3) Unconditional behavioral test of verify_partition_unmounted_no_holders with mocked SYS_BLOCK_ROOT (DS-Sys R4 Adv 2).
        with tempfile.TemporaryDirectory() as td_sys:
            mock_sys = Path(td_sys)
            (mock_sys / "nvme9n1p2" / "holders").mkdir(parents=True)
            rb_fn = f"set -euo pipefail; SYS_BLOCK_ROOT='{mock_sys}'; source '{lib_sh}'; "
            # (a) Step 0 (allow_active_swap=1): active [SWAP] in /proc/swaps + swap fstype -> PASS (both dry-run and execute).
            for mode in ("dry-run", "execute"):
                p_ok = subprocess.run(
                    [
                        "bash", "-c",
                        f"MODE={mode}; {rb_fn}"
                        "findmnt() { return 1; }; "
                        "is_swap_active() { return 0; }; "
                        "lsblk() { echo 'TYPE=\"part\" FSTYPE=\"swap\" MOUNTPOINTS=\"[SWAP]\"'; }; "
                        "blkid() { echo 'swap'; return 0; }; "
                        "verify_partition_unmounted_no_holders /dev/nvme9n1p2 1",
                    ],
                    capture_output=True, text=True,
                )
                self.assertEqual(p_ok.returncode, 0, f"Step 0 ({mode}) must accept active [SWAP]: {p_ok.stderr}")

            # (b) Step 0 (allow_active_swap=1): [SWAP] when NOT active in /proc/swaps -> REJECT.
            p_not_active = subprocess.run(
                [
                    "bash", "-c",
                    f"MODE=execute; {rb_fn}"
                    "findmnt() { return 1; }; "
                    "is_swap_active() { return 1; }; "
                    "lsblk() { echo 'TYPE=\"part\" FSTYPE=\"swap\" MOUNTPOINTS=\"[SWAP]\"'; }; "
                    "blkid() { echo 'swap'; return 0; }; "
                    "verify_partition_unmounted_no_holders /dev/nvme9n1p2 1",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_not_active.returncode, 0, "[SWAP] without /proc/swaps entry must be rejected")

            # (c) Step 0 (allow_active_swap=1): filesystem mountpoint /mnt/foo -> REJECT.
            p_fs_mnt = subprocess.run(
                [
                    "bash", "-c",
                    f"MODE=execute; {rb_fn}"
                    "findmnt() { return 1; }; "
                    "is_swap_active() { return 0; }; "
                    "lsblk() { echo 'TYPE=\"part\" FSTYPE=\"swap\" MOUNTPOINTS=\"/mnt/foo\"'; }; "
                    "blkid() { echo 'swap'; return 0; }; "
                    "verify_partition_unmounted_no_holders /dev/nvme9n1p2 1",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_fs_mnt.returncode, 0, "filesystem mountpoint /mnt/foo must be rejected")

            # (d) Step 3 pre-wipefs (allow_active_swap=0): [SWAP] MUST be rejected even if active; empty MOUNTPOINTS passes.
            p_step3_rej = subprocess.run(
                [
                    "bash", "-c",
                    f"MODE=execute; {rb_fn}"
                    "findmnt() { return 1; }; "
                    "is_swap_active() { return 0; }; "
                    "lsblk() { echo 'TYPE=\"part\" FSTYPE=\"swap\" MOUNTPOINTS=\"[SWAP]\"'; }; "
                    "blkid() { echo 'swap'; return 0; }; "
                    "verify_partition_unmounted_no_holders /dev/nvme9n1p2 0",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_step3_rej.returncode, 0, "Step 3 (allow_active_swap=0) must reject [SWAP]")

            p_step3_ok = subprocess.run(
                [
                    "bash", "-c",
                    f"MODE=execute; {rb_fn}"
                    "findmnt() { return 1; }; "
                    "is_swap_active() { return 1; }; "
                    "lsblk() { echo 'TYPE=\"part\" FSTYPE=\"swap\" MOUNTPOINTS=\"\"'; }; "
                    "blkid() { echo 'swap'; return 0; }; "
                    "verify_partition_unmounted_no_holders /dev/nvme9n1p2 0",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(p_step3_ok.returncode, 0, f"Step 3 post-swapoff clean swap must pass: {p_step3_ok.stderr}")

        # 4) Fable Minor 5: main() sets hard_error_count == 1 and returns exit 1 on post-reclaim *_probe_error!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = root / "proc"
            proc.mkdir()
            meminfo, psi_host, lock = root / "meminfo", root / "psi_host", root / "reclaim.lock"
            _write_meminfo_atomic(meminfo, 20 * cr.GIB)
            psi_host.write_text("some avg10=0.05 avg60=0.02 avg300=0.01 total=10\n")
            s_err = root / "tmux-spawn-probeexit.scope"
            _populate_scope(s_err, mem_bytes=160 * cr.MIB, anon_bytes=160 * cr.MIB)
            sc = _make_scope(s_err.name, anon_mib=160, mem_mib=160, path=s_err)
            orig_w = cr._write_reclaim_nofollow
            orig_exec = cr.execute_reclaim_plan

            def _unlink_after_write(p: Path, data: bytes) -> None:
                orig_w(p, data)
                (p / "memory.current").unlink()

            def _exec_isolated(plan: list[cr.ReclaimPlanItem], **kw: object) -> list[cr.ReclaimResult]:
                kw["meminfo_path"] = meminfo
                kw["psi_path"] = psi_host
                kw["proc_root"] = proc
                return orig_exec(plan, **kw)  # type: ignore[arg-type]

            buf = io.StringIO()
            with (
                mock.patch.object(cr, "read_mem_snapshot", return_value=_snap(20.0)),
                mock.patch.object(cr, "read_self_cgroup_path", return_value="/user.slice/tmux-spawn-self.scope"),
                mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc]),
                mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_unlink_after_write),
                mock.patch.object(cr, "execute_reclaim_plan", side_effect=_exec_isolated),
                mock.patch("sys.stdout", buf),
            ):
                rc = cr.main(["--apply", "--json", "--sample-sec", "0.01", "--lock-file", str(lock)])
            self.assertEqual(rc, 1)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["hard_error_count"], 1)
            self.assertEqual(out["results"][0]["status"], "reclaimed_probe_error")

    def test_ce9_multiprocessing_barrier_flock_prevents_double_reclaim(self) -> None:
        """Real 2-process Barrier race proving CE-9 flock prevents 2x swap-floor breach."""
        ctx = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = root / "proc"
            proc.mkdir()
            s1 = root / "tmux-spawn-race-1.scope"
            s2 = root / "tmux-spawn-race-2.scope"
            _populate_scope(s1, mem_bytes=2100 * cr.MIB)
            _populate_scope(s2, mem_bytes=2100 * cr.MIB)
            meminfo = root / "meminfo"
            init_swap_free = int(4.5 * cr.GIB)  # 1.5 GiB headroom above 3.0 GiB floor
            _write_meminfo_atomic(meminfo, init_swap_free)
            psi = root / "psi"
            psi.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            lock = root / "durable.lock"

            barrier = ctx.Barrier(2)
            shared_sf = ctx.Value("q", init_swap_free)
            shared_rec = ctx.Value("q", 0)
            out_q = ctx.Queue()

            p1 = ctx.Process(
                target=_dual_reclaim_worker,
                args=(1, str(s1), str(meminfo), str(psi), str(proc), str(lock), int(1.5 * cr.GIB), barrier, shared_sf, shared_rec, out_q),
            )
            p2 = ctx.Process(
                target=_dual_reclaim_worker,
                args=(2, str(s2), str(meminfo), str(psi), str(proc), str(lock), int(1.5 * cr.GIB), barrier, shared_sf, shared_rec, out_q),
            )
            p1.start()
            p2.start()
            p1.join(timeout=15.0)
            p2.join(timeout=15.0)
            self.assertEqual(p1.exitcode, 0, "worker 1 failed or hung")
            self.assertEqual(p2.exitcode, 0, "worker 2 failed or hung")

            outcomes = [out_q.get(timeout=2.0), out_q.get(timeout=2.0)]
            modes = sorted(o[1] for o in outcomes)
            self.assertEqual(modes, ["locked", "ok"], f"expected 1 ok + 1 locked under Barrier contention, got {outcomes}")
            self.assertEqual(shared_rec.value, int(1.5 * cr.GIB), "total reclaimed must NEVER exceed 1.5 GiB headroom")
            self.assertEqual(shared_sf.value, int(3.0 * cr.GIB), "SwapFree must NEVER dip below 3.0 GiB floor")
            self.assertTrue(lock.exists(), "lockfile must remain durable (never unlinked)")

            # Durable lockfile must be cleanly re-acquirable after holder exits.
            _write_meminfo_atomic(meminfo, 10 * cr.GIB)
            sc_after = _make_scope(s2.name, anon_mib=2048, mem_mib=2100, path=s2)
            res_after = cr.execute_reclaim_plan(
                [cr.ReclaimPlanItem(sc_after, 64 * cr.MIB)],
                meminfo_path=meminfo, psi_path=psi, proc_root=proc, lock_path=lock,
            )
            self.assertEqual(res_after[0].status, "reclaimed")

    def test_cli_dry_run_and_mutually_exclusive_apply_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            buf = io.StringIO()
            with (
                mock.patch.object(cr, "read_mem_snapshot", return_value=_snap(10.0)),
                mock.patch.object(cr, "read_self_cgroup_path", return_value="/user.slice/tmux-spawn-self.scope"),
                mock.patch.object(cr, "discover_tmux_scopes", return_value=[_make_scope("tmux-spawn-1.scope", anon_mib=300, path=root / "s1")]),
                mock.patch("sys.stdout", buf),
            ):
                rc = cr.main(["--dry-run", "--json", "--sample-sec", "0.1"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["mode"], "dry_run")
            self.assertEqual(data["scopes_planned"], 1)
            self.assertEqual(data["actual_ram_freed_mib"], 0.0)
            self.assertFalse(data["locked"])

        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                cr.main(["--dry-run", "--apply"])
            self.assertEqual(cm.exception.code, 2)
        with self.assertRaises(ValueError):
            cr.main(["--dry-run", "--chunk-mib", "128"])

    # --- Seeded property-based pure planner oracle (zero pip deps) ---

    def test_seeded_planner_property_oracle(self) -> None:
        """300 deterministic randomized cases checked against an independent planner oracle."""
        rng = random.Random(20261206)
        benign_comms = ("agy", "zsh", "bash", "claude", "node")
        prot_comms = ("julia", "nvfoliod", "python3.12", "python3.13", "mpirun", "g++")

        def _oracle_protected(comms: tuple[str, ...]) -> bool:
            for c in comms:
                if c in cr.DEFAULT_PROTECTED_COMMS or c.startswith("python3."):
                    return True
            return False

        total_planned_items = 0
        saw_tail_drop = False
        saw_psi_reject = False
        saw_py312_reject = False

        for trial in range(300):
            idle_cpu = rng.choice([0.25, 0.5, 1.0, 2.0])
            min_anon_mib = rng.choice([0.0, 64.0, 128.0])
            keep_warm_mib = rng.choice([0.0, 32.0, 96.0])
            max_reclaim_gib = rng.choice([0.0, 0.5, 1.0, 2.5, 4.0])
            min_swap_gib = rng.choice([0.0, 1.0, 3.0])
            max_psi = rng.choice([0.5, 1.0, 2.0])
            # Mix zero/boundary headroom with multi-scope headroom so >400 plan items & tail drops execute.
            min_swap_b = int(min_swap_gib * cr.GIB)
            swap_free_bytes = rng.choice([
                0,
                min_swap_b + cr.PAGE_SIZE,
                min_swap_b + 16 * cr.MIB - cr.PAGE_SIZE,
                min_swap_b + 320 * cr.MIB + cr.PAGE_SIZE,
                min_swap_b + rng.randint(128 * cr.MIB, 4 * cr.GIB),
                min_swap_b + rng.randint(512 * cr.MIB, 6 * cr.GIB),
                min_swap_b + rng.randint(1 * cr.GIB, 6 * cr.GIB),
            ])
            snap = cr.MemSnapshot(122 * cr.GIB, 24 * cr.GIB, 64 * cr.GIB, swap_free_bytes, 0.1)

            scopes: list[cr.ScopeInfo] = []
            for idx in range(rng.randint(2, 12)):
                anon_b = rng.choice([64 * cr.MIB, 200 * cr.MIB, 416 * cr.MIB, rng.randint(128 * cr.MIB, 800 * cr.MIB)])
                mem_b = max(0, anon_b + rng.randint(-32 * cr.MIB, 96 * cr.MIB))
                cpu = rng.choice([0.0, 0.05, 0.1, 0.2, 1.5, 5.0]) if rng.random() < 0.35 else 0.05
                psi = rng.choice([0.0, 0.2, 0.99, 1.0, 3.0, math.inf]) if rng.random() < 0.35 else 0.05
                if rng.random() < 0.30:
                    comms = (rng.choice(benign_comms), rng.choice(prot_comms))
                else:
                    comms = tuple(rng.sample(benign_comms, k=rng.randint(1, 2)))
                is_self = rng.random() < 0.10
                scopes.append(
                    cr.ScopeInfo(f"tmux-spawn-{trial}-{idx}.scope", Path(f"/fake/{idx}"), mem_b, anon_b, 0, cpu, comms, is_self, psi)
                )

            plan, headroom = cr.build_reclaim_plan(
                scopes, snap,
                idle_cpu_pct=idle_cpu, min_anon_mib=min_anon_mib, keep_warm_mib=keep_warm_mib,
                max_reclaim_gib=max_reclaim_gib, min_swap_free_gib=min_swap_gib, max_psi_avg10=max_psi,
            )

            # Independent oracle verification of P1..P4.
            expected_headroom = max(0, swap_free_bytes - int(min_swap_gib * cr.GIB))
            self.assertEqual(headroom, expected_headroom)
            budget = min(int(max_reclaim_gib * cr.GIB), expected_headroom)
            self.assertLessEqual(sum(it.request_bytes for it in plan), budget)

            keep_warm_b = int(keep_warm_mib * cr.MIB)
            min_anon_b = int(min_anon_mib * cr.MIB)
            prev_anon = math.inf
            for it in plan:
                total_planned_items += 1
                sc = it.scope
                self.assertGreaterEqual(it.request_bytes, 16 * cr.MIB, "CE-10.5 violated: sub-16 MiB plan item")
                self.assertEqual(it.request_bytes % cr.PAGE_SIZE, 0)
                self.assertGreaterEqual(sc.mem_current_bytes - it.request_bytes, keep_warm_b)
                self.assertGreaterEqual(sc.anon_bytes - it.request_bytes, keep_warm_b)
                self.assertFalse(sc.is_self)
                self.assertTrue(math.isfinite(sc.cpu_pct) and 0.0 <= sc.cpu_pct <= idle_cpu)
                self.assertTrue(math.isfinite(sc.psi_some_avg10) and 0.0 <= sc.psi_some_avg10 < max_psi)
                self.assertFalse(_oracle_protected(sc.comms))
                self.assertGreaterEqual(sc.anon_bytes, min_anon_b)
                self.assertLessEqual(sc.anon_bytes, prev_anon)
                prev_anon = sc.anon_bytes

            # Track non-vacuity of key branches.
            planned_names = {it.scope.name for it in plan}
            rem_left = budget - sum(it.request_bytes for it in plan)
            for sc in scopes:
                if sc.name in planned_names:
                    continue
                if "python3.12" in sc.comms:
                    saw_py312_reject = True
                if math.isfinite(sc.psi_some_avg10) and sc.psi_some_avg10 >= max_psi:
                    saw_psi_reject = True
                if (
                    not sc.is_self
                    and math.isfinite(sc.cpu_pct) and 0.0 <= sc.cpu_pct <= idle_cpu
                    and math.isfinite(sc.psi_some_avg10) and 0.0 <= sc.psi_some_avg10 < max_psi
                    and not _oracle_protected(sc.comms)
                    and sc.anon_bytes >= min_anon_b
                    and min(sc.anon_bytes, sc.mem_current_bytes) - keep_warm_b >= 16 * cr.MIB
                    and 0 < rem_left < 16 * cr.MIB
                ):
                    saw_tail_drop = True

        self.assertGreater(total_planned_items, 100, "fuzzer must exercise non-trivial plans")
        self.assertTrue(saw_tail_drop, "fuzzer must exercise sub-16 MiB tail drops")
        self.assertTrue(saw_psi_reject, "fuzzer must exercise PSI cap exclusions")
        self.assertTrue(saw_py312_reject, "fuzzer must exercise python3.12 exclusions")

    # --- Seeded stateful execution state-machine fuzzer over real temp cgroupfs ---

    def test_seeded_stateful_execution_fuzzer(self) -> None:
        """40 deterministic stateful episodes interleaving hostile mutations between every chunk."""
        rng = random.Random(20261207)
        events_hit: set[str] = set()
        total_chunks_written = 0

        for ep in range(40):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                app = root / "app.slice"
                proc = root / "proc"
                app.mkdir()
                proc.mkdir()
                canary = root / "CANARY.txt"
                canary.write_text("CANARY_UNTOUCHED")
                meminfo = root / "meminfo"
                psi_path = root / "psi"
                psi_path.write_text("some avg10=0.05 avg60=0.02 avg300=0.01 total=10\n")
                lock = root / "reclaim.lock"

                # Populate /proc entries for benign + protected comms.
                pid_map = {201: "zsh", 202: "agy", 203: "julia", 204: "python3.12", 205: "nvfoliod"}
                for pid, comm in pid_map.items():
                    (proc / str(pid)).mkdir()
                    (proc / str(pid) / "comm").write_text(f"{comm}\n")

                min_swap_gib = 3.0
                min_swap_b = int(min_swap_gib * cr.GIB)
                keep_warm_mib = 96.0
                keep_warm_b = int(keep_warm_mib * cr.MIB)
                chunk_mib = rng.choice([16.0, 32.0, 64.0])
                chunk_b = int(chunk_mib * cr.MIB)
                max_psi = 1.0

                state = {
                    "swap_free": min_swap_b + rng.randint(128 * cr.MIB, 1200 * cr.MIB),
                    "meminfo_corrupt": False,
                    "scopes": {},
                }
                _write_meminfo_atomic(meminfo, state["swap_free"])

                plan: list[cr.ReclaimPlanItem] = []
                n_scopes = rng.randint(2, 4)
                for i in range(n_scopes):
                    name = f"tmux-spawn-ep{ep}-{i}.scope"
                    sd = app / name
                    mem_b = rng.randint(240, 520) * cr.MIB
                    _populate_scope(sd, mem_bytes=mem_b, anon_bytes=mem_b - 16 * cr.MIB, pids=(201, 202), cpu_usec=1000)
                    st_rec = {
                        "path": sd, "mem": mem_b, "psi": 0.0, "psi_bad": False,
                        "protected": False, "cpu_spiked": False, "symlinked": False,
                    }
                    state["scopes"][name] = st_rec
                    sc = _make_scope(
                        name, anon_mib=(mem_b // cr.MIB) - 16, mem_mib=mem_b // cr.MIB,
                        comms=("agy", "zsh"), path=sd, cpu_usage_usec=1000, cpu_sample_mono=time.monotonic(),
                    )
                    plan.append(cr.ReclaimPlanItem(sc, rng.randint(96, 320) * cr.MIB))

                # Optional ABA pre-execution cycle on swap_free (drop below floor -> rebound above floor).
                if ep % 4 == 0:
                    orig_sf = state["swap_free"]
                    _write_meminfo_atomic(meminfo, min_swap_b - 64 * cr.MIB)
                    _write_meminfo_atomic(meminfo, orig_sf)
                    events_hit.add("aba_swap_rebound")

                # Optional parent-symlink poisoning on one scope before execution.
                if ep % 5 == 0:
                    sym_parent = root / "evil_parent"
                    os.symlink(app, sym_parent)
                    victim_item = plan[-1]
                    bad_sc = dataclasses_replace_path(victim_item.scope, sym_parent / victim_item.scope.name)
                    plan[-1] = cr.ReclaimPlanItem(bad_sc, victim_item.request_bytes)
                    state["scopes"][bad_sc.name]["symlinked"] = True
                    events_hit.add("parent_symlink")

                orig_write = cr._write_reclaim_nofollow

                def _oracle_and_mutate_write(scope_dir: Path, payload: bytes) -> None:
                    nonlocal total_chunks_written
                    chunk = int(payload.decode("ascii").strip())
                    sc_state = state["scopes"][scope_dir.name]

                    # Independent Oracle Invariants MUST hold at the instant of EVERY write!
                    self.assertGreater(chunk, 0)
                    self.assertLessEqual(chunk, chunk_b, f"chunk {chunk} exceeded {chunk_b}")
                    self.assertEqual(chunk % cr.PAGE_SIZE, 0)
                    self.assertFalse(state["meminfo_corrupt"], "wrote while meminfo corrupt!")
                    self.assertFalse(sc_state["symlinked"], "wrote through poisoned symlink!")
                    self.assertFalse(sc_state["protected"], "wrote to scope with protected comm!")
                    self.assertFalse(sc_state["cpu_spiked"], "wrote to CPU-active scope!")
                    self.assertFalse(sc_state["psi_bad"], "wrote to scope with malformed PSI!")
                    self.assertLess(sc_state["psi"], max_psi, "wrote to scope >= PSI cap!")
                    self.assertGreaterEqual(state["swap_free"] - chunk, min_swap_b, "SwapFree floor breached!")
                    self.assertGreaterEqual(sc_state["mem"] - chunk, keep_warm_b, "Warm RAM floor breached!")

                    # Execute real O_NOFOLLOW write (verifying leaf/parent symlink defense on real path).
                    orig_write(scope_dir, payload)
                    total_chunks_written += 1

                    # Apply simulated kernel reclaim effect.
                    state["swap_free"] -= chunk
                    sc_state["mem"] -= chunk
                    _write_meminfo_atomic(meminfo, state["swap_free"])
                    (scope_dir / "memory.current").write_text(f"{sc_state['mem']}\n")

                    # Interleave a hostile state-machine action BEFORE the next chunk!
                    action = rng.choice([
                        "none", "shrink_swap", "aba_mem", "spawn_nested_protected",
                        "spike_cpu", "spike_psi", "malformed_psi", "leaf_symlink",
                        "corrupt_meminfo", "eagain",
                    ])
                    if action == "shrink_swap":
                        state["swap_free"] = max(0, min_swap_b - rng.randint(0, 64 * cr.MIB))
                        _write_meminfo_atomic(meminfo, state["swap_free"])
                        events_hit.add("shrink_swap")
                    elif action == "aba_mem":
                        # Shrink below warm floor on this scope (or drop+rebound to low headroom).
                        sc_state["mem"] = keep_warm_b - 8 * cr.MIB
                        (scope_dir / "memory.current").write_text(f"{sc_state['mem']}\n")
                        events_hit.add("aba_mem")
                    elif action == "spawn_nested_protected":
                        sub = scope_dir / "child" / "nested"
                        sub.mkdir(parents=True, exist_ok=True)
                        prot_pid = rng.choice([203, 204, 205])
                        (sub / "cgroup.procs").write_text(f"{prot_pid}\n")
                        sc_state["protected"] = True
                        events_hit.add("spawn_nested_protected")
                    elif action == "spike_cpu":
                        (scope_dir / "cpu.stat").write_text("usage_usec 5000000\n")
                        sc_state["cpu_spiked"] = True
                        events_hit.add("spike_cpu")
                    elif action == "spike_psi":
                        sc_state["psi"] = 1.75
                        (scope_dir / "memory.pressure").write_text("some avg10=1.75 avg60=0.50 total=99\n")
                        events_hit.add("spike_psi")
                    elif action == "malformed_psi":
                        sc_state["psi_bad"] = True
                        (scope_dir / "memory.pressure").write_text("some avg10=not_a_float total=1\n")
                        events_hit.add("malformed_psi")
                    elif action == "leaf_symlink":
                        (scope_dir / "memory.reclaim").unlink()
                        os.symlink(canary, scope_dir / "memory.reclaim")
                        sc_state["symlinked"] = True
                        events_hit.add("leaf_symlink")
                    elif action == "corrupt_meminfo":
                        meminfo.write_text("MemTotal: 1000 kB\nMemAvailable: 500 kB\nSwapTotal: 500 kB\nSwapFree: -42 kB\n")
                        state["meminfo_corrupt"] = True
                        events_hit.add("corrupt_meminfo")
                    elif action == "eagain":
                        events_hit.add("eagain")
                        raise OSError(errno.EAGAIN, "simulated kernel EAGAIN")

                with mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_oracle_and_mutate_write):
                    results = cr.execute_reclaim_plan(
                        plan,
                        min_swap_free_gib=min_swap_gib,
                        keep_warm_mib=keep_warm_mib,
                        chunk_mib=chunk_mib,
                        max_psi_avg10=max_psi,
                        meminfo_path=meminfo,
                        psi_path=psi_path,
                        proc_root=proc,
                        lock_path=lock,
                    )

                self.assertEqual(len(results), len(plan))
                self.assertEqual(canary.read_text(), "CANARY_UNTOUCHED", "canary overwritten via symlink!")

        self.assertGreater(total_chunks_written, 40, "stateful fuzzer must execute real multi-chunk writes")
        required_events = {
            "aba_swap_rebound", "parent_symlink", "shrink_swap", "aba_mem",
            "spawn_nested_protected", "spike_cpu", "spike_psi", "malformed_psi",
            "leaf_symlink", "corrupt_meminfo", "eagain",
        }
        self.assertEqual(required_events - events_hit, set(), f"unexercised hostile events: {required_events - events_hit}")

    # --- Phase 1.5 (C2, M19a-d) targeted regressions ---

    def test_p15_cold_reclaim_task_comm_len_15_and_globs(self) -> None:
        """M19d (BUG-ops-5): >15-byte --protect entries truncate to Linux TASK_COMM_LEN-1 (15 bytes) and globs match."""
        # Non-glob entries > 15 bytes truncate cleanly to match kernel /proc/<pid>/comm.
        prot = cr.resolve_protected_comms(["my_compute_binary,bench_memtier_v2", "sim_?", "worker_[0-9]", "very_long_compute_worker_*"])
        self.assertIn("my_compute_bina", prot)
        self.assertIn("bench_memtier_v", prot)
        self.assertIn("sim_?", prot)
        self.assertIn("worker_[0-9]", prot)
        self.assertIn("very_long_compu", prot)

        # Multi-byte UTF-8 truncation at 15-byte boundary matches _read_nofollow(errors="replace").
        utf8_name = "αβγδεζηθ"  # 16 UTF-8 bytes
        expected_kernel_comm = utf8_name.encode("utf-8")[:15].decode("utf-8", errors="replace")
        prot_utf8 = cr.resolve_protected_comms([utf8_name])
        self.assertIn(expected_kernel_comm, prot_utf8)
        self.assertTrue(cr._is_protected(expected_kernel_comm, prot_utf8))

        # Build plan with 15-byte truncated comms + globs + non-matching sibling.
        scopes = [
            _make_scope("tmux-spawn-mcb.scope", anon_mib=400, comms=("my_compute_bina",)),
            _make_scope("tmux-spawn-bmv2.scope", anon_mib=400, comms=("bench_memtier_v",)),
            _make_scope("tmux-spawn-simq.scope", anon_mib=400, comms=("sim_7",)),
            _make_scope("tmux-spawn-wcls.scope", anon_mib=400, comms=("worker_3",)),
            _make_scope("tmux-spawn-longg.scope", anon_mib=400, comms=("very_long_compu",)),
            _make_scope("tmux-spawn-cold.scope", anon_mib=400, comms=("sim_12", "worker_x", "zsh")),
        ]
        plan, _ = cr.build_reclaim_plan(scopes, _snap(20.0), protected_comms=prot)
        self.assertEqual([it.scope.name for it in plan], ["tmux-spawn-cold.scope"])

        # Direct API callers passing raw >15-byte names without resolve_protected_comms also get protection.
        plan_direct, _ = cr.build_reclaim_plan(
            [_make_scope("tmux-spawn-mcb.scope", anon_mib=400, comms=("my_compute_bina",))],
            _snap(20.0),
            protected_comms={"my_compute_binary"},
        )
        self.assertEqual(plan_direct, [])

        # Short exact name does NOT falsely prefix-match a longer unrelated comm.
        self.assertFalse(cr._is_protected("short_other", frozenset({"short"})))

    def test_p15_discover_non_enoent_errors_not_swallowed_with_valid_sibling(self) -> None:
        """M19d (BUG-arch-5a): ELOOP/ENOTDIR/EACCES on a sibling scope raises DiscoveryError even when another scope succeeds."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = root / "proc"
            proc.mkdir()

            # 1) Pass-1 symlinked scope alongside a healthy sibling -> DiscoveryError(ELOOP).
            app_sym = root / "app_sym.slice"
            app_sym.mkdir()
            _populate_scope(app_sym / "tmux-spawn-good.scope", mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            decoy_dir = root / "decoy_scope"
            _populate_scope(decoy_dir, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            os.symlink(decoy_dir, app_sym / "tmux-spawn-evil.scope")
            with self.assertRaises(cr.DiscoveryError) as cm_eloop:
                cr.discover_tmux_scopes(app_sym, sample_sec=0.01, proc_root=proc)
            self.assertEqual(cm_eloop.exception.errno, errno.ELOOP)

            # 2) Pass-1 regular file named tmux-spawn-*.scope alongside healthy sibling -> DiscoveryError(ENOTDIR).
            app_nd = root / "app_notdir.slice"
            app_nd.mkdir()
            _populate_scope(app_nd / "tmux-spawn-good.scope", mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            (app_nd / "tmux-spawn-notdir.scope").write_text("not a dir\n")
            with self.assertRaises(cr.DiscoveryError) as cm_nd:
                cr.discover_tmux_scopes(app_nd, sample_sec=0.01, proc_root=proc)
            self.assertEqual(cm_nd.exception.errno, errno.ENOTDIR)

            # 3) Pass-1 unreadable scope (chmod 000, non-root) alongside healthy sibling -> DiscoveryError(EACCES).
            if os.geteuid() != 0:
                app_acc = root / "app_eacces.slice"
                app_acc.mkdir()
                _populate_scope(app_acc / "tmux-spawn-good.scope", mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
                s_lock = app_acc / "tmux-spawn-locked.scope"
                _populate_scope(s_lock, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
                os.chmod(s_lock, 0o000)
                try:
                    with self.assertRaises(cr.DiscoveryError) as cm_acc:
                        cr.discover_tmux_scopes(app_acc, sample_sec=0.01, proc_root=proc)
                    self.assertEqual(cm_acc.exception.errno, errno.EACCES)
                finally:
                    os.chmod(s_lock, 0o700)

            # 4) Pass-2 symlinked memory.current inside a real scope dir alongside healthy sibling -> DiscoveryError(ELOOP).
            app_p2 = root / "app_p2sym.slice"
            app_p2.mkdir()
            _populate_scope(app_p2 / "tmux-spawn-good.scope", mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            s_p2 = app_p2 / "tmux-spawn-p2sym.scope"
            _populate_scope(s_p2, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            decoy_f = root / "decoy_mem"
            decoy_f.write_text(f"{400 * cr.MIB}\n")
            (s_p2 / "memory.current").unlink()
            os.symlink(decoy_f, s_p2 / "memory.current")
            with self.assertRaises(cr.DiscoveryError) as cm_p2:
                cr.discover_tmux_scopes(app_p2, sample_sec=0.01, proc_root=proc)
            self.assertEqual(cm_p2.exception.errno, errno.ELOOP)

            # 5) Transient ENOENT (missing cpu.stat) alongside healthy sibling STILL skips cleanly.
            app_enoent = root / "app_enoent.slice"
            app_enoent.mkdir()
            _populate_scope(app_enoent / "tmux-spawn-good.scope", mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            s_gone = app_enoent / "tmux-spawn-closing.scope"
            _populate_scope(s_gone, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB)
            (s_gone / "cpu.stat").unlink()
            found = cr.discover_tmux_scopes(app_enoent, sample_sec=0.01, proc_root=proc)
            self.assertEqual([s.name for s in found], ["tmux-spawn-good.scope"])

    def test_p15_missing_psi_apply_warning_and_json_error_envelope(self) -> None:
        """M19d (BUG-arch-5b & BUG-ops-6): --apply warns on stderr when PSI is missing; --json wraps ValueError/OSError."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Missing host PSI under --apply (both plain and --json): fail-closed plan==[] + stderr warning, clean JSON stdout.
            sc_ok = _make_scope("tmux-spawn-1.scope", anon_mib=400, path=root / "s1", psi_some_avg10=0.0)
            for extra in ([], ["--json"]):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with (
                    mock.patch.object(cr, "read_mem_snapshot", return_value=_snap(20.0, psi=math.inf)),
                    mock.patch.object(cr, "read_self_cgroup_path", return_value="/other"),
                    mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc_ok]),
                    mock.patch("sys.stdout", out_buf),
                    mock.patch("sys.stderr", err_buf),
                ):
                    rc = cr.main(["--apply", "--sample-sec", "0.01", *extra])
                self.assertEqual(rc, 0)
                self.assertIn("host memory PSI is unavailable", err_buf.getvalue())
                self.assertIn("--allow-no-psi", err_buf.getvalue())
                if "--json" in extra:
                    payload = json.loads(out_buf.getvalue())
                    self.assertEqual(payload["scopes_planned"], 0)
                    self.assertIsNone(payload["before"]["psi_some_avg10"])

            # 2) Valid host PSI but scope missing memory.pressure under --apply: fail-closed + stderr warning.
            sc_nopsi = _make_scope("tmux-spawn-nopsi.scope", anon_mib=400, path=root / "s2", psi_some_avg10=math.inf)
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(cr, "read_mem_snapshot", return_value=_snap(20.0, psi=0.0)),
                mock.patch.object(cr, "read_self_cgroup_path", return_value="/other"),
                mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc_nopsi]),
                mock.patch("sys.stdout", out_buf),
                mock.patch("sys.stderr", err_buf),
            ):
                rc = cr.main(["--apply", "--json", "--sample-sec", "0.01"])
            self.assertEqual(rc, 0)
            self.assertIn("memory PSI unavailable for 1/1 scope(s)", err_buf.getvalue())
            self.assertEqual(json.loads(out_buf.getvalue())["scopes_planned"], 0)

            # 3) --json ValueError envelope (zero tracebacks, rc=2, valid JSON error object).
            for bad_args in (
                ["--dry-run", "--json", "--max-psi-avg10", "nan"],
                ["--dry-run", "--json", "--min-swap-free-gib", "-1"],
                ["--dry-run", "--json", "--max-reclaim-gib", "inf"],
                ["--dry-run", "--json", "--chunk-mib", "128"],
                ["--dry-run", "--json", "--chunk-mib", "0.0001"],
            ):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
                    rc = cr.main(bad_args)
                self.assertEqual(rc, 2, f"expected exit 2 for {bad_args}")
                data = json.loads(out_buf.getvalue())
                self.assertEqual(data["mode"], "dry_run")
                self.assertEqual(data["error_type"], "ValueError")
                self.assertTrue(data["error"])
                self.assertNotIn("Traceback", err_buf.getvalue())

            # 4) --apply --json with symlinked or missing-parent --lock-file -> structured JSON OSError envelope, rc=2.
            target = root / "real.lock"
            target.write_text("")
            sym_lock = root / "sym.lock"
            os.symlink(target, sym_lock)
            for lock_arg, want_errno in ((sym_lock, errno.ELOOP), (root / "no_such_dir" / "x.lock", errno.ENOENT)):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with (
                    mock.patch.object(cr, "read_mem_snapshot", return_value=_snap(20.0)),
                    mock.patch.object(cr, "read_self_cgroup_path", return_value="/other"),
                    mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc_ok]),
                    mock.patch("sys.stdout", out_buf),
                    mock.patch("sys.stderr", err_buf),
                ):
                    rc = cr.main(["--apply", "--json", "--sample-sec", "0.01", "--lock-file", str(lock_arg)])
                self.assertEqual(rc, 2)
                data = json.loads(out_buf.getvalue())
                self.assertEqual(data["mode"], "apply")
                self.assertEqual(data["errno"], want_errno)
                self.assertTrue(data["error"])
                self.assertNotIn("Traceback", err_buf.getvalue())

    def _make_fake_root_swap_env(
        self,
        root: Path,
        *,
        partuuid: str = "ac8fa156-56b1-403c-9679-e14c02f2fac7",
        root_free_gib: int = 110,
        has_99_zram: bool = True,
        has_zram_conf: bool = True,
        has_zram0_sysfs: bool = True,
        has_zram0_backing_dev: bool = True,
        has_mthp_64k: bool = True,
        orig_swapfile_gib: int = 32,
        orig_swapfile_unit: bool = True,
        zram0_used_gib: int = 20,
        swapfile_used_gib: int = 28,
        orig_zswap_comp: str = "lzo",
        orig_zswap_zpool: str = "zsmalloc",
    ) -> dict[str, object]:
        """Build an isolated fake-root --execute sandbox for swap migration scripts (zero host mutations)."""
        ops_dir = Path(__file__).resolve().parent / "ops" / "swap-migration"
        fs = root / "fs"
        bin_dir = root / "bin"
        st_dir = root / "state"
        for d in (
            bin_dir, st_dir,
            fs / "etc/systemd/system", fs / "etc/sysctl.d", fs / "etc/modules-load.d",
            fs / "etc/tmpfiles.d", fs / "etc/default", fs / "var/backups",
            fs / "proc/pressure", fs / "sys/class/block/nvme9n1p2/holders",
            fs / "sys/module/zswap/parameters", fs / "sys/kernel/mm/transparent_hugepage",
            fs / "dev/disk/by-partuuid",
        ):
            d.mkdir(parents=True, exist_ok=True)

        nvme_dev = fs / "dev/nvme9n1p2"
        nvme_dev.write_text("RAW_PART")
        os.symlink(nvme_dev, fs / f"dev/disk/by-partuuid/{partuuid.lower()}")
        (fs / "sys/class/block/nvme9n1p2/size").write_text(f"{64 * 1024 * 1024 * 2}\n")

        def _skey(p: Path | str) -> str:
            return re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.normpath(str(p)))

        (st_dir / "base_free_kib").write_text(f"{(root_free_gib + orig_swapfile_gib) * 1048576}\n")
        (st_dir / "part_fstype").write_text("")
        (st_dir / "fail_on").write_text("")
        (fs / "proc/meminfo").write_text(f"MemAvailable: {16 * 1048576} kB\n")
        (fs / "proc/pressure/memory").write_text("some avg10=0.50 avg60=0.20 avg300=0.10 total=100\n")
        (fs / "proc/crypto").write_text("name         : zstd\n")
        (fs / "sys/kernel/mm/transparent_hugepage/defrag").write_text("always defer [never]\n")
        if has_mthp_64k:
            mthp = fs / "sys/kernel/mm/transparent_hugepage/hugepages-64kB"
            mthp.mkdir(parents=True, exist_ok=True)
            (mthp / "enabled").write_text("always inherit madvise [never]\n")
        (fs / "sys/module/zswap/parameters/enabled").write_text("Y\n")
        (fs / "sys/module/zswap/parameters/compressor").write_text(f"{orig_zswap_comp}\n")
        (fs / "sys/module/zswap/parameters/zpool").write_text(f"{orig_zswap_zpool}\n")
        (fs / "sys/module/zswap/parameters/max_pool_percent").write_text("15\n")
        (fs / "sys/module/zswap/parameters/shrinker_enabled").write_text("N\n")
        if has_zram0_sysfs:
            zdir = fs / "sys/block/zram0"
            zdir.mkdir(parents=True, exist_ok=True)
            (zdir / "disksize").write_text(f"{32 * 1073741824}\n")
            if has_zram0_backing_dev:
                (zdir / "backing_dev").write_text(f"{nvme_dev}\n")
        if has_zram_conf:
            (fs / "etc/systemd/zram-generator.conf").write_text("[zram0]\nzram-size = 32768\n")
        if has_99_zram:
            (fs / "etc/sysctl.d/99-zram.conf").write_text("vm.swappiness = 180\nvm.page-cluster = 0\n")

        swaps_lines = ["Filename\tType\tSize\tUsed\tPriority"]
        if has_zram0_sysfs:
            zdev = fs / "dev/zram0"
            zdev.write_text("ZRAM")
            swaps_lines.append(f"{zdev}\tpartition\t{32 * 1048576}\t{zram0_used_gib * 1048576}\t100")
        sf = fs / "swapfile"
        sf.write_text("SWAPSPACE2")
        os.chmod(sf, 0o600)
        (st_dir / f"size_{_skey(sf)}").write_text(f"{orig_swapfile_gib * 1073741824}\n{sf}\n")
        (st_dir / f"sig_{_skey(sf)}").write_text("swap\n")
        swaps_lines.append(f"{sf}\tfile\t{orig_swapfile_gib * 1048576}\t{swapfile_used_gib * 1048576}\t-2")
        if orig_swapfile_unit:
            (fs / "etc/systemd/system/swapfile.swap").write_text(f"[Unit]\nDescription=Orig\n[Swap]\nWhat={sf}\nPriority=-2\n")
        (fs / "proc/swaps").write_text("\n".join(swaps_lines) + "\n")

        ctl = root / "mock_ctl.py"
        ctl.write_text(
            f'''#!/usr/bin/env python3
import os, pathlib, re, subprocess, sys
FS, ST = pathlib.Path({str(fs)!r}), pathlib.Path({str(st_dir)!r})
NVME, ZRAM = FS / "dev/nvme9n1p2", FS / "dev/zram0"
def key(p: str) -> str: return re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.normpath(p))
def check_fail(tag: str) -> None:
    if (ST / "fail_on").read_text().strip() == tag:
        (ST / "fail_on").write_text("")
        sys.exit(1)
def read_swaps() -> list[list[str]]:
    return [ln.split() for ln in (FS / "proc/swaps").read_text().splitlines()[1:] if ln.strip()]
def write_swaps(rows: list[list[str]]) -> None:
    (FS / "proc/swaps").write_text("\\n".join(["Filename\\tType\\tSize\\tUsed\\tPriority", *("\\t".join(r) for r in rows)]) + "\\n")
def alloc_kib() -> int:
    tot = 0
    for f in ST.glob("size_*"):
        lines = f.read_text().splitlines()
        if len(lines) == 2 and pathlib.Path(lines[1]).exists():
            tot += int(lines[0]) // 1024
    return tot
cmd, args = sys.argv[1], sys.argv[2:]
if cmd == "df":
    avail = max(0, int((ST / "base_free_kib").read_text().strip()) - alloc_kib())
    print("Filesystem 1024-blocks Used Available Capacity Mounted on")
    print(f"/dev/root 999999999 100000 {{avail}} 50% /")
elif cmd == "findmnt":
    sys.exit(1)
elif cmd == "lsblk":
    dev = os.path.realpath(args[-1])
    fst = (ST / "part_fstype").read_text().strip() if dev == str(NVME) else ""
    mnt = "[SWAP]" if any(r[0] == dev for r in read_swaps()) else ""
    print(f'TYPE="part" FSTYPE="{{fst}}" MOUNTPOINTS="{{mnt}}"')
elif cmd == "blkid":
    dev = os.path.realpath(args[-1])
    if dev == str(NVME):
        fst = (ST / "part_fstype").read_text().strip()
    else:
        sig_f = ST / f"sig_{{key(dev)}}"
        fst = sig_f.read_text().strip() if sig_f.exists() else ""
        if fst == "zeros":
            fst = ""
    if fst:
        print(fst)
        sys.exit(0)
    sys.exit(2)
elif cmd == "fallocate":
    gib = int(args[args.index("-l") + 1].rstrip("G"))
    target = args[-1]
    if int((ST / "base_free_kib").read_text().strip()) - alloc_kib() < gib * 1048576:
        sys.stderr.write("fallocate: No space left on device\\n")
        sys.exit(1)
    real_t = os.path.realpath(target)
    p = pathlib.Path(target)
    p.write_text("\\0" * 16)
    os.chmod(p, 0o644)
    (ST / f"size_{{key(real_t)}}").write_text(f"{{gib * 1073741824}}\\n{{real_t}}\\n")
    (ST / f"sig_{{key(real_t)}}").write_text("zeros\\n")
    check_fail("after_fallocate")
elif cmd == "stat":
    target = args[-1]
    if "-c" in args and "%s" in args:
        rt = os.path.realpath(target)
        sf_sz = ST / f"size_{{key(rt)}}"
        if sf_sz.exists():
            print(sf_sz.read_text().splitlines()[0].strip())
            sys.exit(0)
    os.execv("/usr/bin/stat", ["/usr/bin/stat", *args])
elif cmd == "rm":
    for a in args:
        if a.startswith("-"):
            continue
        ra = os.path.realpath(a)
        if any(r[0] == ra for r in read_swaps()):
            (ST / "unlinked_active_swap").write_text(f"{{a}} -> {{ra}}\\n")
        p = pathlib.Path(a)
        if p.is_symlink() or p.exists():
            p.unlink()
elif cmd == "mkswap":
    check_fail("mkswap")
    t = os.path.realpath(args[-1])
    if t == str(NVME):
        (ST / "part_fstype").write_text("swap\\n")
    else:
        pathlib.Path(t).write_text("SWAPSPACE2")
        (ST / f"sig_{{key(t)}}").write_text("swap\\n")
elif cmd == "wipefs":
    if os.path.realpath(args[-1]) == str(NVME):
        (ST / "part_fstype").write_text("")
elif cmd == "swapon":
    if any(a.startswith("--show") for a in args):
        rows = read_swaps()
        if any("NAME,PRIO" in a for a in args):
            for r in rows:
                print(f"{{r[0]}} {{r[4]}}")
        else:
            print("NAME TYPE SIZE USED PRIO")
            for r in rows:
                print(f"{{r[0]}} {{r[1]}} {{int(r[2])*1024}} {{int(r[3])*1024}} {{r[4]}}")
        sys.exit(0)
    prio = args[args.index("--priority") + 1] if "--priority" in args else "10"
    t = os.path.realpath(args[-1])
    if t not in (str(NVME), str(ZRAM)):
        sig_f = ST / f"sig_{{key(t)}}"
        mode = oct(pathlib.Path(t).stat().st_mode & 0o777)
        if not sig_f.exists() or sig_f.read_text().strip() != "swap" or mode != "0o600":
            sys.stderr.write(f"swapon: {{t}}: invalid swap header or permissions ({{mode}})\\n")
            sys.exit(1)
        sz_kib, stype = int((ST / f"size_{{key(t)}}").read_text().splitlines()[0]) // 1024, "file"
    else:
        sz_kib, stype = (64 if t == str(NVME) else 32) * 1048576, "partition"
    rows = [r for r in read_swaps() if r[0] != t] + [[t, stype, str(sz_kib), "0", prio]]
    write_swaps(rows)
elif cmd == "swapoff":
    t = os.path.realpath(args[-1])
    rows = read_swaps()
    vic = next((r for r in rows if r[0] == t), None)
    if vic:
        used = int(vic[3])
        others = [r for r in rows if r[0] != t]
        for r in others:
            mv = min(used, int(r[2]) - int(r[3]))
            r[3], used = str(int(r[3]) + mv), used - mv
        if used > 0:
            sys.stderr.write("swapoff: Cannot allocate memory\\n")
            sys.exit(1)
        write_swaps(others)
elif cmd == "zramctl":
    if "--reset" in args and (FS / "sys/block/zram0").exists():
        (FS / "sys/block/zram0/disksize").write_text("0\\n")
        if (FS / "sys/block/zram0/backing_dev").exists():
            (FS / "sys/block/zram0/backing_dev").write_text("none\\n")
elif cmd == "systemd-escape":
    mapped = ["/" + str(pathlib.Path(a).relative_to(FS)) if a.startswith(str(FS) + "/") else a for a in args]
    os.execv("/usr/bin/systemd-escape", ["/usr/bin/systemd-escape", *mapped])
elif cmd == "systemctl":
    sub, units = args[0], [a for a in args[1:] if not a.startswith("-")]
    if sub in ("cat", "list-unit-files"):
        u = units[-1]
        if (FS / f"etc/systemd/system/{{u}}").exists() or u in ("dev-zram0.swap", "systemd-zram-setup@zram0.service", "earlyoom.service"):
            print(u)
            sys.exit(0)
        sys.exit(1)
    if sub == "is-active":
        sys.exit(1)
    if sub in ("enable", "start"):
        act = (sub == "start") or ("--now" in args)
        for u in units:
            check_fail(f"systemctl_{{u}}")
            uf = FS / f"etc/systemd/system/{{u}}"
            if u.endswith(".swap") and uf.exists():
                txt = uf.read_text()
                m, pm = re.search(r"^What=(.+)$", txt, re.M), re.search(r"^Priority=(.+)$", txt, re.M)
                if m:
                    what = m.group(1).strip()
                    rel = "/" + str(pathlib.Path(what).relative_to(FS)) if what.startswith(str(FS)) else what
                    exp = subprocess.check_output(["/usr/bin/systemd-escape", "--path", "--suffix=swap", rel], text=True).strip()
                    if u != exp:
                        sys.stderr.write(f"systemd: {{u}}: What={{rel}} != {{exp}}\\n")
                        sys.exit(1)
                    if act:
                        subprocess.run([sys.executable, __file__, "swapon", "--priority", (pm.group(1).strip() if pm else "-2"), what], check=True)
            elif u == "systemd-zram-setup@zram0.service" and act:
                zdir = FS / "sys/block/zram0"
                zdir.mkdir(parents=True, exist_ok=True)
                (zdir / "disksize").write_text(f"{{32 * 1073741824}}\\n")
                (zdir / "backing_dev").write_text(f"{{NVME}}\\n")
                (FS / "dev/zram0").write_text("ZRAM")
            elif u == "dev-zram0.swap" and act:
                subprocess.run([sys.executable, __file__, "swapon", "--priority", "100", str(ZRAM)], check=True)
    if sub in ("stop", "disable") and ("--now" in args or sub == "stop"):
        for u in units:
            uf = FS / f"etc/systemd/system/{{u}}"
            if u.endswith(".swap") and uf.exists():
                m = re.search(r"^What=(.+)$", uf.read_text(), re.M)
                if m:
                    subprocess.run([sys.executable, __file__, "swapoff", m.group(1).strip()], check=True)
elif cmd == "sysctl":
    if args[:2] == ["-n", "vm.compaction_proactiveness"]:
        print("0")
elif cmd in ("modinfo", "modprobe", "filefrag"):
    sys.exit(0)
'''
        )
        ctl.chmod(0o755)
        for t in ("df", "findmnt", "lsblk", "blkid", "fallocate", "stat", "rm", "mkswap", "wipefs", "swapon", "swapoff", "zramctl", "systemd-escape", "systemctl", "sysctl", "modinfo", "modprobe", "filefrag"):
            w = bin_dir / t
            if t == "stat":
                w.write_text(f'#!/usr/bin/env bash\nif [[ "${{1:-}}" != "-c" || "${{2:-}}" != "%s" ]]; then exec /usr/bin/stat "$@"; fi\nexec python3 "{ctl}" "stat" "$@"\n')
            else:
                w.write_text(f'#!/usr/bin/env bash\nexec python3 "{ctl}" "{t}" "$@"\n')
            w.chmod(0o755)

        def _rewrite(src: Path) -> Path:
            txt = src.read_text().replace('"$EUID" -ne 0', "0 -ne 0")
            txt = re.sub(
                r"(?<![A-Za-z0-9_./])(/etc/|/sys/|/proc/|/var/|/dev/(?!null\b)|/swapfile(?![A-Za-z0-9_.-]*\.swap))",
                lambda m: str(fs) + m.group(1),
                txt,
            )
            txt = txt.replace(
                '_is_block_dev() {\n    [[ -b "$1" ]]\n}',
                f'_is_block_dev() {{ [[ "$1" == "{nvme_dev}" || "$1" == "{fs}/dev/disk/by-partuuid/"* ]]; }}',
            )
            dst = root / src.name
            dst.write_text(txt)
            dst.chmod(0o755)
            return dst

        _rewrite(ops_dir / "lib_swap_migration.sh")
        apply_sb = _rewrite(ops_dir / "apply_swap_migration.sh")
        rb_sb = _rewrite(ops_dir / "rollback_swap_migration.sh")
        env = os.environ.copy()
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '/usr/bin:/bin')}"
        env["SYS_BLOCK_ROOT"] = str(fs / "sys/class/block")

        def _run(script: Path, *extra: str, fail_on: str = "", uuid: str = partuuid) -> subprocess.CompletedProcess[str]:
            (st_dir / "fail_on").write_text(fail_on)
            return subprocess.run(
                ["bash", str(script), "--partuuid", uuid, *extra],
                capture_output=True, text=True, env=env, cwd=str(root),
            )

        return {"fs": fs, "state": st_dir, "apply_sb": apply_sb, "rb_sb": rb_sb, "run": _run, "partuuid": partuuid}

    def test_p15_swap_migration_c2_m19abc_regressions(self) -> None:
        """C2, BUG-arch-4d, M19a/b/c: leaf-symlink reject, inode match, unit naming, rollback space/retry, optional configs, zswap restore."""
        ops_dir = Path(__file__).resolve().parent / "ops" / "swap-migration"
        apply_sh, rb_sh = ops_dir / "apply_swap_migration.sh", ops_dir / "rollback_swap_migration.sh"

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) C2: Reject leaf symlink (including trailing slash), root '/', and directory --swapfile in BOTH scripts.
            real_sf = root / "real_sf"
            real_sf.write_text("x")
            leaf_sym = root / "leaf_sym"
            os.symlink(real_sf, leaf_sym)
            sf_dir = root / "sf_dir"
            sf_dir.mkdir()
            for script in (apply_sh, rb_sh):
                for bad_sf in (str(leaf_sym), f"{leaf_sym}/", "/", "///", str(sf_dir)):
                    p = subprocess.run(
                        ["bash", str(script), "--partuuid", "11111111-2222-3333-4444-555555555555", "--swapfile", bad_sf, "--dry-run"],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(p.returncode, 2, f"{script.name} must reject --swapfile {bad_sf!r}")

            # 2) C2: is_swap_active / other_swap_free_kib / swap_used_kib match by canonical path AND (st_dev, st_ino) hard-link!
            sf_orig = root / "active_sf"
            sf_orig.write_text("SWAP")
            sf_hardlink = root / "active_sf_hardlink"
            os.link(sf_orig, sf_hardlink)
            swaps_f = root / "swaps_inode"
            swaps_f.write_text(
                "Filename\tType\tSize\tUsed\tPriority\n"
                f"{sf_orig}\tfile\t{32 * 1048576}\t{10 * 1048576}\t10\n"
                f"/dev/other0\tpartition\t{16 * 1048576}\t{2 * 1048576}\t10\n"
            )
            lib_sh = ops_dir / "lib_swap_migration.sh"
            probe = subprocess.run(
                [
                    "bash", "-c",
                    f"source '{lib_sh}'; "
                    f"is_swap_active '{sf_hardlink}' '{swaps_f}' && a=1 || a=0; "
                    f"is_swap_active '{root}//./active_sf' '{swaps_f}' && b=1 || b=0; "
                    f"echo \"$a $b $(other_swap_free_kib '{sf_hardlink}' '{swaps_f}') $(swap_used_kib '{sf_hardlink}' '{swaps_f}')\"",
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(probe.stdout.strip(), f"1 1 {14 * 1048576} {10 * 1048576}")

            # 3) M19a: Pure-bash systemd_escape_swap_unit fallback matches real host systemd-escape across tricky paths.
            for p_in in ("/swapfile", "/var/swapfile", "/mnt/my-disk/swap.file", "/.hidden", "/var/.hidden", "/var/a+b", "/var/swap_1"):
                expected = subprocess.check_output(["systemd-escape", "--path", "--suffix=swap", "--", p_in], text=True).strip()
                fb_out = subprocess.check_output(
                    ["bash", "-c", f"source '{lib_sh}'\ncommand() {{ return 1; }}\nsystemd_escape_swap_unit '{p_in}'"],
                    text=True,
                ).strip()
                self.assertEqual(fb_out, expected, f"pure-bash fallback mismatch for {p_in}")

            # 4) C2 + M19a + BUG-arch-4d: Non-canonical dir alias never unlinks active swap; custom --swapfile /var/swapfile
            #    derives var-swapfile.swap; uppercase --partuuid is lowercased cleanly.
            sb1 = self._make_fake_root_swap_env(root / "sb1", root_free_gib=140, orig_swapfile_unit=False, zram0_used_gib=10, swapfile_used_gib=10)
            fs1 = sb1["fs"]
            alias_dir = fs1 / "mnt_alias"  # type: ignore[operator]
            os.symlink(fs1, alias_dir)  # type: ignore[arg-type]
            upper_uuid = str(sb1["partuuid"]).upper()
            r_alias = sb1["run"](sb1["apply_sb"], "--swapfile", str(alias_dir / "swapfile"), "--execute", uuid=upper_uuid)  # type: ignore[operator]
            self.assertEqual(r_alias.returncode, 0, r_alias.stderr)
            self.assertFalse((sb1["state"] / "unlinked_active_swap").exists(), "C2: active swapfile was unlinked!")  # type: ignore[operator]
            self.assertTrue((fs1 / "etc/systemd/system/swapfile.swap").exists())  # type: ignore[operator]

            sb_custom = self._make_fake_root_swap_env(root / "sb_custom", root_free_gib=140, swapfile_used_gib=0, zram0_used_gib=4)
            fs_c = sb_custom["fs"]
            custom_sf = fs_c / "var/swapfile"  # type: ignore[operator]
            custom_sf.parent.mkdir(parents=True, exist_ok=True)
            r_cust = sb_custom["run"](sb_custom["apply_sb"], "--swapfile", str(custom_sf), "--execute", uuid=upper_uuid)  # type: ignore[operator]
            self.assertEqual(r_cust.returncode, 0, r_cust.stderr)
            self.assertTrue((fs_c / "etc/systemd/system/var-swapfile.swap").exists())  # type: ignore[operator]
            zcfg_txt = (fs_c / "etc/systemd/system/zswap-configure.service").read_text()  # type: ignore[operator]
            self.assertIn("Before=swap.target var-swapfile.swap ", zcfg_txt)
            state_txt = (fs_c / "var/backups/nvfolio-swap/original/state.env").read_text()  # type: ignore[operator]
            self.assertIn("SWAPFILE_UNIT=var-swapfile.swap", state_txt)
            r_cust_rb = sb_custom["run"](sb_custom["rb_sb"], "--swapfile", str(custom_sf), "--execute", uuid=upper_uuid)  # type: ignore[operator]
            self.assertEqual(r_cust_rb.returncode, 0, r_cust_rb.stderr)

            # 5) M19b Case 1 (crash in Stage 4 -> 70 GiB free) AND Case 2 (clean apply -> 78 GiB free) both roll back cleanly!
            sb_c4 = self._make_fake_root_swap_env(root / "sb_c4", root_free_gib=110, zram0_used_gib=20, swapfile_used_gib=28)
            nvme_unit = f"dev-disk-by\\x2dpartuuid-{str(sb_c4['partuuid']).replace('-', chr(92) + 'x2d')}.swap"
            r_c4_ap = sb_c4["run"](sb_c4["apply_sb"], "--execute", fail_on=f"systemctl_{nvme_unit}")  # type: ignore[operator]
            self.assertNotEqual(r_c4_ap.returncode, 0)
            r_c4_rb = sb_c4["run"](sb_c4["rb_sb"], "--execute")  # type: ignore[operator]
            self.assertEqual(r_c4_rb.returncode, 0, f"70 GiB crash-in-Stage-4 rollback failed: {r_c4_rb.stderr}")

            sb_78 = self._make_fake_root_swap_env(root / "sb_78", root_free_gib=110, zram0_used_gib=20, swapfile_used_gib=28)
            self.assertEqual(sb_78["run"](sb_78["apply_sb"], "--execute").returncode, 0)  # type: ignore[operator]
            r_78_rb = sb_78["run"](sb_78["rb_sb"], "--execute")  # type: ignore[operator]
            self.assertEqual(r_78_rb.returncode, 0, f"78 GiB post-apply rollback failed: {r_78_rb.stderr}")

            # 6) M19b Case 3: Crash in rollback Step 4 right after fallocate -l 32G -> retry runs chmod+mkswap and succeeds!
            sb_unfmt = self._make_fake_root_swap_env(root / "sb_unfmt", root_free_gib=140, zram0_used_gib=4, swapfile_used_gib=4)
            self.assertEqual(sb_unfmt["run"](sb_unfmt["apply_sb"], "--execute").returncode, 0)  # type: ignore[operator]
            r_uf1 = sb_unfmt["run"](sb_unfmt["rb_sb"], "--execute", fail_on="after_fallocate")  # type: ignore[operator]
            self.assertNotEqual(r_uf1.returncode, 0)
            r_uf2 = sb_unfmt["run"](sb_unfmt["rb_sb"], "--execute")  # type: ignore[operator]
            self.assertEqual(r_uf2.returncode, 0, f"unformatted 32 GiB retry failed: {r_uf2.stderr}")
            self.assertIn("running mkswap", r_uf2.stdout)

            # 7) M19c: Missing optional configs & sysfs, full zswap param restore (lzo/zsmalloc/15/N), relative --backup-root.
            sb_opt = self._make_fake_root_swap_env(
                root / "sb_opt", root_free_gib=140,
                has_99_zram=False, has_zram_conf=False, has_zram0_sysfs=False, has_mthp_64k=False,
                zram0_used_gib=0, swapfile_used_gib=4, orig_zswap_comp="lzo", orig_zswap_zpool="zsmalloc",
            )
            fs_o = sb_opt["fs"]
            r_opt_ap = sb_opt["run"](sb_opt["apply_sb"], "--backup-root", "rel-bk", "--execute")  # type: ignore[operator]
            self.assertEqual(r_opt_ap.returncode, 0, r_opt_ap.stderr)
            orig_lnk = root / "sb_opt" / "rel-bk" / "original"
            self.assertTrue(orig_lnk.is_symlink() and orig_lnk.is_dir(), "relative --backup-root created dangling original symlink")
            self.assertEqual((fs_o / "sys/module/zswap/parameters/compressor").read_text().strip(), "zstd")  # type: ignore[operator]
            r_opt_rb = sb_opt["run"](sb_opt["rb_sb"], "--backup-root", "rel-bk", "--execute")  # type: ignore[operator]
            self.assertEqual(r_opt_rb.returncode, 0, f"optional-config/sysfs rollback failed: {r_opt_rb.stderr}")
            self.assertEqual((fs_o / "sys/module/zswap/parameters/compressor").read_text().strip(), "lzo")  # type: ignore[operator]
            self.assertEqual((fs_o / "sys/module/zswap/parameters/zpool").read_text().strip(), "zsmalloc")  # type: ignore[operator]
            self.assertEqual((fs_o / "sys/module/zswap/parameters/max_pool_percent").read_text().strip(), "15")  # type: ignore[operator]
            self.assertEqual((fs_o / "sys/module/zswap/parameters/shrinker_enabled").read_text().strip(), "N")  # type: ignore[operator]
            self.assertEqual((fs_o / "sys/module/zswap/parameters/enabled").read_text().strip(), "Y")  # type: ignore[operator]
            self.assertFalse((fs_o / "etc/systemd/zram-generator.conf").exists() or (fs_o / "etc/systemd/zram-generator.conf").is_symlink())  # type: ignore[operator]
            self.assertFalse((fs_o / "etc/sysctl.d/99-zram.conf").exists())  # type: ignore[operator]

            # 8) M19c: Active in-RAM zram0 without CONFIG_ZRAM_WRITEBACK (backing_dev absent) works cleanly.
            sb_nobd = self._make_fake_root_swap_env(
                root / "sb_nobd", root_free_gib=140, has_zram0_backing_dev=False, zram0_used_gib=4, swapfile_used_gib=4,
            )
            self.assertEqual(sb_nobd["run"](sb_nobd["apply_sb"], "--execute").returncode, 0)  # type: ignore[operator]
            self.assertEqual(sb_nobd["run"](sb_nobd["rb_sb"], "--execute").returncode, 0)  # type: ignore[operator]

    def test_p2s3_discover_persistent_dirfd_and_prefilter_fast_path(self) -> None:
        """Phase 2 Slice 3: 60 below-threshold scopes skip 1.5s sleep (<0.2s), single dir_fd open, 0 FD leaks, ELOOP safe."""
        def _fd_count() -> int:
            return len(os.listdir("/proc/self/fd"))

        # Validate bad keep_warm_mib rejected loudly under normal Python and python3 -O.
        for bad_kw in (True, False, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                cr.discover_tmux_scopes(Path("/nonexistent"), sample_sec=0.01, keep_warm_mib=bad_kw)  # type: ignore[arg-type]

        fds_start = _fd_count()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = root / "app.slice"
            proc = root / "proc"
            app.mkdir()
            proc.mkdir()
            (proc / "901").mkdir()
            (proc / "901" / "comm").write_text("julia\n")
            (proc / "902").mkdir()
            (proc / "902" / "comm").write_text("agy\n")

            # 1) 60 below-threshold scopes (32 MiB <= 96 MiB keep_warm_mib) with sample_sec=1.5!
            n_small = 60
            for i in range(n_small):
                _populate_scope(
                    app / f"tmux-spawn-small-{i:03d}.scope",
                    mem_bytes=32 * cr.MIB,
                    anon_bytes=24 * cr.MIB,
                    pids=(902,),
                )

            real_open = os.open
            open_count = [0]
            scope_dir_opens: dict[str, int] = {}

            def _counting_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
                open_count[0] += 1
                if isinstance(path, str) and path.startswith("tmux-spawn-") and path.endswith(".scope"):
                    scope_dir_opens[path] = scope_dir_opens.get(path, 0) + 1
                return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

            t0 = time.monotonic()
            with mock.patch.object(os, "open", side_effect=_counting_open):
                scopes = cr.discover_tmux_scopes(
                    app, sample_sec=1.5, proc_root=proc,
                    keep_warm_mib=cr.DEFAULT_KEEP_WARM_MIB,
                    protected_comms=cr.DEFAULT_PROTECTED_COMMS,
                )
            elapsed_s = time.monotonic() - t0
            print(
                f"\n  [BENCH cold_reclaim 60-scope 0-eligible] wall={elapsed_s * 1000.0:.2f} ms "
                f"| os.open={open_count[0]} ({open_count[0] / n_small:.2f}/scope) | sample_sec=1.5s"
            )

            self.assertLess(elapsed_s, 0.2, f"0-eligible 60-scope scan took {elapsed_s:.3f}s (must skip 1.5s sleep!)")
            self.assertEqual(len(scopes), n_small, "exact scopes_scanned must be preserved")
            self.assertTrue(all(sc.cpu_pct == 0.0 for sc in scopes))
            self.assertTrue(all(sc.mem_current_bytes == 32 * cr.MIB for sc in scopes))
            self.assertTrue(all(cnt == 1 for cnt in scope_dir_opens.values()),
                            f"each scope dir must be opened once, got {set(scope_dir_opens.values())}")
            self.assertLessEqual(open_count[0], n_small * 3 + 32,
                                 f"expected ~2 opens/scope for below-threshold fast path, got {open_count[0]}")
            plan0, _ = cr.build_reclaim_plan(scopes, _snap(20.0))
            self.assertEqual(plan0, [])
            self.assertEqual(_fd_count(), fds_start, "FD leak after 60-scope below-threshold scan!")

            # 2) Add 1 self scope (>96 MiB) + 1 protected julia scope (>96 MiB): STILL 0 eligible -> skips 1.5s sleep!
            _populate_scope(app / "tmux-spawn-self.scope", mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB, pids=(902,))
            _populate_scope(app / "tmux-spawn-julia.scope", mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB, pids=(901,))
            t1 = time.monotonic()
            scopes_excl = cr.discover_tmux_scopes(
                app, sample_sec=1.5, self_scope_name="/user.slice/tmux-spawn-self.scope", proc_root=proc,
                keep_warm_mib=cr.DEFAULT_KEEP_WARM_MIB,
                protected_comms=cr.DEFAULT_PROTECTED_COMMS,
            )
            elapsed_excl = time.monotonic() - t1
            self.assertLess(elapsed_excl, 0.2, f"self+protected 0-eligible scan took {elapsed_excl:.3f}s")
            self.assertEqual(len(scopes_excl), n_small + 2)
            by_excl = {s.name: s for s in scopes_excl}
            self.assertTrue(by_excl["tmux-spawn-self.scope"].is_self)
            self.assertIn("julia", by_excl["tmux-spawn-julia.scope"].comms)
            self.assertEqual(cr.build_reclaim_plan(scopes_excl, _snap(20.0))[0], [])
            self.assertEqual(_fd_count(), fds_start, "FD leak after self+protected fast scan!")

            # 3) Add 2 eligible scopes (>96 MiB, benign agy): ONLY those 2 sampled across sleep, opened ONCE (persistent dir_fd)!
            s_idle = app / "tmux-spawn-elig-idle.scope"
            s_busy = app / "tmux-spawn-elig-busy.scope"
            _populate_scope(s_idle, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB, pids=(902,), cpu_usec=1000)
            _populate_scope(s_busy, mem_bytes=400 * cr.MIB, anon_bytes=350 * cr.MIB, pids=(902,), cpu_usec=1000)

            real_sleep = time.sleep

            def _bump_busy(sec: float) -> None:
                real_sleep(sec)
                (s_busy / "cpu.stat").write_text("usage_usec 250000\n")

            scope_dir_opens.clear()
            with (
                mock.patch.object(os, "open", side_effect=_counting_open),
                mock.patch.object(cr.time, "sleep", side_effect=_bump_busy),
            ):
                scopes_mix = cr.discover_tmux_scopes(
                    app, sample_sec=0.05, self_scope_name="/user.slice/tmux-spawn-self.scope", proc_root=proc,
                    keep_warm_mib=cr.DEFAULT_KEEP_WARM_MIB,
                    protected_comms=cr.DEFAULT_PROTECTED_COMMS,
                )
            self.assertEqual(len(scopes_mix), n_small + 4)
            # Persistent dir_fd proof: even the 2 eligible scopes sampled across sleep were opened ONCE!
            self.assertEqual(scope_dir_opens.get("tmux-spawn-elig-idle.scope"), 1)
            self.assertEqual(scope_dir_opens.get("tmux-spawn-elig-busy.scope"), 1)
            by_mix = {s.name: s for s in scopes_mix}
            self.assertAlmostEqual(by_mix["tmux-spawn-elig-idle.scope"].cpu_pct, 0.0, places=3)
            self.assertGreater(by_mix["tmux-spawn-elig-busy.scope"].cpu_pct, 10.0)
            plan_mix, _ = cr.build_reclaim_plan(scopes_mix, _snap(20.0))
            self.assertEqual([it.scope.name for it in plan_mix], ["tmux-spawn-elig-idle.scope"])
            self.assertEqual(_fd_count(), fds_start, "FD leak after mixed persistent-dirfd scan!")

            # 4) Symlink / ELOOP safety among below-threshold AND mid-candidate scans (zero FD leaks on error!).
            decoy_dir = root / "decoy_dir"
            _populate_scope(decoy_dir, mem_bytes=16 * cr.MIB)
            sym_scope = app / "tmux-spawn-zzz-evil.scope"
            os.symlink(decoy_dir, sym_scope)
            with self.assertRaises(cr.DiscoveryError) as cm_dir_sym:
                cr.discover_tmux_scopes(
                    app, sample_sec=1.5, proc_root=proc,
                    keep_warm_mib=cr.DEFAULT_KEEP_WARM_MIB,
                    protected_comms=cr.DEFAULT_PROTECTED_COMMS,
                )
            self.assertEqual(cm_dir_sym.exception.errno, errno.ELOOP)
            self.assertEqual(_fd_count(), fds_start, "FD leak when symlinked scope triggered ELOOP after open cand_fds!")
            sym_scope.unlink()

            # Symlinked memory.current inside a below-threshold scope must STILL raise DiscoveryError(ELOOP)!
            decoy_mem = root / "decoy_mem"
            decoy_mem.write_text(f"{16 * cr.MIB}\n")
            target_small = app / "tmux-spawn-small-000.scope"
            (target_small / "memory.current").unlink()
            os.symlink(decoy_mem, target_small / "memory.current")
            with self.assertRaises(cr.DiscoveryError) as cm_file_sym:
                cr.discover_tmux_scopes(
                    app, sample_sec=1.5, proc_root=proc,
                    keep_warm_mib=cr.DEFAULT_KEEP_WARM_MIB,
                    protected_comms=cr.DEFAULT_PROTECTED_COMMS,
                )
            self.assertEqual(cm_file_sym.exception.errno, errno.ELOOP)
            self.assertEqual(_fd_count(), fds_start, "FD leak after memory.current symlink ELOOP!")

    def test_f5_discover_defaults_preserve_full_probe_compat(self) -> None:
        """F-5 monotonicity: default discover_tmux_scopes() populates full telemetry without opt-in pre-filter stubbing."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = root / "app.slice"
            proc = root / "proc"
            app.mkdir()
            proc.mkdir()
            (proc / "501").mkdir()
            (proc / "501" / "comm").write_text("agy\n")
            (proc / "502").mkdir()
            (proc / "502" / "comm").write_text("python3\n")

            _populate_scope(
                app / "tmux-spawn-small80.scope",
                mem_bytes=80 * cr.MIB, anon_bytes=70 * cr.MIB, swap_bytes=5 * cr.MIB, pids=(501,),
            )
            _populate_scope(
                app / "tmux-spawn-py300.scope",
                mem_bytes=300 * cr.MIB, anon_bytes=280 * cr.MIB, swap_bytes=12 * cr.MIB, pids=(502,),
            )
            _populate_scope(
                app / "tmux-spawn-big250.scope",
                mem_bytes=250 * cr.MIB, anon_bytes=220 * cr.MIB, swap_bytes=8 * cr.MIB, pids=(501,),
            )

            scopes = cr.discover_tmux_scopes(app, sample_sec=0.01, proc_root=proc)
            by_name = {s.name: s for s in scopes}
            self.assertEqual(by_name["tmux-spawn-small80.scope"].anon_bytes, 70 * cr.MIB)
            self.assertEqual(by_name["tmux-spawn-small80.scope"].swap_current_bytes, 5 * cr.MIB)
            self.assertEqual(by_name["tmux-spawn-small80.scope"].comms, ("agy",))
            self.assertEqual(by_name["tmux-spawn-py300.scope"].anon_bytes, 280 * cr.MIB)
            self.assertEqual(by_name["tmux-spawn-py300.scope"].swap_current_bytes, 12 * cr.MIB)
            self.assertEqual(by_name["tmux-spawn-py300.scope"].comms, ("python3",))

            plan, _ = cr.build_reclaim_plan(
                scopes, _snap(20.0),
                keep_warm_mib=32.0, min_anon_mib=32.0, protected_comms=(),
            )
            self.assertEqual(
                sorted(it.scope.name for it in plan),
                ["tmux-spawn-big250.scope", "tmux-spawn-py300.scope", "tmux-spawn-small80.scope"],
            )

    def test_p3s3_generative_5_point_partition_guard_property_suite(self) -> None:
        """120 randomized trials each for rollback & apply 5-point partition guards in lib_swap_migration.sh + mutation gates."""
        lib_sh = Path(__file__).resolve().parent / "ops" / "swap-migration" / "lib_swap_migration.sh"
        rng = random.Random(20261207)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sys_blk = root / "sys_block"
            (sys_blk / "nvme9n1p2/holders").mkdir(parents=True)
            hfile = sys_blk / "nvme9n1p2/holders/dm-0"

            def _eval_guard(
                fn_name: str,
                *,
                mode: str,
                fm_rc: int,
                has_holder: bool,
                blk_type: str,
                blk_fstype: str,
                blk_mnt: str,
                bk_rc: int,
                bk_out: str,
                swap_active: bool,
                flag_arg: int,
            ) -> int:
                if has_holder:
                    hfile.write_text("")
                elif hfile.exists():
                    hfile.unlink()
                script = (
                    f"set -euo pipefail; MODE={mode!r}; SYS_BLOCK_ROOT={str(sys_blk)!r};\n"
                    f"source '{lib_sh}'\n"
                    f"_is_block_dev() {{ return 0; }}\n"
                    f"findmnt() {{ return {fm_rc}; }}\n"
                    f"is_swap_active() {{ return {0 if swap_active else 1}; }}\n"
                    f"lsblk() {{ printf 'TYPE=\"%s\" FSTYPE=\"%s\" MOUNTPOINTS=\"%s\"\\n' {blk_type!r} {blk_fstype!r} {blk_mnt!r}; }}\n"
                    f"blkid() {{ printf '%s\\n' {bk_out!r}; return {bk_rc}; }}\n"
                    f"{fn_name} /dev/nvme9n1p2 {flag_arg}\n"
                )
                return subprocess.run(["bash", "-c", script], capture_output=True, text=True).returncode

            rb_pass = 0
            ap_pass = 0
            for _ in range(120):
                mode = rng.choice(["dry-run", "execute"])
                fm_rc = rng.choice([0, 1, 1, 1, 2])
                has_holder = rng.choice([False, False, False, True])
                blk_type = rng.choice(["part", "part", "part", "disk", "lvm"])
                blk_fstype = rng.choice(["", "", "swap", "ext4", "crypto_LUKS"])
                blk_mnt = rng.choice(["", "", "[SWAP]", "/mnt/data", "[SWAP]\\x0a/mnt/bind"])
                bk_rc = rng.choice([0, 2, 2, 4])
                bk_out = rng.choice(["", "", "swap", "ext4"]) if bk_rc == 0 else ""
                swap_active = rng.choice([False, False, True])
                flag_arg = rng.choice([0, 1])

                expected_rb = (
                    fm_rc == 1
                    and not has_holder
                    and blk_type == "part"
                    and blk_fstype in ("", "swap")
                    and (blk_mnt == "" or (flag_arg == 1 and blk_mnt == "[SWAP]" and swap_active))
                    and (mode != "execute" or (bk_rc in (0, 2) and bk_out in ("", "swap")))
                )
                rc_rb = _eval_guard(
                    "verify_partition_unmounted_no_holders",
                    mode=mode, fm_rc=fm_rc, has_holder=has_holder, blk_type=blk_type,
                    blk_fstype=blk_fstype, blk_mnt=blk_mnt, bk_rc=bk_rc, bk_out=bk_out,
                    swap_active=swap_active, flag_arg=flag_arg,
                )
                self.assertEqual(rc_rb == 0, expected_rb)
                if expected_rb:
                    rb_pass += 1

                expected_ap = (
                    not swap_active
                    and fm_rc == 1
                    and not has_holder
                    and blk_type == "part"
                    and blk_mnt == ""
                    and (blk_fstype == "" or (flag_arg == 1 and blk_fstype == "swap"))
                    and bk_rc in (0, 2)
                    and (bk_out == "" or (flag_arg == 1 and bk_out == "swap"))
                )
                rc_ap = _eval_guard(
                    "verify_raw_partition_safe",
                    mode=mode, fm_rc=fm_rc, has_holder=has_holder, blk_type=blk_type,
                    blk_fstype=blk_fstype, blk_mnt=blk_mnt, bk_rc=bk_rc, bk_out=bk_out,
                    swap_active=swap_active, flag_arg=flag_arg,
                )
                self.assertEqual(rc_ap == 0, expected_ap)
                if expected_ap:
                    ap_pass += 1

            self.assertGreater(rb_pass, 0, "rollback partition-guard property suite must exercise positive cases")
            self.assertGreater(ap_pass, 0, "apply partition-guard property suite must exercise positive cases")

            # Mutation gates: flipping allow_active=0 -> 1 falsely accepts active [SWAP]; flipping allow_swap_sig=0 -> 1 falsely accepts swap!
            self.assertNotEqual(
                _eval_guard(
                    "verify_partition_unmounted_no_holders",
                    mode="execute", fm_rc=1, has_holder=False, blk_type="part",
                    blk_fstype="swap", blk_mnt="[SWAP]", bk_rc=0, bk_out="swap",
                    swap_active=True, flag_arg=0,
                ),
                0,
            )
            self.assertEqual(
                _eval_guard(
                    "verify_partition_unmounted_no_holders",
                    mode="execute", fm_rc=1, has_holder=False, blk_type="part",
                    blk_fstype="swap", blk_mnt="[SWAP]", bk_rc=0, bk_out="swap",
                    swap_active=True, flag_arg=1,
                ),
                0,
            )
            self.assertNotEqual(
                _eval_guard(
                    "verify_raw_partition_safe",
                    mode="dry-run", fm_rc=1, has_holder=False, blk_type="part",
                    blk_fstype="swap", blk_mnt="", bk_rc=0, bk_out="swap",
                    swap_active=False, flag_arg=0,
                ),
                0,
            )
            self.assertEqual(
                _eval_guard(
                    "verify_raw_partition_safe",
                    mode="dry-run", fm_rc=1, has_holder=False, blk_type="part",
                    blk_fstype="swap", blk_mnt="", bk_rc=0, bk_out="swap",
                    swap_active=False, flag_arg=1,
                ),
                0,
            )

    def test_swap_migration_swapoff_before_systemctl_stop_and_timeout_infinity(self) -> None:
        """Evacuate swap via direct swapoff BEFORE stopping/disabling .swap units (avoid systemd 90s timeout) + TimeoutSec=infinity."""
        ops_dir = Path(__file__).resolve().parent / "ops" / "swap-migration"
        lib_sh = ops_dir / "lib_swap_migration.sh"
        apply_sh = ops_dir / "apply_swap_migration.sh"
        rollback_sh = ops_dir / "rollback_swap_migration.sh"

        # 1) Runtime execution order proof of safe_swapoff_and_remove() in lib_swap_migration.sh.
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            trace = td_path / "calls.log"
            fake_sf = td_path / "swapfile"
            fake_sf.write_bytes(b"swap")
            script = (
                f"set -euo pipefail\n"
                f"MODE=execute\n"
                f"source {shlex.quote(str(lib_sh))}\n"
                f"ACTIVE=1\n"
                f"is_swap_active() {{ [[ $ACTIVE -eq 1 ]]; }}\n"
                f"unit_exists() {{ return 0; }}\n"
                f"run_cmd() {{\n"
                f"  printf '%s\\n' \"$*\" >> {shlex.quote(str(trace))}\n"
                f"  if [[ \"$1\" == 'swapoff' ]]; then ACTIVE=0; fi\n"
                f"  if [[ \"$1\" == 'rm' ]]; then command rm -f \"$3\"; fi\n"
                f"}}\n"
                f"safe_swapoff_and_remove {shlex.quote(str(fake_sf))} 'still active' swapfile.swap\n"
            )
            res = subprocess.run(["bash", "-c", script], text=True, capture_output=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = [ln.strip() for ln in trace.read_text().splitlines() if ln.strip()]
            self.assertEqual(
                calls,
                [
                    f"swapoff -- {fake_sf}",
                    "systemctl stop swapfile.swap",
                    f"rm -f {fake_sf}",
                ],
                f"Expected swapoff -> systemctl stop -> rm order, got: {calls}",
            )
            self.assertFalse(fake_sf.exists())

            # Negative check: if swap remains active after swapoff+stop, refuse rm -f.
            fake_sf2 = td_path / "swapfile2"
            fake_sf2.write_bytes(b"swap")
            trace2 = td_path / "calls2.log"
            script2 = (
                f"set -euo pipefail\n"
                f"MODE=execute\n"
                f"source {shlex.quote(str(lib_sh))}\n"
                f"is_swap_active() {{ return 0; }}\n"
                f"unit_exists() {{ return 0; }}\n"
                f"run_cmd() {{ printf '%s\\n' \"$*\" >> {shlex.quote(str(trace2))}; }}\n"
                f"safe_swapoff_and_remove {shlex.quote(str(fake_sf2))} 'still active' swapfile.swap\n"
            )
            res2 = subprocess.run(["bash", "-c", script2], text=True, capture_output=True, check=False)
            self.assertNotEqual(res2.returncode, 0)
            self.assertTrue(fake_sf2.exists(), "rm -f must not run when swap stays active")
            self.assertNotIn("rm -f", trace2.read_text())

        # 2) Verify both apply and rollback scripts enforce swapoff-before-unit-stop and finite TimeoutSec=900.
        apply_txt = apply_sh.read_text()
        swap_sections = re.findall(r"\[Swap\](.*?)\[Install\]", apply_txt, flags=re.S)
        self.assertEqual(len(swap_sections), 2, "apply_swap_migration.sh must generate exactly 2 [Swap] unit sections")
        for idx, sec in enumerate(swap_sections):
            self.assertRegex(
                sec, r"(?m)^TimeoutSec=900$",
                f"Generated [Swap] section #{idx + 1} in apply_swap_migration.sh must set finite TimeoutSec=900",
            )
            self.assertNotIn("TimeoutSec=infinity", sec)
        self.assertRegex(
            apply_txt,
            r'safe_swapoff_and_remove\s+"\$FINAL_SWAPFILE"\s+"[^"]+"\s+"\$SWAPFILE_UNIT"',
            "apply_swap_migration.sh must delegate SWAPFILE_UNIT stop to safe_swapoff_and_remove",
        )
        self.assertNotIn(
            'systemctl stop "$SWAPFILE_UNIT"', apply_txt,
            "apply_swap_migration.sh must not call systemctl stop SWAPFILE_UNIT outside safe_swapoff_and_remove",
        )

        rb_txt = rollback_sh.read_text()
        idx_swapoff_nvme = rb_txt.index('run_cmd swapoff -- "$nvme0_real"')
        idx_disable_nvme = rb_txt.index('run_cmd systemctl disable --now "$NVME0_SWAP_UNIT"')
        self.assertLess(
            idx_swapoff_nvme, idx_disable_nvme,
            "rollback_swap_migration.sh must swapoff nvme0_real BEFORE systemctl disable --now",
        )
        self.assertRegex(
            rb_txt,
            r'safe_swapoff_and_remove\s+"\$FINAL_SWAPFILE"\s+"[^"]+"\s+"\$SWAPFILE_UNIT"',
            "rollback_swap_migration.sh Step 4 must delegate SWAPFILE_UNIT stop to safe_swapoff_and_remove",
        )
        self.assertNotIn(
            'systemctl stop "$SWAPFILE_UNIT"', rb_txt,
            "rollback_swap_migration.sh must not call systemctl stop SWAPFILE_UNIT outside safe_swapoff_and_remove",
        )

        # 3) Finding 7: verify apply records original swapfile GiB & runtime vm.* sysctls and rollback restores them.
        test_uuid = "11111111-2222-3333-4444-555555555555"
        with tempfile.TemporaryDirectory() as td3:
            root3 = Path(td3)
            sb_apply3, env_apply3 = self._build_swap_migration_sandbox(root3 / "a", apply_sh, partuuid=test_uuid)
            p_a3 = subprocess.run(
                ["bash", str(sb_apply3), "--partuuid", test_uuid, "--backup-root", str(root3 / "bk_a"), "--dry-run"],
                capture_output=True, text=True, env=env_apply3, check=True,
            )
            for key in (
                "ORIG_SWAPFILE_GIB=", "PRE_VM_SWAPPINESS=", "PRE_VM_PAGE_CLUSTER=",
                "PRE_VM_COMPACTION_PROACTIVENESS=", "PRE_VM_WATERMARK_BOOST_FACTOR=",
                "PRE_VM_WATERMARK_SCALE_FACTOR=",
            ):
                self.assertIn(key, p_a3.stdout, f"apply dry-run state.env missing {key}")

            sb_rb3, env_rb3 = self._build_swap_migration_sandbox(
                root3 / "r", rollback_sh, partuuid=test_uuid, lsblk_mnt="[SWAP]", lsblk_fstype="swap", swap_active=True
            )
            bk_orig = root3 / "bk_r" / "20261207_000000"
            bk_orig.mkdir(parents=True)
            (root3 / "bk_r" / "original").symlink_to(bk_orig.name)
            (bk_orig / "state.env").write_text(
                "PRE_ZSWAP_ENABLED=N\nPRE_MTHP_64K_ENABLED=never\nPRE_SWAPFILE_UNIT_EXISTED=0\n"
                "PRE_ZRAM_WB_TIMER_ACTIVE=0\nHAD_99_ZRAM_CONF=0\nHAD_ZRAM_GENERATOR_CONF=0\n"
                "PRE_ZRAM0_EXISTED=1\nSWAPFILE_UNIT=swapfile.swap\nSWAPFILE_PATH=/swapfile\n"
                "ORIG_SWAPFILE_GIB=48\nPRE_VM_SWAPPINESS=42\nPRE_VM_PAGE_CLUSTER=2\n"
                "PRE_VM_COMPACTION_PROACTIVENESS=0\nPRE_VM_WATERMARK_BOOST_FACTOR=15000\n"
                "PRE_VM_WATERMARK_SCALE_FACTOR=10\n"
            )
            p_r3 = subprocess.run(
                ["bash", str(sb_rb3), "--partuuid", test_uuid, "--backup-root", str(root3 / "bk_r"), "--dry-run"],
                capture_output=True, text=True, env=env_rb3, check=True,
            )
            self.assertIn("[DRY-RUN] fallocate -l 48G /swapfile", p_r3.stdout)
            self.assertIn("[DRY-RUN] sysctl -w vm.swappiness=42", p_r3.stdout)
            self.assertIn("[DRY-RUN] sysctl -w vm.page-cluster=2", p_r3.stdout)
            self.assertIn("[DRY-RUN] sysctl -w vm.compaction_proactiveness=0", p_r3.stdout)
            self.assertIn("[DRY-RUN] sysctl -w vm.watermark_boost_factor=15000", p_r3.stdout)
            self.assertIn("[DRY-RUN] sysctl -w vm.watermark_scale_factor=10", p_r3.stdout)

            # Explicit CLI --orig-swapfile-gib overrides recorded state.env value.
            p_r3_ov = subprocess.run(
                ["bash", str(sb_rb3), "--partuuid", test_uuid, "--backup-root", str(root3 / "bk_r"),
                 "--orig-swapfile-gib", "24", "--dry-run"],
                capture_output=True, text=True, env=env_rb3, check=True,
            )
            self.assertIn("[DRY-RUN] fallocate -l 24G /swapfile", p_r3_ov.stdout)

            # Malformed recorded values fail closed.
            (bk_orig / "state.env").write_text(
                "PRE_ZSWAP_ENABLED=N\nPRE_MTHP_64K_ENABLED=never\nPRE_SWAPFILE_UNIT_EXISTED=0\n"
                "PRE_ZRAM_WB_TIMER_ACTIVE=0\nHAD_99_ZRAM_CONF=0\nHAD_ZRAM_GENERATOR_CONF=0\n"
                "PRE_ZRAM0_EXISTED=1\nORIG_SWAPFILE_GIB=0\n"
            )
            p_bad_sz = subprocess.run(
                ["bash", str(sb_rb3), "--partuuid", test_uuid, "--backup-root", str(root3 / "bk_r"), "--dry-run"],
                capture_output=True, text=True, env=env_rb3, check=False,
            )
            self.assertNotEqual(p_bad_sz.returncode, 0)
            self.assertIn("invalid ORIG_SWAPFILE_GIB", p_bad_sz.stderr)

            (bk_orig / "state.env").write_text(
                "PRE_ZSWAP_ENABLED=N\nPRE_MTHP_64K_ENABLED=never\nPRE_SWAPFILE_UNIT_EXISTED=0\n"
                "PRE_ZRAM_WB_TIMER_ACTIVE=0\nHAD_99_ZRAM_CONF=0\nHAD_ZRAM_GENERATOR_CONF=0\n"
                "PRE_ZRAM0_EXISTED=1\nPRE_VM_SWAPPINESS=250\n"
            )
            p_bad_sw = subprocess.run(
                ["bash", str(sb_rb3), "--partuuid", test_uuid, "--backup-root", str(root3 / "bk_r"), "--dry-run"],
                capture_output=True, text=True, env=env_rb3, check=False,
            )
            self.assertNotEqual(p_bad_sw.returncode, 0)
            self.assertIn("invalid PRE_VM_SWAPPINESS", p_bad_sw.stderr)
    def test_f1_need_gate_scope_fraction_cap_and_refault_backoff(self) -> None:
        """Finding 1: MemAvailable%/host-PSI need gate, per-scope anon% cap, and refault exponential backoff."""
        sc_a = cr.ScopeInfo("tmux-spawn-a.scope", Path("/fake/a"), 1024 * cr.MIB, 1000 * cr.MIB, 0, 0.1, ("zsh",), False, 0.0)
        sc_b = cr.ScopeInfo("tmux-spawn-b.scope", Path("/fake/b"), 820 * cr.MIB, 800 * cr.MIB, 0, 0.1, ("zsh",), False, 0.0)
        # High MemAvailable (60 GiB / 128 GiB = 46.9%) at 0% PSI -> skipped when trigger_mem_avail_pct=25.0.
        snap_plenty = cr.MemSnapshot(128 * cr.GIB, 60 * cr.GIB, 64 * cr.GIB, 50 * cr.GIB, 0.0)
        plan_skip, _ = cr.build_reclaim_plan([sc_a, sc_b], snap_plenty, trigger_mem_avail_pct=25.0)
        self.assertEqual(plan_skip, [], "must skip reclaim when MemAvailable >= trigger_mem_avail_pct")

        # Same high MemAvailable but host PSI >= trigger_host_psi_avg10 (0.5) while < max_host_psi (1.0) -> triggers.
        snap_psi = cr.MemSnapshot(128 * cr.GIB, 60 * cr.GIB, 64 * cr.GIB, 50 * cr.GIB, 0.6)
        plan_psi, _ = cr.build_reclaim_plan(
            [sc_a], snap_psi, trigger_mem_avail_pct=25.0, trigger_host_psi_avg10=0.5, max_host_psi_avg10=1.0,
        )
        self.assertEqual(len(plan_psi), 1)

        # Low MemAvailable (20 GiB / 128 GiB = 15.6%) + 25% per-scope cap -> caps 1000 MiB scope to 250 MiB.
        snap_low = cr.MemSnapshot(128 * cr.GIB, 20 * cr.GIB, 64 * cr.GIB, 50 * cr.GIB, 0.0)
        plan_cap, _ = cr.build_reclaim_plan([sc_a], snap_low, trigger_mem_avail_pct=25.0, max_scope_reclaim_pct=25.0)
        self.assertEqual(len(plan_cap), 1)
        self.assertEqual(plan_cap[0].request_bytes, 250 * cr.MIB)

        # Refault/zswpin bounce detection & exponential backoff doubling + symlink refusal on state file.
        sc_bounce = cr.ScopeInfo(
            "tmux-spawn-bounce.scope", Path("/fake/b"), 640 * cr.MIB, 600 * cr.MIB, 0, 0.1, ("agy",), False, 0.0,
            None, None, refault_anon_pages=5000, zswpin_pages=25000,
        )
        prev = {
            "tmux-spawn-bounce.scope": {
                "ts": 1000.0, "reclaimed_bytes": 200 * cr.MIB,
                "refault_anon_pages": 1000, "zswpin_pages": 1000,
                "backoff_runs": 0, "backoff_until_ts": 0.0,
            }
        }
        # Bounced = (4000 + 24000) * 4 KiB = 109.375 MiB >= 25% of 200 MiB -> backoff #1 = 600s!
        skipped1, st1 = cr.evaluate_refault_backoff(
            [sc_bounce], prev, now_ts=1600.0, refault_bounce_pct=25.0, base_backoff_sec=600.0, max_backoff_sec=3600.0,
        )
        self.assertIn("tmux-spawn-bounce.scope", skipped1)
        self.assertEqual(st1["tmux-spawn-bounce.scope"]["backoff_runs"], 1)
        self.assertEqual(st1["tmux-spawn-bounce.scope"]["backoff_until_ts"], 2200.0)

        # Still inside cooldown at t=2000 -> remains skipped.
        skipped_mid, _ = cr.evaluate_refault_backoff([sc_bounce], st1, now_ts=2000.0)
        self.assertIn("tmux-spawn-bounce.scope", skipped_mid)

        # Cooldown expired at t=2300 with new reclaim & another bounce -> backoff_runs=2 (1200s).
        st1["tmux-spawn-bounce.scope"]["reclaimed_bytes"] = 200 * cr.MIB
        sc_bounce2 = cr.ScopeInfo(
            "tmux-spawn-bounce.scope", Path("/fake/b"), 640 * cr.MIB, 600 * cr.MIB, 0, 0.1, ("agy",), False, 0.0,
            None, None, refault_anon_pages=5000, zswpin_pages=45000,
        )
        skipped2, st2 = cr.evaluate_refault_backoff(
            [sc_bounce2], st1, now_ts=2300.0, refault_bounce_pct=25.0, base_backoff_sec=600.0, max_backoff_sec=3600.0,
        )
        self.assertIn("tmux-spawn-bounce.scope", skipped2)
        self.assertEqual(st2["tmux-spawn-bounce.scope"]["backoff_runs"], 2)
        self.assertEqual(st2["tmux-spawn-bounce.scope"]["backoff_until_ts"], 3500.0)

        # Stale reclaim record older than refault_window_sec expires cleanly instead of false-backing off (N4).
        stale_prev = {
            "tmux-spawn-bounce.scope": {
                "ts": 1000.0, "reclaimed_bytes": 200 * cr.MIB,
                "refault_anon_pages": 1000, "zswpin_pages": 1000,
                "backoff_runs": 2, "backoff_until_ts": 0.0,
            }
        }
        skipped_stale, st_stale = cr.evaluate_refault_backoff(
            [sc_bounce2], stale_prev, now_ts=1000.0 + 3600.0, refault_window_sec=1800.0,
        )
        self.assertNotIn("tmux-spawn-bounce.scope", skipped_stale)
        self.assertEqual(st_stale["tmux-spawn-bounce.scope"]["backoff_runs"], 0)
        self.assertEqual(st_stale["tmux-spawn-bounce.scope"]["reclaimed_bytes"], 0)

        # State file persistence round-trip + symlink refusal + CLI early skip without discovery sleep.
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "state.json"
            cr.save_refault_state(sf, st2)
            loaded = cr.load_refault_state(sf)
            self.assertEqual(loaded["tmux-spawn-bounce.scope"]["backoff_runs"], 2)

            sym = Path(td) / "state_link.json"
            sym.symlink_to(sf)
            with self.assertRaises(OSError):
                cr.save_refault_state(sym, st2)

            out_buf = io.StringIO()
            with (
                mock.patch.object(cr, "read_mem_snapshot", return_value=snap_plenty),
                mock.patch.object(cr, "discover_tmux_scopes", side_effect=AssertionError("must not discover when above trigger")),
                mock.patch("sys.stdout", out_buf),
            ):
                rc = cr.main(["--dry-run", "--json", "--trigger-mem-avail-pct", "25"])
            self.assertEqual(rc, 0)
            payload = json.loads(out_buf.getvalue())
            self.assertEqual(payload["skip_reason"], "mem_available_above_trigger")
            self.assertEqual(payload["scopes_scanned"], 0)

    def test_stateful_property_fuzzer_and_edge_hardening(self) -> None:
        """Property-based stateful fuzzer (300 randomized multi-tick traces) against an exact
        independent reference oracle + non-vacuity counters, plus targeted end-to-end checks for
        CR-1..CR-5, unified lock ownership (no split-lock / RMW clobber / swallowed lock OSError),
        stat_sampled validation, and absent-scope NTP clamping."""
        # 1. Targeted negative boundary checks (CR-1, CR-2, F-5).
        sc_ok = cr.ScopeInfo(
            "tmux-spawn-edge.scope", Path("/fake/e"), 512 * cr.MIB, 400 * cr.MIB, 0, 0.1, ("agy",), False, 0.0,
            100, 1.0, refault_anon_pages=100, zswpin_pages=50,
        )
        with self.assertRaises(ValueError):
            cr.evaluate_refault_backoff([sc_ok], {}, now_ts=1000.0, refault_bounce_pct=0.0)
        with self.assertRaises(ValueError):
            cr.evaluate_refault_backoff([sc_ok], {}, now_ts=1000.0, base_backoff_sec=1200.0, max_backoff_sec=600.0)
        with self.assertRaises(ValueError):
            cr.main(["--dry-run", "--refault-bounce-pct", "0"])
        with self.assertRaises(ValueError):
            cr.main(["--dry-run", "--base-backoff-sec", "1200", "--max-backoff-sec", "600"])
        for bad_sampled in ("false", 0, 1, None):
            sc_bad = cr.ScopeInfo(
                "tmux-spawn-bad.scope", Path("/fake/b"), 512 * cr.MIB, 400 * cr.MIB, 0, 0.1, ("agy",), False, 0.0,
                100, 1.0, 0, 0, bad_sampled,  # type: ignore[arg-type]
            )
            with self.assertRaises(ValueError):
                cr._validate_scope(sc_bad)
            with self.assertRaises(ValueError):
                cr.evaluate_refault_backoff([sc_bad], {}, now_ts=1000.0)
            with self.assertRaises(ValueError):
                cr.build_reclaim_plan([sc_bad], _snap(20.0))

        # 2. Backward NTP clock jump clamps backoff_until_ts <= now + max_backoff_sec for BOTH present and absent scopes (CR-3, F-7).
        prev_ntp = {
            "tmux-spawn-edge.scope": {
                "ts": 5000.0, "reclaimed_bytes": 0, "refault_anon_pages": 100, "zswpin_pages": 50,
                "backoff_runs": 1, "backoff_until_ts": 5600.0,
            },
            "tmux-spawn-exited.scope": {
                "ts": 5000.0, "reclaimed_bytes": 0, "refault_anon_pages": 100, "zswpin_pages": 50,
                "backoff_runs": 2, "backoff_until_ts": 100000.0,
            },
        }
        sk_ntp, st_ntp = cr.evaluate_refault_backoff(
            [sc_ok], prev_ntp, now_ts=1000.0, base_backoff_sec=600.0, max_backoff_sec=1800.0,
        )
        self.assertIn("tmux-spawn-edge.scope", sk_ntp)
        self.assertNotIn("tmux-spawn-exited.scope", sk_ntp)
        self.assertEqual(st_ntp["tmux-spawn-edge.scope"]["backoff_until_ts"], 2800.0)
        self.assertEqual(st_ntp["tmux-spawn-exited.scope"]["backoff_until_ts"], 2800.0)

        # 3. End-to-end real cgroupfs discovery -> evaluate_refault_backoff proving BOTH prefilter
        #    branches (is_self / <=keep_warm_mib AND protected_comms) emit stat_sampled=False while
        #    sampled scopes emit stat_sampled=True (CR-5, F-4).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = root / "app.slice"
            proc = root / "proc"
            app.mkdir()
            proc.mkdir()
            for pid_n, comm_s in ((5001, "zsh"), (5002, "zsh"), (5003, "python3"), (5004, "zsh")):
                (proc / str(pid_n)).mkdir()
                (proc / str(pid_n) / "comm").write_text(f"{comm_s}\n")
            _populate_scope(app / "tmux-spawn-small.scope", mem_bytes=64 * cr.MIB, anon_bytes=60 * cr.MIB, pids=(5001,))
            _populate_scope(app / "tmux-spawn-self.scope", mem_bytes=512 * cr.MIB, anon_bytes=500 * cr.MIB, pids=(5002,))
            _populate_scope(app / "tmux-spawn-prot.scope", mem_bytes=512 * cr.MIB, anon_bytes=500 * cr.MIB, pids=(5003,))
            _populate_scope(app / "tmux-spawn-elig.scope", mem_bytes=512 * cr.MIB, anon_bytes=500 * cr.MIB, pids=(5004,))
            (app / "tmux-spawn-elig.scope" / "memory.stat").write_text(
                f"anon {500 * cr.MIB}\nworkingset_refault_anon 12000\nzswpin 4000\n"
            )
            discovered = cr.discover_tmux_scopes(
                app, sample_sec=0.01, self_scope_name="/user.slice/tmux-spawn-self.scope",
                proc_root=proc, keep_warm_mib=96.0, protected_comms=("python3",),
            )
            by_name = {sc.name: sc for sc in discovered}
            self.assertFalse(by_name["tmux-spawn-small.scope"].stat_sampled)
            self.assertFalse(by_name["tmux-spawn-self.scope"].stat_sampled)
            self.assertFalse(by_name["tmux-spawn-prot.scope"].stat_sampled)
            self.assertTrue(by_name["tmux-spawn-elig.scope"].stat_sampled)
            self.assertEqual(by_name["tmux-spawn-elig.scope"].refault_anon_pages, 12000)
            self.assertEqual(by_name["tmux-spawn-elig.scope"].zswpin_pages, 4000)

            prev_disc = {
                name: {
                    "ts": 1000.0, "reclaimed_bytes": 200 * cr.MIB,
                    "refault_anon_pages": 9999, "zswpin_pages": 8888,
                    "backoff_runs": 2, "backoff_until_ts": 0.0,
                }
                for name in by_name
            }
            sk_disc, st_disc = cr.evaluate_refault_backoff(discovered, prev_disc, now_ts=5000.0, refault_window_sec=1800.0)
            self.assertEqual(sk_disc, frozenset())
            for pref_name in ("tmux-spawn-small.scope", "tmux-spawn-self.scope", "tmux-spawn-prot.scope"):
                self.assertEqual(st_disc[pref_name]["refault_anon_pages"], 9999, pref_name)
                self.assertEqual(st_disc[pref_name]["zswpin_pages"], 8888, pref_name)
                self.assertEqual(st_disc[pref_name]["backoff_runs"], 2, pref_name)
            self.assertEqual(st_disc["tmux-spawn-elig.scope"]["refault_anon_pages"], 12000)
            self.assertEqual(st_disc["tmux-spawn-elig.scope"]["zswpin_pages"], 4000)
            self.assertEqual(st_disc["tmux-spawn-elig.scope"]["backoff_runs"], 0)

        # 4. Unified exclusive lock in main() for --apply --state-file (CR-4, F-1a, F-1b, F-2, F-6):
        #    (a) Locked empty-plan run returns rc=1, locked=True, leaves state bytes untouched even when state WOULD mutate;
        #    (b) Non-empty --apply holds lock continuously across execute -> post-reclaim probe -> save (no split-lock window);
        #    (c) Real 2-process overlap cannot clobber Process A's saved state with Process B's stale state;
        #    (d) Symlinked or missing-parent --lock-file on empty-plan --apply --state-file fails closed with rc=2 + JSON errno.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock_p = root / "reclaim.lock"
            state_p = root / "state.json"
            prev_mut = {
                "tmux-spawn-edge.scope": {
                    "ts": 1.0, "reclaimed_bytes": 200 * cr.MIB,
                    "refault_anon_pages": 10000, "zswpin_pages": 5000,
                    "backoff_runs": 2, "backoff_until_ts": 0.0,
                }
            }
            cr.save_refault_state(state_p, prev_mut)
            orig_bytes = state_p.read_bytes()
            snap_low = cr.MemSnapshot(100 * cr.GIB, 20 * cr.GIB, 128 * cr.GIB, 100 * cr.GIB, 0.0)

            # (a) Contended lock with an empty-plan sampled scope whose stale record WOULD be reset if written unlocked.
            sc_busy_sampled = cr.ScopeInfo(
                "tmux-spawn-edge.scope", Path("/fake/e"), 512 * cr.MIB, 400 * cr.MIB, 0, 5.0, ("agy",), False, 0.0,
                100, 1.0, refault_anon_pages=100, zswpin_pages=50, stat_sampled=True,
            )
            self.assertEqual(cr.build_reclaim_plan([sc_busy_sampled], snap_low, trigger_mem_avail_pct=25.0)[0], [])
            with cr._reclaim_lock(lock_p):
                out_buf = io.StringIO()
                with (
                    mock.patch.object(cr, "read_mem_snapshot", return_value=snap_low),
                    mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc_busy_sampled]),
                    mock.patch("sys.stdout", out_buf),
                ):
                    rc = cr.main([
                        "--apply", "--json", "--trigger-mem-avail-pct", "25",
                        "--state-file", str(state_p), "--lock-file", str(lock_p),
                    ])
            self.assertEqual(rc, 1)
            payload = json.loads(out_buf.getvalue())
            self.assertTrue(payload["locked"])
            self.assertEqual(payload["results"], [])
            self.assertEqual(state_p.read_bytes(), orig_bytes)

            # (b) Real non-mocked execute_reclaim_plan(..., _lock_held=True) handoff: verifies no self-deadlock on flock,
            #     real chunked writes, continuous lock across post-reclaim probe & save, and clean lock release on return.
            proc_hold = root / "proc_hold"
            proc_hold.mkdir()
            meminfo_hold = root / "meminfo_hold"
            psi_hold = root / "psi_hold"
            _write_meminfo_atomic(meminfo_hold, 100 * cr.GIB, 20 * cr.GIB)
            psi_hold.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            s_dir = root / "tmux-spawn-hold.scope"
            _populate_scope(s_dir, mem_bytes=512 * cr.MIB, anon_bytes=400 * cr.MIB, cpu_usec=100)
            (s_dir / "memory.stat").write_text(f"anon {400 * cr.MIB}\nworkingset_refault_anon 222\nzswpin 111\n")
            sc_hold = cr.ScopeInfo(
                s_dir.name, s_dir, 512 * cr.MIB, 400 * cr.MIB, 0, 0.1, ("agy",), False, 0.0,
                100, time.monotonic() - 1.0, refault_anon_pages=100, zswpin_pages=50,
            )
            fake_res = [cr.ReclaimResult(s_dir.name, 200 * cr.MIB, 512 * cr.MIB, 312 * cr.MIB, 0, 200 * cr.MIB, "reclaimed", 0)]
            orig_exec = cr.execute_reclaim_plan
            orig_read_ref = cr._read_scope_refault_pages
            probe_checked = {"still_locked": False, "chunks_written": 0}

            def _exec_real_isolated(plan: list[cr.ReclaimPlanItem], **kw: object) -> list[cr.ReclaimResult]:
                kw["meminfo_path"] = meminfo_hold
                kw["psi_path"] = psi_hold
                kw["proc_root"] = proc_hold
                return orig_exec(plan, **kw)  # type: ignore[arg-type]

            def _sim_reclaim_write(sd: Path, data: bytes) -> None:
                chunk = int(data.decode("ascii").strip())
                cur = int((sd / "memory.current").read_text().strip())
                sw = int((sd / "memory.swap.current").read_text().strip())
                (sd / "memory.current").write_text(f"{max(0, cur - chunk)}\n")
                (sd / "memory.swap.current").write_text(f"{sw + chunk}\n")
                probe_checked["chunks_written"] += 1

            def _assert_locked_during_post_probe(txt: str) -> tuple[int, int]:
                try:
                    with cr._reclaim_lock(lock_p):
                        raise AssertionError("lock was released before post-reclaim probe and save_refault_state!")
                except cr.ReclaimLockError:
                    probe_checked["still_locked"] = True
                return orig_read_ref(txt)

            out_hold = io.StringIO()
            with (
                mock.patch.object(cr, "read_mem_snapshot", return_value=snap_low),
                mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc_hold]),
                mock.patch.object(cr, "execute_reclaim_plan", side_effect=_exec_real_isolated),
                mock.patch.object(cr, "_write_reclaim_nofollow", side_effect=_sim_reclaim_write),
                mock.patch.object(cr, "_read_scope_refault_pages", side_effect=_assert_locked_during_post_probe),
                mock.patch("sys.stdout", out_hold),
            ):
                rc_hold = cr.main([
                    "--apply", "--json", "--trigger-mem-avail-pct", "25",
                    "--state-file", str(state_p), "--lock-file", str(lock_p),
                ])
            self.assertEqual(rc_hold, 0)
            self.assertTrue(probe_checked["still_locked"])
            self.assertGreaterEqual(probe_checked["chunks_written"], 4)
            p_hold = json.loads(out_hold.getvalue())
            self.assertFalse(p_hold["locked"])
            self.assertEqual(p_hold["scope_ram_freed_mib"], 304.0)
            saved_hold = cr.load_refault_state(state_p)
            self.assertEqual(saved_hold[s_dir.name]["reclaimed_bytes"], 304 * cr.MIB)
            self.assertEqual(saved_hold[s_dir.name]["refault_anon_pages"], 222)
            # Lock must be cleanly released after main() returns.
            with cr._reclaim_lock(lock_p):
                pass

            # (c) Real 2-process overlap (fork + OS flock): Process B arrives while A holds lock and cannot clobber A's state.
            state_2p = root / "state_2p.json"
            lock_2p = root / "lock_2p.lock"
            cr.save_refault_state(state_2p, {})
            r_fd, w_fd = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(w_fd)
                os.read(r_fd, 1)  # Wait until parent is inside locked execute_reclaim_plan.
                os.close(r_fd)
                sc_empty = cr.ScopeInfo("tmux-spawn-empty.scope", root / "none", 64 * cr.MIB, 0, 0, 0.0, ("zsh",), False, 0.0, None, None, 0, 0, False)
                out_child = io.StringIO()
                with (
                    mock.patch.object(cr, "read_mem_snapshot", return_value=snap_low),
                    mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc_empty]),
                    mock.patch("sys.stdout", out_child),
                ):
                    rc_c = cr.main([
                        "--apply", "--json", "--trigger-mem-avail-pct", "25",
                        "--state-file", str(state_2p), "--lock-file", str(lock_2p),
                    ])
                os._exit(0 if (rc_c == 1 and json.loads(out_child.getvalue())["locked"] is True) else 99)
            os.close(r_fd)
            try:
                def _signal_then_reclaim(plan: list[cr.ReclaimPlanItem], **_kw: object) -> list[cr.ReclaimResult]:
                    os.write(w_fd, b"1")
                    os.close(w_fd)
                    time.sleep(0.15)
                    return fake_res

                out_parent = io.StringIO()
                with (
                    mock.patch.object(cr, "read_mem_snapshot", return_value=snap_low),
                    mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc_hold]),
                    mock.patch.object(cr, "execute_reclaim_plan", side_effect=_signal_then_reclaim),
                    mock.patch("sys.stdout", out_parent),
                ):
                    rc_p = cr.main([
                        "--apply", "--json", "--trigger-mem-avail-pct", "25",
                        "--state-file", str(state_2p), "--lock-file", str(lock_2p),
                    ])
                _, child_st = os.waitpid(pid, 0)
            except Exception:
                with contextlib.suppress(OSError):
                    os.close(w_fd)
                with contextlib.suppress(OSError):
                    os.waitpid(pid, 0)
                raise
            self.assertEqual(rc_p, 0)
            self.assertEqual(os.waitstatus_to_exitcode(child_st), 0)
            self.assertEqual(cr.load_refault_state(state_2p)[s_dir.name]["reclaimed_bytes"], 200 * cr.MIB)

            # (d) Symlinked and missing-parent --lock-file on empty-plan --apply --state-file fail closed (rc=2 + JSON errno).
            sym_l = root / "sym_empty.lock"
            sym_l.symlink_to(lock_p)
            sc_pref_only = cr.ScopeInfo(
                "tmux-spawn-pref.scope", root / "pref", 64 * cr.MIB, 0, 0, 0.0, ("zsh",), False, 0.0,
                None, None, 0, 0, False,
            )
            for bad_lock, want_err in ((sym_l, errno.ELOOP), (root / "missing_dir" / "x.lock", errno.ENOENT)):
                out_e, err_e = io.StringIO(), io.StringIO()
                with (
                    mock.patch.object(cr, "read_mem_snapshot", return_value=snap_low),
                    mock.patch.object(cr, "discover_tmux_scopes", return_value=[sc_pref_only]),
                    mock.patch("sys.stdout", out_e),
                    mock.patch("sys.stderr", err_e),
                ):
                    rc_e = cr.main([
                        "--apply", "--json", "--trigger-mem-avail-pct", "25",
                        "--state-file", str(state_p), "--lock-file", str(bad_lock),
                    ])
                self.assertEqual(rc_e, 2)
                e_data = json.loads(out_e.getvalue())
                self.assertEqual(e_data["errno"], want_err)
                self.assertEqual(e_data["mode"], "apply")
                self.assertNotIn("Traceback", err_e.getvalue())

        # 5. Deterministic 300-trace stateful property fuzzer verified against an EXACT independent
        #    reference oracle + non-vacuity branch-activation counters.
        def _oracle_eval(
            scopes_in: list[cr.ScopeInfo],
            prev_st: dict[str, dict[str, float | int]],
            *,
            now_v: float,
            bounce_pct_v: float,
            base_b_v: float,
            max_b_v: float,
            win_s_v: float,
            counters_map: dict[str, int],
        ) -> tuple[frozenset[str], dict[str, dict[str, float | int]]]:
            present_names = {s.name for s in scopes_in}
            exp_st = {k: dict(v) for k, v in prev_st.items()}
            for k, e in exp_st.items():
                u = float(e.get("backoff_until_ts", 0.0))
                if u > now_v + max_b_v:
                    e["backoff_until_ts"] = now_v + max_b_v
                    if k in present_names:
                        counters_map["ntp_clamps_present"] += 1
                    else:
                        counters_map["ntp_clamps_absent"] += 1
            exp_sk: set[str] = set()
            for sc in scopes_in:
                e = exp_st.get(sc.name)
                if not e:
                    continue
                if float(e.get("backoff_until_ts", 0.0)) > now_v:
                    exp_sk.add(sc.name)
                    continue
                if not sc.stat_sampled:
                    counters_map["unsampled_preservations"] += 1
                    continue
                rec_b = int(e.get("reclaimed_bytes", 0))
                prev_ts = float(e.get("ts", 0.0))
                if rec_b > 0 and prev_ts > 0.0 and (now_v - prev_ts) == win_s_v:
                    counters_map["dt_eq_window_hits"] += 1
                if rec_b > 0 and prev_ts > 0.0 and (now_v - prev_ts) > win_s_v:
                    counters_map["window_expiries"] += 1
                    e["reclaimed_bytes"] = 0
                    e["backoff_runs"] = 0
                    e["backoff_until_ts"] = 0.0
                    e["refault_anon_pages"] = sc.refault_anon_pages
                    e["zswpin_pages"] = sc.zswpin_pages
                    e["ts"] = now_v
                    continue
                if rec_b > 0:
                    prev_ref = int(e.get("refault_anon_pages", 0))
                    prev_zsw = int(e.get("zswpin_pages", 0))
                    if sc.refault_anon_pages < prev_ref or sc.zswpin_pages < prev_zsw:
                        counters_map["counter_resets"] += 1
                    dr = max(0, sc.refault_anon_pages - prev_ref)
                    dz = max(0, sc.zswpin_pages - prev_zsw)
                    b_max = max(dr, dz) * cr.PAGE_SIZE
                    b_sum = (dr + dz) * cr.PAGE_SIZE
                    if b_max * 100.0 < rec_b * bounce_pct_v and b_sum * 100.0 >= rec_b * bounce_pct_v:
                        counters_map["max_vs_sum_distinguished"] += 1
                    if b_max > 0 and b_max * 100.0 >= rec_b * bounce_pct_v:
                        runs = min(int(e.get("backoff_runs", 0)) + 1, 6)
                        cd = min(base_b_v * (2.0 ** (runs - 1)), max_b_v)
                        e["backoff_runs"] = runs
                        e["backoff_until_ts"] = now_v + cd
                        e["reclaimed_bytes"] = 0
                        e["refault_anon_pages"] = sc.refault_anon_pages
                        e["zswpin_pages"] = sc.zswpin_pages
                        e["ts"] = now_v
                        exp_sk.add(sc.name)
                        counters_map["bounces"] += 1
                        if runs >= 2:
                            counters_map["escalations"] += 1
                    else:
                        e["backoff_runs"] = 0
                        e["backoff_until_ts"] = 0.0
            return frozenset(exp_sk), exp_st

        def _oracle_plan(
            scopes_in: list[cr.ScopeInfo],
            snap_in: cr.MemSnapshot,
            *,
            trig_pct_v: float | None,
            scope_pct_v: float,
            backed_off_v: frozenset[str],
            counters_map: dict[str, int],
        ) -> tuple[list[tuple[str, int]], int]:
            min_swap_b = int(cr.DEFAULT_MIN_SWAP_FREE_GIB * cr.GIB)
            swap_hr_v = max(0, snap_in.swap_free_bytes - min_swap_b)
            if trig_pct_v is not None:
                avail_pct = (snap_in.mem_available_bytes * 100.0 / snap_in.mem_total_bytes) if snap_in.mem_total_bytes > 0 else 0.0
                if avail_pct >= trig_pct_v:
                    counters_map["trigger_skips"] += 1
                    return [], swap_hr_v
            if snap_in.psi_some_avg10 >= cr.DEFAULT_MAX_PSI_AVG10:
                return [], swap_hr_v
            keep_b = int(cr.DEFAULT_KEEP_WARM_MIB * cr.MIB)
            min_anon_b = int(cr.DEFAULT_MIN_ANON_MIB * cr.MIB)
            rem = min(int(cr.DEFAULT_MAX_RECLAIM_GIB * cr.GIB), swap_hr_v)
            elig = [
                s for s in scopes_in
                if not s.is_self and s.name not in backed_off_v
                and s.cpu_pct <= cr.DEFAULT_IDLE_CPU_PCT
                and s.psi_some_avg10 < cr.DEFAULT_MAX_PSI_AVG10
                and s.anon_bytes >= min_anon_b and s.mem_current_bytes > keep_b
            ]
            elig.sort(key=lambda s: s.anon_bytes, reverse=True)
            out_plan: list[tuple[str, int]] = []
            for s in elig:
                if rem < cr.MIN_RECLAIM_BYTES:
                    break
                cap = ((max(0, min(s.anon_bytes, s.mem_current_bytes) - keep_b)) // cr.PAGE_SIZE) * cr.PAGE_SIZE
                if scope_pct_v < 100.0:
                    cap = min(cap, (int(s.anon_bytes * (scope_pct_v / 100.0)) // cr.PAGE_SIZE) * cr.PAGE_SIZE)
                req = (min(cap, rem) // cr.PAGE_SIZE) * cr.PAGE_SIZE
                if req >= cr.MIN_RECLAIM_BYTES:
                    out_plan.append((s.name, req))
                    rem -= req
            if out_plan:
                counters_map["plans_nonempty"] += 1
            return out_plan, swap_hr_v

        rng = random.Random(20261207)
        counters = {
            "bounces": 0, "escalations": 0, "max_vs_sum_distinguished": 0,
            "dt_eq_window_hits": 0, "window_expiries": 0,
            "ntp_clamps_present": 0, "ntp_clamps_absent": 0,
            "unsampled_preservations": 0, "counter_resets": 0,
            "plans_nonempty": 0, "trigger_skips": 0,
        }
        for trial in range(300):
            base_b = rng.choice([60.0, 300.0, 600.0])
            max_b = rng.choice([base_b, base_b * 4.0, base_b * 16.0])
            win_s = rng.choice([600.0, 1800.0])
            bounce_pct = rng.choice([5.0, 25.0, 50.0, 100.0])
            scope_pct = rng.choice([10.0, 25.0, 50.0, 100.0])
            trig_pct = rng.choice([None, 20.0, 35.0])
            now = 10_000.0
            state: dict[str, dict[str, float | int]] = {}
            ref_cnt = {"s0": 1000, "s1": 500}
            zsw_cnt = {"s0": 800, "s1": 400}

            for step in range(10):
                dt = rng.choice([-2500.0, -300.0, 0.0, 120.0, win_s, win_s + 1.0])
                now = max(100.0, now + dt)
                for sid in ("s0", "s1"):
                    if rng.random() < 0.15:
                        ref_cnt[sid] = rng.randint(0, 200)
                        zsw_cnt[sid] = rng.randint(0, 200)
                    else:
                        # Include moderate deltas (~3k-12k pages) so max-vs-sum boundary is frequently crossed.
                        ref_cnt[sid] += rng.choice([0, rng.randint(2000, 12000), rng.randint(15000, 40000)])
                        zsw_cnt[sid] += rng.choice([0, rng.randint(2000, 12000), rng.randint(15000, 40000)])

                scopes = []
                for sid in ("s0", "s1"):
                    if rng.random() < 0.12:
                        # Scope temporarily absent/exited so absent-scope NTP clamping is exercised.
                        continue
                    anon = rng.choice([64, 160, 400, 1024]) * cr.MIB
                    mem = anon + rng.choice([0, 32, 64]) * cr.MIB
                    sampled = rng.random() > 0.15
                    scopes.append(cr.ScopeInfo(
                        f"tmux-spawn-{sid}.scope", Path(f"/fake/{sid}"),
                        mem, anon if sampled else 0, 0, rng.choice([0.1, 0.4, 2.0]),
                        ("agy",), False, rng.choice([0.0, 0.2, 2.5]),
                        100 if sampled else None, 1.0 if sampled else None,
                        ref_cnt[sid] if sampled else 0, zsw_cnt[sid] if sampled else 0, sampled,
                    ))

                exp_skipped, exp_state = _oracle_eval(
                    scopes, state, now_v=now, bounce_pct_v=bounce_pct,
                    base_b_v=base_b, max_b_v=max_b, win_s_v=win_s, counters_map=counters,
                )
                skipped, new_state = cr.evaluate_refault_backoff(
                    scopes, state, now_ts=now, refault_bounce_pct=bounce_pct,
                    base_backoff_sec=base_b, max_backoff_sec=max_b, refault_window_sec=win_s,
                )
                self.assertEqual(skipped, exp_skipped, f"trial={trial} step={step}: skipped mismatch")
                self.assertEqual(new_state, exp_state, f"trial={trial} step={step}: state mismatch")

                mem_avail = rng.choice([10, 22, 50, 90]) * cr.GIB
                snap = cr.MemSnapshot(100 * cr.GIB, mem_avail, 128 * cr.GIB, rng.choice([2, 20, 80]) * cr.GIB, rng.choice([0.0, 0.5, 2.0]))
                exp_plan, exp_swap_hr = _oracle_plan(
                    scopes, snap, trig_pct_v=trig_pct, scope_pct_v=scope_pct,
                    backed_off_v=exp_skipped, counters_map=counters,
                )
                plan, swap_hr = cr.build_reclaim_plan(
                    scopes, snap, trigger_mem_avail_pct=trig_pct,
                    max_scope_reclaim_pct=scope_pct, backoff_scopes=skipped,
                )
                self.assertEqual(swap_hr, exp_swap_hr, f"trial={trial} step={step}: swap_hr mismatch")
                self.assertEqual([(it.scope.name, it.request_bytes) for it in plan], exp_plan, f"trial={trial} step={step}: plan mismatch")

                for it in plan:
                    new_state[it.scope.name] = {
                        "ts": now,
                        "reclaimed_bytes": it.request_bytes,
                        "refault_anon_pages": it.scope.refault_anon_pages,
                        "zswpin_pages": it.scope.zswpin_pages,
                        "backoff_runs": int(new_state.get(it.scope.name, {}).get("backoff_runs", 0)),
                        "backoff_until_ts": 0.0,
                    }
                state = new_state

        # Non-vacuity gate: every critical branch must have executed across the 300 traces.
        for key, count in counters.items():
            self.assertGreater(count, 0, f"vacuous property fuzzer: branch counter {key!r} never fired!")


def dataclasses_replace_path(sc: cr.ScopeInfo, new_path: Path) -> cr.ScopeInfo:
    return cr.ScopeInfo(
        sc.name, new_path, sc.mem_current_bytes, sc.anon_bytes, sc.swap_current_bytes,
        sc.cpu_pct, sc.comms, sc.is_self, sc.psi_some_avg10, sc.cpu_usage_usec, sc.cpu_sample_mono,
    )


if __name__ == "__main__":
    unittest.main()
