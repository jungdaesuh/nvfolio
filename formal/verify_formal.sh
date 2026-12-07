#!/usr/bin/env bash
# Deterministic TLC formal-verification & anti-vacuity regression gate for nvfolio.
# Verifies positive safety/liveness proofs (Wave 1A NextGen, Wave 2 BidirMove, Wave 2 Recovery/Hole/Ghost/Heap)
# and negative counterexample regressions (CE-1..CE-5, CE-13, H6, W2 WP_ASYNC/L1.5, M1, B2, B3, M6, F1, F5, Maj1).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Locate tla2tools.jar cleanly (no network downloads).
TLC_JAR="${TLC_JAR:-}"
if [[ -z "$TLC_JAR" ]]; then
    for cand in \
        "$HOME/.local/share/statechart/tla2tools.jar" \
        "/usr/share/java/tla2tools.jar" \
        "/opt/tla/tla2tools.jar"; do
        if [[ -f "$cand" ]]; then
            TLC_JAR="$cand"
            break
        fi
    done
fi
if [[ -z "$TLC_JAR" || ! -f "$TLC_JAR" ]]; then
    echo "ERROR: tla2tools.jar not found. Set TLC_JAR=/path/to/tla2tools.jar" >&2
    exit 2
fi
if ! command -v java >/dev/null 2>&1; then
    echo "ERROR: java not found in PATH" >&2
    exit 2
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/nvfolio_tlc.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

WORKERS="${TLC_WORKERS:-8}"
PASSED=0
FAILED=0
EXPECTED_TOTAL=44

run_tlc() {
    local spec="$1"
    local cfg="$2"
    local workers="$3"
    local log_file="$4"
    local meta_dir="$WORK_DIR/meta_$(basename "$cfg" .cfg)_$$"
    mkdir -p "$meta_dir"
    set +e
    java -XX:+UseParallelGC -cp "$TLC_JAR" tlc2.TLC \
        -workers "$workers" \
        -metadir "$meta_dir" \
        -config "$SCRIPT_DIR/$cfg" \
        "$SCRIPT_DIR/$spec" >"$log_file" 2>&1
    local rc=$?
    set -e
    return "$rc"
}

extract_stats() {
    local log_file="$1"
    local states depth
    states="$(grep -E '^[0-9]+ states generated,' "$log_file" | tail -n 1 || true)"
    depth="$(grep -E '^The depth of the complete state graph search is' "$log_file" | tail -n 1 || true)"
    if [[ -n "$states" ]]; then
        printf '%s' "$states"
        if [[ -n "$depth" ]]; then
            printf ' | %s' "$depth"
        fi
    else
        printf '(no summary line)'
    fi
}

check_positive() {
    local label="$1"
    local spec="$2"
    local cfg="$3"
    local workers="$4"
    local log_file="$WORK_DIR/${label}.log"

    if run_tlc "$spec" "$cfg" "$workers" "$log_file"; then
        if grep -q "Model checking completed. No error has been found." "$log_file"; then
            printf "  [PASS] %-40s (%s)\n" "$label" "$(extract_stats "$log_file")"
            PASSED=$((PASSED + 1))
            return 0
        fi
    fi
    printf "  [FAIL] %-40s (expected 0 errors!)\n" "$label" >&2
    tail -n 30 "$log_file" >&2
    FAILED=$((FAILED + 1))
    return 1
}

check_negative() {
    local label="$1"
    local spec="$2"
    local cfg="$3"
    local workers="$4"
    local expected_pattern="$5"
    local log_file="$WORK_DIR/${label}.log"

    if run_tlc "$spec" "$cfg" "$workers" "$log_file"; then
        printf "  [FAIL] %-40s (VACUOUS: passed instead of failing '%s'!)\n" "$label" "$expected_pattern" >&2
        FAILED=$((FAILED + 1))
        return 1
    fi
    if grep -Fq "$expected_pattern" "$log_file"; then
        printf "  [PASS] %-40s (caught '%s' | %s)\n" "$label" "$expected_pattern" "$(extract_stats "$log_file")"
        PASSED=$((PASSED + 1))
        return 0
    fi
    printf "  [FAIL] %-40s (failed, but NOT with expected '%s'!)\n" "$label" "$expected_pattern" >&2
    tail -n 30 "$log_file" >&2
    FAILED=$((FAILED + 1))
    return 1
}

echo "=== nvfolio Formal Verification Gate (TLC: $TLC_JAR, workers=$WORKERS) ==="
echo "--- Positive Protocol Proofs (v2: PG_CLEANING + direct-dirty + bounded pool + errors) ---"
check_positive "nextgen_1app_safety_liveness" \
    "MemTierNextGen_EnforceAtomic.tla" "MemTierNextGen_1app_liveness.cfg" 4
check_positive "nextgen_2apps_safety_errors" \
    "MemTierNextGen_EnforceAtomic.tla" "MemTierNextGen_2apps_safety.cfg" "$WORKERS"
check_positive "wb_reserve_1_deadlock_free" \
    "ce2_pool_starvation.tla" "ce2_with_reserve.cfg" 1

echo "--- Positive Protocol Proofs (Wave 2: Bidir UFFDIO_MOVE + VAES + L1.5 zpool + K-shard) ---"
check_positive "wave2_bidir_1app_liveness" \
    "MemTierWave2_BidirMove.tla" "MemTierWave2_cap3_1app_liveness.cfg" 4
check_positive "wave2_bidir_2apps_safety_errors" \
    "MemTierWave2_BidirMove.tla" "MemTierWave2_cap3_2apps.cfg" "$WORKERS"

echo "--- Positive Protocol Proofs (Wave 2 Recovery: M1 + B2/B3 + M6 + F1 Hole + F5 Ghost + Maj1 Heap) ---"
check_positive "wave2_recovery_1app_liveness" \
    "MemTierWave2_Recovery.tla" "MemTierWave2_Recovery_1app_liveness.cfg" 4
check_positive "wave2_recovery_2apps_safety" \
    "MemTierWave2_Recovery.tla" "MemTierWave2_Recovery_2apps_safety.cfg" "$WORKERS"

echo "--- Positive Protocol Proofs (Phase 1 v0.1.1: GhostWP + CopyAsyncWB + Nvfoliod + SwapMigration) ---"
check_positive "arena_ghost_l15_fixed" \
    "ArenaGhostL15Persistence.tla" "ArenaGhostL15_fixed.cfg" "$WORKERS"
check_positive "arena_copy_async_wb_fixed" \
    "ArenaCopyAsyncWB.tla" "ArenaCopyAsyncWB_fixed.cfg" "$WORKERS"
check_positive "ghost_writable_loss_fixed" \
    "GhostWritableLoss.tla" "GhostWritableLoss_fixed.cfg" 4
check_positive "nvfoliod_lifecycle_fixed" \
    "NvfoliodLifecycleFixed.tla" "NvfoliodLifecycleFixed.cfg" 4
check_positive "swap_migration_fixed" \
    "SwapMigrationFixed.tla" "SwapMigrationFixed.cfg" 4

echo "--- Positive Protocol Proofs (Phase 4: Split Batch-Prefetch + Dynamic Multi-Shard Credit Lending) ---"
check_positive "arena_batch_prefetch_and_lending_fixed" \
    "ArenaBatchPrefetch.tla" "ArenaBatchPrefetch_fixed.cfg" "$WORKERS"

echo "--- Positive Protocol Proofs (nvfolio-cuda: Per-Slot Stream-ID Release, Flush Serialization, HOL Isolation) ---"
check_positive "cuda_pool_release_1slot_conc_fixed" \
    "CudaPoolRelease.tla" "CudaPoolRelease_fixed_1slot_conc.cfg" "$WORKERS"
check_positive "cuda_pool_release_2slot_hol_fixed" \
    "CudaPoolRelease.tla" "CudaPoolRelease_fixed_2slot_hol.cfg" "$WORKERS"

echo "--- Negative Anti-Vacuity Regression Proofs (every known bug MUST fail!) ---"
check_negative "neg_ce1_zombie_evicting" \
    "ce1_zombie_evicting.tla" "ce1_zombie.cfg" 1 \
    "Error: Invariant EvictingImpliesWbInFlight is violated."
check_negative "neg_ce1_ce3_dram_budget_breach" \
    "ce1_zombie_evicting.tla" "ce1_budget.cfg" 1 \
    "Error: Invariant DramBudgetHeld is violated."
check_negative "neg_ce1_evict_all_stuck" \
    "ce1_zombie_evicting.tla" "ce1_evictall.cfg" 1 \
    "Error: Invariant EvictAllNeverStuck is violated."
check_negative "neg_h6_wb_reserve_0_deadlock" \
    "ce2_pool_starvation.tla" "ce2_no_reserve.cfg" 1 \
    "Error: Deadlock reached."
check_negative "neg_ce5_wp_rollback_stuck" \
    "ce3_wp_rollback_and_destroy.tla" "ce3_wp.cfg" 1 \
    "Error: Invariant DirtyImpliesNotWp is violated."
check_negative "neg_ce2_destroy_dirty_loss" \
    "ce3_wp_rollback_and_destroy.tla" "ce3_destroy.cfg" 1 \
    "Error: Invariant PersistOnDestroy is violated."
check_negative "neg_ce13_mt_wp_starvation" \
    "ce4_multithread_wp_starvation.tla" "ce4_multithread_wp_starvation.cfg" 4 \
    "Error: Temporal properties were violated."
check_negative "neg_w2_wp_async_move_toctou" \
    "ce5_wp_async_and_l15_vaes_traps.tla" "ce5_wp_async.cfg" 1 \
    "Error: Invariant NoLostWrites is violated."
check_negative "neg_w2_l15_vaes_dirty_loss" \
    "ce5_wp_async_and_l15_vaes_traps.tla" "ce5_l15_vaes.cfg" 1 \
    "Error: Invariant NoLostWrites is violated."
check_negative "neg_w2_l15_reentrancy_bug" \
    "MemTierWave2_Recovery.tla" "ce6_w2_m1_reentrancy.cfg" 1 \
    "Error: Invariant NoLostWrites is violated."
check_negative "neg_w2_rb_failed_evict_livelock" \
    "MemTierWave2_Recovery.tla" "ce6_w2_b2_evict_rb_livelock.cfg" 1 \
    "Error: Invariant NoResidentGhostLivelock is violated."
check_negative "neg_w2_rb_failed_rescue_drop" \
    "MemTierWave2_Recovery.tla" "ce6_w2_b3_rescue_rb_drop.cfg" 1 \
    "Error: Invariant NoLostWrites is violated."
check_negative "neg_w2_m6_persist_rescue_drop" \
    "MemTierWave2_Recovery.tla" "ce6_w2_m6_persist_drop.cfg" 1 \
    "Error: Invariant NoLostWrites is violated."
check_negative "neg_w2_f1_hole_evict_livelock" \
    "MemTierWave2_Recovery.tla" "ce6_w2_hole_evict_livelock.cfg" 1 \
    "Error: Deadlock reached."
check_negative "neg_w2_f5_ghost_untracked" \
    "MemTierWave2_Recovery.tla" "ce6_w2_ghost_budget_breach.cfg" 1 \
    "Error: Invariant NoOrphanedGhost is violated."
check_negative "neg_w2_maj1_heap_oom_silent_loss" \
    "MemTierWave2_Recovery.tla" "ce6_w2_heap_oom_silent_loss.cfg" 1 \
    "Error: Invariant NoLostWrites is violated."
check_negative "neg_w2_sticky_loss_clean_exit" \
    "MemTierWave2_Recovery.tla" "neg_w2_sticky_loss_clean_exit.cfg" 1 \
    "Error: Invariant CleanFlushSafe is violated."
check_negative "neg_c1_arena_ghost_l15_loss" \
    "ArenaGhostL15Persistence.tla" "ArenaGhostL15_current.cfg" "$WORKERS" \
    "Error: Invariant NoSilentDataCorruption is violated."
check_negative "neg_m1_arena_copy_async_wb" \
    "ArenaCopyAsyncWB.tla" "ArenaCopyAsyncWB_current.cfg" "$WORKERS" \
    "Error: Invariant NoSilentDataCorruption is violated."
check_negative "neg_c1_ghost_writable_loss" \
    "GhostWritableLoss.tla" "GhostWritableLoss_buggy.cfg" 1 \
    "Error: Invariant GhostMustBeWriteProtected is violated."
check_negative "neg_m15_nvfoliod_lifecycle" \
    "NvfoliodLifecycle.tla" "NvfoliodLifecycle.cfg" 1 \
    "Error: Invariant NeverDemoteDisallowedVMA is violated."
check_negative "neg_c2_swap_migration_crash" \
    "SwapMigrationCrashRecovery.tla" "SwapMigrationCrashRecovery.cfg" 1 \
    "Error: Invariant NoMissingOptBackupLockout is violated."
check_negative "neg_p4_direct_budget_transfer_breach" \
    "ArenaBatchPrefetch.tla" "ArenaBatchPrefetch_buggy_budget.cfg" 1 \
    "Error: Invariant GlobalDramBudgetHeld is violated."
check_negative "neg_p4_batch_destroy_hang" \
    "ArenaBatchPrefetch.tla" "ArenaBatchPrefetch_buggy_destroy.cfg" 1 \
    "Error: Deadlock reached."
check_negative "neg_cuda_n5_per_thread_handle_alias" \
    "CudaPoolRelease.tla" "CudaPoolRelease_buggy_handle_alias.cfg" 4 \
    "Error: Invariant NoInFlightReaderClobbered is violated."
check_negative "neg_cuda_n1_shared_fence_hol_stall" \
    "CudaPoolRelease.tla" "CudaPoolRelease_buggy_shared_fence.cfg" 4 \
    "Error: Invariant NoCrossSlotHolStall is violated."
check_negative "neg_cuda_f2_flush_clears_pinned_dirty" \
    "CudaPoolRelease.tla" "CudaPoolRelease_buggy_flush_pin.cfg" 4 \
    "Error: Invariant NoLostDirtyWrite is violated."
check_negative "neg_cuda_c1_err_drop_wait_events" \
    "CudaPoolRelease.tla" "CudaPoolRelease_buggy_err_drop_wait.cfg" 4 \
    "Error: Invariant NoInFlightReaderClobbered is violated."
check_negative "neg_cuda_n6_concurrent_flush_theft" \
    "CudaPoolRelease.tla" "CudaPoolRelease_buggy_concurrent_flush.cfg" 4 \
    "Error: Invariant NoStaleWriteback is violated."

LEAN_BIN_EXPLICIT="${LEAN_BIN:-}"
LEAN_BIN="$LEAN_BIN_EXPLICIT"
if [[ -n "$LEAN_BIN" ]]; then
    if resolved="$(command -v -- "$LEAN_BIN" 2>/dev/null)" && [[ -x "$resolved" ]]; then
        LEAN_BIN="$resolved"
    else
        echo "ERROR: LEAN_BIN='$LEAN_BIN_EXPLICIT' not found or not executable" >&2
        exit 2
    fi
else
    if command -v lean >/dev/null 2>&1; then
        LEAN_BIN="$(command -v lean)"
    elif [[ -x "$HOME/.elan/bin/lean" ]]; then
        LEAN_BIN="$HOME/.elan/bin/lean"
    fi
fi
shopt -s nullglob
LEAN_FILES=("$SCRIPT_DIR"/lean/*.lean)
shopt -u nullglob
if [[ "${#LEAN_FILES[@]}" -gt 0 ]]; then
    if [[ -n "$LEAN_BIN" && -x "$LEAN_BIN" ]]; then
        echo "--- Machine-Checked Lean 4 Proofs ($("$LEAN_BIN" --version | head -n 1)) ---"
        for lean_file in "${LEAN_FILES[@]}"; do
            EXPECTED_TOTAL=$((EXPECTED_TOTAL + 1))
            lean_base="$(basename "$lean_file" .lean)"
            LEAN_LOG="$WORK_DIR/lean_${lean_base}.log"
            set +e
            "$LEAN_BIN" -DwarningAsError=true "$lean_file" >"$LEAN_LOG" 2>&1
            lean_rc=$?
            set -e
            # Verify: (1) zero warnings/sorry via -DwarningAsError=true, (2) no custom `axiom` or
            # `native_decide` in Lean source, (3) every `theorem` has a `#print axioms` check, and
            # (4) only standard axioms {propext, Classical.choice, Quot.sound} appear.
            axiom_check_ok=1
            thm_count=0
            if [[ "$lean_rc" -eq 0 ]]; then
                thm_count="$(grep -cE "does not depend on any axioms|depends on axioms:" "$LEAN_LOG" || true)"
                if [[ "$thm_count" -lt 1 ]]; then
                    axiom_check_ok=0
                elif ! python3 - "$lean_file" "$LEAN_LOG" "$thm_count" <<'PY'
import re, sys

def strip_lean_comments(src: str) -> str:
    out = []
    i, n, depth = 0, len(src), 0
    while i < n:
        if depth == 0 and src[i:i+2] == "--":
            j = src.find("\n", i)
            i = n if j == -1 else j
        elif src[i:i+2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i:i+2] == "-/":
            depth -= 1
            i += 2
        elif depth == 0:
            out.append(src[i])
            i += 1
        else:
            i += 1
    return "".join(out)

allowed = {"propext", "Classical.choice", "Quot.sound"}
lean_src = strip_lean_comments(open(sys.argv[1], "r", encoding="utf-8").read())
log_txt = open(sys.argv[2], "r", encoding="utf-8").read()
printed_n = int(sys.argv[3])

if re.search(r"(?m)^\s*(?:private\s+|protected\s+)?axiom\b", lean_src):
    sys.stderr.write("Disallowed custom axiom declaration in Lean source\n")
    sys.exit(1)
if re.search(r"\bnative_decide\b", lean_src):
    sys.stderr.write("Disallowed native_decide in Lean source\n")
    sys.exit(1)
declared_thms = len(re.findall(r"(?m)^\s*(?:private\s+|protected\s+)?theorem\b", lean_src))
if declared_thms < 1 or printed_n < declared_thms:
    sys.stderr.write(f"Incomplete #print axioms coverage: printed={printed_n} < declared={declared_thms}\n")
    sys.exit(1)
if re.search(r"\bsorryAx\b", log_txt):
    sys.stderr.write("sorryAx found in Lean axiom output\n")
    sys.exit(1)
for m in re.finditer(r"depends on axioms:\s*\[([^\]]*)\]", log_txt):
    axioms = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
    if not axioms.issubset(allowed):
        sys.stderr.write(f"Disallowed axioms: {sorted(axioms - allowed)}\n")
        sys.exit(1)
PY
                then
                    axiom_check_ok=0
                fi
            fi
            if [[ "$lean_rc" -eq 0 && "$axiom_check_ok" -eq 1 ]]; then
                printf "  [PASS] %-40s (%d theorems, standard axioms only, -DwarningAsError)\n" "lean4_${lean_base}" "$thm_count"
                PASSED=$((PASSED + 1))
            else
                printf "  [FAIL] %-40s (Lean 4 proof failed, warning/sorry, or disallowed axiom!)\n" "lean4_${lean_base}" >&2
                cat "$LEAN_LOG" >&2
                FAILED=$((FAILED + 1))
            fi
        done
    else
        echo "--- Lean 4 Proofs: skipped (lean not found in PATH or ~/.elan/bin) ---"
    fi
fi

echo "=== Formal Gate Summary: evaluated=$((PASSED + FAILED))/$EXPECTED_TOTAL passed=$PASSED failed=$FAILED ==="
if [[ "$FAILED" -ne 0 || "$PASSED" -ne "$EXPECTED_TOTAL" ]]; then
    exit 1
fi
exit 0
