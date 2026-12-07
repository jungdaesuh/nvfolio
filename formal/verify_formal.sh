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
EXPECTED_TOTAL=37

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

echo "=== Formal Gate Summary: evaluated=$((PASSED + FAILED))/$EXPECTED_TOTAL passed=$PASSED failed=$FAILED ==="
if [[ "$FAILED" -ne 0 || "$PASSED" -ne "$EXPECTED_TOTAL" ]]; then
    exit 1
fi
exit 0
