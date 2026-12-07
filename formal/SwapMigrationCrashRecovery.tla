---- MODULE SwapMigrationCrashRecovery ----
EXTENDS Integers

\* Faithful TLA+ crash-and-rollback model of:
\*   ops/swap-migration/apply_swap_migration.sh
\*   ops/swap-migration/rollback_swap_migration.sh
\* Splits distinct rollback lockout causes into named terminal phases so `statechart`
\* emits the exact shortest counterexample path for EVERY distinct defect!

VARIABLES
    phase,
    hasOptHostFiles,
    swapfileAlias,
    zswapComp,
    zramActive,
    partState,
    applyStage,
    rbStage,
    sfState,
    rootFreeGiB

vars == <<phase, hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

SwapDemandGiB == 48

TerminalPhases == {
    "rb_done",
    "blocked_active_unlink",
    "blocked_missing_opt_backup",
    "blocked_step2_root_space",
    "blocked_step4_stage_space",
    "blocked_step4_unformatted"
}

ActiveSwapCapGiB ==
    (IF zramActive THEN 32 ELSE 0)
    + (IF partState = "swap_active" THEN 64 ELSE 0)
    + (IF applyStage /= "none" THEN 40 ELSE 0)
    + (IF rbStage THEN 48 ELSE 0)
    + (CASE sfState = "active_32_fmt" -> 32
         [] sfState = "unlinked_while_active" -> 32
         [] sfState = "active_64_fmt" -> 64
         [] OTHER -> 0)

Init ==
    /\ phase = "ready"
    /\ hasOptHostFiles \in BOOLEAN
    /\ swapfileAlias \in BOOLEAN
    /\ zswapComp = "lz4"
    /\ zramActive = TRUE
    /\ partState = "raw"
    /\ applyStage = "none"
    /\ rbStage = FALSE
    /\ sfState = "active_32_fmt"
    /\ rootFreeGiB \in {110, 120}

\* --- apply_swap_migration.sh Stages 0..7 ---

ApplyStage0Backup ==
    /\ phase = "ready"
    /\ rootFreeGiB >= 110
    /\ partState = "raw"
    /\ phase' = "a_s0_backed_up"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

ApplyStage1CreateStage ==
    /\ phase = "a_s0_backed_up"
    /\ applyStage = "none"
    /\ rootFreeGiB >= 40
    /\ phase' = "a_s1_staged"
    /\ applyStage' = "active_empty"
    /\ rootFreeGiB' = rootFreeGiB - 40
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, rbStage, sfState>>

ApplyStage2ConfigureZswap ==
    /\ phase = "a_s1_staged"
    /\ phase' = "a_s2_zswap"
    /\ zswapComp' = "zstd"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

ApplyStage3EvacResetZram ==
    /\ phase = "a_s2_zswap"
    /\ applyStage = "active_empty"
    /\ phase' = "a_s3_zram_off"
    /\ zramActive' = FALSE
    /\ applyStage' = "active_used"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, partState, rbStage, sfState, rootFreeGiB>>

ApplyStage4ActivatePartition ==
    /\ phase = "a_s3_zram_off"
    /\ partState = "raw"
    /\ phase' = "a_s4_part_on"
    /\ partState' = "swap_active"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, applyStage, rbStage, sfState, rootFreeGiB>>

ApplyStage5RebuildCanonical ==
    /\ phase = "a_s4_part_on"
    /\ ~swapfileAlias
    /\ sfState = "active_32_fmt"
    /\ rootFreeGiB + 32 >= 64
    /\ phase' = "a_s5_sf_rebuilt"
    /\ sfState' = "active_64_fmt"
    /\ rootFreeGiB' = rootFreeGiB + 32 - 64
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage>>

ApplyStage5UnlinkActiveAlias ==
    /\ phase = "a_s4_part_on"
    /\ swapfileAlias
    /\ sfState = "active_32_fmt"
    /\ phase' = "blocked_active_unlink"
    /\ sfState' = "unlinked_while_active"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, rootFreeGiB>>

ApplyStage6And7Finish ==
    /\ phase = "a_s5_sf_rebuilt"
    /\ partState = "swap_active"
    /\ sfState = "active_64_fmt"
    /\ phase' = "a_done"
    /\ applyStage' = "none"
    /\ rootFreeGiB' = rootFreeGiB + 40
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, rbStage, sfState>>

CrashDuringApply ==
    /\ phase \in {"a_s0_backed_up", "a_s1_staged", "a_s2_zswap", "a_s3_zram_off", "a_s4_part_on", "a_s5_sf_rebuilt"}
    /\ phase' = "aborted"
    /\ IF applyStage /= "none" /\ (applyStage = "active_empty" \/ partState = "swap_active")
       THEN /\ applyStage' = "none"
            /\ rootFreeGiB' = rootFreeGiB + 40
       ELSE /\ UNCHANGED <<applyStage, rootFreeGiB>>
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, rbStage, sfState>>

\* --- rollback_swap_migration.sh Steps 0..5 ---

RollbackStep0Pass ==
    /\ phase \in {"aborted", "a_done", "rb_aborted"}
    /\ hasOptHostFiles
    /\ phase' = "rb_s0_checked"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

RollbackStep0MissingOptBackupLockout ==
    /\ phase \in {"aborted", "a_done", "rb_aborted"}
    /\ ~hasOptHostFiles
    /\ phase' = "blocked_missing_opt_backup"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

RollbackStep1RestoreZswap ==
    /\ phase = "rb_s0_checked"
    /\ phase' = "rb_s1_zswap"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

RollbackStep2CleanApplyStageOk ==
    /\ phase = "rb_s1_zswap"
    /\ (applyStage = "none"
        \/ applyStage = "active_empty"
        \/ partState = "swap_active"
        \/ zramActive
        \/ rbStage
        \/ rootFreeGiB >= 80)
    /\ phase' = "rb_s2_stage_clean"
    /\ rbStage' = (IF applyStage = "active_used" /\ ~zramActive /\ partState /= "swap_active" THEN TRUE ELSE rbStage)
    /\ rootFreeGiB' = rootFreeGiB
        - (IF applyStage = "active_used" /\ ~zramActive /\ partState /= "swap_active" /\ ~rbStage THEN 48 ELSE 0)
        + (IF applyStage /= "none" THEN 40 ELSE 0)
    /\ applyStage' = "none"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, sfState>>

RollbackStep2RootSpaceLockout ==
    /\ phase = "rb_s1_zswap"
    /\ applyStage = "active_used"
    /\ ~zramActive
    /\ partState /= "swap_active"
    /\ ~rbStage
    /\ rootFreeGiB < 80
    /\ phase' = "blocked_step2_root_space"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

RollbackStep3RestoreZram ==
    /\ phase = "rb_s2_stage_clean"
    /\ phase' = "rb_s3_zram_on"
    /\ partState' = "raw"
    /\ zramActive' = TRUE
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, applyStage, rbStage, sfState, rootFreeGiB>>

RollbackStep4StageSpaceLockout ==
    /\ phase = "rb_s3_zram_on"
    /\ sfState = "active_64_fmt"
    /\ ~rbStage
    /\ rootFreeGiB < 80
    /\ phase' = "blocked_step4_stage_space"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

RollbackStep4Fallocate32G ==
    /\ phase = "rb_s3_zram_on"
    /\ sfState = "active_64_fmt"
    /\ (rbStage \/ rootFreeGiB >= 80)
    /\ phase' = "rb_s4_sf_alloc"
    /\ rbStage' = TRUE
    /\ sfState' = "alloc_32_unfmt"
    /\ rootFreeGiB' = rootFreeGiB - (IF rbStage THEN 0 ELSE 48) + 64 - 32
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage>>

RollbackStep4MkswapSwaponAndDrainStage ==
    /\ phase = "rb_s4_sf_alloc"
    /\ sfState = "alloc_32_unfmt"
    /\ phase' = "rb_done"
    /\ sfState' = "active_32_fmt"
    /\ rbStage' = FALSE
    /\ rootFreeGiB' = rootFreeGiB + (IF rbStage THEN 48 ELSE 0)
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage>>

RollbackStep4AlreadyValid32G ==
    /\ phase = "rb_s3_zram_on"
    /\ sfState = "active_32_fmt"
    /\ phase' = "rb_done"
    /\ rbStage' = FALSE
    /\ rootFreeGiB' = rootFreeGiB + (IF rbStage THEN 48 ELSE 0)
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, sfState>>

RollbackStep4Unformatted32GLockout ==
    /\ phase = "rb_s3_zram_on"
    /\ sfState = "alloc_32_unfmt"
    /\ phase' = "blocked_step4_unformatted"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

CrashDuringRollback ==
    /\ phase \in {"rb_s0_checked", "rb_s1_zswap", "rb_s2_stage_clean", "rb_s3_zram_on", "rb_s4_sf_alloc"}
    /\ phase' = "rb_aborted"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

Done ==
    /\ phase \in TerminalPhases
    /\ UNCHANGED vars

Next ==
    \/ ApplyStage0Backup
    \/ ApplyStage1CreateStage
    \/ ApplyStage2ConfigureZswap
    \/ ApplyStage3EvacResetZram
    \/ ApplyStage4ActivatePartition
    \/ ApplyStage5RebuildCanonical
    \/ ApplyStage5UnlinkActiveAlias
    \/ ApplyStage6And7Finish
    \/ CrashDuringApply
    \/ RollbackStep0Pass
    \/ RollbackStep0MissingOptBackupLockout
    \/ RollbackStep1RestoreZswap
    \/ RollbackStep2CleanApplyStageOk
    \/ RollbackStep2RootSpaceLockout
    \/ RollbackStep3RestoreZram
    \/ RollbackStep4StageSpaceLockout
    \/ RollbackStep4Fallocate32G
    \/ RollbackStep4MkswapSwaponAndDrainStage
    \/ RollbackStep4AlreadyValid32G
    \/ RollbackStep4Unformatted32GLockout
    \/ CrashDuringRollback
    \/ Done

Spec == Init /\ [][Next]_vars

NeverWipeMountedOrActiveSwap   == partState /= "wiped_bad"
NeverZeroSwapUnderPressure     == ActiveSwapCapGiB >= SwapDemandGiB
NeverUnlinkActiveSwap          == sfState /= "unlinked_while_active"
NoMissingOptBackupLockout      == phase /= "blocked_missing_opt_backup"
NoStep2RootSpaceLockout        == phase /= "blocked_step2_root_space"
NoStep4StageSpaceLockout       == phase /= "blocked_step4_stage_space"
NoStep4UnformattedRetryLockout == phase /= "blocked_step4_unformatted"
RollbackRestoresOriginalState  ==
    (phase = "rb_done") =>
        /\ zramActive = TRUE
        /\ partState = "raw"
        /\ sfState = "active_32_fmt"
        /\ applyStage = "none"
        /\ rbStage = FALSE
        /\ zswapComp = "lz4"
====
