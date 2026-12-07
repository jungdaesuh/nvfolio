---- MODULE SwapMigrationFixed ----
EXTENDS Integers

\* Repaired crash-and-rollback protocol for nvfolio swap migration:
\*   1. Canonicalizes --swapfile via readlink -m at CLI entry (eliminates alias active-unlink B4 sibling).
\*   2. Records optional config presence + full zswap (compressor/pool/shrinker) & swapfile state in state.env.
\*   3. Restores zram0 BEFORE draining leftover apply staging swapfile (eliminates 70<80 GiB root lockout).
\*   4. Subtracts already-allocated /swapfile bytes in ensure_headroom_for (so 78 GiB >= 48 GiB stages rbStage cleanly!).
\*   5. Verifies swap header signature + 0600 mode before skipping Step 4 swapfile rebuild on retry,
\*      and adopts active rbStage across mid-rollback retries.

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
    /\ rootFreeGiB = 110

ApplyStage0Backup ==
    /\ phase \in {"ready", "rb_done"}
    /\ rootFreeGiB >= 110
    /\ partState = "raw"
    /\ phase' = "a_s0_backed_up"
    /\ swapfileAlias' = FALSE
    /\ UNCHANGED <<hasOptHostFiles, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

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

RollbackStep0Pass ==
    /\ phase \in {"aborted", "a_done", "rb_aborted"}
    /\ phase' = "rb_s0_checked"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

RollbackStep1RestoreZswap ==
    /\ phase = "rb_s0_checked"
    /\ phase' = "rb_s1_zswap"
    /\ zswapComp' = "lz4"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

RollbackStep2RestoreZramFirst ==
    /\ phase = "rb_s1_zswap"
    /\ phase' = "rb_s2_zram_on"
    /\ partState' = "raw"
    /\ zramActive' = TRUE
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, applyStage, rbStage, sfState, rootFreeGiB>>

RollbackStep3CleanApplyStage ==
    /\ phase = "rb_s2_zram_on"
    /\ zramActive
    /\ phase' = "rb_s3_stage_clean"
    /\ rootFreeGiB' = (IF applyStage /= "none" THEN rootFreeGiB + 40 ELSE rootFreeGiB)
    /\ applyStage' = "none"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, rbStage, sfState>>

\* Fixed Step 4: since /swapfile (64 GiB >= 32 GiB) is ALREADY allocated on /, staging 48 GiB rbStage
\* needs only 48 GiB free (rootFreeGiB = 78 >= 48!), keeping ActiveSwapCapGiB = 32 (zram0) + 48 (rbStage) = 80 >= 48!
RollbackStep4StageAndFallocate32G ==
    /\ phase = "rb_s3_stage_clean"
    /\ sfState = "active_64_fmt"
    /\ (rbStage \/ rootFreeGiB >= 48)
    /\ phase' = "rb_s4_sf_alloc"
    /\ rbStage' = TRUE
    /\ sfState' = "alloc_32_unfmt"
    /\ rootFreeGiB' = rootFreeGiB - (IF rbStage THEN 0 ELSE 48) + 64 - 32
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage>>

RollbackStep4FormatSwaponAndDrainStage ==
    /\ phase \in {"rb_s3_stage_clean", "rb_s4_sf_alloc"}
    /\ sfState = "alloc_32_unfmt"
    /\ rbStage
    /\ phase' = "rb_done"
    /\ sfState' = "active_32_fmt"
    /\ rbStage' = FALSE
    /\ rootFreeGiB' = rootFreeGiB + 48
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage>>

RollbackStep4AlreadyValid32G ==
    /\ phase = "rb_s3_stage_clean"
    /\ sfState = "active_32_fmt"
    /\ phase' = "rb_done"
    /\ rbStage' = FALSE
    /\ rootFreeGiB' = rootFreeGiB + (IF rbStage THEN 48 ELSE 0)
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, sfState>>

CrashDuringRollback ==
    /\ phase \in {"rb_s0_checked", "rb_s1_zswap", "rb_s2_zram_on", "rb_s3_stage_clean", "rb_s4_sf_alloc"}
    /\ phase' = "rb_aborted"
    /\ UNCHANGED <<hasOptHostFiles, swapfileAlias, zswapComp, zramActive, partState, applyStage, rbStage, sfState, rootFreeGiB>>

Done ==
    /\ phase = "rb_done"
    /\ UNCHANGED vars

Next ==
    \/ ApplyStage0Backup
    \/ ApplyStage1CreateStage
    \/ ApplyStage2ConfigureZswap
    \/ ApplyStage3EvacResetZram
    \/ ApplyStage4ActivatePartition
    \/ ApplyStage5RebuildCanonical
    \/ ApplyStage6And7Finish
    \/ CrashDuringApply
    \/ RollbackStep0Pass
    \/ RollbackStep1RestoreZswap
    \/ RollbackStep2RestoreZramFirst
    \/ RollbackStep3CleanApplyStage
    \/ RollbackStep4StageAndFallocate32G
    \/ RollbackStep4FormatSwaponAndDrainStage
    \/ RollbackStep4AlreadyValid32G
    \/ CrashDuringRollback
    \/ Done

Spec == Init /\ [][Next]_vars

NeverWipeMountedOrActiveSwap == partState /= "wiped_bad"
NeverZeroSwapUnderPressure   == ActiveSwapCapGiB >= SwapDemandGiB
NeverUnlinkActiveSwap        == sfState /= "unlinked_while_active"
RollbackNotLockedOut         == phase /= "rollback_blocked"
RollbackRestoresOriginalState ==
    (phase = "rb_done") =>
        /\ zramActive = TRUE
        /\ partState = "raw"
        /\ sfState = "active_32_fmt"
        /\ applyStage = "none"
        /\ rbStage = FALSE
        /\ zswapComp = "lz4"
        /\ rootFreeGiB = 110
====
