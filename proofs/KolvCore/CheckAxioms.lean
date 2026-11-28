/-
  KolvCore.CheckAxioms: Automated axiom audit ensuring every theorem in KolvCore
  depends strictly on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`)
  with zero `sorryAx` or custom unproven axioms.
-/

import Lean
import KolvCore

open Lean

private def allowedAxioms : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

private def auditedTheorems : List Name :=
  [
    `KolvCore.rcKind_bits_roundtrip,
    `KolvCore.unpackKind_packHeader,
    `KolvCore.unpackFlags_packHeader,
    `KolvCore.unpackRc_packHeader,
    `KolvCore.immortal_never_unique,
    `KolvCore.immortal_dec_false,
    `KolvCore.saturated_inc_stable,
    `KolvCore.unique_dec_frees,
    `KolvCore.bundle_dispatch_deterministic,
    `KolvCore.lookupBundleArm_unique,
    `KolvCore.well_typed_non_borrow_result,
    `KolvCore.second_class_borrow_no_escape,
    `KolvCore.single_shot_handler_lexical,
    `KolvCore.esc_closure_value_only_capture,
    `KolvCore.relPosOf_disjoint,
    `KolvCore.disjoint_paths_preserve_active,
    `KolvCore.shared_in_reads_commute,
    `KolvCore.inout_excludes_foreign_write,
    `KolvCore.reachable_lt,
    `KolvCore.acyclic_no_cycle,
    `KolvCore.alloc_preserves_acyclic,
    `KolvCore.dup_preserves_rc_balanced,
    `KolvCore.drop_preserves_rc_balanced,
    `KolvCore.perceus_garbage_free,
    `KolvCore.fip_zero_fresh_allocs,
    `KolvCore.dps_zero_temp_alloc,
    `KolvCore.defer_runs_at_lexical_exit,
    `KolvCore.no_non_atomic_rc_data_race,
    `KolvCore.capsule_lock_return_detach_sound,
    `KolvCore.local_inc_preserves_drf,
    `KolvCore.reprC_pod_zero_rc,
    `KolvCore.reprC_pod_fields_owned,
    `KolvCore.esc_closure_env_preserves_acyclic,
    `KolvCore.dyn_box_preserves_acyclic
  ]

def main : IO Unit := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `KolvCore }] {}
  let ctx : Core.Context := { fileName := "<axiom-audit>", fileMap := default }
  let mut failed := false
  for thm in auditedTheorems do
    if !env.contains thm then
      IO.eprintln s!"FAIL: missing audited theorem {thm}"
      failed := true
      continue
    let st : Core.State := { env := env }
    let (axioms, _) ← Core.CoreM.toIO (collectAxioms thm) ctx st
    let bad := axioms.filter fun ax => !allowedAxioms.contains ax
    if !bad.isEmpty then
      IO.eprintln s!"FAIL: {thm} depends on disallowed axioms: {bad.toList}"
      failed := true
  if failed then
    IO.Process.exit 1
  IO.println s!"AXIOM_AUDIT_PASSED ({auditedTheorems.length} theorems verified, zero sorry)"
