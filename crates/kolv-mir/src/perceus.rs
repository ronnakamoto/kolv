//! Lobster static borrow/ownership inference, Perceus drop-guided reuse, and `Capsule` detach guards.

use kolv_cap::CapsuleReturnKind;
use kolv_span::Span;
use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir::{
    BlockId, ExternalFnSummary, InstKind, LocalKind, LocalSlot, MirBlock, MirFn, MirInst,
    MirModule, ParamOwnership, PassTag, Provenance, Terminator, ValueId, local_kind_of,
};
use crate::verify::{collect_inst_uses, collect_term_uses, compute_dominators, compute_preds};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OwnershipState {
    Unboxed,
    Borrowed,
    OwnedUnique,
}

/// Executes Lobster ownership inference, Perceus `Reset`/`Reuse` fusion, and `DetachIfShared`.
pub fn run_lobster_and_perceus(module: &mut MirModule) {
    run_lobster_and_perceus_with_summaries(module, &[]);
}

/// Executes Perceus & Lobster passes informed by cross-module `.ksum` callee summaries.
pub fn run_lobster_and_perceus_with_summaries(
    module: &mut MirModule,
    external: &[ExternalFnSummary],
) {
    let structs = module.structs.clone();
    let ext_map: FxHashMap<&str, &ExternalFnSummary> =
        external.iter().map(|s| (s.fn_name.as_str(), s)).collect();
    for f in &mut module.functions {
        apply_external_call_ownerships(f, &ext_map);
        process_fn(f, &structs);
    }
}

fn apply_external_call_ownerships(f: &mut MirFn, ext_map: &FxHashMap<&str, &ExternalFnSummary>) {
    if ext_map.is_empty() {
        return;
    }
    for bb in &mut f.blocks {
        for inst in &mut bb.insts {
            if let InstKind::CallDirect { callee, args } = &mut inst.kind
                && let Some(ext) = ext_map.get(callee.as_str())
            {
                for (i, (mode, _)) in args.iter_mut().enumerate() {
                    if let Some(&summary_mode) = ext.param_ownerships.get(i) {
                        *mode = summary_mode;
                    }
                }
                if ext.reads_only || ext.is_fip {
                    inst.origin = Provenance::new(
                        PassTag::Perceus,
                        format!("cross-module `{callee}` summary elision"),
                    );
                }
            }
        }
    }
}

fn process_fn(f: &mut MirFn, structs: &FxHashMap<String, Vec<(String, Ty)>>) {
    fuse_drop_guided_reuse(f);
    insert_capsule_detaches(f);
    insert_perceus_rc(f, structs);
}

fn fuse_drop_guided_reuse(f: &mut MirFn) {
    let take_vals = collect_take_values(f);
    if take_vals.is_empty() {
        return;
    }

    // Map each SwitchTag arm block -> (scrutinee value, matched tag) when scrutinee is unique take.
    let mut switch_targets: FxHashMap<crate::ir::BlockId, (ValueId, String)> = FxHashMap::default();
    for bb in &f.blocks {
        if let Terminator::SwitchTag {
            scrutinee, arms, ..
        } = &bb.term
            && take_vals.contains(scrutinee)
        {
            for (tag, arm_bb) in arms {
                switch_targets.insert(*arm_bb, (*scrutinee, tag.clone()));
            }
        }
    }

    for bidx in 0..f.blocks.len() {
        let bid = f.blocks[bidx].id;
        let Some((scrutinee, ctor)) = switch_targets.get(&bid).cloned() else {
            continue;
        };
        let old = std::mem::take(&mut f.blocks[bidx].insts);
        f.blocks[bidx].insts = rewrite_reuse_in_block(old, &mut f.value_types, scrutinee, &ctor);
    }
}

fn collect_take_values(f: &MirFn) -> FxHashSet<ValueId> {
    let take_slots: FxHashSet<_> = f
        .params
        .iter()
        .filter(|p| p.ownership == ParamOwnership::OwnedTake)
        .map(|p| p.slot)
        .collect();
    if take_slots.is_empty() {
        return FxHashSet::default();
    }

    let mut take_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &f.blocks {
        for &(pv, _) in &bb.params {
            take_vals.insert(pv);
        }
        for inst in &bb.insts {
            let Some(res) = inst.result else {
                continue;
            };
            let is_take_derived = matches!(inst.kind, InstKind::LoadLocal(slot) if take_slots.contains(&slot))
                || matches!(inst.kind, InstKind::FieldProj { base, .. } | InstKind::Copy(base) if take_vals.contains(&base));
            if is_take_derived {
                take_vals.insert(res);
            }
        }
    }
    take_vals
}

fn rewrite_reuse_in_block(
    old: Vec<MirInst>,
    value_types: &mut Vec<Ty>,
    scrutinee: ValueId,
    ctor: &str,
) -> Vec<MirInst> {
    let mut rewritten = Vec::with_capacity(old.len() + 1);
    let mut fused_once = false;
    for inst in old {
        if !fused_once
            && let InstKind::AllocEnum {
                enum_name,
                variant,
                fields,
            } = inst.kind.clone()
        {
            let tok_ty = Ty::Named {
                name: "ReuseToken".to_owned(),
                args: Vec::new(),
            };
            let tok = ValueId(value_types.len() as u32);
            value_types.push(tok_ty.clone());
            rewritten.push(MirInst {
                result: Some(tok),
                ty: tok_ty,
                kind: InstKind::Reset {
                    scrutinee,
                    ctor: ctor.to_owned(),
                },
                span: inst.span,
                origin: Provenance::new(PassTag::Perceus, "drop-guided Reset for in-place reuse"),
            });
            rewritten.push(MirInst {
                result: inst.result,
                ty: inst.ty,
                kind: InstKind::Reuse {
                    token: tok,
                    enum_name,
                    variant,
                    fields,
                },
                span: inst.span,
                origin: Provenance::new(PassTag::Perceus, "in-place constructor Reuse"),
            });
            fused_once = true;
        } else {
            rewritten.push(inst);
        }
    }
    rewritten
}

fn insert_capsule_detaches(f: &mut MirFn) {
    let mut need_detach: FxHashSet<ValueId> = FxHashSet::default();
    for &(val, kind) in &f.capsule_exit_meta {
        if kind == CapsuleReturnKind::CowDetachRequired {
            need_detach.insert(val);
        }
    }
    if need_detach.is_empty() {
        return;
    }

    for bb in &mut f.blocks {
        let mut out = Vec::with_capacity(bb.insts.len() + 1);
        for inst in std::mem::take(&mut bb.insts) {
            let res = inst.result;
            let ty = inst.ty.clone();
            let span = inst.span;
            out.push(inst);
            if let Some(v) = res
                && need_detach.contains(&v)
            {
                out.push(MirInst {
                    result: None,
                    ty,
                    kind: InstKind::DetachIfShared { value: v },
                    span,
                    origin: Provenance::new(
                        PassTag::Capsule,
                        "COW detach guard crossing out of Capsule.lock",
                    ),
                });
            }
        }
        bb.insts = out;
    }
}

struct RcRewriteCtx<'a> {
    is_fip: bool,
    value_states: &'a [OwnershipState],
    owned_consume_counts: &'a FxHashMap<ValueId, usize>,
    escaped_vals: &'a FxHashSet<ValueId>,
    live_past_end: &'a FxHashSet<ValueId>,
    non_take_loaded_vals: &'a FxHashSet<ValueId>,
    structs: &'a FxHashMap<String, Vec<(String, Ty)>>,
    value_types: &'a [Ty],
}

fn insert_perceus_rc(f: &mut MirFn, structs: &FxHashMap<String, Vec<(String, Ty)>>) {
    let value_states = classify_ownership_states(f, structs);
    let (owned_consume_counts, escaped_vals) = collect_consumed_and_escaped(f, &value_states);
    let live_past_end = collect_live_past_block_end(f);
    let slot_copies = collect_slot_alias_copies(f, structs);
    let non_take_loaded_vals = collect_non_take_loaded_values(f);

    let value_types = f.value_types.clone();
    let ctx = RcRewriteCtx {
        is_fip: f.is_fip,
        value_states: &value_states,
        owned_consume_counts: &owned_consume_counts,
        escaped_vals: &escaped_vals,
        live_past_end: &live_past_end,
        non_take_loaded_vals: &non_take_loaded_vals,
        structs,
        value_types: &value_types,
    };
    for bb in &mut f.blocks {
        rewrite_block_rc(bb, &ctx);
        insert_slot_copy_incs(bb, &slot_copies);
    }
    if f.is_closure {
        insert_closure_env_return_incs(f, structs);
    }
    if !f.is_fip {
        insert_switch_scrutinee_drops(f, &value_states, &escaped_vals, structs);
        insert_owned_local_drops(f, structs);
    }
}

fn insert_closure_env_return_incs(f: &mut MirFn, structs: &FxHashMap<String, Vec<(String, Ty)>>) {
    let mut env_loaded = FxHashSet::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let (Some(res), InstKind::ClosureEnvLoad { .. }) = (inst.result, &inst.kind) {
                env_loaded.insert(res);
            }
        }
    }
    if env_loaded.is_empty() {
        return;
    }
    for bb in &mut f.blocks {
        if let Terminator::Return(Some(rv)) = bb.term
            && env_loaded.contains(&rv)
        {
            let ty = f
                .value_types
                .get(rv.0 as usize)
                .cloned()
                .unwrap_or(Ty::Error);
            let lk = local_kind_of(&ty, structs);
            if is_droppable_kind(lk) {
                let rc_kind = if lk == LocalKind::SharedAtomic {
                    InstKind::RcIncAtomic(rv)
                } else {
                    InstKind::RcIncLocal(rv)
                };
                let span = bb
                    .insts
                    .last()
                    .map_or_else(|| Span::empty(kolv_span::FileId(0), 0), |i| i.span);
                bb.insts.push(MirInst {
                    result: None,
                    ty,
                    kind: rc_kind,
                    span,
                    origin: Provenance::new(PassTag::Perceus, "retain returned closure capture"),
                });
            }
        }
    }
}

fn is_droppable_kind(kind: LocalKind) -> bool {
    matches!(
        kind,
        LocalKind::BoxedAcyclic | LocalKind::CowContainer | LocalKind::SharedAtomic
    )
}

fn compute_reachable_flags(f: &MirFn) -> Vec<bool> {
    let mut reachable = vec![false; f.blocks.len()];
    let mut stack = vec![f.entry];
    while let Some(bid) = stack.pop() {
        let idx = bid.0 as usize;
        if idx >= reachable.len() || reachable[idx] {
            continue;
        }
        reachable[idx] = true;
        match &f.blocks[idx].term {
            Terminator::Goto { target, .. } => stack.push(*target),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                stack.push(*then_bb);
                stack.push(*else_bb);
            }
            Terminator::SwitchTag {
                arms, default_bb, ..
            } => {
                for (_, abb) in arms {
                    stack.push(*abb);
                }
                if let Some(dbb) = default_bb {
                    stack.push(*dbb);
                }
            }
            Terminator::DeferEdge {
                body_bb,
                cleanup_bb,
                resume_bb,
            } => {
                stack.push(*body_bb);
                stack.push(*cleanup_bb);
                stack.push(*resume_bb);
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
    reachable
}

fn is_fresh_owning_producer(f: &MirFn, val: ValueId) -> bool {
    let mut defs: FxHashMap<ValueId, &InstKind> = FxHashMap::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let Some(res) = inst.result {
                defs.insert(res, &inst.kind);
            }
        }
    }
    let mut cur = val;
    let mut seen = FxHashSet::default();
    while seen.insert(cur) {
        let Some(kind) = defs.get(&cur).copied() else {
            return false;
        };
        match kind {
            InstKind::Copy(inner) => cur = *inner,
            InstKind::AllocStruct { .. }
            | InstKind::AllocEnum { .. }
            | InstKind::Reuse { .. }
            | InstKind::CallDirect { .. }
            | InstKind::CallClosure { .. }
            | InstKind::CallDynTrait { .. }
            | InstKind::MakeClosure { is_esc: true, .. }
            | InstKind::MakeDynObject { .. } => return true,
            _ => return false,
        }
    }
    false
}

fn collect_slot_alias_values(
    f: &MirFn,
    slot: LocalSlot,
    stored_val: ValueId,
) -> FxHashSet<ValueId> {
    let mut slot_vals = FxHashSet::default();
    slot_vals.insert(stored_val);
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let (Some(res), InstKind::LoadLocal(s)) = (inst.result, &inst.kind)
                && *s == slot
            {
                slot_vals.insert(res);
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let (Some(res), InstKind::Copy(src)) = (inst.result, &inst.kind)
                    && slot_vals.contains(src)
                    && slot_vals.insert(res)
                {
                    changed = true;
                }
            }
        }
    }
    slot_vals
}

fn slot_escapes_or_consumed(
    f: &MirFn,
    slot: LocalSlot,
    slot_vals: &FxHashSet<ValueId>,
    structs: &FxHashMap<String, Vec<(String, Ty)>>,
) -> bool {
    for bb in &f.blocks {
        for inst in &bb.insts {
            let escaped = match &inst.kind {
                InstKind::CallDirect { args, .. } | InstKind::CallClosure { args, .. } => {
                    args.iter().any(|&(mode, av)| {
                        slot_vals.contains(&av)
                            && (mode == ParamOwnership::OwnedTake
                                || local_kind_of(&inst.ty, structs) == LocalKind::CapsuleHandle)
                    })
                }
                InstKind::CallDynTrait { receiver, args, .. } => {
                    slot_vals.contains(receiver)
                        || args.iter().any(|&(mode, av)| {
                            slot_vals.contains(&av)
                                && (mode == ParamOwnership::OwnedTake
                                    || local_kind_of(&inst.ty, structs) == LocalKind::CapsuleHandle)
                        })
                }
                InstKind::AllocStruct { fields, .. } => {
                    fields.iter().any(|(_, fv)| slot_vals.contains(fv))
                }
                InstKind::AllocEnum { fields, .. } | InstKind::Reuse { fields, .. } => {
                    fields.iter().any(|fv| slot_vals.contains(fv))
                }
                InstKind::DestWrite { value, .. }
                | InstKind::ClosureEnvStore { value, .. }
                | InstKind::LexicalHandlerPush { value, .. } => slot_vals.contains(value),
                InstKind::Reset { scrutinee, .. } => slot_vals.contains(scrutinee),
                InstKind::StoreLocal(other, val) => *other != slot && slot_vals.contains(val),
                InstKind::RcDecLocal(v) | InstKind::RcDecAtomic(v) => slot_vals.contains(v),
                InstKind::FieldProj { base, .. } | InstKind::IndexProj { base, .. } => {
                    slot_vals.contains(base)
                        && local_kind_of(&inst.ty, structs) != LocalKind::Unboxed
                        && inst.result.is_some_and(|rv| projected_val_escapes(f, rv))
                }
                _ => false,
            };
            if escaped {
                return true;
            }
        }
        match &bb.term {
            Terminator::Return(Some(v)) if slot_vals.contains(v) => return true,
            Terminator::Goto { args, .. } if args.iter().any(|a| slot_vals.contains(a)) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn projected_val_escapes(f: &MirFn, root: ValueId) -> bool {
    let mut aliases = FxHashSet::default();
    aliases.insert(root);
    let mut changed = true;
    while changed {
        changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let (Some(res), InstKind::Copy(src)) = (inst.result, &inst.kind)
                    && aliases.contains(src)
                    && aliases.insert(res)
                {
                    changed = true;
                }
            }
        }
    }
    for bb in &f.blocks {
        for inst in &bb.insts {
            let escaped = match &inst.kind {
                InstKind::StoreLocal(_, v)
                | InstKind::MakeDynObject { value: v, .. }
                | InstKind::DestWrite { value: v, .. }
                | InstKind::ClosureEnvStore { value: v, .. }
                | InstKind::LexicalHandlerPush { value: v, .. } => aliases.contains(v),
                InstKind::AllocStruct { fields, .. } => {
                    fields.iter().any(|(_, v)| aliases.contains(v))
                }
                InstKind::AllocEnum { fields, .. }
                | InstKind::Reuse { fields, .. }
                | InstKind::MakeClosure {
                    is_esc: true,
                    captures: fields,
                    ..
                } => fields.iter().any(|v| aliases.contains(v)),
                InstKind::CallDirect { args, .. }
                | InstKind::CallClosure { args, .. }
                | InstKind::CallDynTrait { args, .. } => args
                    .iter()
                    .any(|&(mode, av)| mode == ParamOwnership::OwnedTake && aliases.contains(&av)),
                _ => false,
            };
            if escaped {
                return true;
            }
        }
        match &bb.term {
            Terminator::Return(Some(v)) if aliases.contains(v) => return true,
            Terminator::Goto { args, .. } if args.iter().any(|a| aliases.contains(a)) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn insert_owned_local_drops(f: &mut MirFn, structs: &FxHashMap<String, Vec<(String, Ty)>>) {
    let param_slots: FxHashSet<LocalSlot> = f.params.iter().map(|p| p.slot).collect();
    let reachable = compute_reachable_flags(f);
    let preds = compute_preds(f);
    let doms = compute_dominators(f, &preds);
    let locals = f.locals.clone();

    for info in locals.iter().rev() {
        if param_slots.contains(&info.slot) {
            continue;
        }
        let kind = local_kind_of(&info.ty, structs);
        if !is_droppable_kind(kind) {
            continue;
        }

        let mut stores = Vec::new();
        for bb in &f.blocks {
            if !reachable[bb.id.0 as usize] {
                continue;
            }
            for inst in &bb.insts {
                if let InstKind::StoreLocal(s, val) = &inst.kind
                    && *s == info.slot
                {
                    stores.push((bb.id, *val));
                }
            }
        }
        if stores.len() != 1 {
            continue;
        }
        let (store_bid, stored_val) = stores[0];
        if !is_fresh_owning_producer(f, stored_val) {
            continue;
        }
        let slot_vals = collect_slot_alias_values(f, info.slot, stored_val);
        if slot_escapes_or_consumed(f, info.slot, &slot_vals, structs) {
            continue;
        }

        for bidx in 0..f.blocks.len() {
            let bb = &f.blocks[bidx];
            if !reachable[bidx]
                || bb.is_defer_cleanup
                || !matches!(bb.term, Terminator::Return(_))
                || !doms[bidx].contains(&store_bid)
            {
                continue;
            }
            let span = f.blocks[bidx]
                .insts
                .last()
                .map_or_else(|| Span::empty(kolv_span::FileId(0), 0), |i| i.span);
            let drop_v = ValueId(f.value_types.len() as u32);
            f.value_types.push(info.ty.clone());
            f.blocks[bidx].insts.push(MirInst {
                result: Some(drop_v),
                ty: info.ty.clone(),
                kind: InstKind::LoadLocal(info.slot),
                span,
                origin: Provenance::new(PassTag::Perceus, "load owned local slot for scope drop"),
            });
            let dec = if kind == LocalKind::SharedAtomic {
                InstKind::RcDecAtomic(drop_v)
            } else {
                InstKind::RcDecLocal(drop_v)
            };
            f.blocks[bidx].insts.push(MirInst {
                result: None,
                ty: info.ty.clone(),
                kind: dec,
                span,
                origin: Provenance::new(PassTag::Perceus, "drop owned local slot on return"),
            });
        }
    }
}

fn collect_live_past_block_end(f: &MirFn) -> FxHashSet<ValueId> {
    let mut def_block: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    for bb in &f.blocks {
        for &(pv, _) in &bb.params {
            def_block.insert(pv, bb.id);
        }
        for inst in &bb.insts {
            if let Some(res) = inst.result {
                def_block.insert(res, bb.id);
            }
        }
    }

    let mut live_past_end = FxHashSet::default();
    let mut uses = Vec::new();
    for bb in &f.blocks {
        uses.clear();
        collect_term_uses(&bb.term, &mut uses);
        live_past_end.extend(uses.iter().copied());
        for inst in &bb.insts {
            uses.clear();
            collect_inst_uses(&inst.kind, &mut uses);
            for &u in &uses {
                if def_block.get(&u) != Some(&bb.id) {
                    live_past_end.insert(u);
                }
            }
        }
    }
    live_past_end
}

fn insert_switch_scrutinee_drops(
    f: &mut MirFn,
    value_states: &[OwnershipState],
    escaped_vals: &FxHashSet<ValueId>,
    structs: &FxHashMap<String, Vec<(String, Ty)>>,
) {
    let candidates = collect_switch_scrutinee_candidates(f, value_states, escaped_vals, structs);
    let mut uses = Vec::new();
    for (def_bid, scrutinee, ty, kind, arm_targets) in candidates {
        if !can_drop_scrutinee_in_arms(f, def_bid, scrutinee, &arm_targets, &mut uses) {
            continue;
        }
        for arm_bid in arm_targets {
            let arm_bb = &mut f.blocks[arm_bid.0 as usize];
            if arm_bb.is_defer_cleanup {
                continue;
            }
            let mut last_use_idx = None;
            for (idx, inst) in arm_bb.insts.iter().enumerate() {
                uses.clear();
                collect_inst_uses(&inst.kind, &mut uses);
                if uses.contains(&scrutinee) {
                    last_use_idx = Some(idx);
                }
            }
            let insert_pos = last_use_idx.map_or(0, |i| i + 1);
            let dec = if kind == LocalKind::SharedAtomic {
                InstKind::RcDecAtomic(scrutinee)
            } else {
                InstKind::RcDecLocal(scrutinee)
            };
            let span = last_use_idx
                .map(|i| arm_bb.insts[i].span)
                .or_else(|| arm_bb.insts.first().map(|i| i.span))
                .unwrap_or_else(|| Span::empty(kolv_span::FileId(0), 0));
            arm_bb.insts.insert(
                insert_pos,
                MirInst {
                    result: None,
                    ty: ty.clone(),
                    kind: dec,
                    span,
                    origin: Provenance::new(
                        PassTag::Perceus,
                        "drop temporary match scrutinee after destructuring",
                    ),
                },
            );
        }
    }
}

fn collect_switch_scrutinee_candidates(
    f: &MirFn,
    value_states: &[OwnershipState],
    escaped_vals: &FxHashSet<ValueId>,
    structs: &FxHashMap<String, Vec<(String, Ty)>>,
) -> Vec<(BlockId, ValueId, Ty, LocalKind, Vec<BlockId>)> {
    let mut out = Vec::new();
    for bb in &f.blocks {
        let Terminator::SwitchTag {
            scrutinee,
            arms,
            default_bb,
        } = &bb.term
        else {
            continue;
        };
        let s = *scrutinee;
        if !bb.insts.iter().any(|i| i.result == Some(s))
            || is_store_or_param_defined(&bb.insts, s)
            || value_states.get(s.0 as usize).copied() != Some(OwnershipState::OwnedUnique)
            || escaped_vals.contains(&s)
        {
            continue;
        }
        let ty = f
            .value_types
            .get(s.0 as usize)
            .cloned()
            .unwrap_or(Ty::Error);
        let kind = local_kind_of(&ty, structs);
        if !matches!(
            kind,
            LocalKind::BoxedAcyclic | LocalKind::CowContainer | LocalKind::SharedAtomic
        ) {
            continue;
        }
        let mut seen = FxHashSet::default();
        let mut targets = Vec::new();
        for (_, b) in arms {
            if seen.insert(*b) {
                targets.push(*b);
            }
        }
        if let Some(dbb) = default_bb
            && seen.insert(*dbb)
        {
            targets.push(*dbb);
        }
        if !targets.is_empty() {
            out.push((bb.id, s, ty, kind, targets));
        }
    }
    out
}

fn can_drop_scrutinee_in_arms(
    f: &MirFn,
    def_bid: BlockId,
    scrutinee: ValueId,
    arm_targets: &[BlockId],
    uses: &mut Vec<ValueId>,
) -> bool {
    let arm_set: FxHashSet<BlockId> = arm_targets.iter().copied().collect();
    for bb in &f.blocks {
        if bb.id == def_bid {
            continue;
        }
        uses.clear();
        collect_term_uses(&bb.term, uses);
        if uses.contains(&scrutinee) {
            return false;
        }
        if !arm_set.contains(&bb.id) {
            for inst in &bb.insts {
                uses.clear();
                collect_inst_uses(&inst.kind, uses);
                if uses.contains(&scrutinee) {
                    return false;
                }
            }
        }
    }
    true
}

/// Finds heap values loaded from one local slot and stored into a different slot
/// (`var b = a`). Each such binding copy shares the buffer, so its refcount must
/// rise before the store; otherwise `cow.ensure_unique` sees a unique buffer and
/// mutates the original binding in place, breaking Mutable Value Semantics.
fn collect_slot_alias_copies(
    f: &MirFn,
    structs: &FxHashMap<String, Vec<(String, Ty)>>,
) -> FxHashMap<ValueId, LocalKind> {
    let mut loaded_from: FxHashMap<ValueId, crate::ir::LocalSlot> = FxHashMap::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let (Some(res), InstKind::LoadLocal(slot)) = (inst.result, &inst.kind) {
                loaded_from.insert(res, *slot);
            }
        }
    }
    let mut copies = FxHashMap::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            let InstKind::StoreLocal(dst, v) = &inst.kind else {
                continue;
            };
            let Some(src) = loaded_from.get(v) else {
                continue;
            };
            if src == dst {
                continue;
            }
            let ty = f
                .value_types
                .get(v.0 as usize)
                .cloned()
                .unwrap_or(Ty::Error);
            let kind = local_kind_of(&ty, structs);
            if matches!(
                kind,
                LocalKind::BoxedAcyclic | LocalKind::CowContainer | LocalKind::SharedAtomic
            ) {
                copies.insert(*v, kind);
            }
        }
    }
    copies
}

fn insert_slot_copy_incs(
    bb: &mut crate::ir::MirBlock,
    slot_copies: &FxHashMap<ValueId, LocalKind>,
) {
    if slot_copies.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(bb.insts.len());
    for inst in std::mem::take(&mut bb.insts) {
        if let InstKind::StoreLocal(_, v) = &inst.kind
            && let Some(&kind) = slot_copies.get(v)
        {
            let rc_kind = if kind == LocalKind::SharedAtomic {
                InstKind::RcIncAtomic(*v)
            } else {
                InstKind::RcIncLocal(*v)
            };
            out.push(MirInst {
                result: None,
                ty: inst.ty.clone(),
                kind: rc_kind,
                span: inst.span,
                origin: Provenance::new(PassTag::Lobster, "RcInc for value-semantics binding copy"),
            });
        }
        out.push(inst);
    }
    bb.insts = out;
}

fn classify_ownership_states(
    f: &MirFn,
    structs: &FxHashMap<String, Vec<(String, Ty)>>,
) -> Vec<OwnershipState> {
    let mut value_states: Vec<OwnershipState> = f
        .value_types
        .iter()
        .map(|ty| {
            if local_kind_of(ty, structs) == LocalKind::Unboxed {
                OwnershipState::Unboxed
            } else {
                OwnershipState::OwnedUnique
            }
        })
        .collect();

    let borrow_slots: FxHashSet<_> = f
        .params
        .iter()
        .filter(|p| {
            matches!(
                p.ownership,
                ParamOwnership::BorrowIn | ParamOwnership::BorrowInout
            )
        })
        .map(|p| p.slot)
        .collect();
    let take_param_slots: FxHashSet<_> = f
        .params
        .iter()
        .filter(|p| p.ownership == ParamOwnership::OwnedTake)
        .map(|p| p.slot)
        .collect();
    let _ = &take_param_slots;

    for bb in &f.blocks {
        for &(pv, ref pty) in &bb.params {
            if local_kind_of(pty, structs) != LocalKind::Unboxed {
                value_states[pv.0 as usize] = OwnershipState::Borrowed;
            }
        }
        for inst in &bb.insts {
            let Some(res) = inst.result else {
                continue;
            };
            if value_states[res.0 as usize] == OwnershipState::Unboxed {
                continue;
            }
            if matches!(
                inst.kind,
                InstKind::DestSlot { .. }
                    | InstKind::DestFieldAddr { .. }
                    | InstKind::ConstUnit
                    | InstKind::ConstInt(_)
                    | InstKind::ConstFloat(_)
                    | InstKind::ConstBool(_)
                    | InstKind::ConstStr(_)
                    | InstKind::AddrOfLocal(_)
                    | InstKind::MakeClosure { is_esc: false, .. }
            ) {
                value_states[res.0 as usize] = OwnershipState::Unboxed;
                continue;
            }
            if local_kind_of(&inst.ty, structs) == LocalKind::CapsuleHandle {
                value_states[res.0 as usize] = OwnershipState::Borrowed;
                continue;
            }
            let is_borrowed = match &inst.kind {
                InstKind::LoadLocal(slot) => borrow_slots.contains(slot),
                InstKind::ClosureEnvLoad { .. }
                | InstKind::FieldProj { .. }
                | InstKind::IndexProj { .. } => true,
                InstKind::CallDirect { callee, .. }
                    if matches!(callee.as_str(), "method::as_bytes" | "method::as_slice") =>
                {
                    true
                }
                InstKind::Copy(base) => value_states[base.0 as usize] == OwnershipState::Borrowed,
                _ => false,
            };
            if is_borrowed {
                value_states[res.0 as usize] = OwnershipState::Borrowed;
            }
        }
    }
    value_states
}

fn collect_consumed_and_escaped(
    f: &MirFn,
    value_states: &[OwnershipState],
) -> (FxHashMap<ValueId, usize>, FxHashSet<ValueId>) {
    let mut owned_consume_counts: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut escaped_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match &inst.kind {
                InstKind::CallDirect { args, .. } | InstKind::CallClosure { args, .. } => {
                    for &(mode, av) in args {
                        if mode == ParamOwnership::OwnedTake
                            && value_states[av.0 as usize] == OwnershipState::OwnedUnique
                        {
                            *owned_consume_counts.entry(av).or_insert(0) += 1;
                            escaped_vals.insert(av);
                        }
                    }
                }
                InstKind::AllocStruct { fields, .. } => {
                    for (_, fv) in fields {
                        if value_states[fv.0 as usize] == OwnershipState::OwnedUnique {
                            *owned_consume_counts.entry(*fv).or_insert(0) += 1;
                            escaped_vals.insert(*fv);
                        }
                    }
                }
                InstKind::AllocEnum { fields, .. }
                | InstKind::Reuse { fields, .. }
                | InstKind::MakeClosure {
                    is_esc: true,
                    captures: fields,
                    ..
                } => {
                    for fv in fields {
                        if value_states[fv.0 as usize] == OwnershipState::OwnedUnique {
                            *owned_consume_counts.entry(*fv).or_insert(0) += 1;
                            escaped_vals.insert(*fv);
                        }
                    }
                }
                InstKind::MakeDynObject { value, .. } => {
                    if value_states[value.0 as usize] == OwnershipState::OwnedUnique {
                        *owned_consume_counts.entry(*value).or_insert(0) += 1;
                        escaped_vals.insert(*value);
                    }
                }
                InstKind::Reset { scrutinee, .. } => {
                    escaped_vals.insert(*scrutinee);
                }
                InstKind::DestWrite { value, .. } => {
                    escaped_vals.insert(*value);
                }
                _ => {}
            }
        }
        if let Terminator::Return(Some(rv)) = bb.term {
            escaped_vals.insert(rv);
        }
    }
    (owned_consume_counts, escaped_vals)
}

fn rewrite_block_rc(bb: &mut MirBlock, ctx: &RcRewriteCtx<'_>) {
    let mut seen_consumes: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut new_insts = Vec::with_capacity(bb.insts.len());
    let defs_in_block: Vec<(ValueId, Ty, Span, LocalKind)> = bb
        .insts
        .iter()
        .filter_map(|i| {
            let v = i.result?;
            let k = local_kind_of(&i.ty, ctx.structs);
            Some((v, i.ty.clone(), i.span, k))
        })
        .collect();

    for inst in std::mem::take(&mut bb.insts) {
        let extra_incs = collect_extra_consumes(
            &inst.kind,
            ctx.value_states,
            ctx.owned_consume_counts,
            &mut seen_consumes,
            ctx.non_take_loaded_vals,
            ctx.structs,
            ctx.value_types,
        );
        for (v, ty, kind) in extra_incs {
            let rc_kind = match kind {
                LocalKind::SharedAtomic => InstKind::RcIncAtomic(v),
                _ => InstKind::RcIncLocal(v),
            };
            new_insts.push(MirInst {
                result: None,
                ty,
                kind: rc_kind,
                span: inst.span,
                origin: Provenance::new(PassTag::Lobster, "RcInc for aliased owned value"),
            });
        }
        new_insts.push(inst);
    }

    if !ctx.is_fip && !bb.is_defer_cleanup {
        for (v, ty, span, kind) in defs_in_block {
            if ctx.value_states[v.0 as usize] == OwnershipState::OwnedUnique
                && !ctx.escaped_vals.contains(&v)
                && !ctx.live_past_end.contains(&v)
                && matches!(
                    kind,
                    LocalKind::BoxedAcyclic | LocalKind::CowContainer | LocalKind::SharedAtomic
                )
                && !matches!(bb.term, Terminator::Return(Some(rv)) if rv == v)
                && !is_store_or_param_defined(&new_insts, v)
            {
                let dec = if kind == LocalKind::SharedAtomic {
                    InstKind::RcDecAtomic(v)
                } else {
                    InstKind::RcDecLocal(v)
                };
                new_insts.push(MirInst {
                    result: None,
                    ty,
                    kind: dec,
                    span,
                    origin: Provenance::new(PassTag::Perceus, "drop unused owned temporary"),
                });
            }
        }
    }
    bb.insts = new_insts;
}

fn is_store_or_param_defined(insts: &[MirInst], val: ValueId) -> bool {
    insts.iter().any(|i| match &i.kind {
        InstKind::StoreLocal(_, v) | InstKind::Copy(v) => *v == val,
        InstKind::LoadLocal(_) => i.result == Some(val),
        _ => false,
    })
}

fn collect_non_take_loaded_values(f: &MirFn) -> FxHashSet<ValueId> {
    let take_param_slots: FxHashSet<LocalSlot> = f
        .params
        .iter()
        .filter(|p| p.ownership == ParamOwnership::OwnedTake)
        .map(|p| p.slot)
        .collect();
    let mut out = FxHashSet::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let (Some(res), InstKind::LoadLocal(slot)) = (inst.result, &inst.kind)
                && !take_param_slots.contains(slot)
            {
                out.insert(res);
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let (Some(res), InstKind::Copy(src)) = (inst.result, &inst.kind)
                    && out.contains(src)
                    && out.insert(res)
                {
                    changed = true;
                }
            }
        }
    }
    out
}

fn collect_extra_consumes(
    kind: &InstKind,
    states: &[OwnershipState],
    totals: &FxHashMap<ValueId, usize>,
    seen: &mut FxHashMap<ValueId, usize>,
    non_take_loaded_vals: &FxHashSet<ValueId>,
    structs: &FxHashMap<String, Vec<(String, Ty)>>,
    value_types: &[Ty],
) -> Vec<(ValueId, Ty, LocalKind)> {
    let mut out = Vec::new();
    let mut targets = Vec::new();
    match kind {
        InstKind::CallDirect { args, .. } | InstKind::CallClosure { args, .. } => {
            for &(m, v) in args {
                if m == ParamOwnership::OwnedTake {
                    targets.push(v);
                }
            }
        }
        InstKind::AllocStruct { fields, .. } => {
            for (_, v) in fields {
                targets.push(*v);
            }
        }
        InstKind::AllocEnum { fields, .. } | InstKind::Reuse { fields, .. } => {
            targets.extend(fields.iter().copied());
        }
        InstKind::MakeClosure {
            is_esc: true,
            captures,
            ..
        } => {
            for &v in captures {
                let st = states.get(v.0 as usize).copied();
                if st == Some(OwnershipState::Borrowed) || non_take_loaded_vals.contains(&v) {
                    let ty = value_types.get(v.0 as usize).cloned().unwrap_or(Ty::Error);
                    let lk = local_kind_of(&ty, structs);
                    if is_droppable_kind(lk) {
                        out.push((v, ty, lk));
                    }
                } else {
                    targets.push(v);
                }
            }
        }
        InstKind::MakeDynObject { value, .. } => {
            let v = *value;
            let st = states.get(v.0 as usize).copied();
            if st == Some(OwnershipState::Borrowed) || non_take_loaded_vals.contains(&v) {
                let ty = value_types.get(v.0 as usize).cloned().unwrap_or(Ty::Error);
                let lk = local_kind_of(&ty, structs);
                if is_droppable_kind(lk) {
                    out.push((v, ty, lk));
                }
            } else {
                targets.push(v);
            }
        }
        _ => {}
    }

    for v in targets {
        if states.get(v.0 as usize).copied() != Some(OwnershipState::OwnedUnique) {
            continue;
        }
        let total = totals.get(&v).copied().unwrap_or(0);
        let cnt = seen.entry(v).or_insert(0);
        *cnt += 1;
        if *cnt < total {
            let ty = value_types.get(v.0 as usize).cloned().unwrap_or(Ty::Error);
            let lk = local_kind_of(&ty, structs);
            if matches!(
                lk,
                LocalKind::BoxedAcyclic | LocalKind::CowContainer | LocalKind::SharedAtomic
            ) {
                out.push((v, ty, lk));
            }
        }
    }
    out
}
