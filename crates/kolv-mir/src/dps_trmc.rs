//! Tail Recursion Modulo Context (TRMC) and Destination-Passing Style (DPS) lowering.

use kolv_span::Span;
use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir::{
    BlockId, InstKind, LocalSlot, LocalSlotInfo, MirBlock, MirFn, MirInst, MirModule, MirParam,
    ParamOwnership, PassTag, Provenance, Terminator, ValueId, layout_of,
};

/// Runs TRMC tail-loop rewriting followed by DPS destination transformation for large struct returns.
pub fn run_dps_and_trmc(module: &mut MirModule) {
    let structs = module.structs.clone();
    let mut dps_callees: FxHashMap<String, Ty> = FxHashMap::default();

    for f in &mut module.functions {
        try_trmc_transform(f);
    }

    for f in &mut module.functions {
        let ret_head = ty_head_name(&f.ret_ty);
        if !f.uses_trmc
            && !f.is_closure
            && structs.contains_key(&ret_head)
            && (module.repr_c_structs.contains(&ret_head)
                || layout_of(&f.ret_ty, &structs).size > 16)
            && let Some(orig_ret) = apply_dps_callee(f, &structs, &module.repr_c_structs)
        {
            dps_callees.insert(f.name.clone(), orig_ret);
        }
    }

    for ext in &mut module.extern_fns {
        let ret_head = ty_head_name(&ext.ret_ty);
        let needs_dps = module.repr_c_structs.contains(&ret_head)
            || (!ext.is_c_abi
                && structs.contains_key(&ret_head)
                && layout_of(&ext.ret_ty, &structs).size > 16);
        if needs_dps {
            let orig_ret = ext.ret_ty.clone();
            ext.uses_dps = true;
            ext.params.push((ParamOwnership::DestOut, orig_ret.clone()));
            ext.ret_ty = Ty::Unit;
            dps_callees.insert(ext.name.clone(), orig_ret);
        }
    }

    if !dps_callees.is_empty() {
        for f in &mut module.functions {
            rewrite_dps_call_sites(f, &dps_callees);
        }
    }
}

fn ty_head_name(ty: &Ty) -> String {
    match ty {
        Ty::Named { name, .. } => name.clone(),
        _ => String::new(),
    }
}

fn try_trmc_transform(f: &mut MirFn) {
    let entry_id = f.entry;
    let Terminator::SwitchTag {
        scrutinee: scrut_val,
        arms,
        default_bb,
    } = f.blocks[entry_id.0 as usize].term.clone()
    else {
        return;
    };

    if arms.len() < 2 {
        return;
    }

    // Check whether at least one arm constructs an enum wrapping a self-recursive tail call.
    let fn_name = f.name.clone();
    let mut has_trmc_arm = false;
    for (_, arm_bb) in &arms {
        if find_trmc_candidate(&f.blocks[arm_bb.0 as usize], &fn_name).is_some() {
            has_trmc_arm = true;
            break;
        }
    }
    if !has_trmc_arm {
        return;
    }

    let ret_ty = f.ret_ty.clone();
    let span = f.blocks[entry_id.0 as usize]
        .insts
        .first()
        .map_or_else(|| Span::empty(kolv_span::FileId(0), 0), |i| i.span);

    let root_hole = alloc_value(f, ret_ty.clone());
    let cur_param = alloc_value(f, ret_ty.clone());
    let hole_param = alloc_value(f, ret_ty.clone());

    let loop_bb = new_block(
        f,
        "trmc_loop",
        vec![(cur_param, ret_ty.clone()), (hole_param, ret_ty.clone())],
    );
    let done_bb = new_block(f, "trmc_done", Vec::new());

    // Emit root destination slot in entry block and enter the tail-recursive loop.
    f.blocks[entry_id.0 as usize].insts.push(MirInst {
        result: Some(root_hole),
        ty: ret_ty.clone(),
        kind: InstKind::DestSlot { ty: ret_ty.clone() },
        span,
        origin: Provenance::new(PassTag::Trmc, "root destination slot"),
    });
    f.blocks[entry_id.0 as usize].term = Terminator::Goto {
        target: loop_bb,
        args: vec![scrut_val, root_hole],
    };

    // Move SwitchTag into loop header switching on cur_param.
    f.blocks[loop_bb.0 as usize].term = Terminator::SwitchTag {
        scrutinee: cur_param,
        arms: arms.clone(),
        default_bb,
    };

    // Done block loads and returns the assembled root destination.
    let final_copy = alloc_value(f, ret_ty.clone());
    f.blocks[done_bb.0 as usize].insts.push(MirInst {
        result: Some(final_copy),
        ty: ret_ty.clone(),
        kind: InstKind::DestLoad(root_hole),
        span,
        origin: Provenance::new(PassTag::Trmc, "return TRMC assembled root"),
    });
    f.blocks[done_bb.0 as usize].term = Terminator::Return(Some(final_copy));

    // Rewrite uses of original scrutinee inside arm blocks to use cur_param.
    for (_, arm_bb) in &arms {
        let bb = &mut f.blocks[arm_bb.0 as usize];
        for inst in &mut bb.insts {
            replace_val_in_inst(&mut inst.kind, scrut_val, cur_param);
        }
    }

    for (_, arm_bb) in arms {
        if let Some(cand) = find_trmc_candidate(&f.blocks[arm_bb.0 as usize], &fn_name) {
            let next_hole = alloc_value(f, ret_ty.clone());
            rewrite_recursive_arm(
                f, arm_bb, &cand, cur_param, hole_param, loop_bb, next_hole, &ret_ty,
            );
        } else {
            rewrite_base_arm(f, arm_bb, hole_param, done_bb);
        }
    }

    prune_unreachable_blocks(f);
    f.uses_trmc = true;
}

struct TrmcCandidate {
    call_idx: usize,
    alloc_idx: usize,
    hole_field_idx: u32,
    next_arg: ValueId,
    alloc_result: ValueId,
}

fn find_trmc_candidate(bb: &MirBlock, fn_name: &str) -> Option<TrmcCandidate> {
    let mut call_map: FxHashMap<ValueId, (usize, ValueId)> = FxHashMap::default();
    for (idx, inst) in bb.insts.iter().enumerate() {
        if let InstKind::CallDirect { callee, args } = &inst.kind
            && callee == fn_name
            && let Some((_, arg_val)) = args.first()
            && let Some(res) = inst.result
        {
            call_map.insert(res, (idx, *arg_val));
        }
    }

    for (alloc_idx, inst) in bb.insts.iter().enumerate() {
        if let InstKind::AllocEnum { fields, .. } = &inst.kind
            && let Some(alloc_res) = inst.result
        {
            // Prefer last recursive field argument as tail loop continuation.
            for (field_idx, &fv) in fields.iter().enumerate().rev() {
                if let Some(&(call_idx, next_arg)) = call_map.get(&fv) {
                    return Some(TrmcCandidate {
                        call_idx,
                        alloc_idx,
                        hole_field_idx: field_idx as u32,
                        next_arg,
                        alloc_result: alloc_res,
                    });
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn rewrite_recursive_arm(
    f: &mut MirFn,
    arm_bb: BlockId,
    cand: &TrmcCandidate,
    _cur_param: ValueId,
    hole_param: ValueId,
    loop_bb: BlockId,
    next_hole: ValueId,
    ret_ty: &Ty,
) {
    let span = f.blocks[arm_bb.0 as usize].insts[cand.alloc_idx].span;
    let placeholder = alloc_value(f, Ty::Int);
    let ph_inst = MirInst {
        result: Some(placeholder),
        ty: Ty::Int,
        kind: InstKind::ConstInt(0),
        span,
        origin: Provenance::new(PassTag::Trmc, "TRMC unpatched child hole placeholder"),
    };

    // Patch AllocEnum field with placeholder, link node into parent hole, and pass field address as next_hole.
    let bb = &mut f.blocks[arm_bb.0 as usize];
    if let InstKind::AllocEnum { fields, .. } = &mut bb.insts[cand.alloc_idx].kind
        && let Some(fv) = fields.get_mut(cand.hole_field_idx as usize)
    {
        *fv = placeholder;
    }
    bb.insts.insert(cand.alloc_idx, ph_inst);
    let rm_idx = if cand.call_idx < cand.alloc_idx {
        cand.call_idx
    } else {
        cand.call_idx + 1
    };
    bb.insts.remove(rm_idx);
    bb.insts.push(MirInst {
        result: None,
        ty: Ty::Unit,
        kind: InstKind::DestWrite {
            dest: hole_param,
            field_offset: 0,
            value: cand.alloc_result,
        },
        span,
        origin: Provenance::new(PassTag::Trmc, "write TRMC constructor into parent hole"),
    });
    bb.insts.push(MirInst {
        result: Some(next_hole),
        ty: ret_ty.clone(),
        kind: InstKind::DestFieldAddr {
            base: cand.alloc_result,
            field_offset: cand.hole_field_idx,
        },
        span,
        origin: Provenance::new(PassTag::Trmc, "compute TRMC child hole address"),
    });
    bb.term = Terminator::Goto {
        target: loop_bb,
        args: vec![cand.next_arg, next_hole],
    };
}

fn rewrite_base_arm(f: &mut MirFn, arm_bb: BlockId, hole_param: ValueId, done_bb: BlockId) {
    let bb = &mut f.blocks[arm_bb.0 as usize];
    let ret_arg = match &bb.term {
        Terminator::Goto { args, .. } => args.first().copied(),
        Terminator::Return(Some(val)) => Some(*val),
        _ => None,
    };
    if let Some(val) = ret_arg {
        let span = bb
            .insts
            .last()
            .map_or_else(|| Span::empty(kolv_span::FileId(0), 0), |i| i.span);
        bb.insts.push(MirInst {
            result: None,
            ty: Ty::Unit,
            kind: InstKind::DestWrite {
                dest: hole_param,
                field_offset: 0,
                value: val,
            },
            span,
            origin: Provenance::new(PassTag::Trmc, "write TRMC base case into hole"),
        });
    }
    bb.term = Terminator::Goto {
        target: done_bb,
        args: Vec::new(),
    };
}

struct DpsAllocPlan {
    alloc_idx: usize,
    span: Span,
    fields: Vec<(String, usize, ValueId)>,
}

fn extract_unique_alloc_struct_plan(
    f: &MirFn,
    bidx: usize,
    ret_val: ValueId,
    structs: &FxHashMap<String, Vec<(String, Ty)>>,
) -> Option<DpsAllocPlan> {
    if count_value_uses(f, ret_val) != 1 {
        return None;
    }
    f.blocks[bidx]
        .insts
        .iter()
        .enumerate()
        .find_map(|(idx, inst)| {
            if inst.result == Some(ret_val)
                && let InstKind::AllocStruct { name, fields } = &inst.kind
                && let Some(struct_fields) = structs.get(name)
            {
                let resolved: Option<Vec<(String, usize, ValueId)>> = fields
                    .iter()
                    .map(|(fname, fv)| {
                        let fidx = struct_fields
                            .iter()
                            .position(|(sf, _)| sf == fname)
                            .or_else(|| {
                                fname
                                    .strip_prefix('_')
                                    .unwrap_or(fname)
                                    .parse::<usize>()
                                    .ok()
                            })
                            .filter(|&i| i < struct_fields.len())?;
                        Some((fname.clone(), fidx, *fv))
                    })
                    .collect();
                resolved.map(|resolved_fields| DpsAllocPlan {
                    alloc_idx: idx,
                    span: inst.span,
                    fields: resolved_fields,
                })
            } else {
                None
            }
        })
}

fn apply_dps_callee(
    f: &mut MirFn,
    structs: &FxHashMap<String, Vec<(String, Ty)>>,
    repr_c_structs: &FxHashSet<String>,
) -> Option<Ty> {
    let orig_ret = f.ret_ty.clone();
    let is_repr_c = repr_c_structs.contains(&ty_head_name(&orig_ret));
    let dest_slot = LocalSlot(f.locals.len() as u32);
    f.locals.push(LocalSlotInfo {
        slot: dest_slot,
        name: "__dps_dest".to_owned(),
        ty: orig_ret.clone(),
        kind: crate::ir::LocalKind::Unboxed,
        is_mut: true,
    });
    f.params.push(MirParam {
        slot: dest_slot,
        name: "__dps_dest".to_owned(),
        ownership: ParamOwnership::DestOut,
        ty: orig_ret.clone(),
    });

    let mut did_rewrite = false;
    for bidx in 0..f.blocks.len() {
        if let Terminator::Return(Some(ret_val)) = f.blocks[bidx].term {
            let alloc_plan = if is_repr_c {
                None
            } else {
                extract_unique_alloc_struct_plan(f, bidx, ret_val, structs)
            };
            let fallback_span = f.blocks[bidx]
                .insts
                .last()
                .map_or_else(|| Span::empty(kolv_span::FileId(0), 0), |i| i.span);
            let dest_v = alloc_value(f, orig_ret.clone());

            if let Some(plan) = alloc_plan {
                f.blocks[bidx].insts.remove(plan.alloc_idx);
                f.blocks[bidx].insts.push(MirInst {
                    result: Some(dest_v),
                    ty: orig_ret.clone(),
                    kind: InstKind::LoadLocal(dest_slot),
                    span: plan.span,
                    origin: Provenance::new(PassTag::Dps, "load DPS destination pointer"),
                });
                for (fname, fidx, fv) in plan.fields {
                    f.blocks[bidx].insts.push(MirInst {
                        result: None,
                        ty: Ty::Unit,
                        kind: InstKind::DestWrite {
                            dest: dest_v,
                            field_offset: u32::try_from(fidx + 1).unwrap_or(1),
                            value: fv,
                        },
                        span: plan.span,
                        origin: Provenance::new(
                            PassTag::Dps,
                            format!("write DPS field `{fname}` directly to caller slot"),
                        ),
                    });
                }
            } else {
                f.blocks[bidx].insts.push(MirInst {
                    result: Some(dest_v),
                    ty: orig_ret.clone(),
                    kind: InstKind::LoadLocal(dest_slot),
                    span: fallback_span,
                    origin: Provenance::new(PassTag::Dps, "load DPS destination pointer"),
                });
                f.blocks[bidx].insts.push(MirInst {
                    result: None,
                    ty: Ty::Unit,
                    kind: InstKind::DestWrite {
                        dest: dest_v,
                        field_offset: 0,
                        value: ret_val,
                    },
                    span: fallback_span,
                    origin: Provenance::new(
                        PassTag::Dps,
                        "write large struct directly to caller slot",
                    ),
                });
            }
            f.blocks[bidx].term = Terminator::Return(None);
            did_rewrite = true;
        }
    }

    if did_rewrite {
        f.uses_dps = true;
        f.ret_ty = Ty::Unit;
        Some(orig_ret)
    } else {
        f.params.pop();
        f.locals.pop();
        None
    }
}

fn count_value_uses(f: &MirFn, target: ValueId) -> usize {
    let mut count = 0usize;
    for bb in &f.blocks {
        for inst in &bb.insts {
            count += match &inst.kind {
                InstKind::ConstInt(_)
                | InstKind::ConstFloat(_)
                | InstKind::ConstBool(_)
                | InstKind::ConstStr(_)
                | InstKind::ConstUnit
                | InstKind::LoadLocal(_)
                | InstKind::AddrOfLocal(_)
                | InstKind::DestSlot { .. }
                | InstKind::LexicalHandlerPop { .. } => 0,
                InstKind::Copy(v)
                | InstKind::StoreLocal(_, v)
                | InstKind::Unary { val: v, .. }
                | InstKind::FieldProj { base: v, .. }
                | InstKind::DestFieldAddr { base: v, .. }
                | InstKind::DestLoad(v)
                | InstKind::Reset { scrutinee: v, .. }
                | InstKind::ClosureEnvLoad { env: v, .. }
                | InstKind::MakeDynObject { value: v, .. }
                | InstKind::RcIncLocal(v)
                | InstKind::RcDecLocal(v)
                | InstKind::RcIncAtomic(v)
                | InstKind::RcDecAtomic(v)
                | InstKind::CowEnsureUnique { container: v }
                | InstKind::DetachIfShared { value: v }
                | InstKind::ArenaViewEnter { arena: v }
                | InstKind::ArenaViewExit { view: v }
                | InstKind::LexicalHandlerPush { value: v, .. } => usize::from(*v == target),
                InstKind::Binary { lhs: a, rhs: b, .. }
                | InstKind::IndexProj {
                    base: a, index: b, ..
                }
                | InstKind::ClosureEnvStore {
                    env: a, value: b, ..
                }
                | InstKind::DestWrite {
                    dest: a, value: b, ..
                }
                | InstKind::BoundsCheck {
                    container: a,
                    index: b,
                } => usize::from(*a == target) + usize::from(*b == target),
                InstKind::DisjointIndexCheck {
                    container,
                    idx_a,
                    idx_b,
                } => {
                    usize::from(*container == target)
                        + usize::from(*idx_a == target)
                        + usize::from(*idx_b == target)
                }
                InstKind::AllocStruct { fields, .. } => {
                    fields.iter().filter(|(_, v)| *v == target).count()
                }
                InstKind::AllocEnum { fields, .. }
                | InstKind::MakeClosure {
                    captures: fields, ..
                } => fields.iter().filter(|&&v| v == target).count(),
                InstKind::Reuse { token, fields, .. } => {
                    usize::from(*token == target) + fields.iter().filter(|&&v| v == target).count()
                }
                InstKind::CallDirect { args, .. } => {
                    args.iter().filter(|(_, v)| *v == target).count()
                }
                InstKind::CallClosure { callee, args } => {
                    usize::from(*callee == target)
                        + args.iter().filter(|(_, v)| *v == target).count()
                }
                InstKind::CallDynTrait { receiver, args, .. } => {
                    usize::from(*receiver == target)
                        + args.iter().filter(|(_, v)| *v == target).count()
                }
            };
        }
        match &bb.term {
            Terminator::Return(Some(v))
            | Terminator::Branch { cond: v, .. }
            | Terminator::SwitchTag { scrutinee: v, .. } => {
                if *v == target {
                    count += 1;
                }
            }
            Terminator::Goto { args, .. } => {
                count += args.iter().filter(|&&v| v == target).count();
            }
            Terminator::Return(None) | Terminator::DeferEdge { .. } | Terminator::Unreachable => {}
        }
    }
    count
}

fn rewrite_dps_call_sites(f: &mut MirFn, dps_callees: &FxHashMap<String, Ty>) {
    for bidx in 0..f.blocks.len() {
        let mut new_insts = Vec::with_capacity(f.blocks[bidx].insts.len());
        let old_insts = std::mem::take(&mut f.blocks[bidx].insts);
        for inst in old_insts {
            if let InstKind::CallDirect { callee, args } = &inst.kind
                && let Some(orig_ret) = dps_callees.get(callee.as_str())
            {
                let slot_val = alloc_value(f, orig_ret.clone());
                new_insts.push(MirInst {
                    result: Some(slot_val),
                    ty: orig_ret.clone(),
                    kind: InstKind::DestSlot {
                        ty: orig_ret.clone(),
                    },
                    span: inst.span,
                    origin: Provenance::new(PassTag::Dps, "allocate stack DPS slot"),
                });
                let mut call_args = args.clone();
                call_args.push((ParamOwnership::DestOut, slot_val));
                new_insts.push(MirInst {
                    result: None,
                    ty: Ty::Unit,
                    kind: InstKind::CallDirect {
                        callee: callee.clone(),
                        args: call_args,
                    },
                    span: inst.span,
                    origin: Provenance::new(PassTag::Dps, format!("DPS call `{callee}`")),
                });
                if let Some(orig_res) = inst.result {
                    new_insts.push(MirInst {
                        result: Some(orig_res),
                        ty: orig_ret.clone(),
                        kind: InstKind::Copy(slot_val),
                        span: inst.span,
                        origin: Provenance::new(PassTag::Dps, "read materialized DPS result"),
                    });
                }
                continue;
            }
            new_insts.push(inst);
        }
        f.blocks[bidx].insts = new_insts;
    }
}

fn prune_unreachable_blocks(f: &mut MirFn) {
    let mut visited = vec![false; f.blocks.len()];
    let mut stack = vec![f.entry];
    while let Some(bid) = stack.pop() {
        let idx = bid.0 as usize;
        if idx >= visited.len() || visited[idx] {
            continue;
        }
        visited[idx] = true;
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

    let mut remap = vec![BlockId(0); f.blocks.len()];
    let mut next_id = 0u32;
    let mut kept = Vec::new();
    for (idx, mut bb) in std::mem::take(&mut f.blocks).into_iter().enumerate() {
        if visited[idx] {
            remap[idx] = BlockId(next_id);
            bb.id = BlockId(next_id);
            next_id += 1;
            kept.push(bb);
        }
    }
    f.entry = remap[f.entry.0 as usize];
    for bb in &mut kept {
        match &mut bb.term {
            Terminator::Goto { target, .. } => *target = remap[target.0 as usize],
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                *then_bb = remap[then_bb.0 as usize];
                *else_bb = remap[else_bb.0 as usize];
            }
            Terminator::SwitchTag {
                arms, default_bb, ..
            } => {
                for (_, abb) in arms {
                    *abb = remap[abb.0 as usize];
                }
                if let Some(dbb) = default_bb {
                    *dbb = remap[dbb.0 as usize];
                }
            }
            Terminator::DeferEdge {
                body_bb,
                cleanup_bb,
                resume_bb,
            } => {
                *body_bb = remap[body_bb.0 as usize];
                *cleanup_bb = remap[cleanup_bb.0 as usize];
                *resume_bb = remap[resume_bb.0 as usize];
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
    f.blocks = kept;
}

fn alloc_value(f: &mut MirFn, ty: Ty) -> ValueId {
    let id = ValueId(f.value_types.len() as u32);
    f.value_types.push(ty);
    id
}

fn new_block(f: &mut MirFn, label: &str, params: Vec<(ValueId, Ty)>) -> BlockId {
    let id = BlockId(f.blocks.len() as u32);
    f.blocks.push(MirBlock {
        id,
        label: label.to_owned(),
        params,
        insts: Vec::new(),
        term: Terminator::Unreachable,
        is_defer_cleanup: false,
    });
    id
}

fn replace_val_in_inst(kind: &mut InstKind, old: ValueId, new: ValueId) {
    let sub = |v: &mut ValueId| {
        if *v == old {
            *v = new;
        }
    };
    match kind {
        InstKind::Copy(v)
        | InstKind::Unary { val: v, .. }
        | InstKind::FieldProj { base: v, .. }
        | InstKind::DestFieldAddr { base: v, .. }
        | InstKind::DestLoad(v)
        | InstKind::ClosureEnvLoad { env: v, .. }
        | InstKind::MakeDynObject { value: v, .. }
        | InstKind::Reset { scrutinee: v, .. } => sub(v),
        InstKind::ClosureEnvStore { env, value, .. } => {
            sub(env);
            sub(value);
        }
        InstKind::CallDirect { args, .. } => {
            for (_, v) in args {
                sub(v);
            }
        }
        InstKind::CallClosure { callee, args } => {
            sub(callee);
            for (_, v) in args {
                sub(v);
            }
        }
        InstKind::AllocEnum { fields, .. } | InstKind::Reuse { fields, .. } => {
            for v in fields {
                sub(v);
            }
        }
        _ => {}
    }
}
