//! Structural MIR verifier checking SSA dominance, RC kinds, `@fip`, and `defer` invariants.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir::{
    BlockId, InstKind, LocalKind, MirFn, MirModule, Terminator, ValueId, local_kind_of,
};

/// Error describing one structural invariant violation in lowered or optimized MIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirVerifyError {
    pub fn_name: String,
    pub block: Option<BlockId>,
    pub message: String,
}

/// Verifies every function in `module` against all SSA, RC, `@fip`, and `defer` invariants.
pub fn verify_module(module: &MirModule) -> Result<(), Vec<MirVerifyError>> {
    let mut errors = Vec::new();
    for f in &module.functions {
        verify_fn(module, f, &mut errors);
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn verify_fn(module: &MirModule, f: &MirFn, errors: &mut Vec<MirVerifyError>) {
    if f.entry.0 as usize >= f.blocks.len() {
        errors.push(MirVerifyError {
            fn_name: f.name.clone(),
            block: None,
            message: format!("invalid entry block {}", f.entry),
        });
        return;
    }

    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); f.blocks.len()];
    let mut defs: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    let mut handler_pushes = 0usize;
    let mut handler_pops = 0usize;

    for bb in &f.blocks {
        for &(pv, _) in &bb.params {
            if defs.insert(pv, bb.id).is_some() {
                errors.push(MirVerifyError {
                    fn_name: f.name.clone(),
                    block: Some(bb.id),
                    message: format!("duplicate SSA definition for {pv}"),
                });
            }
        }
        for inst in &bb.insts {
            if let Some(res) = inst.result
                && defs.insert(res, bb.id).is_some()
            {
                errors.push(MirVerifyError {
                    fn_name: f.name.clone(),
                    block: Some(bb.id),
                    message: format!("duplicate SSA definition for {res}"),
                });
            }
            verify_inst_invariants(module, f, bb.id, inst, errors);
            match &inst.kind {
                InstKind::LexicalHandlerPush { .. } => handler_pushes += 1,
                InstKind::LexicalHandlerPop { .. } => handler_pops += 1,
                _ => {}
            }
        }
        verify_terminator(f, bb.id, &bb.term, &mut preds, errors);
    }

    if handler_pushes > 0 && handler_pops < handler_pushes {
        errors.push(MirVerifyError {
            fn_name: f.name.clone(),
            block: None,
            message: format!(
                "unbalanced lexical handler ops: {handler_pushes} push vs {handler_pops} pop"
            ),
        });
    }

    let doms = compute_dominators(f, &preds);
    verify_ssa_uses(f, &defs, &doms, errors);
}

fn verify_inst_invariants(
    module: &MirModule,
    f: &MirFn,
    bid: BlockId,
    inst: &crate::ir::MirInst,
    errors: &mut Vec<MirVerifyError>,
) {
    match &inst.kind {
        InstKind::RcIncLocal(v) | InstKind::RcDecLocal(v) => {
            if let Some(ty) = f.value_types.get(v.0 as usize) {
                let kind = local_kind_of(ty, &module.structs);
                if matches!(kind, LocalKind::Unboxed | LocalKind::SharedAtomic) {
                    errors.push(MirVerifyError {
                        fn_name: f.name.clone(),
                        block: Some(bid),
                        message: format!("invalid local RC op on {kind:?} value {v}: {ty}"),
                    });
                }
            }
        }
        InstKind::RcIncAtomic(v) | InstKind::RcDecAtomic(v) => {
            if let Some(ty) = f.value_types.get(v.0 as usize) {
                let kind = local_kind_of(ty, &module.structs);
                if kind == LocalKind::Unboxed {
                    errors.push(MirVerifyError {
                        fn_name: f.name.clone(),
                        block: Some(bid),
                        message: format!("invalid atomic RC op on Unboxed value {v}: {ty}"),
                    });
                }
            }
        }
        InstKind::AllocStruct { name, .. } if f.is_fip && !module.repr_c_structs.contains(name) => {
            errors.push(MirVerifyError {
                fn_name: f.name.clone(),
                block: Some(bid),
                message: format!(
                    "`@fip` function retains un-reused heap allocation: {:?}",
                    inst.kind
                ),
            });
        }
        InstKind::AllocEnum { .. } if f.is_fip => {
            errors.push(MirVerifyError {
                fn_name: f.name.clone(),
                block: Some(bid),
                message: format!(
                    "`@fip` function retains un-reused heap allocation: {:?}",
                    inst.kind
                ),
            });
        }
        _ => {}
    }
}

fn verify_terminator(
    f: &MirFn,
    bid: BlockId,
    term: &Terminator,
    preds: &mut [Vec<BlockId>],
    errors: &mut Vec<MirVerifyError>,
) {
    let n = f.blocks.len();
    let mut record = |t: BlockId| {
        if (t.0 as usize) < n {
            preds[t.0 as usize].push(bid);
        } else {
            errors.push(MirVerifyError {
                fn_name: f.name.clone(),
                block: Some(bid),
                message: format!("terminator references out-of-range block {t}"),
            });
        }
    };

    match term {
        Terminator::Return(_) | Terminator::Unreachable => {}
        Terminator::Goto { target, args } => {
            record(*target);
            if target.0 as usize >= n {
                return;
            }
            let expected = f.blocks[target.0 as usize].params.len();
            if args.len() != expected {
                errors.push(MirVerifyError {
                    fn_name: f.name.clone(),
                    block: Some(bid),
                    message: format!(
                        "goto {target} passes {} args, expected {expected}",
                        args.len()
                    ),
                });
            }
        }
        Terminator::Branch {
            then_bb, else_bb, ..
        } => {
            record(*then_bb);
            record(*else_bb);
        }
        Terminator::SwitchTag {
            arms, default_bb, ..
        } => {
            for (_, abb) in arms {
                record(*abb);
            }
            if let Some(dbb) = default_bb {
                record(*dbb);
            }
        }
        Terminator::DeferEdge {
            body_bb,
            cleanup_bb,
            resume_bb,
        } => {
            record(*body_bb);
            record(*cleanup_bb);
            record(*resume_bb);
            if cleanup_bb.0 as usize >= n || !f.blocks[cleanup_bb.0 as usize].is_defer_cleanup {
                errors.push(MirVerifyError {
                    fn_name: f.name.clone(),
                    block: Some(bid),
                    message: format!(
                        "defer.edge cleanup target {cleanup_bb} must be marked `is_defer_cleanup`"
                    ),
                });
            }
        }
    }
}

pub(crate) fn compute_preds(f: &MirFn) -> Vec<Vec<BlockId>> {
    let n = f.blocks.len();
    let mut preds = vec![Vec::new(); n];
    for bb in &f.blocks {
        let bid = bb.id;
        let mut push_edge = |target: BlockId| {
            if (target.0 as usize) < n {
                preds[target.0 as usize].push(bid);
            }
        };
        match &bb.term {
            Terminator::Return(_) | Terminator::Unreachable => {}
            Terminator::Goto { target, .. } => push_edge(*target),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                push_edge(*then_bb);
                push_edge(*else_bb);
            }
            Terminator::SwitchTag {
                arms, default_bb, ..
            } => {
                for (_, abb) in arms {
                    push_edge(*abb);
                }
                if let Some(dbb) = default_bb {
                    push_edge(*dbb);
                }
            }
            Terminator::DeferEdge {
                body_bb,
                cleanup_bb,
                resume_bb,
            } => {
                push_edge(*body_bb);
                push_edge(*cleanup_bb);
                push_edge(*resume_bb);
            }
        }
    }
    preds
}

pub(crate) fn compute_dominators(f: &MirFn, preds: &[Vec<BlockId>]) -> Vec<FxHashSet<BlockId>> {
    let n = f.blocks.len();
    let all_blocks: FxHashSet<BlockId> = f.blocks.iter().map(|b| b.id).collect();
    let mut doms: Vec<FxHashSet<BlockId>> = vec![all_blocks; n];

    let entry_idx = f.entry.0 as usize;
    doms[entry_idx].clear();
    doms[entry_idx].insert(f.entry);

    let mut changed = true;
    while changed {
        changed = false;
        for b in &f.blocks {
            let idx = b.id.0 as usize;
            if b.id == f.entry || preds[idx].is_empty() {
                continue;
            }
            let mut inter: Option<FxHashSet<BlockId>> = None;
            for &p in &preds[idx] {
                let pd = &doms[p.0 as usize];
                inter = Some(match inter {
                    None => pd.clone(),
                    Some(cur) => cur.intersection(pd).copied().collect(),
                });
            }
            let mut next = inter.unwrap_or_default();
            next.insert(b.id);
            if next != doms[idx] {
                doms[idx] = next;
                changed = true;
            }
        }
    }
    doms
}

fn verify_ssa_uses(
    f: &MirFn,
    defs: &FxHashMap<ValueId, BlockId>,
    doms: &[FxHashSet<BlockId>],
    errors: &mut Vec<MirVerifyError>,
) {
    let mut reachable = vec![false; f.blocks.len()];
    let mut stack = vec![f.entry];
    while let Some(b) = stack.pop() {
        let i = b.0 as usize;
        if i >= reachable.len() || reachable[i] {
            continue;
        }
        reachable[i] = true;
        match &f.blocks[i].term {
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

    for bb in &f.blocks {
        if !reachable[bb.id.0 as usize] {
            continue;
        }
        let mut defined_here: FxHashSet<ValueId> = bb.params.iter().map(|(v, _)| *v).collect();
        for inst in &bb.insts {
            let mut uses = Vec::new();
            collect_inst_uses(&inst.kind, &mut uses);
            for u in uses {
                check_use(f, bb.id, u, &defined_here, defs, doms, errors);
            }
            if let Some(res) = inst.result {
                defined_here.insert(res);
            }
        }
        let mut tuses = Vec::new();
        collect_term_uses(&bb.term, &mut tuses);
        for u in tuses {
            check_use(f, bb.id, u, &defined_here, defs, doms, errors);
        }
    }
}

fn check_use(
    f: &MirFn,
    use_bb: BlockId,
    u: ValueId,
    defined_here: &FxHashSet<ValueId>,
    defs: &FxHashMap<ValueId, BlockId>,
    doms: &[FxHashSet<BlockId>],
    errors: &mut Vec<MirVerifyError>,
) {
    if defined_here.contains(&u) {
        return;
    }
    let Some(&def_bb) = defs.get(&u) else {
        errors.push(MirVerifyError {
            fn_name: f.name.clone(),
            block: Some(use_bb),
            message: format!("use of undefined SSA value {u}"),
        });
        return;
    };
    if def_bb == use_bb {
        errors.push(MirVerifyError {
            fn_name: f.name.clone(),
            block: Some(use_bb),
            message: format!("SSA value {u} used before its definition in {use_bb}"),
        });
    } else if !doms[use_bb.0 as usize].contains(&def_bb) {
        errors.push(MirVerifyError {
            fn_name: f.name.clone(),
            block: Some(use_bb),
            message: format!("def block {def_bb} does not dominate use of {u} in {use_bb}"),
        });
    }
}

pub(crate) fn collect_inst_uses(kind: &InstKind, out: &mut Vec<ValueId>) {
    match kind {
        InstKind::Copy(v)
        | InstKind::StoreLocal(_, v)
        | InstKind::Unary { val: v, .. }
        | InstKind::FieldProj { base: v, .. }
        | InstKind::DestFieldAddr { base: v, .. }
        | InstKind::DestLoad(v)
        | InstKind::MakeDynObject { value: v, .. }
        | InstKind::RcIncLocal(v)
        | InstKind::RcDecLocal(v)
        | InstKind::RcIncAtomic(v)
        | InstKind::RcDecAtomic(v)
        | InstKind::CowEnsureUnique { container: v }
        | InstKind::DetachIfShared { value: v }
        | InstKind::ArenaViewEnter { arena: v }
        | InstKind::ArenaViewExit { view: v }
        | InstKind::LexicalHandlerPush { value: v, .. }
        | InstKind::ClosureEnvLoad { env: v, .. }
        | InstKind::Reset { scrutinee: v, .. } => out.push(*v),
        InstKind::Binary { lhs, rhs, .. }
        | InstKind::IndexProj {
            base: lhs,
            index: rhs,
            ..
        }
        | InstKind::ClosureEnvStore {
            env: lhs,
            value: rhs,
            ..
        }
        | InstKind::BoundsCheck {
            container: lhs,
            index: rhs,
        }
        | InstKind::DestWrite {
            dest: lhs,
            value: rhs,
            ..
        } => {
            out.push(*lhs);
            out.push(*rhs);
        }
        InstKind::DisjointIndexCheck {
            container,
            idx_a,
            idx_b,
        } => {
            out.push(*container);
            out.push(*idx_a);
            out.push(*idx_b);
        }
        InstKind::AllocStruct { fields, .. } => {
            for (_, v) in fields {
                out.push(*v);
            }
        }
        InstKind::AllocEnum { fields, .. }
        | InstKind::MakeClosure {
            captures: fields, ..
        } => {
            out.extend(fields.iter().copied());
        }
        InstKind::Reuse { token, fields, .. } => {
            out.push(*token);
            out.extend(fields.iter().copied());
        }
        InstKind::CallDirect { args, .. } => {
            for (_, v) in args {
                out.push(*v);
            }
        }
        InstKind::CallClosure { callee, args } => {
            out.push(*callee);
            for (_, v) in args {
                out.push(*v);
            }
        }
        InstKind::CallDynTrait { receiver, args, .. } => {
            out.push(*receiver);
            for (_, v) in args {
                out.push(*v);
            }
        }
        InstKind::ConstInt(_)
        | InstKind::ConstFloat(_)
        | InstKind::ConstBool(_)
        | InstKind::ConstStr(_)
        | InstKind::ConstUnit
        | InstKind::LoadLocal(_)
        | InstKind::AddrOfLocal(_)
        | InstKind::DestSlot { .. }
        | InstKind::LexicalHandlerPop { .. } => {}
    }
}

pub(crate) fn collect_term_uses(term: &Terminator, out: &mut Vec<ValueId>) {
    match term {
        Terminator::Return(Some(v))
        | Terminator::Branch { cond: v, .. }
        | Terminator::SwitchTag { scrutinee: v, .. } => out.push(*v),
        Terminator::Goto { args, .. } => out.extend(args.iter().copied()),
        Terminator::Return(None) | Terminator::DeferEdge { .. } | Terminator::Unreachable => {}
    }
}
