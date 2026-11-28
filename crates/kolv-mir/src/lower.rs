//! HIR to typed SSA MIR lowering, including `with`/`defer` edges, `inout` projections, and `arena.view` scopes.

use kolv_cap::{CapCheckResult, CapsuleReturnKind, FnSafetySummary};
use kolv_hir::{
    AssignOp, BinaryOp, ExprId, ExprKind, FnId, HirFn, HirModule, Literal, LocalId,
    ModuleInterface, PatId, PatKind, StmtId, StmtKind, TypeExpr, UnaryOp,
};
use kolv_span::Span;
use kolv_syntax::PassMode;
use kolv_types::{Ty, TypecheckResult};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir::{
    BlockId, InstKind, LocalSlot, LocalSlotInfo, MirBlock, MirExternFn, MirFn, MirInst, MirModule,
    MirParam, ParamOwnership, PassTag, Provenance, Terminator, ValueId, local_kind_of,
};

struct DeferFrame {
    handlers: Vec<String>,
    deferred: Vec<(ExprId, Span)>,
}

/// Lowers a verified [`HirModule`] into initial SSA MIR before optimization passes.
#[allow(clippy::too_many_lines)]
pub fn lower_hir_to_mir(
    module: &HirModule,
    imports: &[&ModuleInterface],
    types: &TypecheckResult,
    safety: &CapCheckResult,
) -> MirModule {
    let mut structs = FxHashMap::default();
    let mut enums = FxHashMap::default();
    for imp in imports {
        collect_iface_types(imp, &mut structs, &mut enums);
    }
    collect_module_types(module, &mut structs, &mut enums);

    let mut impl_fn_self: FxHashMap<FnId, String> = FxHashMap::default();
    for im in &module.impls {
        if let Ty::Named { name, .. } = resolve_type_expr(&im.self_ty, &[]) {
            for &fid in &im.methods {
                impl_fn_self.insert(fid, name.clone());
            }
        }
    }
    let mut trait_fn_ids: FxHashSet<FnId> = FxHashSet::default();
    for tr in &module.traits {
        for &fid in &tr.methods {
            trait_fn_ids.insert(fid);
        }
    }

    let traits: FxHashMap<String, Vec<String>> = types
        .traits
        .iter()
        .map(|(name, ms)| (name.clone(), ms.iter().map(|m| m.name.clone()).collect()))
        .collect();

    let mut extern_fns = Vec::new();
    for func in &module.functions {
        if let Some(symbol) = &func.extern_symbol {
            let params = func
                .params
                .iter()
                .map(|p| {
                    let pty = types
                        .local_types
                        .get(p.local.0 as usize)
                        .cloned()
                        .filter(|t| !matches!(t, Ty::Error))
                        .or_else(|| p.ty.as_ref().map(|t| resolve_type_expr(t, &[])))
                        .unwrap_or(Ty::Int);
                    (ParamOwnership::from(p.mode), pty)
                })
                .collect();
            let ret_ty = func
                .ret_ty
                .as_ref()
                .map_or(Ty::Unit, |t| resolve_type_expr(t, &[]));
            extern_fns.push(MirExternFn {
                name: func.name.clone(),
                symbol: symbol.clone(),
                params,
                ret_ty,
                uses_dps: false,
                is_c_abi: true,
            });
        }
    }

    let empty_summary = FnSafetySummary {
        fn_name: String::new(),
        param_modes: Vec::new(),
        reads_only: false,
        fip_verified: false,
        reuse_sites: Vec::new(),
        capsule_returns: Vec::new(),
        disjoint_index_checks: Vec::new(),
        verified_arena_views: Vec::new(),
        bundle_call_modes: FxHashMap::default(),
    };

    let mut strings = Vec::new();
    let mut string_map = FxHashMap::default();
    let mut lifted_closures = Vec::new();
    let mut fnref_trampolines = FxHashMap::default();
    let mut functions = Vec::new();
    for func in &module.functions {
        if func.body.is_none() || trait_fn_ids.contains(&func.id) {
            continue;
        }
        let qualified_name = impl_fn_self
            .get(&func.id)
            .map_or_else(|| func.name.clone(), |s| format!("{s}.{}", func.name));
        let sum = safety
            .fn_summaries
            .get(&func.name)
            .unwrap_or(&empty_summary);
        let ctx = LowerCtx {
            module,
            types,
            safety,
            summary: sum,
            structs: &structs,
            strings: &mut strings,
            string_map: &mut string_map,
            lifted_closures: &mut lifted_closures,
            fnref_trampolines: &mut fnref_trampolines,
        };
        functions.push(FnBuilder::lower_fn(ctx, func, qualified_name));
    }
    functions.extend(lifted_closures);
    collect_referenced_imported_fns(imports, &functions, &mut extern_fns);

    MirModule {
        structs,
        repr_c_structs: types.repr_c_structs.clone(),
        enums,
        strings,
        traits,
        vtables: Vec::new(),
        extern_fns,
        functions,
    }
}

fn collect_referenced_imported_fns(
    imports: &[&ModuleInterface],
    functions: &[MirFn],
    extern_fns: &mut Vec<MirExternFn>,
) {
    if imports.is_empty() {
        return;
    }
    let local_names: FxHashSet<&str> = functions.iter().map(|f| f.name.as_str()).collect();
    let mut seen_externs: FxHashSet<String> = extern_fns.iter().map(|e| e.name.clone()).collect();
    let mut referenced: FxHashSet<&str> = FxHashSet::default();
    for f in functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let InstKind::CallDirect { callee, .. } = &inst.kind
                    && !local_names.contains(callee.as_str())
                    && !seen_externs.contains(callee.as_str())
                {
                    referenced.insert(callee.as_str());
                }
            }
        }
    }
    if referenced.is_empty() {
        return;
    }
    for imp in imports {
        for sig in &imp.functions {
            if !referenced.contains(sig.name.as_str()) || !seen_externs.insert(sig.name.clone()) {
                continue;
            }
            let gps: Vec<String> = sig.generic_params.iter().map(|g| g.name.clone()).collect();
            let params = sig
                .params
                .iter()
                .map(|(_, mode, ty)| {
                    let pty = ty.as_ref().map_or(Ty::Int, |t| resolve_type_expr(t, &gps));
                    (ParamOwnership::from(*mode), pty)
                })
                .collect();
            let ret_ty = sig
                .ret_ty
                .as_ref()
                .map_or(Ty::Unit, |t| resolve_type_expr(t, &gps));
            let is_c_abi = sig.extern_symbol.is_some() || sig.export_symbol.is_some();
            let symbol = sig
                .extern_symbol
                .clone()
                .or_else(|| sig.export_symbol.clone())
                .unwrap_or_else(|| sig.name.clone());
            extern_fns.push(MirExternFn {
                name: sig.name.clone(),
                symbol,
                params,
                ret_ty,
                uses_dps: false,
                is_c_abi,
            });
        }
    }
}

struct LowerCtx<'a> {
    module: &'a HirModule,
    types: &'a TypecheckResult,
    safety: &'a CapCheckResult,
    summary: &'a FnSafetySummary,
    structs: &'a FxHashMap<String, Vec<(String, Ty)>>,
    strings: &'a mut Vec<String>,
    string_map: &'a mut FxHashMap<String, u32>,
    lifted_closures: &'a mut Vec<MirFn>,
    fnref_trampolines: &'a mut FxHashMap<(String, String), String>,
}

type CaptureEnvMap = (LocalSlot, FxHashMap<LocalId, (u32, bool)>);

struct FnBuilder<'a> {
    ctx: LowerCtx<'a>,
    fn_name: String,
    ret_ty: Ty,
    capture_env: Option<CaptureEnvMap>,
    blocks: Vec<MirBlock>,
    cur_bb: BlockId,
    locals: Vec<LocalSlotInfo>,
    hir_to_slot: FxHashMap<LocalId, LocalSlot>,
    value_types: Vec<Ty>,
    loop_stack: Vec<(BlockId, BlockId)>,
    defer_stack: Vec<DeferFrame>,
    capsule_exit_meta: Vec<(ValueId, CapsuleReturnKind)>,
    terminated: bool,
    synthetic_counter: u32,
}

impl<'a> FnBuilder<'a> {
    fn lower_fn(ctx: LowerCtx<'a>, func: &HirFn, fn_name: String) -> MirFn {
        let gps: Vec<String> = func.generic_params.iter().map(|g| g.name.clone()).collect();
        let ret_ty = func
            .ret_ty
            .as_ref()
            .map_or(Ty::Unit, |t| resolve_type_expr(t, &gps));

        let entry = BlockId(0);
        let mut b = Self {
            ctx,
            fn_name: fn_name.clone(),
            ret_ty: ret_ty.clone(),
            capture_env: None,
            blocks: vec![MirBlock {
                id: entry,
                label: "entry".to_owned(),
                params: Vec::new(),
                insts: Vec::new(),
                term: Terminator::Unreachable,
                is_defer_cleanup: false,
            }],
            cur_bb: entry,
            locals: Vec::new(),
            hir_to_slot: FxHashMap::default(),
            value_types: Vec::new(),
            loop_stack: Vec::new(),
            defer_stack: Vec::new(),
            capsule_exit_meta: Vec::new(),
            terminated: false,
            synthetic_counter: 0,
        };

        let mut params = Vec::new();
        for p in &func.params {
            let ty = b
                .ctx
                .types
                .local_types
                .get(p.local.0 as usize)
                .cloned()
                .filter(|t| !matches!(t, Ty::Error))
                .or_else(|| p.ty.as_ref().map(|t| resolve_type_expr(t, &gps)))
                .unwrap_or(Ty::Error);
            let slot = b.ensure_local_slot(p.local, &ty);
            params.push(MirParam {
                slot,
                name: p.name.clone(),
                ownership: ParamOwnership::from(p.mode),
                ty,
            });
        }

        let tail_val = func
            .body
            .as_ref()
            .and_then(|body| b.lower_stmt_list(body, func.span));

        if !b.terminated {
            let coerced_tail = tail_val.map(|v| b.coerce_if_dyn(v, &ret_ty, func.span));
            b.emit_scope_cleanups(func.span);
            let ret_val = if ret_ty == Ty::Unit {
                None
            } else {
                Some(coerced_tail.unwrap_or_else(|| b.emit_unit_for_ty(&ret_ty, func.span)))
            };
            b.finish_term(Terminator::Return(ret_val));
        }

        MirFn {
            name: fn_name,
            export_symbol: func.export_symbol.clone(),
            is_closure: false,
            closure_capture_tys: Vec::new(),
            generic_params: gps,
            params,
            ret_ty,
            is_fip: func.is_fip,
            uses_dps: false,
            uses_trmc: false,
            locals: b.locals,
            value_types: b.value_types,
            blocks: b.blocks,
            entry,
            capsule_exit_meta: b.capsule_exit_meta,
        }
    }

    fn fresh_val(&mut self, ty: Ty) -> ValueId {
        let id = ValueId(self.value_types.len() as u32);
        self.value_types.push(ty);
        id
    }

    fn new_block(&mut self, label: impl Into<String>, is_defer_cleanup: bool) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(MirBlock {
            id,
            label: label.into(),
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Unreachable,
            is_defer_cleanup,
        });
        id
    }

    fn switch_to(&mut self, bb: BlockId) {
        self.cur_bb = bb;
        self.terminated = !matches!(self.blocks[bb.0 as usize].term, Terminator::Unreachable);
    }

    fn emit_val(&mut self, ty: Ty, kind: InstKind, span: Span, origin: Provenance) -> ValueId {
        let id = self.fresh_val(ty.clone());
        self.blocks[self.cur_bb.0 as usize].insts.push(MirInst {
            result: Some(id),
            ty,
            kind,
            span,
            origin,
        });
        id
    }

    fn emit_void(&mut self, ty: Ty, kind: InstKind, span: Span, origin: Provenance) {
        self.blocks[self.cur_bb.0 as usize].insts.push(MirInst {
            result: None,
            ty,
            kind,
            span,
            origin,
        });
    }

    fn emit_unit(&mut self, span: Span) -> ValueId {
        self.emit_val(
            Ty::Unit,
            InstKind::ConstUnit,
            span,
            Provenance::new(PassTag::Lowering, "unit"),
        )
    }

    fn finish_term(&mut self, term: Terminator) {
        if !self.terminated {
            self.blocks[self.cur_bb.0 as usize].term = term;
            self.terminated = true;
        }
    }

    fn value_ty(&self, id: ValueId) -> &Ty {
        &self.value_types[id.0 as usize]
    }

    fn ensure_local_slot(&mut self, lid: LocalId, fallback_ty: &Ty) -> LocalSlot {
        if let Some(&slot) = self.hir_to_slot.get(&lid) {
            return slot;
        }
        let info = self.ctx.module.local(lid);
        let ty = self
            .ctx
            .types
            .local_types
            .get(lid.0 as usize)
            .cloned()
            .filter(|t| !matches!(t, Ty::Error))
            .unwrap_or_else(|| fallback_ty.clone());
        let kind = local_kind_of(&ty, self.ctx.structs);
        let slot = LocalSlot(self.locals.len() as u32);
        self.locals.push(LocalSlotInfo {
            slot,
            name: info.name.clone(),
            ty,
            kind,
            is_mut: info.is_mut,
        });
        self.hir_to_slot.insert(lid, slot);
        slot
    }

    fn expr_ty(&self, id: ExprId) -> Ty {
        self.ctx
            .types
            .expr_types
            .get(id.0 as usize)
            .cloned()
            .unwrap_or(Ty::Error)
    }

    fn lower_stmt_list(&mut self, stmts: &[StmtId], fallback_span: Span) -> Option<ValueId> {
        let mut last_val = None;
        for (idx, &sid) in stmts.iter().enumerate() {
            if self.terminated {
                break;
            }
            let stmt = self.ctx.module.stmt(sid);
            match &stmt.kind {
                StmtKind::Defer { expr } => {
                    if let Some(frame) = self.defer_stack.last_mut() {
                        frame.deferred.push((*expr, stmt.span));
                    } else {
                        return self.lower_standalone_defer(*expr, &stmts[idx + 1..], stmt.span);
                    }
                }
                StmtKind::With { pat, init, body } => {
                    self.lower_with_stmt(*pat, *init, body, stmt.span);
                    last_val = None;
                }
                _ => {
                    last_val = self.lower_single_stmt(sid);
                }
            }
        }
        let _ = fallback_span;
        last_val
    }

    fn lower_standalone_defer(
        &mut self,
        expr: ExprId,
        rest: &[StmtId],
        span: Span,
    ) -> Option<ValueId> {
        let body_bb = self.new_block("defer_scope_body", false);
        let cleanup_bb = self.new_block("defer_cleanup", true);
        let resume_bb = self.new_block("defer_resume", false);
        self.finish_term(Terminator::DeferEdge {
            body_bb,
            cleanup_bb,
            resume_bb,
        });

        self.switch_to(body_bb);
        self.defer_stack.push(DeferFrame {
            handlers: Vec::new(),
            deferred: vec![(expr, span)],
        });
        let last_val = self.lower_stmt_list(rest, span);
        let frame = self.defer_stack.pop();
        if !self.terminated {
            self.finish_term(Terminator::Goto {
                target: cleanup_bb,
                args: Vec::new(),
            });
        }

        self.switch_to(cleanup_bb);
        if let Some(f) = frame {
            self.emit_frame_cleanup(&f);
        }
        self.finish_term(Terminator::Goto {
            target: resume_bb,
            args: Vec::new(),
        });

        self.switch_to(resume_bb);
        last_val
    }

    fn lower_with_stmt(&mut self, pat: PatId, init: ExprId, body: &[StmtId], span: Span) {
        let init_val = self.lower_expr(init);
        let init_ty = self.value_ty(init_val).clone();
        let mut handlers = Vec::new();
        self.bind_pattern(pat, init_val, &init_ty, &mut handlers, span);
        for h in &handlers {
            self.emit_void(
                Ty::Unit,
                InstKind::LexicalHandlerPush {
                    name: h.clone(),
                    value: init_val,
                },
                span,
                Provenance::new(PassTag::Defer, "lexical `with` handler push"),
            );
        }

        let body_bb = self.new_block("with_body", false);
        let cleanup_bb = self.new_block("with_defer_cleanup", true);
        let resume_bb = self.new_block("with_resume", false);
        self.finish_term(Terminator::DeferEdge {
            body_bb,
            cleanup_bb,
            resume_bb,
        });

        self.switch_to(body_bb);
        self.defer_stack.push(DeferFrame {
            handlers,
            deferred: Vec::new(),
        });
        self.lower_stmt_list(body, span);
        let frame = self.defer_stack.pop();
        if !self.terminated {
            self.finish_term(Terminator::Goto {
                target: cleanup_bb,
                args: Vec::new(),
            });
        }

        self.switch_to(cleanup_bb);
        if let Some(f) = frame {
            self.emit_frame_cleanup(&f);
        }
        self.finish_term(Terminator::Goto {
            target: resume_bb,
            args: Vec::new(),
        });

        self.switch_to(resume_bb);
    }

    fn emit_frame_cleanup(&mut self, frame: &DeferFrame) {
        for &(eid, dspan) in frame.deferred.iter().rev() {
            let _ = self.lower_expr(eid);
            let _ = dspan;
        }
        for h in frame.handlers.iter().rev() {
            self.emit_void(
                Ty::Unit,
                InstKind::LexicalHandlerPop { name: h.clone() },
                Span::empty(kolv_span::FileId(0), 0),
                Provenance::new(PassTag::Defer, "lexical `with` handler pop"),
            );
        }
    }

    fn emit_scope_cleanups(&mut self, _span: Span) {
        type SavedFrame = (Vec<(ExprId, Span)>, Vec<String>);
        let frames: Vec<SavedFrame> = self
            .defer_stack
            .iter()
            .rev()
            .map(|f| (f.deferred.clone(), f.handlers.clone()))
            .collect();
        for (deferred, handlers) in frames {
            for (eid, _dspan) in deferred.into_iter().rev() {
                let _ = self.lower_expr(eid);
            }
            for h in handlers.into_iter().rev() {
                self.emit_void(
                    Ty::Unit,
                    InstKind::LexicalHandlerPop { name: h },
                    Span::empty(kolv_span::FileId(0), 0),
                    Provenance::new(PassTag::Defer, "early-exit handler pop"),
                );
            }
        }
    }

    fn lower_single_stmt(&mut self, sid: StmtId) -> Option<ValueId> {
        let stmt = self.ctx.module.stmt(sid);
        match &stmt.kind {
            StmtKind::Let { pat, ty, init, .. } => {
                let mut val = self.lower_expr(*init);
                let expected = match &self.ctx.module.pat(*pat).kind {
                    PatKind::Bind { local, .. } => {
                        self.ctx.types.local_types.get(local.0 as usize).cloned()
                    }
                    _ => None,
                }
                .or_else(|| ty.as_ref().map(|t| resolve_type_expr(t, &[])));
                if let Some(exp) = expected {
                    val = self.coerce_if_dyn(val, &exp, stmt.span);
                }
                let val_ty = self.value_ty(val).clone();
                let mut unused = Vec::new();
                self.bind_pattern(*pat, val, &val_ty, &mut unused, stmt.span);
                None
            }
            StmtKind::Return { expr } => {
                let val = expr.map(|e| {
                    let v = self.lower_expr(e);
                    let rt = self.ret_ty.clone();
                    self.coerce_if_dyn(v, &rt, stmt.span)
                });
                self.emit_scope_cleanups(stmt.span);
                self.finish_term(Terminator::Return(val));
                None
            }
            StmtKind::Break => {
                if let Some(&(_, break_bb)) = self.loop_stack.last() {
                    self.finish_term(Terminator::Goto {
                        target: break_bb,
                        args: Vec::new(),
                    });
                }
                None
            }
            StmtKind::Continue => {
                if let Some(&(cont_bb, _)) = self.loop_stack.last() {
                    self.finish_term(Terminator::Goto {
                        target: cont_bb,
                        args: Vec::new(),
                    });
                }
                None
            }
            StmtKind::For { pat, iter, body } => {
                self.lower_for(*pat, *iter, body, stmt.span);
                None
            }
            StmtKind::While { cond, body } => {
                self.lower_while(*cond, body);
                None
            }
            StmtKind::Assign { op, target, value } => {
                self.lower_assign(*op, *target, *value, stmt.span);
                None
            }
            StmtKind::Expr { expr } => Some(self.lower_expr(*expr)),
            StmtKind::Defer { .. } | StmtKind::With { .. } => None,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_assign(&mut self, op: AssignOp, target: ExprId, value: ExprId, span: Span) {
        let rhs_val = self.lower_expr(value);
        let rhs_ty = self.value_ty(rhs_val).clone();

        if let ExprKind::Index { base, args } = &self.ctx.module.expr(target).kind {
            let base_val = self.lower_expr(*base);
            let idx_val = if let Some(&a) = args.first() {
                self.lower_expr(a)
            } else {
                self.emit_unit(span)
            };
            if !self.is_inout_root_expr(*base)
                && local_kind_of(self.value_ty(base_val), self.ctx.structs)
                    == crate::ir::LocalKind::CowContainer
            {
                self.emit_void(
                    Ty::Unit,
                    InstKind::CowEnsureUnique {
                        container: base_val,
                    },
                    span,
                    Provenance::new(PassTag::Lowering, "COW unique before indexed mutation"),
                );
            }
            self.emit_void(
                Ty::Unit,
                InstKind::BoundsCheck {
                    container: base_val,
                    index: idx_val,
                },
                span,
                Provenance::new(PassTag::Lowering, "slice/map write bounds check"),
            );
            let proj = self.emit_val(
                rhs_ty.clone(),
                InstKind::IndexProj {
                    base: base_val,
                    index: idx_val,
                    mutable: true,
                },
                span,
                Provenance::new(PassTag::Lowering, "mutable index slot"),
            );
            let final_v = apply_assign_op(self, op, proj, rhs_val, &rhs_ty, span);
            let _ = self.emit_val(
                Ty::Unit,
                InstKind::DestWrite {
                    dest: proj,
                    field_offset: 0,
                    value: final_v,
                },
                span,
                Provenance::new(PassTag::Lowering, "write indexed slot"),
            );
            return;
        }

        if let ExprKind::Field { base, name } = &self.ctx.module.expr(target).kind {
            self.lower_field_assign(op, *base, name, rhs_val, &rhs_ty, span);
            return;
        }

        if let ExprKind::Path {
            local: Some(lid), ..
        } = &self.ctx.module.expr(target).kind
        {
            if !self.hir_to_slot.contains_key(lid)
                && let Some((env_slot, caps)) = &self.capture_env
                && let Some(&(cap_idx, true)) = caps.get(lid)
            {
                let env_s = *env_slot;
                let env = self.emit_val(
                    Ty::Named {
                        name: "RawPtr".to_owned(),
                        args: Vec::new(),
                    },
                    InstKind::LoadLocal(env_s),
                    span,
                    Provenance::new(PassTag::Lowering, "load closure env for store"),
                );
                let final_v = if op == AssignOp::Assign {
                    rhs_val
                } else {
                    let cur = self.emit_val(
                        rhs_ty.clone(),
                        InstKind::ClosureEnvLoad {
                            env,
                            index: cap_idx,
                            by_ref: true,
                        },
                        span,
                        Provenance::new(PassTag::Lowering, "load captured compound lhs"),
                    );
                    apply_assign_op(self, op, cur, rhs_val, &rhs_ty, span)
                };
                self.emit_void(
                    Ty::Unit,
                    InstKind::ClosureEnvStore {
                        env,
                        index: cap_idx,
                        value: final_v,
                    },
                    span,
                    Provenance::new(PassTag::Lowering, "store captured local"),
                );
                return;
            }
            let slot = self.ensure_local_slot(*lid, &rhs_ty);
            let final_v = if op == AssignOp::Assign {
                rhs_val
            } else {
                let cur = self.emit_val(
                    rhs_ty.clone(),
                    InstKind::LoadLocal(slot),
                    span,
                    Provenance::new(PassTag::Lowering, "load compound-assign lhs"),
                );
                apply_assign_op(self, op, cur, rhs_val, &rhs_ty, span)
            };
            self.emit_void(
                Ty::Unit,
                InstKind::StoreLocal(slot, final_v),
                span,
                Provenance::new(PassTag::Lowering, "store local"),
            );
        }
    }

    fn lower_field_assign(
        &mut self,
        op: AssignOp,
        base: ExprId,
        field: &str,
        rhs_val: ValueId,
        rhs_ty: &Ty,
        span: Span,
    ) {
        let base_val = self.lower_expr(base);
        let base_ty = self.value_ty(base_val).clone();
        let field_idx = match &base_ty {
            Ty::Named { name, .. } => self
                .ctx
                .structs
                .get(name)
                .and_then(|fs| fs.iter().position(|(fname, _)| fname == field))
                .unwrap_or(0),
            _ => 0,
        };
        let field_offset = 1 + u32::try_from(field_idx).unwrap_or(0);
        let final_v = if op == AssignOp::Assign {
            rhs_val
        } else {
            let cur = self.emit_val(
                rhs_ty.clone(),
                InstKind::FieldProj {
                    base: base_val,
                    field: field.to_owned(),
                    mutable: false,
                },
                span,
                Provenance::new(PassTag::Lowering, "load compound-assign field"),
            );
            apply_assign_op(self, op, cur, rhs_val, rhs_ty, span)
        };
        self.emit_void(
            Ty::Unit,
            InstKind::DestWrite {
                dest: base_val,
                field_offset,
                value: final_v,
            },
            span,
            Provenance::new(PassTag::Lowering, format!("write struct field `{field}`")),
        );
    }

    fn lower_for(&mut self, pat: PatId, iter: ExprId, body: &[StmtId], span: Span) {
        let (start_val, end_val, elem_ty) = self.lower_for_bounds(iter, span);

        let head_bb = self.new_block("for_head", false);
        let iv = self.fresh_val(elem_ty.clone());
        self.blocks[head_bb.0 as usize]
            .params
            .push((iv, elem_ty.clone()));
        let body_bb = self.new_block("for_body", false);
        let latch_bb = self.new_block("for_latch", false);
        let exit_bb = self.new_block("for_exit", false);

        self.finish_term(Terminator::Goto {
            target: head_bb,
            args: vec![start_val],
        });

        self.switch_to(head_bb);
        let cond = self.emit_val(
            Ty::Bool,
            InstKind::Binary {
                op: BinaryOp::Lt,
                lhs: iv,
                rhs: end_val,
            },
            span,
            Provenance::new(PassTag::Lowering, "loop bound"),
        );
        self.finish_term(Terminator::Branch {
            cond,
            then_bb: body_bb,
            else_bb: exit_bb,
        });

        self.switch_to(body_bb);
        let mut unused = Vec::new();
        self.bind_pattern(pat, iv, &elem_ty, &mut unused, span);
        self.loop_stack.push((latch_bb, exit_bb));
        self.lower_stmt_list(body, span);
        self.loop_stack.pop();
        if !self.terminated {
            self.finish_term(Terminator::Goto {
                target: latch_bb,
                args: Vec::new(),
            });
        }

        self.switch_to(latch_bb);
        let one = self.emit_val(
            Ty::Int,
            InstKind::ConstInt(1),
            span,
            Provenance::new(PassTag::Lowering, "loop step"),
        );
        let next = self.emit_val(
            Ty::Int,
            InstKind::Binary {
                op: BinaryOp::Add,
                lhs: iv,
                rhs: one,
            },
            span,
            Provenance::new(PassTag::Lowering, "loop next"),
        );
        self.finish_term(Terminator::Goto {
            target: head_bb,
            args: vec![next],
        });

        self.switch_to(exit_bb);
    }

    fn lower_for_bounds(&mut self, iter: ExprId, span: Span) -> (ValueId, ValueId, Ty) {
        if let ExprKind::Range { start, end, .. } = &self.ctx.module.expr(iter).kind {
            let s = if let Some(se) = start {
                self.lower_expr(*se)
            } else {
                self.emit_val(
                    Ty::Int,
                    InstKind::ConstInt(0),
                    span,
                    Provenance::new(PassTag::Lowering, "range start"),
                )
            };
            let e = if let Some(ee) = end {
                self.lower_expr(*ee)
            } else {
                self.emit_val(
                    Ty::Int,
                    InstKind::ConstInt(0),
                    span,
                    Provenance::new(PassTag::Lowering, "range end"),
                )
            };
            return (s, e, Ty::Int);
        }
        let col = self.lower_expr(iter);
        let z = self.emit_val(
            Ty::Int,
            InstKind::ConstInt(0),
            span,
            Provenance::new(PassTag::Lowering, "loop start"),
        );
        let n = self.emit_val(
            Ty::Int,
            InstKind::CallDirect {
                callee: "len".to_owned(),
                args: vec![(ParamOwnership::BorrowIn, col)],
            },
            span,
            Provenance::new(PassTag::Lowering, "iter len"),
        );
        (z, n, Ty::Int)
    }

    fn lower_while(&mut self, cond: ExprId, body: &[StmtId]) {
        let head_bb = self.new_block("while_head", false);
        let body_bb = self.new_block("while_body", false);
        let exit_bb = self.new_block("while_exit", false);
        self.finish_term(Terminator::Goto {
            target: head_bb,
            args: Vec::new(),
        });

        self.switch_to(head_bb);
        let cval = self.lower_expr(cond);
        self.finish_term(Terminator::Branch {
            cond: cval,
            then_bb: body_bb,
            else_bb: exit_bb,
        });

        self.switch_to(body_bb);
        self.loop_stack.push((head_bb, exit_bb));
        let span = self.ctx.module.expr(cond).span;
        self.lower_stmt_list(body, span);
        self.loop_stack.pop();
        if !self.terminated {
            self.finish_term(Terminator::Goto {
                target: head_bb,
                args: Vec::new(),
            });
        }

        self.switch_to(exit_bb);
    }

    #[allow(clippy::too_many_lines)]
    fn lower_expr(&mut self, id: ExprId) -> ValueId {
        let expr = self.ctx.module.expr(id);
        let ty = self.expr_ty(id);
        let span = expr.span;
        match &expr.kind {
            ExprKind::Literal { lit, raw } => {
                let kind = *lit;
                if kind == Literal::Str {
                    let s = unescape_kolv_string(raw);
                    return self.lower_str_literal(s, &ty, span);
                }
                self.lower_literal(kind, &ty, span)
            }
            ExprKind::Path { name, local } => self.lower_path_expr(name, *local, ty, span),
            ExprKind::Unary { op, expr: inner } => {
                let val = self.lower_expr(*inner);
                let kind = if *op == UnaryOp::Take {
                    InstKind::Copy(val)
                } else {
                    InstKind::Unary { op: *op, val }
                };
                self.emit_val(
                    ty,
                    kind,
                    span,
                    Provenance::new(PassTag::Lowering, "unary op"),
                )
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let lv = self.lower_expr(*lhs);
                let rv = self.lower_expr(*rhs);
                self.emit_val(
                    ty,
                    InstKind::Binary {
                        op: *op,
                        lhs: lv,
                        rhs: rv,
                    },
                    span,
                    Provenance::new(PassTag::Lowering, "binary op"),
                )
            }
            ExprKind::Try(inner) => self.lower_expr(*inner),
            ExprKind::Field { base, name } => {
                let bv = self.lower_expr(*base);
                self.emit_val(
                    ty,
                    InstKind::FieldProj {
                        base: bv,
                        field: name.clone(),
                        mutable: false,
                    },
                    span,
                    Provenance::new(PassTag::Lowering, format!("field `{name}`")),
                )
            }
            ExprKind::Index { base, args } => self.lower_index_expr(*base, args, ty, span),
            ExprKind::Tuple(elems) | ExprKind::List(elems) => {
                let elem_hint = match &ty {
                    Ty::Named { name, args } if matches!(name.as_str(), "Vec" | "Slice") => {
                        args.first().cloned()
                    }
                    _ => None,
                };
                let tuple_hints = match &ty {
                    Ty::Tuple(ts) => Some(ts.clone()),
                    _ => None,
                };
                let fields = elems
                    .iter()
                    .enumerate()
                    .map(|(i, e)| {
                        let mut ev = self.lower_expr(*e);
                        if let Some(et) = &elem_hint {
                            ev = self.coerce_if_dyn(ev, et, span);
                        } else if let Some(ts) = &tuple_hints
                            && let Some(et) = ts.get(i)
                        {
                            ev = self.coerce_if_dyn(ev, et, span);
                        }
                        (format!("_{i}"), ev)
                    })
                    .collect();
                self.emit_val(
                    ty,
                    InstKind::AllocStruct {
                        name: "TupleOrList".to_owned(),
                        fields,
                    },
                    span,
                    Provenance::new(PassTag::Lowering, "aggregate construction"),
                )
            }
            ExprKind::Call { callee, args } => self.lower_call(id, *callee, args, ty, span),
            ExprKind::Closure {
                params,
                body_stmts,
                body_expr,
            } => self.lower_closure(params, body_stmts, *body_expr, ty, span),
            ExprKind::If {
                cond,
                then_stmts,
                elifs,
                else_stmts,
            } => self.lower_if(*cond, then_stmts, elifs, else_stmts.as_deref(), &ty, span),
            ExprKind::Match { scrutinee, arms } => self.lower_match(*scrutinee, arms, &ty, span),
            ExprKind::Range { .. } | ExprKind::Error => self.emit_unit(span),
        }
    }

    fn lower_path_expr(
        &mut self,
        name: &str,
        local: Option<LocalId>,
        ty: Ty,
        span: Span,
    ) -> ValueId {
        if let Some(lid) = local {
            if !self.hir_to_slot.contains_key(&lid)
                && let Some((env_slot, caps)) = &self.capture_env
                && let Some(&(cap_idx, by_ref)) = caps.get(&lid)
            {
                let env_s = *env_slot;
                let env = self.emit_val(
                    Ty::Named {
                        name: "RawPtr".to_owned(),
                        args: Vec::new(),
                    },
                    InstKind::LoadLocal(env_s),
                    span,
                    Provenance::new(PassTag::Lowering, "load closure env"),
                );
                return self.emit_val(
                    ty,
                    InstKind::ClosureEnvLoad {
                        env,
                        index: cap_idx,
                        by_ref,
                    },
                    span,
                    Provenance::new(PassTag::Lowering, format!("load capture `{name}`")),
                );
            }
            let slot = self.ensure_local_slot(lid, &ty);
            self.emit_val(
                ty,
                InstKind::LoadLocal(slot),
                span,
                Provenance::new(PassTag::Lowering, format!("load `{name}`")),
            )
        } else if self.ctx.types.enum_ctors.contains(name) {
            let enum_name = find_enum_of_ctor(self.ctx.module, name);
            self.emit_val(
                ty,
                InstKind::AllocEnum {
                    enum_name,
                    variant: name.to_owned(),
                    fields: Vec::new(),
                },
                span,
                Provenance::new(PassTag::Lowering, "unit enum constructor"),
            )
        } else if let Ty::Fn {
            params,
            ret,
            is_esc,
        } = &ty
            && self.ctx.types.fn_sigs.contains_key(name)
        {
            let tramp_name = self.ensure_fnref_trampoline(name, params, ret, span);
            let is_esc = *is_esc;
            self.emit_val(
                ty,
                InstKind::MakeClosure {
                    fn_name: tramp_name,
                    is_esc,
                    captures: Vec::new(),
                },
                span,
                Provenance::new(PassTag::Lowering, format!("fnref closure `{name}`")),
            )
        } else {
            self.emit_val(
                ty,
                InstKind::ConstUnit,
                span,
                Provenance::new(PassTag::Lowering, format!("global symbol `{name}`")),
            )
        }
    }

    fn lower_index_expr(&mut self, base: ExprId, args: &[ExprId], ty: Ty, span: Span) -> ValueId {
        let bv = self.lower_expr(base);
        let iv = if let Some(&a) = args.first() {
            self.lower_expr(a)
        } else {
            self.emit_unit(span)
        };
        self.emit_void(
            Ty::Unit,
            InstKind::BoundsCheck {
                container: bv,
                index: iv,
            },
            span,
            Provenance::new(PassTag::Lowering, "slice/container bounds check"),
        );
        self.emit_val(
            ty,
            InstKind::IndexProj {
                base: bv,
                index: iv,
                mutable: false,
            },
            span,
            Provenance::new(PassTag::Lowering, "index proj"),
        )
    }

    fn lower_literal(&mut self, lit: Literal, ty: &Ty, span: Span) -> ValueId {
        let kind = match lit {
            Literal::Int(n) => InstKind::ConstInt(n),
            Literal::FloatBits(b) => InstKind::ConstFloat(b),
            Literal::Bool(b) => InstKind::ConstBool(b),
            Literal::Str => InstKind::ConstStr(0),
        };
        self.emit_val(
            ty.clone(),
            kind,
            span,
            Provenance::new(PassTag::Lowering, "literal"),
        )
    }

    fn lower_str_literal(&mut self, value: String, ty: &Ty, span: Span) -> ValueId {
        let idx = if let Some(&existing) = self.ctx.string_map.get(&value) {
            existing
        } else {
            let id = u32::try_from(self.ctx.strings.len()).unwrap_or(0);
            self.ctx.strings.push(value.clone());
            self.ctx.string_map.insert(value, id);
            id
        };
        self.emit_val(
            ty.clone(),
            InstKind::ConstStr(idx),
            span,
            Provenance::new(PassTag::Lowering, "string literal"),
        )
    }
}

fn unescape_kolv_string(raw: &str) -> String {
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('0') => out.push('\0'),
                Some('\\') | None => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

impl FnBuilder<'_> {
    fn lower_call(
        &mut self,
        call_id: ExprId,
        callee: ExprId,
        args: &[kolv_hir::CallArg],
        ty: Ty,
        span: Span,
    ) -> ValueId {
        for check in &self.ctx.summary.disjoint_index_checks {
            if check.span == span {
                let root_slot = self.ensure_local_slot(check.root, &Ty::Error);
                let root_ty = self.locals[root_slot.0 as usize].ty.clone();
                let root_v = self.emit_val(
                    root_ty,
                    InstKind::LoadLocal(root_slot),
                    span,
                    Provenance::new(PassTag::Lowering, "load disjoint target"),
                );
                let a = self.lower_expr(check.idx_a);
                let b = self.lower_expr(check.idx_b);
                self.emit_void(
                    Ty::Unit,
                    InstKind::DisjointIndexCheck {
                        container: root_v,
                        idx_a: a,
                        idx_b: b,
                    },
                    span,
                    Provenance::new(PassTag::Lowering, "Tree-Borrows disjoint index check"),
                );
            }
        }

        if let ExprKind::Path { name, local: None } = &self.ctx.module.expr(callee).kind {
            return self.lower_named_call(call_id, name, args, ty, span);
        }

        if let ExprKind::Field { base, name } = &self.ctx.module.expr(callee).kind {
            return self.lower_method_call(call_id, *base, name, args, ty, span);
        }

        let callee_val = self.lower_expr(callee);
        let fn_params = match self.value_ty(callee_val).clone() {
            Ty::Fn { params, .. } => params,
            _ => Vec::new(),
        };
        let arg_vals: Vec<(ParamOwnership, ValueId)> = args
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let mut v = self.lower_expr(a.expr);
                let mode = fn_params
                    .get(i)
                    .map_or(ParamOwnership::BorrowIn, |(m, _)| ParamOwnership::from(*m));
                if let Some((_, pty)) = fn_params.get(i) {
                    v = self.coerce_if_dyn(v, pty, a.span);
                }
                (mode, v)
            })
            .collect();
        self.emit_val(
            ty,
            InstKind::CallClosure {
                callee: callee_val,
                args: arg_vals,
            },
            span,
            Provenance::new(PassTag::Lowering, "closure call"),
        )
    }

    fn coerce_if_dyn(&mut self, val: ValueId, expected: &Ty, span: Span) -> ValueId {
        if let Ty::DynTrait(tr) = expected
            && !matches!(self.value_ty(val), Ty::DynTrait(_))
        {
            let concrete_ty = match self.value_ty(val) {
                Ty::Named { name, .. } => name.clone(),
                other => other.to_string(),
            };
            let note = format!("box `{concrete_ty}` as `dyn {tr}`");
            return self.emit_val(
                expected.clone(),
                InstKind::MakeDynObject {
                    concrete_ty,
                    trait_name: tr.clone(),
                    value: val,
                },
                span,
                Provenance::new(PassTag::Lowering, note),
            );
        }
        val
    }

    #[allow(clippy::too_many_lines)]
    fn ensure_fnref_trampoline(
        &mut self,
        fn_name: &str,
        params: &[(PassMode, Ty)],
        ret: &Ty,
        span: Span,
    ) -> String {
        let key = (fn_name.to_owned(), format!("{params:?}->{ret}"));
        if let Some(existing) = self.ctx.fnref_trampolines.get(&key) {
            return existing.clone();
        }
        let tramp_name = format!(
            "__closure_fnref_{}_{}",
            fn_name,
            self.ctx.lifted_closures.len()
        );
        let mut locals = Vec::new();
        let mut mir_params = Vec::with_capacity(params.len() + 1);
        let mut value_types = Vec::new();
        let mut insts = Vec::new();
        let mut call_args = Vec::with_capacity(params.len());

        for (i, (mode, pty)) in params.iter().enumerate() {
            let slot = LocalSlot(locals.len() as u32);
            let pname = format!("_a{i}");
            locals.push(LocalSlotInfo {
                slot,
                name: pname.clone(),
                ty: pty.clone(),
                kind: local_kind_of(pty, self.ctx.structs),
                is_mut: false,
            });
            mir_params.push(MirParam {
                slot,
                name: pname,
                ownership: ParamOwnership::from(*mode),
                ty: pty.clone(),
            });
            let loaded = ValueId(value_types.len() as u32);
            value_types.push(pty.clone());
            insts.push(MirInst {
                result: Some(loaded),
                ty: pty.clone(),
                kind: InstKind::LoadLocal(slot),
                span,
                origin: Provenance::new(PassTag::Lowering, "load fnref trampoline arg"),
            });
            call_args.push((ParamOwnership::from(*mode), loaded));
        }

        let env_ty = Ty::Named {
            name: "RawPtr".to_owned(),
            args: Vec::new(),
        };
        let env_slot = LocalSlot(locals.len() as u32);
        locals.push(LocalSlotInfo {
            slot: env_slot,
            name: "__env".to_owned(),
            ty: env_ty.clone(),
            kind: crate::ir::LocalKind::Unboxed,
            is_mut: false,
        });
        mir_params.push(MirParam {
            slot: env_slot,
            name: "__env".to_owned(),
            ownership: ParamOwnership::BorrowIn,
            ty: env_ty,
        });

        let ret_val = if *ret == Ty::Unit {
            insts.push(MirInst {
                result: None,
                ty: Ty::Unit,
                kind: InstKind::CallDirect {
                    callee: fn_name.to_owned(),
                    args: call_args,
                },
                span,
                origin: Provenance::new(PassTag::Lowering, format!("fnref trampoline `{fn_name}`")),
            });
            None
        } else {
            let rv = ValueId(value_types.len() as u32);
            value_types.push(ret.clone());
            insts.push(MirInst {
                result: Some(rv),
                ty: ret.clone(),
                kind: InstKind::CallDirect {
                    callee: fn_name.to_owned(),
                    args: call_args,
                },
                span,
                origin: Provenance::new(PassTag::Lowering, format!("fnref trampoline `{fn_name}`")),
            });
            Some(rv)
        };

        self.ctx.lifted_closures.push(MirFn {
            name: tramp_name.clone(),
            export_symbol: None,
            is_closure: true,
            closure_capture_tys: Vec::new(),
            generic_params: Vec::new(),
            params: mir_params,
            ret_ty: ret.clone(),
            is_fip: false,
            uses_dps: false,
            uses_trmc: false,
            locals,
            value_types,
            blocks: vec![MirBlock {
                id: BlockId(0),
                label: "entry".to_owned(),
                params: Vec::new(),
                insts,
                term: Terminator::Return(ret_val),
                is_defer_cleanup: false,
            }],
            entry: BlockId(0),
            capsule_exit_meta: Vec::new(),
        });
        self.ctx.fnref_trampolines.insert(key, tramp_name.clone());
        tramp_name
    }

    fn resolve_sig_call_args(
        &mut self,
        call_id: ExprId,
        sig: &kolv_types::FnSig,
        skip_params: usize,
        args: &[kolv_hir::CallArg],
        span: Span,
    ) -> Vec<(ParamOwnership, ValueId)> {
        let eff_start = skip_params.min(sig.params.len());
        let eff_params = &sig.params[eff_start..];
        let def_start = skip_params.min(sig.default_exprs.len());
        let eff_defaults = &sig.default_exprs[def_start..];

        if eff_params.is_empty() {
            return args
                .iter()
                .map(|a| (ParamOwnership::BorrowIn, self.lower_expr(a.expr)))
                .collect();
        }

        let param_map = self.ctx.types.call_arg_params.get(&call_id).cloned();
        let mut slot_vals: Vec<Option<ValueId>> = vec![None; eff_params.len()];
        for (i, a) in args.iter().enumerate() {
            let mut val = self.lower_expr(a.expr);
            let pidx = param_map
                .as_ref()
                .and_then(|m| m.get(i).copied())
                .unwrap_or(i);
            if let Some((_, _, pty)) = eff_params.get(pidx) {
                val = self.coerce_if_dyn(val, pty, a.span);
                slot_vals[pidx] = Some(val);
            }
        }
        let mut out = Vec::with_capacity(eff_params.len());
        for (pidx, (_, mode, pty)) in eff_params.iter().enumerate() {
            let val = if let Some(v) = slot_vals[pidx] {
                v
            } else if let Some(Some(def_eid)) = eff_defaults.get(pidx) {
                let v = self.lower_expr(*def_eid);
                self.coerce_if_dyn(v, pty, span)
            } else {
                self.emit_unit_for_ty(pty, span)
            };
            out.push((ParamOwnership::from(*mode), val));
        }
        out
    }

    fn lower_named_call(
        &mut self,
        call_id: ExprId,
        name: &str,
        args: &[kolv_hir::CallArg],
        ty: Ty,
        span: Span,
    ) -> ValueId {
        if self.ctx.structs.contains_key(name) {
            let struct_fields = self.ctx.structs.get(name).cloned().unwrap_or_default();
            let fields = args
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let fname = a.label.clone().unwrap_or_else(|| format!("_{i}"));
                    let mut fv = self.lower_expr(a.expr);
                    let expected_ty = a
                        .label
                        .as_deref()
                        .and_then(|lbl| {
                            struct_fields
                                .iter()
                                .find(|(sf, _)| sf == lbl)
                                .map(|(_, t)| t)
                        })
                        .or_else(|| struct_fields.get(i).map(|(_, t)| t))
                        .cloned();
                    if let Some(et) = expected_ty {
                        fv = self.coerce_if_dyn(fv, &et, a.span);
                    }
                    (fname, fv)
                })
                .collect();
            return self.emit_val(
                ty,
                InstKind::AllocStruct {
                    name: name.to_owned(),
                    fields,
                },
                span,
                Provenance::new(PassTag::Lowering, format!("alloc struct `{name}`")),
            );
        }

        if self.ctx.types.enum_ctors.contains(name) {
            let enum_name = find_enum_of_ctor(self.ctx.module, name);
            let fields: Vec<ValueId> = args.iter().map(|a| self.lower_expr(a.expr)).collect();
            return self.emit_val(
                ty,
                InstKind::AllocEnum {
                    enum_name,
                    variant: name.to_owned(),
                    fields,
                },
                span,
                Provenance::new(PassTag::Lowering, format!("alloc enum `{name}`")),
            );
        }

        let call_args = if let Some(sig) = self.ctx.types.fn_sigs.get(name).cloned() {
            self.resolve_sig_call_args(call_id, &sig, 0, args, span)
        } else {
            args.iter()
                .map(|a| (ParamOwnership::BorrowIn, self.lower_expr(a.expr)))
                .collect()
        };

        self.emit_val(
            ty,
            InstKind::CallDirect {
                callee: name.to_owned(),
                args: call_args,
            },
            span,
            Provenance::new(PassTag::Lowering, format!("direct call `{name}`")),
        )
    }

    #[allow(clippy::too_many_lines)]
    fn lower_method_call(
        &mut self,
        call_id: ExprId,
        base: ExprId,
        name: &str,
        args: &[kolv_hir::CallArg],
        ty: Ty,
        span: Span,
    ) -> ValueId {
        let base_ty = self.expr_ty(base);
        let recv_val = self.lower_expr(base);

        let is_arena_view = self.ctx.summary.verified_arena_views.contains(&call_id);
        let arena_view_tok = if is_arena_view {
            Some(self.emit_val(
                Ty::Named {
                    name: "ArenaView".to_owned(),
                    args: Vec::new(),
                },
                InstKind::ArenaViewEnter { arena: recv_val },
                span,
                Provenance::new(PassTag::Arena, "hoist arena backing pointer + gen check"),
            ))
        } else {
            None
        };

        let mut_method = matches!(name, "push" | "pop" | "insert" | "remove" | "entry");
        if mut_method
            && !self.is_inout_root_expr(base)
            && local_kind_of(&base_ty, self.ctx.structs) == crate::ir::LocalKind::CowContainer
        {
            self.emit_void(
                Ty::Unit,
                InstKind::CowEnsureUnique {
                    container: recv_val,
                },
                span,
                Provenance::new(PassTag::Lowering, "COW ensure unique before mutation"),
            );
        }

        let vec_elem_ty = match &base_ty {
            Ty::Named {
                name: col,
                args: ca,
            } if col == "Vec" => ca.first().cloned(),
            _ => None,
        };

        let res = if let Ty::DynTrait(tr) = &base_ty {
            let mut dyn_args = Vec::with_capacity(args.len());
            for a in args {
                dyn_args.push((ParamOwnership::BorrowIn, self.lower_expr(a.expr)));
            }
            self.emit_val(
                ty,
                InstKind::CallDynTrait {
                    trait_name: tr.clone(),
                    method: name.to_owned(),
                    receiver: recv_val,
                    args: dyn_args,
                },
                span,
                Provenance::new(PassTag::Lowering, format!("dyn {tr}.{name}")),
            )
        } else if let Ty::Named {
            name: self_name, ..
        } = &base_ty
            && let Some(sig) = self
                .ctx
                .types
                .impl_methods
                .get(&(self_name.clone(), name.to_owned()))
                .cloned()
        {
            let self_own = sig
                .params
                .first()
                .map_or(ParamOwnership::BorrowIn, |(_, m, _)| {
                    ParamOwnership::from(*m)
                });
            let mut call_args = vec![(self_own, recv_val)];
            call_args.extend(self.resolve_sig_call_args(call_id, &sig, 1, args, span));
            let qualified = format!("{self_name}.{name}");
            self.emit_val(
                ty,
                InstKind::CallDirect {
                    callee: qualified,
                    args: call_args,
                },
                span,
                Provenance::new(
                    PassTag::Lowering,
                    format!("impl method `{self_name}.{name}`"),
                ),
            )
        } else {
            let bundle_mode = self
                .ctx
                .safety
                .bundle_modes
                .get(&call_id)
                .copied()
                .unwrap_or(if mut_method {
                    PassMode::Inout
                } else {
                    PassMode::In
                });
            let mut call_args = vec![(ParamOwnership::from(bundle_mode), recv_val)];
            for (i, a) in args.iter().enumerate() {
                let mut av = self.lower_expr(a.expr);
                if name == "push"
                    && i == 0
                    && let Some(et) = &vec_elem_ty
                {
                    av = self.coerce_if_dyn(av, et, a.span);
                }
                call_args.push((ParamOwnership::BorrowIn, av));
            }
            self.emit_val(
                ty,
                InstKind::CallDirect {
                    callee: format!("method::{name}"),
                    args: call_args,
                },
                span,
                Provenance::new(PassTag::Lowering, format!("method `{name}`")),
            )
        };

        if let Some(view_tok) = arena_view_tok {
            self.emit_void(
                Ty::Unit,
                InstKind::ArenaViewExit { view: view_tok },
                span,
                Provenance::new(PassTag::Arena, "end arena view scope"),
            );
        }

        if name == "lock"
            && let Some(arg0) = args.first()
            && let ExprKind::Closure {
                body_stmts,
                body_expr,
                ..
            } = &self.ctx.module.expr(arg0.expr).kind
        {
            self.record_capsule_return_matches(body_stmts, *body_expr, res);
        }

        res
    }

    fn record_capsule_return_matches(
        &mut self,
        stmts: &[StmtId],
        body_expr: Option<ExprId>,
        lock_result: ValueId,
    ) {
        let mut matched_kind = None;
        for (eid, kind) in &self.ctx.summary.capsule_returns {
            if body_expr == Some(*eid) || stmts_mention_return(self.ctx.module, stmts, *eid) {
                matched_kind = Some(*kind);
            }
        }
        if matched_kind.is_none() && self.ctx.summary.capsule_returns.len() == 1 {
            matched_kind = Some(self.ctx.summary.capsule_returns[0].1);
        }
        if let Some(k) = matched_kind {
            self.capsule_exit_meta.push((lock_result, k));
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_closure(
        &mut self,
        params: &[kolv_hir::ClosureParam],
        body_stmts: &[StmtId],
        body_expr: Option<ExprId>,
        ty: Ty,
        span: Span,
    ) -> ValueId {
        let is_esc = matches!(ty, Ty::Fn { is_esc: true, .. });
        let sym = format!("__closure_{}_{}", self.fn_name, self.synthetic_counter);
        self.synthetic_counter += 1;

        let rawptr_ty = Ty::Named {
            name: "RawPtr".to_owned(),
            args: Vec::new(),
        };
        let raw_caps = collect_closure_captures(self.ctx.module, params, body_stmts, body_expr);
        let mut capture_vals = Vec::with_capacity(raw_caps.len());
        let mut capture_tys = Vec::with_capacity(raw_caps.len());
        let mut cap_map: FxHashMap<LocalId, (u32, bool)> = FxHashMap::default();

        for (cap_lid, mutated) in raw_caps {
            let cap_ty = self
                .ctx
                .types
                .local_types
                .get(cap_lid.0 as usize)
                .cloned()
                .filter(|t| !matches!(t, Ty::Error))
                .unwrap_or(Ty::Int);
            let idx = u32::try_from(capture_vals.len()).unwrap_or(0);
            if let Some(&parent_slot) = self.hir_to_slot.get(&cap_lid) {
                let by_ref = mutated && !is_esc;
                if by_ref {
                    let addr = self.emit_val(
                        rawptr_ty.clone(),
                        InstKind::AddrOfLocal(parent_slot),
                        span,
                        Provenance::new(PassTag::Lowering, "address of mutable capture"),
                    );
                    capture_vals.push(addr);
                    capture_tys.push(rawptr_ty.clone());
                } else {
                    let v = self.emit_val(
                        cap_ty.clone(),
                        InstKind::LoadLocal(parent_slot),
                        span,
                        Provenance::new(PassTag::Lowering, "capture local into closure"),
                    );
                    capture_vals.push(v);
                    capture_tys.push(cap_ty);
                }
                cap_map.insert(cap_lid, (idx, by_ref));
            } else if let Some((parent_env_slot, parent_caps)) = &self.capture_env
                && let Some(&(p_idx, p_by_ref)) = parent_caps.get(&cap_lid)
            {
                let p_env_s = *parent_env_slot;
                let p_env = self.emit_val(
                    rawptr_ty.clone(),
                    InstKind::LoadLocal(p_env_s),
                    span,
                    Provenance::new(PassTag::Lowering, "load parent closure env"),
                );
                let v = self.emit_val(
                    cap_ty.clone(),
                    InstKind::ClosureEnvLoad {
                        env: p_env,
                        index: p_idx,
                        by_ref: p_by_ref,
                    },
                    span,
                    Provenance::new(PassTag::Lowering, "forward capture into nested closure"),
                );
                capture_vals.push(v);
                capture_tys.push(cap_ty);
                cap_map.insert(cap_lid, (idx, false));
            }
        }

        let (fn_param_tys, fn_ret_ty) = match &ty {
            Ty::Fn {
                params: ps, ret, ..
            } => (
                Some(ps.iter().map(|(_, t)| t.clone()).collect::<Vec<_>>()),
                Some((**ret).clone()),
            ),
            _ => (None, None),
        };
        let mut child_ret = fn_ret_ty
            .filter(|t| !matches!(t, Ty::Error | Ty::Infer(_)))
            .or_else(|| body_expr.map(|be| self.expr_ty(be)))
            .unwrap_or(Ty::Unit);
        if matches!(child_ret, Ty::Error | Ty::Infer(_)) {
            child_ret = Ty::Unit;
        }

        let mut lifted_closures = Vec::new();
        let entry = BlockId(0);
        let child_fn = {
            let child_ctx = LowerCtx {
                module: self.ctx.module,
                types: self.ctx.types,
                safety: self.ctx.safety,
                summary: self.ctx.summary,
                structs: self.ctx.structs,
                strings: self.ctx.strings,
                string_map: self.ctx.string_map,
                lifted_closures: &mut lifted_closures,
                fnref_trampolines: self.ctx.fnref_trampolines,
            };
            let mut cb = FnBuilder {
                ctx: child_ctx,
                fn_name: sym.clone(),
                ret_ty: child_ret.clone(),
                capture_env: None,
                blocks: vec![MirBlock {
                    id: entry,
                    label: "entry".to_owned(),
                    params: Vec::new(),
                    insts: Vec::new(),
                    term: Terminator::Unreachable,
                    is_defer_cleanup: false,
                }],
                cur_bb: entry,
                locals: Vec::new(),
                hir_to_slot: FxHashMap::default(),
                value_types: Vec::new(),
                loop_stack: Vec::new(),
                defer_stack: Vec::new(),
                capsule_exit_meta: Vec::new(),
                terminated: false,
                synthetic_counter: 0,
            };

            let mut mir_params = Vec::with_capacity(params.len() + 1);
            for (i, cp) in params.iter().enumerate() {
                let pty = cb
                    .ctx
                    .types
                    .local_types
                    .get(cp.local.0 as usize)
                    .cloned()
                    .filter(|t| !matches!(t, Ty::Error | Ty::Infer(_)))
                    .or_else(|| fn_param_tys.as_ref().and_then(|v| v.get(i).cloned()))
                    .or_else(|| cp.ty.as_ref().map(|t| resolve_type_expr(t, &[])))
                    .unwrap_or(Ty::Int);
                let slot = cb.ensure_local_slot(cp.local, &pty);
                let pname = cb.ctx.module.local(cp.local).name.clone();
                mir_params.push(MirParam {
                    slot,
                    name: pname,
                    ownership: ParamOwnership::from(cp.mode),
                    ty: pty,
                });
            }

            let env_slot = LocalSlot(cb.locals.len() as u32);
            cb.locals.push(LocalSlotInfo {
                slot: env_slot,
                name: "__env".to_owned(),
                ty: rawptr_ty.clone(),
                kind: crate::ir::LocalKind::Unboxed,
                is_mut: false,
            });
            mir_params.push(MirParam {
                slot: env_slot,
                name: "__env".to_owned(),
                ownership: ParamOwnership::BorrowIn,
                ty: rawptr_ty,
            });
            cb.capture_env = Some((env_slot, cap_map));

            let stmt_tail = cb.lower_stmt_list(body_stmts, span);
            let expr_tail = if let Some(be) = body_expr
                && !cb.terminated
            {
                Some(cb.lower_expr(be))
            } else {
                stmt_tail
            };

            if !cb.terminated {
                let coerced = expr_tail.map(|v| cb.coerce_if_dyn(v, &child_ret, span));
                cb.emit_scope_cleanups(span);
                let ret_val = if child_ret == Ty::Unit {
                    None
                } else {
                    Some(coerced.unwrap_or_else(|| cb.emit_unit_for_ty(&child_ret, span)))
                };
                cb.finish_term(Terminator::Return(ret_val));
            }

            MirFn {
                name: sym.clone(),
                export_symbol: None,
                is_closure: true,
                closure_capture_tys: capture_tys,
                generic_params: Vec::new(),
                params: mir_params,
                ret_ty: child_ret,
                is_fip: false,
                uses_dps: false,
                uses_trmc: false,
                locals: cb.locals,
                value_types: cb.value_types,
                blocks: cb.blocks,
                entry,
                capsule_exit_meta: cb.capsule_exit_meta,
            }
        };
        self.ctx.lifted_closures.push(child_fn);
        self.ctx.lifted_closures.extend(lifted_closures);

        self.emit_val(
            ty,
            InstKind::MakeClosure {
                fn_name: sym,
                is_esc,
                captures: capture_vals,
            },
            span,
            Provenance::new(PassTag::Lowering, "closure"),
        )
    }

    fn lower_if(
        &mut self,
        cond: ExprId,
        then_stmts: &[StmtId],
        elifs: &[(ExprId, Vec<StmtId>)],
        else_stmts: Option<&[StmtId]>,
        ty: &Ty,
        span: Span,
    ) -> ValueId {
        let cond_v = self.lower_expr(cond);
        let then_bb = self.new_block("if_then", false);
        let else_bb = self.new_block("if_else", false);
        let merge_bb = self.new_block("if_merge", false);
        let merge_param = self.fresh_val(ty.clone());
        self.blocks[merge_bb.0 as usize]
            .params
            .push((merge_param, ty.clone()));

        self.finish_term(Terminator::Branch {
            cond: cond_v,
            then_bb,
            else_bb,
        });

        self.switch_to(then_bb);
        let then_tail = self.lower_stmt_list(then_stmts, span);
        if !self.terminated {
            let v = match then_tail {
                Some(tv) => self.coerce_if_dyn(tv, ty, span),
                None => self.emit_unit_for_ty(ty, span),
            };
            self.finish_term(Terminator::Goto {
                target: merge_bb,
                args: vec![v],
            });
        }

        self.switch_to(else_bb);
        if let Some((ec, eb)) = elifs.first() {
            let nested = self.lower_if(*ec, eb, &elifs[1..], else_stmts, ty, span);
            if !self.terminated {
                let nested = self.coerce_if_dyn(nested, ty, span);
                self.finish_term(Terminator::Goto {
                    target: merge_bb,
                    args: vec![nested],
                });
            }
        } else if let Some(estmts) = else_stmts {
            let else_tail = self.lower_stmt_list(estmts, span);
            if !self.terminated {
                let v = match else_tail {
                    Some(ev) => self.coerce_if_dyn(ev, ty, span),
                    None => self.emit_unit_for_ty(ty, span),
                };
                self.finish_term(Terminator::Goto {
                    target: merge_bb,
                    args: vec![v],
                });
            }
        } else {
            let u = self.emit_unit_for_ty(ty, span);
            self.finish_term(Terminator::Goto {
                target: merge_bb,
                args: vec![u],
            });
        }

        self.switch_to(merge_bb);
        merge_param
    }

    fn lower_match(
        &mut self,
        scrutinee: ExprId,
        arms: &[kolv_hir::MatchArm],
        ty: &Ty,
        _span: Span,
    ) -> ValueId {
        let scrut_val = self.lower_expr(scrutinee);
        let scrut_ty = self.value_ty(scrut_val).clone();
        let merge_bb = self.new_block("match_merge", false);
        let merge_param = self.fresh_val(ty.clone());
        self.blocks[merge_bb.0 as usize]
            .params
            .push((merge_param, ty.clone()));

        let mut switch_arms = Vec::new();
        let mut arm_bbs = Vec::new();
        let mut default_bb = None;

        for (i, arm) in arms.iter().enumerate() {
            let tag = match &self.ctx.module.pat(arm.pat).kind {
                PatKind::Constructor { name, .. } => name.clone(),
                _ => format!("arm_{i}"),
            };
            let abb = self.new_block(format!("match_{tag}"), false);
            if matches!(self.ctx.module.pat(arm.pat).kind, PatKind::Wildcard) {
                default_bb = Some(abb);
            } else {
                switch_arms.push((tag, abb));
            }
            arm_bbs.push((abb, arm));
        }

        self.finish_term(Terminator::SwitchTag {
            scrutinee: scrut_val,
            arms: switch_arms,
            default_bb,
        });

        for (abb, arm) in arm_bbs {
            self.switch_to(abb);
            let mut unused = Vec::new();
            self.bind_pattern(arm.pat, scrut_val, &scrut_ty, &mut unused, arm.span);
            let arm_stmt_tail = self.lower_stmt_list(&arm.body_stmts, arm.span);
            let arm_val = if let Some(be) = arm.body_expr {
                let v = self.lower_expr(be);
                self.coerce_if_dyn(v, ty, arm.span)
            } else if let Some(sv) = arm_stmt_tail {
                self.coerce_if_dyn(sv, ty, arm.span)
            } else {
                self.emit_unit_for_ty(ty, arm.span)
            };
            if !self.terminated {
                self.finish_term(Terminator::Goto {
                    target: merge_bb,
                    args: vec![arm_val],
                });
            }
        }

        self.switch_to(merge_bb);
        merge_param
    }

    fn bind_pattern(
        &mut self,
        pat: PatId,
        val: ValueId,
        ty: &Ty,
        bound_names: &mut Vec<String>,
        span: Span,
    ) {
        match &self.ctx.module.pat(pat).kind {
            PatKind::Bind { name, local } => {
                let slot = self.ensure_local_slot(*local, ty);
                self.emit_void(
                    Ty::Unit,
                    InstKind::StoreLocal(slot, val),
                    span,
                    Provenance::new(PassTag::Lowering, format!("bind `{name}`")),
                );
                bound_names.push(name.clone());
            }
            PatKind::Constructor { args, .. } | PatKind::Tuple(args) => {
                for (i, &sub) in args.iter().enumerate() {
                    let proj_ty = infer_ctor_field_ty(self.ctx.module, pat, i, self.ctx.types);
                    let proj = self.emit_val(
                        proj_ty.clone(),
                        InstKind::FieldProj {
                            base: val,
                            field: format!("_{i}"),
                            mutable: false,
                        },
                        span,
                        Provenance::new(PassTag::Lowering, format!("destructure field {i}")),
                    );
                    self.bind_pattern(sub, proj, &proj_ty, bound_names, span);
                }
            }
            PatKind::Wildcard | PatKind::Literal(_) | PatKind::Range { .. } | PatKind::Error => {}
        }
    }

    fn emit_unit_for_ty(&mut self, ty: &Ty, span: Span) -> ValueId {
        match ty {
            Ty::Int | Ty::I64 | Ty::U64 | Ty::I32 | Ty::U32 => self.emit_val(
                ty.clone(),
                InstKind::ConstInt(0),
                span,
                Provenance::new(PassTag::Lowering, "default scalar"),
            ),
            Ty::Bool => self.emit_val(
                Ty::Bool,
                InstKind::ConstBool(false),
                span,
                Provenance::new(PassTag::Lowering, "default bool"),
            ),
            _ => self.emit_val(
                ty.clone(),
                InstKind::ConstUnit,
                span,
                Provenance::new(PassTag::Lowering, "unit placeholder"),
            ),
        }
    }

    fn is_inout_root_expr(&self, mut id: ExprId) -> bool {
        loop {
            match &self.ctx.module.expr(id).kind {
                ExprKind::Path {
                    local: Some(lid), ..
                } => {
                    return self.ctx.module.local(*lid).param_mode == Some(PassMode::Inout);
                }
                ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => id = *base,
                ExprKind::Call { callee, .. } => {
                    if let ExprKind::Field { base, .. } = &self.ctx.module.expr(*callee).kind {
                        id = *base;
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
}

fn apply_assign_op(
    b: &mut FnBuilder<'_>,
    op: AssignOp,
    lhs: ValueId,
    rhs: ValueId,
    ty: &Ty,
    span: Span,
) -> ValueId {
    let bin = match op {
        AssignOp::Assign => return rhs,
        AssignOp::AddAssign => BinaryOp::Add,
        AssignOp::SubAssign => BinaryOp::Sub,
        AssignOp::MulAssign => BinaryOp::Mul,
        AssignOp::DivAssign => BinaryOp::Div,
    };
    b.emit_val(
        ty.clone(),
        InstKind::Binary { op: bin, lhs, rhs },
        span,
        Provenance::new(PassTag::Lowering, "compound assignment"),
    )
}

fn stmts_mention_return(module: &HirModule, stmts: &[StmtId], target: ExprId) -> bool {
    stmts.iter().any(|&sid| match &module.stmt(sid).kind {
        StmtKind::Return { expr: Some(e) } | StmtKind::Expr { expr: e } => *e == target,
        _ => false,
    })
}

fn find_enum_of_ctor(module: &HirModule, ctor: &str) -> String {
    for en in &module.enums {
        if en.variants.iter().any(|v| v.name == ctor) {
            return en.name.clone();
        }
    }
    if matches!(ctor, "Some" | "None") {
        return "Option".to_owned();
    }
    if matches!(ctor, "Ok" | "Err") {
        return "Result".to_owned();
    }
    // Check known Tree prelude constructors if imported from workspace interface.
    if matches!(ctor, "Leaf" | "Node") {
        return "Tree".to_owned();
    }
    "Enum".to_owned()
}

fn infer_ctor_field_ty(module: &HirModule, pat: PatId, idx: usize, types: &TypecheckResult) -> Ty {
    if let PatKind::Constructor { args, .. } = &module.pat(pat).kind
        && let Some(&sub) = args.get(idx)
        && let PatKind::Bind { local, .. } = &module.pat(sub).kind
        && let Some(t) = types.local_types.get(local.0 as usize)
    {
        return t.clone();
    }
    Ty::Error
}

fn collect_iface_types(
    iface: &ModuleInterface,
    structs: &mut FxHashMap<String, Vec<(String, Ty)>>,
    enums: &mut FxHashMap<String, Vec<(String, Vec<Ty>)>>,
) {
    for st in &iface.structs {
        let gps: Vec<String> = st.generic_params.iter().map(|g| g.name.clone()).collect();
        let fields = st
            .fields
            .iter()
            .map(|f| (f.name.clone(), resolve_type_expr(&f.ty, &gps)))
            .collect();
        structs.insert(st.name.clone(), fields);
    }
    for en in &iface.enums {
        let gps: Vec<String> = en.generic_params.iter().map(|g| g.name.clone()).collect();
        let vars = en
            .variants
            .iter()
            .map(|v| {
                (
                    v.name.clone(),
                    v.fields
                        .iter()
                        .map(|t| resolve_type_expr(t, &gps))
                        .collect(),
                )
            })
            .collect();
        enums.insert(en.name.clone(), vars);
    }
}

fn collect_module_types(
    module: &HirModule,
    structs: &mut FxHashMap<String, Vec<(String, Ty)>>,
    enums: &mut FxHashMap<String, Vec<(String, Vec<Ty>)>>,
) {
    enums.entry("Option".to_owned()).or_insert_with(|| {
        vec![
            ("Some".to_owned(), vec![Ty::Param("T".to_owned())]),
            ("None".to_owned(), Vec::new()),
        ]
    });
    enums.entry("Result".to_owned()).or_insert_with(|| {
        vec![
            ("Ok".to_owned(), vec![Ty::Param("T".to_owned())]),
            ("Err".to_owned(), vec![Ty::Param("E".to_owned())]),
        ]
    });
    for st in &module.structs {
        let gps: Vec<String> = st.generic_params.iter().map(|g| g.name.clone()).collect();
        let fields = st
            .fields
            .iter()
            .map(|f| (f.name.clone(), resolve_type_expr(&f.ty, &gps)))
            .collect();
        structs.insert(st.name.clone(), fields);
    }
    for en in &module.enums {
        let gps: Vec<String> = en.generic_params.iter().map(|g| g.name.clone()).collect();
        let vars = en
            .variants
            .iter()
            .map(|v| {
                (
                    v.name.clone(),
                    v.fields
                        .iter()
                        .map(|t| resolve_type_expr(t, &gps))
                        .collect(),
                )
            })
            .collect();
        enums.insert(en.name.clone(), vars);
    }
}

fn resolve_type_expr(te: &TypeExpr, gps: &[String]) -> Ty {
    match te {
        TypeExpr::Unit(_) => Ty::Unit,
        TypeExpr::Error(_) => Ty::Error,
        TypeExpr::DynTrait { name, .. } => Ty::DynTrait(name.clone()),
        TypeExpr::Mode { inner, .. } => resolve_type_expr(inner, gps),
        TypeExpr::Tuple { elems, .. } => {
            Ty::Tuple(elems.iter().map(|e| resolve_type_expr(e, gps)).collect())
        }
        TypeExpr::Fn {
            params,
            ret,
            is_esc,
            ..
        } => Ty::Fn {
            params: params
                .iter()
                .map(|(m, t)| (*m, resolve_type_expr(t, gps)))
                .collect(),
            ret: Box::new(resolve_type_expr(ret, gps)),
            is_esc: *is_esc,
        },
        TypeExpr::Named { path, args, .. } => {
            let head = path.last().map_or("", String::as_str);
            if args.is_empty() && gps.iter().any(|g| g == head) {
                return Ty::Param(head.to_owned());
            }
            match head {
                "Int" => Ty::Int,
                "U8" => Ty::U8,
                "U16" => Ty::U16,
                "U32" => Ty::U32,
                "U64" => Ty::U64,
                "I8" => Ty::I8,
                "I16" => Ty::I16,
                "I32" => Ty::I32,
                "I64" => Ty::I64,
                "F32" => Ty::F32,
                "F64" => Ty::F64,
                "Bool" => Ty::Bool,
                "Str" => Ty::Str,
                _ => Ty::Named {
                    name: head.to_owned(),
                    args: args.iter().map(|a| resolve_type_expr(a, gps)).collect(),
                },
            }
        }
    }
}

fn collect_closure_captures(
    module: &HirModule,
    params: &[kolv_hir::ClosureParam],
    body_stmts: &[StmtId],
    body_expr: Option<ExprId>,
) -> Vec<(LocalId, bool)> {
    let mut declared = FxHashSet::default();
    for cp in params {
        declared.insert(cp.local);
    }
    collect_declared_in_stmts(module, body_stmts, &mut declared);
    if let Some(be) = body_expr {
        collect_declared_in_expr(module, be, &mut declared);
    }

    let mut order = Vec::new();
    let mut seen = FxHashSet::default();
    let mut mutated = FxHashSet::default();
    for &sid in body_stmts {
        collect_uses_in_stmt(module, sid, &declared, &mut order, &mut seen, &mut mutated);
    }
    if let Some(be) = body_expr {
        collect_uses_in_expr(module, be, &declared, &mut order, &mut seen, &mut mutated);
    }
    order
        .into_iter()
        .map(|lid| (lid, mutated.contains(&lid)))
        .collect()
}

fn collect_declared_in_pat(module: &HirModule, pat: PatId, out: &mut FxHashSet<LocalId>) {
    match &module.pat(pat).kind {
        PatKind::Bind { local, .. } => {
            out.insert(*local);
        }
        PatKind::Tuple(ps) | PatKind::Constructor { args: ps, .. } => {
            for &p in ps {
                collect_declared_in_pat(module, p, out);
            }
        }
        PatKind::Wildcard | PatKind::Literal(_) | PatKind::Range { .. } | PatKind::Error => {}
    }
}

fn collect_declared_in_stmts(module: &HirModule, stmts: &[StmtId], out: &mut FxHashSet<LocalId>) {
    for &sid in stmts {
        match &module.stmt(sid).kind {
            StmtKind::Let { pat, init, .. } => {
                collect_declared_in_pat(module, *pat, out);
                collect_declared_in_expr(module, *init, out);
            }
            StmtKind::With { pat, init, body }
            | StmtKind::For {
                pat,
                iter: init,
                body,
            } => {
                collect_declared_in_pat(module, *pat, out);
                collect_declared_in_expr(module, *init, out);
                collect_declared_in_stmts(module, body, out);
            }
            StmtKind::While { cond, body } => {
                collect_declared_in_expr(module, *cond, out);
                collect_declared_in_stmts(module, body, out);
            }
            StmtKind::Return { expr: Some(e) }
            | StmtKind::Expr { expr: e }
            | StmtKind::Defer { expr: e } => collect_declared_in_expr(module, *e, out),
            StmtKind::Assign { target, value, .. } => {
                collect_declared_in_expr(module, *target, out);
                collect_declared_in_expr(module, *value, out);
            }
            StmtKind::Return { expr: None } | StmtKind::Break | StmtKind::Continue => {}
        }
    }
}

fn collect_declared_in_expr(module: &HirModule, eid: ExprId, out: &mut FxHashSet<LocalId>) {
    match &module.expr(eid).kind {
        ExprKind::Closure {
            params,
            body_stmts,
            body_expr,
        } => {
            for cp in params {
                out.insert(cp.local);
            }
            collect_declared_in_stmts(module, body_stmts, out);
            if let Some(be) = body_expr {
                collect_declared_in_expr(module, *be, out);
            }
        }
        ExprKind::If {
            cond,
            then_stmts,
            elifs,
            else_stmts,
        } => {
            collect_declared_in_expr(module, *cond, out);
            collect_declared_in_stmts(module, then_stmts, out);
            for (ec, eb) in elifs {
                collect_declared_in_expr(module, *ec, out);
                collect_declared_in_stmts(module, eb, out);
            }
            if let Some(es) = else_stmts {
                collect_declared_in_stmts(module, es, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_declared_in_expr(module, *scrutinee, out);
            for arm in arms {
                collect_declared_in_pat(module, arm.pat, out);
                collect_declared_in_stmts(module, &arm.body_stmts, out);
                if let Some(be) = arm.body_expr {
                    collect_declared_in_expr(module, be, out);
                }
            }
        }
        ExprKind::Unary { expr, .. } | ExprKind::Field { base: expr, .. } | ExprKind::Try(expr) => {
            collect_declared_in_expr(module, *expr, out);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_declared_in_expr(module, *lhs, out);
            collect_declared_in_expr(module, *rhs, out);
        }
        ExprKind::Range { start, end, .. } => {
            if let Some(s) = start {
                collect_declared_in_expr(module, *s, out);
            }
            if let Some(e) = end {
                collect_declared_in_expr(module, *e, out);
            }
        }
        ExprKind::Call { callee, args } => {
            collect_declared_in_expr(module, *callee, out);
            for a in args {
                collect_declared_in_expr(module, a.expr, out);
            }
        }
        ExprKind::Index { base, args } => {
            collect_declared_in_expr(module, *base, out);
            for &a in args {
                collect_declared_in_expr(module, a, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for &e in es {
                collect_declared_in_expr(module, e, out);
            }
        }
        ExprKind::Literal { .. } | ExprKind::Path { .. } | ExprKind::Error => {}
    }
}

fn collect_uses_in_stmt(
    module: &HirModule,
    sid: StmtId,
    declared: &FxHashSet<LocalId>,
    order: &mut Vec<LocalId>,
    seen: &mut FxHashSet<LocalId>,
    mutated: &mut FxHashSet<LocalId>,
) {
    match &module.stmt(sid).kind {
        StmtKind::Let { init, .. } => {
            collect_uses_in_expr(module, *init, declared, order, seen, mutated);
        }
        StmtKind::With { init, body, .. }
        | StmtKind::For {
            iter: init, body, ..
        } => {
            collect_uses_in_expr(module, *init, declared, order, seen, mutated);
            for &s in body {
                collect_uses_in_stmt(module, s, declared, order, seen, mutated);
            }
        }
        StmtKind::While { cond, body } => {
            collect_uses_in_expr(module, *cond, declared, order, seen, mutated);
            for &s in body {
                collect_uses_in_stmt(module, s, declared, order, seen, mutated);
            }
        }
        StmtKind::Assign { target, value, .. } => {
            if let Some(lid) = closure_expr_root_local(module, *target)
                && !declared.contains(&lid)
            {
                mutated.insert(lid);
            }
            collect_uses_in_expr(module, *target, declared, order, seen, mutated);
            collect_uses_in_expr(module, *value, declared, order, seen, mutated);
        }
        StmtKind::Return { expr: Some(e) }
        | StmtKind::Expr { expr: e }
        | StmtKind::Defer { expr: e } => {
            collect_uses_in_expr(module, *e, declared, order, seen, mutated);
        }
        StmtKind::Return { expr: None } | StmtKind::Break | StmtKind::Continue => {}
    }
}

#[allow(clippy::too_many_lines)]
fn collect_uses_in_expr(
    module: &HirModule,
    eid: ExprId,
    declared: &FxHashSet<LocalId>,
    order: &mut Vec<LocalId>,
    seen: &mut FxHashSet<LocalId>,
    mutated: &mut FxHashSet<LocalId>,
) {
    match &module.expr(eid).kind {
        ExprKind::Path {
            local: Some(lid), ..
        } => {
            if !declared.contains(lid) && seen.insert(*lid) {
                order.push(*lid);
            }
        }
        ExprKind::Unary { expr, .. } | ExprKind::Field { base: expr, .. } | ExprKind::Try(expr) => {
            collect_uses_in_expr(module, *expr, declared, order, seen, mutated);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_uses_in_expr(module, *lhs, declared, order, seen, mutated);
            collect_uses_in_expr(module, *rhs, declared, order, seen, mutated);
        }
        ExprKind::Range { start, end, .. } => {
            if let Some(s) = start {
                collect_uses_in_expr(module, *s, declared, order, seen, mutated);
            }
            if let Some(e) = end {
                collect_uses_in_expr(module, *e, declared, order, seen, mutated);
            }
        }
        ExprKind::Call { callee, args } => {
            if let ExprKind::Field { base, name } = &module.expr(*callee).kind
                && matches!(
                    name.as_str(),
                    "push" | "pop" | "insert" | "remove" | "entry" | "clear"
                )
                && let Some(lid) = closure_expr_root_local(module, *base)
                && !declared.contains(&lid)
            {
                mutated.insert(lid);
            }
            collect_uses_in_expr(module, *callee, declared, order, seen, mutated);
            for a in args {
                if a.explicit_inout
                    && let Some(lid) = closure_expr_root_local(module, a.expr)
                    && !declared.contains(&lid)
                {
                    mutated.insert(lid);
                }
                collect_uses_in_expr(module, a.expr, declared, order, seen, mutated);
            }
        }
        ExprKind::Index { base, args } => {
            collect_uses_in_expr(module, *base, declared, order, seen, mutated);
            for &a in args {
                collect_uses_in_expr(module, a, declared, order, seen, mutated);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for &e in es {
                collect_uses_in_expr(module, e, declared, order, seen, mutated);
            }
        }
        ExprKind::Closure {
            body_stmts,
            body_expr,
            ..
        } => {
            for &s in body_stmts {
                collect_uses_in_stmt(module, s, declared, order, seen, mutated);
            }
            if let Some(be) = body_expr {
                collect_uses_in_expr(module, *be, declared, order, seen, mutated);
            }
        }
        ExprKind::If {
            cond,
            then_stmts,
            elifs,
            else_stmts,
        } => {
            collect_uses_in_expr(module, *cond, declared, order, seen, mutated);
            for &s in then_stmts {
                collect_uses_in_stmt(module, s, declared, order, seen, mutated);
            }
            for (ec, eb) in elifs {
                collect_uses_in_expr(module, *ec, declared, order, seen, mutated);
                for &s in eb {
                    collect_uses_in_stmt(module, s, declared, order, seen, mutated);
                }
            }
            if let Some(es) = else_stmts {
                for &s in es {
                    collect_uses_in_stmt(module, s, declared, order, seen, mutated);
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_uses_in_expr(module, *scrutinee, declared, order, seen, mutated);
            for arm in arms {
                for &s in &arm.body_stmts {
                    collect_uses_in_stmt(module, s, declared, order, seen, mutated);
                }
                if let Some(be) = arm.body_expr {
                    collect_uses_in_expr(module, be, declared, order, seen, mutated);
                }
            }
        }
        ExprKind::Literal { .. } | ExprKind::Path { .. } | ExprKind::Error => {}
    }
}

fn closure_expr_root_local(module: &HirModule, eid: ExprId) -> Option<LocalId> {
    match &module.expr(eid).kind {
        ExprKind::Path { local, .. } => *local,
        ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => {
            closure_expr_root_local(module, *base)
        }
        _ => None,
    }
}
