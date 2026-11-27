//! HIR to typed SSA MIR lowering, including `with`/`defer` edges, `inout` projections, and `arena.view` scopes.

use kolv_cap::{CapCheckResult, CapsuleReturnKind, FnSafetySummary};
use kolv_hir::{
    AssignOp, BinaryOp, ExprId, ExprKind, HirFn, HirModule, Literal, LocalId, ModuleInterface,
    PatId, PatKind, StmtId, StmtKind, TypeExpr, UnaryOp,
};
use kolv_span::Span;
use kolv_syntax::PassMode;
use kolv_types::{Ty, TypecheckResult};
use rustc_hash::FxHashMap;

use crate::ir::{
    BlockId, InstKind, LocalSlot, LocalSlotInfo, MirBlock, MirFn, MirInst, MirModule, MirParam,
    ParamOwnership, PassTag, Provenance, Terminator, ValueId, local_kind_of,
};

struct DeferFrame {
    handlers: Vec<String>,
    deferred: Vec<(ExprId, Span)>,
}

/// Lowers a verified [`HirModule`] into initial SSA MIR before optimization passes.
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
    let mut functions = Vec::new();
    for func in &module.functions {
        if func.body.is_none() {
            continue;
        }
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
        };
        functions.push(FnBuilder::lower_fn(ctx, func));
    }

    MirModule {
        structs,
        enums,
        strings,
        vtables: Vec::new(),
        functions,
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
}

struct FnBuilder<'a> {
    ctx: LowerCtx<'a>,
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
    fn lower_fn(ctx: LowerCtx<'a>, func: &HirFn) -> MirFn {
        let gps: Vec<String> = func.generic_params.iter().map(|g| g.name.clone()).collect();
        let ret_ty = func
            .ret_ty
            .as_ref()
            .map_or(Ty::Unit, |t| resolve_type_expr(t, &gps));

        let entry = BlockId(0);
        let mut b = Self {
            ctx,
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
            b.emit_scope_cleanups(func.span);
            let ret_val = if ret_ty == Ty::Unit {
                None
            } else {
                Some(tail_val.unwrap_or_else(|| b.emit_unit_for_ty(&ret_ty, func.span)))
            };
            b.finish_term(Terminator::Return(ret_val));
        }

        MirFn {
            name: func.name.clone(),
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
            StmtKind::Let { pat, init, .. } => {
                let val = self.lower_expr(*init);
                let ty = self.value_ty(val).clone();
                let mut unused = Vec::new();
                self.bind_pattern(*pat, val, &ty, &mut unused, stmt.span);
                None
            }
            StmtKind::Return { expr } => {
                let val = expr.map(|e| self.lower_expr(e));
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
                let fields = elems
                    .iter()
                    .enumerate()
                    .map(|(i, e)| (format!("_{i}"), self.lower_expr(*e)))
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
            } => self.lower_if(*cond, then_stmts, elifs, else_stmts.as_deref(), ty, span),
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
            return self.lower_named_call(name, args, ty, span);
        }

        if let ExprKind::Field { base, name } = &self.ctx.module.expr(callee).kind {
            return self.lower_method_call(call_id, *base, name, args, ty, span);
        }

        let callee_val = self.lower_expr(callee);
        let arg_vals: Vec<(ParamOwnership, ValueId)> = args
            .iter()
            .map(|a| (ParamOwnership::BorrowIn, self.lower_expr(a.expr)))
            .collect();
        let _ = callee_val;
        self.emit_val(
            ty,
            InstKind::CallDirect {
                callee: "<indirect>".to_owned(),
                args: arg_vals,
            },
            span,
            Provenance::new(PassTag::Lowering, "indirect call"),
        )
    }

    fn lower_named_call(
        &mut self,
        name: &str,
        args: &[kolv_hir::CallArg],
        ty: Ty,
        span: Span,
    ) -> ValueId {
        if self.ctx.structs.contains_key(name) {
            let fields = args
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let fname = a.label.clone().unwrap_or_else(|| format!("_{i}"));
                    (fname, self.lower_expr(a.expr))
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

        let modes = self
            .ctx
            .types
            .fn_sigs
            .get(name)
            .map(|sig| {
                sig.params
                    .iter()
                    .map(|(_, m, _)| ParamOwnership::from(*m))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        let call_args: Vec<(ParamOwnership, ValueId)> = args
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let mut val = self.lower_expr(a.expr);
                let mut ownership = modes.get(i).copied().unwrap_or(ParamOwnership::BorrowIn);
                if let Some((_, _, pty)) = self
                    .ctx
                    .types
                    .fn_sigs
                    .get(name)
                    .and_then(|s| s.params.get(i))
                    && let Ty::DynTrait(tr) = pty
                    && !matches!(self.value_ty(val), Ty::DynTrait(_))
                {
                    let cty = self.value_ty(val).to_string();
                    val = self.emit_val(
                        pty.clone(),
                        InstKind::MakeDynObject {
                            concrete_ty: cty,
                            trait_name: tr.clone(),
                            value: val,
                        },
                        a.span,
                        Provenance::new(PassTag::Lowering, "box explicit dyn Trait"),
                    );
                    ownership = ParamOwnership::BorrowIn;
                }
                (ownership, val)
            })
            .collect();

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
        for a in args {
            call_args.push((ParamOwnership::BorrowIn, self.lower_expr(a.expr)));
        }

        let res = if let Ty::DynTrait(tr) = &base_ty {
            self.emit_val(
                ty,
                InstKind::CallDynTrait {
                    trait_name: tr.clone(),
                    method: name.to_owned(),
                    receiver: recv_val,
                    args: call_args.into_iter().skip(1).collect(),
                },
                span,
                Provenance::new(PassTag::Lowering, format!("dyn {tr}.{name}")),
            )
        } else {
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

    fn lower_closure(
        &mut self,
        params: &[kolv_hir::ClosureParam],
        body_stmts: &[StmtId],
        body_expr: Option<ExprId>,
        ty: Ty,
        span: Span,
    ) -> ValueId {
        let is_esc = matches!(ty, Ty::Fn { is_esc: true, .. });
        let sym = format!("closure_{}", self.synthetic_counter);
        self.synthetic_counter += 1;
        let _ = params;
        for &sid in body_stmts {
            self.lower_single_stmt(sid);
        }
        if let Some(be) = body_expr
            && !self.terminated
        {
            let _ = self.lower_expr(be);
        }
        self.emit_val(
            ty,
            InstKind::MakeClosure {
                fn_name: sym,
                is_esc,
                captures: Vec::new(),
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
        ty: Ty,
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
            let v = then_tail.unwrap_or_else(|| self.emit_unit_for_ty(&ty, span));
            self.finish_term(Terminator::Goto {
                target: merge_bb,
                args: vec![v],
            });
        }

        self.switch_to(else_bb);
        if let Some((ec, eb)) = elifs.first() {
            let nested = self.lower_if(*ec, eb, &elifs[1..], else_stmts, ty, span);
            if !self.terminated {
                self.finish_term(Terminator::Goto {
                    target: merge_bb,
                    args: vec![nested],
                });
            }
        } else if let Some(estmts) = else_stmts {
            let else_tail = self.lower_stmt_list(estmts, span);
            if !self.terminated {
                let v = else_tail.unwrap_or_else(|| self.emit_unit_for_ty(&ty, span));
                self.finish_term(Terminator::Goto {
                    target: merge_bb,
                    args: vec![v],
                });
            }
        } else {
            let u = self.emit_unit_for_ty(&ty, span);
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
                self.lower_expr(be)
            } else if let Some(sv) = arm_stmt_tail {
                sv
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
