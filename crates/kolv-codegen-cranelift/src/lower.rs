//! Cranelift IR lowering from verified Kolv SSA MIR.

use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    BlockArg, InstBuilder, MemFlagsData, StackSlot, StackSlotData, StackSlotKind, TrapCode, Type,
    Value, types,
};
use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};
use cranelift_codegen::verify_function;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};
use kolv_hir::{BinaryOp, UnaryOp};
use kolv_mir::{
    BlockId, InstKind, LocalKind, MirFn, MirModule, Terminator, ValueId, local_kind_of,
};
use kolv_rt_core::RC_MAX;
use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::CodegenError;
use crate::abi::{
    ModuleLayouts, RuntimeSym, build_fn_signature, clif_type_for_ty, declare_runtime_sym,
    elem_size_for_ty, fnv1a_64, is_void_return, ty_head_name,
};

const IMMORTAL_HEADER_BITS: i64 = (3_u64 << 62 | 1).cast_signed();

#[derive(Default)]
struct DropHelpersState {
    drop_fns: FxHashMap<String, FuncId>,
    pending_drops: Vec<String>,
}

#[derive(Debug)]
enum ClifIntrinsic {
    NotIntrinsic,
    Void,
    Value(Value),
}

/// Lowers every function in `mir` into `module`, optionally returning verified CLIF IR text.
pub fn lower_mir_module<M: Module>(
    module: &mut M,
    mir: &MirModule,
    capture_clif: bool,
) -> Result<(FxHashMap<String, FuncId>, String), CodegenError> {
    let call_conv = module.isa().default_call_conv();
    let ptr_ty = module.isa().pointer_type();
    let frontend_config = module.isa().frontend_config();
    let layouts = ModuleLayouts::from_mir(mir);

    let mut local_fns = FxHashMap::default();
    for f in &mir.functions {
        let sig = build_fn_signature(f, call_conv, ptr_ty);
        let fid = module.declare_function(&f.name, Linkage::Export, &sig)?;
        local_fns.insert(f.name.clone(), fid);
    }
    let str_ids = emit_string_globals(module, &mir.strings)?;

    let mut runtime_syms = FxHashMap::default();
    let mut drop_state = DropHelpersState::default();
    let mut fn_ctx = FunctionBuilderContext::new();
    let mut clif_out = String::new();

    for f in &mir.functions {
        let fid = *local_fns
            .get(&f.name)
            .ok_or_else(|| CodegenError::MissingSymbol(f.name.clone()))?;
        let mut ctx = module.make_context();
        ctx.func.signature = build_fn_signature(f, call_conv, ptr_ty);

        lower_one_fn(
            module,
            mir,
            f,
            &layouts,
            &local_fns,
            &str_ids,
            &mut runtime_syms,
            &mut drop_state,
            &mut ctx,
            &mut fn_ctx,
            call_conv,
            ptr_ty,
            frontend_config,
        )?;

        if let Err(errs) = verify_function(&ctx.func, module.isa()) {
            return Err(CodegenError::Verify(format!("{}: {errs}", f.name)));
        }
        if capture_clif {
            use std::fmt::Write as _;
            let _ = writeln!(clif_out, "{}", ctx.func.display());
        }
        module.define_function(fid, &mut ctx)?;
    }

    while let Some(sname) = drop_state.pending_drops.pop() {
        let Some(&fid) = drop_state.drop_fns.get(&sname) else {
            continue;
        };
        let mut ctx = module.make_context();
        define_clif_drop_helper(
            module,
            mir,
            &layouts,
            &sname,
            &mut runtime_syms,
            &mut drop_state,
            &mut ctx,
            &mut fn_ctx,
            call_conv,
            ptr_ty,
            frontend_config,
        )?;
        if let Err(errs) = verify_function(&ctx.func, module.isa()) {
            return Err(CodegenError::Verify(format!(
                "{}: {errs}",
                drop_symbol_name(&sname)
            )));
        }
        module.define_function(fid, &mut ctx)?;
    }

    Ok((local_fns, clif_out))
}

fn emit_string_globals<M: Module>(
    module: &mut M,
    strings: &[String],
) -> Result<Vec<DataId>, CodegenError> {
    let mut ids = Vec::with_capacity(strings.len());
    for (idx, s) in strings.iter().enumerate() {
        let bytes = s.as_bytes();
        let len = bytes.len() as u64;
        let mut buf = Vec::with_capacity(24 + bytes.len() + 1);
        buf.extend_from_slice(&IMMORTAL_HEADER_BITS.to_ne_bytes());
        buf.extend_from_slice(&len.to_ne_bytes());
        buf.extend_from_slice(&len.to_ne_bytes());
        buf.extend_from_slice(bytes);
        buf.push(0);
        let sym = format!(".Lkolv_str_{idx}");
        let did = module.declare_data(&sym, Linkage::Local, false, false)?;
        let mut desc = DataDescription::new();
        desc.define(buf.into_boxed_slice());
        desc.set_align(8);
        module.define_data(did, &desc)?;
        ids.push(did);
    }
    Ok(ids)
}

#[allow(clippy::too_many_arguments)]
fn lower_one_fn<M: Module>(
    module: &mut M,
    mir: &MirModule,
    mir_fn: &MirFn,
    layouts: &ModuleLayouts,
    local_fns: &FxHashMap<String, FuncId>,
    str_ids: &[DataId],
    runtime_syms: &mut FxHashMap<RuntimeSym, FuncId>,
    drop_state: &mut DropHelpersState,
    ctx: &mut Context,
    fn_ctx: &mut FunctionBuilderContext,
    call_conv: CallConv,
    ptr_ty: Type,
    frontend_config: TargetFrontendConfig,
) -> Result<(), CodegenError> {
    let mut builder = FunctionBuilder::new(&mut ctx.func, fn_ctx);
    let reachable = compute_reachable_blocks(mir_fn);

    let mut block_map = Vec::with_capacity(mir_fn.blocks.len());
    let mut values: FxHashMap<ValueId, Value> = FxHashMap::default();

    for bb in &mir_fn.blocks {
        let clif_bb = builder.create_block();
        if bb.id == mir_fn.entry {
            builder.append_block_params_for_function_params(clif_bb);
        }
        let param_offset = if bb.id == mir_fn.entry {
            mir_fn.params.len()
        } else {
            0
        };
        for (idx, &(vid, ref ty)) in bb.params.iter().enumerate() {
            builder.append_block_param(clif_bb, clif_type_for_ty(ty, ptr_ty));
            let val = builder.block_params(clif_bb)[param_offset + idx];
            values.insert(vid, val);
        }
        block_map.push(clif_bb);
    }

    let mut local_slots = FxHashMap::default();
    for info in &mir_fn.locals {
        let ss =
            builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
        local_slots.insert(info.slot, ss);
    }

    let entry_clif = block_map[mir_fn.entry.0 as usize];
    builder.switch_to_block(entry_clif);
    for (idx, p) in mir_fn.params.iter().enumerate() {
        let pval = builder.block_params(entry_clif)[idx];
        if let Some(&ss) = local_slots.get(&p.slot) {
            let stored = coerce_val(&mut builder, pval, ptr_ty);
            builder.ins().stack_store(ptr_ty, stored, ss, 0);
        }
    }

    let mut lowerer = FnLowerer {
        module,
        mir,
        mir_fn,
        layouts,
        local_fns,
        str_ids,
        runtime_syms,
        drop_state,
        builder: &mut builder,
        block_map: &block_map,
        local_slots,
        values,
        proj_addrs: FxHashMap::default(),
        loaded_from_slot: FxHashMap::default(),
        call_conv,
        ptr_ty,
    };

    for bb in &mir_fn.blocks {
        if !reachable.contains(&bb.id) {
            continue;
        }
        if bb.id != mir_fn.entry {
            let clif_bb = lowerer.block_map[bb.id.0 as usize];
            lowerer.builder.switch_to_block(clif_bb);
        }
        for inst in &bb.insts {
            lowerer.lower_inst(inst)?;
        }
        lowerer.lower_term(&bb.term)?;
    }

    drop(lowerer);
    builder.seal_all_blocks();
    builder.finalize(frontend_config);
    Ok(())
}

fn coerce_val(builder: &mut FunctionBuilder<'_>, val: Value, target: Type) -> Value {
    let actual = builder.func.dfg.value_type(val);
    if actual == target {
        return val;
    }
    if actual == types::I8 && target == types::I64 {
        return builder.ins().uextend(types::I64, val);
    }
    if actual == types::I64 && target == types::I8 {
        return builder.ins().ireduce(types::I8, val);
    }
    if (actual == types::F64 && target == types::I64)
        || (actual == types::I64 && target == types::F64)
    {
        return builder.ins().bitcast(target, MemFlagsData::new(), val);
    }
    if actual == types::I64 && target == types::F32 {
        let d = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
        return builder.ins().fdemote(types::F32, d);
    }
    val
}

fn compute_reachable_blocks(f: &MirFn) -> FxHashSet<BlockId> {
    let mut visited = FxHashSet::default();
    let mut stack = vec![f.entry];
    while let Some(bid) = stack.pop() {
        if (bid.0 as usize) >= f.blocks.len() || !visited.insert(bid) {
            continue;
        }
        match &f.blocks[bid.0 as usize].term {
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
    visited
}

struct FnLowerer<'a, 'b, M: Module> {
    module: &'a mut M,
    mir: &'a MirModule,
    mir_fn: &'a MirFn,
    layouts: &'a ModuleLayouts,
    local_fns: &'a FxHashMap<String, FuncId>,
    str_ids: &'a [DataId],
    runtime_syms: &'a mut FxHashMap<RuntimeSym, FuncId>,
    drop_state: &'a mut DropHelpersState,
    builder: &'a mut FunctionBuilder<'b>,
    block_map: &'a [cranelift_codegen::ir::Block],
    local_slots: FxHashMap<kolv_mir::LocalSlot, StackSlot>,
    values: FxHashMap<ValueId, Value>,
    proj_addrs: FxHashMap<ValueId, Value>,
    loaded_from_slot: FxHashMap<ValueId, StackSlot>,
    call_conv: CallConv,
    ptr_ty: Type,
}

impl<M: Module> FnLowerer<'_, '_, M> {
    fn val(&self, id: ValueId) -> Result<Value, CodegenError> {
        self.values
            .get(&id)
            .copied()
            .ok_or_else(|| CodegenError::Lower(format!("undefined SSA value {id}")))
    }

    fn call_runtime(
        &mut self,
        sym: RuntimeSym,
        args: &[Value],
    ) -> Result<Option<Value>, CodegenError> {
        let fid = declare_runtime_sym(
            self.module,
            self.runtime_syms,
            sym,
            self.call_conv,
            self.ptr_ty,
        )?;
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        let inst = self.builder.ins().call(fref, args);
        Ok(self.builder.inst_results(inst).first().copied())
    }

    fn coerce(&mut self, val: Value, target: Type) -> Value {
        coerce_val(self.builder, val, target)
    }

    fn lower_str_const(&mut self, idx: u32) -> Value {
        if let Some(&did) = self.str_ids.get(idx as usize) {
            let gv = self.module.declare_data_in_func(did, self.builder.func);
            self.builder.ins().symbol_value(self.ptr_ty, gv)
        } else {
            self.builder.ins().iconst(self.ptr_ty, 0)
        }
    }

    fn lower_inst(&mut self, inst: &kolv_mir::MirInst) -> Result<(), CodegenError> {
        let res_id = inst.result;
        let out = match &inst.kind {
            InstKind::ConstInt(n) => Some(self.builder.ins().iconst(self.ptr_ty, *n)),
            InstKind::ConstFloat(bits) => Some(if inst.ty == Ty::F32 {
                self.builder.ins().f32const(f32::from_bits(*bits as u32))
            } else {
                self.builder.ins().f64const(f64::from_bits(*bits))
            }),
            InstKind::ConstBool(b) => Some(self.builder.ins().iconst(self.ptr_ty, i64::from(*b))),
            InstKind::ConstStr(idx) => Some(self.lower_str_const(*idx)),
            InstKind::ConstUnit | InstKind::MakeClosure { .. } => {
                Some(self.builder.ins().iconst(self.ptr_ty, 0))
            }
            InstKind::Copy(v)
            | InstKind::MakeDynObject { value: v, .. }
            | InstKind::ArenaViewEnter { arena: v } => Some(self.val(*v)?),
            InstKind::LoadLocal(slot) => self.lower_load_local(*slot, &inst.ty, res_id)?,
            InstKind::StoreLocal(slot, v) => {
                self.lower_store_local(*slot, *v)?;
                None
            }
            InstKind::Unary { op, val } => Some(self.lower_unary(*op, *val)?),
            InstKind::Binary { op, lhs, rhs } => Some(self.lower_binary(*op, *lhs, *rhs)?),
            InstKind::FieldProj { base, field, .. } => {
                Some(self.lower_field_proj(*base, field, &inst.ty)?)
            }
            InstKind::IndexProj { base, index, .. } => {
                Some(self.lower_index_proj(*base, *index, &inst.ty, res_id)?)
            }
            InstKind::DestSlot { ty } => Some(self.lower_dest_slot(ty)),
            InstKind::DestFieldAddr { base, field_offset } => {
                let b = self.val(*base)?;
                let byte_off = 16 + i64::from(*field_offset) * 8;
                Some(self.builder.ins().iadd_imm_s(b, byte_off))
            }
            InstKind::DestLoad(src) => {
                let addr = self.val(*src)?;
                let ty = clif_type_for_ty(&inst.ty, self.ptr_ty);
                Some(self.builder.ins().load(ty, MemFlagsData::new(), addr, 0))
            }
            InstKind::DestWrite {
                dest,
                field_offset,
                value,
            } => {
                self.lower_dest_write(*dest, *field_offset, *value)?;
                None
            }
            InstKind::AllocStruct { name, fields } => Some(self.lower_alloc_struct(name, fields)?),
            InstKind::AllocEnum {
                enum_name,
                variant,
                fields,
            } => Some(self.lower_alloc_enum(enum_name, variant, fields)?),
            InstKind::Reset { scrutinee, .. } => Some(self.lower_reset(*scrutinee)?),
            InstKind::Reuse {
                token,
                enum_name,
                variant,
                fields,
            } => Some(self.lower_reuse(*token, enum_name, variant, fields)?),
            InstKind::CallDirect { callee, args } => {
                self.lower_call_direct(callee, args, &inst.ty)?
            }
            InstKind::CallDynTrait {
                trait_name,
                method,
                receiver,
                args,
            } => self.lower_call_dyn(trait_name, method, *receiver, args, &inst.ty)?,
            other => {
                self.lower_runtime_and_check_inst(other)?;
                None
            }
        };
        if let Some(vid) = res_id {
            let bound = out.unwrap_or_else(|| self.builder.ins().iconst(self.ptr_ty, 0));
            self.values.insert(vid, bound);
        }
        Ok(())
    }

    fn lower_runtime_and_check_inst(&mut self, kind: &InstKind) -> Result<(), CodegenError> {
        match kind {
            InstKind::BoundsCheck { container, index } => {
                self.lower_bounds_check(*container, *index)
            }
            InstKind::DisjointIndexCheck { idx_a, idx_b, .. } => {
                self.lower_disjoint_check(*idx_a, *idx_b)
            }
            InstKind::RcIncLocal(v) => {
                let pv = self.val(*v)?;
                self.call_runtime(RuntimeSym::KolvRcIncLocal, &[pv])?;
                Ok(())
            }
            InstKind::RcDecLocal(v) => self.lower_rc_dec_local(*v),
            InstKind::RcIncAtomic(v) => {
                let pv = self.val(*v)?;
                self.call_runtime(RuntimeSym::KolvRcIncAtomic, &[pv])?;
                Ok(())
            }
            InstKind::RcDecAtomic(v) => {
                let pv = self.val(*v)?;
                self.call_runtime(RuntimeSym::KolvRcDecAtomic, &[pv])?;
                Ok(())
            }
            InstKind::CowEnsureUnique { container }
            | InstKind::DetachIfShared { value: container } => self.lower_cow_detach(*container),
            InstKind::LexicalHandlerPush { name, value } => {
                let tag = self.builder.ins().iconst(self.ptr_ty, fnv1a_64(name));
                let pv = self.val(*value)?;
                self.call_runtime(RuntimeSym::KolvHandlerPush, &[tag, pv])?;
                Ok(())
            }
            InstKind::LexicalHandlerPop { name } => {
                let tag = self.builder.ins().iconst(self.ptr_ty, fnv1a_64(name));
                self.call_runtime(RuntimeSym::KolvHandlerPop, &[tag])?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn lower_load_local(
        &mut self,
        slot: kolv_mir::LocalSlot,
        ty: &Ty,
        res: Option<ValueId>,
    ) -> Result<Option<Value>, CodegenError> {
        let ss = *self
            .local_slots
            .get(&slot)
            .ok_or_else(|| CodegenError::Lower(format!("unknown local slot {slot:?}")))?;
        let clif_ty = clif_type_for_ty(ty, self.ptr_ty);
        let raw = self
            .builder
            .ins()
            .stack_load(self.ptr_ty, self.ptr_ty, ss, 0);
        let v = self.coerce(raw, clif_ty);
        if let Some(id) = res {
            self.loaded_from_slot.insert(id, ss);
        }
        Ok(Some(v))
    }

    fn lower_store_local(
        &mut self,
        slot: kolv_mir::LocalSlot,
        val_id: ValueId,
    ) -> Result<(), CodegenError> {
        let ss = *self
            .local_slots
            .get(&slot)
            .ok_or_else(|| CodegenError::Lower(format!("unknown local slot {slot:?}")))?;
        let v = self.val(val_id)?;
        let stored = self.coerce(v, self.ptr_ty);
        self.builder.ins().stack_store(self.ptr_ty, stored, ss, 0);
        Ok(())
    }

    fn lower_unary(&mut self, op: UnaryOp, val_id: ValueId) -> Result<Value, CodegenError> {
        let v = self.val(val_id)?;
        let ty = self.builder.func.dfg.value_type(v);
        Ok(match op {
            UnaryOp::Neg if ty.is_float() => self.builder.ins().fneg(v),
            UnaryOp::Neg => self.builder.ins().ineg(v),
            UnaryOp::Not => self.builder.ins().bxor_imm_s(v, 1),
            UnaryOp::Take => v,
        })
    }

    fn lower_binary(
        &mut self,
        op: BinaryOp,
        lhs_id: ValueId,
        rhs_id: ValueId,
    ) -> Result<Value, CodegenError> {
        let lhs = self.val(lhs_id)?;
        let raw_rhs = self.val(rhs_id)?;
        let lty = self.builder.func.dfg.value_type(lhs);
        let rhs = self.coerce(raw_rhs, lty);
        if lty.is_float() {
            return Ok(self.lower_float_binary(op, lhs, rhs));
        }
        Ok(self.lower_int_binary(op, lhs, rhs))
    }

    fn lower_float_binary(&mut self, op: BinaryOp, lhs: Value, rhs: Value) -> Value {
        match op {
            BinaryOp::Add => self.builder.ins().fadd(lhs, rhs),
            BinaryOp::Sub => self.builder.ins().fsub(lhs, rhs),
            BinaryOp::Mul => self.builder.ins().fmul(lhs, rhs),
            BinaryOp::Div => self.builder.ins().fdiv(lhs, rhs),
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                let cc = match op {
                    BinaryOp::Eq => FloatCC::Equal,
                    BinaryOp::Ne => FloatCC::NotEqual,
                    BinaryOp::Lt => FloatCC::LessThan,
                    BinaryOp::Le => FloatCC::LessThanOrEqual,
                    BinaryOp::Gt => FloatCC::GreaterThan,
                    _ => FloatCC::GreaterThanOrEqual,
                };
                let b = self.builder.ins().fcmp(cc, lhs, rhs);
                self.builder.ins().uextend(self.ptr_ty, b)
            }
            BinaryOp::Rem | BinaryOp::And | BinaryOp::Or => lhs,
        }
    }

    fn lower_int_binary(&mut self, op: BinaryOp, lhs: Value, rhs: Value) -> Value {
        match op {
            BinaryOp::Add => self.builder.ins().iadd(lhs, rhs),
            BinaryOp::Sub => self.builder.ins().isub(lhs, rhs),
            BinaryOp::Mul => self.builder.ins().imul(lhs, rhs),
            BinaryOp::Div => self.builder.ins().sdiv(lhs, rhs),
            BinaryOp::Rem => self.builder.ins().srem(lhs, rhs),
            BinaryOp::And => self.builder.ins().band(lhs, rhs),
            BinaryOp::Or => self.builder.ins().bor(lhs, rhs),
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                let cc = match op {
                    BinaryOp::Eq => IntCC::Equal,
                    BinaryOp::Ne => IntCC::NotEqual,
                    BinaryOp::Lt => IntCC::SignedLessThan,
                    BinaryOp::Le => IntCC::SignedLessThanOrEqual,
                    BinaryOp::Gt => IntCC::SignedGreaterThan,
                    _ => IntCC::SignedGreaterThanOrEqual,
                };
                let b = self.builder.ins().icmp(cc, lhs, rhs);
                self.builder.ins().uextend(self.ptr_ty, b)
            }
        }
    }

    fn emit_buf_ptr_len(&mut self, buf: Value) -> (Value, Value) {
        let hdr = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), buf, 0);
        let shifted = self.builder.ins().ushr_imm_u(hdr, 56);
        let flag = self.builder.ins().band_imm_s(shifted, 1);
        let is_fgn = self.builder.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
        let cow_len = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), buf, 8);
        let cow_data = self.builder.ins().iadd_imm_s(buf, 24);
        let fgn_data = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), buf, 8);
        let fgn_len = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), buf, 16);
        let data_ptr = self.builder.ins().select(is_fgn, fgn_data, cow_data);
        let len = self.builder.ins().select(is_fgn, fgn_len, cow_len);
        (data_ptr, len)
    }

    fn lower_bounds_check(
        &mut self,
        cont_id: ValueId,
        idx_id: ValueId,
    ) -> Result<(), CodegenError> {
        let buf = self.val(cont_id)?;
        let idx = self.val(idx_id)?;
        let (_, len) = self.emit_buf_ptr_len(buf);
        let oob = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, idx, len);
        let trap_bb = self.builder.create_block();
        let ok_bb = self.builder.create_block();
        self.builder.ins().brif(oob, trap_bb, &[], ok_bb, &[]);
        self.builder.switch_to_block(trap_bb);
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(ok_bb);
        Ok(())
    }

    fn lower_disjoint_check(&mut self, idx_a: ValueId, idx_b: ValueId) -> Result<(), CodegenError> {
        let a = self.val(idx_a)?;
        let b = self.val(idx_b)?;
        let eq = self.builder.ins().icmp(IntCC::Equal, a, b);
        let trap_bb = self.builder.create_block();
        let ok_bb = self.builder.create_block();
        self.builder.ins().brif(eq, trap_bb, &[], ok_bb, &[]);
        self.builder.switch_to_block(trap_bb);
        self.builder.ins().trap(TrapCode::unwrap_user(2));
        self.builder.switch_to_block(ok_bb);
        Ok(())
    }

    fn lower_field_proj(
        &mut self,
        base_id: ValueId,
        field: &str,
        ty: &Ty,
    ) -> Result<Value, CodegenError> {
        let base = self.val(base_id)?;
        let off = self
            .layouts
            .field_byte_offset(self.mir_fn.value_ty(base_id), field);
        let load_ty = clif_type_for_ty(ty, self.ptr_ty);
        Ok(self
            .builder
            .ins()
            .load(load_ty, MemFlagsData::new(), base, off))
    }

    fn lower_index_proj(
        &mut self,
        base_id: ValueId,
        index_id: ValueId,
        ty: &Ty,
        res_id: Option<ValueId>,
    ) -> Result<Value, CodegenError> {
        let buf = self.val(base_id)?;
        let idx = self.val(index_id)?;
        let (data_ptr, _) = self.emit_buf_ptr_len(buf);
        let stride = elem_size_for_ty(ty);
        let byte_off = self.builder.ins().imul_imm_s(idx, stride);
        let elem_addr = self.builder.ins().iadd(data_ptr, byte_off);
        if let Some(id) = res_id {
            self.proj_addrs.insert(id, elem_addr);
        }
        let load_ty = clif_type_for_ty(ty, self.ptr_ty);
        Ok(match stride {
            1 => self
                .builder
                .ins()
                .uload8(load_ty, MemFlagsData::new(), elem_addr, 0),
            2 => self
                .builder
                .ins()
                .uload16(load_ty, MemFlagsData::new(), elem_addr, 0),
            4 if load_ty == self.ptr_ty => {
                self.builder
                    .ins()
                    .uload32(MemFlagsData::new(), elem_addr, 0)
            }
            _ => self
                .builder
                .ins()
                .load(load_ty, MemFlagsData::new(), elem_addr, 0),
        })
    }

    fn lower_dest_slot(&mut self, ty: &Ty) -> Value {
        if let Some(name) = ty_head_name(ty)
            && let Some(n_fields) = self
                .layouts
                .is_struct_ty(ty)
                .then(|| self.layouts.struct_field_count(name))
        {
            let size = u32::try_from(8 + n_fields * 8).unwrap_or(64);
            let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                size,
                3,
            ));
            let hdr = self.builder.ins().iconst(self.ptr_ty, IMMORTAL_HEADER_BITS);
            self.builder.ins().stack_store(self.ptr_ty, hdr, ss, 0);
            return self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
        }
        let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            8,
            3,
        ));
        self.builder.ins().stack_addr(self.ptr_ty, ss, 0)
    }

    fn lower_dest_write(
        &mut self,
        dest_id: ValueId,
        field_offset: u32,
        val_id: ValueId,
    ) -> Result<(), CodegenError> {
        let v = self.val(val_id)?;
        if let Some(&elem_addr) = self.proj_addrs.get(&dest_id) {
            let elem_ty = self.mir_fn.value_ty(val_id);
            match elem_size_for_ty(elem_ty) {
                1 => {
                    self.builder
                        .ins()
                        .istore8(MemFlagsData::new(), v, elem_addr, 0);
                }
                2 => {
                    self.builder
                        .ins()
                        .istore16(MemFlagsData::new(), v, elem_addr, 0);
                }
                4 if self.builder.func.dfg.value_type(v) == self.ptr_ty => {
                    self.builder
                        .ins()
                        .istore32(MemFlagsData::new(), v, elem_addr, 0);
                }
                _ => {
                    self.builder
                        .ins()
                        .store(MemFlagsData::new(), v, elem_addr, 0);
                }
            }
            return Ok(());
        }

        let dest = self.val(dest_id)?;
        let val_ty = self.mir_fn.value_ty(val_id);
        if field_offset == 0
            && let Some(sname) = ty_head_name(val_ty)
            && self.layouts.is_struct_ty(val_ty)
        {
            let n = self.layouts.struct_field_count(sname);
            for i in 0..n {
                let off = 8 + i32::try_from(i).unwrap_or(0) * 8;
                let word = self
                    .builder
                    .ins()
                    .load(self.ptr_ty, MemFlagsData::new(), v, off);
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), word, dest, off);
            }
            return Ok(());
        }

        let off = i32::try_from(field_offset).unwrap_or(0) * 8;
        self.builder.ins().store(MemFlagsData::new(), v, dest, off);
        Ok(())
    }

    fn lower_alloc_struct(
        &mut self,
        name: &str,
        fields: &[(String, ValueId)],
    ) -> Result<Value, CodegenError> {
        if name == "TupleOrList" {
            let cap = self
                .builder
                .ins()
                .iconst(self.ptr_ty, i64::try_from(fields.len().max(4)).unwrap_or(4));
            let eight = self.builder.ins().iconst(self.ptr_ty, 8);
            let kind = self.builder.ins().iconst(types::I8, 0);
            let ptr = self
                .call_runtime(RuntimeSym::KolvCowAlloc, &[cap, eight, eight, kind])?
                .ok_or_else(|| CodegenError::Lower("kolv_cow_alloc missing return".to_owned()))?;
            let len_v = self
                .builder
                .ins()
                .iconst(self.ptr_ty, i64::try_from(fields.len()).unwrap_or(0));
            self.builder.ins().store(MemFlagsData::new(), len_v, ptr, 8);
            for (i, (_, fv_id)) in fields.iter().enumerate() {
                let fv = self.val(*fv_id)?;
                let off = 24 + i32::try_from(i).unwrap_or(0) * 8;
                self.builder.ins().store(MemFlagsData::new(), fv, ptr, off);
            }
            return Ok(ptr);
        }

        let n = self.layouts.struct_field_count(name).max(fields.len());
        let size = self
            .builder
            .ins()
            .iconst(self.ptr_ty, i64::try_from(8 + n * 8).unwrap_or(16));
        let align = self.builder.ins().iconst(self.ptr_ty, 8);
        let ptr = self
            .call_runtime(RuntimeSym::KolvAlloc, &[size, align])?
            .ok_or_else(|| CodegenError::Lower("kolv_alloc missing return".to_owned()))?;
        let hdr = self.builder.ins().iconst(self.ptr_ty, 1);
        self.builder.ins().store(MemFlagsData::new(), hdr, ptr, 0);
        for (fname, fv_id) in fields {
            let fv = self.val(*fv_id)?;
            let off = self.layouts.struct_field_offset(name, fname);
            self.builder.ins().store(MemFlagsData::new(), fv, ptr, off);
        }
        Ok(ptr)
    }

    fn lower_alloc_enum(
        &mut self,
        enum_name: &str,
        variant: &str,
        fields: &[ValueId],
    ) -> Result<Value, CodegenError> {
        let cell_size = self.layouts.enum_cell_size(enum_name);
        let size = self
            .builder
            .ins()
            .iconst(self.ptr_ty, i64::try_from(cell_size).unwrap_or(32));
        let align = self.builder.ins().iconst(self.ptr_ty, 8);
        let ptr = self
            .call_runtime(RuntimeSym::KolvAlloc, &[size, align])?
            .ok_or_else(|| CodegenError::Lower("kolv_alloc missing return".to_owned()))?;
        let hdr = self.builder.ins().iconst(self.ptr_ty, 1);
        self.builder.ins().store(MemFlagsData::new(), hdr, ptr, 0);
        let tag = self
            .builder
            .ins()
            .iconst(self.ptr_ty, self.layouts.enum_tag(enum_name, variant));
        self.builder.ins().store(MemFlagsData::new(), tag, ptr, 8);
        for (i, &fv_id) in fields.iter().enumerate() {
            let fv = self.val(fv_id)?;
            let off = 16 + i32::try_from(i).unwrap_or(0) * 8;
            self.builder.ins().store(MemFlagsData::new(), fv, ptr, off);
        }
        Ok(ptr)
    }

    fn lower_reset(&mut self, scrut_id: ValueId) -> Result<Value, CodegenError> {
        let ptr = self.val(scrut_id)?;
        let cell_size = self
            .layouts
            .enum_size_for_ty(self.mir_fn.value_ty(scrut_id));
        let hdr = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), ptr, 0);
        let kind = self.builder.ins().ushr_imm_u(hdr, 62);
        let not_imm = self.builder.ins().icmp_imm_s(IntCC::NotEqual, kind, 3);
        let mask = self.builder.ins().iconst(self.ptr_ty, RC_MAX.cast_signed());
        let rc = self.builder.ins().band(hdr, mask);
        let is_one = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 1);
        let can_reuse = self.builder.ins().band(not_imm, is_one);

        let fast_bb = self.builder.create_block();
        let slow_bb = self.builder.create_block();
        let merge_bb = self.builder.create_block();
        self.builder.append_block_param(merge_bb, self.ptr_ty);
        self.builder
            .ins()
            .brif(can_reuse, fast_bb, &[], slow_bb, &[]);

        self.builder.switch_to_block(fast_bb);
        self.builder.ins().jump(merge_bb, &[BlockArg::Value(ptr)]);

        self.builder.switch_to_block(slow_bb);
        self.call_runtime(RuntimeSym::KolvRcDecLocal, &[ptr])?;
        let sz = self
            .builder
            .ins()
            .iconst(self.ptr_ty, i64::try_from(cell_size).unwrap_or(32));
        let al = self.builder.ins().iconst(self.ptr_ty, 8);
        let fresh = self
            .call_runtime(RuntimeSym::KolvAlloc, &[sz, al])?
            .ok_or_else(|| CodegenError::Lower("kolv_alloc missing return".to_owned()))?;
        let hdr_one = self.builder.ins().iconst(self.ptr_ty, 1);
        self.builder
            .ins()
            .store(MemFlagsData::new(), hdr_one, fresh, 0);
        self.builder.ins().jump(merge_bb, &[BlockArg::Value(fresh)]);

        self.builder.switch_to_block(merge_bb);
        Ok(self.builder.block_params(merge_bb)[0])
    }

    fn lower_reuse(
        &mut self,
        tok_id: ValueId,
        enum_name: &str,
        variant: &str,
        fields: &[ValueId],
    ) -> Result<Value, CodegenError> {
        let tok = self.val(tok_id)?;
        let tag = self
            .builder
            .ins()
            .iconst(self.ptr_ty, self.layouts.enum_tag(enum_name, variant));
        self.builder.ins().store(MemFlagsData::new(), tag, tok, 8);
        for (i, &fv_id) in fields.iter().enumerate() {
            let fv = self.val(fv_id)?;
            let off = 16 + i32::try_from(i).unwrap_or(0) * 8;
            self.builder.ins().store(MemFlagsData::new(), fv, tok, off);
        }
        Ok(tok)
    }

    fn lower_rc_dec_local(&mut self, val_id: ValueId) -> Result<(), CodegenError> {
        let ptr = self.val(val_id)?;
        let ty = self.mir_fn.value_ty(val_id);
        if let Some(sname) = ty_head_name(ty)
            && (self.layouts.is_struct_ty(ty) || self.mir.enums.contains_key(sname))
            && ty_needs_drop_helper(sname, self.mir)
        {
            let fid = get_or_declare_drop_helper(
                self.module,
                self.drop_state,
                self.call_conv,
                self.ptr_ty,
                sname,
            )?;
            let fref = self.module.declare_func_in_func(fid, self.builder.func);
            self.builder.ins().call(fref, &[ptr]);
            return Ok(());
        }
        let lk = local_kind_of(ty, &self.mir.structs);
        let Some(drop_now) = self.call_runtime(RuntimeSym::KolvRcDecLocal, &[ptr])? else {
            return Ok(());
        };
        let cond = self.builder.ins().icmp_imm_s(IntCC::NotEqual, drop_now, 0);
        let free_bb = self.builder.create_block();
        let cont_bb = self.builder.create_block();
        self.builder.ins().brif(cond, free_bb, &[], cont_bb, &[]);

        self.builder.switch_to_block(free_bb);
        if lk == LocalKind::CowContainer {
            let eight = self.builder.ins().iconst(self.ptr_ty, 8);
            self.call_runtime(RuntimeSym::KolvCowFree, &[ptr, eight, eight])?;
        } else if let Some(sname) = ty_head_name(ty)
            && (self.layouts.is_struct_ty(ty) || self.mir.enums.contains_key(sname))
        {
            let bytes = if self.layouts.is_struct_ty(ty) {
                8 + self.layouts.struct_field_count(sname) * 8
            } else {
                self.layouts.enum_cell_size(sname)
            };
            let sz = self
                .builder
                .ins()
                .iconst(self.ptr_ty, i64::try_from(bytes).unwrap_or(16));
            let al = self.builder.ins().iconst(self.ptr_ty, 8);
            self.call_runtime(RuntimeSym::KolvFree, &[ptr, sz, al])?;
        }
        self.builder.ins().jump(cont_bb, &[]);

        self.builder.switch_to_block(cont_bb);
        Ok(())
    }

    fn lower_cow_detach(&mut self, val_id: ValueId) -> Result<(), CodegenError> {
        let cur = self.val(val_id)?;
        let eight = self.builder.ins().iconst(self.ptr_ty, 8);
        let null_fn = self.builder.ins().iconst(self.ptr_ty, 0);
        let new_ptr = self
            .call_runtime(
                RuntimeSym::KolvCowDetachIfShared,
                &[cur, eight, eight, null_fn],
            )?
            .ok_or_else(|| {
                CodegenError::Lower("kolv_cow_detach_if_shared missing return".to_owned())
            })?;
        self.values.insert(val_id, new_ptr);
        if let Some(&ss) = self.loaded_from_slot.get(&val_id) {
            self.builder.ins().stack_store(self.ptr_ty, new_ptr, ss, 0);
        }
        Ok(())
    }

    fn lower_call_direct(
        &mut self,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<Value>, CodegenError> {
        match self.lower_intrinsic_call(callee, args)? {
            ClifIntrinsic::Value(v) => return Ok(Some(v)),
            ClifIntrinsic::Void => return Ok(None),
            ClifIntrinsic::NotIntrinsic => {}
        }

        if let Some(&fid) = self.local_fns.get(callee) {
            let fref = self.module.declare_func_in_func(fid, self.builder.func);
            let mut arg_vals = Vec::with_capacity(args.len());
            if let Some(target_fn) = self.mir.functions.iter().find(|f| f.name == callee) {
                for (i, (_, vid)) in args.iter().enumerate() {
                    let v = self.val(*vid)?;
                    let expected = target_fn
                        .params
                        .get(i)
                        .map_or(self.ptr_ty, |p| clif_type_for_ty(&p.ty, self.ptr_ty));
                    arg_vals.push(self.coerce(v, expected));
                }
            } else {
                for (_, vid) in args {
                    arg_vals.push(self.val(*vid)?);
                }
            }
            let inst = self.builder.ins().call(fref, &arg_vals);
            return Ok(self.builder.inst_results(inst).first().copied());
        }

        if *ret_ty == Ty::Unit {
            Ok(None)
        } else {
            let rty = clif_type_for_ty(ret_ty, self.ptr_ty);
            let z = self.builder.ins().iconst(self.ptr_ty, 0);
            Ok(Some(self.coerce(z, rty)))
        }
    }

    fn lower_intrinsic_call(
        &mut self,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
    ) -> Result<ClifIntrinsic, CodegenError> {
        if callee == "method::len"
            && let Some((_, recv)) = args.first()
        {
            let r = self.val(*recv)?;
            let (_, len) = self.emit_buf_ptr_len(r);
            return Ok(ClifIntrinsic::Value(len));
        }

        if callee == "method::as_bytes"
            && let Some((_, recv)) = args.first()
        {
            let r = self.val(*recv)?;
            return Ok(ClifIntrinsic::Value(self.coerce(r, self.ptr_ty)));
        }

        if callee == "method::push" && args.len() == 2 {
            let buf = self.val(args[0].1)?;
            let elem = self.val(args[1].1)?;
            return Ok(ClifIntrinsic::Value(self.lower_cow_push(buf, elem)));
        }

        if matches!(callee, "sqrt" | "method::sqrt")
            && let Some((_, arg)) = args.first()
        {
            let v = self.val(*arg)?;
            let fv = self.coerce(v, types::F64);
            return Ok(ClifIntrinsic::Value(self.builder.ins().sqrt(fv)));
        }

        if matches!(
            callee,
            "method::to_f64"
                | "method::to_f32"
                | "method::to_int"
                | "method::to_i64"
                | "method::to_u8"
        ) && let Some((_, recv)) = args.first()
        {
            return Ok(ClifIntrinsic::Value(
                self.lower_cast_intrinsic(callee, *recv)?,
            ));
        }

        if matches!(
            callee,
            "bit_shl" | "bit_shr" | "bit_and" | "bit_or" | "bit_xor"
        ) && let (Some((_, l_id)), Some((_, r_id))) = (args.first(), args.get(1))
        {
            let lv = self.val(*l_id)?;
            let li = self.coerce(lv, self.ptr_ty);
            let rv = self.val(*r_id)?;
            let ri = self.coerce(rv, self.ptr_ty);
            let out = match callee {
                "bit_shl" => self.builder.ins().ishl(li, ri),
                "bit_shr" => self.builder.ins().ushr(li, ri),
                "bit_and" => self.builder.ins().band(li, ri),
                "bit_or" => self.builder.ins().bor(li, ri),
                _ => self.builder.ins().bxor(li, ri),
            };
            return Ok(ClifIntrinsic::Value(out));
        }

        if callee == "free_cell"
            && let Some((_, arg_id)) = args.first()
        {
            let pv = self.val(*arg_id)?;
            let ptr = self.coerce(pv, self.ptr_ty);
            let bytes = self.layouts.enum_size_for_ty(self.mir_fn.value_ty(*arg_id));
            let sz = self
                .builder
                .ins()
                .iconst(self.ptr_ty, i64::try_from(bytes).unwrap_or(24));
            let al = self.builder.ins().iconst(self.ptr_ty, 8);
            self.call_runtime(RuntimeSym::KolvFree, &[ptr, sz, al])?;
            return Ok(ClifIntrinsic::Void);
        }

        self.lower_runtime_hook_intrinsic(callee, args)
    }

    fn lower_cast_intrinsic(&mut self, callee: &str, recv: ValueId) -> Result<Value, CodegenError> {
        let v = self.val(recv)?;
        let vt = self.builder.func.dfg.value_type(v);
        if matches!(
            callee,
            "method::to_int" | "method::to_i64" | "method::to_u8"
        ) {
            return Ok(if vt.is_float() {
                self.builder.ins().fcvt_to_sint(self.ptr_ty, v)
            } else {
                self.coerce(v, self.ptr_ty)
            });
        }
        let target = if callee == "method::to_f32" {
            types::F32
        } else {
            types::F64
        };
        if vt == target {
            return Ok(v);
        }
        Ok(match (vt, target) {
            (types::F32, types::F64) => self.builder.ins().fpromote(types::F64, v),
            (types::F64, types::F32) => self.builder.ins().fdemote(types::F32, v),
            _ => {
                let iv = self.coerce(v, self.ptr_ty);
                self.builder.ins().fcvt_from_sint(target, iv)
            }
        })
    }

    fn lower_runtime_hook_intrinsic(
        &mut self,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
    ) -> Result<ClifIntrinsic, CodegenError> {
        match callee {
            "alloc_count" => {
                let r = self
                    .call_runtime(RuntimeSym::KolvAllocCount, &[])?
                    .unwrap_or_else(|| self.builder.ins().iconst(self.ptr_ty, 0));
                Ok(ClifIntrinsic::Value(r))
            }
            "reset_alloc_count" => {
                self.call_runtime(RuntimeSym::KolvResetAllocCount, &[])?;
                Ok(ClifIntrinsic::Void)
            }
            "assert_eq_int" => {
                if let (Some((_, a_id)), Some((_, e_id))) = (args.first(), args.get(1)) {
                    let av = self.val(*a_id)?;
                    let ai = self.coerce(av, self.ptr_ty);
                    let ev = self.val(*e_id)?;
                    let ei = self.coerce(ev, self.ptr_ty);
                    self.call_runtime(RuntimeSym::KolvAssertEqInt, &[ai, ei])?;
                }
                Ok(ClifIntrinsic::Void)
            }
            "assert_true" => {
                if let Some((_, c_id)) = args.first() {
                    let cv = self.val(*c_id)?;
                    let ci = self.coerce(cv, self.ptr_ty);
                    self.call_runtime(RuntimeSym::KolvAssertTrue, &[ci])?;
                }
                Ok(ClifIntrinsic::Void)
            }
            "println" => {
                if let Some((_, m_id)) = args.first() {
                    let mv = self.val(*m_id)?;
                    let mp = self.coerce(mv, self.ptr_ty);
                    self.call_runtime(RuntimeSym::KolvPrintln, &[mp])?;
                }
                Ok(ClifIntrinsic::Void)
            }
            "cli_argc" => {
                let r = self
                    .call_runtime(RuntimeSym::KolvCliArgc, &[])?
                    .unwrap_or_else(|| self.builder.ins().iconst(self.ptr_ty, 0));
                Ok(ClifIntrinsic::Value(r))
            }
            "cli_arg_eq" => {
                if let (Some((_, i_id)), Some((_, s_id))) = (args.first(), args.get(1)) {
                    let iv = self.val(*i_id)?;
                    let ii = self.coerce(iv, self.ptr_ty);
                    let sv = self.val(*s_id)?;
                    let sp = self.coerce(sv, self.ptr_ty);
                    let r = self
                        .call_runtime(RuntimeSym::KolvCliArgEq, &[ii, sp])?
                        .unwrap_or_else(|| self.builder.ins().iconst(self.ptr_ty, 0));
                    return Ok(ClifIntrinsic::Value(r));
                }
                Ok(ClifIntrinsic::Value(
                    self.builder.ins().iconst(self.ptr_ty, 0),
                ))
            }
            _ => Ok(ClifIntrinsic::NotIntrinsic),
        }
    }

    fn lower_cow_push(&mut self, buf: Value, elem: Value) -> Value {
        let len = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), buf, 8);
        let cap = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), buf, 16);
        let has_room = self.builder.ins().icmp(IntCC::UnsignedLessThan, len, cap);
        let write_bb = self.builder.create_block();
        let done_bb = self.builder.create_block();
        self.builder
            .ins()
            .brif(has_room, write_bb, &[], done_bb, &[]);

        self.builder.switch_to_block(write_bb);
        let data = self.builder.ins().iadd_imm_s(buf, 24);
        let off = self.builder.ins().imul_imm_s(len, 8);
        let slot = self.builder.ins().iadd(data, off);
        let word = self.coerce(elem, self.ptr_ty);
        self.builder.ins().store(MemFlagsData::new(), word, slot, 0);
        let next_len = self.builder.ins().iadd_imm_s(len, 1);
        self.builder
            .ins()
            .store(MemFlagsData::new(), next_len, buf, 8);
        self.builder.ins().jump(done_bb, &[]);

        self.builder.switch_to_block(done_bb);
        self.builder.ins().iconst(self.ptr_ty, 0)
    }

    fn lower_call_dyn(
        &mut self,
        trait_name: &str,
        method: &str,
        receiver: ValueId,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<Value>, CodegenError> {
        let recv_val = self.val(receiver)?;
        for vt in &self.mir.vtables {
            if vt.trait_name == trait_name
                && vt.methods.iter().any(|m| m == method)
                && let Some(&fid) = self.local_fns.get(&format!("{}.{method}", vt.concrete_ty))
            {
                let fref = self.module.declare_func_in_func(fid, self.builder.func);
                let mut call_args = vec![recv_val];
                for (_, a) in args {
                    call_args.push(self.val(*a)?);
                }
                let inst = self.builder.ins().call(fref, &call_args);
                return Ok(self.builder.inst_results(inst).first().copied());
            }
        }
        let _ = (recv_val, ret_ty);
        if *ret_ty == Ty::Unit {
            Ok(None)
        } else {
            Ok(Some(self.builder.ins().iconst(self.ptr_ty, 0)))
        }
    }

    fn lower_term(&mut self, term: &Terminator) -> Result<(), CodegenError> {
        match term {
            Terminator::Return(Some(vid)) if !is_void_return(self.mir_fn) => {
                let rv = self.val(*vid)?;
                let ret_ty = clif_type_for_ty(&self.mir_fn.ret_ty, self.ptr_ty);
                let coerced = self.coerce(rv, ret_ty);
                self.builder.ins().return_(&[coerced]);
            }
            Terminator::Return(_) => {
                self.builder.ins().return_(&[]);
            }
            Terminator::Goto { target, args } => {
                let clif_bb = self.block_map[target.0 as usize];
                let block_args: Vec<BlockArg> = args
                    .iter()
                    .enumerate()
                    .map(|(i, vid)| {
                        let v = self.val(*vid)?;
                        let expected = self.mir_fn.blocks[target.0 as usize]
                            .params
                            .get(i)
                            .map_or(self.ptr_ty, |(_, t)| clif_type_for_ty(t, self.ptr_ty));
                        Ok(BlockArg::Value(self.coerce(v, expected)))
                    })
                    .collect::<Result<_, CodegenError>>()?;
                self.builder.ins().jump(clif_bb, &block_args);
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let cv = self.val(*cond)?;
                let b = self.builder.ins().icmp_imm_s(IntCC::NotEqual, cv, 0);
                let t = self.block_map[then_bb.0 as usize];
                let e = self.block_map[else_bb.0 as usize];
                self.builder.ins().brif(b, t, &[], e, &[]);
            }
            Terminator::SwitchTag {
                scrutinee,
                arms,
                default_bb,
            } => self.lower_switch_tag(*scrutinee, arms, *default_bb)?,
            Terminator::DeferEdge { body_bb, .. } => {
                let target = self.block_map[body_bb.0 as usize];
                self.builder.ins().jump(target, &[]);
            }
            Terminator::Unreachable => {
                self.builder.ins().trap(TrapCode::unwrap_user(3));
            }
        }
        Ok(())
    }

    fn lower_switch_tag(
        &mut self,
        scrut_id: ValueId,
        arms: &[(String, BlockId)],
        default_bb: Option<BlockId>,
    ) -> Result<(), CodegenError> {
        let scrut = self.val(scrut_id)?;
        let scrut_ty = self.mir_fn.value_ty(scrut_id);
        let tag = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), scrut, 8);

        for (ctor, arm_bid) in arms {
            let expected = self.layouts.lookup_tag_for_ty(scrut_ty, ctor);
            let matched = self.builder.ins().icmp_imm_s(IntCC::Equal, tag, expected);
            let next_bb = self.builder.create_block();
            let arm_clif = self.block_map[arm_bid.0 as usize];
            self.builder
                .ins()
                .brif(matched, arm_clif, &[], next_bb, &[]);
            self.builder.switch_to_block(next_bb);
        }

        if let Some(dbb) = default_bb {
            let def_clif = self.block_map[dbb.0 as usize];
            self.builder.ins().jump(def_clif, &[]);
        } else {
            self.builder.ins().trap(TrapCode::unwrap_user(4));
        }
        Ok(())
    }
}

fn drop_symbol_name(ty_name: &str) -> String {
    let sanitized: String = ty_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("__kolv_drop_{sanitized}")
}

fn ty_has_type_param(ty: &Ty) -> bool {
    match ty {
        Ty::Param(_) | Ty::Infer(_) | Ty::Error => true,
        Ty::Named { args, .. } => args.iter().any(ty_has_type_param),
        Ty::Tuple(elems) => elems.iter().any(ty_has_type_param),
        Ty::Fn { params, ret, .. } => {
            params.iter().any(|(_, p)| ty_has_type_param(p)) || ty_has_type_param(ret)
        }
        _ => false,
    }
}

fn field_needs_drop(ty: &Ty, mir: &MirModule) -> bool {
    !ty_has_type_param(ty)
        && matches!(
            local_kind_of(ty, &mir.structs),
            LocalKind::BoxedAcyclic | LocalKind::CowContainer | LocalKind::SharedAtomic
        )
}

fn ty_needs_drop_helper(ty_name: &str, mir: &MirModule) -> bool {
    if let Some(fields) = mir.structs.get(ty_name) {
        return fields.iter().any(|(_, fty)| field_needs_drop(fty, mir));
    }
    if let Some(variants) = mir.enums.get(ty_name) {
        return variants
            .iter()
            .any(|(_, ftys)| ftys.iter().any(|fty| field_needs_drop(fty, mir)));
    }
    false
}

fn get_or_declare_drop_helper<M: Module>(
    module: &mut M,
    drop_state: &mut DropHelpersState,
    call_conv: CallConv,
    ptr_ty: Type,
    sname: &str,
) -> Result<FuncId, CodegenError> {
    if let Some(&fid) = drop_state.drop_fns.get(sname) {
        return Ok(fid);
    }
    let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
    sig.params
        .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
    let sym = drop_symbol_name(sname);
    let fid = module.declare_function(&sym, Linkage::Local, &sig)?;
    drop_state.drop_fns.insert(sname.to_owned(), fid);
    drop_state.pending_drops.push(sname.to_owned());
    Ok(fid)
}

#[allow(clippy::too_many_arguments)]
fn define_clif_drop_helper<M: Module>(
    module: &mut M,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    sname: &str,
    runtime_syms: &mut FxHashMap<RuntimeSym, FuncId>,
    drop_state: &mut DropHelpersState,
    ctx: &mut Context,
    fn_ctx: &mut FunctionBuilderContext,
    call_conv: CallConv,
    ptr_ty: Type,
    frontend_config: TargetFrontendConfig,
) -> Result<(), CodegenError> {
    ctx.func.signature = cranelift_codegen::ir::Signature::new(call_conv);
    ctx.func
        .signature
        .params
        .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));

    let mut builder = FunctionBuilder::new(&mut ctx.func, fn_ctx);
    let entry_bb = builder.create_block();
    let check_rc_bb = builder.create_block();
    let drop_body_bb = builder.create_block();
    let free_self_bb = builder.create_block();
    let done_bb = builder.create_block();

    builder.append_block_params_for_function_params(entry_bb);
    builder.switch_to_block(entry_bb);
    let p = builder.block_params(entry_bb)[0];
    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, p, 0);
    builder.ins().brif(is_null, done_bb, &[], check_rc_bb, &[]);

    builder.switch_to_block(check_rc_bb);
    let dec_fid = declare_runtime_sym(
        module,
        runtime_syms,
        RuntimeSym::KolvRcDecLocal,
        call_conv,
        ptr_ty,
    )?;
    let dec_fref = module.declare_func_in_func(dec_fid, builder.func);
    let dec_call = builder.ins().call(dec_fref, &[p]);
    let drop_now = builder.inst_results(dec_call)[0];
    let cond = builder.ins().icmp_imm_s(IntCC::NotEqual, drop_now, 0);
    builder.ins().brif(cond, drop_body_bb, &[], done_bb, &[]);

    builder.switch_to_block(drop_body_bb);
    let self_bytes = emit_clif_drop_body(
        module,
        mir,
        layouts,
        sname,
        p,
        free_self_bb,
        runtime_syms,
        drop_state,
        &mut builder,
        call_conv,
        ptr_ty,
    )?;

    builder.switch_to_block(free_self_bb);
    let free_fid = declare_runtime_sym(
        module,
        runtime_syms,
        RuntimeSym::KolvFree,
        call_conv,
        ptr_ty,
    )?;
    let free_fref = module.declare_func_in_func(free_fid, builder.func);
    let sz = builder
        .ins()
        .iconst(ptr_ty, i64::try_from(self_bytes).unwrap_or(16));
    let al = builder.ins().iconst(ptr_ty, 8);
    builder.ins().call(free_fref, &[p, sz, al]);
    builder.ins().jump(done_bb, &[]);

    builder.switch_to_block(done_bb);
    builder.ins().return_(&[]);
    builder.seal_all_blocks();
    builder.finalize(frontend_config);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_clif_drop_body<M: Module>(
    module: &mut M,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    sname: &str,
    p: Value,
    free_self_bb: cranelift_codegen::ir::Block,
    runtime_syms: &mut FxHashMap<RuntimeSym, FuncId>,
    drop_state: &mut DropHelpersState,
    builder: &mut FunctionBuilder<'_>,
    call_conv: CallConv,
    ptr_ty: Type,
) -> Result<usize, CodegenError> {
    if let Some(fields) = mir.structs.get(sname) {
        for (idx, (_, fty)) in fields.iter().enumerate() {
            if field_needs_drop(fty, mir) {
                let off = 8 + i32::try_from(idx).unwrap_or(0) * 8;
                let child = builder.ins().load(ptr_ty, MemFlagsData::new(), p, off);
                emit_clif_field_drop(
                    module,
                    mir,
                    layouts,
                    fty,
                    child,
                    runtime_syms,
                    drop_state,
                    builder,
                    call_conv,
                    ptr_ty,
                )?;
            }
        }
        builder.ins().jump(free_self_bb, &[]);
        return Ok(8 + fields.len() * 8);
    }

    if let Some(variants) = mir.enums.get(sname) {
        let tag = builder.ins().load(ptr_ty, MemFlagsData::new(), p, 8);
        for (vname, ftys) in variants {
            if !ftys.iter().any(|fty| field_needs_drop(fty, mir)) {
                continue;
            }
            let expected = layouts.enum_tag(sname, vname);
            let matched = builder.ins().icmp_imm_s(IntCC::Equal, tag, expected);
            let arm_bb = builder.create_block();
            let next_bb = builder.create_block();
            builder.ins().brif(matched, arm_bb, &[], next_bb, &[]);

            builder.switch_to_block(arm_bb);
            for (fidx, fty) in ftys.iter().enumerate() {
                if field_needs_drop(fty, mir) {
                    let off = 16 + i32::try_from(fidx).unwrap_or(0) * 8;
                    let child = builder.ins().load(ptr_ty, MemFlagsData::new(), p, off);
                    emit_clif_field_drop(
                        module,
                        mir,
                        layouts,
                        fty,
                        child,
                        runtime_syms,
                        drop_state,
                        builder,
                        call_conv,
                        ptr_ty,
                    )?;
                }
            }
            builder.ins().jump(free_self_bb, &[]);
            builder.switch_to_block(next_bb);
        }
        builder.ins().jump(free_self_bb, &[]);
        return Ok(layouts.enum_cell_size(sname));
    }

    builder.ins().jump(free_self_bb, &[]);
    Ok(16)
}

#[allow(clippy::too_many_arguments)]
fn emit_clif_field_drop<M: Module>(
    module: &mut M,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    fty: &Ty,
    child: Value,
    runtime_syms: &mut FxHashMap<RuntimeSym, FuncId>,
    drop_state: &mut DropHelpersState,
    builder: &mut FunctionBuilder<'_>,
    call_conv: CallConv,
    ptr_ty: Type,
) -> Result<(), CodegenError> {
    if let Some(child_name) = ty_head_name(fty)
        && (layouts.is_struct_ty(fty) || mir.enums.contains_key(child_name))
        && ty_needs_drop_helper(child_name, mir)
    {
        let fid = get_or_declare_drop_helper(module, drop_state, call_conv, ptr_ty, child_name)?;
        let fref = module.declare_func_in_func(fid, builder.func);
        builder.ins().call(fref, &[child]);
        return Ok(());
    }

    let lk = local_kind_of(fty, &mir.structs);
    if lk == LocalKind::SharedAtomic {
        let fid = declare_runtime_sym(
            module,
            runtime_syms,
            RuntimeSym::KolvRcDecAtomic,
            call_conv,
            ptr_ty,
        )?;
        let fref = module.declare_func_in_func(fid, builder.func);
        builder.ins().call(fref, &[child]);
        return Ok(());
    }

    let dec_fid = declare_runtime_sym(
        module,
        runtime_syms,
        RuntimeSym::KolvRcDecLocal,
        call_conv,
        ptr_ty,
    )?;
    let dec_fref = module.declare_func_in_func(dec_fid, builder.func);
    let dec_call = builder.ins().call(dec_fref, &[child]);
    let drop_now = builder.inst_results(dec_call)[0];
    if lk == LocalKind::CowContainer {
        let cond = builder.ins().icmp_imm_s(IntCC::NotEqual, drop_now, 0);
        let free_bb = builder.create_block();
        let cont_bb = builder.create_block();
        builder.ins().brif(cond, free_bb, &[], cont_bb, &[]);
        builder.switch_to_block(free_bb);
        let cow_fid = declare_runtime_sym(
            module,
            runtime_syms,
            RuntimeSym::KolvCowFree,
            call_conv,
            ptr_ty,
        )?;
        let cow_fref = module.declare_func_in_func(cow_fid, builder.func);
        let eight = builder.ins().iconst(ptr_ty, 8);
        builder.ins().call(cow_fref, &[child, eight, eight]);
        builder.ins().jump(cont_bb, &[]);
        builder.switch_to_block(cont_bb);
    } else if let Some(child_name) = ty_head_name(fty)
        && (layouts.is_struct_ty(fty) || mir.enums.contains_key(child_name))
    {
        let cond = builder.ins().icmp_imm_s(IntCC::NotEqual, drop_now, 0);
        let free_bb = builder.create_block();
        let cont_bb = builder.create_block();
        builder.ins().brif(cond, free_bb, &[], cont_bb, &[]);
        builder.switch_to_block(free_bb);
        let free_fid = declare_runtime_sym(
            module,
            runtime_syms,
            RuntimeSym::KolvFree,
            call_conv,
            ptr_ty,
        )?;
        let free_fref = module.declare_func_in_func(free_fid, builder.func);
        let bytes = if layouts.is_struct_ty(fty) {
            8 + layouts.struct_field_count(child_name) * 8
        } else {
            layouts.enum_cell_size(child_name)
        };
        let sz = builder
            .ins()
            .iconst(ptr_ty, i64::try_from(bytes).unwrap_or(16));
        let al = builder.ins().iconst(ptr_ty, 8);
        builder.ins().call(free_fref, &[child, sz, al]);
        builder.ins().jump(cont_bb, &[]);
        builder.switch_to_block(cont_bb);
    }
    Ok(())
}
