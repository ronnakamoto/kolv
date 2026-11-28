//! Cranelift IR lowering from verified Kolv SSA MIR.

use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, BlockArg, InstBuilder, MemFlagsData, Signature, StackSlot, StackSlotData,
    StackSlotKind, TrapCode, Type, Value, types,
};
use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};
use cranelift_codegen::verify_function;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};
use kolv_hir::{BinaryOp, UnaryOp};
use kolv_mir::{
    BlockId, CFieldLayout, InstKind, LocalKind, MirExternFn, MirFn, MirModule, Terminator, ValueId,
    local_kind_of,
};
use kolv_rt_core::RC_MAX;
use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::CodegenError;
use crate::abi::{
    ModuleLayouts, RuntimeSym, build_extern_signature, build_fn_signature, clif_ffi_type_for_ty,
    clif_type_for_ty, declare_runtime_sym, fnv1a_64, is_void_return, ty_head_name,
};

const IMMORTAL_HEADER_BITS: i64 = (3_u64 << 62 | 1).cast_signed();

struct PendingCThunk {
    clif_fid: FuncId,
    closure_fn: String,
    params: Vec<Ty>,
    ret: Ty,
}

#[derive(Default)]
struct DropHelpersState {
    drop_fns: FxHashMap<String, FuncId>,
    pending_drops: Vec<String>,
    pod_drop_fns: FxHashMap<String, (FuncId, u32, u32)>,
    pending_pod_drops: Vec<String>,
    closure_drop_fns: FxHashMap<String, (FuncId, Vec<Ty>)>,
    pending_closure_drops: Vec<String>,
    dyn_drop_fn: Option<FuncId>,
    dyn_drop_defined: bool,
    c_thunk_ids: FxHashMap<String, FuncId>,
    pending_c_thunks: Vec<PendingCThunk>,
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
        let link_name = f.export_symbol.as_deref().unwrap_or(&f.name);
        let linkage = if f.is_closure {
            Linkage::Local
        } else {
            Linkage::Export
        };
        let fid = module.declare_function(link_name, linkage, &sig)?;
        local_fns.insert(f.name.clone(), fid);
    }

    let mut extern_fns = FxHashMap::default();
    for ext in &mir.extern_fns {
        let sig = build_extern_signature(ext, call_conv, ptr_ty);
        let fid = module.declare_function(&ext.symbol, Linkage::Import, &sig)?;
        extern_fns.insert(ext.name.clone(), (fid, ext));
    }

    let str_ids = emit_string_globals(module, &mir.strings)?;

    let mut runtime_syms = FxHashMap::default();
    let mut drop_state = DropHelpersState::default();
    let vtable_ids = emit_vtable_globals(
        module,
        mir,
        &layouts,
        &local_fns,
        &mut drop_state,
        call_conv,
        ptr_ty,
    )?;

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
            &extern_fns,
            &vtable_ids,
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

    flush_pending_helpers(
        module,
        mir,
        &layouts,
        &local_fns,
        &mut runtime_syms,
        &mut drop_state,
        &mut fn_ctx,
        call_conv,
        ptr_ty,
        frontend_config,
    )?;

    Ok((local_fns, clif_out))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn flush_pending_helpers<M: Module>(
    module: &mut M,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    local_fns: &FxHashMap<String, FuncId>,
    runtime_syms: &mut FxHashMap<RuntimeSym, FuncId>,
    drop_state: &mut DropHelpersState,
    fn_ctx: &mut FunctionBuilderContext,
    call_conv: CallConv,
    ptr_ty: Type,
    frontend_config: TargetFrontendConfig,
) -> Result<(), CodegenError> {
    loop {
        if let Some(sname) = drop_state.pending_drops.pop() {
            let Some(&fid) = drop_state.drop_fns.get(&sname) else {
                continue;
            };
            let mut ctx = module.make_context();
            define_clif_drop_helper(
                module,
                mir,
                layouts,
                &sname,
                runtime_syms,
                drop_state,
                &mut ctx,
                fn_ctx,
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
        } else if let Some(pod_name) = drop_state.pending_pod_drops.pop() {
            let Some(&(fid, size, align)) = drop_state.pod_drop_fns.get(&pod_name) else {
                continue;
            };
            let mut ctx = module.make_context();
            define_clif_pod_drop_helper(
                module,
                size,
                align,
                runtime_syms,
                &mut ctx,
                fn_ctx,
                call_conv,
                ptr_ty,
                frontend_config,
            )?;
            if let Err(errs) = verify_function(&ctx.func, module.isa()) {
                return Err(CodegenError::Verify(format!(
                    "__kolv_drop_pod_{pod_name}: {errs}"
                )));
            }
            module.define_function(fid, &mut ctx)?;
        } else if let Some(closure_fn) = drop_state.pending_closure_drops.pop() {
            let Some((fid, cap_tys)) = drop_state.closure_drop_fns.get(&closure_fn).cloned() else {
                continue;
            };
            let mut ctx = module.make_context();
            define_clif_closure_drop_helper(
                module,
                mir,
                layouts,
                &cap_tys,
                runtime_syms,
                drop_state,
                &mut ctx,
                fn_ctx,
                call_conv,
                ptr_ty,
                frontend_config,
            )?;
            if let Err(errs) = verify_function(&ctx.func, module.isa()) {
                return Err(CodegenError::Verify(format!(
                    "closure drop {closure_fn}: {errs}"
                )));
            }
            module.define_function(fid, &mut ctx)?;
        } else if let Some(dyn_fid) = drop_state.dyn_drop_fn
            && !drop_state.dyn_drop_defined
        {
            drop_state.dyn_drop_defined = true;
            let mut ctx = module.make_context();
            define_clif_dyn_drop_helper(
                module,
                runtime_syms,
                &mut ctx,
                fn_ctx,
                call_conv,
                ptr_ty,
                frontend_config,
            )?;
            if let Err(errs) = verify_function(&ctx.func, module.isa()) {
                return Err(CodegenError::Verify(format!("__kolv_drop_dyn: {errs}")));
            }
            module.define_function(dyn_fid, &mut ctx)?;
        } else if let Some(thunk) = drop_state.pending_c_thunks.pop() {
            let Some(&target_fid) = local_fns.get(&thunk.closure_fn) else {
                continue;
            };
            let mut ctx = module.make_context();
            define_clif_c_thunk(
                module,
                target_fid,
                &thunk,
                &mut ctx,
                fn_ctx,
                call_conv,
                ptr_ty,
                frontend_config,
            );
            if let Err(errs) = verify_function(&ctx.func, module.isa()) {
                return Err(CodegenError::Verify(format!(
                    "c_thunk {}: {errs}",
                    thunk.closure_fn
                )));
            }
            module.define_function(thunk.clif_fid, &mut ctx)?;
        } else {
            break;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_vtable_globals<M: Module>(
    module: &mut M,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    local_fns: &FxHashMap<String, FuncId>,
    drop_state: &mut DropHelpersState,
    call_conv: CallConv,
    ptr_ty: Type,
) -> Result<FxHashMap<(String, String), DataId>, CodegenError> {
    let mut out = FxHashMap::default();
    let ptr_bytes = usize::try_from(ptr_ty.bytes()).unwrap_or(8);
    for vt in &mir.vtables {
        if vt.concrete_ty == "<trait-object>" {
            continue;
        }
        let key = (vt.concrete_ty.clone(), vt.trait_name.clone());
        if out.contains_key(&key) {
            continue;
        }
        let total_words = 3 + vt.methods.len();
        let mut buf = vec![0u8; total_words * ptr_bytes];

        let (size_val, align_val) = if let Some(c) = layouts.repr_c_layout(&vt.concrete_ty) {
            (u64::from(c.size.max(1)), u64::from(c.align.max(1)))
        } else if let Some(fields) = mir.structs.get(&vt.concrete_ty) {
            (u64::try_from(8 + fields.len() * 8).unwrap_or(16), 8)
        } else if mir.enums.contains_key(&vt.concrete_ty) {
            (
                u64::try_from(layouts.enum_cell_size(&vt.concrete_ty)).unwrap_or(24),
                8,
            )
        } else {
            (8, 8)
        };
        buf[ptr_bytes..ptr_bytes * 2].copy_from_slice(&size_val.to_ne_bytes()[..ptr_bytes]);
        buf[ptr_bytes * 2..ptr_bytes * 3].copy_from_slice(&align_val.to_ne_bytes()[..ptr_bytes]);

        let sym = vtable_symbol_name(&vt.concrete_ty, &vt.trait_name);
        let did = module.declare_data(&sym, Linkage::Local, false, false)?;
        let mut desc = DataDescription::new();
        desc.define(buf.into_boxed_slice());
        desc.set_align(8);

        if let Some(c) = layouts.repr_c_layout(&vt.concrete_ty) {
            let pod_drop = get_or_declare_pod_drop_helper(
                module,
                drop_state,
                call_conv,
                ptr_ty,
                &vt.concrete_ty,
                c.size.max(1),
                c.align.max(1),
            )?;
            let fref = module.declare_func_in_data(pod_drop, &mut desc);
            desc.write_function_addr(0, fref);
        } else if mir.structs.contains_key(&vt.concrete_ty)
            || mir.enums.contains_key(&vt.concrete_ty)
        {
            let fid =
                get_or_declare_drop_helper(module, drop_state, call_conv, ptr_ty, &vt.concrete_ty)?;
            let fref = module.declare_func_in_data(fid, &mut desc);
            desc.write_function_addr(0, fref);
        }

        for (midx, mname) in vt.methods.iter().enumerate() {
            let mkey = format!("{}.{mname}", vt.concrete_ty);
            if let Some(&fid) = local_fns.get(&mkey) {
                let fref = module.declare_func_in_data(fid, &mut desc);
                let byte_off = u32::try_from((3 + midx) * ptr_bytes).unwrap_or(24);
                desc.write_function_addr(byte_off, fref);
            }
        }
        module.define_data(did, &desc)?;
        out.insert(key, did);
    }
    Ok(out)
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
    extern_fns: &FxHashMap<String, (FuncId, &MirExternFn)>,
    vtable_ids: &FxHashMap<(String, String), DataId>,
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
        let raw_pval = builder.block_params(entry_clif)[idx];
        let pval = if mir_fn.export_symbol.is_some() {
            coerce_from_ffi(&mut builder, raw_pval, &p.ty, ptr_ty)
        } else {
            raw_pval
        };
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
        extern_fns,
        vtable_ids,
        str_ids,
        runtime_syms,
        drop_state,
        builder: &mut builder,
        block_map: &block_map,
        local_slots,
        values,
        proj_addrs: FxHashMap::default(),
        loaded_from_slot: FxHashMap::default(),
        direct_make_closures: FxHashMap::default(),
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
    if actual == types::F32 && target == types::I64 {
        let d = builder.ins().fpromote(types::F64, val);
        return builder.ins().bitcast(types::I64, MemFlagsData::new(), d);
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
    extern_fns: &'a FxHashMap<String, (FuncId, &'a MirExternFn)>,
    vtable_ids: &'a FxHashMap<(String, String), DataId>,
    str_ids: &'a [DataId],
    runtime_syms: &'a mut FxHashMap<RuntimeSym, FuncId>,
    drop_state: &'a mut DropHelpersState,
    builder: &'a mut FunctionBuilder<'b>,
    block_map: &'a [cranelift_codegen::ir::Block],
    local_slots: FxHashMap<kolv_mir::LocalSlot, StackSlot>,
    values: FxHashMap<ValueId, Value>,
    proj_addrs: FxHashMap<ValueId, Value>,
    loaded_from_slot: FxHashMap<ValueId, StackSlot>,
    direct_make_closures: FxHashMap<ValueId, String>,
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

    #[allow(clippy::too_many_lines)]
    fn lower_inst(&mut self, inst: &kolv_mir::MirInst) -> Result<(), CodegenError> {
        let res_id = inst.result;
        let out = match &inst.kind {
            InstKind::ConstInt(n) => Some(self.builder.ins().iconst(self.ptr_ty, *n)),
            InstKind::ConstFloat(bits) => Some(if inst.ty == Ty::F32 {
                #[allow(clippy::cast_possible_truncation)]
                let f = f64::from_bits(*bits) as f32;
                self.builder.ins().f32const(f)
            } else {
                self.builder.ins().f64const(f64::from_bits(*bits))
            }),
            InstKind::ConstBool(b) => Some(self.builder.ins().iconst(self.ptr_ty, i64::from(*b))),
            InstKind::ConstStr(idx) => Some(self.lower_str_const(*idx)),
            InstKind::ConstUnit => Some(self.builder.ins().iconst(self.ptr_ty, 0)),
            InstKind::AddrOfLocal(slot) => {
                let ss = *self
                    .local_slots
                    .get(slot)
                    .ok_or_else(|| CodegenError::Lower(format!("unknown local slot {slot:?}")))?;
                Some(self.builder.ins().stack_addr(self.ptr_ty, ss, 0))
            }
            InstKind::MakeClosure {
                fn_name,
                is_esc,
                captures,
            } => Some(self.lower_make_closure(fn_name, *is_esc, captures, res_id)?),
            InstKind::ClosureEnvLoad { env, index, by_ref } => {
                Some(self.lower_closure_env_load(*env, *index, *by_ref, &inst.ty)?)
            }
            InstKind::ClosureEnvStore { env, index, value } => {
                self.lower_closure_env_store(*env, *index, *value)?;
                None
            }
            InstKind::MakeDynObject {
                concrete_ty,
                trait_name,
                value,
            } => Some(self.lower_make_dyn_object(concrete_ty, trait_name, *value)?),
            InstKind::Copy(v) | InstKind::ArenaViewEnter { arena: v } => Some(self.val(*v)?),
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
            InstKind::AllocStruct { name, fields } => {
                Some(self.lower_alloc_struct(name, fields, &inst.ty)?)
            }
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
            InstKind::CallClosure { callee, args } => {
                self.lower_call_closure(*callee, args, &inst.ty)?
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
        let base_ty = self.mir_fn.value_ty(base_id);
        if let Some(sname) = ty_head_name(base_ty)
            && let Some(c) = self.layouts.repr_c_layout(sname).cloned()
        {
            let fl = find_c_field(&c.fields, field);
            return Ok(emit_c_field_load(
                self.builder,
                self.ptr_ty,
                self.layouts,
                base,
                fl,
            ));
        }
        let off = self.layouts.field_byte_offset(base_ty, field);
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
        let stride = self.layouts.elem_size_for_ty(ty);
        let byte_off = self.builder.ins().imul_imm_s(idx, stride);
        let elem_addr = self.builder.ins().iadd(data_ptr, byte_off);
        if let Some(id) = res_id {
            self.proj_addrs.insert(id, elem_addr);
        }
        if ty_head_name(ty).is_some_and(|n| self.layouts.is_repr_c(n)) {
            return Ok(elem_addr);
        }
        let load_ty = clif_type_for_ty(ty, self.ptr_ty);
        Ok(match (ty, stride) {
            (Ty::I8, 1) => self
                .builder
                .ins()
                .sload8(load_ty, MemFlagsData::new(), elem_addr, 0),
            (_, 1) => self
                .builder
                .ins()
                .uload8(load_ty, MemFlagsData::new(), elem_addr, 0),
            (Ty::I16, 2) => self
                .builder
                .ins()
                .sload16(load_ty, MemFlagsData::new(), elem_addr, 0),
            (_, 2) => self
                .builder
                .ins()
                .uload16(load_ty, MemFlagsData::new(), elem_addr, 0),
            (Ty::I32, 4) if load_ty == self.ptr_ty => {
                self.builder
                    .ins()
                    .sload32(MemFlagsData::new(), elem_addr, 0)
            }
            (_, 4) if load_ty == self.ptr_ty => {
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
            && let Some(c) = self.layouts.repr_c_layout(name)
        {
            let size = c.size.max(1);
            let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                size,
                3,
            ));
            let ptr = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
            emit_zero_bytes(self.builder, self.ptr_ty, ptr, size);
            return ptr;
        }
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
        let val_ty = self.mir_fn.value_ty(val_id);
        if let Some(&elem_addr) = self.proj_addrs.get(&dest_id) {
            if let Some(sname) = ty_head_name(val_ty)
                && let Some(c) = self.layouts.repr_c_layout(sname).cloned()
            {
                emit_byte_copy(self.builder, v, elem_addr, c.size);
                return Ok(());
            }
            match self.layouts.elem_size_for_ty(val_ty) {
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
        let dest_ty = self.mir_fn.value_ty(dest_id);
        if let Some(sname) = ty_head_name(dest_ty)
            && let Some(c) = self.layouts.repr_c_layout(sname).cloned()
        {
            if field_offset == 0 {
                emit_byte_copy(self.builder, v, dest, c.size);
            } else if let Some(fl) = c.fields.get((field_offset - 1) as usize) {
                emit_c_field_store(self.builder, self.ptr_ty, self.layouts, dest, fl, v);
            }
            return Ok(());
        }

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
        inst_ty: &Ty,
    ) -> Result<Value, CodegenError> {
        if name == "TupleOrList" {
            let elem_ty = match inst_ty {
                Ty::Named { name: col, args } if matches!(col.as_str(), "Vec" | "Slice") => {
                    args.first().cloned().unwrap_or(Ty::Int)
                }
                _ => Ty::Int,
            };
            let (elem_size, elem_align) = self.layouts.elem_layout(&elem_ty);
            let data_off = ((24 + elem_align - 1) & !(elem_align - 1)) as i32;
            let cap = self
                .builder
                .ins()
                .iconst(self.ptr_ty, i64::try_from(fields.len().max(4)).unwrap_or(4));
            let esz = self.builder.ins().iconst(self.ptr_ty, elem_size);
            let eal = self.builder.ins().iconst(self.ptr_ty, elem_align);
            let kind = self.builder.ins().iconst(types::I8, 0);
            let ptr = self
                .call_runtime(RuntimeSym::KolvCowAlloc, &[cap, esz, eal, kind])?
                .ok_or_else(|| CodegenError::Lower("kolv_cow_alloc missing return".to_owned()))?;
            let len_v = self
                .builder
                .ins()
                .iconst(self.ptr_ty, i64::try_from(fields.len()).unwrap_or(0));
            self.builder.ins().store(MemFlagsData::new(), len_v, ptr, 8);
            for (i, (_, fv_id)) in fields.iter().enumerate() {
                let fv = self.val(*fv_id)?;
                let off = data_off
                    + i32::try_from(i).unwrap_or(0) * i32::try_from(elem_size).unwrap_or(8);
                if let Some(sname) = ty_head_name(&elem_ty)
                    && let Some(c) = self.layouts.repr_c_layout(sname).cloned()
                {
                    let slot_addr = self.builder.ins().iadd_imm_s(ptr, i64::from(off));
                    emit_byte_copy(self.builder, fv, slot_addr, c.size);
                } else {
                    emit_scalar_store_at(self.builder, self.ptr_ty, &elem_ty, fv, ptr, off);
                }
            }
            return Ok(ptr);
        }

        if let Some(c) = self.layouts.repr_c_layout(name).cloned() {
            let size = c.size.max(1);
            let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                size,
                3,
            ));
            let base = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
            emit_zero_bytes(self.builder, self.ptr_ty, base, size);
            for (fname, fv_id) in fields {
                let fv = self.val(*fv_id)?;
                let fl = find_c_field(&c.fields, fname);
                emit_c_field_store(self.builder, self.ptr_ty, self.layouts, base, fl, fv);
            }
            return Ok(base);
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

    #[allow(clippy::too_many_lines)]
    fn lower_rc_dec_local(&mut self, val_id: ValueId) -> Result<(), CodegenError> {
        let ptr = self.val(val_id)?;
        let ty = self.mir_fn.value_ty(val_id);
        if matches!(ty, Ty::DynTrait(_)) {
            let fid = get_or_declare_dyn_drop_helper(
                self.module,
                self.drop_state,
                self.call_conv,
                self.ptr_ty,
            )?;
            let fref = self.module.declare_func_in_func(fid, self.builder.func);
            self.builder.ins().call(fref, &[ptr]);
            return Ok(());
        }
        if matches!(ty, Ty::Fn { is_esc: true, .. }) {
            let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, ptr, 0);
            let chk_bb = self.builder.create_block();
            let call_bb = self.builder.create_block();
            let done_bb = self.builder.create_block();
            self.builder.ins().brif(is_null, done_bb, &[], chk_bb, &[]);

            self.builder.switch_to_block(chk_bb);
            let drop_fn = self
                .builder
                .ins()
                .load(self.ptr_ty, MemFlagsData::new(), ptr, 16);
            let fn_null = self.builder.ins().icmp_imm_s(IntCC::Equal, drop_fn, 0);
            self.builder.ins().brif(fn_null, done_bb, &[], call_bb, &[]);

            self.builder.switch_to_block(call_bb);
            let mut sig = Signature::new(self.call_conv);
            sig.params.push(AbiParam::new(self.ptr_ty));
            let sref = self.builder.func.import_signature(sig);
            self.builder.ins().call_indirect(sref, drop_fn, &[ptr]);
            self.builder.ins().jump(done_bb, &[]);

            self.builder.switch_to_block(done_bb);
            return Ok(());
        }
        if let Some(sname) = ty_head_name(ty)
            && self.layouts.is_repr_c(sname)
        {
            return Ok(());
        }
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
            let (elem_ty_opt, esz, eal) = cow_elem_layout_info(ty, self.layouts);
            if let Some(elem_ty) = elem_ty_opt
                && field_needs_drop(&elem_ty, self.mir)
            {
                emit_clif_cow_elems_drop(
                    self.module,
                    self.mir,
                    self.layouts,
                    &elem_ty,
                    ptr,
                    esz,
                    eal,
                    self.runtime_syms,
                    self.drop_state,
                    self.builder,
                    self.call_conv,
                    self.ptr_ty,
                )?;
            }
            let esz_v = self.builder.ins().iconst(self.ptr_ty, esz);
            let eal_v = self.builder.ins().iconst(self.ptr_ty, eal);
            self.call_runtime(RuntimeSym::KolvCowFree, &[ptr, esz_v, eal_v])?;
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
        let ty = self.mir_fn.value_ty(val_id);
        let (_, elem_size, elem_align) = cow_elem_layout_info(ty, self.layouts);
        let esz = self.builder.ins().iconst(self.ptr_ty, elem_size);
        let eal = self.builder.ins().iconst(self.ptr_ty, elem_align);
        let null_fn = self.builder.ins().iconst(self.ptr_ty, 0);
        let new_ptr = self
            .call_runtime(RuntimeSym::KolvCowDetachIfShared, &[cur, esz, eal, null_fn])?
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
        match self.lower_intrinsic_call(callee, args, ret_ty)? {
            ClifIntrinsic::Value(v) => return Ok(Some(v)),
            ClifIntrinsic::Void => return Ok(None),
            ClifIntrinsic::NotIntrinsic => {}
        }

        if let Some(&(fid, ext)) = self.extern_fns.get(callee) {
            return self.lower_extern_call(fid, ext, args);
        }

        if let Some(&fid) = self.local_fns.get(callee) {
            let fref = self.module.declare_func_in_func(fid, self.builder.func);
            let mut arg_vals = Vec::with_capacity(args.len());
            if let Some(target_fn) = self.mir.functions.iter().find(|f| f.name == callee) {
                let is_export = target_fn.export_symbol.is_some();
                for (i, (_, vid)) in args.iter().enumerate() {
                    let v = self.val(*vid)?;
                    if let Some(p) = target_fn.params.get(i) {
                        if is_export {
                            arg_vals.push(coerce_to_ffi(self.builder, v, &p.ty, self.ptr_ty));
                        } else {
                            let expected = clif_type_for_ty(&p.ty, self.ptr_ty);
                            arg_vals.push(self.coerce(v, expected));
                        }
                    } else {
                        arg_vals.push(v);
                    }
                }
                let inst = self.builder.ins().call(fref, &arg_vals);
                let res = self.builder.inst_results(inst).first().copied().map(|rv| {
                    if is_export {
                        coerce_from_ffi(self.builder, rv, &target_fn.ret_ty, self.ptr_ty)
                    } else {
                        rv
                    }
                });
                return Ok(res);
            }
            for (_, vid) in args {
                arg_vals.push(self.val(*vid)?);
            }
            let inst = self.builder.ins().call(fref, &arg_vals);
            return Ok(self.builder.inst_results(inst).first().copied());
        }

        if callee.starts_with("method::")
            || matches!(callee, "todo" | "len" | "parallel" | "print" | "panic")
        {
            if *ret_ty == Ty::Unit {
                return Ok(None);
            }
            let rty = clif_type_for_ty(ret_ty, self.ptr_ty);
            let z = self.builder.ins().iconst(self.ptr_ty, 0);
            return Ok(Some(self.coerce(z, rty)));
        }

        Err(CodegenError::MissingSymbol(callee.to_owned()))
    }

    fn lower_extern_call(
        &mut self,
        fid: FuncId,
        ext: &MirExternFn,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
    ) -> Result<Option<Value>, CodegenError> {
        let mut arg_vals = Vec::with_capacity(args.len());
        if !ext.is_c_abi {
            for (i, (_, vid)) in args.iter().enumerate() {
                let raw = self.val(*vid)?;
                let coerced = if let Some((_, pty)) = ext.params.get(i) {
                    self.coerce(raw, clif_type_for_ty(pty, self.ptr_ty))
                } else {
                    raw
                };
                arg_vals.push(coerced);
            }
            let fref = self.module.declare_func_in_func(fid, self.builder.func);
            let inst = self.builder.ins().call(fref, &arg_vals);
            if ext.uses_dps || ext.ret_ty == Ty::Unit {
                return Ok(None);
            }
            return Ok(self.builder.inst_results(inst).first().copied());
        }
        for (i, (_, vid)) in args.iter().enumerate() {
            let raw = self.val(*vid)?;
            if let Some((_, pty)) = ext.params.get(i) {
                if let Ty::Fn {
                    params: fn_ps,
                    ret: fn_ret,
                    is_esc: false,
                } = pty
                {
                    if let Some(closure_fn) = self.direct_make_closures.get(vid).cloned() {
                        let thunk_fid = get_or_declare_c_thunk(
                            self.module,
                            self.drop_state,
                            &closure_fn,
                            &fn_ps.iter().map(|(_, t)| t.clone()).collect::<Vec<_>>(),
                            fn_ret,
                            self.call_conv,
                            self.ptr_ty,
                        )?;
                        let fref = self
                            .module
                            .declare_func_in_func(thunk_fid, self.builder.func);
                        let addr = self.builder.ins().func_addr(self.ptr_ty, fref);
                        arg_vals.push(addr);
                    } else {
                        let fn_ptr =
                            self.builder
                                .ins()
                                .load(self.ptr_ty, MemFlagsData::new(), raw, 8);
                        arg_vals.push(fn_ptr);
                    }
                } else {
                    arg_vals.push(coerce_to_ffi(self.builder, raw, pty, self.ptr_ty));
                }
            } else {
                arg_vals.push(raw);
            }
        }
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        let inst = self.builder.ins().call(fref, &arg_vals);
        if ext.uses_dps || ext.ret_ty == Ty::Unit {
            return Ok(None);
        }
        let res = self
            .builder
            .inst_results(inst)
            .first()
            .copied()
            .map(|v| coerce_from_ffi(self.builder, v, &ext.ret_ty, self.ptr_ty));
        Ok(res)
    }

    fn lower_intrinsic_call(
        &mut self,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<ClifIntrinsic, CodegenError> {
        if callee == "method::new"
            && let Some(elem_ty) = match ret_ty {
                Ty::Named { name, args } if name == "Vec" => args.first(),
                _ => None,
            }
        {
            let (elem_size, elem_align) = self.layouts.elem_layout(elem_ty);
            let cap = self.builder.ins().iconst(self.ptr_ty, 8);
            let esz = self.builder.ins().iconst(self.ptr_ty, elem_size);
            let eal = self.builder.ins().iconst(self.ptr_ty, elem_align);
            let kind = self.builder.ins().iconst(types::I8, 0);
            let ptr = self
                .call_runtime(RuntimeSym::KolvCowAlloc, &[cap, esz, eal, kind])?
                .ok_or_else(|| CodegenError::Lower("kolv_cow_alloc missing return".to_owned()))?;
            return Ok(ClifIntrinsic::Value(ptr));
        }

        if callee == "method::len"
            && let Some((_, recv)) = args.first()
        {
            let r = self.val(*recv)?;
            let (_, len) = self.emit_buf_ptr_len(r);
            return Ok(ClifIntrinsic::Value(len));
        }

        if matches!(callee, "method::as_bytes" | "method::as_slice")
            && let Some((_, recv)) = args.first()
        {
            let r = self.val(*recv)?;
            return Ok(ClifIntrinsic::Value(self.coerce(r, self.ptr_ty)));
        }

        if callee == "method::push" && args.len() == 2 {
            let v = self.lower_cow_push(args[0].1, args[1].1)?;
            return Ok(ClifIntrinsic::Value(v));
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

    fn lower_cow_push(
        &mut self,
        buf_vid: ValueId,
        elem_vid: ValueId,
    ) -> Result<Value, CodegenError> {
        let mut buf = self.val(buf_vid)?;
        let elem = self.val(elem_vid)?;
        let elem_ty = self.mir_fn.value_ty(elem_vid).clone();
        let (elem_size, elem_align) = self.layouts.elem_layout(&elem_ty);
        let data_off = (24 + elem_align - 1) & !(elem_align - 1);

        let len = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), buf, 8);
        let cap = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), buf, 16);
        let need_grow = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, len, cap);

        let grow_bb = self.builder.create_block();
        let write_bb = self.builder.create_block();
        self.builder.append_block_param(write_bb, self.ptr_ty);
        self.builder
            .ins()
            .brif(need_grow, grow_bb, &[], write_bb, &[BlockArg::Value(buf)]);

        self.builder.switch_to_block(grow_bb);
        let doubled = self.builder.ins().imul_imm_s(cap, 2);
        let eight = self.builder.ins().iconst(self.ptr_ty, 8);
        let lt_eight = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, doubled, eight);
        let new_cap = self.builder.ins().select(lt_eight, eight, doubled);
        let esz = self.builder.ins().iconst(self.ptr_ty, elem_size);
        let eal = self.builder.ins().iconst(self.ptr_ty, elem_align);
        let kind = self.builder.ins().iconst(types::I8, 0);
        let new_buf = self
            .call_runtime(RuntimeSym::KolvCowAlloc, &[new_cap, esz, eal, kind])?
            .ok_or_else(|| CodegenError::Lower("kolv_cow_alloc missing return".to_owned()))?;
        self.builder
            .ins()
            .store(MemFlagsData::new(), len, new_buf, 8);

        let total_bytes = self.builder.ins().imul_imm_s(len, elem_size);
        let src_data = self.builder.ins().iadd_imm_s(buf, data_off);
        let dst_data = self.builder.ins().iadd_imm_s(new_buf, data_off);
        emit_dynamic_byte_copy(self.builder, self.ptr_ty, src_data, dst_data, total_bytes);

        let esz2 = self.builder.ins().iconst(self.ptr_ty, elem_size);
        let eal2 = self.builder.ins().iconst(self.ptr_ty, elem_align);
        self.call_runtime(RuntimeSym::KolvCowFree, &[buf, esz2, eal2])?;
        if let Some(&ss) = self.loaded_from_slot.get(&buf_vid) {
            self.builder.ins().stack_store(self.ptr_ty, new_buf, ss, 0);
        }
        self.values.insert(buf_vid, new_buf);
        self.builder
            .ins()
            .jump(write_bb, &[BlockArg::Value(new_buf)]);

        self.builder.switch_to_block(write_bb);
        buf = self.builder.block_params(write_bb)[0];
        let data = self.builder.ins().iadd_imm_s(buf, data_off);
        let byte_off = self.builder.ins().imul_imm_s(len, elem_size);
        let slot_addr = self.builder.ins().iadd(data, byte_off);
        if let Some(sname) = ty_head_name(&elem_ty)
            && let Some(c) = self.layouts.repr_c_layout(sname).cloned()
        {
            emit_byte_copy(self.builder, elem, slot_addr, c.size);
        } else {
            emit_scalar_store_at(self.builder, self.ptr_ty, &elem_ty, elem, slot_addr, 0);
        }
        let next_len = self.builder.ins().iadd_imm_s(len, 1);
        self.builder
            .ins()
            .store(MemFlagsData::new(), next_len, buf, 8);
        Ok(self.builder.ins().iconst(self.ptr_ty, 0))
    }

    fn lower_make_closure(
        &mut self,
        fn_name: &str,
        is_esc: bool,
        captures: &[ValueId],
        res_id: Option<ValueId>,
    ) -> Result<Value, CodegenError> {
        let fid = *self
            .local_fns
            .get(fn_name)
            .ok_or_else(|| CodegenError::MissingSymbol(fn_name.to_owned()))?;
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        let fn_addr = self.builder.ins().func_addr(self.ptr_ty, fref);

        let cell_bytes = 24 + captures.len() * 8;
        let ptr = if is_esc {
            let sz = self
                .builder
                .ins()
                .iconst(self.ptr_ty, i64::try_from(cell_bytes).unwrap_or(24));
            let al = self.builder.ins().iconst(self.ptr_ty, 8);
            let cell = self
                .call_runtime(RuntimeSym::KolvAlloc, &[sz, al])?
                .ok_or_else(|| CodegenError::Lower("kolv_alloc missing return".to_owned()))?;
            let hdr = self.builder.ins().iconst(self.ptr_ty, 1);
            self.builder.ins().store(MemFlagsData::new(), hdr, cell, 0);
            let cap_tys = self
                .mir
                .functions
                .iter()
                .find(|f| f.name == fn_name)
                .map(|f| f.closure_capture_tys.clone())
                .unwrap_or_default();
            let drop_fid = get_or_declare_closure_drop_helper(
                self.module,
                self.drop_state,
                self.call_conv,
                self.ptr_ty,
                fn_name,
                cap_tys,
            )?;
            let drop_ref = self
                .module
                .declare_func_in_func(drop_fid, self.builder.func);
            let drop_addr = self.builder.ins().func_addr(self.ptr_ty, drop_ref);
            self.builder
                .ins()
                .store(MemFlagsData::new(), drop_addr, cell, 16);
            cell
        } else {
            let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                u32::try_from(cell_bytes).unwrap_or(24),
                3,
            ));
            let cell = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
            let hdr = self.builder.ins().iconst(self.ptr_ty, IMMORTAL_HEADER_BITS);
            self.builder.ins().store(MemFlagsData::new(), hdr, cell, 0);
            let zero = self.builder.ins().iconst(self.ptr_ty, 0);
            self.builder
                .ins()
                .store(MemFlagsData::new(), zero, cell, 16);
            cell
        };
        self.builder
            .ins()
            .store(MemFlagsData::new(), fn_addr, ptr, 8);
        for (i, &cv_id) in captures.iter().enumerate() {
            let cv = self.val(cv_id)?;
            let word = self.coerce(cv, self.ptr_ty);
            let off = 24 + i32::try_from(i).unwrap_or(0) * 8;
            self.builder
                .ins()
                .store(MemFlagsData::new(), word, ptr, off);
        }
        if captures.is_empty()
            && let Some(rid) = res_id
        {
            self.direct_make_closures.insert(rid, fn_name.to_owned());
        }
        Ok(ptr)
    }

    fn lower_closure_env_load(
        &mut self,
        env_id: ValueId,
        index: u32,
        by_ref: bool,
        ty: &Ty,
    ) -> Result<Value, CodegenError> {
        let env = self.val(env_id)?;
        let off = 24 + i32::try_from(index).unwrap_or(0) * 8;
        let load_ty = clif_type_for_ty(ty, self.ptr_ty);
        if by_ref {
            let slot_ptr = self
                .builder
                .ins()
                .load(self.ptr_ty, MemFlagsData::new(), env, off);
            let raw = self
                .builder
                .ins()
                .load(self.ptr_ty, MemFlagsData::new(), slot_ptr, 0);
            Ok(self.coerce(raw, load_ty))
        } else {
            let raw = self
                .builder
                .ins()
                .load(self.ptr_ty, MemFlagsData::new(), env, off);
            Ok(self.coerce(raw, load_ty))
        }
    }

    fn lower_closure_env_store(
        &mut self,
        env_id: ValueId,
        index: u32,
        val_id: ValueId,
    ) -> Result<(), CodegenError> {
        let env = self.val(env_id)?;
        let val = self.val(val_id)?;
        let off = 24 + i32::try_from(index).unwrap_or(0) * 8;
        let slot_ptr = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), env, off);
        let word = self.coerce(val, self.ptr_ty);
        self.builder
            .ins()
            .store(MemFlagsData::new(), word, slot_ptr, 0);
        Ok(())
    }

    fn lower_call_closure(
        &mut self,
        callee_id: ValueId,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<Value>, CodegenError> {
        let cell = self.val(callee_id)?;
        let fn_ptr = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), cell, 8);
        let mut sig = Signature::new(self.call_conv);
        let mut call_args = Vec::with_capacity(args.len() + 1);
        for (_, vid) in args {
            let pty = self.mir_fn.value_ty(*vid);
            let abity = clif_type_for_ty(pty, self.ptr_ty);
            sig.params.push(AbiParam::new(abity));
            let v = self.val(*vid)?;
            call_args.push(self.coerce(v, abity));
        }
        sig.params.push(AbiParam::new(self.ptr_ty));
        call_args.push(cell);
        if *ret_ty != Ty::Unit {
            sig.returns
                .push(AbiParam::new(clif_type_for_ty(ret_ty, self.ptr_ty)));
        }
        let sig_ref = self.builder.func.import_signature(sig);
        let inst = self
            .builder
            .ins()
            .call_indirect(sig_ref, fn_ptr, &call_args);
        Ok(self.builder.inst_results(inst).first().copied())
    }

    fn lower_make_dyn_object(
        &mut self,
        concrete_ty: &str,
        trait_name: &str,
        value_id: ValueId,
    ) -> Result<Value, CodegenError> {
        let val = self.val(value_id)?;
        let data_ptr = if let Some(c) = self.layouts.repr_c_layout(concrete_ty).cloned() {
            let sz = self
                .builder
                .ins()
                .iconst(self.ptr_ty, i64::from(c.size.max(1)));
            let al = self
                .builder
                .ins()
                .iconst(self.ptr_ty, i64::from(c.align.max(1)));
            let buf = self
                .call_runtime(RuntimeSym::KolvAlloc, &[sz, al])?
                .ok_or_else(|| CodegenError::Lower("kolv_alloc missing return".to_owned()))?;
            emit_byte_copy(self.builder, val, buf, c.size);
            buf
        } else {
            self.coerce(val, self.ptr_ty)
        };
        let sz24 = self.builder.ins().iconst(self.ptr_ty, 24);
        let al8 = self.builder.ins().iconst(self.ptr_ty, 8);
        let fat = self
            .call_runtime(RuntimeSym::KolvAlloc, &[sz24, al8])?
            .ok_or_else(|| CodegenError::Lower("kolv_alloc missing return".to_owned()))?;
        let hdr = self.builder.ins().iconst(self.ptr_ty, 1);
        self.builder.ins().store(MemFlagsData::new(), hdr, fat, 0);
        self.builder
            .ins()
            .store(MemFlagsData::new(), data_ptr, fat, 8);
        let vtable_ptr = if let Some(&did) = self
            .vtable_ids
            .get(&(concrete_ty.to_owned(), trait_name.to_owned()))
        {
            let gv = self.module.declare_data_in_func(did, self.builder.func);
            self.builder.ins().symbol_value(self.ptr_ty, gv)
        } else {
            self.builder.ins().iconst(self.ptr_ty, 0)
        };
        self.builder
            .ins()
            .store(MemFlagsData::new(), vtable_ptr, fat, 16);
        Ok(fat)
    }

    fn lower_call_dyn(
        &mut self,
        trait_name: &str,
        method: &str,
        receiver: ValueId,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<Value>, CodegenError> {
        let fat = self.val(receiver)?;
        let data_ptr = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), fat, 8);
        let vtable = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), fat, 16);

        let method_idx = self
            .mir
            .traits
            .get(trait_name)
            .and_then(|ms| ms.iter().position(|m| m == method))
            .or_else(|| {
                self.mir
                    .vtables
                    .iter()
                    .find(|v| v.trait_name == trait_name)
                    .and_then(|v| v.methods.iter().position(|m| m == method))
            })
            .unwrap_or(0);
        let slot_off = 24 + i32::try_from(method_idx).unwrap_or(0) * 8;
        let fn_ptr = self
            .builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), vtable, slot_off);

        let mut sig = Signature::new(self.call_conv);
        sig.params.push(AbiParam::new(self.ptr_ty));
        let mut call_args = vec![data_ptr];
        for (_, aid) in args {
            let pty = self.mir_fn.value_ty(*aid);
            let abity = clif_type_for_ty(pty, self.ptr_ty);
            sig.params.push(AbiParam::new(abity));
            let v = self.val(*aid)?;
            call_args.push(self.coerce(v, abity));
        }
        if *ret_ty != Ty::Unit {
            sig.returns
                .push(AbiParam::new(clif_type_for_ty(ret_ty, self.ptr_ty)));
        }
        let sig_ref = self.builder.func.import_signature(sig);
        let inst = self
            .builder
            .ins()
            .call_indirect(sig_ref, fn_ptr, &call_args);
        Ok(self.builder.inst_results(inst).first().copied())
    }

    fn lower_term(&mut self, term: &Terminator) -> Result<(), CodegenError> {
        match term {
            Terminator::Return(Some(vid)) if !is_void_return(self.mir_fn) => {
                let rv = self.val(*vid)?;
                let coerced = if self.mir_fn.export_symbol.is_some() {
                    coerce_to_ffi(self.builder, rv, &self.mir_fn.ret_ty, self.ptr_ty)
                } else {
                    let ret_ty = clif_type_for_ty(&self.mir_fn.ret_ty, self.ptr_ty);
                    self.coerce(rv, ret_ty)
                };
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

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
    if matches!(fty, Ty::DynTrait(_)) {
        let fid = get_or_declare_dyn_drop_helper(module, drop_state, call_conv, ptr_ty)?;
        let fref = module.declare_func_in_func(fid, builder.func);
        builder.ins().call(fref, &[child]);
        return Ok(());
    }
    if matches!(fty, Ty::Fn { is_esc: true, .. }) {
        let is_null = builder.ins().icmp_imm_s(IntCC::Equal, child, 0);
        let chk_bb = builder.create_block();
        let call_bb = builder.create_block();
        let done_bb = builder.create_block();
        builder.ins().brif(is_null, done_bb, &[], chk_bb, &[]);

        builder.switch_to_block(chk_bb);
        let dfn = builder.ins().load(ptr_ty, MemFlagsData::new(), child, 16);
        let fn_null = builder.ins().icmp_imm_s(IntCC::Equal, dfn, 0);
        builder.ins().brif(fn_null, done_bb, &[], call_bb, &[]);

        builder.switch_to_block(call_bb);
        let mut sig = Signature::new(call_conv);
        sig.params.push(AbiParam::new(ptr_ty));
        let sref = builder.func.import_signature(sig);
        builder.ins().call_indirect(sref, dfn, &[child]);
        builder.ins().jump(done_bb, &[]);

        builder.switch_to_block(done_bb);
        return Ok(());
    }
    if let Some(child_name) = ty_head_name(fty)
        && (layouts.is_struct_ty(fty) || mir.enums.contains_key(child_name))
        && !layouts.is_repr_c(child_name)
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
        let (elem_ty_opt, esz_val, eal_val) = cow_elem_layout_info(fty, layouts);
        let cond = builder.ins().icmp_imm_s(IntCC::NotEqual, drop_now, 0);
        let free_bb = builder.create_block();
        let cont_bb = builder.create_block();
        builder.ins().brif(cond, free_bb, &[], cont_bb, &[]);
        builder.switch_to_block(free_bb);
        if let Some(elem_ty) = elem_ty_opt
            && field_needs_drop(&elem_ty, mir)
        {
            emit_clif_cow_elems_drop(
                module,
                mir,
                layouts,
                &elem_ty,
                child,
                esz_val,
                eal_val,
                runtime_syms,
                drop_state,
                builder,
                call_conv,
                ptr_ty,
            )?;
        }
        let cow_fid = declare_runtime_sym(
            module,
            runtime_syms,
            RuntimeSym::KolvCowFree,
            call_conv,
            ptr_ty,
        )?;
        let cow_fref = module.declare_func_in_func(cow_fid, builder.func);
        let esz = builder.ins().iconst(ptr_ty, esz_val);
        let eal = builder.ins().iconst(ptr_ty, eal_val);
        builder.ins().call(cow_fref, &[child, esz, eal]);
        builder.ins().jump(cont_bb, &[]);
        builder.switch_to_block(cont_bb);
    } else if let Some(child_name) = ty_head_name(fty)
        && (layouts.is_struct_ty(fty) || mir.enums.contains_key(child_name))
        && !layouts.is_repr_c(child_name)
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

fn sanitize_sym_fragment(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn vtable_symbol_name(concrete: &str, trait_name: &str) -> String {
    format!(
        "__kolv_vtable_{}_{}",
        sanitize_sym_fragment(concrete),
        sanitize_sym_fragment(trait_name)
    )
}

fn cow_elem_layout_info(ty: &Ty, layouts: &ModuleLayouts) -> (Option<Ty>, i64, i64) {
    match ty {
        Ty::Str => (Some(Ty::U8), 1, 1),
        Ty::Named { name, args } if matches!(name.as_str(), "Vec" | "Slice") => {
            let elem = args.first().cloned().unwrap_or(Ty::Int);
            let (sz, al) = layouts.elem_layout(&elem);
            (Some(elem), sz, al)
        }
        _ => (None, 8, 8),
    }
}

fn coerce_to_ffi(builder: &mut FunctionBuilder<'_>, val: Value, ty: &Ty, ptr_ty: Type) -> Value {
    let target = clif_ffi_type_for_ty(ty, ptr_ty);
    let actual = builder.func.dfg.value_type(val);
    if actual == target {
        return val;
    }
    if actual == ptr_ty && matches!(target, types::I8 | types::I16 | types::I32) {
        return builder.ins().ireduce(target, val);
    }
    coerce_val(builder, val, target)
}

fn coerce_from_ffi(builder: &mut FunctionBuilder<'_>, val: Value, ty: &Ty, ptr_ty: Type) -> Value {
    let actual = builder.func.dfg.value_type(val);
    if actual == ptr_ty || actual == types::F32 || actual == types::F64 {
        return val;
    }
    match ty {
        Ty::I8 | Ty::I16 | Ty::I32 => builder.ins().sextend(ptr_ty, val),
        _ => builder.ins().uextend(ptr_ty, val),
    }
}

fn find_c_field<'a>(fields: &'a [CFieldLayout], field: &str) -> &'a CFieldLayout {
    fields
        .iter()
        .find(|f| f.name == field)
        .or_else(|| {
            field
                .strip_prefix('_')
                .and_then(|s| s.parse::<usize>().ok())
                .and_then(|idx| fields.get(idx))
        })
        .unwrap_or(&fields[0])
}

fn emit_zero_bytes(builder: &mut FunctionBuilder<'_>, ptr_ty: Type, base: Value, size: u32) {
    let mut off = 0u32;
    let z64 = builder.ins().iconst(ptr_ty, 0);
    while off + 8 <= size {
        builder.ins().store(
            MemFlagsData::new(),
            z64,
            base,
            i32::try_from(off).unwrap_or(0),
        );
        off += 8;
    }
    while off < size {
        builder.ins().istore8(
            MemFlagsData::new(),
            z64,
            base,
            i32::try_from(off).unwrap_or(0),
        );
        off += 1;
    }
}

fn emit_byte_copy(builder: &mut FunctionBuilder<'_>, src: Value, dst: Value, size: u32) {
    let mut off = 0u32;
    while off + 8 <= size {
        let ioff = i32::try_from(off).unwrap_or(0);
        let w = builder
            .ins()
            .load(types::I64, MemFlagsData::new(), src, ioff);
        builder.ins().store(MemFlagsData::new(), w, dst, ioff);
        off += 8;
    }
    while off + 4 <= size {
        let ioff = i32::try_from(off).unwrap_or(0);
        let w = builder
            .ins()
            .load(types::I32, MemFlagsData::new(), src, ioff);
        builder.ins().store(MemFlagsData::new(), w, dst, ioff);
        off += 4;
    }
    while off < size {
        let ioff = i32::try_from(off).unwrap_or(0);
        let b = builder
            .ins()
            .uload8(types::I64, MemFlagsData::new(), src, ioff);
        builder.ins().istore8(MemFlagsData::new(), b, dst, ioff);
        off += 1;
    }
}

fn emit_dynamic_byte_copy(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: Type,
    src: Value,
    dst: Value,
    bytes: Value,
) {
    let head_bb = builder.create_block();
    let body_bb = builder.create_block();
    let exit_bb = builder.create_block();
    builder.append_block_param(head_bb, ptr_ty);
    let zero = builder.ins().iconst(ptr_ty, 0);
    builder.ins().jump(head_bb, &[BlockArg::Value(zero)]);

    builder.switch_to_block(head_bb);
    let i = builder.block_params(head_bb)[0];
    let cond = builder.ins().icmp(IntCC::UnsignedLessThan, i, bytes);
    builder.ins().brif(cond, body_bb, &[], exit_bb, &[]);

    builder.switch_to_block(body_bb);
    let sp = builder.ins().iadd(src, i);
    let dp = builder.ins().iadd(dst, i);
    let b = builder.ins().uload8(ptr_ty, MemFlagsData::new(), sp, 0);
    builder.ins().istore8(MemFlagsData::new(), b, dp, 0);
    let next_i = builder.ins().iadd_imm_s(i, 1);
    builder.ins().jump(head_bb, &[BlockArg::Value(next_i)]);

    builder.switch_to_block(exit_bb);
}

fn emit_c_field_load(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: Type,
    layouts: &ModuleLayouts,
    base: Value,
    fl: &CFieldLayout,
) -> Value {
    let off = i32::try_from(fl.offset).unwrap_or(0);
    match &fl.ty {
        Ty::F32 => builder
            .ins()
            .load(types::F32, MemFlagsData::new(), base, off),
        Ty::F64 => builder
            .ins()
            .load(types::F64, MemFlagsData::new(), base, off),
        Ty::I8 => builder.ins().sload8(ptr_ty, MemFlagsData::new(), base, off),
        Ty::U8 | Ty::Bool => builder.ins().uload8(ptr_ty, MemFlagsData::new(), base, off),
        Ty::I16 => builder
            .ins()
            .sload16(ptr_ty, MemFlagsData::new(), base, off),
        Ty::U16 => builder
            .ins()
            .uload16(ptr_ty, MemFlagsData::new(), base, off),
        Ty::I32 => builder.ins().sload32(MemFlagsData::new(), base, off),
        Ty::U32 => builder.ins().uload32(MemFlagsData::new(), base, off),
        Ty::Named { name, .. } if layouts.is_repr_c(name) => {
            builder.ins().iadd_imm_s(base, i64::from(off))
        }
        _ => builder.ins().load(ptr_ty, MemFlagsData::new(), base, off),
    }
}

fn emit_scalar_store_at(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: Type,
    ty: &Ty,
    val: Value,
    base: Value,
    off: i32,
) {
    match ty {
        Ty::F32 => {
            let v = coerce_val(builder, val, types::F32);
            builder.ins().store(MemFlagsData::new(), v, base, off);
        }
        Ty::F64 => {
            let v = coerce_val(builder, val, types::F64);
            builder.ins().store(MemFlagsData::new(), v, base, off);
        }
        Ty::Bool | Ty::U8 | Ty::I8 => {
            builder.ins().istore8(MemFlagsData::new(), val, base, off);
        }
        Ty::U16 | Ty::I16 => {
            builder.ins().istore16(MemFlagsData::new(), val, base, off);
        }
        Ty::U32 | Ty::I32 => {
            builder.ins().istore32(MemFlagsData::new(), val, base, off);
        }
        _ => {
            let v = coerce_val(builder, val, ptr_ty);
            builder.ins().store(MemFlagsData::new(), v, base, off);
        }
    }
}

fn emit_c_field_store(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: Type,
    layouts: &ModuleLayouts,
    base: Value,
    fl: &CFieldLayout,
    val: Value,
) {
    let off = i32::try_from(fl.offset).unwrap_or(0);
    if let Some(sname) = ty_head_name(&fl.ty)
        && let Some(sub) = layouts.repr_c_layout(sname)
    {
        let dst = builder.ins().iadd_imm_s(base, i64::from(off));
        emit_byte_copy(builder, val, dst, sub.size);
        return;
    }
    emit_scalar_store_at(builder, ptr_ty, &fl.ty, val, base, off);
}

fn get_or_declare_pod_drop_helper<M: Module>(
    module: &mut M,
    drop_state: &mut DropHelpersState,
    call_conv: CallConv,
    ptr_ty: Type,
    pod_name: &str,
    size: u32,
    align: u32,
) -> Result<FuncId, CodegenError> {
    if let Some(&(fid, _, _)) = drop_state.pod_drop_fns.get(pod_name) {
        return Ok(fid);
    }
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(ptr_ty));
    let sym = format!("__kolv_drop_pod_{}", sanitize_sym_fragment(pod_name));
    let fid = module.declare_function(&sym, Linkage::Local, &sig)?;
    drop_state
        .pod_drop_fns
        .insert(pod_name.to_owned(), (fid, size, align));
    drop_state.pending_pod_drops.push(pod_name.to_owned());
    Ok(fid)
}

#[allow(clippy::too_many_arguments)]
fn define_clif_pod_drop_helper<M: Module>(
    module: &mut M,
    size: u32,
    align: u32,
    runtime_syms: &mut FxHashMap<RuntimeSym, FuncId>,
    ctx: &mut Context,
    fn_ctx: &mut FunctionBuilderContext,
    call_conv: CallConv,
    ptr_ty: Type,
    frontend_config: TargetFrontendConfig,
) -> Result<(), CodegenError> {
    ctx.func.signature = Signature::new(call_conv);
    ctx.func.signature.params.push(AbiParam::new(ptr_ty));
    let mut builder = FunctionBuilder::new(&mut ctx.func, fn_ctx);
    let entry_bb = builder.create_block();
    let free_bb = builder.create_block();
    let done_bb = builder.create_block();
    builder.append_block_params_for_function_params(entry_bb);
    builder.switch_to_block(entry_bb);
    let p = builder.block_params(entry_bb)[0];
    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, p, 0);
    builder.ins().brif(is_null, done_bb, &[], free_bb, &[]);

    builder.switch_to_block(free_bb);
    let free_fid = declare_runtime_sym(
        module,
        runtime_syms,
        RuntimeSym::KolvFree,
        call_conv,
        ptr_ty,
    )?;
    let free_ref = module.declare_func_in_func(free_fid, builder.func);
    let sz = builder.ins().iconst(ptr_ty, i64::from(size.max(1)));
    let al = builder.ins().iconst(ptr_ty, i64::from(align.max(1)));
    builder.ins().call(free_ref, &[p, sz, al]);
    builder.ins().jump(done_bb, &[]);

    builder.switch_to_block(done_bb);
    builder.ins().return_(&[]);
    builder.seal_all_blocks();
    builder.finalize(frontend_config);
    Ok(())
}

fn get_or_declare_closure_drop_helper<M: Module>(
    module: &mut M,
    drop_state: &mut DropHelpersState,
    call_conv: CallConv,
    ptr_ty: Type,
    fn_name: &str,
    capture_tys: Vec<Ty>,
) -> Result<FuncId, CodegenError> {
    if let Some(&(fid, _)) = drop_state.closure_drop_fns.get(fn_name) {
        return Ok(fid);
    }
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(ptr_ty));
    let sym = format!("__kolv_drop_closure_{}", sanitize_sym_fragment(fn_name));
    let fid = module.declare_function(&sym, Linkage::Local, &sig)?;
    drop_state
        .closure_drop_fns
        .insert(fn_name.to_owned(), (fid, capture_tys));
    drop_state.pending_closure_drops.push(fn_name.to_owned());
    Ok(fid)
}

#[allow(clippy::too_many_arguments)]
fn define_clif_closure_drop_helper<M: Module>(
    module: &mut M,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    capture_tys: &[Ty],
    runtime_syms: &mut FxHashMap<RuntimeSym, FuncId>,
    drop_state: &mut DropHelpersState,
    ctx: &mut Context,
    fn_ctx: &mut FunctionBuilderContext,
    call_conv: CallConv,
    ptr_ty: Type,
    frontend_config: TargetFrontendConfig,
) -> Result<(), CodegenError> {
    ctx.func.signature = Signature::new(call_conv);
    ctx.func.signature.params.push(AbiParam::new(ptr_ty));
    let mut builder = FunctionBuilder::new(&mut ctx.func, fn_ctx);
    let entry_bb = builder.create_block();
    let check_rc_bb = builder.create_block();
    let drop_body_bb = builder.create_block();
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
    let dec_ref = module.declare_func_in_func(dec_fid, builder.func);
    let dec_call = builder.ins().call(dec_ref, &[p]);
    let drop_now = builder.inst_results(dec_call)[0];
    let cond = builder.ins().icmp_imm_s(IntCC::NotEqual, drop_now, 0);
    builder.ins().brif(cond, drop_body_bb, &[], done_bb, &[]);

    builder.switch_to_block(drop_body_bb);
    for (idx, cty) in capture_tys.iter().enumerate() {
        if field_needs_drop(cty, mir) {
            let off = 24 + i32::try_from(idx).unwrap_or(0) * 8;
            let child = builder.ins().load(ptr_ty, MemFlagsData::new(), p, off);
            emit_clif_field_drop(
                module,
                mir,
                layouts,
                cty,
                child,
                runtime_syms,
                drop_state,
                &mut builder,
                call_conv,
                ptr_ty,
            )?;
        }
    }
    let free_fid = declare_runtime_sym(
        module,
        runtime_syms,
        RuntimeSym::KolvFree,
        call_conv,
        ptr_ty,
    )?;
    let free_ref = module.declare_func_in_func(free_fid, builder.func);
    let bytes = 24 + capture_tys.len() * 8;
    let sz = builder
        .ins()
        .iconst(ptr_ty, i64::try_from(bytes).unwrap_or(24));
    let al = builder.ins().iconst(ptr_ty, 8);
    builder.ins().call(free_ref, &[p, sz, al]);
    builder.ins().jump(done_bb, &[]);

    builder.switch_to_block(done_bb);
    builder.ins().return_(&[]);
    builder.seal_all_blocks();
    builder.finalize(frontend_config);
    Ok(())
}

fn get_or_declare_dyn_drop_helper<M: Module>(
    module: &mut M,
    drop_state: &mut DropHelpersState,
    call_conv: CallConv,
    ptr_ty: Type,
) -> Result<FuncId, CodegenError> {
    if let Some(fid) = drop_state.dyn_drop_fn {
        return Ok(fid);
    }
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(ptr_ty));
    let fid = module.declare_function("__kolv_drop_dyn", Linkage::Local, &sig)?;
    drop_state.dyn_drop_fn = Some(fid);
    Ok(fid)
}

fn define_clif_dyn_drop_helper<M: Module>(
    module: &mut M,
    runtime_syms: &mut FxHashMap<RuntimeSym, FuncId>,
    ctx: &mut Context,
    fn_ctx: &mut FunctionBuilderContext,
    call_conv: CallConv,
    ptr_ty: Type,
    frontend_config: TargetFrontendConfig,
) -> Result<(), CodegenError> {
    ctx.func.signature = Signature::new(call_conv);
    ctx.func.signature.params.push(AbiParam::new(ptr_ty));
    let mut builder = FunctionBuilder::new(&mut ctx.func, fn_ctx);
    let entry_bb = builder.create_block();
    let rc_bb = builder.create_block();
    let body_bb = builder.create_block();
    let call_drop_bb = builder.create_block();
    let free_bb = builder.create_block();
    let done_bb = builder.create_block();

    builder.append_block_params_for_function_params(entry_bb);
    builder.switch_to_block(entry_bb);
    let fat = builder.block_params(entry_bb)[0];
    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, fat, 0);
    builder.ins().brif(is_null, done_bb, &[], rc_bb, &[]);

    builder.switch_to_block(rc_bb);
    let dec_fid = declare_runtime_sym(
        module,
        runtime_syms,
        RuntimeSym::KolvRcDecLocal,
        call_conv,
        ptr_ty,
    )?;
    let dec_ref = module.declare_func_in_func(dec_fid, builder.func);
    let dec_call = builder.ins().call(dec_ref, &[fat]);
    let drop_now = builder.inst_results(dec_call)[0];
    let cond = builder.ins().icmp_imm_s(IntCC::NotEqual, drop_now, 0);
    builder.ins().brif(cond, body_bb, &[], done_bb, &[]);

    builder.switch_to_block(body_bb);
    let data_ptr = builder.ins().load(ptr_ty, MemFlagsData::new(), fat, 8);
    let vtable = builder.ins().load(ptr_ty, MemFlagsData::new(), fat, 16);
    let has_vt = builder.ins().icmp_imm_s(IntCC::NotEqual, vtable, 0);
    let load_drop_bb = builder.create_block();
    builder.ins().brif(has_vt, load_drop_bb, &[], free_bb, &[]);

    builder.switch_to_block(load_drop_bb);
    let drop_fn = builder.ins().load(ptr_ty, MemFlagsData::new(), vtable, 0);
    let has_drop = builder.ins().icmp_imm_s(IntCC::NotEqual, drop_fn, 0);
    builder
        .ins()
        .brif(has_drop, call_drop_bb, &[], free_bb, &[]);

    builder.switch_to_block(call_drop_bb);
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(ptr_ty));
    let sref = builder.func.import_signature(sig);
    builder.ins().call_indirect(sref, drop_fn, &[data_ptr]);
    builder.ins().jump(free_bb, &[]);

    builder.switch_to_block(free_bb);
    let free_fid = declare_runtime_sym(
        module,
        runtime_syms,
        RuntimeSym::KolvFree,
        call_conv,
        ptr_ty,
    )?;
    let free_ref = module.declare_func_in_func(free_fid, builder.func);
    let sz24 = builder.ins().iconst(ptr_ty, 24);
    let al8 = builder.ins().iconst(ptr_ty, 8);
    builder.ins().call(free_ref, &[fat, sz24, al8]);
    builder.ins().jump(done_bb, &[]);

    builder.switch_to_block(done_bb);
    builder.ins().return_(&[]);
    builder.seal_all_blocks();
    builder.finalize(frontend_config);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_clif_cow_elems_drop<M: Module>(
    module: &mut M,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    elem_ty: &Ty,
    buf: Value,
    elem_size: i64,
    elem_align: i64,
    runtime_syms: &mut FxHashMap<RuntimeSym, FuncId>,
    drop_state: &mut DropHelpersState,
    builder: &mut FunctionBuilder<'_>,
    call_conv: CallConv,
    ptr_ty: Type,
) -> Result<(), CodegenError> {
    let hdr = builder.ins().load(ptr_ty, MemFlagsData::new(), buf, 0);
    let sh = builder.ins().ushr_imm_u(hdr, 56);
    let flag = builder.ins().band_imm_s(sh, 1);
    let not_fgn = builder.ins().icmp_imm_s(IntCC::Equal, flag, 0);
    let loop_init_bb = builder.create_block();
    let head_bb = builder.create_block();
    let body_bb = builder.create_block();
    let done_bb = builder.create_block();
    builder.append_block_param(head_bb, ptr_ty);
    builder.ins().brif(not_fgn, loop_init_bb, &[], done_bb, &[]);

    builder.switch_to_block(loop_init_bb);
    let len = builder.ins().load(ptr_ty, MemFlagsData::new(), buf, 8);
    let data_off = (24 + elem_align - 1) & !(elem_align - 1);
    let data_ptr = builder.ins().iadd_imm_s(buf, data_off);
    let zero = builder.ins().iconst(ptr_ty, 0);
    builder.ins().jump(head_bb, &[BlockArg::Value(zero)]);

    builder.switch_to_block(head_bb);
    let i = builder.block_params(head_bb)[0];
    let cond = builder.ins().icmp(IntCC::UnsignedLessThan, i, len);
    builder.ins().brif(cond, body_bb, &[], done_bb, &[]);

    builder.switch_to_block(body_bb);
    let off = builder.ins().imul_imm_s(i, elem_size);
    let slot = builder.ins().iadd(data_ptr, off);
    let elem = builder.ins().load(ptr_ty, MemFlagsData::new(), slot, 0);
    emit_clif_field_drop(
        module,
        mir,
        layouts,
        elem_ty,
        elem,
        runtime_syms,
        drop_state,
        builder,
        call_conv,
        ptr_ty,
    )?;
    let next_i = builder.ins().iadd_imm_s(i, 1);
    builder.ins().jump(head_bb, &[BlockArg::Value(next_i)]);

    builder.switch_to_block(done_bb);
    Ok(())
}

fn get_or_declare_c_thunk<M: Module>(
    module: &mut M,
    drop_state: &mut DropHelpersState,
    closure_fn: &str,
    params: &[Ty],
    ret: &Ty,
    call_conv: CallConv,
    ptr_ty: Type,
) -> Result<FuncId, CodegenError> {
    if let Some(&fid) = drop_state.c_thunk_ids.get(closure_fn) {
        return Ok(fid);
    }
    let mut sig = Signature::new(call_conv);
    for pty in params {
        sig.params
            .push(AbiParam::new(clif_ffi_type_for_ty(pty, ptr_ty)));
    }
    if *ret != Ty::Unit {
        sig.returns
            .push(AbiParam::new(clif_ffi_type_for_ty(ret, ptr_ty)));
    }
    let sym = format!("__kolv_c_cb_{}", sanitize_sym_fragment(closure_fn));
    let fid = module.declare_function(&sym, Linkage::Local, &sig)?;
    drop_state.c_thunk_ids.insert(closure_fn.to_owned(), fid);
    drop_state.pending_c_thunks.push(PendingCThunk {
        clif_fid: fid,
        closure_fn: closure_fn.to_owned(),
        params: params.to_vec(),
        ret: ret.clone(),
    });
    Ok(fid)
}

#[allow(clippy::too_many_arguments)]
fn define_clif_c_thunk<M: Module>(
    module: &mut M,
    target_fid: FuncId,
    thunk: &PendingCThunk,
    ctx: &mut Context,
    fn_ctx: &mut FunctionBuilderContext,
    call_conv: CallConv,
    ptr_ty: Type,
    frontend_config: TargetFrontendConfig,
) {
    ctx.func.signature = Signature::new(call_conv);
    for pty in &thunk.params {
        ctx.func
            .signature
            .params
            .push(AbiParam::new(clif_ffi_type_for_ty(pty, ptr_ty)));
    }
    if thunk.ret != Ty::Unit {
        ctx.func
            .signature
            .returns
            .push(AbiParam::new(clif_ffi_type_for_ty(&thunk.ret, ptr_ty)));
    }
    let mut builder = FunctionBuilder::new(&mut ctx.func, fn_ctx);
    let entry_bb = builder.create_block();
    builder.append_block_params_for_function_params(entry_bb);
    builder.switch_to_block(entry_bb);

    let mut fwd = Vec::with_capacity(thunk.params.len() + 1);
    for (i, pty) in thunk.params.iter().enumerate() {
        let raw = builder.block_params(entry_bb)[i];
        let ext = coerce_from_ffi(&mut builder, raw, pty, ptr_ty);
        fwd.push(coerce_val(&mut builder, ext, clif_type_for_ty(pty, ptr_ty)));
    }
    fwd.push(builder.ins().iconst(ptr_ty, 0));

    let fref = module.declare_func_in_func(target_fid, builder.func);
    let call = builder.ins().call(fref, &fwd);
    if thunk.ret == Ty::Unit {
        builder.ins().return_(&[]);
    } else {
        let res = builder.inst_results(call)[0];
        let ffi_res = coerce_to_ffi(&mut builder, res, &thunk.ret, ptr_ty);
        builder.ins().return_(&[ffi_res]);
    }
    builder.seal_all_blocks();
    builder.finalize(frontend_config);
}
