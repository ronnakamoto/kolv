//! Core WASM (`wasm32-unknown-unknown`), WIT Component (`wasm32-wasip2`), and Stack Switching emission.

use std::borrow::Cow;

use kolv_hir::{BinaryOp, UnaryOp};
use kolv_mir::{BlockId, InstKind, MirFn, MirModule, Terminator, ValueId};
use kolv_types::Ty;
use rustc_hash::FxHashMap;
use wasm_encoder::{
    BlockType, CodeSection, CustomSection, ExportKind, ExportSection, Function, FunctionSection,
    GlobalSection, GlobalType, Instruction, MemArg, MemArgTarget, MemorySection, MemoryType,
    Module, TypeSection, ValType,
};
use wasmparser::{Validator, WasmFeatures};
use wit_component::{ComponentEncoder, StringEncoding, embed_component_metadata};
use wit_parser::Resolve;

use crate::LlvmCodegenError;
use crate::attributes::{ModuleLayouts, elem_stride_for_ty};
use crate::wit::{generate_wit, is_component_export_fn, to_wit_name};

/// Target format for Kolv WebAssembly code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WasmTarget {
    #[default]
    CoreWasm32,
    WasiP2Component,
}

/// Codegen options controlling Component Model wrapping and WASM Stack Switching metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WasmOptions {
    pub target: WasmTarget,
    pub stack_switching: bool,
}

/// Validated WebAssembly binary, generated `.wit` text, and target metadata.
#[derive(Debug, Clone)]
pub struct WasmArtifact {
    pub wasm_bytes: Vec<u8>,
    pub wit_text: String,
    pub is_component: bool,
    pub stack_switching_enabled: bool,
}

fn memarg(offset: u64, align: u32) -> MemArg {
    MemArg {
        offset,
        align,
        target: MemArgTarget::Memory(0),
        ordering: None,
    }
}

/// Compiles `mir` into validated Core WASM or a WIT Component Model binary with zero scheduler imports.
pub fn emit_wasm_artifact(
    package_name: &str,
    mir: &MirModule,
    opts: WasmOptions,
) -> Result<WasmArtifact, LlvmCodegenError> {
    let wit_text = generate_wit(package_name, mir);
    let mut core_bytes = emit_core_wasm(mir, opts)?;

    Validator::new()
        .validate_all(&core_bytes)
        .map_err(|e| LlvmCodegenError::Wasm(format!("core wasm validation failed: {e}")))?;

    if opts.target == WasmTarget::CoreWasm32 {
        return Ok(WasmArtifact {
            wasm_bytes: core_bytes,
            wit_text,
            is_component: false,
            stack_switching_enabled: opts.stack_switching,
        });
    }

    let mut resolver = Resolve::default();
    let pkg = resolver
        .push_str("kolv.wit", &wit_text)
        .map_err(|e| LlvmCodegenError::Wasm(format!("WIT parse failed: {e}")))?;
    let world_name = to_wit_name(package_name);
    let world = resolver
        .select_world(&[pkg], Some(&world_name))
        .map_err(|e| LlvmCodegenError::Wasm(format!("WIT world selection failed: {e}")))?;

    embed_component_metadata(
        &mut core_bytes,
        &resolver,
        world,
        StringEncoding::UTF8,
        false,
    )
    .map_err(|e| LlvmCodegenError::Wasm(format!("embedding component metadata failed: {e}")))?;

    let mut encoder = ComponentEncoder::default();
    encoder
        .validate(true)
        .module(&core_bytes)
        .map_err(|e| LlvmCodegenError::Wasm(format!("component module setup failed: {e}")))?;
    let comp_bytes = encoder
        .encode()
        .map_err(|e| LlvmCodegenError::Wasm(format!("component encoding failed: {e}")))?;

    Validator::new_with_features(WasmFeatures::all())
        .validate_all(&comp_bytes)
        .map_err(|e| LlvmCodegenError::Wasm(format!("component validation failed: {e}")))?;

    Ok(WasmArtifact {
        wasm_bytes: comp_bytes,
        wit_text,
        is_component: true,
        stack_switching_enabled: opts.stack_switching,
    })
}

fn emit_core_wasm(mir: &MirModule, opts: WasmOptions) -> Result<Vec<u8>, LlvmCodegenError> {
    let (types, funcs, fn_indices) = declare_core_fns(mir);
    let mut memories = MemorySection::new();
    let mut globals = GlobalSection::new();
    let mut exports = ExportSection::new();
    let mut codes = CodeSection::new();

    configure_memory_and_globals(&mut memories, &mut globals);
    configure_exports(&mut exports, mir, &fn_indices, opts.target);

    codes.function(&build_bump_alloc_fn());
    codes.function(&build_cabi_realloc_fn());

    let layouts = ModuleLayouts::from_mir(mir);
    let mut stack_switch_points = Vec::new();
    for f in &mir.functions {
        let lowerer = WasmFnLowerer::new(f, mir, &layouts, &fn_indices);
        let (func_body, had_handlers) = lowerer.lower()?;
        if had_handlers {
            stack_switch_points.push(f.name.as_str());
        }
        codes.function(&func_body);
    }

    let mut module = Module::new();
    module
        .section(&types)
        .section(&funcs)
        .section(&memories)
        .section(&globals)
        .section(&exports)
        .section(&codes);

    if opts.stack_switching {
        let payload = format!(
            "stack-switching=v1;handlers={}",
            stack_switch_points.join(",")
        );
        module.section(&CustomSection {
            name: Cow::Borrowed("kolv.stack_switching"),
            data: Cow::Owned(payload.into_bytes()),
        });
    }

    Ok(module.finish())
}

fn declare_core_fns(mir: &MirModule) -> (TypeSection, FunctionSection, FxHashMap<&str, u32>) {
    let mut types = TypeSection::new();
    let mut funcs = FunctionSection::new();
    types
        .ty()
        .function([ValType::I32, ValType::I32], [ValType::I32]);
    funcs.function(0);
    types.ty().function(
        [ValType::I32, ValType::I32, ValType::I32, ValType::I32],
        [ValType::I32],
    );
    funcs.function(1);

    let mut fn_indices: FxHashMap<&str, u32> = FxHashMap::default();
    for (next_fn_idx, f) in (2u32..).zip(mir.functions.iter()) {
        let p_tys: Vec<ValType> = f.params.iter().map(|p| wasm_val_ty(&p.ty)).collect();
        let r_tys = if f.uses_dps || f.ret_ty == Ty::Unit {
            Vec::new()
        } else {
            vec![wasm_val_ty(&f.ret_ty)]
        };
        types.ty().function(p_tys, r_tys);
        funcs.function(next_fn_idx);
        fn_indices.insert(f.name.as_str(), next_fn_idx);
    }
    (types, funcs, fn_indices)
}

fn configure_memory_and_globals(memories: &mut MemorySection, globals: &mut GlobalSection) {
    memories.memory(MemoryType {
        minimum: 16,
        maximum: None,
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    globals.global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
            shared: false,
        },
        &wasm_encoder::ConstExpr::i32_const(1024),
    );
    globals.global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
            shared: false,
        },
        &wasm_encoder::ConstExpr::i32_const(512),
    );
}

fn configure_exports(
    exports: &mut ExportSection,
    mir: &MirModule,
    fn_indices: &FxHashMap<&str, u32>,
    target: WasmTarget,
) {
    exports.export("memory", ExportKind::Memory, 0);
    exports.export("cabi_realloc", ExportKind::Func, 1);
    for f in &mir.functions {
        if let Some(&fidx) = fn_indices.get(f.name.as_str())
            && !f.name.contains("::")
            && !f.name.contains('.')
        {
            if target == WasmTarget::WasiP2Component {
                if is_component_export_fn(f) {
                    exports.export(&to_wit_name(&f.name), ExportKind::Func, fidx);
                }
            } else {
                exports.export(&f.name, ExportKind::Func, fidx);
            }
        }
    }
}

fn emit_load_ty(func: &mut Function, ty: &Ty, offset: u64) {
    match ty {
        Ty::F64 => func.instruction(&Instruction::F64Load(memarg(offset, 3))),
        Ty::F32 => func.instruction(&Instruction::F32Load(memarg(offset, 2))),
        _ => func.instruction(&Instruction::I64Load(memarg(offset, 3))),
    };
}

fn emit_store_ty(func: &mut Function, ty: &Ty, offset: u64) {
    match ty {
        Ty::F64 => func.instruction(&Instruction::F64Store(memarg(offset, 3))),
        Ty::F32 => func.instruction(&Instruction::F32Store(memarg(offset, 2))),
        _ => func.instruction(&Instruction::I64Store(memarg(offset, 3))),
    };
}

fn build_bump_alloc_fn() -> Function {
    // params: 0=size:i32, 1=align:i32; locals: 2=ptr:i32, 3=next:i32, 4=mask:i32
    let mut f = Function::new([(3, ValType::I32)]);
    f.instructions()
        .local_get(1)
        .i32_const(1)
        .i32_sub()
        .local_set(4)
        .global_get(0)
        .local_get(4)
        .i32_add()
        .local_get(4)
        .i32_const(-1)
        .i32_xor()
        .i32_and()
        .local_tee(2)
        .local_get(0)
        .i32_add()
        .local_tee(3)
        .memory_size(0)
        .i32_const(16)
        .i32_shl()
        .i32_gt_u()
        .if_(BlockType::Empty)
        .local_get(3)
        .memory_size(0)
        .i32_const(16)
        .i32_shl()
        .i32_sub()
        .i32_const(65535)
        .i32_add()
        .i32_const(16)
        .i32_shr_u()
        .memory_grow(0)
        .drop()
        .end()
        .local_get(3)
        .global_set(0)
        .local_get(2)
        .end();
    f
}

fn build_cabi_realloc_fn() -> Function {
    // params: 0=old_ptr, 1=old_sz, 2=align, 3=new_sz -> call $bump_alloc(new_sz, align)
    let mut f = Function::new([]);
    f.instructions().local_get(3).local_get(2).call(0).end();
    f
}

fn wasm_val_ty(ty: &Ty) -> ValType {
    match ty {
        Ty::F64 => ValType::F64,
        Ty::F32 => ValType::F32,
        _ => ValType::I64,
    }
}

struct WasmFnLowerer<'a> {
    f: &'a MirFn,
    mir: &'a MirModule,
    layouts: &'a ModuleLayouts,
    fn_indices: &'a FxHashMap<&'a str, u32>,
    local_vars: FxHashMap<u32, (u32, ValType)>,
    val_vars: FxHashMap<ValueId, (u32, ValType)>,
    proj_addrs: FxHashMap<ValueId, u32>,
    pc_local: u32,
    tmp_i64: u32,
    tmp_i32: u32,
    had_handlers: bool,
}

impl<'a> WasmFnLowerer<'a> {
    fn new(
        f: &'a MirFn,
        mir: &'a MirModule,
        layouts: &'a ModuleLayouts,
        fn_indices: &'a FxHashMap<&'a str, u32>,
    ) -> Self {
        let mut next_idx = u32::try_from(f.params.len()).unwrap_or(0);
        let mut local_vars = FxHashMap::default();
        for info in &f.locals {
            let vt = wasm_val_ty(&info.ty);
            local_vars.insert(info.slot.0, (next_idx, vt));
            next_idx += 1;
        }
        let mut val_vars = FxHashMap::default();
        for (i, ty) in f.value_types.iter().enumerate() {
            let vt = wasm_val_ty(ty);
            val_vars.insert(ValueId(u32::try_from(i).unwrap_or(0)), (next_idx, vt));
            next_idx += 1;
        }
        let pc_local = next_idx;
        let tmp_i64 = next_idx + 1;
        let tmp_i32 = next_idx + 2;
        Self {
            f,
            mir,
            layouts,
            fn_indices,
            local_vars,
            val_vars,
            proj_addrs: FxHashMap::default(),
            pc_local,
            tmp_i64,
            tmp_i32,
            had_handlers: false,
        }
    }

    fn lower(mut self) -> Result<(Function, bool), LlvmCodegenError> {
        let mut decls = Vec::with_capacity(self.local_vars.len() + self.val_vars.len() + 3);
        for info in &self.f.locals {
            decls.push((1u32, self.local_vars[&info.slot.0].1));
        }
        for i in 0..self.f.value_types.len() {
            decls.push((
                1u32,
                self.val_vars[&ValueId(u32::try_from(i).unwrap_or(0))].1,
            ));
        }
        decls.push((1u32, ValType::I32));
        decls.push((1u32, ValType::I64));
        decls.push((1u32, ValType::I32));

        let mut func = Function::new(decls);
        for (i, p) in self.f.params.iter().enumerate() {
            if let Some(&(slot_var, _)) = self.local_vars.get(&p.slot.0) {
                func.instruction(&Instruction::LocalGet(u32::try_from(i).unwrap_or(0)));
                func.instruction(&Instruction::LocalSet(slot_var));
            }
        }

        let num_blocks = self.f.blocks.len().max(1);
        func.instruction(&Instruction::I32Const(
            i32::try_from(self.f.entry.0).unwrap_or(0),
        ));
        func.instruction(&Instruction::LocalSet(self.pc_local));

        func.instruction(&Instruction::Block(BlockType::Empty));
        func.instruction(&Instruction::Loop(BlockType::Empty));
        for _ in 0..num_blocks {
            func.instruction(&Instruction::Block(BlockType::Empty));
        }
        let targets: Vec<u32> = (0..u32::try_from(num_blocks).unwrap_or(1)).collect();
        func.instruction(&Instruction::LocalGet(self.pc_local));
        func.instruction(&Instruction::BrTable(Cow::Borrowed(&targets), 0));

        for bidx in 0..num_blocks {
            func.instruction(&Instruction::End);
            let dispatch_depth = u32::try_from(num_blocks - 1 - bidx).unwrap_or(0);
            if let Some(bb) = self.f.blocks.get(bidx) {
                for inst in &bb.insts {
                    self.emit_inst(&mut func, inst)?;
                }
                self.emit_term(&mut func, &bb.term, dispatch_depth)?;
            } else {
                func.instruction(&Instruction::Unreachable);
            }
        }

        func.instruction(&Instruction::End); // loop
        func.instruction(&Instruction::Unreachable);
        func.instruction(&Instruction::End); // outer block
        func.instruction(&Instruction::Unreachable);
        func.instruction(&Instruction::End); // fn end
        Ok((func, self.had_handlers))
    }

    fn val_var(&self, id: ValueId) -> Result<(u32, ValType), LlvmCodegenError> {
        self.val_vars
            .get(&id)
            .copied()
            .ok_or_else(|| LlvmCodegenError::Wasm(format!("unknown WASM SSA value {id}")))
    }

    fn emit_get(&self, func: &mut Function, id: ValueId) -> Result<ValType, LlvmCodegenError> {
        let (v, ty) = self.val_var(id)?;
        func.instruction(&Instruction::LocalGet(v));
        Ok(ty)
    }

    fn emit_get_as_i64(&self, func: &mut Function, id: ValueId) -> Result<(), LlvmCodegenError> {
        let ty = self.emit_get(func, id)?;
        if ty == ValType::F64 {
            func.instruction(&Instruction::I64ReinterpretF64);
        } else if ty == ValType::F32 {
            func.instruction(&Instruction::I32ReinterpretF32);
            func.instruction(&Instruction::I64ExtendI32U);
        }
        Ok(())
    }

    fn emit_inst(
        &mut self,
        func: &mut Function,
        inst: &kolv_mir::MirInst,
    ) -> Result<(), LlvmCodegenError> {
        match &inst.kind {
            InstKind::ConstInt(n) => {
                func.instruction(&Instruction::I64Const(*n));
            }
            InstKind::ConstFloat(bits) => {
                if inst.ty == Ty::F32 {
                    func.instruction(&Instruction::F32Const(wasm_encoder::Ieee32::new(
                        *bits as u32,
                    )));
                } else {
                    func.instruction(&Instruction::F64Const(wasm_encoder::Ieee64::new(*bits)));
                }
            }
            InstKind::ConstBool(b) => {
                func.instruction(&Instruction::I64Const(i64::from(*b)));
            }
            InstKind::ConstStr(_) | InstKind::ConstUnit | InstKind::MakeClosure { .. } => {
                func.instruction(&Instruction::I64Const(0));
            }
            InstKind::Copy(v)
            | InstKind::MakeDynObject { value: v, .. }
            | InstKind::ArenaViewEnter { arena: v } => {
                self.emit_get(func, *v)?;
            }
            InstKind::LoadLocal(slot) => {
                let (lv, _) = *self
                    .local_vars
                    .get(&slot.0)
                    .ok_or_else(|| LlvmCodegenError::Wasm(format!("unknown slot {slot:?}")))?;
                func.instruction(&Instruction::LocalGet(lv));
            }
            InstKind::StoreLocal(slot, vid) => {
                let (lv, _) = *self
                    .local_vars
                    .get(&slot.0)
                    .ok_or_else(|| LlvmCodegenError::Wasm(format!("unknown slot {slot:?}")))?;
                self.emit_get(func, *vid)?;
                func.instruction(&Instruction::LocalSet(lv));
                return Ok(());
            }
            InstKind::Unary { op, val } => self.emit_unary(func, *op, *val)?,
            InstKind::Binary { op, lhs, rhs } => self.emit_binary(func, *op, *lhs, *rhs)?,
            InstKind::DestSlot { ty } => self.emit_dest_slot(func, ty),
            InstKind::DestFieldAddr { base, field_offset } => {
                self.emit_get_as_i64(func, *base)?;
                func.instruction(&Instruction::I64Const(16 + i64::from(*field_offset) * 8));
                func.instruction(&Instruction::I64Add);
            }
            InstKind::DestLoad(src) => {
                self.emit_get_as_i64(func, *src)?;
                func.instruction(&Instruction::I32WrapI64);
                emit_load_ty(func, &inst.ty, 0);
            }
            InstKind::DestWrite {
                dest,
                field_offset,
                value,
            } => {
                self.emit_dest_write(func, *dest, *field_offset, *value)?;
                return Ok(());
            }
            other => {
                if !self.emit_mem_and_call(func, other, &inst.ty, inst.result)? {
                    return Ok(());
                }
            }
        }
        if let Some(res) = inst.result {
            let (rv, _) = self.val_var(res)?;
            func.instruction(&Instruction::LocalSet(rv));
        }
        Ok(())
    }

    fn emit_mem_and_call(
        &mut self,
        func: &mut Function,
        kind: &InstKind,
        res_ty: &Ty,
        res_id: Option<ValueId>,
    ) -> Result<bool, LlvmCodegenError> {
        match kind {
            InstKind::FieldProj { base, field, .. } => {
                let off = self
                    .layouts
                    .field_byte_offset(self.f.value_ty(*base), field);
                self.emit_get_as_i64(func, *base)?;
                func.instruction(&Instruction::I32WrapI64);
                emit_load_ty(func, res_ty, u64::try_from(off).unwrap_or(0));
            }
            InstKind::IndexProj { base, index, .. } => {
                self.emit_index_proj(func, *base, *index, res_ty, res_id)?;
            }
            InstKind::AllocStruct { name, fields } => self.emit_alloc_struct(func, name, fields)?,
            InstKind::AllocEnum {
                enum_name,
                variant,
                fields,
            } => self.emit_alloc_enum(func, enum_name, variant, fields)?,
            InstKind::Reset { scrutinee, .. } => {
                self.emit_get(func, *scrutinee)?;
            }
            InstKind::Reuse {
                token,
                enum_name,
                variant,
                fields,
            } => self.emit_reuse(func, *token, enum_name, variant, fields)?,
            InstKind::CallDirect { callee, args } => {
                return self.emit_call_direct(func, callee, args, res_ty);
            }
            InstKind::LexicalHandlerPush { .. } | InstKind::LexicalHandlerPop { .. } => {
                self.had_handlers = true;
                return Ok(false);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn emit_unary(
        &self,
        func: &mut Function,
        op: UnaryOp,
        vid: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        let ty = self.val_var(vid)?.1;
        match op {
            UnaryOp::Neg if ty == ValType::F64 => {
                self.emit_get(func, vid)?;
                func.instruction(&Instruction::F64Neg);
            }
            UnaryOp::Neg if ty == ValType::F32 => {
                self.emit_get(func, vid)?;
                func.instruction(&Instruction::F32Neg);
            }
            UnaryOp::Neg => {
                func.instruction(&Instruction::I64Const(0));
                self.emit_get(func, vid)?;
                func.instruction(&Instruction::I64Sub);
            }
            UnaryOp::Not => {
                self.emit_get(func, vid)?;
                func.instruction(&Instruction::I64Const(1));
                func.instruction(&Instruction::I64Xor);
            }
            UnaryOp::Take => {
                self.emit_get(func, vid)?;
            }
        }
        Ok(())
    }

    fn emit_binary(
        &self,
        func: &mut Function,
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        let lty = self.val_var(lhs)?.1;
        self.emit_get(func, lhs)?;
        self.emit_get(func, rhs)?;
        if lty == ValType::F64 {
            match op {
                BinaryOp::Add => {
                    func.instruction(&Instruction::F64Add);
                }
                BinaryOp::Sub => {
                    func.instruction(&Instruction::F64Sub);
                }
                BinaryOp::Mul => {
                    func.instruction(&Instruction::F64Mul);
                }
                BinaryOp::Div => {
                    func.instruction(&Instruction::F64Div);
                }
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge => {
                    let cmp = match op {
                        BinaryOp::Eq => Instruction::F64Eq,
                        BinaryOp::Ne => Instruction::F64Ne,
                        BinaryOp::Lt => Instruction::F64Lt,
                        BinaryOp::Le => Instruction::F64Le,
                        BinaryOp::Gt => Instruction::F64Gt,
                        _ => Instruction::F64Ge,
                    };
                    func.instruction(&cmp);
                    func.instruction(&Instruction::I64ExtendI32U);
                }
                _ => {
                    func.instruction(&Instruction::Drop);
                }
            }
            return Ok(());
        }

        let insn = match op {
            BinaryOp::Add => Instruction::I64Add,
            BinaryOp::Sub => Instruction::I64Sub,
            BinaryOp::Mul => Instruction::I64Mul,
            BinaryOp::Div => Instruction::I64DivS,
            BinaryOp::Rem => Instruction::I64RemS,
            BinaryOp::And => Instruction::I64And,
            BinaryOp::Or => Instruction::I64Or,
            BinaryOp::Eq => Instruction::I64Eq,
            BinaryOp::Ne => Instruction::I64Ne,
            BinaryOp::Lt => Instruction::I64LtS,
            BinaryOp::Le => Instruction::I64LeS,
            BinaryOp::Gt => Instruction::I64GtS,
            BinaryOp::Ge => Instruction::I64GeS,
        };
        func.instruction(&insn);
        if matches!(
            op,
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        ) {
            func.instruction(&Instruction::I64ExtendI32U);
        }
        Ok(())
    }

    fn emit_dest_slot(&self, func: &mut Function, ty: &Ty) {
        let size = if let Some(sname) = crate::attributes::ty_head_name(ty)
            && self.layouts.is_struct_ty(ty)
        {
            i32::try_from(8 + self.layouts.struct_field_count(sname) * 8).unwrap_or(64)
        } else {
            8
        };
        func.instruction(&Instruction::I32Const(size));
        func.instruction(&Instruction::I32Const(8));
        func.instruction(&Instruction::Call(0));
        func.instruction(&Instruction::I64ExtendI32U);
    }

    fn emit_dest_write(
        &self,
        func: &mut Function,
        dest: ValueId,
        field_offset: u32,
        val: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        if let Some(&addr_local) = self.proj_addrs.get(&dest) {
            func.instruction(&Instruction::LocalGet(addr_local));
            self.emit_get(func, val)?;
            emit_store_ty(func, self.f.value_ty(val), 0);
            return Ok(());
        }
        self.emit_get_as_i64(func, dest)?;
        func.instruction(&Instruction::I32WrapI64);
        self.emit_get(func, val)?;
        emit_store_ty(func, self.f.value_ty(val), u64::from(field_offset) * 8);
        Ok(())
    }

    fn emit_index_proj(
        &mut self,
        func: &mut Function,
        base: ValueId,
        index: ValueId,
        elem_ty: &Ty,
        res_id: Option<ValueId>,
    ) -> Result<(), LlvmCodegenError> {
        let stride = i32::try_from(elem_stride_for_ty(elem_ty)).unwrap_or(8);
        self.emit_get_as_i64(func, base)?;
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::I32Const(24));
        func.instruction(&Instruction::I32Add);
        self.emit_get_as_i64(func, index)?;
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::I32Const(stride));
        func.instruction(&Instruction::I32Mul);
        func.instruction(&Instruction::I32Add);
        func.instruction(&Instruction::LocalTee(self.tmp_i32));
        if let Some(vid) = res_id {
            self.proj_addrs.insert(vid, self.tmp_i32);
        }
        emit_load_ty(func, elem_ty, 0);
        Ok(())
    }

    fn emit_alloc_struct(
        &self,
        func: &mut Function,
        name: &str,
        fields: &[(String, ValueId)],
    ) -> Result<(), LlvmCodegenError> {
        let is_list = name == "TupleOrList";
        let size = if is_list {
            24 + fields.len().max(4) * 8
        } else {
            8 + self.layouts.struct_field_count(name).max(fields.len()) * 8
        };
        func.instruction(&Instruction::I32Const(i32::try_from(size).unwrap_or(32)));
        func.instruction(&Instruction::I32Const(8));
        func.instruction(&Instruction::Call(0));
        func.instruction(&Instruction::LocalSet(self.tmp_i32));
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Const(1));
        func.instruction(&Instruction::I64Store(memarg(0, 3)));
        if is_list {
            func.instruction(&Instruction::LocalGet(self.tmp_i32));
            func.instruction(&Instruction::I64Const(
                i64::try_from(fields.len()).unwrap_or(0),
            ));
            func.instruction(&Instruction::I64Store(memarg(8, 3)));
        }
        for (i, (fname, fv)) in fields.iter().enumerate() {
            let off = if is_list {
                24 + u64::try_from(i).unwrap_or(0) * 8
            } else {
                u64::try_from(self.layouts.struct_field_offset(name, fname)).unwrap_or(8)
            };
            func.instruction(&Instruction::LocalGet(self.tmp_i32));
            self.emit_get(func, *fv)?;
            emit_store_ty(func, self.f.value_ty(*fv), off);
        }
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64ExtendI32U);
        Ok(())
    }

    fn emit_alloc_enum(
        &self,
        func: &mut Function,
        enum_name: &str,
        variant: &str,
        fields: &[ValueId],
    ) -> Result<(), LlvmCodegenError> {
        let cell_size = self.layouts.enum_cell_size(enum_name);
        let tag = self.layouts.enum_tag(enum_name, variant);
        func.instruction(&Instruction::I32Const(
            i32::try_from(cell_size).unwrap_or(32),
        ));
        func.instruction(&Instruction::I32Const(8));
        func.instruction(&Instruction::Call(0));
        func.instruction(&Instruction::LocalSet(self.tmp_i32));
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Const(1));
        func.instruction(&Instruction::I64Store(memarg(0, 3)));
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Const(tag));
        func.instruction(&Instruction::I64Store(memarg(8, 3)));
        for (i, &fv) in fields.iter().enumerate() {
            func.instruction(&Instruction::LocalGet(self.tmp_i32));
            self.emit_get(func, fv)?;
            emit_store_ty(
                func,
                self.f.value_ty(fv),
                16 + u64::try_from(i).unwrap_or(0) * 8,
            );
        }
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64ExtendI32U);
        Ok(())
    }

    fn emit_reuse(
        &self,
        func: &mut Function,
        tok: ValueId,
        enum_name: &str,
        variant: &str,
        fields: &[ValueId],
    ) -> Result<(), LlvmCodegenError> {
        let tag = self.layouts.enum_tag(enum_name, variant);
        self.emit_get_as_i64(func, tok)?;
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::LocalSet(self.tmp_i32));
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Const(tag));
        func.instruction(&Instruction::I64Store(memarg(8, 3)));
        for (i, &fv) in fields.iter().enumerate() {
            func.instruction(&Instruction::LocalGet(self.tmp_i32));
            self.emit_get(func, fv)?;
            emit_store_ty(
                func,
                self.f.value_ty(fv),
                16 + u64::try_from(i).unwrap_or(0) * 8,
            );
        }
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64ExtendI32U);
        Ok(())
    }

    fn emit_call_direct(
        &self,
        func: &mut Function,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<bool, LlvmCodegenError> {
        if let Some(pushed) = self.emit_intrinsic_call(func, callee, args, ret_ty)? {
            return Ok(pushed);
        }
        if let Some(&fidx) = self.fn_indices.get(callee) {
            for (_, vid) in args {
                self.emit_get(func, *vid)?;
            }
            func.instruction(&Instruction::Call(fidx));
            let target_fn = self.mir.functions.iter().find(|mf| mf.name == callee);
            let void_ret = target_fn.is_some_and(|mf| mf.uses_dps || mf.ret_ty == Ty::Unit);
            return Ok(!void_ret);
        }
        Ok(Self::emit_zero_for_ty(func, ret_ty))
    }

    fn emit_intrinsic_call(
        &self,
        func: &mut Function,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<bool>, LlvmCodegenError> {
        match callee {
            "sqrt" | "method::sqrt" => {
                if let Some((_, a0)) = args.first() {
                    let ty = self.emit_get(func, *a0)?;
                    match ty {
                        ValType::I64 => {
                            func.instruction(&Instruction::F64ConvertI64S);
                        }
                        ValType::F32 => {
                            func.instruction(&Instruction::F64PromoteF32);
                        }
                        _ => {}
                    }
                    func.instruction(&Instruction::F64Sqrt);
                    return Ok(Some(true));
                }
                Ok(Some(Self::emit_zero_for_ty(func, ret_ty)))
            }
            "method::to_f64" => {
                if let Some((_, a0)) = args.first() {
                    let ty = self.emit_get(func, *a0)?;
                    match ty {
                        ValType::I64 => {
                            func.instruction(&Instruction::F64ConvertI64S);
                        }
                        ValType::F32 => {
                            func.instruction(&Instruction::F64PromoteF32);
                        }
                        _ => {}
                    }
                    return Ok(Some(true));
                }
                Ok(Some(Self::emit_zero_for_ty(func, ret_ty)))
            }
            "method::to_f32" => {
                if let Some((_, a0)) = args.first() {
                    let ty = self.emit_get(func, *a0)?;
                    match ty {
                        ValType::I64 => {
                            func.instruction(&Instruction::F32ConvertI64S);
                        }
                        ValType::F64 => {
                            func.instruction(&Instruction::F32DemoteF64);
                        }
                        _ => {}
                    }
                    return Ok(Some(true));
                }
                Ok(Some(Self::emit_zero_for_ty(func, ret_ty)))
            }
            "method::to_int" | "method::to_i64" | "method::to_i32" | "method::to_u64"
            | "method::to_u8" => {
                if let Some((_, a0)) = args.first() {
                    let ty = self.emit_get(func, *a0)?;
                    match ty {
                        ValType::F64 => {
                            func.instruction(&Instruction::I64TruncF64S);
                        }
                        ValType::F32 => {
                            func.instruction(&Instruction::I64TruncF32S);
                        }
                        _ => {}
                    }
                    return Ok(Some(true));
                }
                Ok(Some(Self::emit_zero_for_ty(func, ret_ty)))
            }
            "bit_shl" | "bit_shr" | "bit_and" | "bit_or" | "bit_xor" => {
                if let (Some((_, a0)), Some((_, a1))) = (args.first(), args.get(1)) {
                    self.emit_get_as_i64(func, *a0)?;
                    self.emit_get_as_i64(func, *a1)?;
                    let insn = match callee {
                        "bit_shl" => Instruction::I64Shl,
                        "bit_shr" => Instruction::I64ShrU,
                        "bit_and" => Instruction::I64And,
                        "bit_or" => Instruction::I64Or,
                        _ => Instruction::I64Xor,
                    };
                    func.instruction(&insn);
                    return Ok(Some(true));
                }
                Ok(Some(Self::emit_zero_for_ty(func, ret_ty)))
            }
            _ => Ok(None),
        }
    }

    fn emit_zero_for_ty(func: &mut Function, ty: &Ty) -> bool {
        match ty {
            Ty::Unit => false,
            Ty::F64 => {
                func.instruction(&Instruction::F64Const(wasm_encoder::Ieee64::new(0)));
                true
            }
            Ty::F32 => {
                func.instruction(&Instruction::F32Const(wasm_encoder::Ieee32::new(0)));
                true
            }
            _ => {
                func.instruction(&Instruction::I64Const(0));
                true
            }
        }
    }

    fn emit_term(
        &self,
        func: &mut Function,
        term: &Terminator,
        dispatch_depth: u32,
    ) -> Result<(), LlvmCodegenError> {
        match term {
            Terminator::Return(Some(vid)) if !(self.f.uses_dps || self.f.ret_ty == Ty::Unit) => {
                self.emit_get(func, *vid)?;
                func.instruction(&Instruction::Return);
            }
            Terminator::Return(_) => {
                func.instruction(&Instruction::Return);
            }
            Terminator::Goto { target, args } => {
                for (i, vid) in args.iter().enumerate() {
                    if let Some((param_id, _)) = self.f.blocks[target.0 as usize].params.get(i)
                        && let Some(&(pv, _)) = self.val_vars.get(param_id)
                    {
                        self.emit_get(func, *vid)?;
                        func.instruction(&Instruction::LocalSet(pv));
                    }
                }
                func.instruction(&Instruction::I32Const(i32::try_from(target.0).unwrap_or(0)));
                func.instruction(&Instruction::LocalSet(self.pc_local));
                func.instruction(&Instruction::Br(dispatch_depth));
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                self.emit_get(func, *cond)?;
                func.instruction(&Instruction::I64Eqz);
                func.instruction(&Instruction::If(BlockType::Empty));
                func.instruction(&Instruction::I32Const(
                    i32::try_from(else_bb.0).unwrap_or(0),
                ));
                func.instruction(&Instruction::LocalSet(self.pc_local));
                func.instruction(&Instruction::Else);
                func.instruction(&Instruction::I32Const(
                    i32::try_from(then_bb.0).unwrap_or(0),
                ));
                func.instruction(&Instruction::LocalSet(self.pc_local));
                func.instruction(&Instruction::End);
                func.instruction(&Instruction::Br(dispatch_depth));
            }
            Terminator::SwitchTag {
                scrutinee,
                arms,
                default_bb,
            } => self.emit_switch_tag(func, *scrutinee, arms, *default_bb, dispatch_depth)?,
            Terminator::DeferEdge { body_bb, .. } => {
                func.instruction(&Instruction::I32Const(
                    i32::try_from(body_bb.0).unwrap_or(0),
                ));
                func.instruction(&Instruction::LocalSet(self.pc_local));
                func.instruction(&Instruction::Br(dispatch_depth));
            }
            Terminator::Unreachable => {
                func.instruction(&Instruction::Unreachable);
            }
        }
        Ok(())
    }

    fn emit_switch_tag(
        &self,
        func: &mut Function,
        scrutinee: ValueId,
        arms: &[(String, BlockId)],
        default_bb: Option<BlockId>,
        dispatch_depth: u32,
    ) -> Result<(), LlvmCodegenError> {
        let scrut_ty = self.f.value_ty(scrutinee);
        self.emit_get_as_i64(func, scrutinee)?;
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::I64Load(memarg(8, 3)));
        func.instruction(&Instruction::LocalSet(self.tmp_i64));

        func.instruction(&Instruction::I32Const(
            default_bb.map_or(0, |d| i32::try_from(d.0).unwrap_or(0)),
        ));
        func.instruction(&Instruction::LocalSet(self.pc_local));

        for (ctor, arm_bid) in arms {
            let tag = self.layouts.lookup_tag_for_ty(scrut_ty, ctor);
            func.instruction(&Instruction::LocalGet(self.tmp_i64));
            func.instruction(&Instruction::I64Const(tag));
            func.instruction(&Instruction::I64Eq);
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::I32Const(
                i32::try_from(arm_bid.0).unwrap_or(0),
            ));
            func.instruction(&Instruction::LocalSet(self.pc_local));
            func.instruction(&Instruction::Br(dispatch_depth + 1));
            func.instruction(&Instruction::End);
        }
        if default_bb.is_none() {
            func.instruction(&Instruction::Unreachable);
        } else {
            func.instruction(&Instruction::Br(dispatch_depth));
        }
        Ok(())
    }
}
