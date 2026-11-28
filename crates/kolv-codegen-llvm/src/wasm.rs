//! Core WASM (`wasm32-unknown-unknown`), WIT Component (`wasm32-wasip2`), and Stack Switching emission.

use std::borrow::Cow;

use kolv_hir::{BinaryOp, UnaryOp};
use kolv_mir::{BlockId, InstKind, MirExternFn, MirFn, MirModule, Terminator, ValueId};
use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};
use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, CustomSection, DataSection, ElementSection, Elements,
    EntityType, ExportKind, ExportSection, Function, FunctionSection, GlobalSection, GlobalType,
    ImportSection, Instruction, MemArg, MemArgTarget, MemorySection, MemoryType, Module, RefType,
    TableSection, TableType, TypeSection, ValType,
};
use wasmparser::{Validator, WasmFeatures};
use wit_component::{ComponentEncoder, StringEncoding, embed_component_metadata};
use wit_parser::Resolve;

use crate::LlvmCodegenError;
use crate::attributes::{ModuleLayouts, ty_head_name};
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

#[derive(Default)]
struct WasmTypeRegistry {
    section: TypeSection,
    interned: FxHashMap<(Vec<ValType>, Vec<ValType>), u32>,
    next_id: u32,
}

impl WasmTypeRegistry {
    fn intern(&mut self, params: Vec<ValType>, results: Vec<ValType>) -> u32 {
        let key = (params, results);
        if let Some(&id) = self.interned.get(&key) {
            return id;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.section
            .ty()
            .function(key.0.iter().copied(), key.1.iter().copied());
        self.interned.insert(key, id);
        id
    }
}

#[allow(clippy::too_many_lines)]
fn emit_core_wasm(mir: &MirModule, opts: WasmOptions) -> Result<Vec<u8>, LlvmCodegenError> {
    let layouts = ModuleLayouts::from_mir(mir);
    let mut type_reg = WasmTypeRegistry::default();
    let mut imports = ImportSection::new();
    let mut extern_indices: FxHashMap<&str, (u32, &MirExternFn)> = FxHashMap::default();
    for (i, ext) in mir.extern_fns.iter().enumerate() {
        let p_tys: Vec<ValType> = ext.params.iter().map(|(_, t)| wasm_ffi_val_ty(t)).collect();
        let r_tys = if ext.uses_dps || ext.ret_ty == Ty::Unit {
            Vec::new()
        } else {
            vec![wasm_ffi_val_ty(&ext.ret_ty)]
        };
        let tid = type_reg.intern(p_tys, r_tys);
        imports.import("env", &ext.symbol, EntityType::Function(tid));
        extern_indices.insert(ext.name.as_str(), (u32::try_from(i).unwrap_or(0), ext));
    }

    let bump_idx = u32::try_from(mir.extern_fns.len()).unwrap_or(0);
    let realloc_idx = bump_idx + 1;
    let first_user_idx = bump_idx + 2;

    let mut funcs = FunctionSection::new();
    let bump_tid = type_reg.intern(vec![ValType::I32, ValType::I32], vec![ValType::I32]);
    funcs.function(bump_tid);
    let realloc_tid = type_reg.intern(
        vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
        vec![ValType::I32],
    );
    funcs.function(realloc_tid);

    let mut fn_indices: FxHashMap<&str, u32> = FxHashMap::default();
    let mut local_fns: FxHashMap<&str, &MirFn> = FxHashMap::default();
    let mut table_slots: FxHashMap<&str, u32> = FxHashMap::default();
    let mut table_fn_indices: Vec<u32> = Vec::with_capacity(mir.functions.len());

    for (i, f) in mir.functions.iter().enumerate() {
        let is_c_export = f.export_symbol.is_some();
        let p_tys: Vec<ValType> = f
            .params
            .iter()
            .map(|p| {
                if is_c_export {
                    wasm_ffi_val_ty(&p.ty)
                } else {
                    wasm_val_ty(&p.ty)
                }
            })
            .collect();
        let r_tys = if f.uses_dps || f.ret_ty == Ty::Unit {
            Vec::new()
        } else if is_c_export {
            vec![wasm_ffi_val_ty(&f.ret_ty)]
        } else {
            vec![wasm_val_ty(&f.ret_ty)]
        };
        let tid = type_reg.intern(p_tys, r_tys);
        funcs.function(tid);
        let fidx = first_user_idx + u32::try_from(i).unwrap_or(0);
        let tslot = 1 + u32::try_from(i).unwrap_or(0);
        fn_indices.insert(f.name.as_str(), fidx);
        local_fns.insert(f.name.as_str(), f);
        table_slots.insert(f.name.as_str(), tslot);
        table_fn_indices.push(fidx);
    }

    let mut vtable_addrs: FxHashMap<(String, String), u32> = FxHashMap::default();
    let mut data_sec = DataSection::new();
    let mut next_data_addr = 1024u32;
    let mut seen_vt = FxHashSet::default();
    for vt in &mir.vtables {
        if vt.concrete_ty == "<trait-object>" {
            continue;
        }
        let key = (vt.concrete_ty.clone(), vt.trait_name.clone());
        if !seen_vt.insert(key.clone()) {
            continue;
        }
        next_data_addr = (next_data_addr + 7) & !7;
        let addr = next_data_addr;
        vtable_addrs.insert(key, addr);
        let (obj_sz, obj_al) = if let Some(c) = layouts.repr_c_layout(&vt.concrete_ty) {
            (u64::from(c.size.max(1)), u64::from(c.align.max(1)))
        } else if layouts.is_struct_ty(&Ty::Named {
            name: vt.concrete_ty.clone(),
            args: Vec::new(),
        }) {
            (
                u64::try_from(8 + layouts.struct_field_count(&vt.concrete_ty) * 8).unwrap_or(16),
                8,
            )
        } else {
            (
                u64::try_from(layouts.enum_cell_size(&vt.concrete_ty)).unwrap_or(16),
                8,
            )
        };
        let mut bytes = Vec::with_capacity(24 + vt.methods.len() * 8);
        bytes.extend_from_slice(&0i64.to_le_bytes());
        bytes.extend_from_slice(&obj_sz.to_le_bytes());
        bytes.extend_from_slice(&obj_al.to_le_bytes());
        for m in &vt.methods {
            let mkey = format!("{}.{m}", vt.concrete_ty);
            let tslot = table_slots.get(mkey.as_str()).copied().unwrap_or(0);
            bytes.extend_from_slice(&i64::from(tslot).to_le_bytes());
        }
        data_sec.active(
            0,
            &ConstExpr::i32_const(i32::try_from(addr).unwrap_or(1024)),
            bytes.iter().copied(),
        );
        next_data_addr = next_data_addr.saturating_add(u32::try_from(bytes.len()).unwrap_or(0));
    }
    let heap_base = ((next_data_addr + 15) & !15).max(1024);

    let mut memories = MemorySection::new();
    let mut globals = GlobalSection::new();
    let mut exports = ExportSection::new();
    let mut codes = CodeSection::new();

    configure_memory_and_globals(&mut memories, &mut globals, heap_base);
    configure_exports(&mut exports, mir, &fn_indices, realloc_idx, opts.target);

    codes.function(&build_bump_alloc_fn());
    codes.function(&build_cabi_realloc_fn(bump_idx));

    let mut stack_switch_points = Vec::new();
    let mut used_indirect = !vtable_addrs.is_empty();
    for f in &mir.functions {
        if f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i.kind,
                    InstKind::MakeClosure { .. }
                        | InstKind::CallClosure { .. }
                        | InstKind::MakeDynObject { .. }
                        | InstKind::CallDynTrait { .. }
                )
            })
        }) {
            used_indirect = true;
        }
        let lowerer = WasmFnLowerer::new(
            f,
            mir,
            &layouts,
            &fn_indices,
            &local_fns,
            &extern_indices,
            &table_slots,
            &vtable_addrs,
            &mut type_reg,
            bump_idx,
        );
        let (func_body, had_handlers) = lowerer.lower()?;
        if had_handlers {
            stack_switch_points.push(f.name.as_str());
        }
        codes.function(&func_body);
    }

    let mut tables = TableSection::new();
    let mut elements = ElementSection::new();
    if used_indirect && !table_fn_indices.is_empty() {
        tables.table(TableType {
            element_type: RefType::FUNCREF,
            table64: false,
            minimum: u64::try_from(1 + table_fn_indices.len()).unwrap_or(1),
            maximum: None,
            shared: false,
        });
        elements.active(
            None,
            &ConstExpr::i32_const(1),
            Elements::Functions(Cow::Borrowed(&table_fn_indices)),
        );
    }

    let mut module = Module::new();
    module.section(&type_reg.section);
    if !imports.is_empty() {
        module.section(&imports);
    }
    module.section(&funcs);
    if !tables.is_empty() {
        module.section(&tables);
    }
    module
        .section(&memories)
        .section(&globals)
        .section(&exports);
    if !elements.is_empty() {
        module.section(&elements);
    }
    module.section(&codes);
    if !data_sec.is_empty() {
        module.section(&data_sec);
    }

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

fn configure_memory_and_globals(
    memories: &mut MemorySection,
    globals: &mut GlobalSection,
    heap_base: u32,
) {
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
        &wasm_encoder::ConstExpr::i32_const(i32::try_from(heap_base).unwrap_or(1024)),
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
    realloc_idx: u32,
    target: WasmTarget,
) {
    exports.export("memory", ExportKind::Memory, 0);
    exports.export("cabi_realloc", ExportKind::Func, realloc_idx);
    for f in &mir.functions {
        let Some(&fidx) = fn_indices.get(f.name.as_str()) else {
            continue;
        };
        if target == WasmTarget::WasiP2Component {
            if is_component_export_fn(f) {
                exports.export(&to_wit_name(&f.name), ExportKind::Func, fidx);
            }
        } else if let Some(sym) = &f.export_symbol {
            exports.export(sym, ExportKind::Func, fidx);
        } else if !f.is_closure && !f.name.contains("::") && !f.name.contains('.') {
            exports.export(&f.name, ExportKind::Func, fidx);
        }
    }
}

fn emit_load_ty(func: &mut Function, ty: &Ty, offset: u64) {
    match ty {
        Ty::F64 => func.instruction(&Instruction::F64Load(memarg(offset, 3))),
        Ty::F32 => func.instruction(&Instruction::F32Load(memarg(offset, 2))),
        Ty::Unit | Ty::Bool | Ty::U8 => {
            func.instruction(&Instruction::I64Load8U(memarg(offset, 0)))
        }
        Ty::I8 => func.instruction(&Instruction::I64Load8S(memarg(offset, 0))),
        Ty::U16 => func.instruction(&Instruction::I64Load16U(memarg(offset, 1))),
        Ty::I16 => func.instruction(&Instruction::I64Load16S(memarg(offset, 1))),
        Ty::U32 => func.instruction(&Instruction::I64Load32U(memarg(offset, 2))),
        Ty::I32 => func.instruction(&Instruction::I64Load32S(memarg(offset, 2))),
        _ => func.instruction(&Instruction::I64Load(memarg(offset, 3))),
    };
}

fn emit_store_ty(func: &mut Function, ty: &Ty, offset: u64) {
    match ty {
        Ty::F64 => func.instruction(&Instruction::F64Store(memarg(offset, 3))),
        Ty::F32 => func.instruction(&Instruction::F32Store(memarg(offset, 2))),
        Ty::Unit | Ty::Bool | Ty::U8 | Ty::I8 => {
            func.instruction(&Instruction::I64Store8(memarg(offset, 0)))
        }
        Ty::U16 | Ty::I16 => func.instruction(&Instruction::I64Store16(memarg(offset, 1))),
        Ty::U32 | Ty::I32 => func.instruction(&Instruction::I64Store32(memarg(offset, 2))),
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

fn build_cabi_realloc_fn(bump_idx: u32) -> Function {
    // params: 0=old_ptr, 1=old_sz, 2=align, 3=new_sz -> call $bump_alloc(new_sz, align)
    let mut f = Function::new([]);
    f.instructions()
        .local_get(3)
        .local_get(2)
        .call(bump_idx)
        .end();
    f
}

fn wasm_val_ty(ty: &Ty) -> ValType {
    match ty {
        Ty::F64 => ValType::F64,
        Ty::F32 => ValType::F32,
        _ => ValType::I64,
    }
}

fn wasm_ffi_val_ty(ty: &Ty) -> ValType {
    match ty {
        Ty::F64 => ValType::F64,
        Ty::F32 => ValType::F32,
        Ty::Int | Ty::I64 | Ty::U64 => ValType::I64,
        Ty::Named { name, .. } if name == "Id" => ValType::I64,
        _ => ValType::I32,
    }
}

fn emit_wasm_from_ffi(func: &mut Function, ty: &Ty) {
    if wasm_ffi_val_ty(ty) == ValType::I32 {
        match ty {
            Ty::I8 | Ty::I16 | Ty::I32 => {
                func.instruction(&Instruction::I64ExtendI32S);
            }
            _ => {
                func.instruction(&Instruction::I64ExtendI32U);
            }
        }
    }
}

fn emit_wasm_to_ffi(func: &mut Function, ty: &Ty) {
    if wasm_ffi_val_ty(ty) == ValType::I32 && wasm_val_ty(ty) == ValType::I64 {
        func.instruction(&Instruction::I32WrapI64);
    }
}

struct WasmFnLowerer<'a> {
    f: &'a MirFn,
    mir: &'a MirModule,
    layouts: &'a ModuleLayouts,
    fn_indices: &'a FxHashMap<&'a str, u32>,
    local_fns: &'a FxHashMap<&'a str, &'a MirFn>,
    extern_indices: &'a FxHashMap<&'a str, (u32, &'a MirExternFn)>,
    table_slots: &'a FxHashMap<&'a str, u32>,
    vtable_addrs: &'a FxHashMap<(String, String), u32>,
    type_reg: &'a mut WasmTypeRegistry,
    bump_idx: u32,
    local_vars: FxHashMap<u32, (u32, ValType)>,
    boxed_slots: FxHashMap<u32, u32>,
    idx_addr_locals: FxHashMap<ValueId, u32>,
    val_vars: FxHashMap<ValueId, (u32, ValType)>,
    proj_addrs: FxHashMap<ValueId, u32>,
    loaded_from_slot: FxHashMap<ValueId, u32>,
    pc_local: u32,
    tmp_i64: u32,
    tmp_i32: u32,
    tmp_i32_2: u32,
    tmp_i32_3: u32,
    had_handlers: bool,
}

impl<'a> WasmFnLowerer<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        f: &'a MirFn,
        mir: &'a MirModule,
        layouts: &'a ModuleLayouts,
        fn_indices: &'a FxHashMap<&'a str, u32>,
        local_fns: &'a FxHashMap<&'a str, &'a MirFn>,
        extern_indices: &'a FxHashMap<&'a str, (u32, &'a MirExternFn)>,
        table_slots: &'a FxHashMap<&'a str, u32>,
        vtable_addrs: &'a FxHashMap<(String, String), u32>,
        type_reg: &'a mut WasmTypeRegistry,
        bump_idx: u32,
    ) -> Self {
        let mut next_idx = u32::try_from(f.params.len()).unwrap_or(0);
        let mut local_vars = FxHashMap::default();
        for info in &f.locals {
            let vt = wasm_val_ty(&info.ty);
            local_vars.insert(info.slot.0, (next_idx, vt));
            next_idx += 1;
        }
        let mut boxed_slots = FxHashMap::default();
        let mut idx_addr_locals = FxHashMap::default();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let InstKind::AddrOfLocal(slot) = inst.kind {
                    boxed_slots.entry(slot.0).or_insert_with(|| {
                        let id = next_idx;
                        next_idx += 1;
                        id
                    });
                }
                if let InstKind::IndexProj { .. } = inst.kind
                    && let Some(vid) = inst.result
                {
                    idx_addr_locals.entry(vid).or_insert_with(|| {
                        let id = next_idx;
                        next_idx += 1;
                        id
                    });
                }
            }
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
        let tmp_i32_2 = next_idx + 3;
        let tmp_i32_3 = next_idx + 4;
        Self {
            f,
            mir,
            layouts,
            fn_indices,
            local_fns,
            extern_indices,
            table_slots,
            vtable_addrs,
            type_reg,
            bump_idx,
            local_vars,
            boxed_slots,
            idx_addr_locals,
            val_vars,
            proj_addrs: FxHashMap::default(),
            loaded_from_slot: FxHashMap::default(),
            pc_local,
            tmp_i64,
            tmp_i32,
            tmp_i32_2,
            tmp_i32_3,
            had_handlers: false,
        }
    }

    fn lower(mut self) -> Result<(Function, bool), LlvmCodegenError> {
        let mut boxed_list: Vec<(u32, u32)> =
            self.boxed_slots.iter().map(|(&s, &l)| (s, l)).collect();
        boxed_list.sort_by_key(|(s, _)| *s);
        let mut idx_list: Vec<(ValueId, u32)> =
            self.idx_addr_locals.iter().map(|(&v, &l)| (v, l)).collect();
        idx_list.sort_by_key(|(_, l)| *l);
        let mut decls = Vec::with_capacity(
            self.local_vars.len() + boxed_list.len() + idx_list.len() + self.val_vars.len() + 5,
        );
        for info in &self.f.locals {
            decls.push((1u32, self.local_vars[&info.slot.0].1));
        }
        for _ in &boxed_list {
            decls.push((1u32, ValType::I32));
        }
        for _ in &idx_list {
            decls.push((1u32, ValType::I32));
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
        decls.push((1u32, ValType::I32));
        decls.push((1u32, ValType::I32));

        let mut func = Function::new(decls);
        for &(_, box_local) in &boxed_list {
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::I32Const(8));
            func.instruction(&Instruction::Call(self.bump_idx));
            func.instruction(&Instruction::LocalSet(box_local));
        }
        let is_c_export = self.f.export_symbol.is_some();
        for (i, p) in self.f.params.iter().enumerate() {
            let pidx = u32::try_from(i).unwrap_or(0);
            if let Some(&box_local) = self.boxed_slots.get(&p.slot.0) {
                func.instruction(&Instruction::LocalGet(box_local));
                func.instruction(&Instruction::LocalGet(pidx));
                if is_c_export {
                    emit_wasm_from_ffi(&mut func, &p.ty);
                }
                emit_store_ty(&mut func, &p.ty, 0);
            } else if let Some(&(slot_var, _)) = self.local_vars.get(&p.slot.0) {
                func.instruction(&Instruction::LocalGet(pidx));
                if is_c_export {
                    emit_wasm_from_ffi(&mut func, &p.ty);
                }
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

    #[allow(clippy::too_many_lines)]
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
                    #[allow(clippy::cast_possible_truncation)]
                    let f = f64::from_bits(*bits) as f32;
                    func.instruction(&Instruction::F32Const(wasm_encoder::Ieee32::new(
                        f.to_bits(),
                    )));
                } else {
                    func.instruction(&Instruction::F64Const(wasm_encoder::Ieee64::new(*bits)));
                }
            }
            InstKind::ConstBool(b) => {
                func.instruction(&Instruction::I64Const(i64::from(*b)));
            }
            InstKind::ConstStr(_) | InstKind::ConstUnit => {
                func.instruction(&Instruction::I64Const(0));
            }
            InstKind::AddrOfLocal(slot) => {
                let &box_local = self.boxed_slots.get(&slot.0).ok_or_else(|| {
                    LlvmCodegenError::Wasm(format!("unboxed AddrOfLocal {slot:?}"))
                })?;
                func.instruction(&Instruction::LocalGet(box_local));
                func.instruction(&Instruction::I64ExtendI32U);
            }
            InstKind::MakeClosure {
                fn_name,
                is_esc,
                captures,
            } => self.emit_make_closure(func, fn_name, *is_esc, captures)?,
            InstKind::ClosureEnvLoad { env, index, by_ref } => {
                self.emit_closure_env_load(func, *env, *index, *by_ref, &inst.ty)?;
            }
            InstKind::ClosureEnvStore { env, index, value } => {
                self.emit_closure_env_store(func, *env, *index, *value)?;
                return Ok(());
            }
            InstKind::MakeDynObject {
                concrete_ty,
                trait_name,
                value,
            } => self.emit_make_dyn_object(func, concrete_ty, trait_name, *value)?,
            InstKind::Copy(v) | InstKind::ArenaViewEnter { arena: v } => {
                self.emit_get(func, *v)?;
            }
            InstKind::LoadLocal(slot) => {
                if let Some(&box_local) = self.boxed_slots.get(&slot.0) {
                    func.instruction(&Instruction::LocalGet(box_local));
                    emit_load_ty(func, &inst.ty, 0);
                } else {
                    let (lv, _) = *self
                        .local_vars
                        .get(&slot.0)
                        .ok_or_else(|| LlvmCodegenError::Wasm(format!("unknown slot {slot:?}")))?;
                    func.instruction(&Instruction::LocalGet(lv));
                    if let Some(res) = inst.result {
                        self.loaded_from_slot.insert(res, lv);
                    }
                }
            }
            InstKind::StoreLocal(slot, vid) => {
                if let Some(&box_local) = self.boxed_slots.get(&slot.0) {
                    func.instruction(&Instruction::LocalGet(box_local));
                    self.emit_get(func, *vid)?;
                    emit_store_ty(func, self.f.value_ty(*vid), 0);
                } else {
                    let (lv, _) = *self
                        .local_vars
                        .get(&slot.0)
                        .ok_or_else(|| LlvmCodegenError::Wasm(format!("unknown slot {slot:?}")))?;
                    self.emit_get(func, *vid)?;
                    func.instruction(&Instruction::LocalSet(lv));
                }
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
                let base_ty = self.f.value_ty(*base);
                if let Some(bname) = ty_head_name(base_ty)
                    && let Some(fl) = self
                        .layouts
                        .repr_c_layout(bname)
                        .and_then(|c| c.fields.iter().find(|f| &f.name == field).cloned())
                {
                    self.emit_get_as_i64(func, *base)?;
                    func.instruction(&Instruction::I32WrapI64);
                    if let Some(sub_name) = ty_head_name(&fl.ty)
                        && self.layouts.repr_c_layout(sub_name).is_some()
                    {
                        func.instruction(&Instruction::I32Const(
                            i32::try_from(fl.offset).unwrap_or(0),
                        ));
                        func.instruction(&Instruction::I32Add);
                        func.instruction(&Instruction::I64ExtendI32U);
                    } else {
                        emit_load_ty(func, &fl.ty, u64::from(fl.offset));
                    }
                } else {
                    let off = self.layouts.field_byte_offset(base_ty, field);
                    self.emit_get_as_i64(func, *base)?;
                    func.instruction(&Instruction::I32WrapI64);
                    emit_load_ty(func, res_ty, u64::try_from(off).unwrap_or(0));
                }
            }
            InstKind::IndexProj { base, index, .. } => {
                self.emit_index_proj(func, *base, *index, res_ty, res_id)?;
            }
            InstKind::AllocStruct { name, fields } => {
                self.emit_alloc_struct(func, name, fields, res_ty)?;
            }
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
            InstKind::CallClosure { callee, args } => {
                return self.emit_call_closure(func, *callee, args, res_ty);
            }
            InstKind::CallDynTrait {
                trait_name,
                method,
                receiver,
                args,
            } => {
                return self.emit_call_dyn(func, trait_name, method, *receiver, args, res_ty);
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
        if lty == ValType::F64 || lty == ValType::F32 {
            let is_f32 = lty == ValType::F32;
            match op {
                BinaryOp::Add => {
                    func.instruction(if is_f32 {
                        &Instruction::F32Add
                    } else {
                        &Instruction::F64Add
                    });
                }
                BinaryOp::Sub => {
                    func.instruction(if is_f32 {
                        &Instruction::F32Sub
                    } else {
                        &Instruction::F64Sub
                    });
                }
                BinaryOp::Mul => {
                    func.instruction(if is_f32 {
                        &Instruction::F32Mul
                    } else {
                        &Instruction::F64Mul
                    });
                }
                BinaryOp::Div => {
                    func.instruction(if is_f32 {
                        &Instruction::F32Div
                    } else {
                        &Instruction::F64Div
                    });
                }
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge => {
                    let cmp = match (is_f32, op) {
                        (true, BinaryOp::Eq) => Instruction::F32Eq,
                        (true, BinaryOp::Ne) => Instruction::F32Ne,
                        (true, BinaryOp::Lt) => Instruction::F32Lt,
                        (true, BinaryOp::Le) => Instruction::F32Le,
                        (true, BinaryOp::Gt) => Instruction::F32Gt,
                        (true, _) => Instruction::F32Ge,
                        (false, BinaryOp::Eq) => Instruction::F64Eq,
                        (false, BinaryOp::Ne) => Instruction::F64Ne,
                        (false, BinaryOp::Lt) => Instruction::F64Lt,
                        (false, BinaryOp::Le) => Instruction::F64Le,
                        (false, BinaryOp::Gt) => Instruction::F64Gt,
                        (false, _) => Instruction::F64Ge,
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

    fn emit_wasm_byte_copy(func: &mut Function, dst_local: u32, src_local: u32, size: u32) {
        for off in 0..u64::from(size) {
            func.instruction(&Instruction::LocalGet(dst_local));
            func.instruction(&Instruction::LocalGet(src_local));
            func.instruction(&Instruction::I64Load8U(memarg(off, 0)));
            func.instruction(&Instruction::I64Store8(memarg(off, 0)));
        }
    }

    fn emit_dest_slot(&self, func: &mut Function, ty: &Ty) {
        let (size, align) = if let Some(sname) = ty_head_name(ty)
            && let Some(c) = self.layouts.repr_c_layout(sname)
        {
            (
                i32::try_from(c.size.max(1)).unwrap_or(64),
                i32::try_from(c.align.max(1)).unwrap_or(4),
            )
        } else if let Some(sname) = ty_head_name(ty)
            && self.layouts.is_struct_ty(ty)
        {
            (
                i32::try_from(8 + self.layouts.struct_field_count(sname) * 8).unwrap_or(64),
                8,
            )
        } else {
            (8, 8)
        };
        func.instruction(&Instruction::I32Const(size));
        func.instruction(&Instruction::I32Const(align));
        func.instruction(&Instruction::Call(self.bump_idx));
        func.instruction(&Instruction::I64ExtendI32U);
    }

    fn emit_dest_write(
        &self,
        func: &mut Function,
        dest: ValueId,
        field_offset: u32,
        val: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        let val_ty = self.f.value_ty(val);
        if let Some(&addr_local) = self.proj_addrs.get(&dest) {
            if let Some(sname) = ty_head_name(val_ty)
                && let Some(c) = self.layouts.repr_c_layout(sname)
            {
                self.emit_get_as_i64(func, val)?;
                func.instruction(&Instruction::I32WrapI64);
                func.instruction(&Instruction::LocalSet(self.tmp_i32_2));
                Self::emit_wasm_byte_copy(func, addr_local, self.tmp_i32_2, c.size);
                return Ok(());
            }
            func.instruction(&Instruction::LocalGet(addr_local));
            self.emit_get(func, val)?;
            emit_store_ty(func, val_ty, 0);
            return Ok(());
        }
        if field_offset == 0
            && let Some(sname) = ty_head_name(val_ty)
            && let Some(c) = self.layouts.repr_c_layout(sname)
        {
            self.emit_get_as_i64(func, dest)?;
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalSet(self.tmp_i32));
            self.emit_get_as_i64(func, val)?;
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalSet(self.tmp_i32_2));
            Self::emit_wasm_byte_copy(func, self.tmp_i32, self.tmp_i32_2, c.size);
            return Ok(());
        }
        self.emit_get_as_i64(func, dest)?;
        func.instruction(&Instruction::I32WrapI64);
        self.emit_get(func, val)?;
        emit_store_ty(func, val_ty, u64::from(field_offset) * 8);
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
        let stride = i32::try_from(self.layouts.elem_stride_for_ty(elem_ty)).unwrap_or(8);
        let addr_local = res_id
            .and_then(|vid| self.idx_addr_locals.get(&vid).copied())
            .unwrap_or(self.tmp_i32);
        self.emit_get_as_i64(func, base)?;
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::I32Const(24));
        func.instruction(&Instruction::I32Add);
        self.emit_get_as_i64(func, index)?;
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::I32Const(stride));
        func.instruction(&Instruction::I32Mul);
        func.instruction(&Instruction::I32Add);
        func.instruction(&Instruction::LocalTee(addr_local));
        if let Some(vid) = res_id {
            self.proj_addrs.insert(vid, addr_local);
        }
        if let Some(sname) = ty_head_name(elem_ty)
            && self.layouts.repr_c_layout(sname).is_some()
        {
            func.instruction(&Instruction::I64ExtendI32U);
        } else {
            emit_load_ty(func, elem_ty, 0);
        }
        Ok(())
    }

    fn emit_alloc_struct(
        &self,
        func: &mut Function,
        name: &str,
        fields: &[(String, ValueId)],
        res_ty: &Ty,
    ) -> Result<(), LlvmCodegenError> {
        if let Some(c) = self.layouts.repr_c_layout(name) {
            let sz = i32::try_from(c.size.max(1)).unwrap_or(64);
            let al = i32::try_from(c.align.max(1)).unwrap_or(4);
            func.instruction(&Instruction::I32Const(sz));
            func.instruction(&Instruction::I32Const(al));
            func.instruction(&Instruction::Call(self.bump_idx));
            func.instruction(&Instruction::LocalSet(self.tmp_i32));
            for (fname, fv) in fields {
                if let Some(fl) = c.fields.iter().find(|f| &f.name == fname) {
                    if let Some(sub_name) = ty_head_name(&fl.ty)
                        && let Some(sub) = self.layouts.repr_c_layout(sub_name)
                    {
                        func.instruction(&Instruction::LocalGet(self.tmp_i32));
                        if fl.offset > 0 {
                            func.instruction(&Instruction::I32Const(
                                i32::try_from(fl.offset).unwrap_or(0),
                            ));
                            func.instruction(&Instruction::I32Add);
                        }
                        func.instruction(&Instruction::LocalSet(self.tmp_i32_2));
                        self.emit_get_as_i64(func, *fv)?;
                        func.instruction(&Instruction::I32WrapI64);
                        func.instruction(&Instruction::LocalSet(self.tmp_i32_3));
                        Self::emit_wasm_byte_copy(func, self.tmp_i32_2, self.tmp_i32_3, sub.size);
                    } else {
                        func.instruction(&Instruction::LocalGet(self.tmp_i32));
                        self.emit_get(func, *fv)?;
                        emit_store_ty(func, &fl.ty, u64::from(fl.offset));
                    }
                }
            }
            func.instruction(&Instruction::LocalGet(self.tmp_i32));
            func.instruction(&Instruction::I64ExtendI32U);
            return Ok(());
        }

        let is_list = name == "TupleOrList";
        let elem_ty = match res_ty {
            Ty::Named { name: hn, args } if (hn == "Vec" || hn == "Slice") && args.len() == 1 => {
                Some(&args[0])
            }
            _ => None,
        };
        let (esz, eal) = elem_ty.map_or((8, 8), |t| self.layouts.elem_layout(t));
        let cap = fields.len().max(4);
        let size = if is_list {
            24 + cap * usize::try_from(esz).unwrap_or(8)
        } else {
            8 + self.layouts.struct_field_count(name).max(fields.len()) * 8
        };
        let al = if is_list {
            i32::try_from(eal.max(8)).unwrap_or(8)
        } else {
            8
        };
        func.instruction(&Instruction::I32Const(i32::try_from(size).unwrap_or(32)));
        func.instruction(&Instruction::I32Const(al));
        func.instruction(&Instruction::Call(self.bump_idx));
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
            func.instruction(&Instruction::LocalGet(self.tmp_i32));
            func.instruction(&Instruction::I64Const(i64::try_from(cap).unwrap_or(4)));
            func.instruction(&Instruction::I64Store(memarg(16, 3)));
        }
        for (i, (fname, fv)) in fields.iter().enumerate() {
            let off = if is_list {
                24 + u64::try_from(i).unwrap_or(0) * u64::try_from(esz).unwrap_or(8)
            } else {
                u64::try_from(self.layouts.struct_field_offset(name, fname)).unwrap_or(8)
            };
            if is_list
                && let Some(et) = elem_ty
                && let Some(sname) = ty_head_name(et)
                && let Some(c) = self.layouts.repr_c_layout(sname)
            {
                func.instruction(&Instruction::LocalGet(self.tmp_i32));
                func.instruction(&Instruction::I32Const(i32::try_from(off).unwrap_or(24)));
                func.instruction(&Instruction::I32Add);
                func.instruction(&Instruction::LocalSet(self.tmp_i32_2));
                self.emit_get_as_i64(func, *fv)?;
                func.instruction(&Instruction::I32WrapI64);
                func.instruction(&Instruction::LocalSet(self.tmp_i32_3));
                Self::emit_wasm_byte_copy(func, self.tmp_i32_2, self.tmp_i32_3, c.size);
            } else {
                func.instruction(&Instruction::LocalGet(self.tmp_i32));
                self.emit_get(func, *fv)?;
                emit_store_ty(func, elem_ty.unwrap_or_else(|| self.f.value_ty(*fv)), off);
            }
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
        func.instruction(&Instruction::Call(self.bump_idx));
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

    fn emit_make_closure(
        &self,
        func: &mut Function,
        fn_name: &str,
        is_esc: bool,
        captures: &[ValueId],
    ) -> Result<(), LlvmCodegenError> {
        let bytes = i32::try_from(24 + captures.len() * 8).unwrap_or(24);
        func.instruction(&Instruction::I32Const(bytes));
        func.instruction(&Instruction::I32Const(8));
        func.instruction(&Instruction::Call(self.bump_idx));
        func.instruction(&Instruction::LocalSet(self.tmp_i32));
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Const(i64::from(is_esc)));
        func.instruction(&Instruction::I64Store(memarg(0, 3)));
        let tslot = self.table_slots.get(fn_name).copied().unwrap_or(0);
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Const(i64::from(tslot)));
        func.instruction(&Instruction::I64Store(memarg(8, 3)));
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Const(0));
        func.instruction(&Instruction::I64Store(memarg(16, 3)));
        for (i, cv) in captures.iter().enumerate() {
            func.instruction(&Instruction::LocalGet(self.tmp_i32));
            self.emit_get(func, *cv)?;
            emit_store_ty(
                func,
                self.f.value_ty(*cv),
                24 + u64::try_from(i).unwrap_or(0) * 8,
            );
        }
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64ExtendI32U);
        Ok(())
    }

    fn emit_closure_env_load(
        &self,
        func: &mut Function,
        env: ValueId,
        index: u32,
        by_ref: bool,
        ty: &Ty,
    ) -> Result<(), LlvmCodegenError> {
        let off = 24 + u64::from(index) * 8;
        self.emit_get_as_i64(func, env)?;
        func.instruction(&Instruction::I32WrapI64);
        if by_ref {
            func.instruction(&Instruction::I64Load(memarg(off, 3)));
            func.instruction(&Instruction::I32WrapI64);
            emit_load_ty(func, ty, 0);
        } else {
            emit_load_ty(func, ty, off);
        }
        Ok(())
    }

    fn emit_closure_env_store(
        &self,
        func: &mut Function,
        env: ValueId,
        index: u32,
        value: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        let off = 24 + u64::from(index) * 8;
        self.emit_get_as_i64(func, env)?;
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::I64Load(memarg(off, 3)));
        func.instruction(&Instruction::I32WrapI64);
        self.emit_get(func, value)?;
        emit_store_ty(func, self.f.value_ty(value), 0);
        Ok(())
    }

    fn emit_make_dyn_object(
        &self,
        func: &mut Function,
        concrete_ty: &str,
        trait_name: &str,
        value: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        if let Some(c) = self.layouts.repr_c_layout(concrete_ty) {
            func.instruction(&Instruction::I32Const(
                i32::try_from(c.size.max(1)).unwrap_or(16),
            ));
            func.instruction(&Instruction::I32Const(
                i32::try_from(c.align.max(1)).unwrap_or(8),
            ));
            func.instruction(&Instruction::Call(self.bump_idx));
            func.instruction(&Instruction::LocalSet(self.tmp_i32_2));
            self.emit_get_as_i64(func, value)?;
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalSet(self.tmp_i32_3));
            Self::emit_wasm_byte_copy(func, self.tmp_i32_2, self.tmp_i32_3, c.size);
            func.instruction(&Instruction::LocalGet(self.tmp_i32_2));
            func.instruction(&Instruction::I64ExtendI32U);
            func.instruction(&Instruction::LocalSet(self.tmp_i64));
        } else {
            self.emit_get_as_i64(func, value)?;
            func.instruction(&Instruction::LocalSet(self.tmp_i64));
        }
        func.instruction(&Instruction::I32Const(24));
        func.instruction(&Instruction::I32Const(8));
        func.instruction(&Instruction::Call(self.bump_idx));
        func.instruction(&Instruction::LocalSet(self.tmp_i32));
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Const(1));
        func.instruction(&Instruction::I64Store(memarg(0, 3)));
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::LocalGet(self.tmp_i64));
        func.instruction(&Instruction::I64Store(memarg(8, 3)));
        let vaddr = self
            .vtable_addrs
            .get(&(concrete_ty.to_owned(), trait_name.to_owned()))
            .copied()
            .unwrap_or(0);
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Const(i64::from(vaddr)));
        func.instruction(&Instruction::I64Store(memarg(16, 3)));
        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64ExtendI32U);
        Ok(())
    }

    fn emit_call_closure(
        &mut self,
        func: &mut Function,
        callee: ValueId,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<bool, LlvmCodegenError> {
        let callee_ty = self.f.value_ty(callee);
        let mut p_tys = Vec::with_capacity(args.len() + 1);
        for (i, (_, vid)) in args.iter().enumerate() {
            let ty = match callee_ty {
                Ty::Fn { params, .. } => params
                    .get(i)
                    .map_or_else(|| self.f.value_ty(*vid), |(_, t)| t),
                _ => self.f.value_ty(*vid),
            };
            p_tys.push(wasm_val_ty(ty));
            self.emit_get(func, *vid)?;
        }
        p_tys.push(ValType::I64);
        self.emit_get_as_i64(func, callee)?;
        self.emit_get_as_i64(func, callee)?;
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::I64Load(memarg(8, 3)));
        func.instruction(&Instruction::I32WrapI64);
        let r_tys = if *ret_ty == Ty::Unit {
            Vec::new()
        } else {
            vec![wasm_val_ty(ret_ty)]
        };
        let type_index = self.type_reg.intern(p_tys, r_tys.clone());
        func.instruction(&Instruction::CallIndirect {
            type_index,
            table_index: 0,
        });
        Ok(!r_tys.is_empty())
    }

    fn emit_call_dyn(
        &mut self,
        func: &mut Function,
        trait_name: &str,
        method: &str,
        receiver: ValueId,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<bool, LlvmCodegenError> {
        let Some(m_idx) = self
            .mir
            .vtables
            .iter()
            .find(|vt| vt.trait_name == trait_name)
            .and_then(|vt| vt.methods.iter().position(|m| m == method))
        else {
            return Ok(Self::emit_zero_for_ty(func, ret_ty));
        };
        let sample_fn = self
            .mir
            .vtables
            .iter()
            .filter(|vt| vt.trait_name == trait_name)
            .find_map(|vt| {
                self.local_fns
                    .get(format!("{}.{method}", vt.concrete_ty).as_str())
            })
            .copied();

        self.emit_get_as_i64(func, receiver)?;
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::LocalTee(self.tmp_i32));
        func.instruction(&Instruction::I64Load(memarg(8, 3)));

        let mut p_tys = Vec::with_capacity(args.len() + 1);
        p_tys.push(ValType::I64);
        for (i, (_, vid)) in args.iter().enumerate() {
            let ty = sample_fn
                .and_then(|tf| tf.params.get(i + 1).map(|p| &p.ty))
                .unwrap_or_else(|| self.f.value_ty(*vid));
            p_tys.push(wasm_val_ty(ty));
            self.emit_get(func, *vid)?;
        }

        func.instruction(&Instruction::LocalGet(self.tmp_i32));
        func.instruction(&Instruction::I64Load(memarg(16, 3)));
        func.instruction(&Instruction::I32WrapI64);
        func.instruction(&Instruction::I64Load(memarg(
            24 + u64::try_from(m_idx).unwrap_or(0) * 8,
            3,
        )));
        func.instruction(&Instruction::I32WrapI64);

        let is_void = sample_fn.map_or(*ret_ty == Ty::Unit, |tf| {
            tf.uses_dps || tf.ret_ty == Ty::Unit
        });
        let r_tys = if is_void {
            Vec::new()
        } else {
            vec![sample_fn.map_or_else(|| wasm_val_ty(ret_ty), |tf| wasm_val_ty(&tf.ret_ty))]
        };
        let type_index = self.type_reg.intern(p_tys, r_tys.clone());
        func.instruction(&Instruction::CallIndirect {
            type_index,
            table_index: 0,
        });
        Ok(!r_tys.is_empty())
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
        if let Some(&(imp_idx, ext)) = self.extern_indices.get(callee) {
            for (i, (_, vid)) in args.iter().enumerate() {
                self.emit_get(func, *vid)?;
                let pty = ext
                    .params
                    .get(i)
                    .map_or_else(|| self.f.value_ty(*vid), |(_, t)| t);
                emit_wasm_to_ffi(func, pty);
            }
            func.instruction(&Instruction::Call(imp_idx));
            if ext.uses_dps || ext.ret_ty == Ty::Unit {
                return Ok(false);
            }
            emit_wasm_from_ffi(func, &ext.ret_ty);
            return Ok(true);
        }
        if let Some(&fidx) = self.fn_indices.get(callee) {
            let target_fn = self.local_fns.get(callee).copied();
            let is_c_export = target_fn.is_some_and(|mf| mf.export_symbol.is_some());
            for (i, (_, vid)) in args.iter().enumerate() {
                self.emit_get(func, *vid)?;
                if is_c_export
                    && let Some(tf) = target_fn
                    && let Some(p) = tf.params.get(i)
                {
                    emit_wasm_to_ffi(func, &p.ty);
                }
            }
            func.instruction(&Instruction::Call(fidx));
            let void_ret = target_fn.is_some_and(|mf| mf.uses_dps || mf.ret_ty == Ty::Unit);
            if !void_ret
                && is_c_export
                && let Some(tf) = target_fn
            {
                emit_wasm_from_ffi(func, &tf.ret_ty);
            }
            return Ok(!void_ret);
        }
        Ok(Self::emit_zero_for_ty(func, ret_ty))
    }

    #[allow(clippy::too_many_lines)]
    fn emit_intrinsic_call(
        &self,
        func: &mut Function,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<bool>, LlvmCodegenError> {
        match callee {
            "method::new" => {
                let elem_ty = match ret_ty {
                    Ty::Named { name, args: targs } if name == "Vec" => targs.first(),
                    _ => None,
                };
                let (esz, eal) = elem_ty.map_or((8, 8), |t| self.layouts.elem_layout(t));
                let total = i32::try_from(24 + 4 * usize::try_from(esz).unwrap_or(8)).unwrap_or(64);
                func.instruction(&Instruction::I32Const(total));
                func.instruction(&Instruction::I32Const(
                    i32::try_from(eal.max(8)).unwrap_or(8),
                ));
                func.instruction(&Instruction::Call(self.bump_idx));
                func.instruction(&Instruction::LocalSet(self.tmp_i32));
                func.instruction(&Instruction::LocalGet(self.tmp_i32));
                func.instruction(&Instruction::I64Const(1));
                func.instruction(&Instruction::I64Store(memarg(0, 3)));
                func.instruction(&Instruction::LocalGet(self.tmp_i32));
                func.instruction(&Instruction::I64Const(0));
                func.instruction(&Instruction::I64Store(memarg(8, 3)));
                func.instruction(&Instruction::LocalGet(self.tmp_i32));
                func.instruction(&Instruction::I64Const(4));
                func.instruction(&Instruction::I64Store(memarg(16, 3)));
                func.instruction(&Instruction::LocalGet(self.tmp_i32));
                func.instruction(&Instruction::I64ExtendI32U);
                Ok(Some(true))
            }
            "method::push" => {
                if let (Some((_, recv)), Some((_, elem))) = (args.first(), args.get(1)) {
                    let elem_ty = match self.f.value_ty(*recv) {
                        Ty::Named { name, args: targs } if name == "Vec" && targs.len() == 1 => {
                            targs[0].clone()
                        }
                        _ => self.f.value_ty(*elem).clone(),
                    };
                    let (esz, eal) = self.layouts.elem_layout(&elem_ty);
                    let esz32 = i32::try_from(esz.max(1)).unwrap_or(8);
                    // tmp_i32 = cur vec, tmp_i64 = len
                    self.emit_get_as_i64(func, *recv)?;
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::LocalTee(self.tmp_i32));
                    func.instruction(&Instruction::I64Load(memarg(8, 3)));
                    func.instruction(&Instruction::LocalSet(self.tmp_i64));
                    // if len >= cap: grow
                    func.instruction(&Instruction::LocalGet(self.tmp_i64));
                    func.instruction(&Instruction::LocalGet(self.tmp_i32));
                    func.instruction(&Instruction::I64Load(memarg(16, 3)));
                    func.instruction(&Instruction::I64GeU);
                    func.instruction(&Instruction::If(BlockType::Empty));
                    // new_cap = max(cap * 2, 4) stored into pc? no, push on stack!
                    func.instruction(&Instruction::I32Const(24));
                    func.instruction(&Instruction::LocalGet(self.tmp_i32));
                    func.instruction(&Instruction::I64Load(memarg(16, 3)));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::I32Const(2));
                    func.instruction(&Instruction::I32Mul);
                    func.instruction(&Instruction::LocalTee(self.tmp_i32_2));
                    func.instruction(&Instruction::I32Const(4));
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_2));
                    func.instruction(&Instruction::I32Const(4));
                    func.instruction(&Instruction::I32LtU);
                    func.instruction(&Instruction::Select);
                    func.instruction(&Instruction::LocalTee(self.tmp_i32_2));
                    func.instruction(&Instruction::I32Const(esz32));
                    func.instruction(&Instruction::I32Mul);
                    func.instruction(&Instruction::I32Add);
                    func.instruction(&Instruction::I32Const(
                        i32::try_from(eal.max(8)).unwrap_or(8),
                    ));
                    func.instruction(&Instruction::Call(self.bump_idx));
                    func.instruction(&Instruction::LocalSet(self.tmp_i32_3));
                    // init header/len/cap on new_vec
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_3));
                    func.instruction(&Instruction::I64Const(1));
                    func.instruction(&Instruction::I64Store(memarg(0, 3)));
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_3));
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_2));
                    func.instruction(&Instruction::I64ExtendI32U);
                    func.instruction(&Instruction::I64Store(memarg(16, 3)));
                    // copy loop using tmp_i32_2 = i = 0..len*esz
                    func.instruction(&Instruction::I32Const(0));
                    func.instruction(&Instruction::LocalSet(self.tmp_i32_2));
                    func.instruction(&Instruction::Block(BlockType::Empty));
                    func.instruction(&Instruction::Loop(BlockType::Empty));
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_2));
                    func.instruction(&Instruction::LocalGet(self.tmp_i64));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::I32Const(esz32));
                    func.instruction(&Instruction::I32Mul);
                    func.instruction(&Instruction::I32GeU);
                    func.instruction(&Instruction::BrIf(1));
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_3));
                    func.instruction(&Instruction::I32Const(24));
                    func.instruction(&Instruction::I32Add);
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_2));
                    func.instruction(&Instruction::I32Add);
                    func.instruction(&Instruction::LocalGet(self.tmp_i32));
                    func.instruction(&Instruction::I32Const(24));
                    func.instruction(&Instruction::I32Add);
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_2));
                    func.instruction(&Instruction::I32Add);
                    func.instruction(&Instruction::I64Load8U(memarg(0, 0)));
                    func.instruction(&Instruction::I64Store8(memarg(0, 0)));
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_2));
                    func.instruction(&Instruction::I32Const(1));
                    func.instruction(&Instruction::I32Add);
                    func.instruction(&Instruction::LocalSet(self.tmp_i32_2));
                    func.instruction(&Instruction::Br(0));
                    func.instruction(&Instruction::End);
                    func.instruction(&Instruction::End);
                    // switch tmp_i32 to new_vec & update slot/val
                    func.instruction(&Instruction::LocalGet(self.tmp_i32_3));
                    func.instruction(&Instruction::LocalSet(self.tmp_i32));
                    if let Some(&slot_var) = self.loaded_from_slot.get(recv) {
                        func.instruction(&Instruction::LocalGet(self.tmp_i32));
                        func.instruction(&Instruction::I64ExtendI32U);
                        func.instruction(&Instruction::LocalSet(slot_var));
                    }
                    if let Ok((rv, _)) = self.val_var(*recv) {
                        func.instruction(&Instruction::LocalGet(self.tmp_i32));
                        func.instruction(&Instruction::I64ExtendI32U);
                        func.instruction(&Instruction::LocalSet(rv));
                    }
                    func.instruction(&Instruction::End);
                    // write elem at tmp_i32 + 24 + len * esz
                    func.instruction(&Instruction::LocalGet(self.tmp_i32));
                    func.instruction(&Instruction::I32Const(24));
                    func.instruction(&Instruction::I32Add);
                    func.instruction(&Instruction::LocalGet(self.tmp_i64));
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::I32Const(esz32));
                    func.instruction(&Instruction::I32Mul);
                    func.instruction(&Instruction::I32Add);
                    if let Some(sname) = ty_head_name(&elem_ty)
                        && let Some(c) = self.layouts.repr_c_layout(sname)
                    {
                        func.instruction(&Instruction::LocalSet(self.tmp_i32_2));
                        self.emit_get_as_i64(func, *elem)?;
                        func.instruction(&Instruction::I32WrapI64);
                        func.instruction(&Instruction::LocalSet(self.tmp_i32_3));
                        Self::emit_wasm_byte_copy(func, self.tmp_i32_2, self.tmp_i32_3, c.size);
                    } else {
                        self.emit_get(func, *elem)?;
                        emit_store_ty(func, &elem_ty, 0);
                    }
                    // len = len + 1
                    func.instruction(&Instruction::LocalGet(self.tmp_i32));
                    func.instruction(&Instruction::LocalGet(self.tmp_i64));
                    func.instruction(&Instruction::I64Const(1));
                    func.instruction(&Instruction::I64Add);
                    func.instruction(&Instruction::I64Store(memarg(8, 3)));
                }
                Ok(Some(false))
            }
            "method::len" => {
                if let Some((_, recv)) = args.first() {
                    self.emit_get_as_i64(func, *recv)?;
                    func.instruction(&Instruction::I32WrapI64);
                    func.instruction(&Instruction::I64Load(memarg(8, 3)));
                    return Ok(Some(true));
                }
                Ok(Some(Self::emit_zero_for_ty(func, ret_ty)))
            }
            "method::as_bytes" | "method::as_slice" => {
                if let Some((_, recv)) = args.first() {
                    self.emit_get_as_i64(func, *recv)?;
                    return Ok(Some(true));
                }
                Ok(Some(Self::emit_zero_for_ty(func, ret_ty)))
            }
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
                if self.f.export_symbol.is_some() {
                    emit_wasm_to_ffi(func, &self.f.ret_ty);
                }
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
