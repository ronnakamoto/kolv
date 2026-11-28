//! Safe MIR-to-LLVM-IR lowering emitting TPDE-legal, `noalias`-annotated opaque-pointer IR.

use std::fmt::Write as _;

use kolv_hir::{BinaryOp, UnaryOp};
use kolv_mir::{
    BlockId, InstKind, LocalKind, LocalSlot, MirExternFn, MirFn, MirInst, MirModule,
    ParamOwnership, Terminator, ValueId, local_kind_of,
};
use kolv_rt_core::RC_MAX;
use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::LlvmCodegenError;
use crate::attributes::{
    LlvmTy, ModuleLayouts, llvm_ffi_ir_for, llvm_ty_for, param_attrs_with_layouts, ty_head_name,
};

const IMMORTAL_HEADER_BITS: i64 = (3_u64 << 62 | 1).cast_signed();

#[derive(Default)]
struct HelperNeeds {
    drops: FxHashSet<String>,
    pod_drops: FxHashMap<String, (u32, u32)>,
    closure_drops: FxHashMap<String, Vec<Ty>>,
    dyn_drop: bool,
    c_thunks: FxHashMap<String, (Vec<Ty>, Ty)>,
}

#[derive(Debug)]
enum IntrinsicResult {
    NotIntrinsic,
    Void,
    Value(String, LlvmTy),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RuntimeSym {
    KolvAlloc,
    KolvFree,
    KolvRcIncLocal,
    KolvRcDecLocal,
    KolvRcIncAtomic,
    KolvRcDecAtomic,
    KolvCowAlloc,
    KolvCowDetachIfShared,
    KolvCowFree,
    KolvHandlerPush,
    KolvHandlerPop,
    LlvmTrap,
    LlvmSqrtF64,
    KolvAllocCount,
    KolvResetAllocCount,
    KolvAssertEqInt,
    KolvAssertTrue,
    KolvPrintln,
    KolvCliArgc,
    KolvCliArgEq,
}

impl RuntimeSym {
    const fn declaration(self) -> &'static str {
        match self {
            Self::KolvAlloc => "declare ptr @kolv_alloc(i64, i64)",
            Self::KolvFree => "declare void @kolv_free(ptr, i64, i64)",
            Self::KolvRcIncLocal => "declare void @kolv_rc_inc_local(ptr)",
            Self::KolvRcDecLocal => "declare i1 @kolv_rc_dec_local(ptr)",
            Self::KolvRcIncAtomic => "declare void @kolv_rc_inc_atomic(ptr)",
            Self::KolvRcDecAtomic => "declare i1 @kolv_rc_dec_atomic(ptr)",
            Self::KolvCowAlloc => "declare ptr @kolv_cow_alloc(i64, i64, i64, i8)",
            Self::KolvCowDetachIfShared => {
                "declare ptr @kolv_cow_detach_if_shared(ptr, i64, i64, ptr)"
            }
            Self::KolvCowFree => "declare void @kolv_cow_free(ptr, i64, i64)",
            Self::KolvHandlerPush => "declare void @kolv_handler_push(i64, ptr)",
            Self::KolvHandlerPop => "declare i1 @kolv_handler_pop(i64)",
            Self::LlvmTrap => "declare void @llvm.trap() cold noreturn nounwind",
            Self::LlvmSqrtF64 => {
                "declare double @llvm.sqrt.f64(double) nounwind speculatable willreturn"
            }
            Self::KolvAllocCount => "declare i64 @kolv_alloc_count()",
            Self::KolvResetAllocCount => "declare void @kolv_reset_alloc_count()",
            Self::KolvAssertEqInt => "declare void @kolv_rt_assert_eq_int(i64, i64)",
            Self::KolvAssertTrue => "declare void @kolv_rt_assert_true(i64)",
            Self::KolvPrintln => "declare void @kolv_rt_println(ptr)",
            Self::KolvCliArgc => "declare i64 @kolv_rt_cli_argc()",
            Self::KolvCliArgEq => "declare i64 @kolv_rt_cli_arg_eq(i64, ptr)",
        }
    }
}

/// Lowers `mir` into textual opaque-pointer LLVM IR with Tree-Borrows pointer attributes.
///
/// External runtime symbols are declared strictly on demand so pure numerical modules
/// never reference `kolv-rt-sched` functions.
pub fn emit_llvm_ir(
    module_name: &str,
    mir: &MirModule,
    target_triple: Option<&str>,
) -> Result<String, LlvmCodegenError> {
    let layouts = ModuleLayouts::from_mir(mir);
    let local_fns: FxHashMap<&str, &MirFn> =
        mir.functions.iter().map(|f| (f.name.as_str(), f)).collect();
    let extern_fns: FxHashMap<&str, &MirExternFn> = mir
        .extern_fns
        .iter()
        .map(|e| (e.name.as_str(), e))
        .collect();

    let mut used_syms: FxHashSet<RuntimeSym> = FxHashSet::default();
    let mut helpers = HelperNeeds::default();
    let mut bodies = String::new();
    let mut md_state = MdState {
        next_id: 5,
        defs: String::new(),
    };

    for f in &mir.functions {
        emit_fn(
            f,
            mir,
            &layouts,
            &local_fns,
            &extern_fns,
            &mut used_syms,
            &mut helpers,
            &mut md_state,
            &mut bodies,
        )?;
        bodies.push('\n');
    }

    let mut vtable_defs = String::new();
    emit_vtable_globals(mir, &layouts, &local_fns, &mut helpers, &mut vtable_defs);

    emit_all_llvm_helpers(
        mir,
        &layouts,
        &local_fns,
        &mut helpers,
        &mut used_syms,
        &mut bodies,
    );

    let mut header = String::new();
    let _ = writeln!(header, "source_filename = \"{module_name}\"");
    if let Some(triple) = target_triple {
        let _ = writeln!(header, "target triple = \"{triple}\"");
    }
    header.push('\n');

    emit_str_globals(&mut header, &mir.strings);
    header.push_str(&vtable_defs);

    let mut seen_extern_syms = FxHashSet::default();
    for ext in &mir.extern_fns {
        if !seen_extern_syms.insert(ext.symbol.as_str()) {
            continue;
        }
        let ps: Vec<&str> = ext
            .params
            .iter()
            .map(|(_, pty)| {
                if ext.is_c_abi {
                    llvm_ffi_ir_for(pty)
                } else {
                    match llvm_ty_for(pty) {
                        LlvmTy::Void => LlvmTy::I64,
                        t => t,
                    }
                    .as_value_ir()
                }
            })
            .collect();
        let ret = if ext.uses_dps || ext.ret_ty == Ty::Unit {
            "void"
        } else if ext.is_c_abi {
            llvm_ffi_ir_for(&ext.ret_ty)
        } else {
            llvm_ty_for(&ext.ret_ty).as_ir()
        };
        let _ = writeln!(
            header,
            "declare {ret} @\"{}\"({})",
            ext.symbol,
            ps.join(", ")
        );
    }

    let mut ordered: Vec<_> = used_syms.into_iter().collect();
    ordered.sort_by_key(|s| s.declaration());
    for sym in ordered {
        let _ = writeln!(header, "{}", sym.declaration());
    }
    if !header.ends_with("\n\n") {
        header.push('\n');
    }
    header.push_str(&bodies);
    if bodies.contains("!tbaa") {
        header.push_str(
            "!0 = !{!\"Kolv TBAA\"}\n!3 = !{!\"kolv_hdr\", !0, i64 0}\n!4 = !{!\"kolv_elem\", !0, i64 0}\n!1 = !{!3, !3, i64 0}\n!2 = !{!4, !4, i64 0}\n",
        );
    }
    if !md_state.defs.is_empty() {
        header.push_str(&md_state.defs);
    }
    Ok(header)
}

fn emit_vtable_globals(
    mir: &MirModule,
    layouts: &ModuleLayouts,
    local_fns: &FxHashMap<&str, &MirFn>,
    helpers: &mut HelperNeeds,
    out: &mut String,
) {
    let mut emitted = FxHashSet::default();
    for vt in &mir.vtables {
        if vt.concrete_ty == "<trait-object>" {
            continue;
        }
        let key = (vt.concrete_ty.clone(), vt.trait_name.clone());
        if !emitted.insert(key) {
            continue;
        }
        let vsym = vtable_symbol_name(&vt.concrete_ty, &vt.trait_name);
        let (drop_expr, sz, al) = if let Some(c) = layouts.repr_c_layout(&vt.concrete_ty) {
            let psym = pod_drop_symbol_name(&vt.concrete_ty);
            helpers
                .pod_drops
                .insert(vt.concrete_ty.clone(), (c.size.max(1), c.align.max(1)));
            (
                format!("ptr @{psym}"),
                u64::from(c.size.max(1)),
                u64::from(c.align.max(1)),
            )
        } else if mir.structs.contains_key(&vt.concrete_ty)
            || mir.enums.contains_key(&vt.concrete_ty)
        {
            helpers.drops.insert(vt.concrete_ty.clone());
            let dsym = drop_symbol_name(&vt.concrete_ty);
            let bytes = if let Some(fs) = mir.structs.get(&vt.concrete_ty) {
                8 + fs.len() * 8
            } else {
                layouts.enum_cell_size(&vt.concrete_ty)
            };
            (
                format!("ptr @{dsym}"),
                u64::try_from(bytes).unwrap_or(16),
                8,
            )
        } else {
            ("ptr null".to_owned(), 8, 8)
        };

        let mut field_tys = vec!["ptr", "i64", "i64"];
        let mut field_vals = vec![drop_expr, format!("i64 {sz}"), format!("i64 {al}")];
        for m in &vt.methods {
            field_tys.push("ptr");
            let mkey = format!("{}.{m}", vt.concrete_ty);
            if let Some(tf) = local_fns.get(mkey.as_str()) {
                let lsym = tf.export_symbol.as_deref().unwrap_or(&tf.name);
                field_vals.push(format!("ptr @\"{lsym}\""));
            } else {
                field_vals.push("ptr null".to_owned());
            }
        }
        let _ = writeln!(
            out,
            "@\"{vsym}\" = private unnamed_addr constant {{ {} }} {{ {} }}, align 8",
            field_tys.join(", "),
            field_vals.join(", ")
        );
    }
    if !emitted.is_empty() {
        out.push('\n');
    }
}

fn emit_str_globals(out: &mut String, strings: &[String]) {
    for (idx, s) in strings.iter().enumerate() {
        let bytes = s.as_bytes();
        let len = bytes.len();
        let total_arr = len + 1;
        let mut hex = String::with_capacity(total_arr * 3);
        for &b in bytes {
            let _ = write!(hex, "\\{b:02X}");
        }
        hex.push_str("\\00");
        let _ = writeln!(
            out,
            "@.str.{idx} = private unnamed_addr constant {{ i64, i64, i64, [{total_arr} x i8] }} {{ i64 {IMMORTAL_HEADER_BITS}, i64 {len}, i64 {len}, [{total_arr} x i8] c\"{hex}\" }}, align 8"
        );
    }
    if !strings.is_empty() {
        out.push('\n');
    }
}

struct MdState {
    next_id: usize,
    defs: String,
}

impl MdState {
    fn alloc_md(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
}

fn is_fixed_view_ty(ty: &Ty) -> bool {
    matches!(
        ty_head_name(ty),
        Some("Slice" | "ArrowArrayView" | "ArrowDeviceArray" | "ArrowStream" | "DlPackTensor")
    )
}

fn collect_hoistable_slice_params(f: &MirFn) -> Vec<(usize, LocalSlot, ParamOwnership)> {
    let mut reassigned = FxHashSet::default();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let InstKind::StoreLocal(slot, _) = inst.kind {
                reassigned.insert(slot);
            }
        }
    }
    f.params
        .iter()
        .enumerate()
        .filter_map(|(idx, p)| {
            if is_fixed_view_ty(&p.ty)
                && matches!(
                    p.ownership,
                    ParamOwnership::BorrowIn | ParamOwnership::BorrowInout
                )
                && !reassigned.contains(&p.slot)
            {
                Some((idx, p.slot, p.ownership))
            } else {
                None
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn emit_fn(
    f: &MirFn,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    local_fns: &FxHashMap<&str, &MirFn>,
    extern_fns: &FxHashMap<&str, &MirExternFn>,
    used_syms: &mut FxHashSet<RuntimeSym>,
    helpers: &mut HelperNeeds,
    md_state: &mut MdState,
    out: &mut String,
) -> Result<(), LlvmCodegenError> {
    let is_c_export = f.export_symbol.is_some();
    let ret_ir = if f.uses_dps || f.ret_ty == Ty::Unit {
        "void"
    } else if is_c_export {
        llvm_ffi_ir_for(&f.ret_ty)
    } else {
        llvm_ty_for(&f.ret_ty).as_ir()
    };
    let mut param_sig = Vec::with_capacity(f.params.len());
    for (idx, p) in f.params.iter().enumerate() {
        let p_ir = if is_c_export {
            llvm_ffi_ir_for(&p.ty)
        } else {
            llvm_ty_for(&p.ty).as_value_ir()
        };
        let attrs = param_attrs_with_layouts(layouts, p.ownership, &p.ty);
        param_sig.push(format!("{p_ir}{attrs} %p{idx}"));
    }
    let link_name = f.export_symbol.as_deref().unwrap_or(&f.name);
    let linkage = if f.is_closure {
        "define internal"
    } else {
        "define"
    };
    let _ = writeln!(
        out,
        "{linkage} {ret_ir} @\"{link_name}\"({}) {{",
        param_sig.join(", ")
    );
    let _ = writeln!(out, "fn_entry:");

    let mut emitter = FnEmitter::new(
        f, mir, layouts, local_fns, extern_fns, used_syms, helpers, md_state, out,
    );
    emitter.emit_entry_allocas();
    for bid in compute_rpo(f) {
        emitter.emit_block(&f.blocks[bid.0 as usize])?;
    }
    let _ = writeln!(out, "}}");
    Ok(())
}

struct FnEmitter<'a> {
    f: &'a MirFn,
    mir: &'a MirModule,
    layouts: &'a ModuleLayouts,
    local_fns: &'a FxHashMap<&'a str, &'a MirFn>,
    extern_fns: &'a FxHashMap<&'a str, &'a MirExternFn>,
    used_syms: &'a mut FxHashSet<RuntimeSym>,
    helpers: &'a mut HelperNeeds,
    md_state: &'a mut MdState,
    out: &'a mut String,
    local_ptrs: FxHashMap<LocalSlot, (String, LlvmTy)>,
    bparam_ptrs: FxHashMap<ValueId, (String, LlvmTy)>,
    values: FxHashMap<ValueId, (String, LlvmTy)>,
    proj_addrs: FxHashMap<ValueId, (String, String)>,
    loaded_from_slot: FxHashMap<ValueId, String>,
    direct_make_closures: FxHashMap<ValueId, String>,
    slot_direct_closures: FxHashMap<LocalSlot, Option<String>>,
    non_esc_closure_cells: FxHashMap<ValueId, String>,
    repr_c_alloc_cells: FxHashMap<ValueId, (String, u32)>,
    idx_pod_cells: FxHashMap<ValueId, (String, u32)>,
    slot_buf_cache: FxHashMap<LocalSlot, (String, String, String)>,
    val_buf_cache: FxHashMap<ValueId, (String, String, String)>,
    tmp_seq: usize,
    lbl_seq: usize,
}

impl<'a> FnEmitter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        f: &'a MirFn,
        mir: &'a MirModule,
        layouts: &'a ModuleLayouts,
        local_fns: &'a FxHashMap<&'a str, &'a MirFn>,
        extern_fns: &'a FxHashMap<&'a str, &'a MirExternFn>,
        used_syms: &'a mut FxHashSet<RuntimeSym>,
        helpers: &'a mut HelperNeeds,
        md_state: &'a mut MdState,
        out: &'a mut String,
    ) -> Self {
        Self {
            f,
            mir,
            layouts,
            local_fns,
            extern_fns,
            used_syms,
            helpers,
            md_state,
            out,
            local_ptrs: FxHashMap::default(),
            bparam_ptrs: FxHashMap::default(),
            values: FxHashMap::default(),
            proj_addrs: FxHashMap::default(),
            loaded_from_slot: FxHashMap::default(),
            direct_make_closures: FxHashMap::default(),
            slot_direct_closures: FxHashMap::default(),
            non_esc_closure_cells: FxHashMap::default(),
            repr_c_alloc_cells: FxHashMap::default(),
            idx_pod_cells: FxHashMap::default(),
            slot_buf_cache: FxHashMap::default(),
            val_buf_cache: FxHashMap::default(),
            tmp_seq: 0,
            lbl_seq: 0,
        }
    }

    fn fresh_tmp(&mut self) -> String {
        let id = self.tmp_seq;
        self.tmp_seq += 1;
        format!("%t{id}")
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_seq;
        self.lbl_seq += 1;
        format!("{prefix}_{id}")
    }

    fn emit_str_const_ptr(&self, idx: u32) -> String {
        if (idx as usize) < self.mir.strings.len() {
            format!("@.str.{idx}")
        } else {
            "null".to_owned()
        }
    }

    fn val(&self, id: ValueId) -> Result<(String, LlvmTy), LlvmCodegenError> {
        self.values
            .get(&id)
            .cloned()
            .ok_or_else(|| LlvmCodegenError::Lower(format!("undefined SSA value {id}")))
    }

    fn coerce(&mut self, expr: String, from: LlvmTy, to: LlvmTy) -> String {
        let from_v = from.as_value_ir();
        let to_v = to.as_value_ir();
        if from_v == to_v {
            return expr;
        }
        let tmp = self.fresh_tmp();
        match (from, to) {
            (LlvmTy::I64 | LlvmTy::Void, LlvmTy::Ptr) => {
                let _ = writeln!(self.out, "  {tmp} = inttoptr i64 {expr} to ptr");
            }
            (LlvmTy::Ptr, LlvmTy::I64 | LlvmTy::Void) => {
                let _ = writeln!(self.out, "  {tmp} = ptrtoint ptr {expr} to i64");
            }
            (LlvmTy::I64, LlvmTy::F64) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast i64 {expr} to double");
            }
            (LlvmTy::F64, LlvmTy::I64) => {
                let _ = writeln!(self.out, "  {tmp} = bitcast double {expr} to i64");
            }
            (LlvmTy::I64, LlvmTy::F32) => {
                let d = self.fresh_tmp();
                let _ = writeln!(self.out, "  {d} = bitcast i64 {expr} to double");
                let _ = writeln!(self.out, "  {tmp} = fptrunc double {d} to float");
            }
            (LlvmTy::F32, LlvmTy::F64) => {
                let _ = writeln!(self.out, "  {tmp} = fpext float {expr} to double");
            }
            (LlvmTy::F64, LlvmTy::F32) => {
                let _ = writeln!(self.out, "  {tmp} = fptrunc double {expr} to float");
            }
            _ => return expr,
        }
        tmp
    }

    fn emit_entry_allocas(&mut self) {
        for info in &self.f.locals {
            let lty = match llvm_ty_for(&info.ty) {
                LlvmTy::Void => LlvmTy::I64,
                t => t,
            };
            let ptr = format!("%slot_{}", info.slot.0);
            let _ = writeln!(self.out, "  {ptr} = alloca {}, align 8", lty.as_value_ir());
            let _ = writeln!(
                self.out,
                "  store {} {}, ptr {ptr}, align 8",
                lty.as_value_ir(),
                zero_lit(lty)
            );
            self.local_ptrs.insert(info.slot, (ptr, lty));
        }

        for bb in &self.f.blocks {
            for (vid, ty) in &bb.params {
                let lty = match llvm_ty_for(ty) {
                    LlvmTy::Void => LlvmTy::I64,
                    t => t,
                };
                let ptr = format!("%bp_{}", vid.0);
                let _ = writeln!(self.out, "  {ptr} = alloca {}, align 8", lty.as_value_ir());
                self.bparam_ptrs.insert(*vid, (ptr, lty));
            }
        }

        let is_c_export = self.f.export_symbol.is_some();
        for (idx, p) in self.f.params.iter().enumerate() {
            if let Some((slot_ptr, slot_ty)) = self.local_ptrs.get(&p.slot).cloned() {
                let raw = format!("%p{idx}");
                let coerced = if is_c_export {
                    self.coerce_from_ffi(raw, &p.ty, slot_ty)
                } else {
                    let pty = llvm_ty_for(&p.ty);
                    self.coerce(raw, pty, slot_ty)
                };
                let _ = writeln!(
                    self.out,
                    "  store {} {coerced}, ptr {slot_ptr}, align 8",
                    slot_ty.as_value_ir()
                );
            }
        }
        for bb in &self.f.blocks {
            for inst in &bb.insts {
                let Some(res_vid) = inst.result else {
                    continue;
                };
                match &inst.kind {
                    InstKind::MakeClosure {
                        is_esc: false,
                        captures,
                        ..
                    } => {
                        let bytes = 24 + captures.len() * 8;
                        let cell = format!("%clos_{}", res_vid.0);
                        let _ = writeln!(self.out, "  {cell} = alloca [{bytes} x i8], align 8");
                        self.non_esc_closure_cells.insert(res_vid, cell);
                    }
                    InstKind::AllocStruct { name, .. } => {
                        if let Some(c) = self.layouts.repr_c_layout(name) {
                            let sz = c.size.max(1);
                            let al = c.align.max(1);
                            let cell = format!("%pod_alloc_{}", res_vid.0);
                            let _ = writeln!(self.out, "  {cell} = alloca [{sz} x i8], align {al}");
                            self.repr_c_alloc_cells.insert(res_vid, (cell, sz));
                        }
                    }
                    InstKind::IndexProj { .. } => {
                        if let Some(sname) = ty_head_name(&inst.ty)
                            && let Some(c) = self.layouts.repr_c_layout(sname)
                        {
                            let sz = c.size.max(1);
                            let al = c.align.max(1);
                            let cell = format!("%pod_idx_{}", res_vid.0);
                            let _ = writeln!(self.out, "  {cell} = alloca [{sz} x i8], align {al}");
                            self.idx_pod_cells.insert(res_vid, (cell, sz));
                        }
                    }
                    _ => {}
                }
            }
        }

        self.hoist_slice_param_headers();
        let _ = writeln!(self.out, "  br label %bb{}", self.f.entry.0);
    }

    fn coerce_from_ffi(&mut self, expr: String, semantic_ty: &Ty, to: LlvmTy) -> String {
        let converted = match semantic_ty {
            Ty::Bool | Ty::U8 => {
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = zext i8 {expr} to i64");
                (tmp, LlvmTy::I64)
            }
            Ty::I8 => {
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = sext i8 {expr} to i64");
                (tmp, LlvmTy::I64)
            }
            Ty::U16 => {
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = zext i16 {expr} to i64");
                (tmp, LlvmTy::I64)
            }
            Ty::I16 => {
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = sext i16 {expr} to i64");
                (tmp, LlvmTy::I64)
            }
            Ty::U32 => {
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = zext i32 {expr} to i64");
                (tmp, LlvmTy::I64)
            }
            Ty::I32 => {
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = sext i32 {expr} to i64");
                (tmp, LlvmTy::I64)
            }
            _ => {
                let lty = llvm_ty_for(semantic_ty);
                (
                    expr,
                    if lty == LlvmTy::Void {
                        LlvmTy::I64
                    } else {
                        lty
                    },
                )
            }
        };
        self.coerce(converted.0, converted.1, to)
    }

    fn coerce_to_ffi(&mut self, expr: String, from: LlvmTy, semantic_ty: &Ty) -> String {
        match semantic_ty {
            Ty::Bool | Ty::U8 | Ty::I8 => {
                let iv = self.coerce(expr, from, LlvmTy::I64);
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = trunc i64 {iv} to i8");
                tmp
            }
            Ty::U16 | Ty::I16 => {
                let iv = self.coerce(expr, from, LlvmTy::I64);
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = trunc i64 {iv} to i16");
                tmp
            }
            Ty::U32 | Ty::I32 => {
                let iv = self.coerce(expr, from, LlvmTy::I64);
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = trunc i64 {iv} to i32");
                tmp
            }
            _ => {
                let lty = llvm_ty_for(semantic_ty);
                let to = if lty == LlvmTy::Void {
                    LlvmTy::I64
                } else {
                    lty
                };
                self.coerce(expr, from, to)
            }
        }
    }

    fn hoist_slice_param_headers(&mut self) {
        let hoistable = collect_hoistable_slice_params(self.f);
        if hoistable.is_empty() {
            return;
        }
        let alias_suffixes = self.build_slice_alias_suffixes(&hoistable);
        for ((idx, slot, _), alias_suffix) in hoistable.into_iter().zip(alias_suffixes) {
            let param_name = format!("%p{idx}");
            let (data_ptr, len) = self.emit_buf_ptr_len(&param_name);
            self.slot_buf_cache
                .insert(slot, (data_ptr, len, alias_suffix));
        }
    }

    fn build_slice_alias_suffixes(
        &mut self,
        hoistable: &[(usize, LocalSlot, ParamOwnership)],
    ) -> Vec<String> {
        let has_mut = hoistable
            .iter()
            .any(|(_, _, ow)| *ow == ParamOwnership::BorrowInout);
        if hoistable.len() < 2 || !has_mut {
            return vec![String::new(); hoistable.len()];
        }
        let domain_id = self.md_state.alloc_md();
        let _ = writeln!(
            self.md_state.defs,
            "!{domain_id} = distinct !{{!{domain_id}, !\"kolv_slice_domain\"}}"
        );
        let mut scopes = Vec::with_capacity(hoistable.len());
        let mut lists = Vec::with_capacity(hoistable.len());
        for (idx, _, _) in hoistable {
            let s_id = self.md_state.alloc_md();
            let l_id = self.md_state.alloc_md();
            let _ = writeln!(
                self.md_state.defs,
                "!{s_id} = distinct !{{!{s_id}, !{domain_id}, !\"kolv_slice_p{idx}\"}}"
            );
            let _ = writeln!(self.md_state.defs, "!{l_id} = !{{!{s_id}}}");
            scopes.push(s_id);
            lists.push(l_id);
        }
        let mut out = Vec::with_capacity(hoistable.len());
        for (pos, (_, _, ow)) in hoistable.iter().enumerate() {
            let other: Vec<String> = hoistable
                .iter()
                .enumerate()
                .filter_map(|(j, (_, _, other_ow))| {
                    if j == pos {
                        return None;
                    }
                    if *ow == ParamOwnership::BorrowInout
                        || *other_ow == ParamOwnership::BorrowInout
                    {
                        Some(format!("!{}", scopes[j]))
                    } else {
                        None
                    }
                })
                .collect();
            let l_id = lists[pos];
            if other.is_empty() {
                out.push(format!(", !alias.scope !{l_id}"));
            } else {
                let n_id = self.md_state.alloc_md();
                let _ = writeln!(self.md_state.defs, "!{n_id} = !{{{}}}", other.join(", "));
                out.push(format!(", !alias.scope !{l_id}, !noalias !{n_id}"));
            }
        }
        out
    }

    fn emit_block(&mut self, bb: &kolv_mir::MirBlock) -> Result<(), LlvmCodegenError> {
        let _ = writeln!(self.out, "bb{}:", bb.id.0);
        for &(vid, _) in &bb.params {
            if let Some((bp_ptr, bp_ty)) = self.bparam_ptrs.get(&vid).cloned() {
                let dst = format!("%v{}", vid.0);
                let _ = writeln!(
                    self.out,
                    "  {dst} = load {}, ptr {bp_ptr}, align 8",
                    bp_ty.as_value_ir()
                );
                self.values.insert(vid, (dst, bp_ty));
            }
        }
        for inst in &bb.insts {
            self.emit_inst(inst)?;
        }
        self.emit_term(&bb.term)
    }

    #[allow(clippy::too_many_lines)]
    fn emit_inst(&mut self, inst: &MirInst) -> Result<(), LlvmCodegenError> {
        let res = match &inst.kind {
            InstKind::ConstInt(n) => Some((n.to_string(), LlvmTy::I64)),
            InstKind::ConstFloat(bits) => Some(if inst.ty == Ty::F32 {
                #[allow(clippy::cast_possible_truncation)]
                let v = f64::from_bits(*bits) as f32;
                (format!("0x{:016X}", f64::from(v).to_bits()), LlvmTy::F32)
            } else {
                (format!("0x{bits:016X}"), LlvmTy::F64)
            }),
            InstKind::ConstBool(b) => Some((i64::from(*b).to_string(), LlvmTy::I64)),
            InstKind::ConstStr(idx) => Some((self.emit_str_const_ptr(*idx), LlvmTy::Ptr)),
            InstKind::ConstUnit => Some(("0".to_owned(), LlvmTy::I64)),
            InstKind::AddrOfLocal(slot) => {
                let (ptr, _) = self
                    .local_ptrs
                    .get(slot)
                    .cloned()
                    .ok_or_else(|| LlvmCodegenError::Lower(format!("unknown slot {slot:?}")))?;
                Some((ptr, LlvmTy::Ptr))
            }
            InstKind::MakeClosure {
                fn_name,
                is_esc,
                captures,
            } => Some(self.emit_make_closure(fn_name, *is_esc, captures, inst.result)?),
            InstKind::ClosureEnvLoad { env, index, by_ref } => {
                Some(self.emit_closure_env_load(*env, *index, *by_ref, &inst.ty)?)
            }
            InstKind::ClosureEnvStore { env, index, value } => {
                self.emit_closure_env_store(*env, *index, *value)?;
                None
            }
            InstKind::MakeDynObject {
                concrete_ty,
                trait_name,
                value,
            } => Some(self.emit_make_dyn_object(concrete_ty, trait_name, *value)?),
            InstKind::Copy(v) => {
                if let Some(vid) = inst.result {
                    if let Some(cached) = self.val_buf_cache.get(v).cloned() {
                        self.val_buf_cache.insert(vid, cached);
                    }
                    if let Some(fn_name) = self.direct_make_closures.get(v).cloned() {
                        self.direct_make_closures.insert(vid, fn_name);
                    }
                }
                Some(self.val(*v)?)
            }
            InstKind::ArenaViewEnter { arena: v } => Some(self.val(*v)?),
            InstKind::LoadLocal(slot) => self.emit_load_local(*slot, inst.result)?,
            InstKind::StoreLocal(slot, vid) => {
                self.emit_store_local(*slot, *vid)?;
                None
            }
            InstKind::Unary { op, val } => Some(self.emit_unary(*op, *val)?),
            InstKind::Binary { op, lhs, rhs } => Some(self.emit_binary(*op, *lhs, *rhs)?),
            InstKind::FieldProj { base, field, .. } => {
                Some(self.emit_field_proj(*base, field, &inst.ty)?)
            }
            InstKind::IndexProj { base, index, .. } => {
                Some(self.emit_index_proj(*base, *index, &inst.ty, inst.result)?)
            }
            InstKind::DestSlot { ty } => Some(self.emit_dest_slot(ty)),
            InstKind::DestFieldAddr { base, field_offset } => {
                let (b, bt) = self.val(*base)?;
                let bp = self.coerce(b, bt, LlvmTy::Ptr);
                let dst = self.fresh_tmp();
                let off = 16 + i64::from(*field_offset) * 8;
                let _ = writeln!(
                    self.out,
                    "  {dst} = getelementptr inbounds i8, ptr {bp}, i64 {off}"
                );
                Some((dst, LlvmTy::Ptr))
            }
            InstKind::DestLoad(src) => {
                let (s, st) = self.val(*src)?;
                let sp = self.coerce(s, st, LlvmTy::Ptr);
                let out_ty = llvm_ty_for(&inst.ty);
                let dst = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {dst} = load {}, ptr {sp}, align 8",
                    out_ty.as_value_ir()
                );
                Some((dst, out_ty))
            }
            InstKind::DestWrite {
                dest,
                field_offset,
                value,
            } => {
                self.emit_dest_write(*dest, *field_offset, *value)?;
                None
            }
            other => self.emit_heap_call_and_runtime(other, &inst.ty, inst.result)?,
        };
        if let Some(vid) = inst.result {
            self.values
                .insert(vid, res.unwrap_or_else(|| ("0".to_owned(), LlvmTy::I64)));
        }
        Ok(())
    }

    fn emit_heap_call_and_runtime(
        &mut self,
        kind: &InstKind,
        res_ty: &Ty,
        res_id: Option<ValueId>,
    ) -> Result<Option<(String, LlvmTy)>, LlvmCodegenError> {
        match kind {
            InstKind::AllocStruct { name, fields } => {
                Ok(Some(self.emit_alloc_struct(name, fields, res_ty, res_id)?))
            }
            InstKind::AllocEnum {
                enum_name,
                variant,
                fields,
            } => Ok(Some(self.emit_alloc_enum(enum_name, variant, fields)?)),
            InstKind::Reset { scrutinee, .. } => Ok(Some(self.emit_reset(*scrutinee)?)),
            InstKind::Reuse {
                token,
                enum_name,
                variant,
                fields,
            } => Ok(Some(self.emit_reuse(*token, enum_name, variant, fields)?)),
            InstKind::CallDirect { callee, args } => self.emit_call_direct(callee, args, res_ty),
            InstKind::CallClosure { callee, args } => self.emit_call_closure(*callee, args, res_ty),
            InstKind::CallDynTrait {
                trait_name,
                method,
                receiver,
                args,
            } => self.emit_call_dyn(trait_name, method, *receiver, args, res_ty),
            InstKind::BoundsCheck { container, index } => {
                self.emit_bounds_check(*container, *index)?;
                Ok(None)
            }
            InstKind::DisjointIndexCheck { idx_a, idx_b, .. } => {
                self.emit_disjoint_check(*idx_a, *idx_b)?;
                Ok(None)
            }
            InstKind::RcIncLocal(v) => {
                self.emit_rc_call(RuntimeSym::KolvRcIncLocal, *v)?;
                Ok(None)
            }
            InstKind::RcDecLocal(v) => {
                self.emit_rc_dec_local(*v)?;
                Ok(None)
            }
            InstKind::RcIncAtomic(v) => {
                self.emit_rc_call(RuntimeSym::KolvRcIncAtomic, *v)?;
                Ok(None)
            }
            InstKind::RcDecAtomic(v) => {
                let (pv, pt) = self.val(*v)?;
                let pp = self.coerce(pv, pt, LlvmTy::Ptr);
                self.used_syms.insert(RuntimeSym::KolvRcDecAtomic);
                let tmp = self.fresh_tmp();
                let _ = writeln!(self.out, "  {tmp} = call i1 @kolv_rc_dec_atomic(ptr {pp})");
                Ok(None)
            }
            InstKind::CowEnsureUnique { container }
            | InstKind::DetachIfShared { value: container } => {
                self.emit_cow_detach(*container)?;
                Ok(None)
            }
            InstKind::LexicalHandlerPush { name, value } => {
                let (pv, pt) = self.val(*value)?;
                let pp = self.coerce(pv, pt, LlvmTy::Ptr);
                self.used_syms.insert(RuntimeSym::KolvHandlerPush);
                let _ = writeln!(
                    self.out,
                    "  call void @kolv_handler_push(i64 {}, ptr {pp})",
                    fnv1a_64(name)
                );
                Ok(None)
            }
            InstKind::LexicalHandlerPop { name } => {
                self.used_syms.insert(RuntimeSym::KolvHandlerPop);
                let tmp = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {tmp} = call i1 @kolv_handler_pop(i64 {})",
                    fnv1a_64(name)
                );
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn emit_load_local(
        &mut self,
        slot: LocalSlot,
        res_id: Option<ValueId>,
    ) -> Result<Option<(String, LlvmTy)>, LlvmCodegenError> {
        let (ptr, lty) = self
            .local_ptrs
            .get(&slot)
            .cloned()
            .ok_or_else(|| LlvmCodegenError::Lower(format!("unknown slot {slot:?}")))?;
        let dst = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {dst} = load {}, ptr {ptr}, align 8",
            lty.as_value_ir()
        );
        if let Some(vid) = res_id {
            self.loaded_from_slot.insert(vid, ptr);
            if let Some(cached) = self.slot_buf_cache.get(&slot).cloned() {
                self.val_buf_cache.insert(vid, cached);
            }
            if let Some(Some(fn_name)) = self.slot_direct_closures.get(&slot).cloned() {
                self.direct_make_closures.insert(vid, fn_name);
            }
        }
        Ok(Some((dst, lty)))
    }

    fn emit_store_local(&mut self, slot: LocalSlot, vid: ValueId) -> Result<(), LlvmCodegenError> {
        let (ptr, lty) = self
            .local_ptrs
            .get(&slot)
            .cloned()
            .ok_or_else(|| LlvmCodegenError::Lower(format!("unknown slot {slot:?}")))?;
        let next_fn = self.direct_make_closures.get(&vid).cloned();
        match (self.slot_direct_closures.get(&slot).cloned(), next_fn) {
            (None, Some(name)) => {
                self.slot_direct_closures.insert(slot, Some(name));
            }
            (Some(Some(prev)), Some(name)) if prev == name => {}
            _ => {
                self.slot_direct_closures.insert(slot, None);
            }
        }
        let (v, vt) = self.val(vid)?;
        let c = self.coerce(v, vt, lty);
        let _ = writeln!(
            self.out,
            "  store {} {c}, ptr {ptr}, align 8",
            lty.as_value_ir()
        );
        Ok(())
    }

    fn emit_unary(
        &mut self,
        op: UnaryOp,
        val_id: ValueId,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let (v, ty) = self.val(val_id)?;
        let dst = self.fresh_tmp();
        match op {
            UnaryOp::Neg if ty == LlvmTy::F64 || ty == LlvmTy::F32 => {
                let _ = writeln!(self.out, "  {dst} = fneg {} {v}", ty.as_value_ir());
            }
            UnaryOp::Neg => {
                let iv = self.coerce(v, ty, LlvmTy::I64);
                let _ = writeln!(self.out, "  {dst} = sub i64 0, {iv}");
                return Ok((dst, LlvmTy::I64));
            }
            UnaryOp::Not => {
                let iv = self.coerce(v, ty, LlvmTy::I64);
                let _ = writeln!(self.out, "  {dst} = xor i64 {iv}, 1");
                return Ok((dst, LlvmTy::I64));
            }
            UnaryOp::Take => return Ok((v, ty)),
        }
        Ok((dst, ty))
    }

    fn emit_binary(
        &mut self,
        op: BinaryOp,
        lhs_id: ValueId,
        rhs_id: ValueId,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let (lhs, lty) = self.val(lhs_id)?;
        let (raw_rhs, rty) = self.val(rhs_id)?;
        let rhs = self.coerce(raw_rhs, rty, lty);
        let dst = self.fresh_tmp();
        if lty == LlvmTy::F64 || lty == LlvmTy::F32 {
            let fty = lty.as_value_ir();
            return Ok(match op {
                BinaryOp::Add => {
                    let _ = writeln!(self.out, "  {dst} = fadd {fty} {lhs}, {rhs}");
                    (dst, lty)
                }
                BinaryOp::Sub => {
                    let _ = writeln!(self.out, "  {dst} = fsub {fty} {lhs}, {rhs}");
                    (dst, lty)
                }
                BinaryOp::Mul => {
                    let _ = writeln!(self.out, "  {dst} = fmul {fty} {lhs}, {rhs}");
                    (dst, lty)
                }
                BinaryOp::Div => {
                    let _ = writeln!(self.out, "  {dst} = fdiv {fty} {lhs}, {rhs}");
                    (dst, lty)
                }
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge => {
                    let pred = match op {
                        BinaryOp::Eq => "oeq",
                        BinaryOp::Ne => "one",
                        BinaryOp::Lt => "olt",
                        BinaryOp::Le => "ole",
                        BinaryOp::Gt => "ogt",
                        _ => "oge",
                    };
                    let b = self.fresh_tmp();
                    let _ = writeln!(self.out, "  {b} = fcmp {pred} {fty} {lhs}, {rhs}");
                    let _ = writeln!(self.out, "  {dst} = zext i1 {b} to i64");
                    (dst, LlvmTy::I64)
                }
                BinaryOp::Rem | BinaryOp::And | BinaryOp::Or => (lhs, lty),
            });
        }

        let lhs_i = self.coerce(lhs, lty, LlvmTy::I64);
        let rhs_i = self.coerce(rhs, lty, LlvmTy::I64);
        match op {
            BinaryOp::Add => {
                let _ = writeln!(self.out, "  {dst} = add nsw i64 {lhs_i}, {rhs_i}");
            }
            BinaryOp::Sub => {
                let _ = writeln!(self.out, "  {dst} = sub nsw i64 {lhs_i}, {rhs_i}");
            }
            BinaryOp::Mul => {
                let _ = writeln!(self.out, "  {dst} = mul nsw i64 {lhs_i}, {rhs_i}");
            }
            BinaryOp::Div => {
                let _ = writeln!(self.out, "  {dst} = sdiv i64 {lhs_i}, {rhs_i}");
            }
            BinaryOp::Rem => {
                let _ = writeln!(self.out, "  {dst} = srem i64 {lhs_i}, {rhs_i}");
            }
            BinaryOp::And => {
                let _ = writeln!(self.out, "  {dst} = and i64 {lhs_i}, {rhs_i}");
            }
            BinaryOp::Or => {
                let _ = writeln!(self.out, "  {dst} = or i64 {lhs_i}, {rhs_i}");
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                let pred = match op {
                    BinaryOp::Eq => "eq",
                    BinaryOp::Ne => "ne",
                    BinaryOp::Lt => "slt",
                    BinaryOp::Le => "sle",
                    BinaryOp::Gt => "sgt",
                    _ => "sge",
                };
                let b = self.fresh_tmp();
                let _ = writeln!(self.out, "  {b} = icmp {pred} i64 {lhs_i}, {rhs_i}");
                let _ = writeln!(self.out, "  {dst} = zext i1 {b} to i64");
            }
        }
        Ok((dst, LlvmTy::I64))
    }

    fn emit_buf_ptr_len(&mut self, buf: &str) -> (String, String) {
        let hdr = self.fresh_tmp();
        let sh = self.fresh_tmp();
        let flag = self.fresh_tmp();
        let is_fgn = self.fresh_tmp();
        let p_off8 = self.fresh_tmp();
        let cow_len = self.fresh_tmp();
        let cow_data = self.fresh_tmp();
        let fgn_data = self.fresh_tmp();
        let p_off16 = self.fresh_tmp();
        let fgn_len = self.fresh_tmp();
        let data_ptr = self.fresh_tmp();
        let len = self.fresh_tmp();

        let _ = writeln!(self.out, "  {hdr} = load i64, ptr {buf}, align 8, !tbaa !1");
        let _ = writeln!(self.out, "  {sh} = lshr i64 {hdr}, 56");
        let _ = writeln!(self.out, "  {flag} = and i64 {sh}, 1");
        let _ = writeln!(self.out, "  {is_fgn} = icmp ne i64 {flag}, 0");
        let _ = writeln!(
            self.out,
            "  {p_off8} = getelementptr inbounds i8, ptr {buf}, i64 8"
        );
        let _ = writeln!(
            self.out,
            "  {cow_len} = load i64, ptr {p_off8}, align 8, !tbaa !1"
        );
        let _ = writeln!(
            self.out,
            "  {cow_data} = getelementptr inbounds i8, ptr {buf}, i64 24"
        );
        let _ = writeln!(
            self.out,
            "  {fgn_data} = load ptr, ptr {p_off8}, align 8, !tbaa !1"
        );
        let _ = writeln!(
            self.out,
            "  {p_off16} = getelementptr inbounds i8, ptr {buf}, i64 16"
        );
        let _ = writeln!(
            self.out,
            "  {fgn_len} = load i64, ptr {p_off16}, align 8, !tbaa !1"
        );
        let _ = writeln!(
            self.out,
            "  {data_ptr} = select i1 {is_fgn}, ptr {fgn_data}, ptr {cow_data}"
        );
        let _ = writeln!(
            self.out,
            "  {len} = select i1 {is_fgn}, i64 {fgn_len}, i64 {cow_len}"
        );
        (data_ptr, len)
    }

    fn emit_bounds_check(
        &mut self,
        cont_id: ValueId,
        idx_id: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        let len = if let Some((_, cached_len, _)) = self.val_buf_cache.get(&cont_id).cloned() {
            cached_len
        } else {
            let (buf_v, bt) = self.val(cont_id)?;
            let buf = self.coerce(buf_v, bt, LlvmTy::Ptr);
            self.emit_buf_ptr_len(&buf).1
        };
        let (idx_v, it) = self.val(idx_id)?;
        let idx = self.coerce(idx_v, it, LlvmTy::I64);
        let oob = self.fresh_tmp();
        let trap_lbl = self.fresh_lbl("oob_trap");
        let ok_lbl = self.fresh_lbl("bounds_ok");
        self.used_syms.insert(RuntimeSym::LlvmTrap);
        let _ = writeln!(self.out, "  {oob} = icmp uge i64 {idx}, {len}");
        let _ = writeln!(
            self.out,
            "  br i1 {oob}, label %{trap_lbl}, label %{ok_lbl}"
        );
        let _ = writeln!(self.out, "{trap_lbl}:");
        let _ = writeln!(self.out, "  call void @llvm.trap()");
        let _ = writeln!(self.out, "  unreachable");
        let _ = writeln!(self.out, "{ok_lbl}:");
        Ok(())
    }

    fn emit_disjoint_check(
        &mut self,
        a_id: ValueId,
        b_id: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        let (av, at) = self.val(a_id)?;
        let (bv, bt) = self.val(b_id)?;
        let ai = self.coerce(av, at, LlvmTy::I64);
        let bi = self.coerce(bv, bt, LlvmTy::I64);
        let eq = self.fresh_tmp();
        let trap_lbl = self.fresh_lbl("disj_trap");
        let ok_lbl = self.fresh_lbl("disj_ok");
        self.used_syms.insert(RuntimeSym::LlvmTrap);
        let _ = writeln!(self.out, "  {eq} = icmp eq i64 {ai}, {bi}");
        let _ = writeln!(self.out, "  br i1 {eq}, label %{trap_lbl}, label %{ok_lbl}");
        let _ = writeln!(self.out, "{trap_lbl}:");
        let _ = writeln!(self.out, "  call void @llvm.trap()");
        let _ = writeln!(self.out, "  unreachable");
        let _ = writeln!(self.out, "{ok_lbl}:");
        Ok(())
    }

    fn emit_llvm_zero_bytes(&mut self, ptr: &str, size: u32) {
        let mut off = 0u32;
        while off < size {
            let rem = size - off;
            let wp = if off == 0 {
                ptr.to_owned()
            } else {
                let p = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {p} = getelementptr inbounds i8, ptr {ptr}, i64 {off}"
                );
                p
            };
            if rem >= 8 {
                let _ = writeln!(self.out, "  store i64 0, ptr {wp}, align 1");
                off += 8;
            } else if rem >= 4 {
                let _ = writeln!(self.out, "  store i32 0, ptr {wp}, align 1");
                off += 4;
            } else if rem >= 2 {
                let _ = writeln!(self.out, "  store i16 0, ptr {wp}, align 1");
                off += 2;
            } else {
                let _ = writeln!(self.out, "  store i8 0, ptr {wp}, align 1");
                off += 1;
            }
        }
    }

    fn emit_llvm_byte_copy(&mut self, dst: &str, src: &str, size: u32, alias_suffix: Option<&str>) {
        let tbaa = alias_suffix
            .map(|s| format!(", !tbaa !2{s}"))
            .unwrap_or_default();
        if size <= 128 {
            let mut off = 0u32;
            while off < size {
                let rem = size - off;
                let sp = if off == 0 {
                    src.to_owned()
                } else {
                    let p = self.fresh_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {p} = getelementptr inbounds i8, ptr {src}, i64 {off}"
                    );
                    p
                };
                let dp = if off == 0 {
                    dst.to_owned()
                } else {
                    let p = self.fresh_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {p} = getelementptr inbounds i8, ptr {dst}, i64 {off}"
                    );
                    p
                };
                let v = self.fresh_tmp();
                if rem >= 8 {
                    let _ = writeln!(self.out, "  {v} = load i64, ptr {sp}, align 1");
                    let _ = writeln!(self.out, "  store i64 {v}, ptr {dp}, align 1{tbaa}");
                    off += 8;
                } else if rem >= 4 {
                    let _ = writeln!(self.out, "  {v} = load i32, ptr {sp}, align 1");
                    let _ = writeln!(self.out, "  store i32 {v}, ptr {dp}, align 1{tbaa}");
                    off += 4;
                } else if rem >= 2 {
                    let _ = writeln!(self.out, "  {v} = load i16, ptr {sp}, align 1");
                    let _ = writeln!(self.out, "  store i16 {v}, ptr {dp}, align 1{tbaa}");
                    off += 2;
                } else {
                    let _ = writeln!(self.out, "  {v} = load i8, ptr {sp}, align 1");
                    let _ = writeln!(self.out, "  store i8 {v}, ptr {dp}, align 1{tbaa}");
                    off += 1;
                }
            }
            return;
        }
        let len_tmp = size.to_string();
        self.emit_llvm_dynamic_byte_copy(dst, src, &len_tmp, alias_suffix);
    }

    fn emit_llvm_dynamic_byte_copy(
        &mut self,
        dst: &str,
        src: &str,
        byte_len: &str,
        alias_suffix: Option<&str>,
    ) {
        let tbaa = alias_suffix
            .map(|s| format!(", !tbaa !2{s}"))
            .unwrap_or_default();
        let entry_lbl = self.fresh_lbl("bc_entry");
        let cond_lbl = self.fresh_lbl("bc_cond");
        let body_lbl = self.fresh_lbl("bc_body");
        let done_lbl = self.fresh_lbl("bc_done");
        let _ = writeln!(self.out, "  br label %{entry_lbl}");
        let _ = writeln!(self.out, "{entry_lbl}:");
        let _ = writeln!(self.out, "  br label %{cond_lbl}");
        let _ = writeln!(self.out, "{cond_lbl}:");
        let idx = self.fresh_tmp();
        let next_idx = self.fresh_tmp();
        let has_more = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {idx} = phi i64 [ 0, %{entry_lbl} ], [ {next_idx}, %{body_lbl} ]"
        );
        let _ = writeln!(self.out, "  {has_more} = icmp ult i64 {idx}, {byte_len}");
        let _ = writeln!(
            self.out,
            "  br i1 {has_more}, label %{body_lbl}, label %{done_lbl}"
        );
        let _ = writeln!(self.out, "{body_lbl}:");
        let sp = self.fresh_tmp();
        let dp = self.fresh_tmp();
        let b = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {sp} = getelementptr inbounds i8, ptr {src}, i64 {idx}"
        );
        let _ = writeln!(
            self.out,
            "  {dp} = getelementptr inbounds i8, ptr {dst}, i64 {idx}"
        );
        let _ = writeln!(self.out, "  {b} = load i8, ptr {sp}, align 1");
        let _ = writeln!(self.out, "  store i8 {b}, ptr {dp}, align 1{tbaa}");
        let _ = writeln!(self.out, "  {next_idx} = add i64 {idx}, 1");
        let _ = writeln!(self.out, "  br label %{cond_lbl}");
        let _ = writeln!(self.out, "{done_lbl}:");
    }

    fn emit_llvm_scalar_load(
        &mut self,
        ptr: &str,
        ty: &Ty,
        align: u32,
        alias_suffix: Option<&str>,
    ) -> (String, LlvmTy) {
        let tbaa = alias_suffix
            .map(|s| format!(", !tbaa !2{s}"))
            .unwrap_or_default();
        let al = align.max(1);
        let dst = self.fresh_tmp();
        match ty {
            Ty::Unit | Ty::Bool | Ty::U8 => {
                let raw = self.fresh_tmp();
                let _ = writeln!(self.out, "  {raw} = load i8, ptr {ptr}, align 1{tbaa}");
                let _ = writeln!(self.out, "  {dst} = zext i8 {raw} to i64");
                (dst, LlvmTy::I64)
            }
            Ty::I8 => {
                let raw = self.fresh_tmp();
                let _ = writeln!(self.out, "  {raw} = load i8, ptr {ptr}, align 1{tbaa}");
                let _ = writeln!(self.out, "  {dst} = sext i8 {raw} to i64");
                (dst, LlvmTy::I64)
            }
            Ty::U16 => {
                let raw = self.fresh_tmp();
                let _ = writeln!(self.out, "  {raw} = load i16, ptr {ptr}, align {al}{tbaa}");
                let _ = writeln!(self.out, "  {dst} = zext i16 {raw} to i64");
                (dst, LlvmTy::I64)
            }
            Ty::I16 => {
                let raw = self.fresh_tmp();
                let _ = writeln!(self.out, "  {raw} = load i16, ptr {ptr}, align {al}{tbaa}");
                let _ = writeln!(self.out, "  {dst} = sext i16 {raw} to i64");
                (dst, LlvmTy::I64)
            }
            Ty::U32 => {
                let raw = self.fresh_tmp();
                let _ = writeln!(self.out, "  {raw} = load i32, ptr {ptr}, align {al}{tbaa}");
                let _ = writeln!(self.out, "  {dst} = zext i32 {raw} to i64");
                (dst, LlvmTy::I64)
            }
            Ty::I32 => {
                let raw = self.fresh_tmp();
                let _ = writeln!(self.out, "  {raw} = load i32, ptr {ptr}, align {al}{tbaa}");
                let _ = writeln!(self.out, "  {dst} = sext i32 {raw} to i64");
                (dst, LlvmTy::I64)
            }
            _ => {
                let out_ty = match llvm_ty_for(ty) {
                    LlvmTy::Void => LlvmTy::I64,
                    t => t,
                };
                let _ = writeln!(
                    self.out,
                    "  {dst} = load {}, ptr {ptr}, align {al}{tbaa}",
                    out_ty.as_value_ir()
                );
                (dst, out_ty)
            }
        }
    }

    fn emit_llvm_typed_store(
        &mut self,
        ptr: &str,
        val_id: ValueId,
        ty: &Ty,
        align: u32,
        alias_suffix: Option<&str>,
    ) -> Result<(), LlvmCodegenError> {
        let (v, vt) = self.val(val_id)?;
        if let Some(sname) = ty_head_name(ty)
            && let Some(c) = self.layouts.repr_c_layout(sname).cloned()
        {
            let vp = self.coerce(v, vt, LlvmTy::Ptr);
            self.emit_llvm_byte_copy(ptr, &vp, c.size, alias_suffix);
            return Ok(());
        }
        let tbaa = alias_suffix
            .map(|s| format!(", !tbaa !2{s}"))
            .unwrap_or_default();
        let al = align.max(1);
        match ty {
            Ty::Unit | Ty::Bool | Ty::U8 | Ty::I8 => {
                let vi = self.coerce(v, vt, LlvmTy::I64);
                let r = self.fresh_tmp();
                let _ = writeln!(self.out, "  {r} = trunc i64 {vi} to i8");
                let _ = writeln!(self.out, "  store i8 {r}, ptr {ptr}, align 1{tbaa}");
            }
            Ty::U16 | Ty::I16 => {
                let vi = self.coerce(v, vt, LlvmTy::I64);
                let r = self.fresh_tmp();
                let _ = writeln!(self.out, "  {r} = trunc i64 {vi} to i16");
                let _ = writeln!(self.out, "  store i16 {r}, ptr {ptr}, align {al}{tbaa}");
            }
            Ty::U32 | Ty::I32 => {
                let vi = self.coerce(v, vt, LlvmTy::I64);
                let r = self.fresh_tmp();
                let _ = writeln!(self.out, "  {r} = trunc i64 {vi} to i32");
                let _ = writeln!(self.out, "  store i32 {r}, ptr {ptr}, align {al}{tbaa}");
            }
            _ => {
                let target = match llvm_ty_for(ty) {
                    LlvmTy::Void => LlvmTy::I64,
                    t => t,
                };
                let c = self.coerce(v, vt, target);
                let _ = writeln!(
                    self.out,
                    "  store {} {c}, ptr {ptr}, align {al}{tbaa}",
                    target.as_value_ir()
                );
            }
        }
        Ok(())
    }

    fn emit_field_proj(
        &mut self,
        base_id: ValueId,
        field: &str,
        ty: &Ty,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let (bv, bt) = self.val(base_id)?;
        let bp = self.coerce(bv, bt, LlvmTy::Ptr);
        let base_ty = self.f.value_ty(base_id);
        if let Some(bname) = ty_head_name(base_ty)
            && let Some(fl) = self
                .layouts
                .repr_c_layout(bname)
                .and_then(|c| c.fields.iter().find(|f| f.name == field).cloned())
        {
            let p = if fl.offset == 0 {
                bp
            } else {
                let tmp = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {tmp} = getelementptr inbounds i8, ptr {bp}, i64 {}",
                    fl.offset
                );
                tmp
            };
            if let Some(sub_name) = ty_head_name(&fl.ty)
                && self.layouts.repr_c_layout(sub_name).is_some()
            {
                return Ok((p, LlvmTy::Ptr));
            }
            return Ok(self.emit_llvm_scalar_load(&p, &fl.ty, fl.align, None));
        }

        let off = self.layouts.field_byte_offset(base_ty, field);
        let p = self.fresh_tmp();
        let dst = self.fresh_tmp();
        let out_ty = match llvm_ty_for(ty) {
            LlvmTy::Void => LlvmTy::I64,
            t => t,
        };
        let _ = writeln!(
            self.out,
            "  {p} = getelementptr inbounds i8, ptr {bp}, i64 {off}"
        );
        let _ = writeln!(
            self.out,
            "  {dst} = load {}, ptr {p}, align 8",
            out_ty.as_value_ir()
        );
        Ok((dst, out_ty))
    }

    fn emit_index_proj(
        &mut self,
        base_id: ValueId,
        idx_id: ValueId,
        ty: &Ty,
        res_id: Option<ValueId>,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let (iv, it) = self.val(idx_id)?;
        let idx = self.coerce(iv, it, LlvmTy::I64);
        let (data_ptr, alias_suffix) =
            if let Some((dp, _, suffix)) = self.val_buf_cache.get(&base_id).cloned() {
                (dp, suffix)
            } else {
                let (bv, bt) = self.val(base_id)?;
                let buf = self.coerce(bv, bt, LlvmTy::Ptr);
                (self.emit_buf_ptr_len(&buf).0, String::new())
            };
        let (stride, align) = self.layouts.elem_layout(ty);
        let elem_addr = self.fresh_tmp();
        let elem_ir = llvm_ty_for(ty);
        if let Some(sname) = ty_head_name(ty)
            && let Some(c) = self.layouts.repr_c_layout(sname).cloned()
        {
            let boff = self.fresh_tmp();
            let _ = writeln!(self.out, "  {boff} = mul i64 {idx}, {}", c.size);
            let _ = writeln!(
                self.out,
                "  {elem_addr} = getelementptr inbounds i8, ptr {data_ptr}, i64 {boff}"
            );
            if let Some(vid) = res_id {
                self.proj_addrs
                    .insert(vid, (elem_addr.clone(), alias_suffix.clone()));
                if let Some((pod_cell, sz)) = self.idx_pod_cells.get(&vid).cloned() {
                    self.emit_llvm_byte_copy(&pod_cell, &elem_addr, sz, None);
                    return Ok((pod_cell, LlvmTy::Ptr));
                }
            }
            return Ok((elem_addr, LlvmTy::Ptr));
        }

        match stride {
            1 => {
                let _ = writeln!(
                    self.out,
                    "  {elem_addr} = getelementptr inbounds i8, ptr {data_ptr}, i64 {idx}"
                );
            }
            2 => {
                let _ = writeln!(
                    self.out,
                    "  {elem_addr} = getelementptr inbounds i16, ptr {data_ptr}, i64 {idx}"
                );
            }
            4 if elem_ir == LlvmTy::F32 => {
                let _ = writeln!(
                    self.out,
                    "  {elem_addr} = getelementptr inbounds float, ptr {data_ptr}, i64 {idx}"
                );
            }
            4 => {
                let _ = writeln!(
                    self.out,
                    "  {elem_addr} = getelementptr inbounds i32, ptr {data_ptr}, i64 {idx}"
                );
            }
            _ if elem_ir == LlvmTy::F64 => {
                let _ = writeln!(
                    self.out,
                    "  {elem_addr} = getelementptr inbounds double, ptr {data_ptr}, i64 {idx}"
                );
            }
            _ => {
                let _ = writeln!(
                    self.out,
                    "  {elem_addr} = getelementptr inbounds i64, ptr {data_ptr}, i64 {idx}"
                );
            }
        }
        if let Some(vid) = res_id {
            self.proj_addrs
                .insert(vid, (elem_addr.clone(), alias_suffix.clone()));
        }
        Ok(self.emit_llvm_scalar_load(
            &elem_addr,
            ty,
            u32::try_from(align).unwrap_or(8),
            Some(&alias_suffix),
        ))
    }

    fn emit_dest_slot(&mut self, ty: &Ty) -> (String, LlvmTy) {
        let slot = self.fresh_tmp();
        if let Some(sname) = ty_head_name(ty)
            && let Some(c) = self.layouts.repr_c_layout(sname)
        {
            let bytes = c.size.max(1);
            let al = c.align.max(1);
            let _ = writeln!(self.out, "  {slot} = alloca [{bytes} x i8], align {al}");
            self.emit_llvm_zero_bytes(&slot, bytes);
        } else if let Some(sname) = ty_head_name(ty)
            && self.layouts.is_struct_ty(ty)
        {
            let bytes = 8 + self.layouts.struct_field_count(sname) * 8;
            let _ = writeln!(self.out, "  {slot} = alloca [{bytes} x i8], align 8");
            let _ = writeln!(
                self.out,
                "  store i64 {IMMORTAL_HEADER_BITS}, ptr {slot}, align 8"
            );
        } else {
            let _ = writeln!(self.out, "  {slot} = alloca i64, align 8");
        }
        (slot, LlvmTy::Ptr)
    }

    fn emit_dest_write(
        &mut self,
        dest_id: ValueId,
        field_offset: u32,
        val_id: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        if let Some((elem_addr, alias_suffix)) = self.proj_addrs.get(&dest_id).cloned() {
            let ety = self.f.value_ty(val_id);
            let (_, eal) = self.layouts.elem_layout(ety);
            return self.emit_llvm_typed_store(
                &elem_addr,
                val_id,
                ety,
                u32::try_from(eal).unwrap_or(8),
                Some(&alias_suffix),
            );
        }

        let (v, vt) = self.val(val_id)?;
        let (dv, dt) = self.val(dest_id)?;
        let dest = self.coerce(dv, dt, LlvmTy::Ptr);
        let val_ty = self.f.value_ty(val_id);
        if field_offset == 0
            && let Some(sname) = ty_head_name(val_ty)
            && let Some(c) = self.layouts.repr_c_layout(sname).cloned()
        {
            let vp = self.coerce(v, vt, LlvmTy::Ptr);
            self.emit_llvm_byte_copy(&dest, &vp, c.size, None);
            return Ok(());
        }
        if field_offset == 0
            && let Some(sname) = ty_head_name(val_ty)
            && self.layouts.is_struct_ty(val_ty)
        {
            let vp = self.coerce(v, vt, LlvmTy::Ptr);
            let n = self.layouts.struct_field_count(sname);
            for i in 0..n {
                let off = 8 + i * 8;
                let sp = self.fresh_tmp();
                let dp = self.fresh_tmp();
                let w = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {sp} = getelementptr inbounds i8, ptr {vp}, i64 {off}"
                );
                let _ = writeln!(self.out, "  {w} = load i64, ptr {sp}, align 8");
                let _ = writeln!(
                    self.out,
                    "  {dp} = getelementptr inbounds i8, ptr {dest}, i64 {off}"
                );
                let _ = writeln!(self.out, "  store i64 {w}, ptr {dp}, align 8");
            }
            return Ok(());
        }

        let off = i64::from(field_offset) * 8;
        let wp = if off == 0 {
            dest
        } else {
            let p = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {p} = getelementptr inbounds i8, ptr {dest}, i64 {off}"
            );
            p
        };
        let _ = writeln!(
            self.out,
            "  store {} {v}, ptr {wp}, align 8",
            vt.as_value_ir()
        );
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn emit_alloc_struct(
        &mut self,
        name: &str,
        fields: &[(String, ValueId)],
        res_ty: &Ty,
        res_id: Option<ValueId>,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        if name == "TupleOrList" {
            let elem_ty = match res_ty {
                Ty::Named { name: hn, args }
                    if (hn == "Vec" || hn == "Slice") && args.len() == 1 =>
                {
                    Some(&args[0])
                }
                _ => None,
            };
            let (esz, eal) = elem_ty.map_or((8, 8), |t| self.layouts.elem_layout(t));
            self.used_syms.insert(RuntimeSym::KolvCowAlloc);
            let ptr = self.fresh_tmp();
            let cap = fields.len().max(4);
            let _ = writeln!(
                self.out,
                "  {ptr} = call ptr @kolv_cow_alloc(i64 {cap}, i64 {esz}, i64 {eal}, i8 0)"
            );
            let lp = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {lp} = getelementptr inbounds i8, ptr {ptr}, i64 8"
            );
            let _ = writeln!(self.out, "  store i64 {}, ptr {lp}, align 8", fields.len());
            for (i, (_, fv)) in fields.iter().enumerate() {
                let fp = self.fresh_tmp();
                let off = 24 + i * usize::try_from(esz).unwrap_or(8);
                let _ = writeln!(
                    self.out,
                    "  {fp} = getelementptr inbounds i8, ptr {ptr}, i64 {off}"
                );
                if let Some(et) = elem_ty {
                    self.emit_llvm_typed_store(
                        &fp,
                        *fv,
                        et,
                        u32::try_from(eal).unwrap_or(8),
                        None,
                    )?;
                } else {
                    let (v, vt) = self.val(*fv)?;
                    let _ = writeln!(
                        self.out,
                        "  store {} {v}, ptr {fp}, align 8",
                        vt.as_value_ir()
                    );
                }
            }
            return Ok((ptr, LlvmTy::Ptr));
        }

        if let Some(c) = self.layouts.repr_c_layout(name).cloned() {
            let ptr = if let Some(vid) = res_id
                && let Some((cell, _)) = self.repr_c_alloc_cells.get(&vid).cloned()
            {
                cell
            } else {
                let cell = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {cell} = alloca [{} x i8], align {}",
                    c.size.max(1),
                    c.align.max(1)
                );
                cell
            };
            self.emit_llvm_zero_bytes(&ptr, c.size);
            for (fname, fv) in fields {
                if let Some(fl) = c.fields.iter().find(|f| &f.name == fname) {
                    let fp = if fl.offset == 0 {
                        ptr.clone()
                    } else {
                        let tmp = self.fresh_tmp();
                        let _ = writeln!(
                            self.out,
                            "  {tmp} = getelementptr inbounds i8, ptr {ptr}, i64 {}",
                            fl.offset
                        );
                        tmp
                    };
                    self.emit_llvm_typed_store(&fp, *fv, &fl.ty, fl.align, None)?;
                }
            }
            return Ok((ptr, LlvmTy::Ptr));
        }

        self.used_syms.insert(RuntimeSym::KolvAlloc);
        let n = self.layouts.struct_field_count(name).max(fields.len());
        let ptr = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {ptr} = call ptr @kolv_alloc(i64 {}, i64 8)",
            8 + n * 8
        );
        let _ = writeln!(self.out, "  store i64 1, ptr {ptr}, align 8");
        for (fname, fv) in fields {
            let (v, vt) = self.val(*fv)?;
            let off = self.layouts.struct_field_offset(name, fname);
            let fp = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {fp} = getelementptr inbounds i8, ptr {ptr}, i64 {off}"
            );
            let _ = writeln!(
                self.out,
                "  store {} {v}, ptr {fp}, align 8",
                vt.as_value_ir()
            );
        }
        Ok((ptr, LlvmTy::Ptr))
    }

    fn emit_alloc_enum(
        &mut self,
        enum_name: &str,
        variant: &str,
        fields: &[ValueId],
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        self.used_syms.insert(RuntimeSym::KolvAlloc);
        let cell_size = self.layouts.enum_cell_size(enum_name);
        let tag = self.layouts.enum_tag(enum_name, variant);
        let ptr = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {ptr} = call ptr @kolv_alloc(i64 {cell_size}, i64 8)"
        );
        let _ = writeln!(self.out, "  store i64 1, ptr {ptr}, align 8");
        let tp = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {tp} = getelementptr inbounds i8, ptr {ptr}, i64 8"
        );
        let _ = writeln!(self.out, "  store i64 {tag}, ptr {tp}, align 8");
        for (i, &fv) in fields.iter().enumerate() {
            let (v, vt) = self.val(fv)?;
            let fp = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {fp} = getelementptr inbounds i8, ptr {ptr}, i64 {}",
                16 + i * 8
            );
            let _ = writeln!(
                self.out,
                "  store {} {v}, ptr {fp}, align 8",
                vt.as_value_ir()
            );
        }
        Ok((ptr, LlvmTy::Ptr))
    }

    fn emit_reset(&mut self, scrut_id: ValueId) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let (sv, st) = self.val(scrut_id)?;
        let ptr = self.coerce(sv, st, LlvmTy::Ptr);
        let cell_size = self.layouts.enum_size_for_ty(self.f.value_ty(scrut_id));
        let hdr = self.fresh_tmp();
        let kind = self.fresh_tmp();
        let not_imm = self.fresh_tmp();
        let rc = self.fresh_tmp();
        let is_one = self.fresh_tmp();
        let can_reuse = self.fresh_tmp();
        let slot = self.fresh_tmp();
        let fast_lbl = self.fresh_lbl("reset_fast");
        let slow_lbl = self.fresh_lbl("reset_slow");
        let merge_lbl = self.fresh_lbl("reset_done");
        let fresh = self.fresh_tmp();
        let out_ptr = self.fresh_tmp();

        self.used_syms.insert(RuntimeSym::KolvRcDecLocal);
        self.used_syms.insert(RuntimeSym::KolvAlloc);

        let _ = writeln!(self.out, "  {slot} = alloca ptr, align 8");
        let _ = writeln!(self.out, "  {hdr} = load i64, ptr {ptr}, align 8");
        let _ = writeln!(self.out, "  {kind} = lshr i64 {hdr}, 62");
        let _ = writeln!(self.out, "  {not_imm} = icmp ne i64 {kind}, 3");
        let _ = writeln!(self.out, "  {rc} = and i64 {hdr}, {RC_MAX}");
        let _ = writeln!(self.out, "  {is_one} = icmp eq i64 {rc}, 1");
        let _ = writeln!(self.out, "  {can_reuse} = and i1 {not_imm}, {is_one}");
        let _ = writeln!(
            self.out,
            "  br i1 {can_reuse}, label %{fast_lbl}, label %{slow_lbl}"
        );
        let _ = writeln!(self.out, "{fast_lbl}:");
        let _ = writeln!(self.out, "  store ptr {ptr}, ptr {slot}, align 8");
        let _ = writeln!(self.out, "  br label %{merge_lbl}");
        let _ = writeln!(self.out, "{slow_lbl}:");
        let drop_res = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {drop_res} = call i1 @kolv_rc_dec_local(ptr {ptr})"
        );
        let _ = writeln!(
            self.out,
            "  {fresh} = call ptr @kolv_alloc(i64 {cell_size}, i64 8)"
        );
        let _ = writeln!(self.out, "  store i64 1, ptr {fresh}, align 8");
        let _ = writeln!(self.out, "  store ptr {fresh}, ptr {slot}, align 8");
        let _ = writeln!(self.out, "  br label %{merge_lbl}");
        let _ = writeln!(self.out, "{merge_lbl}:");
        let _ = writeln!(self.out, "  {out_ptr} = load ptr, ptr {slot}, align 8");
        Ok((out_ptr, LlvmTy::Ptr))
    }

    fn emit_reuse(
        &mut self,
        tok_id: ValueId,
        enum_name: &str,
        variant: &str,
        fields: &[ValueId],
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let (tv, tt) = self.val(tok_id)?;
        let tok = self.coerce(tv, tt, LlvmTy::Ptr);
        let tag = self.layouts.enum_tag(enum_name, variant);
        let tp = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {tp} = getelementptr inbounds i8, ptr {tok}, i64 8"
        );
        let _ = writeln!(self.out, "  store i64 {tag}, ptr {tp}, align 8");
        for (i, &fv) in fields.iter().enumerate() {
            let (v, vt) = self.val(fv)?;
            let fp = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {fp} = getelementptr inbounds i8, ptr {tok}, i64 {}",
                16 + i * 8
            );
            let _ = writeln!(
                self.out,
                "  store {} {v}, ptr {fp}, align 8",
                vt.as_value_ir()
            );
        }
        Ok((tok, LlvmTy::Ptr))
    }

    fn emit_rc_call(&mut self, sym: RuntimeSym, vid: ValueId) -> Result<(), LlvmCodegenError> {
        let (v, vt) = self.val(vid)?;
        let pv = self.coerce(v, vt, LlvmTy::Ptr);
        self.used_syms.insert(sym);
        let fn_name = match sym {
            RuntimeSym::KolvRcIncLocal => "kolv_rc_inc_local",
            _ => "kolv_rc_inc_atomic",
        };
        let _ = writeln!(self.out, "  call void @{fn_name}(ptr {pv})");
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn emit_rc_dec_local(&mut self, vid: ValueId) -> Result<(), LlvmCodegenError> {
        let (v, vt) = self.val(vid)?;
        let ptr = self.coerce(v, vt, LlvmTy::Ptr);
        let ty = self.f.value_ty(vid);
        if let Some(sname) = ty_head_name(ty)
            && self.layouts.is_repr_c(sname)
        {
            return Ok(());
        }
        if matches!(ty, Ty::Fn { is_esc: false, .. }) {
            return Ok(());
        }
        if matches!(ty, Ty::DynTrait(_)) {
            self.helpers.dyn_drop = true;
            let _ = writeln!(self.out, "  call void @__kolv_drop_dyn(ptr {ptr})");
            return Ok(());
        }
        if matches!(ty, Ty::Fn { is_esc: true, .. }) {
            self.used_syms.insert(RuntimeSym::KolvRcDecLocal);
            let is_null = self.fresh_tmp();
            let check_lbl = self.fresh_lbl("cls_rc");
            let drop_lbl = self.fresh_lbl("cls_drop");
            let call_lbl = self.fresh_lbl("cls_call");
            let cont_lbl = self.fresh_lbl("cls_cont");
            let _ = writeln!(self.out, "  {is_null} = icmp eq ptr {ptr}, null");
            let _ = writeln!(
                self.out,
                "  br i1 {is_null}, label %{cont_lbl}, label %{check_lbl}"
            );
            let _ = writeln!(self.out, "{check_lbl}:");
            let drop_now = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {drop_now} = call i1 @kolv_rc_dec_local(ptr {ptr})"
            );
            let _ = writeln!(
                self.out,
                "  br i1 {drop_now}, label %{drop_lbl}, label %{cont_lbl}"
            );
            let _ = writeln!(self.out, "{drop_lbl}:");
            let dp = self.fresh_tmp();
            let dfn = self.fresh_tmp();
            let df_null = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {dp} = getelementptr inbounds i8, ptr {ptr}, i64 16"
            );
            let _ = writeln!(self.out, "  {dfn} = load ptr, ptr {dp}, align 8");
            let _ = writeln!(self.out, "  {df_null} = icmp eq ptr {dfn}, null");
            let _ = writeln!(
                self.out,
                "  br i1 {df_null}, label %{cont_lbl}, label %{call_lbl}"
            );
            let _ = writeln!(self.out, "{call_lbl}:");
            let _ = writeln!(self.out, "  call void {dfn}(ptr {ptr})");
            let _ = writeln!(self.out, "  br label %{cont_lbl}");
            let _ = writeln!(self.out, "{cont_lbl}:");
            return Ok(());
        }
        if let Some(sname) = ty_head_name(ty)
            && (self.layouts.is_struct_ty(ty) || self.layouts.is_enum_ty(ty))
            && ty_needs_drop_helper(sname, self.mir)
        {
            self.helpers.drops.insert(sname.to_owned());
            let _ = writeln!(
                self.out,
                "  call void @{}(ptr {ptr})",
                drop_symbol_name(sname)
            );
            return Ok(());
        }
        let lk = local_kind_of(ty, &self.mir.structs);
        self.used_syms.insert(RuntimeSym::KolvRcDecLocal);
        let is_null = self.fresh_tmp();
        let rc_lbl = self.fresh_lbl("rc_chk");
        let free_lbl = self.fresh_lbl("rc_free");
        let cont_lbl = self.fresh_lbl("rc_cont");
        let _ = writeln!(self.out, "  {is_null} = icmp eq ptr {ptr}, null");
        let _ = writeln!(
            self.out,
            "  br i1 {is_null}, label %{cont_lbl}, label %{rc_lbl}"
        );
        let _ = writeln!(self.out, "{rc_lbl}:");
        let drop_now = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {drop_now} = call i1 @kolv_rc_dec_local(ptr {ptr})"
        );
        let _ = writeln!(
            self.out,
            "  br i1 {drop_now}, label %{free_lbl}, label %{cont_lbl}"
        );
        let _ = writeln!(self.out, "{free_lbl}:");
        if lk == LocalKind::CowContainer {
            let elem_ty = match ty {
                Ty::Named { args, .. } if args.len() == 1 => Some(&args[0]),
                _ => None,
            };
            let (esz, eal) = elem_ty.map_or((8, 8), |et| self.layouts.elem_layout(et));
            if let Some(et) = elem_ty
                && field_needs_drop(et, self.mir)
            {
                let len_ptr = self.fresh_tmp();
                let len = self.fresh_tmp();
                let pre_lbl = self.fresh_lbl("vc_pre");
                let loop_hdr_lbl = self.fresh_lbl("vc_cond");
                let body_lbl = self.fresh_lbl("vc_body");
                let done_lbl = self.fresh_lbl("vc_done");
                let _ = writeln!(
                    self.out,
                    "  {len_ptr} = getelementptr inbounds i8, ptr {ptr}, i64 8"
                );
                let _ = writeln!(self.out, "  {len} = load i64, ptr {len_ptr}, align 8");
                let _ = writeln!(self.out, "  br label %{pre_lbl}");
                let _ = writeln!(self.out, "{pre_lbl}:");
                let _ = writeln!(self.out, "  br label %{loop_hdr_lbl}");
                let _ = writeln!(self.out, "{loop_hdr_lbl}:");
                let idx = self.fresh_tmp();
                let next_idx = self.fresh_tmp();
                let more = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {idx} = phi i64 [ 0, %{pre_lbl} ], [ {next_idx}, %{body_lbl} ]"
                );
                let _ = writeln!(self.out, "  {more} = icmp ult i64 {idx}, {len}");
                let _ = writeln!(
                    self.out,
                    "  br i1 {more}, label %{body_lbl}, label %{done_lbl}"
                );
                let _ = writeln!(self.out, "{body_lbl}:");
                let mul_off = self.fresh_tmp();
                let elem_off = self.fresh_tmp();
                let elem_ptr = self.fresh_tmp();
                let _ = writeln!(self.out, "  {mul_off} = mul i64 {idx}, {esz}");
                let _ = writeln!(self.out, "  {elem_off} = add i64 {mul_off}, 24");
                let _ = writeln!(
                    self.out,
                    "  {elem_ptr} = getelementptr inbounds i8, ptr {ptr}, i64 {elem_off}"
                );
                let elem_val = self.fresh_tmp();
                let _ = writeln!(self.out, "  {elem_val} = load ptr, ptr {elem_ptr}, align 8");
                self.emit_rc_drop_ptr(&elem_val, et);
                let _ = writeln!(self.out, "  {next_idx} = add i64 {idx}, 1");
                let _ = writeln!(self.out, "  br label %{loop_hdr_lbl}");
                let _ = writeln!(self.out, "{done_lbl}:");
            }
            self.used_syms.insert(RuntimeSym::KolvCowFree);
            let _ = writeln!(
                self.out,
                "  call void @kolv_cow_free(ptr {ptr}, i64 {esz}, i64 {eal})"
            );
        } else if let Some(sname) = ty_head_name(ty)
            && (self.layouts.is_struct_ty(ty) || self.layouts.is_enum_ty(ty))
        {
            self.used_syms.insert(RuntimeSym::KolvFree);
            let bytes = if self.layouts.is_struct_ty(ty) {
                8 + self.layouts.struct_field_count(sname) * 8
            } else {
                self.layouts.enum_cell_size(sname)
            };
            let _ = writeln!(
                self.out,
                "  call void @kolv_free(ptr {ptr}, i64 {bytes}, i64 8)"
            );
        }
        let _ = writeln!(self.out, "  br label %{cont_lbl}");
        let _ = writeln!(self.out, "{cont_lbl}:");
        Ok(())
    }

    fn emit_esc_closure_drop(&mut self, child_ptr: &str) {
        self.used_syms.insert(RuntimeSym::KolvRcDecLocal);
        let is_null = self.fresh_tmp();
        let rc_lbl = self.fresh_lbl("ce_rc");
        let free_lbl = self.fresh_lbl("ce_free");
        let call_lbl = self.fresh_lbl("ce_call");
        let done_lbl = self.fresh_lbl("ce_done");
        let _ = writeln!(self.out, "  {is_null} = icmp eq ptr {child_ptr}, null");
        let _ = writeln!(
            self.out,
            "  br i1 {is_null}, label %{done_lbl}, label %{rc_lbl}"
        );
        let _ = writeln!(self.out, "{rc_lbl}:");
        let dn = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {dn} = call i1 @kolv_rc_dec_local(ptr {child_ptr})"
        );
        let _ = writeln!(
            self.out,
            "  br i1 {dn}, label %{free_lbl}, label %{done_lbl}"
        );
        let _ = writeln!(self.out, "{free_lbl}:");
        let dp = self.fresh_tmp();
        let dfn = self.fresh_tmp();
        let df_null = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {dp} = getelementptr inbounds i8, ptr {child_ptr}, i64 16"
        );
        let _ = writeln!(self.out, "  {dfn} = load ptr, ptr {dp}, align 8");
        let _ = writeln!(self.out, "  {df_null} = icmp eq ptr {dfn}, null");
        let _ = writeln!(
            self.out,
            "  br i1 {df_null}, label %{done_lbl}, label %{call_lbl}"
        );
        let _ = writeln!(self.out, "{call_lbl}:");
        let _ = writeln!(self.out, "  call void {dfn}(ptr {child_ptr})");
        let _ = writeln!(self.out, "  br label %{done_lbl}");
        let _ = writeln!(self.out, "{done_lbl}:");
    }

    fn emit_rc_drop_ptr(&mut self, child_ptr: &str, fty: &Ty) {
        if let Some(sname) = ty_head_name(fty)
            && self.layouts.is_repr_c(sname)
        {
            return;
        }
        if matches!(fty, Ty::DynTrait(_)) {
            self.helpers.dyn_drop = true;
            let _ = writeln!(self.out, "  call void @__kolv_drop_dyn(ptr {child_ptr})");
            return;
        }
        if matches!(fty, Ty::Fn { is_esc: true, .. }) {
            self.emit_esc_closure_drop(child_ptr);
            return;
        }
        if let Some(child_name) = ty_head_name(fty)
            && (self.layouts.is_struct_ty(fty) || self.layouts.is_enum_ty(fty))
            && ty_needs_drop_helper(child_name, self.mir)
        {
            self.helpers.drops.insert(child_name.to_owned());
            let _ = writeln!(
                self.out,
                "  call void @{}(ptr {child_ptr})",
                drop_symbol_name(child_name)
            );
            return;
        }
        let lk = local_kind_of(fty, &self.mir.structs);
        self.used_syms.insert(RuntimeSym::KolvRcDecLocal);
        let dn = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {dn} = call i1 @kolv_rc_dec_local(ptr {child_ptr})"
        );
        if lk == LocalKind::CowContainer {
            let (esz, eal) = match fty {
                Ty::Named { args, .. } if args.len() == 1 => self.layouts.elem_layout(&args[0]),
                _ => (8, 8),
            };
            self.used_syms.insert(RuntimeSym::KolvCowFree);
            let free_lbl = self.fresh_lbl("vc_ef");
            let cont_lbl = self.fresh_lbl("vc_ec");
            let _ = writeln!(
                self.out,
                "  br i1 {dn}, label %{free_lbl}, label %{cont_lbl}"
            );
            let _ = writeln!(self.out, "{free_lbl}:");
            let _ = writeln!(
                self.out,
                "  call void @kolv_cow_free(ptr {child_ptr}, i64 {esz}, i64 {eal})"
            );
            let _ = writeln!(self.out, "  br label %{cont_lbl}");
            let _ = writeln!(self.out, "{cont_lbl}:");
        } else if let Some(child_name) = ty_head_name(fty)
            && (self.layouts.is_struct_ty(fty) || self.layouts.is_enum_ty(fty))
        {
            self.used_syms.insert(RuntimeSym::KolvFree);
            let bytes = if self.layouts.is_struct_ty(fty) {
                8 + self.layouts.struct_field_count(child_name) * 8
            } else {
                self.layouts.enum_cell_size(child_name)
            };
            let free_lbl = self.fresh_lbl("vc_sf");
            let cont_lbl = self.fresh_lbl("vc_sc");
            let _ = writeln!(
                self.out,
                "  br i1 {dn}, label %{free_lbl}, label %{cont_lbl}"
            );
            let _ = writeln!(self.out, "{free_lbl}:");
            let _ = writeln!(
                self.out,
                "  call void @kolv_free(ptr {child_ptr}, i64 {bytes}, i64 8)"
            );
            let _ = writeln!(self.out, "  br label %{cont_lbl}");
            let _ = writeln!(self.out, "{cont_lbl}:");
        }
    }

    fn emit_cow_detach(&mut self, vid: ValueId) -> Result<(), LlvmCodegenError> {
        let (v, vt) = self.val(vid)?;
        let cur = self.coerce(v, vt, LlvmTy::Ptr);
        let ty = self.f.value_ty(vid);
        let (esz, eal) = match ty {
            Ty::Named { args, .. } if args.len() == 1 => self.layouts.elem_layout(&args[0]),
            _ => (8, 8),
        };
        self.used_syms.insert(RuntimeSym::KolvCowDetachIfShared);
        let new_ptr = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {new_ptr} = call ptr @kolv_cow_detach_if_shared(ptr {cur}, i64 {esz}, i64 {eal}, ptr null)"
        );
        self.values.insert(vid, (new_ptr.clone(), LlvmTy::Ptr));
        if let Some(slot_ptr) = self.loaded_from_slot.get(&vid).cloned() {
            let _ = writeln!(self.out, "  store ptr {new_ptr}, ptr {slot_ptr}, align 8");
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn emit_call_direct(
        &mut self,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<(String, LlvmTy)>, LlvmCodegenError> {
        match self.emit_intrinsic_call(callee, args, ret_ty)? {
            IntrinsicResult::Value(v, ty) => return Ok(Some((v, ty))),
            IntrinsicResult::Void => return Ok(None),
            IntrinsicResult::NotIntrinsic => {}
        }

        if let Some(ext) = self.extern_fns.get(callee).copied() {
            return self.emit_extern_call(ext, args);
        }

        if let Some(target_fn) = self.local_fns.get(callee).copied() {
            let link_name = target_fn
                .export_symbol
                .as_deref()
                .unwrap_or(&target_fn.name);
            let is_c_export = target_fn.export_symbol.is_some();
            let mut rendered_args = Vec::with_capacity(args.len());
            for (i, (_, vid)) in args.iter().enumerate() {
                let (v, vt) = self.val(*vid)?;
                if is_c_export {
                    let pty = target_fn
                        .params
                        .get(i)
                        .map_or_else(|| self.f.value_ty(*vid), |p| &p.ty);
                    let c = self.coerce_to_ffi(v, vt, pty);
                    rendered_args.push(format!("{} {c}", llvm_ffi_ir_for(pty)));
                } else {
                    let expected =
                        target_fn
                            .params
                            .get(i)
                            .map_or(LlvmTy::I64, |p| match llvm_ty_for(&p.ty) {
                                LlvmTy::Void => LlvmTy::I64,
                                t => t,
                            });
                    let c = self.coerce(v, vt, expected);
                    rendered_args.push(format!("{} {c}", expected.as_value_ir()));
                }
            }
            if target_fn.uses_dps || target_fn.ret_ty == Ty::Unit {
                let _ = writeln!(
                    self.out,
                    "  call void @\"{link_name}\"({})",
                    rendered_args.join(", ")
                );
                return Ok(None);
            }
            if is_c_export {
                let r_ir = llvm_ffi_ir_for(&target_fn.ret_ty);
                let raw = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {raw} = call {r_ir} @\"{link_name}\"({})",
                    rendered_args.join(", ")
                );
                let want = llvm_ty_for(&target_fn.ret_ty);
                let conv = self.coerce_from_ffi(raw, &target_fn.ret_ty, want);
                return Ok(Some((conv, want)));
            }
            let rty = llvm_ty_for(&target_fn.ret_ty);
            let dst = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {dst} = call {} @\"{link_name}\"({})",
                rty.as_ir(),
                rendered_args.join(", ")
            );
            return Ok(Some((dst, rty)));
        }

        if callee.starts_with("method::")
            || matches!(callee, "todo" | "len" | "parallel" | "print" | "panic")
        {
            if *ret_ty == Ty::Unit {
                return Ok(None);
            }
            let rty = llvm_ty_for(ret_ty);
            return Ok(Some((zero_lit(rty).to_owned(), rty)));
        }

        Err(LlvmCodegenError::Lower(format!(
            "unresolved call target `{callee}`"
        )))
    }

    fn emit_extern_call(
        &mut self,
        ext: &MirExternFn,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
    ) -> Result<Option<(String, LlvmTy)>, LlvmCodegenError> {
        let mut rendered_args = Vec::with_capacity(args.len());
        if !ext.is_c_abi {
            for (i, (_, vid)) in args.iter().enumerate() {
                let (v, vt) = self.val(*vid)?;
                let expected = ext
                    .params
                    .get(i)
                    .map_or(LlvmTy::I64, |(_, pty)| match llvm_ty_for(pty) {
                        LlvmTy::Void => LlvmTy::I64,
                        t => t,
                    });
                let c = self.coerce(v, vt, expected);
                rendered_args.push(format!("{} {c}", expected.as_value_ir()));
            }
            if ext.uses_dps || ext.ret_ty == Ty::Unit {
                let _ = writeln!(
                    self.out,
                    "  call void @\"{}\"({})",
                    ext.symbol,
                    rendered_args.join(", ")
                );
                return Ok(None);
            }
            let rty = llvm_ty_for(&ext.ret_ty);
            let dst = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {dst} = call {} @\"{}\"({})",
                rty.as_ir(),
                ext.symbol,
                rendered_args.join(", ")
            );
            return Ok(Some((dst, rty)));
        }

        for (i, (_, vid)) in args.iter().enumerate() {
            let pty = ext
                .params
                .get(i)
                .map_or_else(|| self.f.value_ty(*vid), |(_, t)| t);
            if let Ty::Fn {
                params: c_params,
                ret: c_ret,
                ..
            } = pty
                && let Some(fn_name) = self.direct_make_closures.get(vid).cloned()
            {
                let c_ptys: Vec<Ty> = c_params.iter().map(|(_, t)| t.clone()).collect();
                let thunk = c_thunk_symbol_name(&fn_name);
                self.helpers
                    .c_thunks
                    .insert(fn_name, (c_ptys, (**c_ret).clone()));
                rendered_args.push(format!("ptr @{thunk}"));
            } else {
                let (v, vt) = self.val(*vid)?;
                let c = self.coerce_to_ffi(v, vt, pty);
                let ir = llvm_ffi_ir_for(pty);
                rendered_args.push(format!("{ir} {c}"));
            }
        }
        if ext.uses_dps || ext.ret_ty == Ty::Unit {
            let _ = writeln!(
                self.out,
                "  call void @\"{}\"({})",
                ext.symbol,
                rendered_args.join(", ")
            );
            return Ok(None);
        }
        let r_ir = llvm_ffi_ir_for(&ext.ret_ty);
        let raw = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {raw} = call {r_ir} @\"{}\"({})",
            ext.symbol,
            rendered_args.join(", ")
        );
        let want = llvm_ty_for(&ext.ret_ty);
        let conv = self.coerce_from_ffi(raw, &ext.ret_ty, want);
        Ok(Some((conv, want)))
    }

    fn emit_numeric_cast_intrinsic(
        &mut self,
        callee: &str,
        recv: ValueId,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        if matches!(
            callee,
            "method::to_int" | "method::to_i64" | "method::to_u8"
        ) {
            let (rv, rt) = self.val(recv)?;
            if rt == LlvmTy::I64 {
                return Ok((rv, LlvmTy::I64));
            }
            let dst = self.fresh_tmp();
            let src_ir = if rt == LlvmTy::F32 { "float" } else { "double" };
            let _ = writeln!(self.out, "  {dst} = fptosi {src_ir} {rv} to i64");
            return Ok((dst, LlvmTy::I64));
        }

        let target_ty = if callee == "method::to_f32" {
            LlvmTy::F32
        } else {
            LlvmTy::F64
        };
        let (rv, rt) = self.val(recv)?;
        if rt == target_ty {
            return Ok((rv, target_ty));
        }
        let dst = self.fresh_tmp();
        match (rt, target_ty) {
            (LlvmTy::F32, LlvmTy::F64) => {
                let _ = writeln!(self.out, "  {dst} = fpext float {rv} to double");
            }
            (LlvmTy::F64, LlvmTy::F32) => {
                let _ = writeln!(self.out, "  {dst} = fptrunc double {rv} to float");
            }
            _ => {
                let iv = self.coerce(rv, rt, LlvmTy::I64);
                let _ = writeln!(
                    self.out,
                    "  {dst} = sitofp i64 {iv} to {}",
                    target_ty.as_value_ir()
                );
            }
        }
        Ok((dst, target_ty))
    }

    fn emit_intrinsic_call(
        &mut self,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<IntrinsicResult, LlvmCodegenError> {
        if callee == "method::new"
            && let Ty::Named { name, args: targs } = ret_ty
            && name == "Vec"
            && let Some(elem_ty) = targs.first()
        {
            let (esz, eal) = self.layouts.elem_layout(elem_ty);
            self.used_syms.insert(RuntimeSym::KolvCowAlloc);
            let dst = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {dst} = call ptr @kolv_cow_alloc(i64 4, i64 {esz}, i64 {eal}, i8 0)"
            );
            return Ok(IntrinsicResult::Value(dst, LlvmTy::Ptr));
        }

        if callee == "method::push"
            && let (Some((_, recv)), Some((_, elem))) = (args.first(), args.get(1))
        {
            self.emit_cow_push(*recv, *elem)?;
            return Ok(IntrinsicResult::Void);
        }

        if callee == "method::len"
            && let Some((_, recv)) = args.first()
        {
            if let Some((_, cached_len, _)) = self.val_buf_cache.get(recv).cloned() {
                return Ok(IntrinsicResult::Value(cached_len, LlvmTy::I64));
            }
            let (rv, rt) = self.val(*recv)?;
            let buf = self.coerce(rv, rt, LlvmTy::Ptr);
            let (_, len) = self.emit_buf_ptr_len(&buf);
            return Ok(IntrinsicResult::Value(len, LlvmTy::I64));
        }

        if matches!(callee, "method::as_bytes" | "method::as_slice")
            && let Some((_, recv)) = args.first()
        {
            let (rv, rt) = self.val(*recv)?;
            let ptr = self.coerce(rv, rt, LlvmTy::Ptr);
            return Ok(IntrinsicResult::Value(ptr, LlvmTy::Ptr));
        }

        if matches!(callee, "sqrt" | "method::sqrt")
            && let Some((_, arg)) = args.first()
        {
            let (v, vt) = self.val(*arg)?;
            let fv = self.coerce(v, vt, LlvmTy::F64);
            self.used_syms.insert(RuntimeSym::LlvmSqrtF64);
            let dst = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {dst} = call double @llvm.sqrt.f64(double {fv})"
            );
            return Ok(IntrinsicResult::Value(dst, LlvmTy::F64));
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
            let (dst, ty) = self.emit_numeric_cast_intrinsic(callee, *recv)?;
            return Ok(IntrinsicResult::Value(dst, ty));
        }

        let bit_op = match callee {
            "bit_shl" => Some("shl"),
            "bit_shr" => Some("lshr"),
            "bit_and" => Some("and"),
            "bit_or" => Some("or"),
            "bit_xor" => Some("xor"),
            _ => None,
        };
        if let Some(op) = bit_op
            && let (Some((_, lhs_id)), Some((_, rhs_id))) = (args.first(), args.get(1))
        {
            let (lv, lt) = self.val(*lhs_id)?;
            let (rv, rt) = self.val(*rhs_id)?;
            let li = self.coerce(lv, lt, LlvmTy::I64);
            let ri = self.coerce(rv, rt, LlvmTy::I64);
            let dst = self.fresh_tmp();
            let _ = writeln!(self.out, "  {dst} = {op} i64 {li}, {ri}");
            return Ok(IntrinsicResult::Value(dst, LlvmTy::I64));
        }

        if callee == "free_cell"
            && let Some((_, arg_id)) = args.first()
        {
            let (av, at) = self.val(*arg_id)?;
            let ptr = self.coerce(av, at, LlvmTy::Ptr);
            let cell_size = self.layouts.enum_size_for_ty(self.f.value_ty(*arg_id));
            self.used_syms.insert(RuntimeSym::KolvFree);
            let _ = writeln!(
                self.out,
                "  call void @kolv_free(ptr {ptr}, i64 {cell_size}, i64 8)"
            );
            return Ok(IntrinsicResult::Void);
        }

        self.emit_runtime_hook_intrinsic(callee, args)
    }

    fn emit_runtime_hook_intrinsic(
        &mut self,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
    ) -> Result<IntrinsicResult, LlvmCodegenError> {
        match callee {
            "alloc_count" => {
                self.used_syms.insert(RuntimeSym::KolvAllocCount);
                let dst = self.fresh_tmp();
                let _ = writeln!(self.out, "  {dst} = call i64 @kolv_alloc_count()");
                Ok(IntrinsicResult::Value(dst, LlvmTy::I64))
            }
            "reset_alloc_count" => {
                self.used_syms.insert(RuntimeSym::KolvResetAllocCount);
                let _ = writeln!(self.out, "  call void @kolv_reset_alloc_count()");
                Ok(IntrinsicResult::Void)
            }
            "assert_eq_int" => {
                if let (Some((_, a_id)), Some((_, e_id))) = (args.first(), args.get(1)) {
                    let (av, at) = self.val(*a_id)?;
                    let (ev, et) = self.val(*e_id)?;
                    let ai = self.coerce(av, at, LlvmTy::I64);
                    let ei = self.coerce(ev, et, LlvmTy::I64);
                    self.used_syms.insert(RuntimeSym::KolvAssertEqInt);
                    let _ = writeln!(
                        self.out,
                        "  call void @kolv_rt_assert_eq_int(i64 {ai}, i64 {ei})"
                    );
                }
                Ok(IntrinsicResult::Void)
            }
            "assert_true" => {
                if let Some((_, c_id)) = args.first() {
                    let (cv, ct) = self.val(*c_id)?;
                    let ci = self.coerce(cv, ct, LlvmTy::I64);
                    self.used_syms.insert(RuntimeSym::KolvAssertTrue);
                    let _ = writeln!(self.out, "  call void @kolv_rt_assert_true(i64 {ci})");
                }
                Ok(IntrinsicResult::Void)
            }
            "println" => {
                if let Some((_, m_id)) = args.first() {
                    let (mv, mt) = self.val(*m_id)?;
                    let mp = self.coerce(mv, mt, LlvmTy::Ptr);
                    self.used_syms.insert(RuntimeSym::KolvPrintln);
                    let _ = writeln!(self.out, "  call void @kolv_rt_println(ptr {mp})");
                }
                Ok(IntrinsicResult::Void)
            }
            "cli_argc" => {
                self.used_syms.insert(RuntimeSym::KolvCliArgc);
                let dst = self.fresh_tmp();
                let _ = writeln!(self.out, "  {dst} = call i64 @kolv_rt_cli_argc()");
                Ok(IntrinsicResult::Value(dst, LlvmTy::I64))
            }
            "cli_arg_eq" => {
                if let (Some((_, i_id)), Some((_, s_id))) = (args.first(), args.get(1)) {
                    let (iv, it) = self.val(*i_id)?;
                    let (sv, st) = self.val(*s_id)?;
                    let ii = self.coerce(iv, it, LlvmTy::I64);
                    let sp = self.coerce(sv, st, LlvmTy::Ptr);
                    self.used_syms.insert(RuntimeSym::KolvCliArgEq);
                    let dst = self.fresh_tmp();
                    let _ = writeln!(
                        self.out,
                        "  {dst} = call i64 @kolv_rt_cli_arg_eq(i64 {ii}, ptr {sp})"
                    );
                    return Ok(IntrinsicResult::Value(dst, LlvmTy::I64));
                }
                Ok(IntrinsicResult::Value("0".to_owned(), LlvmTy::I64))
            }
            _ => Ok(IntrinsicResult::NotIntrinsic),
        }
    }

    fn emit_cow_ensure_cap(
        &mut self,
        vec_ptr: &str,
        len: &str,
        cap: &str,
        esz: i64,
        eal: i64,
    ) -> String {
        let chk_lbl = self.fresh_lbl("push_chk");
        let grow_lbl = self.fresh_lbl("push_grow");
        let grow_done_lbl = self.fresh_lbl("push_gdone");
        let cont_lbl = self.fresh_lbl("push_cont");

        let _ = writeln!(self.out, "  br label %{chk_lbl}");
        let _ = writeln!(self.out, "{chk_lbl}:");
        let need_grow = self.fresh_tmp();
        let _ = writeln!(self.out, "  {need_grow} = icmp uge i64 {len}, {cap}");
        let _ = writeln!(
            self.out,
            "  br i1 {need_grow}, label %{grow_lbl}, label %{cont_lbl}"
        );
        let _ = writeln!(self.out, "{grow_lbl}:");
        let dbl = self.fresh_tmp();
        let is_small = self.fresh_tmp();
        let new_cap = self.fresh_tmp();
        let new_vec = self.fresh_tmp();
        let _ = writeln!(self.out, "  {dbl} = mul i64 {cap}, 2");
        let _ = writeln!(self.out, "  {is_small} = icmp ult i64 {dbl}, 4");
        let _ = writeln!(
            self.out,
            "  {new_cap} = select i1 {is_small}, i64 4, i64 {dbl}"
        );
        self.used_syms.insert(RuntimeSym::KolvCowAlloc);
        self.used_syms.insert(RuntimeSym::KolvCowFree);
        let _ = writeln!(
            self.out,
            "  {new_vec} = call ptr @kolv_cow_alloc(i64 {new_cap}, i64 {esz}, i64 {eal}, i8 0)"
        );
        let nlp = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {nlp} = getelementptr inbounds i8, ptr {new_vec}, i64 8"
        );
        let _ = writeln!(self.out, "  store i64 {len}, ptr {nlp}, align 8");
        let src_data = self.fresh_tmp();
        let dst_data = self.fresh_tmp();
        let copy_bytes = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {src_data} = getelementptr inbounds i8, ptr {vec_ptr}, i64 24"
        );
        let _ = writeln!(
            self.out,
            "  {dst_data} = getelementptr inbounds i8, ptr {new_vec}, i64 24"
        );
        let _ = writeln!(self.out, "  {copy_bytes} = mul i64 {len}, {esz}");
        self.emit_llvm_dynamic_byte_copy(&dst_data, &src_data, &copy_bytes, None);
        let _ = writeln!(
            self.out,
            "  call void @kolv_cow_free(ptr {vec_ptr}, i64 {esz}, i64 {eal})"
        );
        let _ = writeln!(self.out, "  br label %{grow_done_lbl}");
        let _ = writeln!(self.out, "{grow_done_lbl}:");
        let _ = writeln!(self.out, "  br label %{cont_lbl}");
        let _ = writeln!(self.out, "{cont_lbl}:");
        let cur = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {cur} = phi ptr [ {vec_ptr}, %{chk_lbl} ], [ {new_vec}, %{grow_done_lbl} ]"
        );
        cur
    }

    fn emit_cow_push(&mut self, recv: ValueId, elem: ValueId) -> Result<(), LlvmCodegenError> {
        let elem_ty = match self.f.value_ty(recv) {
            Ty::Named { name, args } if name == "Vec" && args.len() == 1 => args[0].clone(),
            _ => self.f.value_ty(elem).clone(),
        };
        let (esz, eal) = self.layouts.elem_layout(&elem_ty);
        let (rv, rt) = self.val(recv)?;
        let vec_ptr = self.coerce(rv, rt, LlvmTy::Ptr);
        let lp = self.fresh_tmp();
        let cp = self.fresh_tmp();
        let len = self.fresh_tmp();
        let cap = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {lp} = getelementptr inbounds i8, ptr {vec_ptr}, i64 8"
        );
        let _ = writeln!(self.out, "  {len} = load i64, ptr {lp}, align 8");
        let _ = writeln!(
            self.out,
            "  {cp} = getelementptr inbounds i8, ptr {vec_ptr}, i64 16"
        );
        let _ = writeln!(self.out, "  {cap} = load i64, ptr {cp}, align 8");

        let cur = self.emit_cow_ensure_cap(&vec_ptr, &len, &cap, esz, eal);
        let boff = self.fresh_tmp();
        let doff = self.fresh_tmp();
        let elem_ptr = self.fresh_tmp();
        let _ = writeln!(self.out, "  {boff} = mul i64 {len}, {esz}");
        let _ = writeln!(self.out, "  {doff} = add i64 {boff}, 24");
        let _ = writeln!(
            self.out,
            "  {elem_ptr} = getelementptr inbounds i8, ptr {cur}, i64 {doff}"
        );
        self.emit_llvm_typed_store(
            &elem_ptr,
            elem,
            &elem_ty,
            u32::try_from(eal).unwrap_or(8),
            None,
        )?;
        let new_len = self.fresh_tmp();
        let cur_lp = self.fresh_tmp();
        let _ = writeln!(self.out, "  {new_len} = add i64 {len}, 1");
        let _ = writeln!(
            self.out,
            "  {cur_lp} = getelementptr inbounds i8, ptr {cur}, i64 8"
        );
        let _ = writeln!(self.out, "  store i64 {new_len}, ptr {cur_lp}, align 8");
        self.values.insert(recv, (cur.clone(), LlvmTy::Ptr));
        if let Some(slot_ptr) = self.loaded_from_slot.get(&recv).cloned() {
            let _ = writeln!(self.out, "  store ptr {cur}, ptr {slot_ptr}, align 8");
        }
        Ok(())
    }

    fn emit_make_closure(
        &mut self,
        fn_name: &str,
        is_esc: bool,
        captures: &[ValueId],
        res_id: Option<ValueId>,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let cell = if !is_esc
            && let Some(vid) = res_id
            && let Some(stack_cell) = self.non_esc_closure_cells.get(&vid).cloned()
        {
            stack_cell
        } else {
            self.used_syms.insert(RuntimeSym::KolvAlloc);
            let bytes = 24 + captures.len() * 8;
            let ptr = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {ptr} = call ptr @kolv_alloc(i64 {bytes}, i64 8)"
            );
            ptr
        };
        let hdr = if is_esc { 1 } else { IMMORTAL_HEADER_BITS };
        let _ = writeln!(self.out, "  store i64 {hdr}, ptr {cell}, align 8");
        let fn_slot = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {fn_slot} = getelementptr inbounds i8, ptr {cell}, i64 8"
        );
        let _ = writeln!(
            self.out,
            "  store ptr @\"{fn_name}\", ptr {fn_slot}, align 8"
        );
        let df_slot = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {df_slot} = getelementptr inbounds i8, ptr {cell}, i64 16"
        );
        if is_esc {
            let cap_tys: Vec<Ty> = captures
                .iter()
                .map(|cid| self.f.value_ty(*cid).clone())
                .collect();
            self.helpers
                .closure_drops
                .insert(fn_name.to_owned(), cap_tys);
            let dsym = closure_drop_symbol_name(fn_name);
            let _ = writeln!(self.out, "  store ptr @{dsym}, ptr {df_slot}, align 8");
        } else {
            let _ = writeln!(self.out, "  store ptr null, ptr {df_slot}, align 8");
        }
        for (i, cv_id) in captures.iter().enumerate() {
            let (cv, ct) = self.val(*cv_id)?;
            let cp = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {cp} = getelementptr inbounds i8, ptr {cell}, i64 {}",
                24 + i * 8
            );
            let _ = writeln!(
                self.out,
                "  store {} {cv}, ptr {cp}, align 8",
                ct.as_value_ir()
            );
        }
        if captures.is_empty()
            && let Some(vid) = res_id
        {
            self.direct_make_closures.insert(vid, fn_name.to_owned());
        }
        Ok((cell, LlvmTy::Ptr))
    }

    fn emit_closure_env_load(
        &mut self,
        env: ValueId,
        index: u32,
        by_ref: bool,
        ty: &Ty,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let (ev, et) = self.val(env)?;
        let ep = self.coerce(ev, et, LlvmTy::Ptr);
        let off = 24 + u64::from(index) * 8;
        let sp = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {sp} = getelementptr inbounds i8, ptr {ep}, i64 {off}"
        );
        let out_ty = match llvm_ty_for(ty) {
            LlvmTy::Void => LlvmTy::I64,
            t => t,
        };
        let dst = self.fresh_tmp();
        if by_ref {
            let vp = self.fresh_tmp();
            let _ = writeln!(self.out, "  {vp} = load ptr, ptr {sp}, align 8");
            let _ = writeln!(
                self.out,
                "  {dst} = load {}, ptr {vp}, align 8",
                out_ty.as_value_ir()
            );
        } else {
            let _ = writeln!(
                self.out,
                "  {dst} = load {}, ptr {sp}, align 8",
                out_ty.as_value_ir()
            );
        }
        Ok((dst, out_ty))
    }

    fn emit_closure_env_store(
        &mut self,
        env: ValueId,
        index: u32,
        value: ValueId,
    ) -> Result<(), LlvmCodegenError> {
        let (ev, et) = self.val(env)?;
        let ep = self.coerce(ev, et, LlvmTy::Ptr);
        let off = 24 + u64::from(index) * 8;
        let sp = self.fresh_tmp();
        let vp = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {sp} = getelementptr inbounds i8, ptr {ep}, i64 {off}"
        );
        let _ = writeln!(self.out, "  {vp} = load ptr, ptr {sp}, align 8");
        let (v, vt) = self.val(value)?;
        let target = match llvm_ty_for(self.f.value_ty(value)) {
            LlvmTy::Void => LlvmTy::I64,
            t => t,
        };
        let c = self.coerce(v, vt, target);
        let _ = writeln!(
            self.out,
            "  store {} {c}, ptr {vp}, align 8",
            target.as_value_ir()
        );
        Ok(())
    }

    fn emit_call_closure(
        &mut self,
        callee: ValueId,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<(String, LlvmTy)>, LlvmCodegenError> {
        let (cv, ct) = self.val(callee)?;
        let cell = self.coerce(cv, ct, LlvmTy::Ptr);
        let fp_slot = self.fresh_tmp();
        let fn_ptr = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {fp_slot} = getelementptr inbounds i8, ptr {cell}, i64 8"
        );
        let _ = writeln!(self.out, "  {fn_ptr} = load ptr, ptr {fp_slot}, align 8");

        let callee_ty = self.f.value_ty(callee);
        let mut rendered_args = Vec::with_capacity(args.len() + 1);
        for (i, (_, vid)) in args.iter().enumerate() {
            let (v, vt) = self.val(*vid)?;
            let pty = match callee_ty {
                Ty::Fn { params, .. } => params
                    .get(i)
                    .map_or_else(|| self.f.value_ty(*vid), |(_, t)| t),
                _ => self.f.value_ty(*vid),
            };
            let expected = match llvm_ty_for(pty) {
                LlvmTy::Void => LlvmTy::I64,
                t => t,
            };
            let c = self.coerce(v, vt, expected);
            rendered_args.push(format!("{} {c}", expected.as_value_ir()));
        }
        rendered_args.push(format!("ptr {cell}"));

        if *ret_ty == Ty::Unit {
            let _ = writeln!(
                self.out,
                "  call void {fn_ptr}({})",
                rendered_args.join(", ")
            );
            return Ok(None);
        }
        let rty = llvm_ty_for(ret_ty);
        let dst = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {dst} = call {} {fn_ptr}({})",
            rty.as_ir(),
            rendered_args.join(", ")
        );
        Ok(Some((dst, rty)))
    }

    fn emit_make_dyn_object(
        &mut self,
        concrete_ty: &str,
        trait_name: &str,
        value: ValueId,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let (vv, vt) = self.val(value)?;
        self.used_syms.insert(RuntimeSym::KolvAlloc);
        let data_ptr = if let Some(c) = self.layouts.repr_c_layout(concrete_ty).cloned() {
            let sz = c.size.max(1);
            let al = c.align.max(1);
            self.helpers
                .pod_drops
                .insert(concrete_ty.to_owned(), (sz, al));
            let dp = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {dp} = call ptr @kolv_alloc(i64 {sz}, i64 {al})"
            );
            let src_p = self.coerce(vv, vt, LlvmTy::Ptr);
            self.emit_llvm_byte_copy(&dp, &src_p, sz, None);
            dp
        } else {
            self.coerce(vv, vt, LlvmTy::Ptr)
        };
        let obj = self.fresh_tmp();
        let dp_slot = self.fresh_tmp();
        let vt_slot = self.fresh_tmp();
        let vsym = vtable_symbol_name(concrete_ty, trait_name);
        let _ = writeln!(self.out, "  {obj} = call ptr @kolv_alloc(i64 24, i64 8)");
        let _ = writeln!(self.out, "  store i64 1, ptr {obj}, align 8");
        let _ = writeln!(
            self.out,
            "  {dp_slot} = getelementptr inbounds i8, ptr {obj}, i64 8"
        );
        let _ = writeln!(self.out, "  store ptr {data_ptr}, ptr {dp_slot}, align 8");
        let _ = writeln!(
            self.out,
            "  {vt_slot} = getelementptr inbounds i8, ptr {obj}, i64 16"
        );
        let _ = writeln!(self.out, "  store ptr @\"{vsym}\", ptr {vt_slot}, align 8");
        Ok((obj, LlvmTy::Ptr))
    }

    fn emit_call_dyn(
        &mut self,
        trait_name: &str,
        method: &str,
        receiver: ValueId,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<(String, LlvmTy)>, LlvmCodegenError> {
        let Some(m_idx) = self
            .mir
            .vtables
            .iter()
            .find(|vt| vt.trait_name == trait_name)
            .and_then(|vt| vt.methods.iter().position(|m| m == method))
        else {
            if *ret_ty == Ty::Unit {
                return Ok(None);
            }
            let rty = llvm_ty_for(ret_ty);
            return Ok(Some((zero_lit(rty).to_owned(), rty)));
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

        let (rv, rt) = self.val(receiver)?;
        let obj = self.coerce(rv, rt, LlvmTy::Ptr);
        let dp_slot = self.fresh_tmp();
        let vt_slot = self.fresh_tmp();
        let data_ptr = self.fresh_tmp();
        let vt_ptr = self.fresh_tmp();
        let ms_off = 24 + m_idx * 8;
        let m_slot = self.fresh_tmp();
        let fn_ptr = self.fresh_tmp();

        let _ = writeln!(
            self.out,
            "  {dp_slot} = getelementptr inbounds i8, ptr {obj}, i64 8"
        );
        let _ = writeln!(self.out, "  {data_ptr} = load ptr, ptr {dp_slot}, align 8");
        let _ = writeln!(
            self.out,
            "  {vt_slot} = getelementptr inbounds i8, ptr {obj}, i64 16"
        );
        let _ = writeln!(self.out, "  {vt_ptr} = load ptr, ptr {vt_slot}, align 8");
        let _ = writeln!(
            self.out,
            "  {m_slot} = getelementptr inbounds i8, ptr {vt_ptr}, i64 {ms_off}"
        );
        let _ = writeln!(self.out, "  {fn_ptr} = load ptr, ptr {m_slot}, align 8");

        let mut rendered_args = Vec::with_capacity(args.len() + 1);
        rendered_args.push(format!("ptr {data_ptr}"));
        for (i, (_, vid)) in args.iter().enumerate() {
            let (v, vt) = self.val(*vid)?;
            let expected = sample_fn
                .and_then(|tf| tf.params.get(i + 1).map(|p| llvm_ty_for(&p.ty)))
                .unwrap_or_else(|| llvm_ty_for(self.f.value_ty(*vid)));
            let expected = if expected == LlvmTy::Void {
                LlvmTy::I64
            } else {
                expected
            };
            let c = self.coerce(v, vt, expected);
            rendered_args.push(format!("{} {c}", expected.as_value_ir()));
        }

        let is_void = sample_fn.map_or(*ret_ty == Ty::Unit, |tf| {
            tf.uses_dps || tf.ret_ty == Ty::Unit
        });
        if is_void {
            let _ = writeln!(
                self.out,
                "  call void {fn_ptr}({})",
                rendered_args.join(", ")
            );
            return Ok(None);
        }
        let rty = sample_fn.map_or_else(|| llvm_ty_for(ret_ty), |tf| llvm_ty_for(&tf.ret_ty));
        let dst = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {dst} = call {} {fn_ptr}({})",
            rty.as_ir(),
            rendered_args.join(", ")
        );
        Ok(Some((dst, rty)))
    }

    fn emit_term(&mut self, term: &Terminator) -> Result<(), LlvmCodegenError> {
        match term {
            Terminator::Return(Some(vid)) if !(self.f.uses_dps || self.f.ret_ty == Ty::Unit) => {
                let (rv, rt) = self.val(*vid)?;
                if self.f.export_symbol.is_some() {
                    let c = self.coerce_to_ffi(rv, rt, &self.f.ret_ty);
                    let r_ir = llvm_ffi_ir_for(&self.f.ret_ty);
                    let _ = writeln!(self.out, "  ret {r_ir} {c}");
                } else {
                    let want = llvm_ty_for(&self.f.ret_ty);
                    let c = self.coerce(rv, rt, want);
                    let _ = writeln!(self.out, "  ret {} {c}", want.as_ir());
                }
            }
            Terminator::Return(_) => {
                let _ = writeln!(self.out, "  ret void");
            }
            Terminator::Goto { target, args } => {
                for (i, vid) in args.iter().enumerate() {
                    if let Some((param_id, _)) = self.f.blocks[target.0 as usize].params.get(i)
                        && let Some((bp_ptr, bp_ty)) = self.bparam_ptrs.get(param_id).cloned()
                    {
                        let (v, vt) = self.val(*vid)?;
                        let c = self.coerce(v, vt, bp_ty);
                        let _ = writeln!(
                            self.out,
                            "  store {} {c}, ptr {bp_ptr}, align 8",
                            bp_ty.as_value_ir()
                        );
                    }
                }
                let _ = writeln!(self.out, "  br label %bb{}", target.0);
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let (cv, ct) = self.val(*cond)?;
                let ci = self.coerce(cv, ct, LlvmTy::I64);
                let b = self.fresh_tmp();
                let _ = writeln!(self.out, "  {b} = icmp ne i64 {ci}, 0");
                let _ = writeln!(
                    self.out,
                    "  br i1 {b}, label %bb{}, label %bb{}",
                    then_bb.0, else_bb.0
                );
            }
            Terminator::SwitchTag {
                scrutinee,
                arms,
                default_bb,
            } => self.emit_switch_tag(*scrutinee, arms, *default_bb)?,
            Terminator::DeferEdge { body_bb, .. } => {
                let _ = writeln!(self.out, "  br label %bb{}", body_bb.0);
            }
            Terminator::Unreachable => {
                self.used_syms.insert(RuntimeSym::LlvmTrap);
                let _ = writeln!(self.out, "  call void @llvm.trap()");
                let _ = writeln!(self.out, "  unreachable");
            }
        }
        Ok(())
    }

    fn emit_switch_tag(
        &mut self,
        scrut_id: ValueId,
        arms: &[(String, BlockId)],
        default_bb: Option<BlockId>,
    ) -> Result<(), LlvmCodegenError> {
        let (sv, st) = self.val(scrut_id)?;
        let sp = self.coerce(sv, st, LlvmTy::Ptr);
        let tp = self.fresh_tmp();
        let tag = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {tp} = getelementptr inbounds i8, ptr {sp}, i64 8"
        );
        let _ = writeln!(self.out, "  {tag} = load i64, ptr {tp}, align 8");
        let scrut_ty = self.f.value_ty(scrut_id);
        let fallback_lbl = default_bb.map_or_else(
            || self.fresh_lbl("switch_trap"),
            |dbb| format!("bb{}", dbb.0),
        );
        let _ = write!(self.out, "  switch i64 {tag}, label %{fallback_lbl} [");
        for (ctor, arm_bid) in arms {
            let expected = self.layouts.lookup_tag_for_ty(scrut_ty, ctor);
            let _ = write!(self.out, " i64 {expected}, label %bb{}", arm_bid.0);
        }
        let _ = writeln!(self.out, " ]");
        if default_bb.is_none() {
            self.used_syms.insert(RuntimeSym::LlvmTrap);
            let _ = writeln!(self.out, "{fallback_lbl}:");
            let _ = writeln!(self.out, "  call void @llvm.trap()");
            let _ = writeln!(self.out, "  unreachable");
        }
        Ok(())
    }
}

fn zero_lit(lty: LlvmTy) -> &'static str {
    match lty {
        LlvmTy::F64 | LlvmTy::F32 => "0.0",
        LlvmTy::Ptr => "null",
        LlvmTy::I64 | LlvmTy::Void => "0",
    }
}

fn compute_rpo(f: &MirFn) -> Vec<BlockId> {
    let mut visited = FxHashSet::default();
    let mut postorder = Vec::with_capacity(f.blocks.len());
    dfs_postorder(f, f.entry, &mut visited, &mut postorder);
    postorder.reverse();
    postorder
}

fn dfs_postorder(
    f: &MirFn,
    bid: BlockId,
    visited: &mut FxHashSet<BlockId>,
    postorder: &mut Vec<BlockId>,
) {
    if (bid.0 as usize) >= f.blocks.len() || !visited.insert(bid) {
        return;
    }
    match &f.blocks[bid.0 as usize].term {
        Terminator::Goto { target, .. } => dfs_postorder(f, *target, visited, postorder),
        Terminator::Branch {
            then_bb, else_bb, ..
        } => {
            dfs_postorder(f, *else_bb, visited, postorder);
            dfs_postorder(f, *then_bb, visited, postorder);
        }
        Terminator::SwitchTag {
            arms, default_bb, ..
        } => {
            if let Some(dbb) = default_bb {
                dfs_postorder(f, *dbb, visited, postorder);
            }
            for (_, abb) in arms.iter().rev() {
                dfs_postorder(f, *abb, visited, postorder);
            }
        }
        Terminator::DeferEdge {
            body_bb,
            cleanup_bb,
            resume_bb,
        } => {
            dfs_postorder(f, *resume_bb, visited, postorder);
            dfs_postorder(f, *cleanup_bb, visited, postorder);
            dfs_postorder(f, *body_bb, visited, postorder);
        }
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
    postorder.push(bid);
}

fn fnv1a_64(name: &str) -> i64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in name.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash.cast_signed()
}

fn sanitize_sym(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn drop_symbol_name(ty_name: &str) -> String {
    format!("__kolv_drop_{}", sanitize_sym(ty_name))
}

fn pod_drop_symbol_name(ty_name: &str) -> String {
    format!("__kolv_drop_pod_{}", sanitize_sym(ty_name))
}

fn vtable_symbol_name(ty_name: &str, trait_name: &str) -> String {
    format!(
        "__kolv_vtable_{}_{}",
        sanitize_sym(ty_name),
        sanitize_sym(trait_name)
    )
}

fn closure_drop_symbol_name(fn_name: &str) -> String {
    format!("__kolv_drop_closure_{}", sanitize_sym(fn_name))
}

fn c_thunk_symbol_name(fn_name: &str) -> String {
    format!("__kolv_c_thunk_{}", sanitize_sym(fn_name))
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
    if let Some(name) = ty_head_name(ty)
        && mir.repr_c_structs.contains(name)
    {
        return false;
    }
    !ty_has_type_param(ty)
        && (matches!(
            local_kind_of(ty, &mir.structs),
            LocalKind::BoxedAcyclic | LocalKind::CowContainer | LocalKind::SharedAtomic
        ) || matches!(ty, Ty::DynTrait(_) | Ty::Fn { is_esc: true, .. }))
}

fn ty_needs_drop_helper(ty_name: &str, mir: &MirModule) -> bool {
    if mir.repr_c_structs.contains(ty_name) {
        return false;
    }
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

fn emit_all_llvm_helpers(
    mir: &MirModule,
    layouts: &ModuleLayouts,
    local_fns: &FxHashMap<&str, &MirFn>,
    helpers: &mut HelperNeeds,
    used_syms: &mut FxHashSet<RuntimeSym>,
    out: &mut String,
) {
    let mut emitted_drops = FxHashSet::default();
    let mut emitted_pods = FxHashSet::default();
    let mut emitted_closures = FxHashSet::default();
    let mut emitted_thunks = FxHashSet::default();
    let mut emitted_dyn = false;

    loop {
        let mut progress = false;

        if helpers.dyn_drop && !emitted_dyn {
            emitted_dyn = true;
            progress = true;
            emit_llvm_dyn_drop_helper(used_syms, out);
            out.push('\n');
        }

        let mut drop_batch: Vec<String> = helpers.drops.drain().collect();
        drop_batch.sort();
        for name in drop_batch {
            if emitted_drops.insert(name.clone()) {
                progress = true;
                emit_llvm_drop_helper(&name, mir, layouts, helpers, used_syms, out);
                out.push('\n');
            }
        }

        let mut pod_batch: Vec<(String, (u32, u32))> = helpers.pod_drops.drain().collect();
        pod_batch.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, (sz, al)) in pod_batch {
            if emitted_pods.insert(name.clone()) {
                progress = true;
                emit_llvm_pod_drop_helper(&name, sz, al, used_syms, out);
                out.push('\n');
            }
        }

        let mut clos_batch: Vec<(String, Vec<Ty>)> = helpers.closure_drops.drain().collect();
        clos_batch.sort_by(|a, b| a.0.cmp(&b.0));
        for (fn_name, cap_tys) in clos_batch {
            if emitted_closures.insert(fn_name.clone()) {
                progress = true;
                emit_llvm_closure_drop_helper(
                    &fn_name, &cap_tys, mir, layouts, helpers, used_syms, out,
                );
                out.push('\n');
            }
        }

        let mut thunk_batch: Vec<(String, (Vec<Ty>, Ty))> = helpers.c_thunks.drain().collect();
        thunk_batch.sort_by(|a, b| a.0.cmp(&b.0));
        for (fn_name, (ptys, rty)) in thunk_batch {
            if emitted_thunks.insert(fn_name.clone()) {
                progress = true;
                emit_llvm_c_thunk(&fn_name, &ptys, &rty, local_fns, out);
                out.push('\n');
            }
        }

        if !progress {
            break;
        }
    }
}

fn emit_llvm_dyn_drop_helper(used_syms: &mut FxHashSet<RuntimeSym>, out: &mut String) {
    used_syms.insert(RuntimeSym::KolvRcDecLocal);
    used_syms.insert(RuntimeSym::KolvFree);
    let _ = writeln!(out, "define internal void @__kolv_drop_dyn(ptr %p) {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %is_null = icmp eq ptr %p, null");
    let _ = writeln!(out, "  br i1 %is_null, label %done, label %check_rc");
    let _ = writeln!(out, "check_rc:");
    let _ = writeln!(out, "  %drop_now = call i1 @kolv_rc_dec_local(ptr %p)");
    let _ = writeln!(out, "  br i1 %drop_now, label %drop_body, label %done");
    let _ = writeln!(out, "drop_body:");
    let _ = writeln!(out, "  %dp_slot = getelementptr inbounds i8, ptr %p, i64 8");
    let _ = writeln!(
        out,
        "  %vt_slot = getelementptr inbounds i8, ptr %p, i64 16"
    );
    let _ = writeln!(out, "  %data = load ptr, ptr %dp_slot, align 8");
    let _ = writeln!(out, "  %vt = load ptr, ptr %vt_slot, align 8");
    let _ = writeln!(out, "  %vt_null = icmp eq ptr %vt, null");
    let _ = writeln!(out, "  br i1 %vt_null, label %free_obj, label %load_dfn");
    let _ = writeln!(out, "load_dfn:");
    let _ = writeln!(out, "  %dfn = load ptr, ptr %vt, align 8");
    let _ = writeln!(out, "  %dfn_null = icmp eq ptr %dfn, null");
    let _ = writeln!(out, "  br i1 %dfn_null, label %free_obj, label %call_dfn");
    let _ = writeln!(out, "call_dfn:");
    let _ = writeln!(out, "  call void %dfn(ptr %data)");
    let _ = writeln!(out, "  br label %free_obj");
    let _ = writeln!(out, "free_obj:");
    let _ = writeln!(out, "  call void @kolv_free(ptr %p, i64 24, i64 8)");
    let _ = writeln!(out, "  br label %done");
    let _ = writeln!(out, "done:");
    let _ = writeln!(out, "  ret void");
    let _ = writeln!(out, "}}");
}

fn emit_llvm_pod_drop_helper(
    name: &str,
    size: u32,
    align: u32,
    used_syms: &mut FxHashSet<RuntimeSym>,
    out: &mut String,
) {
    used_syms.insert(RuntimeSym::KolvFree);
    let sym = pod_drop_symbol_name(name);
    let _ = writeln!(out, "define internal void @{sym}(ptr %p) {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %is_null = icmp eq ptr %p, null");
    let _ = writeln!(out, "  br i1 %is_null, label %done, label %free_pod");
    let _ = writeln!(out, "free_pod:");
    let _ = writeln!(
        out,
        "  call void @kolv_free(ptr %p, i64 {}, i64 {})",
        size.max(1),
        align.max(1)
    );
    let _ = writeln!(out, "  br label %done");
    let _ = writeln!(out, "done:");
    let _ = writeln!(out, "  ret void");
    let _ = writeln!(out, "}}");
}

fn emit_llvm_closure_drop_helper(
    fn_name: &str,
    cap_tys: &[Ty],
    mir: &MirModule,
    layouts: &ModuleLayouts,
    helpers: &mut HelperNeeds,
    used_syms: &mut FxHashSet<RuntimeSym>,
    out: &mut String,
) {
    used_syms.insert(RuntimeSym::KolvFree);
    let sym = closure_drop_symbol_name(fn_name);
    let _ = writeln!(out, "define internal void @{sym}(ptr %p) {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %is_null = icmp eq ptr %p, null");
    let _ = writeln!(out, "  br i1 %is_null, label %done, label %drop_caps");
    let _ = writeln!(out, "drop_caps:");
    let mut seq = 0usize;
    for (idx, cty) in cap_tys.iter().enumerate() {
        if field_needs_drop(cty, mir) {
            emit_llvm_field_drop(
                cty,
                24 + idx * 8,
                mir,
                layouts,
                helpers,
                used_syms,
                out,
                &mut seq,
            );
        }
    }
    let bytes = 24 + cap_tys.len() * 8;
    let _ = writeln!(out, "  call void @kolv_free(ptr %p, i64 {bytes}, i64 8)");
    let _ = writeln!(out, "  br label %done");
    let _ = writeln!(out, "done:");
    let _ = writeln!(out, "  ret void");
    let _ = writeln!(out, "}}");
}

fn emit_llvm_c_thunk(
    fn_name: &str,
    c_params: &[Ty],
    c_ret: &Ty,
    local_fns: &FxHashMap<&str, &MirFn>,
    out: &mut String,
) {
    let sym = c_thunk_symbol_name(fn_name);
    let sig_params: Vec<String> = c_params
        .iter()
        .enumerate()
        .map(|(i, t)| format!("{} %p{i}", llvm_ffi_ir_for(t)))
        .collect();
    let ret_ir = if *c_ret == Ty::Unit {
        "void"
    } else {
        llvm_ffi_ir_for(c_ret)
    };
    let _ = writeln!(
        out,
        "define internal {ret_ir} @{sym}({}) {{",
        sig_params.join(", ")
    );
    let _ = writeln!(out, "entry:");

    let mut seq = 0usize;
    let mut fresh = || {
        let id = seq;
        seq += 1;
        format!("%tk{id}")
    };

    let target_fn = local_fns.get(fn_name).copied();
    let mut call_args = Vec::with_capacity(c_params.len() + 1);
    for (i, pty) in c_params.iter().enumerate() {
        let raw = format!("%p{i}");
        let target_ty = target_fn
            .and_then(|tf| tf.params.get(i))
            .map_or_else(|| llvm_ty_for(pty), |p| llvm_ty_for(&p.ty));
        let target_ty = if target_ty == LlvmTy::Void {
            LlvmTy::I64
        } else {
            target_ty
        };
        let converted = emit_stateless_from_ffi(&raw, pty, target_ty, &mut fresh, out);
        call_args.push(format!("{} {converted}", target_ty.as_value_ir()));
    }
    if target_fn.is_some_and(|tf| tf.params.len() > c_params.len()) {
        call_args.push("ptr null".to_owned());
    }

    let inner_ret = target_fn.map_or_else(|| llvm_ty_for(c_ret), |tf| llvm_ty_for(&tf.ret_ty));
    if *c_ret == Ty::Unit || inner_ret == LlvmTy::Void {
        let _ = writeln!(out, "  call void @\"{fn_name}\"({})", call_args.join(", "));
        let _ = writeln!(out, "  ret void");
    } else {
        let rv = fresh();
        let _ = writeln!(
            out,
            "  {rv} = call {} @\"{fn_name}\"({})",
            inner_ret.as_ir(),
            call_args.join(", ")
        );
        let ret_val = emit_stateless_to_ffi(&rv, inner_ret, c_ret, &mut fresh, out);
        let _ = writeln!(out, "  ret {ret_ir} {ret_val}");
    }
    let _ = writeln!(out, "}}");
}

fn emit_stateless_from_ffi(
    expr: &str,
    pty: &Ty,
    to: LlvmTy,
    fresh: &mut impl FnMut() -> String,
    out: &mut String,
) -> String {
    let (v, ft) = match pty {
        Ty::Bool | Ty::U8 => {
            let t = fresh();
            let _ = writeln!(out, "  {t} = zext i8 {expr} to i64");
            (t, LlvmTy::I64)
        }
        Ty::I8 => {
            let t = fresh();
            let _ = writeln!(out, "  {t} = sext i8 {expr} to i64");
            (t, LlvmTy::I64)
        }
        Ty::U16 => {
            let t = fresh();
            let _ = writeln!(out, "  {t} = zext i16 {expr} to i64");
            (t, LlvmTy::I64)
        }
        Ty::I16 => {
            let t = fresh();
            let _ = writeln!(out, "  {t} = sext i16 {expr} to i64");
            (t, LlvmTy::I64)
        }
        Ty::U32 => {
            let t = fresh();
            let _ = writeln!(out, "  {t} = zext i32 {expr} to i64");
            (t, LlvmTy::I64)
        }
        Ty::I32 => {
            let t = fresh();
            let _ = writeln!(out, "  {t} = sext i32 {expr} to i64");
            (t, LlvmTy::I64)
        }
        _ => (
            expr.to_owned(),
            match llvm_ty_for(pty) {
                LlvmTy::Void => LlvmTy::I64,
                t => t,
            },
        ),
    };
    if ft.as_value_ir() == to.as_value_ir() {
        return v;
    }
    let t = fresh();
    match (ft, to) {
        (LlvmTy::I64 | LlvmTy::Void, LlvmTy::Ptr) => {
            let _ = writeln!(out, "  {t} = inttoptr i64 {v} to ptr");
            t
        }
        (LlvmTy::Ptr, LlvmTy::I64 | LlvmTy::Void) => {
            let _ = writeln!(out, "  {t} = ptrtoint ptr {v} to i64");
            t
        }
        (LlvmTy::F32, LlvmTy::F64) => {
            let _ = writeln!(out, "  {t} = fpext float {v} to double");
            t
        }
        (LlvmTy::F64, LlvmTy::F32) => {
            let _ = writeln!(out, "  {t} = fptrunc double {v} to float");
            t
        }
        _ => v,
    }
}

fn emit_stateless_to_ffi(
    expr: &str,
    from: LlvmTy,
    c_ret: &Ty,
    fresh: &mut impl FnMut() -> String,
    out: &mut String,
) -> String {
    let iv = if from == LlvmTy::Ptr
        && matches!(
            c_ret,
            Ty::Bool | Ty::U8 | Ty::I8 | Ty::U16 | Ty::I16 | Ty::U32 | Ty::I32 | Ty::Int
        ) {
        let t = fresh();
        let _ = writeln!(out, "  {t} = ptrtoint ptr {expr} to i64");
        t
    } else {
        expr.to_owned()
    };
    match c_ret {
        Ty::Bool | Ty::U8 | Ty::I8 => {
            let t = fresh();
            let _ = writeln!(out, "  {t} = trunc i64 {iv} to i8");
            t
        }
        Ty::U16 | Ty::I16 => {
            let t = fresh();
            let _ = writeln!(out, "  {t} = trunc i64 {iv} to i16");
            t
        }
        Ty::U32 | Ty::I32 => {
            let t = fresh();
            let _ = writeln!(out, "  {t} = trunc i64 {iv} to i32");
            t
        }
        _ => expr.to_owned(),
    }
}

fn emit_llvm_drop_helper(
    name: &str,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    helpers: &mut HelperNeeds,
    used_syms: &mut FxHashSet<RuntimeSym>,
    out: &mut String,
) {
    used_syms.insert(RuntimeSym::KolvRcDecLocal);
    used_syms.insert(RuntimeSym::KolvFree);
    let sym = drop_symbol_name(name);
    let _ = writeln!(out, "define internal void @{sym}(ptr %p) {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  %is_null = icmp eq ptr %p, null");
    let _ = writeln!(out, "  br i1 %is_null, label %done, label %check_rc");
    let _ = writeln!(out, "check_rc:");
    let _ = writeln!(out, "  %drop_now = call i1 @kolv_rc_dec_local(ptr %p)");
    let _ = writeln!(out, "  br i1 %drop_now, label %drop_body, label %done");
    let _ = writeln!(out, "drop_body:");

    let mut seq = 0usize;
    if let Some(fields) = mir.structs.get(name) {
        for (idx, (_, fty)) in fields.iter().enumerate() {
            if field_needs_drop(fty, mir) {
                let off = 8 + idx * 8;
                emit_llvm_field_drop(fty, off, mir, layouts, helpers, used_syms, out, &mut seq);
            }
        }
        let bytes = 8 + fields.len() * 8;
        let _ = writeln!(out, "  br label %free_self");
        let _ = writeln!(out, "free_self:");
        let _ = writeln!(out, "  call void @kolv_free(ptr %p, i64 {bytes}, i64 8)");
    } else if let Some(variants) = mir.enums.get(name) {
        let mut arm_blocks = Vec::new();
        for (vname, ftys) in variants {
            if ftys.iter().any(|fty| field_needs_drop(fty, mir)) {
                let tag = layouts.enum_tag(name, vname);
                arm_blocks.push((tag, format!("arm_{tag}"), ftys));
            }
        }
        let _ = writeln!(out, "  %tp = getelementptr inbounds i8, ptr %p, i64 8");
        let _ = writeln!(out, "  %tag = load i64, ptr %tp, align 8");
        let _ = write!(out, "  switch i64 %tag, label %free_self [");
        for (tag, lbl, _) in &arm_blocks {
            let _ = write!(out, " i64 {tag}, label %{lbl}");
        }
        let _ = writeln!(out, " ]");
        for (_, lbl, ftys) in arm_blocks {
            let _ = writeln!(out, "{lbl}:");
            for (fidx, fty) in ftys.iter().enumerate() {
                if field_needs_drop(fty, mir) {
                    let off = 16 + fidx * 8;
                    emit_llvm_field_drop(fty, off, mir, layouts, helpers, used_syms, out, &mut seq);
                }
            }
            let _ = writeln!(out, "  br label %free_self");
        }
        let cell_size = layouts.enum_cell_size(name);
        let _ = writeln!(out, "free_self:");
        let _ = writeln!(
            out,
            "  call void @kolv_free(ptr %p, i64 {cell_size}, i64 8)"
        );
    } else {
        let _ = writeln!(out, "  br label %free_self");
        let _ = writeln!(out, "free_self:");
    }

    let _ = writeln!(out, "  br label %done");
    let _ = writeln!(out, "done:");
    let _ = writeln!(out, "  ret void");
    let _ = writeln!(out, "}}");
}

#[allow(clippy::too_many_arguments)]
fn emit_llvm_field_drop(
    fty: &Ty,
    off: usize,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    helpers: &mut HelperNeeds,
    used_syms: &mut FxHashSet<RuntimeSym>,
    out: &mut String,
    seq: &mut usize,
) {
    let id = *seq;
    *seq += 1;
    let _ = writeln!(
        out,
        "  %fp_{id} = getelementptr inbounds i8, ptr %p, i64 {off}"
    );
    let _ = writeln!(out, "  %c_{id} = load ptr, ptr %fp_{id}, align 8");

    if let Some(sname) = ty_head_name(fty)
        && layouts.is_repr_c(sname)
    {
        return;
    }

    if matches!(fty, Ty::DynTrait(_)) {
        helpers.dyn_drop = true;
        let _ = writeln!(out, "  call void @__kolv_drop_dyn(ptr %c_{id})");
        return;
    }

    if matches!(fty, Ty::Fn { is_esc: true, .. }) {
        used_syms.insert(RuntimeSym::KolvRcDecLocal);
        let _ = writeln!(out, "  %cn_{id} = icmp eq ptr %c_{id}, null");
        let _ = writeln!(out, "  br i1 %cn_{id}, label %cc_{id}, label %cr_{id}");
        let _ = writeln!(out, "cr_{id}:");
        let _ = writeln!(out, "  %dn_{id} = call i1 @kolv_rc_dec_local(ptr %c_{id})");
        let _ = writeln!(out, "  br i1 %dn_{id}, label %fc_{id}, label %cc_{id}");
        let _ = writeln!(out, "fc_{id}:");
        let _ = writeln!(
            out,
            "  %dp_{id} = getelementptr inbounds i8, ptr %c_{id}, i64 16"
        );
        let _ = writeln!(out, "  %dfn_{id} = load ptr, ptr %dp_{id}, align 8");
        let _ = writeln!(out, "  %dfn_null_{id} = icmp eq ptr %dfn_{id}, null");
        let _ = writeln!(
            out,
            "  br i1 %dfn_null_{id}, label %cc_{id}, label %fcall_{id}"
        );
        let _ = writeln!(out, "fcall_{id}:");
        let _ = writeln!(out, "  call void %dfn_{id}(ptr %c_{id})");
        let _ = writeln!(out, "  br label %cc_{id}");
        let _ = writeln!(out, "cc_{id}:");
        return;
    }

    if let Some(child_name) = ty_head_name(fty)
        && (layouts.is_struct_ty(fty) || layouts.is_enum_ty(fty))
        && ty_needs_drop_helper(child_name, mir)
    {
        helpers.drops.insert(child_name.to_owned());
        let _ = writeln!(
            out,
            "  call void @{}(ptr %c_{id})",
            drop_symbol_name(child_name)
        );
        return;
    }

    let lk = local_kind_of(fty, &mir.structs);
    if lk == LocalKind::CowContainer {
        let (esz, eal) = match fty {
            Ty::Named { args, .. } if args.len() == 1 => layouts.elem_layout(&args[0]),
            _ => (8, 8),
        };
        used_syms.insert(RuntimeSym::KolvRcDecLocal);
        used_syms.insert(RuntimeSym::KolvCowFree);
        let _ = writeln!(out, "  %dn_{id} = call i1 @kolv_rc_dec_local(ptr %c_{id})");
        let _ = writeln!(out, "  br i1 %dn_{id}, label %fc_{id}, label %cc_{id}");
        let _ = writeln!(out, "fc_{id}:");
        let _ = writeln!(
            out,
            "  call void @kolv_cow_free(ptr %c_{id}, i64 {esz}, i64 {eal})"
        );
        let _ = writeln!(out, "  br label %cc_{id}");
        let _ = writeln!(out, "cc_{id}:");
    } else if lk == LocalKind::SharedAtomic {
        used_syms.insert(RuntimeSym::KolvRcDecAtomic);
        let _ = writeln!(out, "  %dn_{id} = call i1 @kolv_rc_dec_atomic(ptr %c_{id})");
    } else if let Some(child_name) = ty_head_name(fty)
        && (layouts.is_struct_ty(fty) || layouts.is_enum_ty(fty))
    {
        used_syms.insert(RuntimeSym::KolvRcDecLocal);
        used_syms.insert(RuntimeSym::KolvFree);
        let bytes = if layouts.is_struct_ty(fty) {
            8 + layouts.struct_field_count(child_name) * 8
        } else {
            layouts.enum_cell_size(child_name)
        };
        let _ = writeln!(out, "  %dn_{id} = call i1 @kolv_rc_dec_local(ptr %c_{id})");
        let _ = writeln!(out, "  br i1 %dn_{id}, label %fc_{id}, label %cc_{id}");
        let _ = writeln!(out, "fc_{id}:");
        let _ = writeln!(
            out,
            "  call void @kolv_free(ptr %c_{id}, i64 {bytes}, i64 8)"
        );
        let _ = writeln!(out, "  br label %cc_{id}");
        let _ = writeln!(out, "cc_{id}:");
    } else {
        used_syms.insert(RuntimeSym::KolvRcDecLocal);
        let _ = writeln!(out, "  %dn_{id} = call i1 @kolv_rc_dec_local(ptr %c_{id})");
    }
}
