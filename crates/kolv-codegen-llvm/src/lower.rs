//! Safe MIR-to-LLVM-IR lowering emitting TPDE-legal, `noalias`-annotated opaque-pointer IR.

use std::fmt::Write as _;

use kolv_hir::{BinaryOp, UnaryOp};
use kolv_mir::{
    BlockId, InstKind, LocalKind, LocalSlot, MirFn, MirInst, MirModule, ParamOwnership, Terminator,
    ValueId, local_kind_of,
};
use kolv_rt_core::RC_MAX;
use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::LlvmCodegenError;
use crate::attributes::{
    LlvmTy, ModuleLayouts, elem_stride_for_ty, llvm_ty_for, param_attrs, ty_head_name,
};

const IMMORTAL_HEADER_BITS: i64 = (3_u64 << 62 | 1).cast_signed();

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

    let mut used_syms: FxHashSet<RuntimeSym> = FxHashSet::default();
    let mut needed_drops: FxHashSet<String> = FxHashSet::default();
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
            &mut used_syms,
            &mut needed_drops,
            &mut md_state,
            &mut bodies,
        )?;
        bodies.push('\n');
    }
    emit_all_llvm_drop_helpers(
        mir,
        &layouts,
        &mut needed_drops,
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
    used_syms: &mut FxHashSet<RuntimeSym>,
    needed_drops: &mut FxHashSet<String>,
    md_state: &mut MdState,
    out: &mut String,
) -> Result<(), LlvmCodegenError> {
    let ret_ty = if f.uses_dps || f.ret_ty == Ty::Unit {
        LlvmTy::Void
    } else {
        llvm_ty_for(&f.ret_ty)
    };
    let mut param_sig = Vec::with_capacity(f.params.len());
    for (idx, p) in f.params.iter().enumerate() {
        let lty = llvm_ty_for(&p.ty);
        let attrs = param_attrs(p.ownership, &p.ty);
        param_sig.push(format!("{}{attrs} %p{idx}", lty.as_value_ir()));
    }
    let _ = writeln!(
        out,
        "define {} @\"{}\"({}) {{",
        ret_ty.as_ir(),
        f.name,
        param_sig.join(", ")
    );
    let _ = writeln!(out, "fn_entry:");

    let mut emitter = FnEmitter::new(
        f,
        mir,
        layouts,
        local_fns,
        used_syms,
        needed_drops,
        md_state,
        out,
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
    used_syms: &'a mut FxHashSet<RuntimeSym>,
    needed_drops: &'a mut FxHashSet<String>,
    md_state: &'a mut MdState,
    out: &'a mut String,
    local_ptrs: FxHashMap<LocalSlot, (String, LlvmTy)>,
    bparam_ptrs: FxHashMap<ValueId, (String, LlvmTy)>,
    values: FxHashMap<ValueId, (String, LlvmTy)>,
    proj_addrs: FxHashMap<ValueId, (String, String)>,
    loaded_from_slot: FxHashMap<ValueId, String>,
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
        used_syms: &'a mut FxHashSet<RuntimeSym>,
        needed_drops: &'a mut FxHashSet<String>,
        md_state: &'a mut MdState,
        out: &'a mut String,
    ) -> Self {
        Self {
            f,
            mir,
            layouts,
            local_fns,
            used_syms,
            needed_drops,
            md_state,
            out,
            local_ptrs: FxHashMap::default(),
            bparam_ptrs: FxHashMap::default(),
            values: FxHashMap::default(),
            proj_addrs: FxHashMap::default(),
            loaded_from_slot: FxHashMap::default(),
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

        for (idx, p) in self.f.params.iter().enumerate() {
            if let Some((slot_ptr, slot_ty)) = self.local_ptrs.get(&p.slot).cloned() {
                let pty = llvm_ty_for(&p.ty);
                let coerced = self.coerce(format!("%p{idx}"), pty, slot_ty);
                let _ = writeln!(
                    self.out,
                    "  store {} {coerced}, ptr {slot_ptr}, align 8",
                    slot_ty.as_value_ir()
                );
            }
        }
        self.hoist_slice_param_headers();
        let _ = writeln!(self.out, "  br label %bb{}", self.f.entry.0);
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

    fn emit_inst(&mut self, inst: &MirInst) -> Result<(), LlvmCodegenError> {
        let res = match &inst.kind {
            InstKind::ConstInt(n) => Some((n.to_string(), LlvmTy::I64)),
            InstKind::ConstFloat(bits) => Some(if inst.ty == Ty::F32 {
                let v = f32::from_bits(*bits as u32);
                (format!("0x{:016X}", f64::from(v).to_bits()), LlvmTy::F32)
            } else {
                (format!("0x{bits:016X}"), LlvmTy::F64)
            }),
            InstKind::ConstBool(b) => Some((i64::from(*b).to_string(), LlvmTy::I64)),
            InstKind::ConstStr(idx) => Some((self.emit_str_const_ptr(*idx), LlvmTy::Ptr)),
            InstKind::ConstUnit | InstKind::MakeClosure { .. } => {
                Some(("0".to_owned(), LlvmTy::I64))
            }
            InstKind::Copy(v) => {
                if let Some(vid) = inst.result
                    && let Some(cached) = self.val_buf_cache.get(v).cloned()
                {
                    self.val_buf_cache.insert(vid, cached);
                }
                Some(self.val(*v)?)
            }
            InstKind::MakeDynObject { value: v, .. } | InstKind::ArenaViewEnter { arena: v } => {
                Some(self.val(*v)?)
            }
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
            other => self.emit_heap_call_and_runtime(other, &inst.ty)?,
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
    ) -> Result<Option<(String, LlvmTy)>, LlvmCodegenError> {
        match kind {
            InstKind::AllocStruct { name, fields } => {
                Ok(Some(self.emit_alloc_struct(name, fields)?))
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
        }
        Ok(Some((dst, lty)))
    }

    fn emit_store_local(&mut self, slot: LocalSlot, vid: ValueId) -> Result<(), LlvmCodegenError> {
        let (ptr, lty) = self
            .local_ptrs
            .get(&slot)
            .cloned()
            .ok_or_else(|| LlvmCodegenError::Lower(format!("unknown slot {slot:?}")))?;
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

    fn emit_field_proj(
        &mut self,
        base_id: ValueId,
        field: &str,
        ty: &Ty,
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        let (bv, bt) = self.val(base_id)?;
        let bp = self.coerce(bv, bt, LlvmTy::Ptr);
        let off = self
            .layouts
            .field_byte_offset(self.f.value_ty(base_id), field);
        let p = self.fresh_tmp();
        let dst = self.fresh_tmp();
        let out_ty = llvm_ty_for(ty);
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
        let stride = elem_stride_for_ty(ty);
        let elem_addr = self.fresh_tmp();
        let elem_ir = llvm_ty_for(ty);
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
        let dst = self.fresh_tmp();
        match stride {
            1 => {
                let raw = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {raw} = load i8, ptr {elem_addr}, align 1, !tbaa !2{alias_suffix}"
                );
                let _ = writeln!(self.out, "  {dst} = zext i8 {raw} to i64");
                Ok((dst, LlvmTy::I64))
            }
            2 => {
                let raw = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {raw} = load i16, ptr {elem_addr}, align 2, !tbaa !2{alias_suffix}"
                );
                let _ = writeln!(self.out, "  {dst} = zext i16 {raw} to i64");
                Ok((dst, LlvmTy::I64))
            }
            4 if elem_ir != LlvmTy::F32 => {
                let raw = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {raw} = load i32, ptr {elem_addr}, align 4, !tbaa !2{alias_suffix}"
                );
                let _ = writeln!(self.out, "  {dst} = zext i32 {raw} to i64");
                Ok((dst, LlvmTy::I64))
            }
            _ => {
                let _ = writeln!(
                    self.out,
                    "  {dst} = load {}, ptr {elem_addr}, align 8, !tbaa !2{alias_suffix}",
                    elem_ir.as_value_ir()
                );
                Ok((dst, elem_ir))
            }
        }
    }

    fn emit_dest_slot(&mut self, ty: &Ty) -> (String, LlvmTy) {
        let slot = self.fresh_tmp();
        if let Some(sname) = ty_head_name(ty)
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
        let (v, vt) = self.val(val_id)?;
        if let Some((elem_addr, alias_suffix)) = self.proj_addrs.get(&dest_id).cloned() {
            let ety = self.f.value_ty(val_id);
            match elem_stride_for_ty(ety) {
                1 => {
                    let vi = self.coerce(v, vt, LlvmTy::I64);
                    let r = self.fresh_tmp();
                    let _ = writeln!(self.out, "  {r} = trunc i64 {vi} to i8");
                    let _ = writeln!(
                        self.out,
                        "  store i8 {r}, ptr {elem_addr}, align 1, !tbaa !2{alias_suffix}"
                    );
                }
                2 => {
                    let vi = self.coerce(v, vt, LlvmTy::I64);
                    let r = self.fresh_tmp();
                    let _ = writeln!(self.out, "  {r} = trunc i64 {vi} to i16");
                    let _ = writeln!(
                        self.out,
                        "  store i16 {r}, ptr {elem_addr}, align 2, !tbaa !2{alias_suffix}"
                    );
                }
                4 if vt != LlvmTy::F32 => {
                    let vi = self.coerce(v, vt, LlvmTy::I64);
                    let r = self.fresh_tmp();
                    let _ = writeln!(self.out, "  {r} = trunc i64 {vi} to i32");
                    let _ = writeln!(
                        self.out,
                        "  store i32 {r}, ptr {elem_addr}, align 4, !tbaa !2{alias_suffix}"
                    );
                }
                _ => {
                    let _ = writeln!(
                        self.out,
                        "  store {} {v}, ptr {elem_addr}, align 8, !tbaa !2{alias_suffix}",
                        vt.as_value_ir()
                    );
                }
            }
            return Ok(());
        }

        let (dv, dt) = self.val(dest_id)?;
        let dest = self.coerce(dv, dt, LlvmTy::Ptr);
        let val_ty = self.f.value_ty(val_id);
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

    fn emit_alloc_struct(
        &mut self,
        name: &str,
        fields: &[(String, ValueId)],
    ) -> Result<(String, LlvmTy), LlvmCodegenError> {
        if name == "TupleOrList" {
            self.used_syms.insert(RuntimeSym::KolvCowAlloc);
            let ptr = self.fresh_tmp();
            let cap = fields.len().max(4);
            let _ = writeln!(
                self.out,
                "  {ptr} = call ptr @kolv_cow_alloc(i64 {cap}, i64 8, i64 8, i8 0)"
            );
            let lp = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {lp} = getelementptr inbounds i8, ptr {ptr}, i64 8"
            );
            let _ = writeln!(self.out, "  store i64 {}, ptr {lp}, align 8", fields.len());
            for (i, (_, fv)) in fields.iter().enumerate() {
                let (v, vt) = self.val(*fv)?;
                let fp = self.fresh_tmp();
                let _ = writeln!(
                    self.out,
                    "  {fp} = getelementptr inbounds i8, ptr {ptr}, i64 {}",
                    24 + i * 8
                );
                let _ = writeln!(
                    self.out,
                    "  store {} {v}, ptr {fp}, align 8",
                    vt.as_value_ir()
                );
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

    fn emit_rc_dec_local(&mut self, vid: ValueId) -> Result<(), LlvmCodegenError> {
        let (v, vt) = self.val(vid)?;
        let ptr = self.coerce(v, vt, LlvmTy::Ptr);
        let ty = self.f.value_ty(vid);
        if let Some(sname) = ty_head_name(ty)
            && (self.layouts.is_struct_ty(ty) || self.layouts.is_enum_ty(ty))
            && ty_needs_drop_helper(sname, self.mir)
        {
            self.needed_drops.insert(sname.to_owned());
            let _ = writeln!(
                self.out,
                "  call void @{}(ptr {ptr})",
                drop_symbol_name(sname)
            );
            return Ok(());
        }
        let lk = local_kind_of(ty, &self.mir.structs);
        self.used_syms.insert(RuntimeSym::KolvRcDecLocal);
        let drop_now = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {drop_now} = call i1 @kolv_rc_dec_local(ptr {ptr})"
        );
        let free_lbl = self.fresh_lbl("rc_free");
        let cont_lbl = self.fresh_lbl("rc_cont");
        let _ = writeln!(
            self.out,
            "  br i1 {drop_now}, label %{free_lbl}, label %{cont_lbl}"
        );
        let _ = writeln!(self.out, "{free_lbl}:");
        if lk == LocalKind::CowContainer {
            self.used_syms.insert(RuntimeSym::KolvCowFree);
            let _ = writeln!(
                self.out,
                "  call void @kolv_cow_free(ptr {ptr}, i64 8, i64 8)"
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

    fn emit_cow_detach(&mut self, vid: ValueId) -> Result<(), LlvmCodegenError> {
        let (v, vt) = self.val(vid)?;
        let cur = self.coerce(v, vt, LlvmTy::Ptr);
        self.used_syms.insert(RuntimeSym::KolvCowDetachIfShared);
        let new_ptr = self.fresh_tmp();
        let _ = writeln!(
            self.out,
            "  {new_ptr} = call ptr @kolv_cow_detach_if_shared(ptr {cur}, i64 8, i64 8, ptr null)"
        );
        self.values.insert(vid, (new_ptr.clone(), LlvmTy::Ptr));
        if let Some(slot_ptr) = self.loaded_from_slot.get(&vid).cloned() {
            let _ = writeln!(self.out, "  store ptr {new_ptr}, ptr {slot_ptr}, align 8");
        }
        Ok(())
    }

    fn emit_call_direct(
        &mut self,
        callee: &str,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<(String, LlvmTy)>, LlvmCodegenError> {
        match self.emit_intrinsic_call(callee, args)? {
            IntrinsicResult::Value(v, ty) => return Ok(Some((v, ty))),
            IntrinsicResult::Void => return Ok(None),
            IntrinsicResult::NotIntrinsic => {}
        }

        if let Some(target_fn) = self.local_fns.get(callee) {
            let mut rendered_args = Vec::with_capacity(args.len());
            for (i, (_, vid)) in args.iter().enumerate() {
                let (v, vt) = self.val(*vid)?;
                let expected = target_fn
                    .params
                    .get(i)
                    .map_or(LlvmTy::I64, |p| llvm_ty_for(&p.ty));
                let c = self.coerce(v, vt, expected);
                rendered_args.push(format!("{} {c}", expected.as_value_ir()));
            }
            let rty = if target_fn.uses_dps || target_fn.ret_ty == Ty::Unit {
                LlvmTy::Void
            } else {
                llvm_ty_for(&target_fn.ret_ty)
            };
            if rty == LlvmTy::Void {
                let _ = writeln!(
                    self.out,
                    "  call void @\"{}\"({})",
                    callee,
                    rendered_args.join(", ")
                );
                return Ok(None);
            }
            let dst = self.fresh_tmp();
            let _ = writeln!(
                self.out,
                "  {dst} = call {} @\"{}\"({})",
                rty.as_ir(),
                callee,
                rendered_args.join(", ")
            );
            return Ok(Some((dst, rty)));
        }

        if *ret_ty == Ty::Unit {
            Ok(None)
        } else {
            let rty = llvm_ty_for(ret_ty);
            Ok(Some((zero_lit(rty).to_owned(), rty)))
        }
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
    ) -> Result<IntrinsicResult, LlvmCodegenError> {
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

        if callee == "method::as_bytes"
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

    fn emit_call_dyn(
        &mut self,
        trait_name: &str,
        method: &str,
        receiver: ValueId,
        args: &[(kolv_mir::ParamOwnership, ValueId)],
        ret_ty: &Ty,
    ) -> Result<Option<(String, LlvmTy)>, LlvmCodegenError> {
        for vt in &self.mir.vtables {
            if vt.trait_name == trait_name
                && vt.methods.iter().any(|m| m == method)
                && let Some(target_fn) = self
                    .local_fns
                    .get(format!("{}.{method}", vt.concrete_ty).as_str())
            {
                let mut all_args = Vec::with_capacity(args.len() + 1);
                all_args.push((kolv_mir::ParamOwnership::BorrowIn, receiver));
                all_args.extend(args.iter().copied());
                return self.emit_call_direct(&target_fn.name, &all_args, ret_ty);
            }
        }
        if *ret_ty == Ty::Unit {
            Ok(None)
        } else {
            let rty = llvm_ty_for(ret_ty);
            Ok(Some((zero_lit(rty).to_owned(), rty)))
        }
    }

    fn emit_term(&mut self, term: &Terminator) -> Result<(), LlvmCodegenError> {
        match term {
            Terminator::Return(Some(vid)) if !(self.f.uses_dps || self.f.ret_ty == Ty::Unit) => {
                let (rv, rt) = self.val(*vid)?;
                let want = llvm_ty_for(&self.f.ret_ty);
                let c = self.coerce(rv, rt, want);
                let _ = writeln!(self.out, "  ret {} {c}", want.as_ir());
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

fn emit_all_llvm_drop_helpers(
    mir: &MirModule,
    layouts: &ModuleLayouts,
    needed_drops: &mut FxHashSet<String>,
    used_syms: &mut FxHashSet<RuntimeSym>,
    out: &mut String,
) {
    let mut emitted = FxHashSet::default();
    while !needed_drops.is_empty() {
        let mut batch: Vec<String> = needed_drops.drain().collect();
        batch.sort();
        for name in batch {
            if emitted.insert(name.clone()) {
                emit_llvm_drop_helper(&name, mir, layouts, needed_drops, used_syms, out);
                out.push('\n');
            }
        }
    }
}

fn emit_llvm_drop_helper(
    name: &str,
    mir: &MirModule,
    layouts: &ModuleLayouts,
    needed_drops: &mut FxHashSet<String>,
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
                emit_llvm_field_drop(
                    fty,
                    off,
                    mir,
                    layouts,
                    needed_drops,
                    used_syms,
                    out,
                    &mut seq,
                );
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
                    emit_llvm_field_drop(
                        fty,
                        off,
                        mir,
                        layouts,
                        needed_drops,
                        used_syms,
                        out,
                        &mut seq,
                    );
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
    needed_drops: &mut FxHashSet<String>,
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

    if let Some(child_name) = ty_head_name(fty)
        && (layouts.is_struct_ty(fty) || layouts.is_enum_ty(fty))
        && ty_needs_drop_helper(child_name, mir)
    {
        needed_drops.insert(child_name.to_owned());
        let _ = writeln!(
            out,
            "  call void @{}(ptr %c_{id})",
            drop_symbol_name(child_name)
        );
        return;
    }

    let lk = local_kind_of(fty, &mir.structs);
    if lk == LocalKind::CowContainer {
        used_syms.insert(RuntimeSym::KolvRcDecLocal);
        used_syms.insert(RuntimeSym::KolvCowFree);
        let _ = writeln!(out, "  %dn_{id} = call i1 @kolv_rc_dec_local(ptr %c_{id})");
        let _ = writeln!(out, "  br i1 %dn_{id}, label %fc_{id}, label %cc_{id}");
        let _ = writeln!(out, "fc_{id}:");
        let _ = writeln!(out, "  call void @kolv_cow_free(ptr %c_{id}, i64 8, i64 8)");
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
