//! Typed SSA Mid-level Intermediate Representation (MIR) and deterministic textual dumper.

use std::fmt::{self, Write as _};

use kolv_cap::CapsuleReturnKind;
use kolv_hir::{BinaryOp, UnaryOp};
use kolv_span::Span;
use kolv_syntax::PassMode;
use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};

macro_rules! mir_id {
    ($name:ident, $prefix:literal) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!($prefix, "{}"), self.0)
            }
        }
    };
}

mir_id!(BlockId, "bb");
mir_id!(ValueId, "%");
mir_id!(LocalSlot, "_");

/// Storage and lifetime classification guiding RC and unboxed lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LocalKind {
    Unboxed,
    BoxedAcyclic,
    CowContainer,
    SharedAtomic,
    CapsuleHandle,
}

/// Ownership mode recorded at MIR parameter and call boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ParamOwnership {
    BorrowIn,
    BorrowInout,
    OwnedTake,
    DestOut,
}

/// Cross-module function optimization and ownership summary imported from `.ksum`.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ExternalFnSummary {
    pub fn_name: String,
    pub param_ownerships: Vec<ParamOwnership>,
    pub reads_only: bool,
    pub returns_fresh_unique: bool,
    pub capsule_detach_required: bool,
    pub is_fip: bool,
    pub uses_trmc: bool,
    pub uses_dps: bool,
}

impl From<PassMode> for ParamOwnership {
    fn from(mode: PassMode) -> Self {
        match mode {
            PassMode::In => Self::BorrowIn,
            PassMode::Inout => Self::BorrowInout,
            PassMode::Take => Self::OwnedTake,
        }
    }
}

/// Concrete memory layout computed per monomorphized type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Layout {
    pub size: u32,
    pub align: u32,
    pub needs_rc: bool,
    pub is_cow: bool,
    pub kind: LocalKind,
}

/// Compiler pass tag tracked in MIR instruction provenance for `kolv explain` and `.ksum`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PassTag {
    Lowering,
    Mono,
    Dps,
    Trmc,
    Lobster,
    Perceus,
    Capsule,
    Arena,
    Defer,
}

impl fmt::Display for PassTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Lowering => "lower",
            Self::Mono => "mono",
            Self::Dps => "dps",
            Self::Trmc => "trmc",
            Self::Lobster => "lobster",
            Self::Perceus => "perceus",
            Self::Capsule => "capsule",
            Self::Arena => "arena",
            Self::Defer => "defer",
        };
        f.write_str(name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Provenance {
    pub pass: PassTag,
    pub note: String,
}

impl Provenance {
    pub fn new(pass: PassTag, note: impl Into<String>) -> Self {
        Self {
            pass,
            note: note.into(),
        }
    }
}

/// Metadata for one local variable or temporary stack slot inside a [`MirFn`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LocalSlotInfo {
    pub slot: LocalSlot,
    pub name: String,
    pub ty: Ty,
    pub kind: LocalKind,
    pub is_mut: bool,
}

/// Typed parameter signature of a [`MirFn`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MirParam {
    pub slot: LocalSlot,
    pub name: String,
    pub ownership: ParamOwnership,
    pub ty: Ty,
}

/// Single SSA instruction in a basic block.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MirInst {
    pub result: Option<ValueId>,
    pub ty: Ty,
    pub kind: InstKind,
    pub span: Span,
    pub origin: Provenance,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum InstKind {
    ConstInt(i64),
    ConstFloat(u64),
    ConstBool(bool),
    ConstStr(u32),
    ConstUnit,
    Copy(ValueId),
    LoadLocal(LocalSlot),
    StoreLocal(LocalSlot, ValueId),
    AddrOfLocal(LocalSlot),
    Unary {
        op: UnaryOp,
        val: ValueId,
    },
    Binary {
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    FieldProj {
        base: ValueId,
        field: String,
        mutable: bool,
    },
    IndexProj {
        base: ValueId,
        index: ValueId,
        mutable: bool,
    },
    AllocStruct {
        name: String,
        fields: Vec<(String, ValueId)>,
    },
    AllocEnum {
        enum_name: String,
        variant: String,
        fields: Vec<ValueId>,
    },
    DestSlot {
        ty: Ty,
    },
    DestFieldAddr {
        base: ValueId,
        field_offset: u32,
    },
    DestLoad(ValueId),
    DestWrite {
        dest: ValueId,
        field_offset: u32,
        value: ValueId,
    },
    Reset {
        scrutinee: ValueId,
        ctor: String,
    },
    Reuse {
        token: ValueId,
        enum_name: String,
        variant: String,
        fields: Vec<ValueId>,
    },
    CallDirect {
        callee: String,
        args: Vec<(ParamOwnership, ValueId)>,
    },
    CallClosure {
        callee: ValueId,
        args: Vec<(ParamOwnership, ValueId)>,
    },
    CallDynTrait {
        trait_name: String,
        method: String,
        receiver: ValueId,
        args: Vec<(ParamOwnership, ValueId)>,
    },
    MakeClosure {
        fn_name: String,
        is_esc: bool,
        captures: Vec<ValueId>,
    },
    ClosureEnvLoad {
        env: ValueId,
        index: u32,
        by_ref: bool,
    },
    ClosureEnvStore {
        env: ValueId,
        index: u32,
        value: ValueId,
    },
    MakeDynObject {
        concrete_ty: String,
        trait_name: String,
        value: ValueId,
    },
    RcIncLocal(ValueId),
    RcDecLocal(ValueId),
    RcIncAtomic(ValueId),
    RcDecAtomic(ValueId),
    CowEnsureUnique {
        container: ValueId,
    },
    DetachIfShared {
        value: ValueId,
    },
    BoundsCheck {
        container: ValueId,
        index: ValueId,
    },
    DisjointIndexCheck {
        container: ValueId,
        idx_a: ValueId,
        idx_b: ValueId,
    },
    ArenaViewEnter {
        arena: ValueId,
    },
    ArenaViewExit {
        view: ValueId,
    },
    LexicalHandlerPush {
        name: String,
        value: ValueId,
    },
    LexicalHandlerPop {
        name: String,
    },
}

/// Control-flow terminator closing a [`MirBlock`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Terminator {
    Return(Option<ValueId>),
    Goto {
        target: BlockId,
        args: Vec<ValueId>,
    },
    Branch {
        cond: ValueId,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    SwitchTag {
        scrutinee: ValueId,
        arms: Vec<(String, BlockId)>,
        default_bb: Option<BlockId>,
    },
    DeferEdge {
        body_bb: BlockId,
        cleanup_bb: BlockId,
        resume_bb: BlockId,
    },
    Unreachable,
}

/// Single basic block with SSA block parameters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MirBlock {
    pub id: BlockId,
    pub label: String,
    pub params: Vec<(ValueId, Ty)>,
    pub insts: Vec<MirInst>,
    pub term: Terminator,
    pub is_defer_cleanup: bool,
}

/// Generated vtable solely for explicit `dyn Trait` parameters and conversions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MirVtable {
    pub id: u32,
    pub concrete_ty: String,
    pub trait_name: String,
    pub methods: Vec<String>,
    pub has_drop: bool,
    pub has_clone: bool,
}

/// External C-ABI `@extern("sym")` function or cross-module imported Kolv function.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MirExternFn {
    pub name: String,
    pub symbol: String,
    pub params: Vec<(ParamOwnership, Ty)>,
    pub ret_ty: Ty,
    pub uses_dps: bool,
    pub is_c_abi: bool,
}

/// Natural C ABI field offset, size, and alignment inside a `@repr(C)` POD struct.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CFieldLayout {
    pub name: String,
    pub ty: Ty,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
}

/// Complete C ABI size, alignment, and field offsets for a `@repr(C)` POD struct.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CStructLayout {
    pub size: u32,
    pub align: u32,
    pub fields: Vec<CFieldLayout>,
}

/// Computes natural C layout (`sizeof`, `alignof`, `offsetof`) for a `@repr(C)` struct.
pub fn c_struct_layout<S: std::hash::BuildHasher, S2: std::hash::BuildHasher>(
    name: &str,
    structs: &std::collections::HashMap<String, Vec<(String, Ty)>, S>,
    repr_c_structs: &std::collections::HashSet<String, S2>,
) -> Option<CStructLayout> {
    c_struct_layout_inner(name, structs, repr_c_structs, &mut FxHashSet::default())
}

fn c_struct_layout_inner<S: std::hash::BuildHasher, S2: std::hash::BuildHasher>(
    name: &str,
    structs: &std::collections::HashMap<String, Vec<(String, Ty)>, S>,
    repr_c_structs: &std::collections::HashSet<String, S2>,
    visiting: &mut FxHashSet<String>,
) -> Option<CStructLayout> {
    if !repr_c_structs.contains(name) || !visiting.insert(name.to_owned()) {
        return None;
    }
    let fields = structs.get(name)?;
    let mut offset = 0u32;
    let mut max_align = 1u32;
    let mut out = Vec::with_capacity(fields.len());
    for (fname, fty) in fields {
        let (fsize, falign) = c_ty_size_align(fty, structs, repr_c_structs, visiting);
        let align = falign.max(1);
        offset = (offset + align - 1) & !(align - 1);
        out.push(CFieldLayout {
            name: fname.clone(),
            ty: fty.clone(),
            offset,
            size: fsize,
            align,
        });
        offset += fsize;
        max_align = max_align.max(align);
    }
    visiting.remove(name);
    let size = (offset + max_align - 1) & !(max_align - 1);
    Some(CStructLayout {
        size,
        align: max_align,
        fields: out,
    })
}

fn c_ty_size_align<S: std::hash::BuildHasher, S2: std::hash::BuildHasher>(
    ty: &Ty,
    structs: &std::collections::HashMap<String, Vec<(String, Ty)>, S>,
    repr_c_structs: &std::collections::HashSet<String, S2>,
    visiting: &mut FxHashSet<String>,
) -> (u32, u32) {
    match ty {
        Ty::Unit => (0, 1),
        Ty::Bool | Ty::U8 | Ty::I8 => (1, 1),
        Ty::U16 | Ty::I16 => (2, 2),
        Ty::U32 | Ty::I32 | Ty::F32 => (4, 4),
        Ty::Named { name, args } if args.is_empty() && repr_c_structs.contains(name) => {
            c_struct_layout_inner(name, structs, repr_c_structs, visiting)
                .map_or((8, 8), |l| (l.size, l.align))
        }
        _ => (8, 8),
    }
}

/// Complete MIR function unit.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub struct MirFn {
    pub name: String,
    pub export_symbol: Option<String>,
    pub is_closure: bool,
    pub closure_capture_tys: Vec<Ty>,
    pub generic_params: Vec<String>,
    pub params: Vec<MirParam>,
    pub ret_ty: Ty,
    pub is_fip: bool,
    pub uses_dps: bool,
    pub uses_trmc: bool,
    pub locals: Vec<LocalSlotInfo>,
    pub value_types: Vec<Ty>,
    pub blocks: Vec<MirBlock>,
    pub entry: BlockId,
    pub capsule_exit_meta: Vec<(ValueId, CapsuleReturnKind)>,
}

/// Compiled MIR module containing lowered functions, concrete layouts, and `dyn Trait` vtables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirModule {
    pub structs: FxHashMap<String, Vec<(String, Ty)>>,
    pub repr_c_structs: FxHashSet<String>,
    pub enums: FxHashMap<String, Vec<(String, Vec<Ty>)>>,
    pub strings: Vec<String>,
    pub traits: FxHashMap<String, Vec<String>>,
    pub vtables: Vec<MirVtable>,
    pub extern_fns: Vec<MirExternFn>,
    pub functions: Vec<MirFn>,
}

impl std::hash::Hash for MirModule {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.structs.len().hash(state);
        self.repr_c_structs.len().hash(state);
        self.enums.len().hash(state);
        self.strings.hash(state);
        self.traits.len().hash(state);
        self.vtables.hash(state);
        self.extern_fns.hash(state);
        self.functions.hash(state);
    }
}

/// Classifies a resolved type into its storage & reference-counting kind.
pub fn local_kind_of<S: std::hash::BuildHasher>(
    ty: &Ty,
    structs: &std::collections::HashMap<String, Vec<(String, Ty)>, S>,
) -> LocalKind {
    local_kind_inner(ty, structs, &mut FxHashSet::default())
}

fn local_kind_inner<S: std::hash::BuildHasher>(
    ty: &Ty,
    structs: &std::collections::HashMap<String, Vec<(String, Ty)>, S>,
    visiting: &mut FxHashSet<String>,
) -> LocalKind {
    if ty.is_unboxed_scalar() {
        return LocalKind::Unboxed;
    }
    match ty {
        Ty::Str => LocalKind::CowContainer,
        Ty::Named { name, .. } => match name.as_str() {
            "ReuseToken" => LocalKind::Unboxed,
            "Vec" | "Map" | "Slice" | "ArrowArrayView" | "ArrowDeviceArray" | "ArrowStream"
            | "DlPackTensor" => LocalKind::CowContainer,
            "Shared" => LocalKind::SharedAtomic,
            "Capsule" | "Scope" | "Arena" | "ArenaView" | "File" => LocalKind::CapsuleHandle,
            _ => {
                if let Some(fields) = structs.get(name)
                    && visiting.insert(name.clone())
                {
                    let all_unboxed = fields.iter().all(|(_, ft)| {
                        local_kind_inner(ft, structs, visiting) == LocalKind::Unboxed
                    });
                    visiting.remove(name);
                    if all_unboxed {
                        return LocalKind::Unboxed;
                    }
                }
                LocalKind::BoxedAcyclic
            }
        },
        Ty::Tuple(elems) => {
            if elems
                .iter()
                .all(|e| local_kind_inner(e, structs, visiting) == LocalKind::Unboxed)
            {
                LocalKind::Unboxed
            } else {
                LocalKind::BoxedAcyclic
            }
        }
        Ty::Fn { is_esc: false, .. } => LocalKind::Unboxed,
        _ => LocalKind::BoxedAcyclic,
    }
}

/// Computes size, alignment, RC requirement, and COW metadata for `ty`.
pub fn layout_of<S: std::hash::BuildHasher>(
    ty: &Ty,
    structs: &std::collections::HashMap<String, Vec<(String, Ty)>, S>,
) -> Layout {
    layout_inner(ty, structs, &mut FxHashSet::default())
}

fn layout_inner<S: std::hash::BuildHasher>(
    ty: &Ty,
    structs: &std::collections::HashMap<String, Vec<(String, Ty)>, S>,
    visiting: &mut FxHashSet<String>,
) -> Layout {
    let kind = local_kind_of(ty, structs);
    let is_cow = kind == LocalKind::CowContainer;
    match ty {
        Ty::Unit => Layout {
            size: 0,
            align: 1,
            needs_rc: false,
            is_cow: false,
            kind,
        },
        Ty::Bool | Ty::U8 | Ty::I8 => Layout {
            size: 1,
            align: 1,
            needs_rc: false,
            is_cow: false,
            kind,
        },
        Ty::U16 | Ty::I16 => Layout {
            size: 2,
            align: 2,
            needs_rc: false,
            is_cow: false,
            kind,
        },
        Ty::U32 | Ty::I32 | Ty::F32 => Layout {
            size: 4,
            align: 4,
            needs_rc: false,
            is_cow: false,
            kind,
        },
        Ty::Int | Ty::U64 | Ty::I64 | Ty::F64 => Layout {
            size: 8,
            align: 8,
            needs_rc: false,
            is_cow: false,
            kind,
        },
        Ty::Tuple(elems) => layout_sequence(elems.iter(), 1, false, kind, structs, visiting),
        Ty::Named { name, .. } => layout_named(name, kind, is_cow, structs, visiting),
        Ty::Fn { is_esc: false, .. } => Layout {
            size: 8,
            align: 8,
            needs_rc: false,
            is_cow: false,
            kind: LocalKind::Unboxed,
        },
        Ty::DynTrait(_) | Ty::Fn { is_esc: true, .. } => Layout {
            size: 16,
            align: 8,
            needs_rc: true,
            is_cow: false,
            kind: LocalKind::BoxedAcyclic,
        },
        Ty::Str | Ty::Param(_) | Ty::Infer(_) | Ty::Error => Layout {
            size: 16,
            align: 8,
            needs_rc: !matches!(ty, Ty::Param(_) | Ty::Infer(_) | Ty::Error),
            is_cow,
            kind,
        },
    }
}

fn layout_sequence<'a, S: std::hash::BuildHasher>(
    tys: impl Iterator<Item = &'a Ty>,
    init_align: u32,
    is_cow: bool,
    kind: LocalKind,
    structs: &std::collections::HashMap<String, Vec<(String, Ty)>, S>,
    visiting: &mut FxHashSet<String>,
) -> Layout {
    let mut total = 0u32;
    let mut max_align = init_align;
    let mut any_rc = false;
    for t in tys {
        let sub = layout_inner(t, structs, visiting);
        let align = sub.align.max(1);
        total = (total + align - 1) & !(align - 1);
        total += sub.size;
        max_align = max_align.max(align);
        any_rc |= sub.needs_rc;
    }
    Layout {
        size: total,
        align: max_align,
        needs_rc: any_rc,
        is_cow,
        kind,
    }
}

fn layout_named<S: std::hash::BuildHasher>(
    name: &str,
    kind: LocalKind,
    is_cow: bool,
    structs: &std::collections::HashMap<String, Vec<(String, Ty)>, S>,
    visiting: &mut FxHashSet<String>,
) -> Layout {
    if matches!(name, "Id" | "RawPtr") {
        return Layout {
            size: 8,
            align: 8,
            needs_rc: false,
            is_cow: false,
            kind: LocalKind::Unboxed,
        };
    }
    if let Some(fields) = structs.get(name)
        && visiting.insert(name.to_owned())
    {
        let mut lay = layout_sequence(
            fields.iter().map(|(_, ft)| ft),
            8,
            is_cow,
            kind,
            structs,
            visiting,
        );
        visiting.remove(name);
        lay.size = lay.size.max(8);
        lay.needs_rc |= kind != LocalKind::Unboxed;
        return lay;
    }
    Layout {
        size: 8,
        align: 8,
        needs_rc: kind != LocalKind::Unboxed,
        is_cow,
        kind,
    }
}

impl MirFn {
    pub fn block(&self, id: BlockId) -> &MirBlock {
        &self.blocks[id.0 as usize]
    }

    pub fn block_mut(&mut self, id: BlockId) -> &mut MirBlock {
        &mut self.blocks[id.0 as usize]
    }

    pub fn value_ty(&self, id: ValueId) -> &Ty {
        &self.value_types[id.0 as usize]
    }

    /// Formats a deterministic textual MIR dump for snapshot testing and `kolv explain`.
    pub fn dump(&self) -> String {
        let mut out = String::new();
        let mut flags = Vec::new();
        if self.is_fip {
            flags.push("@fip");
        }
        if self.is_closure {
            flags.push("closure");
        }
        if let Some(sym) = &self.export_symbol {
            flags.push("export");
            let _ = sym;
        }
        if self.uses_dps {
            flags.push("dps");
        }
        if self.uses_trmc {
            flags.push("trmc");
        }
        let flag_str = if flags.is_empty() {
            String::new()
        } else {
            format!("[{}] ", flags.join(", "))
        };

        let params_str: Vec<String> = self
            .params
            .iter()
            .map(|p| format!("{:?} {}: {}", p.ownership, p.name, p.ty))
            .collect();
        let _ = writeln!(
            out,
            "{flag_str}fn {}({}) -> {}:",
            self.name,
            params_str.join(", "),
            self.ret_ty
        );

        for bb in &self.blocks {
            dump_block(&mut out, bb);
        }
        out
    }
}

impl MirModule {
    /// Formats every MIR function and generated `dyn Trait` vtable deterministically.
    pub fn dump(&self) -> String {
        let mut out = String::new();
        for ext in &self.extern_fns {
            let ps: Vec<String> = ext
                .params
                .iter()
                .map(|(m, t)| format!("{m:?} {t}"))
                .collect();
            let _ = writeln!(
                out,
                "extern fn {}(\"{}\")({}) -> {}",
                ext.name,
                ext.symbol,
                ps.join(", "),
                ext.ret_ty
            );
        }
        for vt in &self.vtables {
            let _ = writeln!(
                out,
                "vtable #{}: {} as dyn {} [drop={}, clone={}, methods=({})]",
                vt.id,
                vt.concrete_ty,
                vt.trait_name,
                vt.has_drop,
                vt.has_clone,
                vt.methods.join(", ")
            );
        }
        for (idx, f) in self.functions.iter().enumerate() {
            if idx > 0 || !self.vtables.is_empty() {
                out.push('\n');
            }
            out.push_str(&f.dump());
        }
        out
    }
}

fn dump_block(out: &mut String, bb: &MirBlock) {
    let defer_tag = if bb.is_defer_cleanup {
        " [defer_cleanup]"
    } else {
        ""
    };
    let params: Vec<String> = bb
        .params
        .iter()
        .map(|(v, ty)| format!("{v}: {ty}"))
        .collect();
    if params.is_empty() {
        let _ = writeln!(out, "  {} ({}):{defer_tag}", bb.id, bb.label);
    } else {
        let _ = writeln!(
            out,
            "  {} ({})({}):{defer_tag}",
            bb.id,
            bb.label,
            params.join(", ")
        );
    }
    for inst in &bb.insts {
        let _ = writeln!(out, "    {}", format_inst(inst));
    }
    let _ = writeln!(out, "    {}", format_term(&bb.term));
}

fn format_inst(inst: &MirInst) -> String {
    let lhs = match inst.result {
        Some(v) => format!("{v}: {} = ", inst.ty),
        None => String::new(),
    };
    let op = format_inst_kind(&inst.kind);
    format!("{lhs}{op}  ; [{}] {}", inst.origin.pass, inst.origin.note)
}

fn format_inst_kind(kind: &InstKind) -> String {
    match kind {
        InstKind::ConstInt(n) => format!("const.int {n}"),
        InstKind::ConstFloat(b) => format!("const.f64 0x{b:016x}"),
        InstKind::ConstBool(b) => format!("const.bool {b}"),
        InstKind::ConstStr(id) => format!("const.str #{id}"),
        InstKind::ConstUnit => "const.unit".to_owned(),
        InstKind::Copy(v) => format!("copy {v}"),
        InstKind::LoadLocal(s) => format!("load {s}"),
        InstKind::StoreLocal(s, v) => format!("store {s} <- {v}"),
        InstKind::AddrOfLocal(s) => format!("addr.local {s}"),
        InstKind::Unary { op, val } => format!("unary.{op:?} {val}"),
        InstKind::Binary { op, lhs, rhs } => format!("bin.{op:?} {lhs}, {rhs}"),
        InstKind::FieldProj {
            base,
            field,
            mutable,
        } => {
            let mut_tag = if *mutable { ".mut" } else { "" };
            format!("proj{mut_tag} {base}.{field}")
        }
        InstKind::IndexProj {
            base,
            index,
            mutable,
        } => {
            let mut_tag = if *mutable { ".mut" } else { "" };
            format!("index{mut_tag} {base}[{index}]")
        }
        InstKind::AllocStruct { name, fields } => {
            let fs: Vec<String> = fields.iter().map(|(k, v)| format!("{k}: {v}")).collect();
            format!("alloc.struct {name}({})", fs.join(", "))
        }
        InstKind::AllocEnum {
            enum_name,
            variant,
            fields,
        } => {
            let fs: Vec<String> = fields.iter().map(ToString::to_string).collect();
            format!("alloc.enum {enum_name}::{variant}({})", fs.join(", "))
        }
        InstKind::DestSlot { ty } => format!("dps.slot {ty}"),
        InstKind::DestFieldAddr { base, field_offset } => {
            format!("dps.field_addr {base}[+{field_offset}]")
        }
        InstKind::DestLoad(v) => format!("dps.load {v}"),
        InstKind::DestWrite {
            dest,
            field_offset,
            value,
        } => format!("dps.write {dest}[+{field_offset}] <- {value}"),
        InstKind::Reset { scrutinee, ctor } => format!("perceus.reset {scrutinee} as {ctor}"),
        InstKind::Reuse {
            token,
            enum_name,
            variant,
            fields,
        } => {
            let fs: Vec<String> = fields.iter().map(ToString::to_string).collect();
            format!(
                "perceus.reuse {token} -> {enum_name}::{variant}({})",
                fs.join(", ")
            )
        }
        other => format_call_and_runtime_inst(other),
    }
}

fn format_call_and_runtime_inst(kind: &InstKind) -> String {
    match kind {
        InstKind::CallDirect { callee, args } => {
            let as_: Vec<String> = args.iter().map(|(m, v)| format!("{m:?} {v}")).collect();
            format!("call {callee}({})", as_.join(", "))
        }
        InstKind::CallClosure { callee, args } => {
            let as_: Vec<String> = args.iter().map(|(m, v)| format!("{m:?} {v}")).collect();
            format!("call.closure {callee}({})", as_.join(", "))
        }
        InstKind::ClosureEnvLoad { env, index, by_ref } => {
            let ref_tag = if *by_ref { ".ref" } else { "" };
            format!("closure.env_load{ref_tag} {env}[{index}]")
        }
        InstKind::ClosureEnvStore { env, index, value } => {
            format!("closure.env_store {env}[{index}] <- {value}")
        }
        InstKind::CallDynTrait {
            trait_name,
            method,
            receiver,
            args,
        } => {
            let as_: Vec<String> = args.iter().map(|(m, v)| format!("{m:?} {v}")).collect();
            format!(
                "call.dyn <{trait_name}>.{method}({receiver}, {})",
                as_.join(", ")
            )
        }
        InstKind::MakeClosure {
            fn_name,
            is_esc,
            captures,
        } => {
            let tag = if *is_esc { "esc" } else { "inline" };
            let cs: Vec<String> = captures.iter().map(ToString::to_string).collect();
            format!("closure.{tag} {fn_name}[{}]", cs.join(", "))
        }
        InstKind::MakeDynObject {
            concrete_ty,
            trait_name,
            value,
        } => format!("make.dyn {concrete_ty} as dyn {trait_name} ({value})"),
        InstKind::RcIncLocal(v) => format!("rc.inc.local {v}"),
        InstKind::RcDecLocal(v) => format!("rc.dec.local {v}"),
        InstKind::RcIncAtomic(v) => format!("rc.inc.atomic {v}"),
        InstKind::RcDecAtomic(v) => format!("rc.dec.atomic {v}"),
        InstKind::CowEnsureUnique { container } => format!("cow.ensure_unique {container}"),
        InstKind::DetachIfShared { value } => format!("capsule.detach_if_shared {value}"),
        InstKind::BoundsCheck { container, index } => format!("bounds.check {container}[{index}]"),
        InstKind::DisjointIndexCheck {
            container,
            idx_a,
            idx_b,
        } => format!("disjoint.check {container}[{idx_a}, {idx_b}]"),
        InstKind::ArenaViewEnter { arena } => format!("arena.view.enter {arena}"),
        InstKind::ArenaViewExit { view } => format!("arena.view.exit {view}"),
        InstKind::LexicalHandlerPush { name, value } => format!("handler.push {name} = {value}"),
        InstKind::LexicalHandlerPop { name } => format!("handler.pop {name}"),
        _ => String::new(),
    }
}

fn format_term(term: &Terminator) -> String {
    match term {
        Terminator::Return(Some(v)) => format!("ret {v}"),
        Terminator::Return(None) => "ret ()".to_owned(),
        Terminator::Goto { target, args } => {
            if args.is_empty() {
                format!("goto {target}")
            } else {
                let as_: Vec<String> = args.iter().map(ToString::to_string).collect();
                format!("goto {target}({})", as_.join(", "))
            }
        }
        Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } => format!("br {cond}, {then_bb}, {else_bb}"),
        Terminator::SwitchTag {
            scrutinee,
            arms,
            default_bb,
        } => {
            let pairs: Vec<String> = arms.iter().map(|(c, b)| format!("{c} => {b}")).collect();
            let def = default_bb.map_or_else(String::new, |b| format!(", _ => {b}"));
            format!("switch {scrutinee} [{}]{def}", pairs.join(", "))
        }
        Terminator::DeferEdge {
            body_bb,
            cleanup_bb,
            resume_bb,
        } => format!("defer.edge body={body_bb}, cleanup={cleanup_bb}, resume={resume_bb}"),
        Terminator::Unreachable => "unreachable".to_owned(),
    }
}
