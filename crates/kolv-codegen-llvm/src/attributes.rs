//! LLVM IR type mapping, Tree-Borrows-justified pointer attributes, and frozen ABI layouts.

use kolv_mir::{MirModule, ParamOwnership};
use kolv_types::Ty;
use rustc_hash::FxHashMap;

/// Scalar or pointer LLVM IR value type in opaque-pointer (`ptr`) mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LlvmTy {
    I64,
    F64,
    F32,
    Ptr,
    Void,
}

impl LlvmTy {
    pub const fn as_ir(self) -> &'static str {
        match self {
            Self::I64 => "i64",
            Self::F64 => "double",
            Self::F32 => "float",
            Self::Ptr => "ptr",
            Self::Void => "void",
        }
    }

    pub const fn as_value_ir(self) -> &'static str {
        match self {
            Self::Void => "i64",
            other => other.as_ir(),
        }
    }
}

/// Maps a semantic Kolv type to its LLVM IR type representation.
pub fn llvm_ty_for(ty: &Ty) -> LlvmTy {
    match ty {
        Ty::F64 => LlvmTy::F64,
        Ty::F32 => LlvmTy::F32,
        Ty::Unit => LlvmTy::Void,
        Ty::Str | Ty::Tuple(_) | Ty::DynTrait(_) | Ty::Fn { .. } => LlvmTy::Ptr,
        Ty::Named { name, .. } if name != "Id" => LlvmTy::Ptr,
        _ => LlvmTy::I64,
    }
}

/// Returns LLVM parameter attributes backed by Kolv's Tree Borrows & MVS guarantees.
///
/// `BorrowIn` receives `readonly nofree align 8` (allowing shared `in` aliasing like
/// `matmul(a, a, out, n)` while guaranteeing no mutation through the handle);
/// `BorrowInout` receives `noalias nofree align 8` matching exclusivity verification;
/// `OwnedTake` receives `noalias align 8`; `DestOut` receives `noalias writeonly align 8`.
pub fn param_attrs(ownership: ParamOwnership, ty: &Ty) -> &'static str {
    if llvm_ty_for(ty) != LlvmTy::Ptr {
        return "";
    }
    let deref = if is_buffer_ty(ty) { 24 } else { 8 };
    match (ownership, deref) {
        (ParamOwnership::BorrowIn, 24) => " readonly nofree align 8 dereferenceable(24)",
        (ParamOwnership::BorrowIn, _) => " readonly nofree align 8 dereferenceable(8)",
        (ParamOwnership::BorrowInout, 24) => " noalias nofree align 8 dereferenceable(24)",
        (ParamOwnership::BorrowInout, _) => " noalias nofree align 8 dereferenceable(8)",
        (ParamOwnership::OwnedTake, 24) => " noalias align 8 dereferenceable(24)",
        (ParamOwnership::OwnedTake, _) => " noalias align 8 dereferenceable(8)",
        (ParamOwnership::DestOut, _) => " noalias writeonly align 8 dereferenceable(8)",
    }
}

fn is_buffer_ty(ty: &Ty) -> bool {
    matches!(ty, Ty::Str)
        || ty_head_name(ty).is_some_and(|n| {
            matches!(
                n,
                "Slice"
                    | "Vec"
                    | "Map"
                    | "Str"
                    | "ArrowArrayView"
                    | "ArrowDeviceArray"
                    | "ArrowStream"
                    | "DlPackTensor"
            )
        })
}

/// Element byte stride in contiguous `CowBuf` / `ForeignBuf` storage.
pub fn elem_stride_for_ty(ty: &Ty) -> i64 {
    match ty {
        Ty::U8 | Ty::I8 | Ty::Bool => 1,
        Ty::U16 | Ty::I16 => 2,
        Ty::U32 | Ty::I32 | Ty::F32 => 4,
        _ => 8,
    }
}

/// Concrete object layout tables synchronized with `docs/abi.md` and `kolv-codegen-cranelift`.
#[derive(Debug, Clone, Default)]
pub struct ModuleLayouts {
    structs: FxHashMap<String, Vec<String>>,
    enums: FxHashMap<String, EnumLayout>,
}

/// Tag assignment and uniform cell byte size for one enum type.
#[derive(Debug, Clone)]
pub struct EnumLayout {
    pub cell_size: usize,
    pub tags: FxHashMap<String, i64>,
}

impl ModuleLayouts {
    /// Extracts struct field tables and enum cell layouts from `mir`.
    pub fn from_mir(mir: &MirModule) -> Self {
        let structs = mir
            .structs
            .iter()
            .map(|(name, fields)| {
                (
                    name.clone(),
                    fields.iter().map(|(fname, _)| fname.clone()).collect(),
                )
            })
            .collect();

        let enums = mir
            .enums
            .iter()
            .map(|(name, variants)| {
                let mut max_fields = 0usize;
                let mut tags = FxHashMap::default();
                for (idx, (vname, ftys)) in variants.iter().enumerate() {
                    max_fields = max_fields.max(ftys.len());
                    tags.insert(vname.clone(), i64::try_from(idx).unwrap_or(0));
                }
                (
                    name.clone(),
                    EnumLayout {
                        cell_size: 16 + max_fields * 8,
                        tags,
                    },
                )
            })
            .collect();

        Self { structs, enums }
    }

    pub fn is_struct_ty(&self, ty: &Ty) -> bool {
        ty_head_name(ty).is_some_and(|n| self.structs.contains_key(n))
    }

    pub fn is_enum_ty(&self, ty: &Ty) -> bool {
        ty_head_name(ty).is_some_and(|n| self.enums.contains_key(n))
    }

    pub fn struct_field_count(&self, struct_name: &str) -> usize {
        self.structs.get(struct_name).map_or(0, Vec::len)
    }

    pub fn struct_field_offset(&self, struct_name: &str, field: &str) -> i64 {
        let idx = self
            .structs
            .get(struct_name)
            .and_then(|fs| fs.iter().position(|f| f == field))
            .unwrap_or_else(|| parse_tuple_field(field));
        8 + i64::try_from(idx).unwrap_or(0) * 8
    }

    pub fn enum_cell_size(&self, enum_name: &str) -> usize {
        self.enums.get(enum_name).map_or(24, |e| e.cell_size)
    }

    pub fn enum_tag(&self, enum_name: &str, variant: &str) -> i64 {
        self.enums
            .get(enum_name)
            .and_then(|e| e.tags.get(variant).copied())
            .unwrap_or(0)
    }

    pub fn enum_size_for_ty(&self, ty: &Ty) -> usize {
        ty_head_name(ty)
            .and_then(|n| self.enums.get(n))
            .map_or(32, |e| e.cell_size)
    }

    pub fn lookup_tag_for_ty(&self, ty: &Ty, variant: &str) -> i64 {
        if let Some(name) = ty_head_name(ty)
            && let Some(e) = self.enums.get(name)
            && let Some(&tag) = e.tags.get(variant)
        {
            return tag;
        }
        self.enums
            .values()
            .find_map(|e| e.tags.get(variant).copied())
            .unwrap_or(0)
    }

    pub fn field_byte_offset(&self, base_ty: &Ty, field: &str) -> i64 {
        if let Some(name) = ty_head_name(base_ty) {
            if self.structs.contains_key(name) {
                return self.struct_field_offset(name, field);
            }
            if self.enums.contains_key(name) {
                let idx = parse_tuple_field(field);
                return 16 + i64::try_from(idx).unwrap_or(0) * 8;
            }
        }
        24 + i64::try_from(parse_tuple_field(field)).unwrap_or(0) * 8
    }
}

pub fn ty_head_name(ty: &Ty) -> Option<&str> {
    match ty {
        Ty::Named { name, .. } => Some(name.as_str()),
        _ => None,
    }
}

fn parse_tuple_field(field: &str) -> usize {
    field
        .strip_prefix('_')
        .unwrap_or(field)
        .parse::<usize>()
        .unwrap_or(0)
}
