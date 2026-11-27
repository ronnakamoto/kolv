//! Cranelift ABI mappings, object layouts, and lazy runtime symbol declarations.

use cranelift_codegen::ir::{AbiParam, Signature, Type, types};
use cranelift_codegen::isa::CallConv;
use cranelift_module::{FuncId, Linkage, Module};
use kolv_mir::{MirFn, MirModule};
use kolv_types::Ty;
use rustc_hash::FxHashMap;

use crate::CodegenError;

/// Static layout metadata computed once per [`MirModule`].
#[derive(Debug, Clone, Default)]
pub struct ModuleLayouts {
    structs: FxHashMap<String, Vec<String>>,
    enums: FxHashMap<String, EnumLayout>,
}

/// Tag mapping and uniform cell size for one enum type.
#[derive(Debug, Clone)]
pub struct EnumLayout {
    pub cell_size: usize,
    pub tags: FxHashMap<String, i64>,
}

impl ModuleLayouts {
    /// Builds deterministic struct and enum layouts from `mir`.
    pub fn from_mir(mir: &MirModule) -> Self {
        let structs = mir
            .structs
            .iter()
            .map(|(name, fields)| {
                let names = fields.iter().map(|(f, _)| f.clone()).collect();
                (name.clone(), names)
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
                let cell_size = 16 + max_fields * 8;
                (name.clone(), EnumLayout { cell_size, tags })
            })
            .collect();

        Self { structs, enums }
    }

    pub fn is_struct_ty(&self, ty: &Ty) -> bool {
        ty_head_name(ty).is_some_and(|n| self.structs.contains_key(n))
    }

    pub fn struct_field_count(&self, struct_name: &str) -> usize {
        self.structs.get(struct_name).map_or(0, Vec::len)
    }

    pub fn struct_field_offset(&self, struct_name: &str, field: &str) -> i32 {
        let idx = self
            .structs
            .get(struct_name)
            .and_then(|fs| fs.iter().position(|f| f == field))
            .unwrap_or_else(|| parse_tuple_field(field));
        8 + i32::try_from(idx).unwrap_or(0) * 8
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

    pub fn field_byte_offset(&self, base_ty: &Ty, field: &str) -> i32 {
        if let Some(name) = ty_head_name(base_ty) {
            if self.structs.contains_key(name) {
                return self.struct_field_offset(name, field);
            }
            if self.enums.contains_key(name) {
                let idx = parse_tuple_field(field);
                return 16 + i32::try_from(idx).unwrap_or(0) * 8;
            }
        }
        24 + i32::try_from(parse_tuple_field(field)).unwrap_or(0) * 8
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

/// Maps a semantic Kolv type to its scalar/pointer Cranelift IR register type.
pub fn clif_type_for_ty(ty: &Ty, ptr_ty: Type) -> Type {
    match ty {
        Ty::F64 => types::F64,
        Ty::F32 => types::F32,
        _ => ptr_ty,
    }
}

/// Returns element byte stride for `Slice` / `Vec` / `CowBuf` element access.
pub fn elem_size_for_ty(ty: &Ty) -> i64 {
    match ty {
        Ty::U8 | Ty::I8 | Ty::Bool => 1,
        Ty::U16 | Ty::I16 => 2,
        Ty::U32 | Ty::I32 | Ty::F32 => 4,
        _ => 8,
    }
}

pub fn is_void_return(f: &MirFn) -> bool {
    f.uses_dps || matches!(f.ret_ty, Ty::Unit)
}

/// Builds the native Cranelift [`Signature`] for `f` (including any `DestOut` DPS slot).
pub fn build_fn_signature(f: &MirFn, call_conv: CallConv, ptr_ty: Type) -> Signature {
    let mut sig = Signature::new(call_conv);
    for p in &f.params {
        sig.params
            .push(AbiParam::new(clif_type_for_ty(&p.ty, ptr_ty)));
    }
    if !is_void_return(f) {
        sig.returns
            .push(AbiParam::new(clif_type_for_ty(&f.ret_ty, ptr_ty)));
    }
    sig
}

/// External C-ABI runtime helpers imported on demand per compiled module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeSym {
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
    KolvHandlerLookup,
    KolvCapsuleRawNew,
    KolvCapsuleRawLock,
    KolvCapsuleRawUnlock,
    KolvCapsuleRawFree,
    KolvAllocCount,
    KolvResetAllocCount,
    KolvAssertEqInt,
    KolvAssertTrue,
    KolvPrintln,
    KolvCliArgc,
    KolvCliArgEq,
}

impl RuntimeSym {
    pub const fn symbol_name(self) -> &'static str {
        match self {
            Self::KolvAlloc => "kolv_alloc",
            Self::KolvFree => "kolv_free",
            Self::KolvRcIncLocal => "kolv_rc_inc_local",
            Self::KolvRcDecLocal => "kolv_rc_dec_local",
            Self::KolvRcIncAtomic => "kolv_rc_inc_atomic",
            Self::KolvRcDecAtomic => "kolv_rc_dec_atomic",
            Self::KolvCowAlloc => "kolv_cow_alloc",
            Self::KolvCowDetachIfShared => "kolv_cow_detach_if_shared",
            Self::KolvCowFree => "kolv_cow_free",
            Self::KolvHandlerPush => "kolv_handler_push",
            Self::KolvHandlerPop => "kolv_handler_pop",
            Self::KolvHandlerLookup => "kolv_handler_lookup",
            Self::KolvCapsuleRawNew => "kolv_capsule_raw_new",
            Self::KolvCapsuleRawLock => "kolv_capsule_raw_lock",
            Self::KolvCapsuleRawUnlock => "kolv_capsule_raw_unlock",
            Self::KolvCapsuleRawFree => "kolv_capsule_raw_free",
            Self::KolvAllocCount => "kolv_alloc_count",
            Self::KolvResetAllocCount => "kolv_reset_alloc_count",
            Self::KolvAssertEqInt => "kolv_rt_assert_eq_int",
            Self::KolvAssertTrue => "kolv_rt_assert_true",
            Self::KolvPrintln => "kolv_rt_println",
            Self::KolvCliArgc => "kolv_rt_cli_argc",
            Self::KolvCliArgEq => "kolv_rt_cli_arg_eq",
        }
    }

    pub fn signature(self, call_conv: CallConv, ptr_ty: Type) -> Signature {
        let mut sig = Signature::new(call_conv);
        match self {
            Self::KolvAlloc
            | Self::KolvCowFree
            | Self::KolvHandlerPush
            | Self::KolvCapsuleRawNew
            | Self::KolvCapsuleRawLock
            | Self::KolvCapsuleRawFree => {
                sig.params.push(AbiParam::new(ptr_ty));
                sig.params.push(AbiParam::new(ptr_ty));
                if matches!(
                    self,
                    Self::KolvAlloc | Self::KolvCapsuleRawNew | Self::KolvCapsuleRawLock
                ) {
                    sig.returns.push(AbiParam::new(ptr_ty));
                } else if self == Self::KolvCowFree {
                    sig.params.push(AbiParam::new(ptr_ty));
                }
            }
            Self::KolvFree => {
                sig.params.extend([
                    AbiParam::new(ptr_ty),
                    AbiParam::new(ptr_ty),
                    AbiParam::new(ptr_ty),
                ]);
            }
            Self::KolvRcIncLocal
            | Self::KolvRcIncAtomic
            | Self::KolvCapsuleRawUnlock
            | Self::KolvAssertTrue
            | Self::KolvPrintln => {
                sig.params.push(AbiParam::new(ptr_ty));
            }
            Self::KolvRcDecLocal | Self::KolvRcDecAtomic | Self::KolvHandlerPop => {
                sig.params.push(AbiParam::new(ptr_ty));
                sig.returns.push(AbiParam::new(types::I8));
            }
            Self::KolvHandlerLookup => {
                sig.params.push(AbiParam::new(ptr_ty));
                sig.returns.push(AbiParam::new(ptr_ty));
            }
            Self::KolvCowAlloc => {
                sig.params.extend([
                    AbiParam::new(ptr_ty),
                    AbiParam::new(ptr_ty),
                    AbiParam::new(ptr_ty),
                    AbiParam::new(types::I8),
                ]);
                sig.returns.push(AbiParam::new(ptr_ty));
            }
            Self::KolvCowDetachIfShared => {
                sig.params.extend([
                    AbiParam::new(ptr_ty),
                    AbiParam::new(ptr_ty),
                    AbiParam::new(ptr_ty),
                    AbiParam::new(ptr_ty),
                ]);
                sig.returns.push(AbiParam::new(ptr_ty));
            }
            Self::KolvAllocCount | Self::KolvCliArgc => {
                sig.returns.push(AbiParam::new(ptr_ty));
            }
            Self::KolvResetAllocCount => {}
            Self::KolvAssertEqInt => {
                sig.params
                    .extend([AbiParam::new(ptr_ty), AbiParam::new(ptr_ty)]);
            }
            Self::KolvCliArgEq => {
                sig.params
                    .extend([AbiParam::new(ptr_ty), AbiParam::new(ptr_ty)]);
                sig.returns.push(AbiParam::new(ptr_ty));
            }
        }
        sig
    }
}

/// Declares a runtime C-ABI function lazily so unused runtime subsystems leave zero relocations.
pub fn declare_runtime_sym<M: Module, S: std::hash::BuildHasher>(
    module: &mut M,
    cache: &mut std::collections::HashMap<RuntimeSym, FuncId, S>,
    sym: RuntimeSym,
    call_conv: CallConv,
    ptr_ty: Type,
) -> Result<FuncId, CodegenError> {
    if let Some(&fid) = cache.get(&sym) {
        return Ok(fid);
    }
    let sig = sym.signature(call_conv, ptr_ty);
    let fid = module.declare_function(sym.symbol_name(), Linkage::Import, &sig)?;
    cache.insert(sym, fid);
    Ok(fid)
}

/// Deterministic 64-bit FNV-1a tag for lexical handler frame keys.
pub fn fnv1a_64(name: &str) -> i64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in name.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash.cast_signed()
}
