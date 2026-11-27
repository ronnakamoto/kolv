//! Ahead-of-Time (AOT) Cranelift object and CLIF IR emission.

use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_module::default_libcall_names;
use cranelift_object::{ObjectBuilder, ObjectModule};
use kolv_mir::MirModule;

use crate::CodegenError;
use crate::lower::lower_mir_module;

/// Output produced by AOT compilation of one [`MirModule`].
#[derive(Debug, Clone)]
pub struct AotArtifact {
    pub object_bytes: Vec<u8>,
    pub clif_ir: String,
    pub exported_fns: Vec<String>,
}

/// Builds a native host [`OwnedTargetIsa`] tuned for speed.
pub fn build_native_isa(pic: bool) -> Result<OwnedTargetIsa, CodegenError> {
    let mut flags = settings::builder();
    flags
        .set("opt_level", "speed")
        .map_err(|e| CodegenError::Backend(e.to_string()))?;
    flags
        .set("is_pic", if pic { "true" } else { "false" })
        .map_err(|e| CodegenError::Backend(e.to_string()))?;
    let isa_builder =
        cranelift_native::builder().map_err(|msg| CodegenError::Backend(msg.to_owned()))?;
    isa_builder
        .finish(settings::Flags::new(flags))
        .map_err(|e| CodegenError::Backend(e.to_string()))
}

/// Compiles `mir` into a relocatable native object file (Mach-O/ELF/COFF) and CLIF dump.
pub fn emit_aot_object(module_name: &str, mir: &MirModule) -> Result<AotArtifact, CodegenError> {
    let isa = build_native_isa(true)?;
    let obj_builder = ObjectBuilder::new(isa, module_name, default_libcall_names())?;
    let mut obj_module = ObjectModule::new(obj_builder);
    let (local_fns, clif_ir) = lower_mir_module(&mut obj_module, mir, true)?;
    let mut exported_fns: Vec<String> = local_fns.into_keys().collect();
    exported_fns.sort();
    let product = obj_module.finish();
    let object_bytes = product
        .emit()
        .map_err(|e| CodegenError::Backend(e.to_string()))?;
    Ok(AotArtifact {
        object_bytes,
        clif_ir,
        exported_fns,
    })
}

/// Lowers and verifies `mir` without linking, returning textual Cranelift IR.
pub fn emit_clif_ir(mir: &MirModule) -> Result<String, CodegenError> {
    let artifact = emit_aot_object("clif_preview", mir)?;
    Ok(artifact.clif_ir)
}
