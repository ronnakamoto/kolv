//! WebAssembly Interface Types (WIT) generation from Kolv MIR module signatures.

use std::fmt::Write as _;

use kolv_mir::{MirFn, MirModule};
use kolv_types::Ty;

/// Generates a Component Model `.wit` interface description for exported functions in `mir`.
pub fn generate_wit(package_name: &str, mir: &MirModule) -> String {
    let pkg_ident = sanitize_wit_ident(package_name);
    let mut out = String::new();
    let _ = writeln!(out, "package kolv:{pkg_ident}@0.1.0;\n");
    let _ = writeln!(out, "world {pkg_ident} {{");

    for f in &mir.functions {
        if let Some(sig) = render_wit_fn(f) {
            let _ = writeln!(out, "  export {sig}");
        }
    }

    let _ = writeln!(out, "}}");
    out
}

/// Converts a Kolv identifier to a canonical kebab-case WIT export name.
pub fn to_wit_name(name: &str) -> String {
    sanitize_wit_ident(name)
}

fn sanitize_wit_ident(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        "module".to_owned()
    } else if trimmed.as_bytes()[0].is_ascii_digit() {
        format!("m-{trimmed}")
    } else {
        trimmed.to_owned()
    }
}

/// Returns `true` when `f` has a Canonical-ABI-compatible signature for WIT Component export.
pub(crate) fn is_component_export_fn(f: &MirFn) -> bool {
    !f.is_closure
        && f.export_symbol.is_none()
        && !f.name.contains("::")
        && !f.name.contains('.')
        && !f.uses_dps
        && f.params
            .iter()
            .all(|p| component_scalar_wit_ty(&p.ty).is_some())
        && (f.ret_ty == Ty::Unit || component_scalar_wit_ty(&f.ret_ty).is_some())
}

fn render_wit_fn(f: &MirFn) -> Option<String> {
    if !is_component_export_fn(f) {
        return None;
    }
    let mut params = Vec::with_capacity(f.params.len());
    for p in &f.params {
        let wt = component_scalar_wit_ty(&p.ty)?;
        params.push(format!("{}: {wt}", sanitize_wit_ident(&p.name)));
    }
    let name = to_wit_name(&f.name);
    if f.ret_ty == Ty::Unit {
        Some(format!("{name}: func({});", params.join(", ")))
    } else {
        let rt = component_scalar_wit_ty(&f.ret_ty)?;
        Some(format!("{name}: func({}) -> {rt};", params.join(", ")))
    }
}

fn component_scalar_wit_ty(ty: &Ty) -> Option<&'static str> {
    match ty {
        Ty::Int | Ty::I64 => Some("s64"),
        Ty::U64 => Some("u64"),
        Ty::F64 => Some("f64"),
        Ty::F32 => Some("f32"),
        Ty::Named { name, .. } if name == "Id" => Some("u64"),
        _ => None,
    }
}
