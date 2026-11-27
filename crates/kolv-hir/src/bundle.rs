//! Method Bundle resolution and validation helpers.

use kolv_diag::{ConceptTag, Diagnostic, codes};
use kolv_syntax::PassMode;

use crate::hir::{BundleId, HirBundle, HirModule, TypeExpr};

/// Validates bundle definitions for duplicate access arms and builds lookup indices.
pub fn validate_bundles(module: &HirModule, diagnostics: &mut Vec<Diagnostic>) -> Vec<BundleEntry> {
    let mut entries = Vec::with_capacity(module.bundles.len());
    for bundle in &module.bundles {
        let mut has_in = false;
        let mut has_inout = false;
        let mut has_take = false;

        for arm in &bundle.arms {
            let slot = match arm.mode {
                PassMode::In => &mut has_in,
                PassMode::Inout => &mut has_inout,
                PassMode::Take => &mut has_take,
            };
            if *slot {
                diagnostics.push(
                    Diagnostic::error(
                        codes::E0301_MISSING_BUNDLE_MODE,
                        format!(
                            "duplicate `{:?}` arm in bundle `{}`",
                            arm.mode, bundle.method_name
                        ),
                    )
                    .with_primary_label(arm.span, "duplicate access-mode arm")
                    .with_concept(ConceptTag::BorrowMode),
                );
            }
            *slot = true;
        }
        entries.push(BundleEntry::from_hir(bundle));
    }
    entries
}

/// Compact descriptor of one [`HirBundle`] keyed by `(target_type_name, method_name)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleEntry {
    pub id: BundleId,
    pub target_name: String,
    pub method_name: String,
    pub arms: Vec<(PassMode, TypeExpr)>,
}

impl BundleEntry {
    pub fn from_hir(bundle: &HirBundle) -> Self {
        let target_name = match &bundle.target_ty {
            TypeExpr::Named { path, .. } => path.last().cloned().unwrap_or_default(),
            _ => "<anon>".to_owned(),
        };
        Self {
            id: bundle.id,
            target_name,
            method_name: bundle.method_name.clone(),
            arms: bundle
                .arms
                .iter()
                .map(|a| (a.mode, a.ret_ty.clone()))
                .collect(),
        }
    }

    pub fn arm_return(&self, mode: PassMode) -> Option<&TypeExpr> {
        self.arms.iter().find(|(m, _)| *m == mode).map(|(_, ty)| ty)
    }
}
