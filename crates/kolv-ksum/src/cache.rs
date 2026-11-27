//! Content-addressed CGU `.ksum` artifact cache with fine-grained dependency fingerprinting and LRU GC.

use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use kolv_diag::Diagnostic;
use rustc_hash::FxHasher;

use crate::codec::{decode_ksum, encode_ksum};
use crate::summary::KsumFile;

/// Explanation trace recorded for every cache lookup (`--explain-cache`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheTrace {
    pub module: String,
    pub fingerprint: u64,
    pub hit: bool,
    pub reason: String,
    pub path: PathBuf,
}

/// Disk-backed content-addressed summary & CGU cache scoped to `.kolv/cache/<target>/<backend>`.
#[derive(Debug, Clone)]
pub struct CguCache {
    pub root: PathBuf,
    pub max_bytes: u64,
}

impl CguCache {
    pub fn new(root: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self {
            root: root.into(),
            max_bytes,
        }
    }

    /// Computes a deterministic CGU fingerprint over ABI version, opt level, MIR hash, and only referenced deps.
    pub fn compute_cgu_fingerprint(
        abi_version: u16,
        opt_flags: &str,
        mir_hash: u64,
        dep_summary_hashes: &[(String, u64)],
    ) -> u64 {
        let mut h = FxHasher::default();
        abi_version.hash(&mut h);
        opt_flags.hash(&mut h);
        mir_hash.hash(&mut h);
        let mut sorted: Vec<(&str, u64)> = dep_summary_hashes
            .iter()
            .map(|(n, v)| (n.as_str(), *v))
            .collect();
        sorted.sort_unstable();
        for (name, sh) in sorted {
            name.hash(&mut h);
            sh.hash(&mut h);
        }
        h.finish()
    }

    pub fn entry_path(&self, module: &str, fingerprint: u64) -> PathBuf {
        self.artifact_path(module, fingerprint, "ksum")
    }

    pub fn artifact_path(&self, module: &str, fingerprint: u64, ext: &str) -> PathBuf {
        let safe_name = module.replace(['/', '\\', ':', '.'], "_");
        self.root
            .join(format!("{safe_name}_{fingerprint:016x}.{ext}"))
    }

    pub fn lookup_artifact(&self, module: &str, fingerprint: u64, ext: &str) -> Option<Vec<u8>> {
        let path = self.artifact_path(module, fingerprint, ext);
        fs::read(path).ok()
    }

    pub fn store_artifact(
        &self,
        module: &str,
        fingerprint: u64,
        ext: &str,
        bytes: &[u8],
    ) -> std::io::Result<PathBuf> {
        fs::create_dir_all(&self.root)?;
        let path = self.artifact_path(module, fingerprint, ext);
        fs::write(&path, bytes)?;
        self.evict_over_cap();
        Ok(path)
    }

    pub fn lookup_ksum(&self, module: &str, fingerprint: u64) -> (Option<KsumFile>, CacheTrace) {
        let path = self.entry_path(module, fingerprint);
        if !path.exists() {
            return (
                None,
                CacheTrace {
                    module: module.to_owned(),
                    fingerprint,
                    hit: false,
                    reason: "cache miss: no matching CGU fingerprint".to_owned(),
                    path,
                },
            );
        }

        let Ok(bytes) = fs::read(&path) else {
            return (
                None,
                CacheTrace {
                    module: module.to_owned(),
                    fingerprint,
                    hit: false,
                    reason: "cache miss: unreadable cache entry".to_owned(),
                    path,
                },
            );
        };
        if let Ok(ksum) = decode_ksum(&bytes) {
            (
                Some(ksum),
                CacheTrace {
                    module: module.to_owned(),
                    fingerprint,
                    hit: true,
                    reason: "cache hit: exact interface & dependency summary match".to_owned(),
                    path,
                },
            )
        } else {
            (
                None,
                CacheTrace {
                    module: module.to_owned(),
                    fingerprint,
                    hit: false,
                    reason: "cache miss: corrupted cached entry".to_owned(),
                    path,
                },
            )
        }
    }

    pub fn store_ksum(
        &self,
        module: &str,
        fingerprint: u64,
        ksum: &KsumFile,
    ) -> Result<PathBuf, Box<Diagnostic>> {
        if let Err(err) = fs::create_dir_all(&self.root) {
            return Err(Box::new(Diagnostic::error(
                kolv_diag::codes::E0801_CORRUPT_KSUM,
                format!("cannot create cache dir {}: {err}", self.root.display()),
            )));
        }
        let encoded = encode_ksum(ksum)?;
        let path = self.entry_path(module, fingerprint);
        if let Err(err) = fs::write(&path, encoded) {
            return Err(Box::new(Diagnostic::error(
                kolv_diag::codes::E0801_CORRUPT_KSUM,
                format!("failed to write cache entry {}: {err}", path.display()),
            )));
        }
        self.evict_over_cap();
        Ok(path)
    }

    pub fn clean(&self) -> std::io::Result<usize> {
        if !self.root.exists() {
            return Ok(0);
        }
        let mut removed = 0usize;
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            if remove_if_ksum(&entry.path()) {
                removed += 1;
            }
        }
        Ok(removed)
    }

    fn evict_over_cap(&self) {
        if self.max_bytes == 0 || !self.root.exists() {
            return;
        }
        let Ok(entries) = fs::read_dir(&self.root) else {
            return;
        };
        let mut files: Vec<(PathBuf, u64, SystemTime)> = entries
            .filter_map(Result::ok)
            .filter_map(|e| {
                let p = e.path();
                let meta = e.metadata().ok()?;
                if !meta.is_file() {
                    return None;
                }
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                Some((p, meta.len(), mtime))
            })
            .collect();

        let mut total: u64 = files.iter().map(|(_, sz, _)| *sz).sum();
        if total <= self.max_bytes {
            return;
        }
        files.sort_by_key(|(_, _, t)| *t);
        for (path, sz, _) in files {
            if total <= self.max_bytes {
                break;
            }
            if remove_if_ksum(&path) {
                total = total.saturating_sub(sz);
            }
        }
    }
}

fn remove_if_ksum(path: &Path) -> bool {
    if matches!(
        path.extension().and_then(|s| s.to_str()),
        Some("ksum" | "o" | "bc")
    ) {
        fs::remove_file(path).is_ok()
    } else {
        false
    }
}
