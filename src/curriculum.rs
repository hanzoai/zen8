//! Permissive Curriculum Manifest & License Audit (`curriculum/PERMISSIVE_SOURCES.json`).
//!
//! Strictly permits ONLY verified `cc-by-4.0`, `apache-2.0`, and `mit` public HuggingFace
//! datasets (`11` corpora, `11,893,899` indexed rows). Zero `cc-by-sa` and zero unknown licenses.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// Embedded canonical manifest so `zen8 curriculum` works from any working directory.
pub const EMBEDDED_PERMISSIVE_SOURCES_JSON: &str =
    include_str!("../curriculum/PERMISSIVE_SOURCES.json");

pub const ALLOWED_PERMISSIVE_LICENSES: &[&str] = &["cc-by-4.0", "apache-2.0", "mit"];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LicensePolicy {
    pub allowed_licenses: Vec<String>,
    pub excluded_licenses: Vec<String>,
    pub notes: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetSplit {
    pub config: String,
    pub split: String,
    pub num_rows: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PermissiveSource {
    pub repo_id: String,
    pub track: String,
    pub role: String,
    pub license: String,
    pub commit_sha: String,
    pub rows: u64,
    pub splits: Vec<DatasetSplit>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PermissiveSourcesManifest {
    pub schema: String,
    pub license_policy: LicensePolicy,
    pub total_sources: usize,
    pub total_indexed_rows: u64,
    pub sources: Vec<PermissiveSource>,
}

impl PermissiveSourcesManifest {
    /// Load the embedded canonical permissive sources manifest.
    pub fn load_embedded() -> Result<Self> {
        let m: Self = serde_json::from_str(EMBEDDED_PERMISSIVE_SOURCES_JSON)
            .context("failed to parse embedded PERMISSIVE_SOURCES.json")?;
        m.verify_strictly_permissive()?;
        Ok(m)
    }

    /// Load a permissive sources manifest from a custom file path.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read '{}'", path.display()))?;
        let m: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse JSON '{}'", path.display()))?;
        m.verify_strictly_permissive()?;
        Ok(m)
    }

    /// Enforce strict permissive license hygiene (zero CC-BY-SA, zero unknown licenses).
    pub fn verify_strictly_permissive(&self) -> Result<()> {
        let allowed: BTreeSet<&str> = ALLOWED_PERMISSIVE_LICENSES.iter().copied().collect();
        if self.sources.is_empty() {
            bail!("permissive manifest contains zero sources");
        }
        let mut sum_rows = 0u64;
        for src in &self.sources {
            let lic = src.license.trim().to_ascii_lowercase();
            if lic.contains("sa") || lic.contains("gpl") || lic == "unknown" || !allowed.contains(lic.as_str()) {
                bail!(
                    "non-permissive or disallowed license '{}' on dataset '{}'",
                    src.license,
                    src.repo_id
                );
            }
            if src.commit_sha.len() < 7 {
                bail!("dataset '{}' missing pinned commit_sha", src.repo_id);
            }
            sum_rows = sum_rows.saturating_add(src.rows);
        }
        if self.total_sources != self.sources.len() {
            bail!(
                "total_sources mismatch: manifest declares {}, found {}",
                self.total_sources,
                self.sources.len()
            );
        }
        if self.total_indexed_rows != sum_rows {
            bail!(
                "total_indexed_rows mismatch: manifest declares {}, sum is {}",
                self.total_indexed_rows,
                sum_rows
            );
        }
        Ok(())
    }

    /// Filter sources by optional curriculum track (e.g. `competitive_code`, `competition_math`).
    pub fn filter_track(&self, track: Option<&str>) -> Vec<&PermissiveSource> {
        match track {
            None => self.sources.iter().collect(),
            Some(t) => self
                .sources
                .iter()
                .filter(|s| s.track.eq_ignore_ascii_case(t))
                .collect(),
        }
    }

    /// Return the set of verified permissive HuggingFace repo IDs.
    pub fn allowed_repo_ids(&self) -> BTreeSet<String> {
        self.sources
            .iter()
            .map(|s| s.repo_id.to_ascii_lowercase())
            .collect()
    }
}
