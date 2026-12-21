//! Zoo Labs Foundation Community Submission Pre-Flight Verifier (`zen8 verify`).
//!
//! Enforces strict safety, integrity, and Byzantine-resistance checks on every candidate
//! Zen 8 `.safetensors` overlay + JSON receipt before community aggregation:
//! 1. **Zero LoRA Gate**: rejects any tensor whose key contains `lora`.
//! 2. **Zero Private Delta Gate**: rejects any `private` tensor key or `contains_private_delta == true`.
//! 3. **Exact Zen 8 Overlay Schema**: validates all required QSA layer tensors & consistent shapes.
//! 4. **Strict Finiteness**: rejects any `NaN` or `Inf` value across every tensor (F32/BF16/F16).
//! 5. **Byzantine Norm & Anchor Bounds**: enforces Frobenius L2 ceiling, element-wise max-abs
//!    ceiling, and `|gamma_ttt|` anchor ceiling to block norm-explosion poisoning.
//! 6. **Frozen Base SHA-256 Verification**: verifies `base_sha256_before == base_sha256_after`,
//!    `base_drift_max_abs == 0.0`, and matches `--expected-base-sha256` if specified.
//! 7. **Deterministic Receipt & File SHA-256**: verifies `.safetensors` file digest and canonical
//!    receipt SHA-256 signature.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::safetensors_io::{inspect_safetensors, load_overlay_safetensors};
use crate::{sha256_bytes, sha256_file};

/// Canonical Zoo Labs Foundation overlay submission receipt (`zoo/submission_schema.json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZooReceipt {
    pub schema: String,
    pub created_utc: String,
    pub contributor_id: String,
    pub base_model_id: String,
    pub base_sha256_before: String,
    pub base_sha256_after: String,
    pub base_drift_max_abs: f32,
    pub overlay_filename: String,
    pub overlay_sha256: String,
    pub overlay_bytes: u64,
    pub overlay_schema: String,
    pub qsa_layer_ids: Vec<usize>,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ff_dim: usize,
    pub total_params: usize,
    pub lora_tensor_count: usize,
    pub contains_private_delta: bool,
    pub step0_identity_max_abs_diff: f32,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub steps_completed: usize,
    pub curriculum_sources: Vec<String>,
    pub decontamination_leaks: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware_profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routed_bits: Option<String>,
    pub receipt_sha256: String,
}

impl ZooReceipt {
    /// Compute deterministic SHA-256 over the canonical receipt payload (with `receipt_sha256` blanked).
    pub fn compute_canonical_sha256(&self) -> Result<String> {
        let mut copy = self.clone();
        copy.receipt_sha256.clear();
        let canonical_json = serde_json::to_string(&copy)?;
        Ok(sha256_bytes(canonical_json.as_bytes()))
    }

    /// Populate `self.receipt_sha256` deterministically.
    pub fn seal(&mut self) {
        self.receipt_sha256 = self
            .compute_canonical_sha256()
            .expect("ZooReceipt serialization must succeed");
    }
}

/// Configurable pre-flight verification bounds.
#[derive(Clone, Debug)]
pub struct VerifyConfig {
    /// Optional expected frozen base SHA-256 to pin submissions to a specific foundation checkpoint.
    pub expected_base_sha256: Option<String>,
    /// Maximum allowed per-tensor Frobenius L2 norm (blocks Byzantine norm-explosion poisoning).
    pub max_tensor_l2: f32,
    /// Maximum allowed element-wise absolute value in any tensor.
    pub max_abs_value: f32,
    /// Maximum allowed `|gamma_ttt|` magnitude (Base-Anchor OGP stability ceiling).
    pub max_gamma_abs: f32,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            expected_base_sha256: None,
            max_tensor_l2: 256.0,
            max_abs_value: 25.0,
            max_gamma_abs: 6.0,
        }
    }
}

/// Detailed pre-flight verification result emitted by `zen8 verify`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerificationReport {
    pub passed: bool,
    pub overlay_path: String,
    pub overlay_sha256: String,
    pub overlay_bytes: u64,
    pub tensor_count: usize,
    pub lora_tensor_count: usize,
    pub private_tensor_count: usize,
    pub qsa_layer_ids: Vec<usize>,
    pub total_params: usize,
    pub max_tensor_l2_observed: f32,
    pub max_abs_value_observed: f32,
    pub max_gamma_abs_observed: f32,
    pub receipt_verified: bool,
    pub checks_passed: Vec<String>,
    pub failures: Vec<String>,
}

fn is_hex_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Run all Zoo Labs Foundation community pre-flight verification gates on an overlay + optional receipt.
pub fn verify_submission(
    overlay_path: &Path,
    receipt_path: Option<&Path>,
    cfg: &VerifyConfig,
) -> Result<VerificationReport> {
    let mut checks_passed = Vec::new();
    let mut failures = Vec::new();

    if !overlay_path.is_file() {
        anyhow::bail!("overlay file not found: '{}'", overlay_path.display());
    }
    let overlay_sha256 = sha256_file(overlay_path)?;
    let overlay_bytes = fs::metadata(overlay_path)?.len();

    let raw_tensors = inspect_safetensors(overlay_path)?;
    let tensor_count = raw_tensors.len();
    if tensor_count == 0 {
        failures.push("overlay contains 0 tensors".to_string());
    }

    // Gate 1 & 2: Zero LoRA + Zero Private Delta tensors + Finiteness + Byzantine Norm Bounds
    let mut lora_tensor_count = 0usize;
    let mut private_tensor_count = 0usize;
    let mut non_finite_hits = 0usize;
    let mut max_l2 = 0.0f32;
    let mut max_abs = 0.0f32;
    let mut max_gamma_abs = 0.0f32;

    for t in &raw_tensors {
        let lower = t.name.to_ascii_lowercase();
        if lower.contains("lora") {
            lora_tensor_count += 1;
            failures.push(format!("forbidden LoRA tensor detected: '{}'", t.name));
        }
        if lower.contains("private") {
            private_tensor_count += 1;
            failures.push(format!(
                "forbidden private-subspace tensor detected: '{}'",
                t.name
            ));
        }

        let mut sq_sum = 0.0f64;
        let mut t_max_abs = 0.0f32;
        for &v in &t.values_f32 {
            if !v.is_finite() {
                non_finite_hits += 1;
                if non_finite_hits <= 3 {
                    failures.push(format!("non-finite value ({v}) in tensor '{}'", t.name));
                }
                continue;
            }
            let av = v.abs();
            if av > t_max_abs {
                t_max_abs = av;
            }
            sq_sum += (v as f64) * (v as f64);
        }
        let t_l2 = sq_sum.sqrt() as f32;
        max_l2 = max_l2.max(t_l2);
        max_abs = max_abs.max(t_max_abs);

        if t_l2 > cfg.max_tensor_l2 {
            failures.push(format!(
                "Byzantine norm bound exceeded: tensor '{}' L2={t_l2:.3} > {:.3}",
                t.name, cfg.max_tensor_l2
            ));
        }
        if t_max_abs > cfg.max_abs_value {
            failures.push(format!(
                "Byzantine max-abs bound exceeded: tensor '{}' max_abs={t_max_abs:.3} > {:.3}",
                t.name, cfg.max_abs_value
            ));
        }
        if lower.ends_with(".gamma_ttt") || lower.ends_with(".ttt_gamma") {
            max_gamma_abs = max_gamma_abs.max(t_max_abs);
            if t_max_abs > cfg.max_gamma_abs {
                failures.push(format!(
                    "Base-Anchor OGP gamma_ttt bound exceeded: '{}' |gamma|={t_max_abs:.3} > {:.3}",
                    t.name, cfg.max_gamma_abs
                ));
            }
        }
    }

    if lora_tensor_count == 0 {
        checks_passed.push("zero_lora_tensors".to_string());
    }
    if private_tensor_count == 0 {
        checks_passed.push("zero_private_delta_tensors".to_string());
    }
    if non_finite_hits == 0 {
        checks_passed.push("strict_finiteness_f32_bf16".to_string());
    }
    if max_l2 <= cfg.max_tensor_l2 && max_abs <= cfg.max_abs_value && max_gamma_abs <= cfg.max_gamma_abs {
        checks_passed.push("byzantine_norm_and_anchor_bounds".to_string());
    }

    // Gate 3: Exact Zen 8 dual-schema validation
    let mut qsa_layer_ids = Vec::new();
    let mut total_params = 0usize;
    let mut parsed_overlay = None;
    match load_overlay_safetensors(overlay_path) {
        Ok((ov, schema)) => {
            qsa_layer_ids = ov.layer_ids();
            total_params = ov.total_params();
            // Verify consistent dimensions across all QSA layers
            let mut dims_ok = true;
            let mut ref_dims = None;
            for (&lid, lw) in &ov.layers {
                let cur = (lw.hidden_size, lw.num_heads, lw.head_dim, lw.ff_dim);
                match ref_dims {
                    None => ref_dims = Some(cur),
                    Some(prev) if prev != cur => {
                        dims_ok = false;
                        failures.push(format!(
                            "inconsistent layer dimensions at layer {lid}: {cur:?} != {prev:?}"
                        ));
                    }
                    _ => {}
                }
            }
            if dims_ok {
                checks_passed.push(format!("zen8_schema_valid({})", schema.as_str()));
            }
            parsed_overlay = Some((ov, schema));
        }
        Err(e) => {
            failures.push(format!("overlay schema validation failed: {e}"));
        }
    }

    // Gate 4: Optional (recommended mandatory for Zoo) Receipt Verification
    let mut receipt_verified = false;
    if let Some(rp) = receipt_path {
        let raw = fs::read_to_string(rp)
            .with_context(|| format!("failed to read receipt '{}'", rp.display()))?;
        let receipt: ZooReceipt = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse ZooReceipt JSON '{}'", rp.display()))?;

        let mut r_ok = true;
        if receipt.schema != "zen8_zoo_submission_receipt/v1" {
            r_ok = false;
            failures.push(format!("unexpected receipt schema '{}'", receipt.schema));
        }
        if receipt.lora_tensor_count != 0 {
            r_ok = false;
            failures.push(format!(
                "receipt reports non-zero lora_tensor_count={}",
                receipt.lora_tensor_count
            ));
        }
        if receipt.contains_private_delta {
            r_ok = false;
            failures.push("receipt declares contains_private_delta=true (strictly prohibited)".to_string());
        }
        if receipt.decontamination_leaks != 0 {
            r_ok = false;
            failures.push(format!(
                "receipt reports decontamination_leaks={} (must be 0)",
                receipt.decontamination_leaks
            ));
        }
        if receipt.step0_identity_max_abs_diff != 0.0 {
            r_ok = false;
            failures.push(format!(
                "receipt reports non-zero step0_identity_max_abs_diff={}",
                receipt.step0_identity_max_abs_diff
            ));
        }
        if !is_hex_sha256(&receipt.base_sha256_before) || !is_hex_sha256(&receipt.base_sha256_after) {
            r_ok = false;
            failures.push("receipt base_sha256_before/after must be valid 64-hex SHA-256".to_string());
        } else if receipt.base_sha256_before != receipt.base_sha256_after || receipt.base_drift_max_abs != 0.0 {
            r_ok = false;
            failures.push(format!(
                "frozen base SHA-256 drift detected: before={} after={} drift={}",
                receipt.base_sha256_before, receipt.base_sha256_after, receipt.base_drift_max_abs
            ));
        } else {
            checks_passed.push("frozen_base_sha256_zero_drift".to_string());
        }
        if let Some(ref expected) = cfg.expected_base_sha256 {
            if receipt.base_sha256_before != *expected {
                r_ok = false;
                failures.push(format!(
                    "base SHA-256 mismatch: receipt has '{}', expected '{}'",
                    receipt.base_sha256_before, expected
                ));
            } else {
                checks_passed.push("expected_base_sha256_match".to_string());
            }
        }
        if receipt.overlay_sha256 != overlay_sha256 {
            r_ok = false;
            failures.push(format!(
                "overlay SHA-256 mismatch: file={overlay_sha256}, receipt={}",
                receipt.overlay_sha256
            ));
        } else if receipt.overlay_bytes != overlay_bytes {
            r_ok = false;
            failures.push(format!(
                "overlay size mismatch: file={overlay_bytes}, receipt={}",
                receipt.overlay_bytes
            ));
        } else {
            checks_passed.push("overlay_sha256_integrity".to_string());
        }

        if let Some((ref ov, _)) = parsed_overlay {
            if receipt.total_params != ov.total_params() || receipt.qsa_layer_ids != ov.layer_ids() {
                r_ok = false;
                failures.push(
                    "receipt total_params or qsa_layer_ids does not match safetensors payload"
                        .to_string(),
                );
            }
        }

        let expected_receipt_hash = receipt.compute_canonical_sha256()?;
        if receipt.receipt_sha256 != expected_receipt_hash {
            r_ok = false;
            failures.push(format!(
                "receipt SHA-256 tampered or mismatched: got '{}', expected '{expected_receipt_hash}'",
                receipt.receipt_sha256
            ));
        } else {
            checks_passed.push("deterministic_receipt_sha256".to_string());
        }

        receipt_verified = r_ok;
    }

    Ok(VerificationReport {
        passed: failures.is_empty(),
        overlay_path: overlay_path.display().to_string(),
        overlay_sha256,
        overlay_bytes,
        tensor_count,
        lora_tensor_count,
        private_tensor_count,
        qsa_layer_ids,
        total_params,
        max_tensor_l2_observed: max_l2,
        max_abs_value_observed: max_abs,
        max_gamma_abs_observed: max_gamma_abs,
        receipt_verified,
        checks_passed,
        failures,
    })
}
