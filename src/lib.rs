//! # Zen 8 Open Community Training Kit (100% Native Rust)
//!
//! Apache-2.0 standalone Rust library and CLI (`zen8`) enabling public community training
//! of real Zen 8 Query-Gated Titans TTT-MLP overlays on a single `>= 24 GiB` GPU or
//! unified-memory workstation (`~21.5 GiB` VRAM for 35B overlays, `0` LoRA, `0.0` base drift)
//! with **zero Python required**.
//!
//! ## Modules
//! - [`ttt`] — Query-Gated Titans TTT-MLP overlay architecture, 2-stage Kai Epistemic Eviction
//!   Gate, transactional `snapshot()` / `rollback()`, analytical outer-loop AdamW trainer,
//!   and 35B hardware/VRAM planner.
//! - [`safetensors_io`] — Dual-schema `.safetensors` serializer/deserializer 100% compatible with
//!   `hanzoai/engine --zen8-overlay` (`model.layers.{L}.zen8_ttt.*` and `zen8.layers.{L}.ttt_*`).
//! - [`curriculum`] — 11 verified permissive (`CC-BY-4.0`, `Apache-2.0`, `MIT`) HuggingFace
//!   dataset manifest (`11.89M+` rows, zero `CC-BY-SA`, zero unknown licenses).
//! - [`decontaminate`] — 5-layer native Rust Contamination Firewall (temporal cutoff, normalized
//!   exact + stem match, ID/title/URL blocklist, 13-gram/8-gram/10-gram Jaccard, and TF-IDF
//!   cosine paraphrase detection).
//! - [`zoo`] — Zoo Labs Foundation community submission pre-flight validator (zero-LoRA,
//!   zero-private-delta, schema/shape integrity, strict finiteness, Byzantine L2 norm bounds,
//!   frozen base SHA-256 verification, and deterministic receipt SHA-256).

pub mod curriculum;
pub mod decontaminate;
pub mod safetensors_io;
pub mod ttt;
pub mod zoo;

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};

/// Compute lowercase hex SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Compute lowercase hex SHA-256 of a file on disk using streaming buffered reads.
pub fn sha256_file(path: &Path) -> Result<String> {
    let file =
        File::open(path).with_context(|| format!("failed to open '{}' for SHA-256", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Format current UTC time as ISO-8601 `YYYY-MM-DDTHH:MM:SSZ` without external date crates.
pub fn utc_now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_unix_secs_iso(secs)
}

/// Convert Unix epoch seconds to ISO-8601 UTC string (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_unix_secs_iso(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    // Howard Hinnant civil-from-days algorithm (Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}
