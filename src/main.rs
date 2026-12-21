//! `zen8` — 100% Native Rust CLI for Zen 8 Open Community Training (Zero Python Required).
//!
//! Designed to run standalone (`zen8 ...`) or plug directly into the `hanzo` CLI (`hanzo zen8 ...`)
//! across macOS, Linux, Windows, CUDA, Metal, ROCm, and CPU.

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};

use zen8::curriculum::PermissiveSourcesManifest;
use zen8::decontaminate::run_decontaminate_jsonl;
use zen8::safetensors_io::OverlaySchema;
use zen8::ttt::{
    plan_base_model, run_overlay_training, TrainConfig, Zen8TttConfig, DEFAULT_QSA_LAYERS_35B,
};
use zen8::zoo::{verify_submission, VerifyConfig};

#[derive(Parser, Debug)]
#[command(
    name = "zen8",
    version,
    about = "Zen 8 Open Community Training Kit — 100% Native Rust (zero Python required)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum SchemaArg {
    Canonical,
    Compact,
}

impl From<SchemaArg> for OverlaySchema {
    fn from(v: SchemaArg) -> Self {
        match v {
            SchemaArg::Canonical => OverlaySchema::Canonical,
            SchemaArg::Compact => OverlaySchema::Compact,
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Train a Zen 8 Query-Gated Titans TTT-MLP overlay (0 LoRA, 0.0 base drift) and export `.safetensors`.
    Train {
        /// Run fast offline CPU synthetic smoke training & invariant proof (<2s).
        #[arg(long = "synthetic-smoke", default_value_t = false)]
        synthetic_smoke: bool,

        /// Base HuggingFace model ID or local frozen checkpoint directory.
        #[arg(long = "base-model", default_value = "zenlm/zen7-35b-a3b")]
        base_model: String,

        /// Routed MoE quantization precision for single-GPU 35B training (`3`, `4`, or `bf16`).
        #[arg(long = "routed-bits", default_value = "4")]
        routed_bits: String,

        /// Output `.safetensors` path (100% compatible with `hanzoai/engine --zen8-overlay`).
        #[arg(long = "output", short = 'o', default_value = "zen8_overlay.safetensors")]
        output: PathBuf,

        /// Optional Zoo submission receipt JSON path (defaults to `<output>.receipt.json`).
        #[arg(long = "receipt")]
        receipt: Option<PathBuf>,

        /// Contributor handle recorded in the Zoo receipt.
        #[arg(long = "contributor", default_value = "community-contributor")]
        contributor: String,

        /// Comma-separated physical QSA layer IDs (e.g. `3,7,11,15,19,23,27,31,35,39`).
        #[arg(long = "layers")]
        layers: Option<String>,

        /// Hidden dimension `D` (defaults to `32` for `--synthetic-smoke`, `2048` otherwise).
        #[arg(long = "hidden-size")]
        hidden_size: Option<usize>,

        /// Number of TTT heads `H`.
        #[arg(long = "num-heads")]
        num_heads: Option<usize>,

        /// Per-head TTT key/value width `Dh`.
        #[arg(long = "head-dim")]
        head_dim: Option<usize>,

        /// Sparse TTT-MLP hidden width `F`.
        #[arg(long = "ff-dim")]
        ff_dim: Option<usize>,

        /// Number of outer-loop optimization steps.
        #[arg(long = "steps", default_value_t = 24)]
        steps: usize,

        /// Outer-loop AdamW learning rate.
        #[arg(long = "lr", default_value_t = 0.03)]
        lr: f32,

        /// Deterministic random seed.
        #[arg(long = "seed", default_value_t = 202_600)]
        seed: u64,

        /// Output safetensors tensor key schema (`canonical` = `model.layers.{L}.zen8_ttt.*`, `compact` = `zen8.layers.{L}.ttt_*`).
        #[arg(long = "schema", value_enum, default_value_t = SchemaArg::Canonical)]
        schema: SchemaArg,

        /// Only print hardware/VRAM plan for `--base-model` without executing training.
        #[arg(long = "plan-only", default_value_t = false)]
        plan_only: bool,

        /// Emit machine-readable JSON summary.
        #[arg(long = "json", default_value_t = false)]
        json: bool,
    },

    /// Inspect and verify the 11 permissive (`CC-BY-4.0`, `Apache-2.0`, `MIT`) HuggingFace curriculum sources.
    Curriculum {
        /// List all verified permissive HuggingFace sources.
        #[arg(long = "list-sources", default_value_t = true)]
        list_sources: bool,

        /// Filter sources by curriculum track (e.g. `competitive_code`, `competition_math`, `graduate_stem`, `agentic_terminal`, `knowledge_calibration`).
        #[arg(long = "track")]
        track: Option<String>,

        /// Run strict permissive-license audit (0 CC-BY-SA, 0 unknown).
        #[arg(long = "verify-licenses", default_value_t = false)]
        verify_licenses: bool,

        /// Optional custom manifest JSON path (defaults to embedded `curriculum/PERMISSIVE_SOURCES.json`).
        #[arg(long = "manifest")]
        manifest: Option<PathBuf>,

        /// Emit machine-readable JSON output.
        #[arg(long = "json", default_value_t = false)]
        json: bool,
    },

    /// Run the 5-layer native Rust Contamination Firewall against a user-supplied holdouts directory.
    Decontaminate {
        /// Candidate training JSONL file.
        #[arg(long = "input", short = 'i')]
        input: PathBuf,

        /// Directory or file containing user-supplied evaluation holdouts (`.jsonl`, `.json`, `.txt`).
        #[arg(long = "holdouts")]
        holdouts: PathBuf,

        /// Optional path to write decontaminated clean JSONL rows.
        #[arg(long = "output", short = 'o')]
        output: Option<PathBuf>,

        /// Optional path to write quarantined items & match reasons (JSONL).
        #[arg(long = "quarantine")]
        quarantine: Option<PathBuf>,

        /// Optional path to write summary decontamination audit report (JSON).
        #[arg(long = "report")]
        report: Option<PathBuf>,

        /// 10-gram Jaccard similarity threshold (default `0.15`).
        #[arg(long = "jaccard10", default_value_t = 0.15)]
        jaccard10: f64,

        /// TF-IDF cosine paraphrase threshold (default `0.55`).
        #[arg(long = "cosine", default_value_t = 0.55)]
        cosine: f64,

        /// Optional temporal cutoff date (`YYYY-MM-DD`; strictly later dates are quarantined).
        #[arg(long = "cutoff-date")]
        cutoff_date: Option<String>,

        /// Emit machine-readable JSON summary to stdout.
        #[arg(long = "json", default_value_t = false)]
        json: bool,
    },

    /// Run Zoo Labs Foundation pre-flight submission verification on an overlay `.safetensors` + receipt.
    Verify {
        /// Path to the candidate Zen 8 `.safetensors` overlay.
        #[arg(long = "overlay")]
        overlay: PathBuf,

        /// Optional path to the Zoo submission receipt JSON.
        #[arg(long = "receipt")]
        receipt: Option<PathBuf>,

        /// Optional expected frozen base model SHA-256.
        #[arg(long = "expected-base-sha256")]
        expected_base_sha256: Option<String>,

        /// Maximum allowed per-tensor Frobenius L2 norm (Byzantine guard).
        #[arg(long = "max-tensor-l2", default_value_t = 256.0)]
        max_tensor_l2: f32,

        /// Maximum allowed element-wise absolute value (Byzantine guard).
        #[arg(long = "max-abs-value", default_value_t = 25.0)]
        max_abs_value: f32,

        /// Maximum allowed `|gamma_ttt|` anchor ceiling.
        #[arg(long = "max-gamma-abs", default_value_t = 6.0)]
        max_gamma_abs: f32,

        /// Emit machine-readable JSON output.
        #[arg(long = "json", default_value_t = false)]
        json: bool,
    },

    /// Print Zen 8 architecture overview, Universal Learning Subspace spec, and hardware matrix.
    Info,
}

fn parse_layers(raw: Option<String>, default_layers: &[usize]) -> Result<Vec<usize>> {
    match raw {
        None => Ok(default_layers.to_vec()),
        Some(s) => {
            let mut out = Vec::new();
            for part in s.split(',') {
                let p = part.trim();
                if !p.is_empty() {
                    out.push(p.parse::<usize>()?);
                }
            }
            if out.is_empty() {
                bail!("--layers must contain at least one integer layer ID");
            }
            Ok(out)
        }
    }
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Train {
            synthetic_smoke,
            base_model,
            routed_bits,
            output,
            receipt,
            contributor,
            layers,
            hidden_size,
            num_heads,
            head_dim,
            ff_dim,
            steps,
            lr,
            seed,
            schema,
            plan_only,
            json,
        } => {
            let mut ttt = if synthetic_smoke {
                Zen8TttConfig::synthetic_smoke()
            } else {
                Zen8TttConfig::default()
            };
            if let Some(v) = hidden_size {
                ttt.hidden_size = v;
            }
            if let Some(v) = num_heads {
                ttt.num_heads = v;
            }
            if let Some(v) = head_dim {
                ttt.head_dim = v;
            }
            if let Some(v) = ff_dim {
                ttt.ff_dim = v;
            }
            let default_l: &[usize] = if synthetic_smoke {
                &[3, 7]
            } else {
                DEFAULT_QSA_LAYERS_35B
            };
            let qsa_layers = parse_layers(layers, default_l)?;
            let eff_bits = if synthetic_smoke {
                "synthetic".to_string()
            } else {
                routed_bits
            };

            if plan_only {
                let plan = plan_base_model(&base_model, &eff_bits, &qsa_layers, &ttt)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&plan)?);
                } else {
                    println!("Zen 8 35B Single-GPU Overlay Training Plan (Zero LoRA):");
                    println!("  base_model:         {}", plan.base_model_id);
                    println!("  routed_bits:        {}", plan.routed_bits);
                    println!("  base_sha256:        {}", plan.base_sha256);
                    println!("  qsa_layers:         {:?}", plan.qsa_layer_ids);
                    println!("  overlay_params:     {}", plan.overlay_params);
                    println!("  overlay_size_mb:    {:.2} MiB", plan.overlay_size_mb);
                    println!("  estimated_vram_gib: {:.1} GiB", plan.estimated_vram_gib);
                    println!("  fits_24gib_gpu:     {}", plan.fits_24gib_gpu);
                }
                return Ok(ExitCode::SUCCESS);
            }

            let receipt_path = receipt.unwrap_or_else(|| {
                let mut s = output.as_os_str().to_os_string();
                s.push(".receipt.json");
                PathBuf::from(s)
            });

            let tcfg = TrainConfig {
                base_model_id: if synthetic_smoke {
                    "zenlm/zen8-synthetic-smoke".to_string()
                } else {
                    base_model
                },
                routed_bits: eff_bits,
                contributor_id: contributor,
                qsa_layers,
                ttt,
                steps,
                lr,
                seed,
                schema: schema.into(),
                output_overlay: output,
                output_receipt: Some(receipt_path),
            };
            let report = run_overlay_training(&tcfg)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("Zen 8 Overlay Training Complete (100% Native Rust, Zero LoRA)");
                println!("  overlay_path:       {}", report.overlay_path);
                println!("  overlay_sha256:     {}", report.overlay_sha256);
                if let Some(ref rp) = report.receipt_path {
                    println!("  receipt_path:       {rp}");
                }
                println!("  total_params:       {}", report.total_params);
                println!("  lora_tensors:       {}", report.lora_tensor_count);
                println!("  step0_identity:     {:.1} (PASS)", report.step0_identity_max_abs_diff);
                println!("  base_drift_max_abs: {:.1} (SHA-256 verified)", report.base_drift_max_abs);
                println!(
                    "  gradient_flow:      {}/{} ({:.1}%)",
                    report.trainable_tensors_with_grad,
                    report.trainable_tensors_total,
                    report.gradient_flow_pct
                );
                println!(
                    "  loss:               {:.6} -> {:.6} ({} steps)",
                    report.initial_loss, report.final_loss, report.steps_completed
                );
                println!(
                    "  kai_eviction_gate:  structured_accepted={} noise_rejected_zero_drift={}",
                    report.kai_structured_accepted, report.kai_noise_rejected_zero_drift
                );
                println!("  rollback_diff:      {:.1}", report.rollback_max_abs_diff);
                println!("  reload_diff:        {:.1}", report.reload_max_abs_diff);
                println!("\nRun with hanzo-engine:");
                println!("  hanzo-cli run --zen8-overlay {}", report.overlay_path);
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Curriculum {
            list_sources: _,
            track,
            verify_licenses,
            manifest,
            json,
        } => {
            let m = match manifest {
                Some(ref p) => PermissiveSourcesManifest::load_from_path(p)?,
                None => PermissiveSourcesManifest::load_embedded()?,
            };
            if verify_licenses {
                m.verify_strictly_permissive()?;
            }
            let filtered = m.filter_track(track.as_deref());
            if json {
                println!("{}", serde_json::to_string_pretty(&filtered)?);
            } else {
                println!(
                    "Zen 8 Permissive Curriculum Manifest ({} sources, {} indexed rows — 100% CC-BY-4.0 / Apache-2.0 / MIT)",
                    m.total_sources, m.total_indexed_rows
                );
                println!(
                    "{:<46} {:<22} {:<12} {:>12}",
                    "REPO_ID", "TRACK", "LICENSE", "ROWS"
                );
                println!("{}", "-".repeat(96));
                for s in &filtered {
                    println!(
                        "{:<46} {:<22} {:<12} {:>12}",
                        s.repo_id, s.track, s.license, s.rows
                    );
                }
                if verify_licenses {
                    println!("\nLicense Audit: PASS (0 CC-BY-SA, 0 unknown licenses)");
                }
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Decontaminate {
            input,
            holdouts,
            output,
            quarantine,
            report,
            jaccard10,
            cosine,
            cutoff_date,
            json,
        } => {
            let rep = run_decontaminate_jsonl(
                &input,
                &holdouts,
                output.as_deref(),
                quarantine.as_deref(),
                report.as_deref(),
                jaccard10,
                cosine,
                cutoff_date,
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!("Zen 8 Native Rust Contamination Firewall Report");
                println!("  holdouts_indexed: {}", rep.holdout_items_indexed);
                println!("  scanned:          {}", rep.scanned);
                println!("  accepted_clean:   {}", rep.accepted);
                println!(
                    "  quarantined:      {} ({:.3}%)",
                    rep.quarantined, rep.leakage_rate_pct
                );
                if !rep.quarantined_by_reason.is_empty() {
                    println!("  by_reason:        {:?}", rep.quarantined_by_reason);
                }
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Verify {
            overlay,
            receipt,
            expected_base_sha256,
            max_tensor_l2,
            max_abs_value,
            max_gamma_abs,
            json,
        } => {
            let vcfg = VerifyConfig {
                expected_base_sha256,
                max_tensor_l2,
                max_abs_value,
                max_gamma_abs,
            };
            let rep = verify_submission(&overlay, receipt.as_deref(), &vcfg)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "Zen 8 Zoo Pre-Flight Verification: {}",
                    if rep.passed { "PASS" } else { "REJECT" }
                );
                println!("  overlay:          {}", rep.overlay_path);
                println!("  overlay_sha256:   {}", rep.overlay_sha256);
                println!("  qsa_layers:       {:?}", rep.qsa_layer_ids);
                println!("  total_params:     {}", rep.total_params);
                println!("  lora_tensors:     {}", rep.lora_tensor_count);
                println!("  private_tensors:  {}", rep.private_tensor_count);
                println!("  max_tensor_l2:    {:.4}", rep.max_tensor_l2_observed);
                println!("  max_abs_value:    {:.4}", rep.max_abs_value_observed);
                println!("  max_gamma_abs:    {:.4}", rep.max_gamma_abs_observed);
                println!("  receipt_verified: {}", rep.receipt_verified);
                println!("  checks_passed:    {}", rep.checks_passed.join(", "));
                if !rep.failures.is_empty() {
                    println!("  FAILURES:");
                    for f in &rep.failures {
                        println!("    - {f}");
                    }
                }
            }
            if rep.passed {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(2))
            }
        }

        Commands::Info => {
            println!("Zen 8 Open Community Training Kit (Apache-2.0 · 100% Native Rust)");
            println!("Universal Learning Subspace:");
            println!("  W_i = W_base + U_g Z_i V_g^T + ΔW_i^private");
            println!("  - W_base:        Frozen foundation (0.0 SHA-256 drift)");
            println!("  - U_g Z_i V_g^T: Shared Zen 8 TTT-MLP overlay (40–215 MB .safetensors, 0 LoRA)");
            println!("  - ΔW_i^private:  Strictly local private memory (NEVER uploaded)");
            println!("\nSingle-Machine 35B Overlay Hardware Matrix (~21.5 GiB VRAM in INT4 routed mode):");
            println!("  - NVIDIA RTX 4090 / 5090 (24–32 GiB CUDA)");
            println!("  - NVIDIA RTX PRO 6000 / DGX Spark / Thor (48–128 GiB CUDA/Unified)");
            println!("  - Apple Mac Studio M2/M3/M4 Ultra (64–512 GiB Metal Unified)");
            println!("  - AMD Ryzen AI Max+ Strix Halo / Radeon RX (32–128 GiB ROCm/Vulkan)");
            println!("\nLinks:");
            println!("  - Open Weights:    https://huggingface.co/zenlm");
            println!("  - Zen 8 Portal:    https://hanzo.ai/beta/zen8");
            println!("  - Research Access: https://hanzo.ai/beta/research");
            println!("  - Open Engine:     https://github.com/hanzoai/engine");
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
