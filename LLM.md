# hanzoai/zen8 — Zen 8 Open Community Training Kit (Apache-2.0 · Native Rust)

`LLM.md` is the canonical AI instruction file for this repository. `AGENTS.md`, `CLAUDE.md`, and `GEMINI.md` are symlinks to `LLM.md`.

## Repository Scope (Public Apache-2.0 OSS)

This repository is the **100% native Rust Zen 8 Open Community Training Kit** (zero Python required). It builds a standalone `zen8` binary designed to plug directly into the `hanzo` CLI and interoperate byte-for-byte with `hanzoai/engine --zen8-overlay`.

- **Native Rust First**: All core training, `.safetensors` overlay I/O, Contamination Firewall (`zen8 decontaminate`), permissive curriculum auditing (`zen8 curriculum`), and Zoo pre-flight verification (`zen8 verify`) live in native Rust (`Cargo.toml`, `src/`). Never add Python as a required runtime dependency.
- **Zero LoRA & Zero Base Drift**: Overlays use strictly Zen 8 Query-Gated Titans TTT-MLP tensors (`model.layers.{L}.zen8_ttt.*` or `zen8.layers.{L}.ttt_*`), exact Step-0 bit-identity (`gamma_ttt = 0.0`), and SHA-256 verified frozen base anchors (`0.0` drift).
- **100% Permissive Curriculum Hygiene**: `curriculum/PERMISSIVE_SOURCES.json` lists only verified `CC-BY-4.0`, `Apache-2.0`, and `MIT` public HuggingFace datasets (zero `CC-BY-SA`, zero unknown licenses).
- **Strictly Public Boundary**: Never commit private holdout benchmark datasets, proprietary internal weights, internal hostnames, or non-public receipts to this repository.
- **TypeScript Standard**: Author any TypeScript examples in `.ts` (never `.js`, `.mjs`, or `.cjs`).

## Build & Test

```bash
cargo test
cargo run -- train --synthetic-smoke --output /tmp/zen8_smoke.safetensors --receipt /tmp/zen8_smoke.receipt.json
cargo run -- verify --overlay /tmp/zen8_smoke.safetensors --receipt /tmp/zen8_smoke.receipt.json
cargo run -- curriculum --list-sources --verify-licenses
```

## Key Files

- `Cargo.toml`, `src/main.rs`, `src/lib.rs` — Standalone native Rust `zen8` CLI and library.
- `src/ttt.rs` — Query-Gated Titans TTT-MLP overlay, 2-stage Kai Epistemic Eviction Gate, transactional `snapshot()` / `rollback()`, analytical AdamW trainer, and 35B single-GPU VRAM planner.
- `src/safetensors_io.rs` — Dual-schema `.safetensors` serializer/deserializer compatible with `hanzoai/engine --zen8-overlay`.
- `src/curriculum.rs` & `curriculum/PERMISSIVE_SOURCES.json` — 11 verified permissive HF sources (`11,893,899` rows).
- `src/decontaminate.rs` — 5-layer native Rust Contamination Firewall for user-supplied `--holdouts` directories.
- `src/zoo.rs`, `zoo/CONTRIBUTE.md`, `zoo/submission_schema.json` — Zoo Labs Foundation community submission protocol & pre-flight verifier.
- `tests/zen8_community_kit.rs` — Full Rust integration & CLI test suite.

## Links

- **Open Weights**: https://huggingface.co/zenlm
- **Zen 8 Portal**: https://hanzo.ai/beta/zen8
- **Research Access**: https://hanzo.ai/beta/research
- **Native Engine**: https://github.com/hanzoai/engine

## Organization

- **Hanzo AI, Inc.** · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **CEO**: Antje Worring (https://www.linkedin.com/in/antje-worring/)
- **Founding CTO**: Zach Kelling (https://www.linkedin.com/in/zeekay/)
