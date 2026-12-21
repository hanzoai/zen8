# Zen 8 — Open Community Training Kit (Apache-2.0 · 100% Native Rust)

**Train real 35B Zen 8 Query-Gated Titans TTT-MLP overlays on a single `>= 24 GiB` GPU or unified-memory workstation (`~21.5 GiB` VRAM, `0` LoRA, `0.0` base drift) — 100% native Rust, zero Python required.**

> Runs everywhere via the native `zen8` / `hanzo` CLI across macOS (Apple Silicon Metal), Linux (NVIDIA CUDA / AMD ROCm / Vulkan), Windows, and CPU.

---

## Architecture & Universal Learning Subspace

Zen 8 attaches compact, nonlinear **Query-Gated Titans Test-Time Training (TTT-MLP)** overlays in parallel to the full-attention QSA layers of a frozen foundation model (`0` LoRA adapters, exact Step-0 bit-identity `gamma_ttt = 0.0`, 2-stage unsupervised **Kai Epistemic Eviction Gate**, and bit-exact transactional `snapshot()` / `rollback()`).

Every local Zen 8 instance evolves under the **Universal Learning Subspace** decomposition:

$$W_i = W_{\text{base}} + U_g Z_i V_g^\top + \Delta W_i^{\text{private}}$$

| Term | Role | Leaves Your Machine? |
|---|---|---|
| $W_{\text{base}}$ | Frozen open-weight foundation (`0.0` drift, SHA-256 verified before & after training) | Never modified |
| $U_g Z_i V_g^\top$ | Shared Zen 8 TTT-MLP overlay (`40–215 MB` `.safetensors`, `0` LoRA) | Opt-in submission to Zoo |
| $\Delta W_i^{\text{private}}$ | Sovereign private memory deltas trained on your private data | **NEVER leaves your machine** |

---

## 3-Command Quickstart (100% Native Rust · Zero Python)

Install the standalone `zen8` CLI (or run directly via `cargo run --release -- ...`):

```bash
cargo install --path .
```

### 1. Inspect 11 Verified Permissive HF Datasets (`11.89M+` rows) & Decontaminate Your Shard

All community datasets in [`curriculum/PERMISSIVE_SOURCES.json`](curriculum/PERMISSIVE_SOURCES.json) are strictly **`CC-BY-4.0`, `Apache-2.0`, or `MIT`** (zero `CC-BY-SA`, zero unknown licenses):

```bash
zen8 curriculum --list-sources --verify-licenses
zen8 decontaminate --input ./my_shard.jsonl --holdouts ./my_holdouts --output ./clean_shard.jsonl --report ./decontam.json
```

### 2. Train a Zen 8 TTT-MLP Overlay (`0` LoRA, `0.0` Base Drift)

Run the offline CPU smoke verification in `< 2s` (verifies Step-0 bit-identity `0.0`, `100%` gradient flow, loss drop, Kai eviction gate, transactional rollback `0.0`, frozen base SHA-256 `0.0` drift, and `.safetensors` export/reload):

```bash
zen8 train --synthetic-smoke --output ./zen8_overlay.safetensors --receipt ./zen8_receipt.json
```

Plan a real 35B single-GPU training run (`~21.5 GiB` VRAM in 4-bit routed mode):

```bash
zen8 train --base-model zenlm/zen7-35b-a3b --routed-bits 4 --plan-only
```

### 3. Verify & Run in `hanzoai/engine` (or Submit to Zoo)

Validate zero-LoRA, schema integrity, strict finiteness, Byzantine norm bounds, frozen base SHA-256, and deterministic receipt SHA-256:

```bash
zen8 verify --overlay ./zen8_overlay.safetensors --receipt ./zen8_receipt.json
```

Mount your trained overlay directly in native Rust [`hanzoai/engine`](https://github.com/hanzoai/engine):

```bash
hanzo-cli run --zen8-overlay ./zen8_overlay.safetensors
```

---

## Supported Single-Machine Hardware Matrix (35B Overlay · `~21.5 GiB` VRAM)

| Hardware Class | Memory | Backend | 35B Routed Mode | Peak VRAM / RAM |
|---|---:|---|---|---:|
| NVIDIA RTX 4090 / RTX 5090 | 24–32 GiB | CUDA | `--routed-bits 4` (or `3`) | `21.5 GiB` (`17.8 GiB` Q3) |
| NVIDIA RTX PRO 6000 Blackwell | 96 GiB | CUDA | `--routed-bits bf16` / `4` | `21.5–68.5 GiB` |
| NVIDIA DGX Spark / Thor | 128 GiB Unified | CUDA | `--routed-bits bf16` / `4` | `21.5–68.5 GiB` |
| Apple Mac Studio (M2/M3/M4 Ultra) | 64–512 GiB Unified | Metal | `--routed-bits 4` / `bf16` | `21.5–68.5 GiB` |
| AMD Ryzen AI Max+ (Strix Halo) / Radeon | 32–128 GiB Unified | ROCm / Vulkan | `--routed-bits 4` | `21.5 GiB` |

---

## Repository Layout

- [`src/ttt.rs`](src/ttt.rs) — Native Rust Query-Gated Titans TTT-MLP overlay, 2-stage Kai Epistemic Eviction Gate, transactional `snapshot()` / `rollback()`, analytical outer-loop AdamW trainer, and 35B VRAM planner.
- [`src/safetensors_io.rs`](src/safetensors_io.rs) — Dual-schema `.safetensors` reader/writer (`model.layers.{L}.zen8_ttt.*` & `zen8.layers.{L}.ttt_*`), byte-compatible with `hanzoai/engine --zen8-overlay`.
- [`src/decontaminate.rs`](src/decontaminate.rs) — 5-layer native Rust Contamination Firewall (temporal cutoff, exact/stem match, ID/URL blocklist, 13-gram/8-gram/10-gram Jaccard, TF-IDF cosine paraphrase detection).
- [`src/curriculum.rs`](src/curriculum.rs) & [`curriculum/PERMISSIVE_SOURCES.json`](curriculum/PERMISSIVE_SOURCES.json) — 11 verified permissive HF datasets (`11,893,899` rows, strictly `CC-BY-4.0`, `Apache-2.0`, `MIT`).
- [`src/zoo.rs`](src/zoo.rs), [`zoo/CONTRIBUTE.md`](zoo/CONTRIBUTE.md), [`zoo/submission_schema.json`](zoo/submission_schema.json) — Zoo Labs Foundation community submission protocol & pre-flight verifier.
- [`tests/zen8_community_kit.rs`](tests/zen8_community_kit.rs) — End-to-end Rust test suite (`cargo test`).
- [`examples/`](examples/) — Optional reference snippets (TypeScript OpenAI client, Rust concept toy, optional Python SDK quickstart).

## Links

- **Open Weights**: [https://huggingface.co/zenlm](https://huggingface.co/zenlm)
- **Zen 8 Community & Beta**: [https://hanzo.ai/beta/zen8](https://hanzo.ai/beta/zen8)
- **Research Program**: [https://hanzo.ai/beta/research](https://hanzo.ai/beta/research)
- **Native Rust Inference Engine**: [https://github.com/hanzoai/engine](https://github.com/hanzoai/engine)
- **Zoo Governance (ZIPs)**: [https://zips.zoo.ngo](https://zips.zoo.ngo)

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Copyright (c) 2026 Hanzo AI, Inc.
