# Contributing Zen 8 Overlays to Zoo Labs Foundation

Zen 8 enables **sovereign, community-trained adaptive intelligence** on a single `>= 24 GiB` GPU or unified-memory workstation (`~21.5 GiB` VRAM for 35B overlays, zero LoRA, `0.0` base drift, **100% native Rust — zero Python required**).

## Universal Learning Subspace & Privacy Guarantee

Every local Zen 8 instance decomposes weight evolution as:

$$W_i = W_{\text{base}} + U_g Z_i V_g^\top + \Delta W_i^{\text{private}}$$

- **$W_{\text{base}}$** — Frozen open-weight Zen 7 / Zen 8 foundation (`0.0` drift, verified via SHA-256 before and after training).
- **$U_g Z_i V_g^\top$** — Compact opt-in shared Zen 8 TTT-MLP overlay (`40–215 MB` `.safetensors`). Only this shared overlay + its deterministic receipt are ever submitted to Zoo.
- **$\Delta W_i^{\text{private}}$** — Private personalized memory deltas. **Never uploaded, never serialized into a Zoo submission, and strictly rejected by `zen8 verify`.**

Your raw training traces and private data **never leave your machine**.

## End-to-End Contribution Protocol (100% Native Rust)

### 1. Inspect Verified Permissive Sources

All community training shards must use exclusively **permissive (`CC-BY-4.0`, `Apache-2.0`, `MIT`)** public corpora (`curriculum/PERMISSIVE_SOURCES.json`, `11.89M+` indexed rows; zero `CC-BY-SA`, zero unknown licenses):

```bash
zen8 curriculum --list-sources --verify-licenses
```

### 2. Run the Native Contamination Firewall

Before training, filter your local JSONL shard against your evaluation holdouts directory (supply any benchmark JSONL files in `--holdouts`):

```bash
zen8 decontaminate \
  --input ./my_shard.jsonl \
  --holdouts ./my_holdouts_dir \
  --output ./my_shard.clean.jsonl \
  --report ./decontamination_report.json
```

All 5 orthogonal layers run natively in Rust:
1. Optional temporal cutoff date gate (`--cutoff-date YYYY-MM-DD`)
2. Normalized exact string & question-stem match
3. Problem-ID / Contest-ID / Title / URL blocklist
4. 13-gram word shingle (`>= 1`), short-prompt 8-gram, and 10-gram Jaccard (`>= 0.15`)
5. Token-IDF cosine similarity (`>= 0.55`) over stemmed unigrams + bigrams for paraphrase blocking

### 3. Train Your Local Zen 8 Overlay (`0` LoRA, `0.0` Base Drift)

Run an offline CPU smoke verification first, or point `--base-model` at your local Zen 7 / Zen 8 weights (`--routed-bits 4` fits a 35B MoE in `~21.5 GiB` VRAM):

```bash
zen8 train \
  --synthetic-smoke \
  --output ./zen8_overlay.safetensors \
  --receipt ./zen8_receipt.json
```

### 4. Run Local Pre-Flight Verification (`zen8 verify`)

Every submission MUST pass `zen8 verify` locally before uploading to Zoo:

```bash
zen8 verify \
  --overlay ./zen8_overlay.safetensors \
  --receipt ./zen8_receipt.json
```

`zen8 verify` enforces all Zoo acceptance gates:
- **Zero LoRA Gate**: rejects any tensor whose key contains `lora`.
- **Zero Private Delta Gate**: rejects any `private` / `delta_w_private` tensor or `contains_private_delta: true`.
- **Exact Dual-Schema Integrity**: validates all required `model.layers.{L}.zen8_ttt.*` (or `zen8.layers.{L}.ttt_*`) tensors and exact dimension invariants across every QSA layer.
- **Strict Finiteness**: rejects any `NaN` or `Inf` element (both `F32` and `BF16`).
- **Byzantine Norm & Anchor Bounds**: rejects norm-explosion poisoning via per-tensor Frobenius L2 and max-abs bounds plus `|gamma_ttt|` safety ceiling.
- **Frozen Base SHA-256 Match**: verifies `base_sha256_before == base_sha256_after` and `base_drift_max_abs == 0.0`.
- **Deterministic Receipt SHA-256**: recomputes SHA-256 over the `.safetensors` artifact and canonical receipt payload.

### 5. Submit to Zoo Labs Foundation

Package ONLY:
- `zen8_overlay.safetensors` (`40–215 MB` shared TTT-MLP overlay)
- `zen8_receipt.json` (conforms to [`submission_schema.json`](submission_schema.json))

Submitted overlays undergo Byzantine-resistant geometric aggregation, Base-Anchor OGP retention verification, and independent benchmark auditing via Zoo (`https://zips.zoo.ngo`) before entering the next open Zen 8 release on HuggingFace (`https://huggingface.co/zenlm`).
