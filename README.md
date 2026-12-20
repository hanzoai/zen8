# Zen 8 — Public Architectural Concepts, Examples & Research Access

> **Private Research Preview Notice**
>
> Full model weights, proprietary training pipelines, and autonomous research orchestrators for **Zen 8**, **Satori**, and **Mugen** are **Private Research Previews available exclusively to Selected Researchers, Alpha Testers, and Design Partners**.
>
> This public repository provides **strictly public educational examples, OpenAI-compatible API quickstarts, and cross-vendor hardware compatibility guidance**.
>
> - **Apply for Research Access**: [hanzo.ai/research-access](https://hanzo.ai/research-access)
> - **Beta & Hardware Partner Signup (Submit AI Hardware / Chipset Profiles)**: [hanzo.ai/beta/research](https://hanzo.ai/beta/research) · [hanzo.ai/beta](https://hanzo.ai/beta)
> - **Open-Weight Zen 7 & Hanzo Engine Today**: [hanzo.ai](https://hanzo.ai) · [docs.hanzo.ai](https://docs.hanzo.ai)

---

## Public Architectural Concept

**Zen 8** explores a next-generation hybrid sequence and routing architecture designed for long-horizon reasoning and efficient cross-vendor local or cloud inference:

- **Hybrid GDN–TTT–QSA–MoE**: Combines linear-time **Gated DeltaNet (GDN)** recurrent layers, **Test-Time Training (TTT)** fast-weight adaptation, **Quantized Sliding-Window / Sparse Attention (QSA)**, and sparse **Mixture-of-Experts (MoE)** routing.
- **Unlimited QSA Sliding Window**: Pairs constant-memory recurrent state with a bounded sliding-window attention buffer so long sessions remain responsive without unbounded quadratic KV-cache growth. Runtime behavior is exposed through OpenAI-compatible headers and `hanzo-engine` CLI flags (`--qsa-unlimited-window`).
- **Cross-Vendor Execution (`hanzo-engine` & `hanzo-ml`)**: Targets portable, vendor-neutral acceleration across **Apple Metal**, **AMD ROCm**, **NVIDIA CUDA**, and **Vulkan / WebGPU** so researchers and hardware partners can evaluate models across heterogeneous silicon without single-vendor lock-in.

> Looking for open weights you can download and run locally right now? Start with **Zen 7** and **`hanzo-engine`** at [hanzo.ai](https://hanzo.ai) and [docs.hanzo.ai](https://docs.hanzo.ai).

---

## Cross-Vendor Hardware Compatibility Matrix

Hanzo works with researchers, silicon teams, and infrastructure partners to validate Zen models across diverse accelerators via `hanzo-engine` and `hanzo-ml`. Hardware partners can submit chipset specifications and profiling targets at [hanzo.ai/beta/research](https://hanzo.ai/beta/research).

| Hardware Ecosystem | Target Silicon / Accelerators | Primary Backend (`hanzo-engine` / `hanzo-ml`) | Status |
| :--- | :--- | :--- | :--- |
| **Apple Silicon** | M1 / M2 / M3 / M4 (Pro, Max, Ultra unified memory) | **Metal** | Supported (Zen 7 OSS) · Preview (Zen 8) |
| **NVIDIA** | Ampere, Ada Lovelace, Hopper, Blackwell | **CUDA** | Supported (Zen 7 OSS) · Preview (Zen 8) |
| **AMD** | Instinct (CDNA), Radeon (RDNA), Ryzen AI / Strix Halo | **ROCm** / **Vulkan** | Supported (Zen 7 OSS) · Partner Preview (Zen 8) |
| **Cross-Vendor GPU & Edge** | Intel Arc, Qualcomm Adreno, browser/desktop GPUs | **Vulkan** / **WebGPU** | Community & Partner Track |
| **General-Purpose CPU** | x86_64 (AVX-512 / AVX2) & ARM64 (NEON / SVE) | **CPU SIMD** | Supported Fallback |

Have custom accelerators, NPUs, or next-generation silicon? Submit your hardware profile through the [Beta & Hardware Partner Signup](https://hanzo.ai/beta/research).

---

## Public Examples (`examples/`)

All examples below are self-contained, zero-dependency public references.

| Example | Language | What It Demonstrates | Run Command |
| :--- | :--- | :--- | :--- |
| [`examples/api_chat_and_unlimited_qsa.ts`](examples/api_chat_and_unlimited_qsa.ts) | TypeScript | OpenAI-compatible SSE streaming against `api.hanzo.ai` or local `hanzo-engine` with Unlimited QSA sliding-window headers and `--qsa-unlimited-window` CLI usage | `npx tsx examples/api_chat_and_unlimited_qsa.ts --dry-run` |
| [`examples/python_sdk_quickstart.py`](examples/python_sdk_quickstart.py) | Python 3 | Calling open-weight **Zen 7** today via Hanzo Cloud / `hanzo-engine` and routing to **Zen 8** preview when `ZEN8_PREVIEW_TOKEN` is configured | `python3 examples/python_sdk_quickstart.py --dry-run` |
| [`examples/rust_ttt_toy_concept.rs`](examples/rust_ttt_toy_concept.rs) | Rust | Minimal educational toy implementing the textbook fast-weight update rule $W_t = W_{t-1} - \eta \nabla \mathcal{L}(W_{t-1}, x_t)$ (zero proprietary architecture details) | `rustc -O examples/rust_ttt_toy_concept.rs -o /tmp/ttt_toy && /tmp/ttt_toy` |

### Quickstart: Local `hanzo-engine` with Unlimited QSA Flag

```bash
# Serve open-weight Zen 7 locally with Unlimited QSA sliding-window enabled
hanzo-engine serve \
  --model zenlm/zen7-35b-a3b \
  --port 36900 \
  --qsa-unlimited-window \
  --qsa-window-tokens 16384
```

Then run the TypeScript streaming client against your local server:

```bash
HANZO_BASE_URL=http://127.0.0.1:36900/v1 \
npx tsx examples/api_chat_and_unlimited_qsa.ts
```

---

## Research Access & Partner Programs

- **Research Access Application**: [https://hanzo.ai/research-access](https://hanzo.ai/research-access)
- **Beta & Hardware Partner Signup**: [https://hanzo.ai/beta/research](https://hanzo.ai/beta/research) · [https://hanzo.ai/beta](https://hanzo.ai/beta)
- **Documentation & Open-Weight Releases**: [https://docs.hanzo.ai](https://docs.hanzo.ai) · [https://hanzo.ai](https://hanzo.ai)

---

## License & Organization

Public examples and documentation in this repository are licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).

**Hanzo AI, Inc.** · 1 Ferry Building, Suite 201, San Francisco, CA 94111  
CEO: [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO: [Zach Kelling](https://www.linkedin.com/in/zeekay/)
