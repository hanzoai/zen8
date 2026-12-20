# Zen 8 — Adaptive Intelligence, Unlimited QSA & Sovereign Federated Learning (Public Educational Overview)

**Zen 8** is Hanzo AI's next-generation adaptive intelligence architecture built on Zen 7 as its initial teacher and foundation:

- **Hybrid Gated DeltaNet + Unlimited QSA Sliding Window:** Constant $O(1)$ memory streaming via attention sinks, relative cache-slot RoPE re-indexing, and bounded evicted landmarks.
- **Nonlinear Test-Time Training (TTT-MLP):** Learns during inference through transactional fast-weight updates with atomic rollback.
- **Universal Learning Subspace & Sovereign Private Evolution:**
  $$W_i = W_{\text{global}} + U_g Z_i V_g^\top + \Delta W_i^{\text{private}}$$
  Private personalized deltas ($\Delta W_i^{\text{private}}$) remain strictly local; opt-in shared-subspace contributions ($Z_i$) undergo Byzantine-resistant aggregation and independent verification through Zoo.

> **Proprietary Research Access & Early Access:** Proprietary Zen 8 training harnesses, checkpoints, and federated protocols live in private `hanzo-inc` repositories and are restricted strictly to **manually selected and approved researchers**.
>
> - Apply for Zen 8 Researcher Access: **[https://hanzo.ai/beta/zen8](https://hanzo.ai/beta/zen8)** & **[https://hanzo.ai/beta/research](https://hanzo.ai/beta/research)**
> - Hosted Unlimited Context with Zen 8 (Early Access) is planned for **Ultra**, **Ultimate**, and **Unlimited** plans: **[https://hanzo.ai/pricing](https://hanzo.ai/pricing)**

## Educational Example
Run the conceptual demonstration of constant $O(1)$ hybrid KV memory scaling and private/shared subspace separation:

```bash
python3 examples/subspace_and_qsa_concept.py
```
