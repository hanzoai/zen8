//! Educational Rust Toy: Textbook Test-Time Training (TTT) Fast-Weight Update Rule
//!
//! Demonstrates the general published mathematical fast-weight update rule:
//!
//!     W_t = W_{t-1} - eta * grad_W L(W_{t-1}, x_t)
//!
//! where L(W, x_t) = 0.5 * || W * k_t - v_t ||_2^2 is a simple linear
//! self-supervised reconstruction loss on a synthetic 4D token stream.
//!
//! IMPORTANT:
//! This is strictly a minimal, self-contained educational concept toy using
//! standard published linear-algebra gradient descent. It contains ZERO
//! proprietary Zen 8 architecture, kernels, or training code.
//!
//! Full Zen 8 weights and research systems are Private Research Previews
//! available exclusively to Selected Researchers, Alpha Testers, and Design
//! Partners:
//!   - Research Access:                https://hanzo.ai/research-access
//!   - Beta & Hardware Partner Signup: https://hanzo.ai/beta/research
//!   - Open-Weight Zen 7 & Docs:       https://hanzo.ai | https://docs.hanzo.ai
//!
//! Compile & run (zero external crates required):
//!   rustc -O examples/rust_ttt_toy_concept.rs -o /tmp/rust_ttt_toy_concept
//!   /tmp/rust_ttt_toy_concept

const DIM: usize = 4;

type Vec4 = [f64; DIM];
type Mat4 = [[f64; DIM]; DIM];

fn mat_vec(w: &Mat4, k: &Vec4) -> Vec4 {
    let mut out = [0.0; DIM];
    for i in 0..DIM {
        let mut acc = 0.0;
        for j in 0..DIM {
            acc += w[i][j] * k[j];
        }
        out[i] = acc;
    }
    out
}

/// Evaluates L(W, (k, v)) = 0.5 * || W * k - v ||_2^2.
fn reconstruction_loss(w: &Mat4, k: &Vec4, v: &Vec4) -> f64 {
    let pred = mat_vec(w, k);
    let mut sq_err = 0.0;
    for i in 0..DIM {
        let diff = pred[i] - v[i];
        sq_err += diff * diff;
    }
    0.5 * sq_err
}

/// Applies one online fast-weight step:
///   grad_W L = (W * k - v) * k^T
///   W_t      = W_{t-1} - eta * grad_W L
fn ttt_fast_weight_step(w: &mut Mat4, k: &Vec4, v: &Vec4, eta: f64) -> f64 {
    let pred = mat_vec(w, k);
    let mut err = [0.0; DIM];
    let mut sq_err = 0.0;
    for i in 0..DIM {
        err[i] = pred[i] - v[i];
        sq_err += err[i] * err[i];
    }

    for i in 0..DIM {
        for j in 0..DIM {
            let grad_ij = err[i] * k[j];
            w[i][j] -= eta * grad_ij;
        }
    }

    0.5 * sq_err
}

fn main() {
    // Hidden linear mapping to adapt to at test time (synthetic toy stream).
    let target_map: Mat4 = [
        [0.80, -0.25, 0.10, 0.35],
        [0.15, 0.70, -0.30, 0.20],
        [-0.20, 0.10, 0.90, -0.15],
        [0.30, 0.25, -0.10, 0.65],
    ];

    // Fast-weight matrix W_0 initialized to the identity matrix.
    let mut fast_weights: Mat4 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    let keys: [Vec4; 8] = [
        [1.0, 0.2, -0.4, 0.5],
        [-0.3, 0.9, 0.4, -0.2],
        [0.5, -0.6, 0.8, 0.1],
        [0.2, 0.4, -0.5, 0.9],
        [-0.7, 0.3, 0.2, 0.6],
        [0.4, -0.2, 0.7, -0.5],
        [0.8, 0.5, -0.1, 0.3],
        [-0.1, 0.7, 0.6, 0.4],
    ];

    let eta = 0.18;
    let probe_key: Vec4 = [0.6, -0.4, 0.5, 0.3];
    let probe_val = mat_vec(&target_map, &probe_key);

    let loss_before = reconstruction_loss(&fast_weights, &probe_key, &probe_val);
    println!("=== Educational TTT Fast-Weight Toy (W_t = W_{{t-1}} - eta * grad L) ===");
    println!("Held-out probe loss before test-time updates: {:.6}", loss_before);

    for epoch in 0..5 {
        let mut epoch_loss = 0.0;
        for k in &keys {
            let v = mat_vec(&target_map, k);
            epoch_loss += ttt_fast_weight_step(&mut fast_weights, k, &v, eta);
        }
        println!(
            "Pass {}: mean stream loss = {:.6}",
            epoch + 1,
            epoch_loss / (keys.len() as f64)
        );
    }

    let loss_after = reconstruction_loss(&fast_weights, &probe_key, &probe_val);
    println!("Held-out probe loss after test-time updates:  {:.6}", loss_after);
    assert!(
        loss_after < loss_before,
        "Expected test-time fast-weight updates to reduce probe reconstruction loss"
    );
}
