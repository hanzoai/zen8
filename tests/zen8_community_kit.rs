use std::collections::HashMap;
use std::fs;
use std::process::Command;

use safetensors::tensor::{Dtype, TensorView};
use tempfile::tempdir;

use zen8::curriculum::PermissiveSourcesManifest;
use zen8::decontaminate::{
    run_decontaminate_jsonl, CandidateMeta, ContaminationFirewall, HoldoutRecord,
};
use zen8::safetensors_io::{load_overlay_safetensors, save_overlay_safetensors, OverlaySchema};
use zen8::ttt::{
    plan_base_model, run_overlay_training, TrainConfig, Zen8TttConfig, Zen8TttOverlay,
};
use zen8::zoo::{verify_submission, VerifyConfig, ZooReceipt};

#[test]
fn train_synthetic_smoke_verifies_all_invariants_and_dual_schema_roundtrip() {
    let dir = tempdir().unwrap();
    let overlay_path = dir.path().join("zen8_smoke.safetensors");
    let receipt_path = dir.path().join("zen8_smoke.receipt.json");

    let cfg = TrainConfig {
        base_model_id: "zenlm/zen8-synthetic-smoke".to_string(),
        routed_bits: "synthetic".to_string(),
        contributor_id: "test-contributor".to_string(),
        qsa_layers: vec![3, 7],
        ttt: Zen8TttConfig::synthetic_smoke(),
        steps: 24,
        lr: 0.03,
        seed: 202_600,
        schema: OverlaySchema::Canonical,
        output_overlay: overlay_path.clone(),
        output_receipt: Some(receipt_path.clone()),
    };

    let rep = run_overlay_training(&cfg).expect("synthetic smoke training must succeed");

    // 1. Exact Step-0 bit-identity (`max_abs_diff == 0.0`)
    assert_eq!(rep.step0_identity_max_abs_diff, 0.0);
    // 2. Frozen base SHA-256 zero drift
    assert_eq!(rep.base_sha256_before, rep.base_sha256_after);
    assert_eq!(rep.base_drift_max_abs, 0.0);
    // 3. 100% gradient flow across all 12 parameter tensors x 2 layers
    assert_eq!(rep.trainable_tensors_total, 24);
    assert_eq!(rep.trainable_tensors_with_grad, 24);
    assert!((rep.gradient_flow_pct - 100.0).abs() < 1e-4);
    // 4. Verified loss decrease
    assert!(
        rep.final_loss < rep.initial_loss,
        "loss must decrease: initial={} final={}",
        rep.initial_loss,
        rep.final_loss
    );
    // 5. Zero LoRA + Kai Epistemic Eviction Gate + Bit-Exact Transactional Rollback
    assert_eq!(rep.lora_tensor_count, 0);
    assert!(rep.kai_structured_accepted);
    assert!(rep.kai_noise_rejected_zero_drift);
    assert_eq!(rep.rollback_max_abs_diff, 0.0);
    // 6. Bit-exact `.safetensors` reload
    assert_eq!(rep.reload_max_abs_diff, 0.0);

    // 7. Compact schema (`zen8.layers.{L}.ttt_*`) roundtrip parity
    let (loaded, schema) = load_overlay_safetensors(&overlay_path).unwrap();
    assert_eq!(schema, OverlaySchema::Canonical);
    let compact_path = dir.path().join("zen8_compact.safetensors");
    save_overlay_safetensors(&loaded, &compact_path, OverlaySchema::Compact).unwrap();
    let (loaded_compact, compact_schema) = load_overlay_safetensors(&compact_path).unwrap();
    assert_eq!(compact_schema, OverlaySchema::Compact);
    assert_eq!(loaded_compact.layer_ids(), vec![3, 7]);
    assert_eq!(loaded_compact.total_params(), loaded.total_params());

    // 8. Zoo verifier PASSES valid overlay + receipt
    let vrep = verify_submission(&overlay_path, Some(&receipt_path), &VerifyConfig::default())
        .expect("zoo verify must succeed");
    assert!(
        vrep.passed,
        "valid smoke submission must pass zoo verify, failures={:?}",
        vrep.failures
    );
    assert!(vrep.receipt_verified);
    assert_eq!(vrep.lora_tensor_count, 0);
    assert_eq!(vrep.private_tensor_count, 0);
}

#[test]
fn zoo_verifier_rejects_lora_nan_norm_poisoning_private_leak_and_tampering() {
    let dir = tempdir().unwrap();
    let cfg = Zen8TttConfig::synthetic_smoke();
    let base_overlay = Zen8TttOverlay::new_orthogonal(&[3], &cfg, 77).unwrap();

    // Helper to write arbitrary tensor map to safetensors
    let write_raw = |path: &std::path::Path, map: Vec<(String, Vec<usize>, Vec<f32>)>| {
        let owned: Vec<(String, Vec<usize>, Vec<u8>)> = map
            .into_iter()
            .map(|(k, s, v)| {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                (k, s, bytes)
            })
            .collect();
        let views: Vec<(&str, TensorView<'_>)> = owned
            .iter()
            .map(|(k, s, b)| (k.as_str(), TensorView::new(Dtype::F32, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None::<HashMap<String, String>>, path).unwrap();
    };

    // (a) Reject forbidden LoRA tensors
    let lora_path = dir.path().join("bad_lora.safetensors");
    write_raw(
        &lora_path,
        vec![("model.layers.3.self_attn.lora_A.weight".to_string(), vec![2, 2], vec![0.1; 4])],
    );
    let r_lora = verify_submission(&lora_path, None, &VerifyConfig::default()).unwrap();
    assert!(!r_lora.passed);
    assert_eq!(r_lora.lora_tensor_count, 1);

    // (b) Reject NaN poisoning inside an otherwise valid overlay
    let mut nan_ov = base_overlay.clone();
    nan_ov.layers.get_mut(&3).unwrap().w_q[0] = f32::NAN;
    let nan_path = dir.path().join("bad_nan.safetensors");
    save_overlay_safetensors(&nan_ov, &nan_path, OverlaySchema::Canonical).unwrap();
    let r_nan = verify_submission(&nan_path, None, &VerifyConfig::default()).unwrap();
    assert!(!r_nan.passed);
    assert!(r_nan.failures.iter().any(|f| f.contains("non-finite")));

    // (c) Reject Byzantine norm-explosion poisoning
    let mut boom_ov = base_overlay.clone();
    boom_ov.layers.get_mut(&3).unwrap().w_o[0] = 5_000.0;
    let boom_path = dir.path().join("bad_boom.safetensors");
    save_overlay_safetensors(&boom_ov, &boom_path, OverlaySchema::Canonical).unwrap();
    let r_boom = verify_submission(&boom_path, None, &VerifyConfig::default()).unwrap();
    assert!(!r_boom.passed);
    assert!(r_boom.failures.iter().any(|f| f.contains("Byzantine")));

    // (d) Reject private-delta leakage
    let priv_path = dir.path().join("bad_private.safetensors");
    write_raw(
        &priv_path,
        vec![("model.layers.3.delta_w_private".to_string(), vec![2, 2], vec![0.01; 4])],
    );
    let r_priv = verify_submission(&priv_path, None, &VerifyConfig::default()).unwrap();
    assert!(!r_priv.passed);
    assert_eq!(r_priv.private_tensor_count, 1);

    // (e) Reject tampered receipt / base SHA-256 drift
    let ok_path = dir.path().join("ok_overlay.safetensors");
    let ok_receipt_path = dir.path().join("ok_receipt.json");
    let tcfg = TrainConfig {
        base_model_id: "zenlm/zen8-synthetic-smoke".to_string(),
        routed_bits: "synthetic".to_string(),
        contributor_id: "tester".to_string(),
        qsa_layers: vec![3],
        ttt: cfg,
        steps: 6,
        lr: 0.02,
        seed: 99,
        schema: OverlaySchema::Canonical,
        output_overlay: ok_path.clone(),
        output_receipt: Some(ok_receipt_path.clone()),
    };
    let rep = run_overlay_training(&tcfg).unwrap();
    let mut tampered: ZooReceipt = rep.receipt;
    tampered.base_sha256_after = "0".repeat(64);
    let tampered_path = dir.path().join("tampered_receipt.json");
    fs::write(&tampered_path, serde_json::to_string_pretty(&tampered).unwrap()).unwrap();
    let r_tamp = verify_submission(&ok_path, Some(&tampered_path), &VerifyConfig::default()).unwrap();
    assert!(!r_tamp.passed);
    assert!(!r_tamp.receipt_verified);
}

#[test]
fn contamination_firewall_blocks_exact_ngram_paraphrase_temporal_and_passes_novel() {
    let holdouts = vec![
        HoldoutRecord {
            suite: "sample_math_holdout".to_string(),
            item_id: "math_2025_01".to_string(),
            text: "Determine the smallest positive integer k such that every convex polygon with twenty vertices and alternating diagonal lengths admits a triangulation into acute isosceles triangles."
                .to_string(),
            title: "Alternating Diagonal Triangulation".to_string(),
            contest_id: "math_open_2025".to_string(),
            problem_id: "math_2025_01".to_string(),
            urls: vec!["https://example.org/contests/math_open_2025/p1".to_string()],
        },
        HoldoutRecord {
            suite: "sample_code_holdout".to_string(),
            item_id: "code_graph_77".to_string(),
            text: "You are given a weighted directed acyclic graph with N vertices and M edges representing quantum teleportation relays across orbital satellites. Compute the minimum latency path visiting every relay."
                .to_string(),
            title: "Orbital Quantum Teleportation Relays".to_string(),
            contest_id: "orbit_9001".to_string(),
            problem_id: "code_graph_77".to_string(),
            urls: vec!["https://example.org/problems/orbital-relays".to_string()],
        },
    ];

    let fw = ContaminationFirewall::new(holdouts, 0.15, 0.55, Some("2026-10-31".to_string()));

    // 1. Exact match blocked
    let v_exact = fw.check(
        "Determine the smallest positive integer k such that every convex polygon with twenty vertices and alternating diagonal lengths admits a triangulation into acute isosceles triangles.",
        None,
    );
    assert!(!v_exact.clean);
    assert_eq!(v_exact.reason, "exact_normalized_match");

    // 2. 13-gram overlap blocked
    let v_ng13 = fw.check(
        "Bonus challenge: every convex polygon with twenty vertices and alternating diagonal lengths admits a triangulation into acute isosceles triangles with minimum perimeter.",
        None,
    );
    assert!(!v_ng13.clean);
    assert_eq!(v_ng13.reason, "ngram_13_overlap");

    // 3. Paraphrase (broken n-grams, high TF-IDF cosine) blocked
    let v_para = fw.check(
        "Compute minimal latency routes traversing orbital satellite quantum teleportation relay networks modeled via weighted directed acyclic graphs having M edges and N vertices.",
        None,
    );
    assert!(!v_para.clean, "paraphrase must be quarantined");
    assert_eq!(v_para.reason, "tfidf_cosine_paraphrase");

    // 4. Temporal cutoff blocked
    let v_time = fw.check(
        "Completely unrelated fresh cooking recipe for sourdough rye bread.",
        Some(&CandidateMeta {
            date: Some("2026-11-15".to_string()),
            ..Default::default()
        }),
    );
    assert!(!v_time.clean);
    assert_eq!(v_time.reason, "temporal_post_cutoff");

    // 5. Inline URL blocklist blocked
    let v_url = fw.check(
        "Please solve https://example.org/problems/orbital-relays quickly.",
        None,
    );
    assert!(!v_url.clean);
    assert_eq!(v_url.reason, "url_blocklist_match");

    // 6. Clean novel problem accepted
    let v_clean = fw.check(
        "Implement a lock-free ring buffer in Rust supporting single producer single consumer atomic acquire-release memory ordering with power-of-two capacity.",
        Some(&CandidateMeta {
            date: Some("2026-08-01".to_string()),
            ..Default::default()
        }),
    );
    assert!(v_clean.clean, "novel problem must pass firewall: {v_clean:?}");
}

#[test]
fn permissive_curriculum_manifest_is_100_percent_permissive_and_35b_plan_fits_24gib() {
    let manifest = PermissiveSourcesManifest::load_embedded().unwrap();
    assert_eq!(manifest.total_sources, 11);
    assert!(manifest.total_indexed_rows >= 11_840_000);
    for src in &manifest.sources {
        let lic = src.license.to_ascii_lowercase();
        assert!(
            matches!(lic.as_str(), "cc-by-4.0" | "apache-2.0" | "mit"),
            "unexpected non-permissive license '{}' on {}",
            src.license,
            src.repo_id
        );
    }

    let plan = plan_base_model(
        "zenlm/zen7-35b-a3b",
        "4",
        &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
        &Zen8TttConfig::default(),
    )
    .unwrap();
    assert!(plan.fits_24gib_gpu);
    assert!((plan.estimated_vram_gib - 21.5).abs() < 0.01);
    assert!(plan.zero_lora);
}

#[test]
fn cli_binary_end_to_end_train_verify_curriculum_and_decontaminate() {
    let bin = env!("CARGO_BIN_EXE_zen8");
    let dir = tempdir().unwrap();
    let overlay = dir.path().join("cli_smoke.safetensors");
    let receipt = dir.path().join("cli_smoke.receipt.json");

    // 1. zen8 train --synthetic-smoke
    let out_train = Command::new(bin)
        .args([
            "train",
            "--synthetic-smoke",
            "--output",
            overlay.to_str().unwrap(),
            "--receipt",
            receipt.to_str().unwrap(),
            "--steps",
            "16",
        ])
        .output()
        .unwrap();
    assert!(
        out_train.status.success(),
        "zen8 train failed: {}",
        String::from_utf8_lossy(&out_train.stderr)
    );
    assert!(overlay.is_file());
    assert!(receipt.is_file());

    // 2. zen8 verify
    let out_verify = Command::new(bin)
        .args([
            "verify",
            "--overlay",
            overlay.to_str().unwrap(),
            "--receipt",
            receipt.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_verify.status.success(),
        "zen8 verify failed: {}",
        String::from_utf8_lossy(&out_verify.stderr)
    );

    // 3. zen8 curriculum --list-sources --verify-licenses
    let out_curr = Command::new(bin)
        .args(["curriculum", "--list-sources", "--verify-licenses"])
        .output()
        .unwrap();
    assert!(out_curr.status.success());
    let curr_stdout = String::from_utf8_lossy(&out_curr.stdout);
    assert!(curr_stdout.contains("nvidia/OpenCodeReasoning"));
    assert!(curr_stdout.contains("License Audit: PASS"));

    // 4. zen8 decontaminate
    let holdouts_dir = dir.path().join("holdouts");
    fs::create_dir_all(&holdouts_dir).unwrap();
    fs::write(
        holdouts_dir.join("demo_bench.jsonl"),
        "{\"id\":\"b1\",\"question\":\"Calculate the exact chromatic polynomial of a Petersen graph with ten labeled vertices and fifteen undirected edges.\"}\n",
    )
    .unwrap();
    let cand_jsonl = dir.path().join("candidates.jsonl");
    fs::write(
        &cand_jsonl,
        concat!(
            "{\"id\":\"c1\",\"prompt\":\"Calculate the exact chromatic polynomial of a Petersen graph with ten labeled vertices and fifteen undirected edges.\"}\n",
            "{\"id\":\"c2\",\"prompt\":\"Write a deterministic merge sort function in Rust without recursion using bottom-up run merging.\"}\n"
        ),
    )
    .unwrap();
    let clean_jsonl = dir.path().join("clean.jsonl");
    let report_json = dir.path().join("decontam_report.json");

    let rep = run_decontaminate_jsonl(
        &cand_jsonl,
        &holdouts_dir,
        Some(&clean_jsonl),
        None,
        Some(&report_json),
        0.15,
        0.55,
        None,
    )
    .unwrap();
    assert_eq!(rep.scanned, 2);
    assert_eq!(rep.accepted, 1);
    assert_eq!(rep.quarantined, 1);

    let out_dec = Command::new(bin)
        .args([
            "decontaminate",
            "--input",
            cand_jsonl.to_str().unwrap(),
            "--holdouts",
            holdouts_dir.to_str().unwrap(),
            "--report",
            report_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out_dec.status.success());
}
