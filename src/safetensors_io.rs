//! Dual-schema `.safetensors` I/O for Zen 8 TTT-MLP overlays.
//!
//! Produces and reads `.safetensors` files 100% compatible with `hanzoai/engine --zen8-overlay`:
//! - Canonical schema (`OverlaySchema::Canonical`):
//!   `model.layers.{L}.zen8_ttt.{w_q, w_k, w_v, w_o, w1_init, b1_init, w2_init, b2_init, [theta_logit, eta_logit, alpha_logit], gate_w, gate_b, gate_r_weight, gamma_ttt}`
//! - Compact schema (`OverlaySchema::Compact`):
//!   `zen8.layers.{L}.{ttt_q_proj, ttt_k_proj, ttt_v_proj, ttt_o_proj, ttt_w1_0, ttt_b1_0, ttt_w2_0, ttt_b2_0, [ttt_theta_logit, ttt_eta_logit, ttt_alpha_logit], ttt_gate_w, ttt_gate_b, ttt_gate_wr, ttt_gamma}`
//!
//! Strictly rejects any forbidden LoRA tensors (`*lora*`) and any private-delta keys.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::bf16;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};

use crate::ttt::{Zen8TttLayerWeights, Zen8TttOverlay};

/// Supported `.safetensors` tensor key schemas for Zen 8 overlays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlaySchema {
    /// `model.layers.{L}.zen8_ttt.*`
    Canonical,
    /// `zen8.layers.{L}.ttt_*`
    Compact,
}

impl OverlaySchema {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Canonical => "model.layers.zen8_ttt",
            Self::Compact => "zen8.layers",
        }
    }
}

/// Raw inspected tensor record used by the Zoo pre-flight validator.
#[derive(Clone, Debug)]
pub struct InspectedTensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub values_f32: Vec<f32>,
}

/// Parse a layer key under either `model.layers.{L}.zen8_ttt.*` or `zen8.layers.{L}.*`.
pub fn parse_layer_key(key: &str) -> Option<(usize, OverlaySchema, &str)> {
    if let Some(rest) = key.strip_prefix("model.layers.") {
        let (lid_str, tail) = rest.split_once(".zen8_ttt.")?;
        let lid = lid_str.parse::<usize>().ok()?;
        return Some((lid, OverlaySchema::Canonical, tail));
    }
    if let Some(rest) = key.strip_prefix("zen8.layers.") {
        let (lid_str, tail) = rest.split_once('.')?;
        let lid = lid_str.parse::<usize>().ok()?;
        return Some((lid, OverlaySchema::Compact, tail));
    }
    None
}

/// Decode a safetensors `TensorView` (`F32`, `BF16`, or `F16`) into `Vec<f32>`.
pub fn decode_tensor_f32(name: &str, view: &TensorView<'_>) -> Result<Vec<f32>> {
    let data = view.data();
    match view.dtype() {
        Dtype::F32 => {
            if data.len() % 4 != 0 {
                bail!("tensor '{name}' has invalid F32 byte length {}", data.len());
            }
            let mut out = Vec::with_capacity(data.len() / 4);
            for chunk in data.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        Dtype::BF16 => {
            if data.len() % 2 != 0 {
                bail!("tensor '{name}' has invalid BF16 byte length {}", data.len());
            }
            let mut out = Vec::with_capacity(data.len() / 2);
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Dtype::F16 => {
            if data.len() % 2 != 0 {
                bail!("tensor '{name}' has invalid F16 byte length {}", data.len());
            }
            let mut out = Vec::with_capacity(data.len() / 2);
            for chunk in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        other => bail!(
            "tensor '{name}' has unsupported dtype {other:?}; Zen 8 overlays require F32, BF16, or F16"
        ),
    }
}

/// Inspect every tensor in a `.safetensors` file without discarding unknown keys.
pub fn inspect_safetensors(path: &Path) -> Result<Vec<InspectedTensor>> {
    let bytes =
        fs::read(path).with_context(|| format!("failed to read safetensors '{}'", path.display()))?;
    let st = SafeTensors::deserialize(&bytes)
        .with_context(|| format!("failed to deserialize safetensors '{}'", path.display()))?;

    let mut names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    names.sort();

    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let view = st.tensor(&name)?;
        let values_f32 = decode_tensor_f32(&name, &view)?;
        out.push(InspectedTensor {
            name,
            dtype: view.dtype(),
            shape: view.shape().to_vec(),
            values_f32,
        });
    }
    Ok(out)
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Serialize a [`Zen8TttOverlay`] to `.safetensors` in either canonical or compact key schema.
pub fn save_overlay_safetensors(
    overlay: &Zen8TttOverlay,
    path: &Path,
    schema: OverlaySchema,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    // Store owned byte buffers in a deterministic map before constructing TensorViews.
    let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for (&lid, w) in &overlay.layers {
        w.validate_shapes(lid)?;
        let hd_tot = w.num_heads * w.head_dim;
        let mut put = |canonical: &str, compact: &str, shape: Vec<usize>, vals: &[f32]| {
            let key = match schema {
                OverlaySchema::Canonical => format!("model.layers.{lid}.zen8_ttt.{canonical}"),
                OverlaySchema::Compact => format!("zen8.layers.{lid}.{compact}"),
            };
            owned.insert(key, (shape, f32_slice_to_le_bytes(vals)));
        };

        put("w_q", "ttt_q_proj", vec![hd_tot, w.hidden_size], &w.w_q);
        put("w_k", "ttt_k_proj", vec![hd_tot, w.hidden_size], &w.w_k);
        put("w_v", "ttt_v_proj", vec![hd_tot, w.hidden_size], &w.w_v);
        put("w_o", "ttt_o_proj", vec![w.hidden_size, hd_tot], &w.w_o);
        put(
            "w1_init",
            "ttt_w1_0",
            vec![w.num_heads, w.head_dim, w.ff_dim],
            &w.w1_init,
        );
        put(
            "b1_init",
            "ttt_b1_0",
            vec![w.num_heads, 1, w.ff_dim],
            &w.b1_init,
        );
        put(
            "w2_init",
            "ttt_w2_0",
            vec![w.num_heads, w.ff_dim, w.head_dim],
            &w.w2_init,
        );
        put(
            "b2_init",
            "ttt_b2_0",
            vec![w.num_heads, 1, w.head_dim],
            &w.b2_init,
        );
        if let Some(ref t) = w.theta_logit {
            put(
                "theta_logit",
                "ttt_theta_logit",
                vec![w.num_heads, 1, 1],
                t,
            );
        }
        if let Some(ref t) = w.eta_logit {
            put("eta_logit", "ttt_eta_logit", vec![w.num_heads, 1, 1], t);
        }
        if let Some(ref t) = w.alpha_logit {
            put(
                "alpha_logit",
                "ttt_alpha_logit",
                vec![w.num_heads, 1, 1],
                t,
            );
        }
        put("gate_w", "ttt_gate_w", vec![1, w.hidden_size], &w.gate_w);
        put("gate_b", "ttt_gate_b", vec![1], &[w.gate_b]);
        put(
            "gate_r_weight",
            "ttt_gate_wr",
            vec![1],
            &[w.gate_r_weight],
        );
        put("gamma_ttt", "ttt_gamma", vec![1], &[w.gamma_ttt]);
    }

    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(owned.len());
    for (name, (shape, bytes)) in &owned {
        let view = TensorView::new(Dtype::F32, shape.clone(), bytes)?;
        views.push((name.as_str(), view));
    }

    let mut metadata = HashMap::new();
    metadata.insert("format".to_string(), "zen8_ttt_overlay/v1".to_string());
    metadata.insert("schema".to_string(), schema.as_str().to_string());
    metadata.insert("zero_lora".to_string(), "true".to_string());

    safetensors::serialize_to_file(views, Some(metadata), path)
        .with_context(|| format!("failed to write safetensors to '{}'", path.display()))?;
    Ok(())
}

/// Load and strictly validate a [`Zen8TttOverlay`] from a `.safetensors` file.
pub fn load_overlay_safetensors(path: &Path) -> Result<(Zen8TttOverlay, OverlaySchema)> {
    let tensors = inspect_safetensors(path)?;
    if tensors.is_empty() {
        bail!("Zen8TttOverlay: safetensors '{}' contains no tensors", path.display());
    }

    let mut by_name: HashMap<String, InspectedTensor> = HashMap::with_capacity(tensors.len());
    let mut layer_ids: BTreeSet<usize> = BTreeSet::new();
    let mut detected_schema: Option<OverlaySchema> = None;

    for t in tensors {
        let lower = t.name.to_ascii_lowercase();
        if lower.contains("lora") {
            bail!(
                "Zen8TttOverlay: forbidden LoRA tensor '{}' found in '{}'",
                t.name,
                path.display()
            );
        }
        if lower.contains("private") {
            bail!(
                "Zen8TttOverlay: forbidden private-delta tensor '{}' found in '{}'",
                t.name,
                path.display()
            );
        }
        if let Some((lid, schema, _)) = parse_layer_key(&t.name) {
            layer_ids.insert(lid);
            detected_schema.get_or_insert(schema);
        }
        by_name.insert(t.name.clone(), t);
    }

    if layer_ids.is_empty() {
        bail!(
            "Zen8TttOverlay: no 'model.layers.{{L}}.zen8_ttt.*' or 'zen8.layers.{{L}}.ttt_*' tensors found in '{}'",
            path.display()
        );
    }
    let schema = detected_schema.unwrap_or(OverlaySchema::Canonical);

    let get_req = |lid: usize, canonical: &str, compact: &str| -> Result<&InspectedTensor> {
        let k1 = format!("model.layers.{lid}.zen8_ttt.{canonical}");
        let k2 = format!("zen8.layers.{lid}.{compact}");
        by_name.get(&k1).or_else(|| by_name.get(&k2)).ok_or_else(|| {
            anyhow::anyhow!(
                "Zen8TttOverlay: missing required key '{k1}' (or '{k2}') in '{}'",
                path.display()
            )
        })
    };
    let get_opt = |lid: usize, canonical: &str, compact: &str| -> Option<&InspectedTensor> {
        let k1 = format!("model.layers.{lid}.zen8_ttt.{canonical}");
        let k2 = format!("zen8.layers.{lid}.{compact}");
        by_name.get(&k1).or_else(|| by_name.get(&k2))
    };

    let mut layers = BTreeMap::new();
    for lid in layer_ids {
        let w_q = get_req(lid, "w_q", "ttt_q_proj")?;
        let w_k = get_req(lid, "w_k", "ttt_k_proj")?;
        let w_v = get_req(lid, "w_v", "ttt_v_proj")?;
        let w_o = get_req(lid, "w_o", "ttt_o_proj")?;
        let w1_init = get_req(lid, "w1_init", "ttt_w1_0")?;
        let b1_init = get_req(lid, "b1_init", "ttt_b1_0")?;
        let w2_init = get_req(lid, "w2_init", "ttt_w2_0")?;
        let gate_w = get_req(lid, "gate_w", "ttt_gate_w")?;
        let gate_b = get_req(lid, "gate_b", "ttt_gate_b")?;
        let gate_r_weight = get_req(lid, "gate_r_weight", "ttt_gate_wr")?;
        let gamma_ttt = get_req(lid, "gamma_ttt", "ttt_gamma")?;

        if w1_init.shape.len() != 3 {
            bail!(
                "Zen8TttOverlay layer {lid}: w1_init must be 3D [H, Dh, F], got {:?}",
                w1_init.shape
            );
        }
        let num_heads = w1_init.shape[0];
        let head_dim = w1_init.shape[1];
        let ff_dim = w1_init.shape[2];
        if w_q.shape.len() != 2 {
            bail!(
                "Zen8TttOverlay layer {lid}: w_q must be 2D [H*Dh, D], got {:?}",
                w_q.shape
            );
        }
        let hidden_size = w_q.shape[1];

        // Allow [H, 1, F] or [H, F] for b1_init (matching hanzo-engine loader).
        if b1_init.shape != [num_heads, 1, ff_dim] && b1_init.shape != [num_heads, ff_dim] {
            bail!(
                "Zen8TttOverlay layer {lid}: b1_init shape {:?} incompatible with [{num_heads}, 1, {ff_dim}]",
                b1_init.shape
            );
        }
        let b2_vals = match get_opt(lid, "b2_init", "ttt_b2_0") {
            Some(t) => {
                if t.shape != [num_heads, 1, head_dim] && t.shape != [num_heads, head_dim] {
                    bail!(
                        "Zen8TttOverlay layer {lid}: b2_init shape {:?} incompatible with [{num_heads}, 1, {head_dim}]",
                        t.shape
                    );
                }
                t.values_f32.clone()
            }
            None => vec![0.0f32; num_heads * head_dim],
        };

        let check_scalar = |name: &str, t: &InspectedTensor| -> Result<f32> {
            if t.values_f32.len() != 1 {
                bail!(
                    "Zen8TttOverlay layer {lid}: scalar '{name}' has {} elements, expected 1",
                    t.values_f32.len()
                );
            }
            Ok(t.values_f32[0])
        };

        let lw = Zen8TttLayerWeights {
            hidden_size,
            num_heads,
            head_dim,
            ff_dim,
            w_q: w_q.values_f32.clone(),
            w_k: w_k.values_f32.clone(),
            w_v: w_v.values_f32.clone(),
            w_o: w_o.values_f32.clone(),
            w1_init: w1_init.values_f32.clone(),
            b1_init: b1_init.values_f32.clone(),
            w2_init: w2_init.values_f32.clone(),
            b2_init: b2_vals,
            theta_logit: get_opt(lid, "theta_logit", "ttt_theta_logit")
                .map(|t| t.values_f32.clone()),
            eta_logit: get_opt(lid, "eta_logit", "ttt_eta_logit").map(|t| t.values_f32.clone()),
            alpha_logit: get_opt(lid, "alpha_logit", "ttt_alpha_logit")
                .map(|t| t.values_f32.clone()),
            gate_w: gate_w.values_f32.clone(),
            gate_b: check_scalar("gate_b", gate_b)?,
            gate_r_weight: check_scalar("gate_r_weight", gate_r_weight)?,
            gamma_ttt: check_scalar("gamma_ttt", gamma_ttt)?,
        };
        lw.validate_shapes(lid)?;
        layers.insert(lid, lw);
    }

    Ok((
        Zen8TttOverlay {
            layers,
            schema: schema.as_str().to_string(),
        },
        schema,
    ))
}
