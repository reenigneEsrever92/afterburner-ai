//! Run Qwen3-1.7B end-to-end on the RustGPU backend: download the checkpoint if
//! it is missing, load `config.json` + sharded `model-*.safetensors` +
//! `tokenizer.json`, run a causal transformer forward pass, and greedily generate
//! text.
//!
//! This is a correctness-first reference: it recomputes the full sequence each
//! step (no KV cache) and does greedy argmax decoding. It is intentionally a
//! single example (not a crate), mirroring the `yolov3.rs` pattern.
//!
//! Downloads use `curl` (required on the host). By default the checkpoint is
//! cached under `models/qwen3-1.7b/`.
//!
//! Usage:
//! ```bash
//! cargo run -p afterburner-examples --example qwen3 -- --prompt "def fib(n):"
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use afterburner_core::prelude::*;
use afterburner_ops::prelude::*;
use afterburner_rustgpu::RustGpu;
use afterburner_safetensors::SafetensorsFile;
use clap::Parser;
use half::bf16;

const DEFAULT_MODEL: &str = "Qwen/Qwen3-1.7B";
const DEFAULT_MODEL_DIR: &str = "models/qwen3-1.7b";
const BASE_URL_PREFIX: &str = "https://huggingface.co";

/// Qwen3 model hyperparameters read from `config.json`.
#[derive(Debug, serde::Deserialize)]
struct Config {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    intermediate_size: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    #[serde(default)]
    head_dim: Option<usize>,
}

impl Config {
    fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}

/// `model.safetensors.index.json` — maps each tensor name to its shard file.
#[derive(Debug, serde::Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

/// A single transformer layer's weights. Matrices are stored as `bf16` (the
/// checkpoint's native format, halving the weight memory footprint) and
/// transposed to `[in, out]` for the framework's rank-2 `matmul_bf16` (i.e.
/// `x @ Wᵀ`); norms stay `f32` (they are tiny).
struct LayerWeights {
    input_layernorm: Tensor<RustGpu, 1, f32>,
    post_attention_layernorm: Tensor<RustGpu, 1, f32>,
    // QK-norm weights over `head_dim` (Qwen3 applies RMSNorm to Q and K).
    q_norm: Tensor<RustGpu, 1, f32>,
    k_norm: Tensor<RustGpu, 1, f32>,
    q_proj: Tensor<RustGpu, 2, bf16>,
    k_proj: Tensor<RustGpu, 2, bf16>,
    v_proj: Tensor<RustGpu, 2, bf16>,
    o_proj: Tensor<RustGpu, 2, bf16>,
    gate_proj: Tensor<RustGpu, 2, bf16>,
    up_proj: Tensor<RustGpu, 2, bf16>,
    down_proj: Tensor<RustGpu, 2, bf16>,
}

struct Model {
    embed_tokens: Tensor<RustGpu, 2, bf16>, // [vocab, hidden]
    norm: Tensor<RustGpu, 1, f32>,          // final norm [hidden]
    lm_head: Tensor<RustGpu, 2, bf16>,      // [hidden, vocab] (transposed)
    layers: Vec<LayerWeights>,
}

/// The sharded weight files opened from disk, with a name → shard lookup.
struct ShardedWeights {
    map: HashMap<String, String>,            // tensor name -> shard filename
    files: HashMap<String, SafetensorsFile>, // shard filename -> parsed file
}

impl ShardedWeights {
    fn open(dir: &Path) -> Self {
        let raw = std::fs::read_to_string(dir.join("model.safetensors.index.json"))
            .expect("missing model.safetensors.index.json");
        let index: IndexJson = serde_json::from_str(&raw).expect("bad index json");

        let mut filenames: Vec<String> = index.weight_map.values().cloned().collect();
        filenames.sort();
        filenames.dedup();

        let mut files = HashMap::new();
        for f in &filenames {
            let sf = SafetensorsFile::open(dir.join(f))
                .unwrap_or_else(|e| panic!("failed to open shard {f}: {e}"));
            files.insert(f.clone(), sf);
        }

        Self {
            map: index.weight_map,
            files,
        }
    }

    fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    fn read(&self, name: &str, transpose: bool) -> Vec<f32> {
        let shard = self
            .map
            .get(name)
            .unwrap_or_else(|| panic!("tensor '{name}' not in index"));
        let sf = self
            .files
            .get(shard)
            .unwrap_or_else(|| panic!("shard '{shard}' not loaded"));
        let info = sf
            .tensor_info(name)
            .unwrap_or_else(|e| panic!("missing tensor '{name}': {e}"));
        let data = sf
            .read_tensor_f32(name)
            .unwrap_or_else(|e| panic!("failed to read '{name}': {e}"));

        if !transpose {
            return data;
        }

        let (out, input) = (info.shape[0], info.shape[1]);
        let mut t = vec![0.0f32; input * out];
        for i in 0..input {
            for o in 0..out {
                t[i * out + o] = data[o * input + i];
            }
        }
        t
    }

    /// Read a weight as native `bf16` (the checkpoint's on-disk dtype), reading
    /// the raw 2-byte little-endian values directly (no f32 round-trip) and
    /// transposing `[out, in]` → `[in, out]` when requested.
    fn read_bf16(&self, name: &str, transpose: bool) -> Vec<bf16> {
        let shard = self
            .map
            .get(name)
            .unwrap_or_else(|| panic!("tensor '{name}' not in index"));
        let sf = self
            .files
            .get(shard)
            .unwrap_or_else(|| panic!("shard '{shard}' not loaded"));
        let info = sf
            .tensor_info(name)
            .unwrap_or_else(|e| panic!("missing tensor '{name}': {e}"));
        let raw = sf
            .read_tensor_raw(name)
            .unwrap_or_else(|e| panic!("failed to read '{name}': {e}"));

        let data: Vec<bf16> = raw
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
            .collect();

        if !transpose {
            return data;
        }

        let (out, input) = (info.shape[0], info.shape[1]);
        let mut t = vec![bf16::from_f32(0.0); input * out];
        for i in 0..input {
            for o in 0..out {
                t[i * out + o] = data[o * input + i];
            }
        }
        t
    }
}

/// Download `url` to `dest` atomically (to a `.part` file, renamed on success),
/// so an interrupted download can never leave a partial file that masquerades
/// as complete. Uses `curl` with HTTP/1.1 to avoid an HTTP/2 stream-close issue
/// on HuggingFace's CDN.
fn download(url: &str, dest: &Path) {
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let _ = std::fs::remove_file(&part); // drop any stale partial download
    eprintln!("Downloading {} ...", dest.display());
    let status = std::process::Command::new("curl")
        .args(["-sSL", "--http1.1", "-o", part.to_str().unwrap(), url])
        .status()
        .expect("failed to run `curl` (is it installed?)");
    if !status.success() {
        panic!("download failed: {url}");
    }
    std::fs::rename(&part, dest).expect("failed to finalize download");
}

/// Lightweight completeness check: parse only the safetensors header and compare
/// the declared data extent against the on-disk file size, without loading the
/// (multi-GB) tensor data into memory.
fn safetensors_is_complete(path: &Path) -> bool {
    use std::io::Read;

    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 8];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    let hlen = u64::from_le_bytes(hdr) as usize;
    let mut hbuf = vec![0u8; hlen];
    if f.read_exact(&mut hbuf).is_err() {
        return false;
    }
    let Ok(map): Result<serde_json::Value, _> = serde_json::from_slice(&hbuf) else {
        return false;
    };
    let mut max_end = 0usize;
    if let Some(obj) = map.as_object() {
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            if let Some(end) = v
                .get("data_offsets")
                .and_then(|o| o.get(1))
                .and_then(|x| x.as_u64())
            {
                max_end = max_end.max(end as usize);
            }
        }
    }
    let expected = 8 + hlen + max_end;
    let actual = std::fs::metadata(path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);
    actual >= expected
}

/// Download `url` to `dest` if missing or empty.
fn ensure_file(url: &str, dest: &Path) {
    let present = std::fs::metadata(dest)
        .map(|m| m.len() > 0)
        .unwrap_or(false);
    if present {
        return;
    }
    download(url, dest);
}

/// Ensure a safetensors shard is present AND complete, re-downloading if it is
/// missing or truncated.
fn ensure_shard(url: &str, dest: &Path) {
    let complete = std::fs::metadata(dest)
        .map(|_| safetensors_is_complete(dest))
        .unwrap_or(false);
    if complete {
        return;
    }
    let _ = std::fs::remove_file(dest);
    download(url, dest);
}

/// Ensure all required files are present, downloading any that are missing.
fn ensure_models(model_id: &str, dir: &Path) {
    std::fs::create_dir_all(dir).expect("failed to create model dir");
    let base = format!("{BASE_URL_PREFIX}/{model_id}/resolve/main");

    for f in [
        "config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
    ] {
        ensure_file(&format!("{base}/{f}"), &dir.join(f));
    }

    // Discover the shard filenames from the index and fetch each one.
    let raw = std::fs::read_to_string(dir.join("model.safetensors.index.json"))
        .expect("missing model.safetensors.index.json");
    let index: IndexJson = serde_json::from_str(&raw).expect("bad index json");
    let mut shards: Vec<&String> = index.weight_map.values().collect();
    shards.sort();
    shards.dedup();
    for s in shards {
        ensure_shard(&format!("{base}/{s}"), &dir.join(s));
    }
}

/// Precompute RoPE `cos`/`sin` tables of shape `[seq, head_dim]`, with the first
/// and second halves identical (the HF `cos = cat([cos, cos])` convention).
fn rope_tables(seq: usize, head_dim: usize, rope_theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; seq * head_dim];
    let mut sin = vec![0.0f32; seq * head_dim];

    for p in 0..seq {
        for i in 0..half {
            let exponent = -2.0 * (i as f32) / (head_dim as f32);
            let theta = (p as f32) * rope_theta.powf(exponent);
            let (c, s) = (theta.cos(), theta.sin());
            cos[p * head_dim + i] = c;
            cos[p * head_dim + i + half] = c;
            sin[p * head_dim + i] = s;
            sin[p * head_dim + i + half] = s;
        }
    }
    (cos, sin)
}

fn main() -> AbResult<()> {
    afterburner_rustgpu::init();

    let args = Args::parse();
    let dir = args.model_dir;
    ensure_models(&args.model, &dir);

    let config: Config =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
            .expect("failed to parse config.json");
    let weights = ShardedWeights::open(&dir);

    let hidden = config.hidden_size;
    let head_dim = config.head_dim();
    let n_kv_heads = config.num_key_value_heads;

    let embed_tokens = RustGpu::new_tensor(
        Shape([config.vocab_size, hidden]),
        weights.read_bf16("model.embed_tokens.weight", false),
    );
    let norm = RustGpu::new_tensor(Shape([hidden]), weights.read("model.norm.weight", false));
    // Qwen3 stores lm_head.weight separately (shard 2) despite tying embeddings.
    let lm_head = if weights.has("lm_head.weight") {
        RustGpu::new_tensor(
            Shape([hidden, config.vocab_size]),
            weights.read_bf16("lm_head.weight", true),
        )
    } else {
        RustGpu::new_tensor(
            Shape([hidden, config.vocab_size]),
            weights.read_bf16("model.embed_tokens.weight", true),
        )
    };

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let p = format!("model.layers.{i}");
        layers.push(LayerWeights {
            input_layernorm: RustGpu::new_tensor(
                Shape([hidden]),
                weights.read(&format!("{p}.input_layernorm.weight"), false),
            ),
            post_attention_layernorm: RustGpu::new_tensor(
                Shape([hidden]),
                weights.read(&format!("{p}.post_attention_layernorm.weight"), false),
            ),
            q_norm: RustGpu::new_tensor(
                Shape([head_dim]),
                weights.read(&format!("{p}.self_attn.q_norm.weight"), false),
            ),
            k_norm: RustGpu::new_tensor(
                Shape([head_dim]),
                weights.read(&format!("{p}.self_attn.k_norm.weight"), false),
            ),
            q_proj: RustGpu::new_tensor(
                Shape([hidden, hidden]),
                weights.read_bf16(&format!("{p}.self_attn.q_proj.weight"), true),
            ),
            k_proj: RustGpu::new_tensor(
                Shape([hidden, n_kv_heads * head_dim]),
                weights.read_bf16(&format!("{p}.self_attn.k_proj.weight"), true),
            ),
            v_proj: RustGpu::new_tensor(
                Shape([hidden, n_kv_heads * head_dim]),
                weights.read_bf16(&format!("{p}.self_attn.v_proj.weight"), true),
            ),
            o_proj: RustGpu::new_tensor(
                Shape([hidden, hidden]),
                weights.read_bf16(&format!("{p}.self_attn.o_proj.weight"), true),
            ),
            gate_proj: RustGpu::new_tensor(
                Shape([hidden, config.intermediate_size]),
                weights.read_bf16(&format!("{p}.mlp.gate_proj.weight"), true),
            ),
            up_proj: RustGpu::new_tensor(
                Shape([hidden, config.intermediate_size]),
                weights.read_bf16(&format!("{p}.mlp.up_proj.weight"), true),
            ),
            down_proj: RustGpu::new_tensor(
                Shape([config.intermediate_size, hidden]),
                weights.read_bf16(&format!("{p}.mlp.down_proj.weight"), true),
            ),
        });
    }

    let model = Model {
        embed_tokens,
        norm,
        lm_head,
        layers,
    };

    let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
        .expect("failed to load tokenizer.json");
    let encoding = tokenizer
        .encode(args.prompt.clone(), true)
        .expect("failed to tokenize prompt");
    let mut ids: Vec<i32> = encoding.get_ids().iter().map(|&x| x as i32).collect();

    let scale = 1.0 / (head_dim as f32).sqrt();
    let eos = tokenizer
        .token_to_id("<|im_end|>")
        .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
        .map(|x| x as i32);

    for _ in 0..args.max_new_tokens {
        let logits = forward(&model, &ids, &config, scale)?;
        let next = last_token_argmax(&logits)?;
        ids.push(next);
        if eos == Some(next) {
            break;
        }
    }

    let text = tokenizer
        .decode(&ids.iter().map(|&x| x as u32).collect::<Vec<_>>(), true)
        .expect("failed to decode");
    println!("{text}");

    Ok(())
}

/// Take the final row of a `[seq, vocab]` logits tensor and argmax it on the host.
fn last_token_argmax(logits: &Tensor<RustGpu, 2, f32>) -> AbResult<i32> {
    let seq = logits.shape().as_slice()[0];
    let vocab = logits.shape().as_slice()[1];

    let flat = logits.to_vec();
    let row = &flat[(seq - 1) * vocab..];
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    Ok(best as i32)
}

/// One forward pass: embed → N×[RMSNorm → (Q/K/V proj + QK-norm + RoPE) → GQA
/// attention → residual → RMSNorm → SwiGLU MLP → residual] → RMSNorm → lm_head.
fn forward(
    model: &Model,
    ids: &[i32],
    config: &Config,
    scale: f32,
) -> AbResult<Tensor<RustGpu, 2, f32>> {
    let seq = ids.len();
    let hidden = config.hidden_size;
    let head_dim = config.head_dim();
    let n_heads = config.num_attention_heads;
    let n_kv_heads = config.num_key_value_heads;

    let indices: Tensor<RustGpu, 1, i32> = RustGpu::new_tensor(Shape([seq]), ids.to_vec());
    let mut h: Tensor<RustGpu, 2, f32> = model.embed_tokens.gather_bf16(&indices)?;

    let (cos, sin) = rope_tables(seq, head_dim, config.rope_theta);
    let cos_t: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([seq, head_dim]), cos);
    let sin_t: Tensor<RustGpu, 2, f32> = RustGpu::new_tensor(Shape([seq, head_dim]), sin);

    for layer in &model.layers {
        // ---- attention ----
        let residual = h.clone();
        let normed = h.rms_norm(&layer.input_layernorm, config.rms_norm_eps)?;

        let q = normed.matmul_bf16(&layer.q_proj)?; // [seq, hidden]
        let q3 = q.reshape([seq, n_heads, head_dim])?;
        let q3 = q3.rms_norm(&layer.q_norm, config.rms_norm_eps)?; // QK-norm
        let q3 = q3.rope(&cos_t, &sin_t)?;

        let k = normed.matmul_bf16(&layer.k_proj)?; // [seq, n_kv_heads * head_dim]
        let k3 = k.reshape([seq, n_kv_heads, head_dim])?;
        let k3 = k3.rms_norm(&layer.k_norm, config.rms_norm_eps)?; // QK-norm
        let k3 = k3.rope(&cos_t, &sin_t)?;

        let v = normed.matmul_bf16(&layer.v_proj)?; // [seq, n_kv_heads * head_dim]
        let v3 = v.reshape([seq, n_kv_heads, head_dim])?;

        let attn3 = q3.attention(&k3, &v3, scale)?;
        let attn = attn3.reshape([seq, hidden])?;
        let attn = attn.matmul_bf16(&layer.o_proj)?;
        h = residual.add(&attn)?;

        // ---- MLP (SwiGLU) ----
        let residual = h.clone();
        let normed = h.rms_norm(&layer.post_attention_layernorm, config.rms_norm_eps)?;
        let gate = normed.matmul_bf16(&layer.gate_proj)?.silu()?;
        let up = normed.matmul_bf16(&layer.up_proj)?;
        let act = gate.mul(&up)?;
        let mlp_out = act.matmul_bf16(&layer.down_proj)?;
        h = residual.add(&mlp_out)?;
    }

    let h = h.rms_norm(&model.norm, config.rms_norm_eps)?;
    h.matmul_bf16(&model.lm_head)
}

#[derive(Parser, Debug)]
struct Args {
    /// HuggingFace model id to download/load.
    #[arg(long, default_value = DEFAULT_MODEL)]
    model: String,
    /// Directory to cache the downloaded checkpoint in.
    #[arg(long, default_value = DEFAULT_MODEL_DIR)]
    model_dir: PathBuf,
    /// Input prompt.
    #[arg(long, default_value = "def fib(n):")]
    prompt: String,
    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 32)]
    max_new_tokens: usize,
}
