//! Spike: Rust inference latency/RSS vs the PyTorch baseline.
//!   rs ort    <onnx_dir> <cpu|coreml> <gpt2|clf>
//!   rs bert   <hf_snapshot> <cpu|metal>
//!   rs qwen   <hf_snapshot> <cpu|metal>
use anyhow::{anyhow, Result};
use std::time::Instant;

const PARA: &str = "Large language models have changed how people write, study and work. They can draft emails, summarize long reports, and explain difficult topics in plain language. However, their fluency also raises concerns about academic integrity, misinformation, and the erosion of trust in online content. ";

fn peak_rss_mb() -> f64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    u.ru_maxrss as f64 / (1024.0 * 1024.0) // bytes on macOS
}

fn tokenize(path: &std::path::Path) -> Result<Vec<u32>> {
    let tok = tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow!("{e}"))?;
    let mut ids = tok.encode(PARA.repeat(6), true).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    ids.truncate(512);
    Ok(ids)
}

/// rows of (ll, log_rank, entropy, mean_ref, var_ref) -> summary, same as common.reduce
fn reduce(rows: &[Vec<f32>]) -> serde_json::Value {
    let n = rows.len() as f64;
    let col = |i: usize| rows.iter().map(|r| r[i] as f64).sum::<f64>();
    let (ll, lr, ent, mu, var) = (col(0), col(1), col(2), col(3), col(4));
    serde_json::json!({"ppl": (-ll / n).exp(), "log_rank": lr / n, "entropy": ent / n,
                       "fastdetect_crit": (ll - mu) / var.sqrt()})
}

fn bench<F: FnMut() -> Result<serde_json::Value>>(label: &str, t0: Instant, load_s: f64, ntok: usize, mut run: F) -> Result<()> {
    let t = Instant::now();
    run()?;
    let first = t.elapsed().as_secs_f64();
    let wall_first = t0.elapsed().as_secs_f64();
    let mut ts = vec![];
    let mut out = serde_json::Value::Null;
    for _ in 0..10 {
        let t = Instant::now();
        out = run()?;
        ts.push(t.elapsed().as_secs_f64());
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{}", serde_json::json!({"cfg": label, "tokens": ntok, "load_s": (load_s*100.0).round()/100.0,
        "first_ms": (first*1000.0).round(), "median_ms": (ts[5]*1000.0).round(),
        "wall_to_first_s": (wall_first*100.0).round()/100.0, "peak_rss_MB": peak_rss_mb().round(), "out": out}));
    Ok(())
}

fn run_ort(dir: &str, dev: &str, kind: &str, t0: Instant) -> Result<()> {
    use ort::{ep::CoreML, session::Session, value::TensorRef};
    let dir = std::path::Path::new(dir);
    let ids = tokenize(&dir.join("tokenizer.json"))?;
    let n = ids.len();
    let t = Instant::now();
    let env = ort::init_from(std::env::var("ORT_DYLIB_PATH")?)?.build()?;
    let e = |x: ort::Error<_>| anyhow!("{x}");
    let mut b = Session::builder(&env)?.with_optimization_level(ort::session::builder::GraphOptimizationLevel::All).map_err(e)?
        .with_intra_threads(std::env::var("ORT_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(10)).map_err(|x| anyhow!("{x}"))?;
    if dev == "coreml" {
        b = b.with_execution_providers([CoreML::default().build()]).map_err(|x| anyhow!("{x}"))?;
    }
    let mut s = b.commit_from_file(dir.join("model.onnx"))?;
    let load = t.elapsed().as_secs_f64();
    let inp = ndarray::Array2::<i64>::from_shape_vec((1, n), ids.iter().map(|&x| x as i64).collect())?;
    let mask = ndarray::Array2::<i64>::ones((1, n));
    let kind = kind.to_string();
    bench(&format!("rust-ort-{dev}"), t0, load, n, move || {
        let o = s.run(ort::inputs!["input_ids" => TensorRef::from_array_view(&inp)?,
                                    "attention_mask" => TensorRef::from_array_view(&mask)?])?;
        let (shape, data) = o[0].try_extract_tensor::<f32>()?;
        if kind == "gpt2" {
            let w = shape[shape.len() - 1] as usize;
            let rows: Vec<Vec<f32>> = data.chunks(w).map(|c| c.to_vec()).collect();
            Ok(reduce(&rows))
        } else {
            Ok(serde_json::json!({"probs": data.to_vec()}))
        }
    })
}

fn device(d: &str) -> Result<candle_core::Device> {
    Ok(if d == "metal" { candle_core::Device::new_metal(0)? } else { candle_core::Device::Cpu })
}

fn run_bert(snap: &str, dev: &str, t0: Instant) -> Result<()> {
    use candle_core::{DType, Tensor};
    use candle_transformers::models::modernbert::{Config, ModernBertForSequenceClassification};
    let p = std::path::Path::new(snap);
    let ids = tokenize(&p.join("tokenizer.json"))?;
    let n = ids.len();
    let d = device(dev)?;
    let dt = if std::env::var("BERT_F16").is_ok() { DType::F16 } else { DType::F32 }; // candle modernbert mixes dtypes in f16
    let t = Instant::now();
    // HF config omits id2label (transformers defaults to 2 labels); candle needs it explicit.
    let mut raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p.join("config.json"))?)?;
    if raw.get("id2label").map_or(true, |v| v.is_null()) {
        raw["id2label"] = serde_json::json!({"0": "human", "1": "ai"});
        raw["label2id"] = serde_json::json!({"human": "0", "ai": "1"});
    }
    let cfg: Config = serde_json::from_value(raw)?;
    let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[p.join("model.safetensors")], dt, &d)? };
    let m = ModernBertForSequenceClassification::load(vb, &cfg)?;
    let load = t.elapsed().as_secs_f64();
    let x = Tensor::new(ids.as_slice(), &d)?.unsqueeze(0)?;
    let mask = x.ones_like()?;
    bench(&format!("rust-candle-{dev}"), t0, load, n, move || {
        let probs = m.forward(&x, &mask)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(serde_json::json!({"probs": probs}))
    })
}

fn run_qwen(snap: &str, dev: &str, t0: Instant) -> Result<()> {
    use candle_core::{DType, Tensor, D};
    use candle_transformers::models::qwen2::{Config, Model};
    let p = std::path::Path::new(snap);
    let ids = tokenize(&p.join("tokenizer.json"))?;
    let n = ids.len();
    let d = device(dev)?;
    let dt = if dev == "metal" { DType::F16 } else { DType::F32 };
    let t = Instant::now();
    let cfg: Config = serde_json::from_str(&std::fs::read_to_string(p.join("config.json"))?)?;
    let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[p.join("model.safetensors")], dt, &d)? };
    let emb = vb.get((cfg.vocab_size, cfg.hidden_size), "model.embed_tokens.weight")?; // tied lm_head
    let mut m = Model::new(&cfg, vb)?;
    let load = t.elapsed().as_secs_f64();
    let x = Tensor::new(ids.as_slice(), &d)?.unsqueeze(0)?;
    let labels = Tensor::new(&ids[1..], &d)?.unsqueeze(1)?;
    bench(&format!("rust-candle-{dev}"), t0, load, n, move || {
        m.clear_kv_cache();
        let h = m.forward(&x, 0, None)?.squeeze(0)?.narrow(0, 0, n - 1)?;
        let logits = h.matmul(&emb.t()?)?.to_dtype(DType::F32)?;
        let lp = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
        let ll = lp.gather(&labels, 1)?; // [T-1,1]
        let rank = (lp.broadcast_gt(&ll)?.to_dtype(DType::F32)?.sum(1)? + 1.0)?.log()?;
        let pr = lp.exp()?;
        let mean = (&pr * &lp)?.sum(1)?;
        let var = ((&pr * lp.sqr()?)?.sum(1)? - mean.sqr()?)?;
        let ent = mean.neg()?;
        let f = Tensor::stack(&[ll.squeeze(1)?, rank, ent, mean, var], 1)?.to_vec2::<f32>()?;
        Ok(reduce(&f))
    })
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "ort" => run_ort(&a[2], &a[3], &a[4], t0),
        "bert" => run_bert(&a[2], &a[3], t0),
        "qwen" => run_qwen(&a[2], &a[3], t0),
        _ => Err(anyhow!("usage")),
    }
}
