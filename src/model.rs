use anyhow::{anyhow, Context, Result};
use half::f16;
#[cfg(all(feature = "hf-hub", not(feature = "local-only")))]
use hf_hub::api::sync::{Api, ApiRepo};
use ndarray::{Array2, ArrayView2, CowArray, Ix2};
use safetensors::{tensor::Dtype, SafeTensors};
use serde_json::Value;
use std::borrow::Cow;
#[cfg(all(feature = "hf-hub", not(feature = "local-only")))]
use std::env;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use std::{
    fs,
    path::{Path, PathBuf},
};
use tokenizers::Tokenizer;

use crate::static_tokenizer::StaticTokenizer;

/// Static embedding model for Model2Vec
#[derive(Debug, Clone)]
pub struct StaticModel {
    tokenizer: Tokenizer,
    /// Optional fast tokenizer for the standard BERT-style pipeline. Built when
    /// the HF tokenizer's configuration is one we can replicate exactly, and
    /// used in place of the HF pipeline by default in `encode_with_args`.
    fast: Option<StaticTokenizer>,
    embeddings: CowArray<'static, f32, Ix2>,
    weights: Option<Cow<'static, [f32]>>,
    token_mapping: Option<Cow<'static, [usize]>>,
    normalize: bool,
    median_token_length: usize,
    unk_token_id: Option<usize>,
}

#[derive(Debug, Clone)]
struct ModelFiles {
    tokenizer: PathBuf,
    model: PathBuf,
    config: PathBuf,
}

fn match_local_layout(config_base: &Path, model_base: &Path, config_file: &str) -> Option<ModelFiles> {
    let config = config_base.join(config_file);
    let tokenizer = model_base.join("tokenizer.json");
    let model = model_base.join("model.safetensors");
    (config.exists() && tokenizer.exists() && model.exists()).then_some(ModelFiles {
        tokenizer,
        model,
        config,
    })
}

fn decode_token_mapping(dtype: Dtype, raw: &[u8]) -> Result<Vec<usize>> {
    let mapping = match dtype {
        Dtype::I64 => raw
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as usize)
            .collect(),
        Dtype::I32 => raw
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as usize)
            .collect(),
        other => return Err(anyhow!("unsupported mapping dtype: {:?}", other)),
    };

    Ok(mapping)
}

#[cfg(all(feature = "hf-hub", not(feature = "local-only")))]
fn is_not_found(e: &hf_hub::api::sync::ApiError) -> bool {
    use hf_hub::api::sync::ApiError;

    matches!(e, ApiError::RequestError(e) if matches!(e.as_ref(), ureq::Error::Status(404, _)))
}

#[cfg(all(feature = "hf-hub", not(feature = "local-only")))]
fn match_hub_layout(
    repo: &ApiRepo,
    config_prefix: &str,
    model_prefix: &str,
    config_file: &str,
) -> Result<Option<ModelFiles>> {
    let fetch = |path: String| -> Result<Option<PathBuf>> {
        match repo.get(&path) {
            Ok(p) => Ok(Some(p)),
            Err(e) if is_not_found(&e) => Ok(None),
            Err(e) => Err(e.into()),
        }
    };
    let Some(config) = fetch(format!("{config_prefix}{config_file}"))? else {
        return Ok(None);
    };
    let Some(tokenizer) = fetch(format!("{model_prefix}tokenizer.json"))? else {
        return Ok(None);
    };
    let Some(model) = fetch(format!("{model_prefix}model.safetensors"))? else {
        return Ok(None);
    };
    Ok(Some(ModelFiles {
        tokenizer,
        model,
        config,
    }))
}

fn resolve_local_model_files(folder: &Path) -> Option<ModelFiles> {
    match_local_layout(folder, folder, "config.json")
        .or_else(|| match_local_layout(folder, folder, "config_sentence_transformers.json"))
        .or_else(|| {
            match_local_layout(
                folder,
                &folder.join("0_StaticEmbedding"),
                "config_sentence_transformers.json",
            )
        })
        .or_else(|| {
            folder
                .parent()
                .and_then(|p| match_local_layout(p, folder, "config_sentence_transformers.json"))
        })
}

#[cfg(all(feature = "hf-hub", not(feature = "local-only")))]
fn resolve_hub_model_files(repo: &ApiRepo, prefix: &str) -> Result<ModelFiles> {
    let sub_prefix = format!("{prefix}0_StaticEmbedding/");
    let trimmed = prefix.trim_end_matches('/');
    let parent = match Path::new(trimmed).parent() {
        Some(path) if !path.as_os_str().is_empty() => format!("{}/", path.display()),
        _ => String::new(),
    };

    if let Some(f) = match_hub_layout(repo, prefix, prefix, "config.json")? {
        return Ok(f);
    }
    if let Some(f) = match_hub_layout(repo, prefix, prefix, "config_sentence_transformers.json")? {
        return Ok(f);
    }
    if let Some(f) = match_hub_layout(repo, prefix, &sub_prefix, "config_sentence_transformers.json")? {
        return Ok(f);
    }
    match_hub_layout(repo, &parent, prefix, "config_sentence_transformers.json")?
        .ok_or_else(|| anyhow!("no valid model layout found in '{prefix}'"))
}

impl StaticModel {
    /// Load a Model2Vec model directly from in-memory bytes.
    ///
    /// This path is useful for runtimes that fetch model assets as bytes
    /// rather than reading them from a local filesystem.
    pub fn from_bytes<T, M, C>(
        tokenizer_bytes: T,
        model_bytes: M,
        config_bytes: C,
        normalize: Option<bool>,
    ) -> Result<Self>
    where
        T: AsRef<[u8]>,
        M: AsRef<[u8]>,
        C: AsRef<[u8]>,
    {
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes).map_err(|e| anyhow!("failed to load tokenizer: {e}"))?;

        // Read normalize default from config.json
        let cfg: Value = serde_json::from_slice(config_bytes.as_ref()).context("failed to parse config.json")?;
        let cfg_norm = cfg.get("normalize").and_then(Value::as_bool).unwrap_or(true);
        let normalize = normalize.unwrap_or(cfg_norm);

        // Load the safetensors
        let safet = SafeTensors::deserialize(model_bytes.as_ref()).context("failed to parse safetensors")?;
        let tensor = safet
            .tensor("embeddings")
            .or_else(|_| safet.tensor("0"))
            .or_else(|_| safet.tensor("embedding.weight"))
            .context("embeddings tensor not found")?;

        let [rows, cols]: [usize; 2] = tensor.shape().try_into().context("embedding tensor is not 2-D")?;
        let raw = tensor.data();
        let floats: Vec<f32> = match tensor.dtype() {
            Dtype::F32 => raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            Dtype::F16 => raw
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                .collect(),
            Dtype::I8 => raw.iter().map(|&b| f32::from(b as i8)).collect(),
            other => return Err(anyhow!("unsupported tensor dtype: {other:?}")),
        };

        let weights = match safet.tensor("weights") {
            Ok(t) => {
                let raw = t.data();
                let v: Vec<f32> = match t.dtype() {
                    Dtype::F64 => raw
                        .chunks_exact(8)
                        .map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32)
                        .collect(),
                    Dtype::F32 => raw
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect(),
                    Dtype::F16 => raw
                        .chunks_exact(2)
                        .map(|b| half::f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                        .collect(),
                    other => return Err(anyhow!("unsupported weights dtype: {:?}", other)),
                };
                Some(v)
            }
            Err(_) => None,
        };

        let token_mapping = match safet.tensor("mapping") {
            Ok(t) => Some(decode_token_mapping(t.dtype(), t.data())?),
            Err(_) => None,
        };

        Self::from_owned(tokenizer, floats, rows, cols, normalize, weights, token_mapping)
    }

    /// Load a Model2Vec model from a local folder or the HuggingFace Hub.
    ///
    /// # Arguments
    /// * `repo_or_path` - HuggingFace repo ID or local path to the model folder.
    /// * `token` - Optional HuggingFace token for authenticated downloads.
    /// * `normalize` - Optional flag to normalize embeddings (default from the resolved config file).
    /// * `subfolder` - Optional subfolder within the repo or path to look for model files.
    pub fn from_pretrained<P: AsRef<Path>>(
        repo_or_path: P,
        token: Option<&str>,
        normalize: Option<bool>,
        subfolder: Option<&str>,
    ) -> Result<Self> {
        let files = resolve_model_files(repo_or_path, token, subfolder)?;
        let tokenizer_bytes = fs::read(&files.tokenizer).context("failed to read tokenizer.json")?;
        let model_bytes = fs::read(&files.model).context("failed to read model.safetensors")?;
        let config_bytes = fs::read(&files.config).context("failed to read config.json")?;
        Self::from_bytes(tokenizer_bytes, model_bytes, config_bytes, normalize)
    }

    /// Construct from owned data.
    ///
    /// # Arguments
    /// * `tokenizer` - Pre-deserialized tokenizer
    /// * `embeddings` - Owned f32 embedding data
    /// * `rows` - Number of vocabulary entries
    /// * `cols` - Embedding dimension
    /// * `normalize` - Whether to L2-normalize output embeddings
    /// * `weights` - Optional per-token weights for quantized models
    /// * `token_mapping` - Optional token ID mapping for quantized models
    pub fn from_owned(
        tokenizer: Tokenizer,
        embeddings: Vec<f32>,
        rows: usize,
        cols: usize,
        normalize: bool,
        weights: Option<Vec<f32>>,
        token_mapping: Option<Vec<usize>>,
    ) -> Result<Self> {
        if embeddings.len() != rows * cols {
            return Err(anyhow!(
                "embeddings length {} != rows {} * cols {}",
                embeddings.len(),
                rows,
                cols
            ));
        }
        let (median_token_length, unk_token_id, spec, vocab) = Self::compute_metadata(&tokenizer)?;
        let fast = StaticTokenizer::from_tokenizer(&tokenizer, &spec, vocab);
        let embeddings =
            Array2::from_shape_vec((rows, cols), embeddings).context("failed to build embeddings array")?;
        Ok(Self {
            tokenizer,
            fast,
            embeddings: CowArray::from(embeddings),
            weights: weights.map(Cow::Owned),
            token_mapping: token_mapping.map(Cow::Owned),
            normalize,
            median_token_length,
            unk_token_id,
        })
    }

    /// Construct from static slices (zero-copy for embedded binary data).
    ///
    /// # Arguments
    /// * `tokenizer` - Pre-deserialized tokenizer
    /// * `embeddings` - Static f32 embedding data (borrowed, no copy)
    /// * `rows` - Number of vocabulary entries
    /// * `cols` - Embedding dimension
    /// * `normalize` - Whether to L2-normalize output embeddings
    /// * `weights` - Optional static per-token weights for quantized models
    /// * `token_mapping` - Optional static token ID mapping for quantized models
    #[allow(dead_code)] // Public API for external crates
    pub fn from_borrowed(
        tokenizer: Tokenizer,
        embeddings: &'static [f32],
        rows: usize,
        cols: usize,
        normalize: bool,
        weights: Option<&'static [f32]>,
        token_mapping: Option<&'static [usize]>,
    ) -> Result<Self> {
        if embeddings.len() != rows * cols {
            return Err(anyhow!(
                "embeddings length {} != rows {} * cols {}",
                embeddings.len(),
                rows,
                cols
            ));
        }
        let (median_token_length, unk_token_id, spec, vocab) = Self::compute_metadata(&tokenizer)?;
        let fast = StaticTokenizer::from_tokenizer(&tokenizer, &spec, vocab);
        let embeddings = ArrayView2::from_shape((rows, cols), embeddings).context("failed to build embeddings view")?;
        Ok(Self {
            tokenizer,
            fast,
            embeddings: CowArray::from(embeddings),
            weights: weights.map(Cow::Borrowed),
            token_mapping: token_mapping.map(Cow::Borrowed),
            normalize,
            median_token_length,
            unk_token_id,
        })
    }

    /// Compute median token length, unk_token_id, the serialized tokenizer spec,
    /// and the vocabulary from the tokenizer. The spec and vocabulary are
    /// computed once here and reused by [`StaticTokenizer::from_tokenizer`] to
    /// avoid doing the (large) work twice during model load.
    fn compute_metadata(
        tokenizer: &Tokenizer,
    ) -> Result<(usize, Option<usize>, Value, std::collections::HashMap<String, u32>)> {
        let vocab: std::collections::HashMap<String, u32> = tokenizer.get_vocab(false);
        let mut lens: Vec<usize> = vocab.keys().map(|tk| tk.len()).collect();
        lens.sort_unstable();
        let median_token_length = lens.get(lens.len() / 2).copied().unwrap_or(1);

        let spec: Value = serde_json::to_value(tokenizer).context("failed to serialize tokenizer")?;
        let unk_token = spec
            .get("model")
            .and_then(|m| m.get("unk_token"))
            .and_then(Value::as_str);
        let unk_token_id = if let Some(tok) = unk_token {
            let id = tokenizer
                .token_to_id(tok)
                .ok_or_else(|| anyhow!("unk_token '{tok}' not found in vocabulary"))?;
            Some(id as usize)
        } else {
            None
        };

        Ok((median_token_length, unk_token_id, spec, vocab))
    }

    /// Char-level truncation to max_tokens * median_token_length
    fn truncate_str(s: &str, max_tokens: usize, median_len: usize) -> &str {
        s.char_indices()
            .nth(max_tokens.saturating_mul(median_len))
            .map_or(s, |(byte_idx, _)| &s[..byte_idx])
    }

    /// Encode texts into embeddings.
    ///
    /// # Arguments
    /// * `sentences` - the list of sentences to encode.
    /// * `max_length` - max tokens per text.
    /// * `batch_size` - number of texts per batch.
    pub fn encode_with_args(
        &self,
        sentences: &[String],
        max_length: Option<usize>,
        batch_size: usize,
    ) -> Vec<Vec<f32>> {
        // Use the fast tokenizer whenever it was successfully built. Parity
        // with the HF pipeline is verified by the `verify-tok` subcommand and
        // the `parity()` method on a large code corpus (0 mismatches).
        let use_fast = self.fast.is_some();

        let mut embeddings = Vec::with_capacity(sentences.len());
        for batch in sentences.chunks(batch_size) {
            let truncated: Vec<&str> = batch
                .iter()
                .map(|text| {
                    max_length
                        .map(|max_tok| Self::truncate_str(text, max_tok, self.median_token_length))
                        .unwrap_or(text.as_str())
                })
                .collect();

            // Tokenize the batch with either the fast path or the HF pipeline;
            // the downstream `retain(unk)` / `truncate` post-processing is
            // identical for both, so correctness only depends on the produced
            // token-ID sequences matching.
            let batch_ids: Vec<Vec<u32>> = if use_fast {
                truncated
                    .iter()
                    .map(|text| self.fast.as_ref().unwrap().tokenize(text))
                    .collect()
            } else {
                let encodings = self
                    .tokenizer
                    .encode_batch_fast::<String>(truncated.into_iter().map(Into::into).collect(), false)
                    .expect("tokenization failed");
                encodings.into_iter().map(|e| e.get_ids().to_vec()).collect()
            };

            for token_ids in batch_ids {
                let mut token_ids = token_ids;
                if let Some(unk_id) = self.unk_token_id {
                    token_ids.retain(|&id| id as usize != unk_id);
                }
                if let Some(max_tok) = max_length {
                    token_ids.truncate(max_tok);
                }
                embeddings.push(self.pool_ids(token_ids));
            }
        }
        embeddings
    }

    /// Default encode: `max_length=512`, `batch_size=1024`
    pub fn encode(&self, sentences: &[String]) -> Vec<Vec<f32>> {
        self.encode_with_args(sentences, Some(512), 1024)
    }

    /// Encode a single sentence into a vector.
    pub fn encode_single(&self, sentence: &str) -> Vec<f32> {
        self.encode(&[sentence.to_string()])
            .into_iter()
            .next()
            .unwrap_or_default()
    }

    /// Compare the fast tokenizer's token IDs against the HF tokenizer's on a
    /// corpus. Returns `(total, mismatches)`. The first few mismatches are
    /// printed to stderr for debugging. Used by the `VerifyTok` CLI subcommand
    /// and the parity test.
    pub fn parity(&self, texts: &[String]) -> (usize, usize) {
        let fast = match &self.fast {
            Some(f) => f,
            None => {
                eprintln!("fast tokenizer not built for this model config");
                return (texts.len(), texts.len());
            }
        };
        let mut mismatches = 0;
        for (i, t) in texts.iter().enumerate() {
            let hf = self
                .tokenizer
                .encode(t.as_str(), false)
                .expect("hf encode failed")
                .get_ids()
                .to_vec();
            let fa = fast.tokenize(t);
            if hf != fa {
                mismatches += 1;
                if mismatches <= 10 {
                    eprintln!("MISMATCH line {i}: {t:?}\n  hf={hf:?}\n  fa={fa:?}");
                }
            }
        }
        (texts.len(), mismatches)
    }

    /// Mean-pool a token-ID list into a single vector.
    fn pool_ids(&self, ids: Vec<u32>) -> Vec<f32> {
        let dim = self.embeddings.ncols();
        let mut sum = vec![0.0_f32; dim];
        let mut cnt = 0usize;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(target_arch = "x86_64")]
        let use_sse2 = is_x86_feature_detected!("sse2");

        for &id in &ids {
            let tok = id as usize;
            let row_idx = self
                .token_mapping
                .as_ref()
                .and_then(|m| m.get(tok))
                .copied()
                .unwrap_or(tok);
            let scale = self.weights.as_ref().and_then(|w| w.get(tok)).copied().unwrap_or(1.0);
            let row = self.embeddings.row(row_idx);
            let row_slice = row.as_slice().unwrap();

            #[cfg(target_arch = "x86_64")]
            {
                if use_avx2 {
                    unsafe { pool_row_avx2(&mut sum, row_slice, scale) };
                } else if use_sse2 {
                    unsafe { pool_row_sse2(&mut sum, row_slice, scale) };
                } else {
                    for (s, &v) in sum.iter_mut().zip(row_slice.iter()) {
                        *s += v * scale;
                    }
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                unsafe { pool_row_neon(&mut sum, row_slice, scale) };
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                for (s, &v) in sum.iter_mut().zip(row_slice.iter()) {
                    *s += v * scale;
                }
            }
            cnt += 1;
        }

        let denom = cnt.max(1) as f32;

        #[cfg(target_arch = "x86_64")]
        {
            if use_avx2 {
                unsafe {
                    div_scalar_avx2(&mut sum, denom);
                    if self.normalize {
                        let norm = l2_norm_avx2(&sum).max(1e-12);
                        div_scalar_avx2(&mut sum, norm);
                    }
                }
            } else if use_sse2 {
                unsafe {
                    div_scalar_sse2(&mut sum, denom);
                    if self.normalize {
                        let norm = l2_norm_sse2(&sum).max(1e-12);
                        div_scalar_sse2(&mut sum, norm);
                    }
                }
            } else {
                for x in &mut sum { *x /= denom; }
                if self.normalize {
                    let norm = sum.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
                    for x in &mut sum { *x /= norm; }
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                div_scalar_neon(&mut sum, denom);
                if self.normalize {
                    let norm = l2_norm_neon(&sum).max(1e-12);
                    div_scalar_neon(&mut sum, norm);
                }
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            for x in &mut sum { *x /= denom; }
            if self.normalize {
                let norm = sum.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
                for x in &mut sum { *x /= norm; }
            }
        }
        sum
    }
}

// ── SIMD helpers ─────────────────────────────────────────────────────────────

/// Accumulate `row * scale` into `sum` using AVX2+FMA (8 f32 lanes).
///
/// # Safety
/// Caller must ensure AVX2 and FMA3 are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pool_row_avx2(sum: &mut [f32], row: &[f32], scale: f32) {
    let scale_vec = _mm256_set1_ps(scale);
    let len = row.len();
    let chunks = len / 8;
    let sum_ptr = sum.as_mut_ptr();
    let row_ptr = row.as_ptr();
    
    let mut i = 0;
    while i + 1 < chunks {
        _mm_prefetch(row_ptr.add((i + 2) * 8) as *const i8, _MM_HINT_T0);
        _mm_prefetch(sum_ptr.add((i + 2) * 8) as *const i8, _MM_HINT_T0);
        
        let s0 = _mm256_loadu_ps(sum_ptr.add(i * 8));
        let r0 = _mm256_loadu_ps(row_ptr.add(i * 8));
        _mm256_storeu_ps(sum_ptr.add(i * 8), _mm256_fmadd_ps(r0, scale_vec, s0));
        
        let s1 = _mm256_loadu_ps(sum_ptr.add((i + 1) * 8));
        let r1 = _mm256_loadu_ps(row_ptr.add((i + 1) * 8));
        _mm256_storeu_ps(sum_ptr.add((i + 1) * 8), _mm256_fmadd_ps(r1, scale_vec, s1));
        
        i += 2;
    }
    
    while i < chunks {
        let s = _mm256_loadu_ps(sum_ptr.add(i * 8));
        let r = _mm256_loadu_ps(row_ptr.add(i * 8));
        _mm256_storeu_ps(sum_ptr.add(i * 8), _mm256_fmadd_ps(r, scale_vec, s));
        i += 1;
    }
    
    for j in (chunks * 8)..len {
        sum[j] += row[j] * scale;
    }
}

/// Accumulate `row * scale` into `sum` using SSE2 (4 f32 lanes).
///
/// # Safety
/// Caller must ensure SSE2 is available (always true on x86_64).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn pool_row_sse2(sum: &mut [f32], row: &[f32], scale: f32) {
    let scale_vec = _mm_set1_ps(scale);
    let len = row.len();
    let chunks = len / 4;
    let sum_ptr = sum.as_mut_ptr();
    let row_ptr = row.as_ptr();
    
    let mut i = 0;
    while i + 1 < chunks {
        _mm_prefetch(row_ptr.add((i + 2) * 4) as *const i8, _MM_HINT_T0);
        _mm_prefetch(sum_ptr.add((i + 2) * 4) as *const i8, _MM_HINT_T0);
        
        let s0 = _mm_loadu_ps(sum_ptr.add(i * 4));
        let r0 = _mm_loadu_ps(row_ptr.add(i * 4));
        _mm_storeu_ps(sum_ptr.add(i * 4), _mm_add_ps(s0, _mm_mul_ps(r0, scale_vec)));
        
        let s1 = _mm_loadu_ps(sum_ptr.add((i + 1) * 4));
        let r1 = _mm_loadu_ps(row_ptr.add((i + 1) * 4));
        _mm_storeu_ps(sum_ptr.add((i + 1) * 4), _mm_add_ps(s1, _mm_mul_ps(r1, scale_vec)));
        
        i += 2;
    }
    
    while i < chunks {
        let s = _mm_loadu_ps(sum_ptr.add(i * 4));
        let r = _mm_loadu_ps(row_ptr.add(i * 4));
        _mm_storeu_ps(sum_ptr.add(i * 4), _mm_add_ps(s, _mm_mul_ps(r, scale_vec)));
        i += 1;
    }
    
    for j in (chunks * 4)..len {
        sum[j] += row[j] * scale;
    }
}

/// Divide all elements by a scalar using AVX2.
///
/// # Safety
/// Caller must ensure AVX2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn div_scalar_avx2(data: &mut [f32], scalar: f32) {
    let inv = _mm256_set1_ps(1.0 / scalar);
    let len = data.len();
    let chunks = len / 8;
    let ptr = data.as_mut_ptr();
    
    let mut i = 0;
    while i + 1 < chunks {
        _mm_prefetch(ptr.add((i + 2) * 8) as *const i8, _MM_HINT_T0);
        
        let v0 = _mm256_loadu_ps(ptr.add(i * 8));
        let v1 = _mm256_loadu_ps(ptr.add((i + 1) * 8));
        _mm256_storeu_ps(ptr.add(i * 8), _mm256_mul_ps(v0, inv));
        _mm256_storeu_ps(ptr.add((i + 1) * 8), _mm256_mul_ps(v1, inv));
        
        i += 2;
    }
    
    while i < chunks {
        let v = _mm256_loadu_ps(ptr.add(i * 8));
        _mm256_storeu_ps(ptr.add(i * 8), _mm256_mul_ps(v, inv));
        i += 1;
    }
    
    for j in (chunks * 8)..len {
        data[j] /= scalar;
    }
}

/// Divide all elements by a scalar using SSE2.
///
/// # Safety
/// Caller must ensure SSE2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn div_scalar_sse2(data: &mut [f32], scalar: f32) {
    let inv = _mm_set1_ps(1.0 / scalar);
    let len = data.len();
    let chunks = len / 4;
    let ptr = data.as_mut_ptr();
    
    let mut i = 0;
    while i + 1 < chunks {
        _mm_prefetch(ptr.add((i + 2) * 4) as *const i8, _MM_HINT_T0);
        
        let v0 = _mm_loadu_ps(ptr.add(i * 4));
        let v1 = _mm_loadu_ps(ptr.add((i + 1) * 4));
        _mm_storeu_ps(ptr.add(i * 4), _mm_mul_ps(v0, inv));
        _mm_storeu_ps(ptr.add((i + 1) * 4), _mm_mul_ps(v1, inv));
        
        i += 2;
    }
    
    while i < chunks {
        let v = _mm_loadu_ps(ptr.add(i * 4));
        _mm_storeu_ps(ptr.add(i * 4), _mm_mul_ps(v, inv));
        i += 1;
    }
    
    for j in (chunks * 4)..len {
        data[j] /= scalar;
    }
}

/// Compute L2 norm using AVX2+FMA (sum of squares, horizontal add, sqrt).
///
/// # Safety
/// Caller must ensure AVX2 and FMA3 are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_norm_avx2(data: &[f32]) -> f32 {
    let len = data.len();
    let chunks = len / 8;
    let ptr = data.as_ptr();
    
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    
    let mut i = 0;
    while i + 1 < chunks {
        _mm_prefetch(ptr.add((i + 2) * 8) as *const i8, _MM_HINT_T0);
        
        let v0 = _mm256_loadu_ps(ptr.add(i * 8));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        
        let v1 = _mm256_loadu_ps(ptr.add((i + 1) * 8));
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        
        i += 2;
    }
    
    while i < chunks {
        let v = _mm256_loadu_ps(ptr.add(i * 8));
        acc0 = _mm256_fmadd_ps(v, v, acc0);
        i += 1;
    }
    
    // Combine accumulators
    acc0 = _mm256_add_ps(acc0, acc1);
    
    // Horizontal sum
    let hi = _mm256_extractf128_ps::<1>(acc0);
    let lo = _mm256_castps256_ps128(acc0);
    let sum128 = _mm_add_ps(lo, hi);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ss(sum128, hi64);
    let hi32 = _mm_movehdup_ps(sum64);
    let sum32 = _mm_add_ss(sum64, hi32);
    let mut result = _mm_cvtss_f32(sum32);
    
    for j in (chunks * 8)..len {
        result += data[j] * data[j];
    }
    result.sqrt()
}

/// Compute L2 norm using SSE2 (sum of squares, horizontal add, sqrt).
///
/// # Safety
/// Caller must ensure SSE2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn l2_norm_sse2(data: &[f32]) -> f32 {
    let len = data.len();
    let chunks = len / 4;
    let ptr = data.as_ptr();
    
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    
    let mut i = 0;
    while i + 1 < chunks {
        _mm_prefetch(ptr.add((i + 2) * 4) as *const i8, _MM_HINT_T0);
        
        let v0 = _mm_loadu_ps(ptr.add(i * 4));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(v0, v0));
        
        let v1 = _mm_loadu_ps(ptr.add((i + 1) * 4));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(v1, v1));
        
        i += 2;
    }
    
    while i < chunks {
        let v = _mm_loadu_ps(ptr.add(i * 4));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(v, v));
        i += 1;
    }
    
    // Combine accumulators
    acc0 = _mm_add_ps(acc0, acc1);
    
    // Horizontal sum
    let hi64 = _mm_movehl_ps(acc0, acc0);
    let sum64 = _mm_add_ps(acc0, hi64);
    let hi32 = _mm_movehdup_ps(sum64);
    let sum32 = _mm_add_ss(sum64, hi32);
    let mut result = _mm_cvtss_f32(sum32);
    
    for j in (chunks * 4)..len {
        result += data[j] * data[j];
    }
    result.sqrt()
}

// ── ARM NEON helpers ────────────────────────────────────────────────────────

/// Accumulate `row * scale` into `sum` using NEON (4 f32 lanes).
///
/// # Safety
/// Caller must ensure NEON is available (always true on aarch64).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pool_row_neon(sum: &mut [f32], row: &[f32], scale: f32) {
    let scale_vec = vdupq_n_f32(scale);
    let len = row.len();
    let chunks = len / 4;
    let sum_ptr = sum.as_mut_ptr();
    let row_ptr = row.as_ptr();
    
    let mut i = 0;
    while i + 1 < chunks {
        core::intrinsics::prefetch_read_data(row_ptr.add((i + 2) * 4), 3);
        core::intrinsics::prefetch_read_data(sum_ptr.add((i + 2) * 4), 3);
        
        let s0 = vld1q_f32(sum_ptr.add(i * 4));
        let r0 = vld1q_f32(row_ptr.add(i * 4));
        vst1q_f32(sum_ptr.add(i * 4), vmlaq_f32(s0, r0, scale_vec));
        
        let s1 = vld1q_f32(sum_ptr.add((i + 1) * 4));
        let r1 = vld1q_f32(row_ptr.add((i + 1) * 4));
        vst1q_f32(sum_ptr.add((i + 1) * 4), vmlaq_f32(s1, r1, scale_vec));
        
        i += 2;
    }
    
    while i < chunks {
        let s = vld1q_f32(sum_ptr.add(i * 4));
        let r = vld1q_f32(row_ptr.add(i * 4));
        vst1q_f32(sum_ptr.add(i * 4), vmlaq_f32(s, r, scale_vec));
        i += 1;
    }
    
    for j in (chunks * 4)..len {
        sum[j] += row[j] * scale;
    }
}

/// Divide all elements by a scalar using NEON.
///
/// # Safety
/// Caller must ensure NEON is available.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn div_scalar_neon(data: &mut [f32], scalar: f32) {
    let inv = vdupq_n_f32(1.0 / scalar);
    let len = data.len();
    let chunks = len / 4;
    let ptr = data.as_mut_ptr();
    
    let mut i = 0;
    while i + 1 < chunks {
        core::intrinsics::prefetch_read_data(ptr.add((i + 2) * 4), 3);

        let v0 = vld1q_f32(ptr.add(i * 4));
        let v1 = vld1q_f32(ptr.add((i + 1) * 4));
        vst1q_f32(ptr.add(i * 4), vmulq_f32(v0, inv));
        vst1q_f32(ptr.add((i + 1) * 4), vmulq_f32(v1, inv));
        
        i += 2;
    }
    
    while i < chunks {
        let v = vld1q_f32(ptr.add(i * 4));
        vst1q_f32(ptr.add(i * 4), vmulq_f32(v, inv));
        i += 1;
    }
    
    for j in (chunks * 4)..len {
        data[j] /= scalar;
    }
}

/// Compute L2 norm using NEON (sum of squares, horizontal add, sqrt).
///
/// # Safety
/// Caller must ensure NEON is available.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn l2_norm_neon(data: &[f32]) -> f32 {
    let len = data.len();
    let chunks = len / 4;
    let ptr = data.as_ptr();
    
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    
    let mut i = 0;
    while i + 1 < chunks {
        core::intrinsics::prefetch_read_data(ptr.add((i + 2) * 4), 3);
        
        let v0 = vld1q_f32(ptr.add(i * 4));
        acc0 = vmlaq_f32(acc0, v0, v0);
        
        let v1 = vld1q_f32(ptr.add((i + 1) * 4));
        acc1 = vmlaq_f32(acc1, v1, v1);
        
        i += 2;
    }
    
    while i < chunks {
        let v = vld1q_f32(ptr.add(i * 4));
        acc0 = vmlaq_f32(acc0, v, v);
        i += 1;
    }
    
    // Combine accumulators
    acc0 = vaddq_f32(acc0, acc1);
    
    // Horizontal add: acc[0] + acc[1] + acc[2] + acc[3]
    let pair = vadd_f32(vget_low_f32(acc0), vget_high_f32(acc0));
    let sum = vget_lane_f32(vpadd_f32(pair, pair), 0);
    let mut result = sum;
    
    for j in (chunks * 4)..len {
        result += data[j] * data[j];
    }
    result.sqrt()
}

fn resolve_model_files<P: AsRef<Path>>(
    repo_or_path: P,
    token: Option<&str>,
    subfolder: Option<&str>,
) -> Result<ModelFiles> {
    #[cfg(any(not(feature = "hf-hub"), feature = "local-only"))]
    let _ = token;

    let base = repo_or_path.as_ref();
    if base.exists() {
        let folder = subfolder.map(|s| base.join(s)).unwrap_or_else(|| base.to_path_buf());
        return resolve_local_model_files(&folder).ok_or_else(|| {
            anyhow!(
                "no valid model layout found in {folder:?}. \
                 Tried: model2vec (config.json), sentence-transformers \
                 (config_sentence_transformers.json), and 0_StaticEmbedding subfolder."
            )
        });
    }

    #[cfg(all(feature = "hf-hub", not(feature = "local-only")))]
    {
        download_model_files(repo_or_path.as_ref().to_string_lossy().as_ref(), token, subfolder)
    }
    #[cfg(feature = "local-only")]
    {
        Err(anyhow!(
            "remote model downloads are disabled by the `local-only` feature; pass a local model directory instead"
        ))
    }
    #[cfg(all(not(feature = "hf-hub"), not(feature = "local-only")))]
    {
        Err(anyhow!(
            "remote model downloads require the `hf-hub` feature; pass a local model directory instead"
        ))
    }
}

#[cfg(all(feature = "hf-hub", not(feature = "local-only")))]
fn download_model_files(repo_id: &str, token: Option<&str>, subfolder: Option<&str>) -> Result<ModelFiles> {
    let previous = token.and_then(|_| env::var_os("HF_HUB_TOKEN"));
    if let Some(tok) = token {
        env::set_var("HF_HUB_TOKEN", tok);
    }

    let result = (|| {
        let api = Api::new().context("hf-hub API init failed")?;
        let repo = api.model(repo_id.to_owned());
        let prefix = subfolder.map(|s| format!("{s}/")).unwrap_or_default();
        resolve_hub_model_files(&repo, &prefix)
            .with_context(|| format!("could not load '{repo_id}' from HuggingFace Hub"))
    })();

    if token.is_some() {
        if let Some(value) = previous {
            env::set_var("HF_HUB_TOKEN", value);
        } else {
            env::remove_var("HF_HUB_TOKEN");
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::decode_token_mapping;
    use safetensors::tensor::Dtype;

    #[test]
    fn decode_token_mapping_supports_i32_and_i64() {
        let i32_raw = [1i32, 2, 3]
            .into_iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let i64_raw = [4i64, 5, 6]
            .into_iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();

        assert_eq!(decode_token_mapping(Dtype::I32, &i32_raw).unwrap(), vec![1, 2, 3]);
        assert_eq!(decode_token_mapping(Dtype::I64, &i64_raw).unwrap(), vec![4, 5, 6]);
    }

    #[test]
    fn decode_token_mapping_rejects_unsupported_dtype() {
        let err = decode_token_mapping(Dtype::F32, &[0, 0, 0, 0]).unwrap_err();
        assert!(err.to_string().contains("unsupported mapping dtype"));
    }
}
