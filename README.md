<div align="center">
    <picture>
      <!-- Assuming this is the correct path for the Rust version's logo -->
      <img width="35%" alt="Model2Vec Rust logo" src="assets/images/model2vec_rs_logo.png">
    </picture>
</div>

<div align="center">
  <h2>Fast State-of-the-Art Static Embeddings in Rust</h2>
</div>

<div align="center">
  <!-- Badges: crates.io version, downloads, license, docs.rs -->
  <a href="https://crates.io/crates/model2vec-rs"><img src="https://img.shields.io/crates/v/model2vec-rs.svg" alt="Crates.io"></a>
  <a href="https://crates.io/crates/model2vec-rs"><img src="https://img.shields.io/crates/d/model2vec-rs.svg" alt="Downloads"></a>
  <a href="https://docs.rs/model2vec-rs"><img src="https://docs.rs/model2vec-rs/badge.svg" alt="Docs.rs"></a>
  <a href="https://discord.gg/4BDPR5nmtK">
    <img src="https://img.shields.io/badge/Join-Discord-5865F2?logo=discord&logoColor=white" alt="Join Discord">
    </a>
  <a href="https://github.com/MinishLab/model2vec-rs/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  <!-- Optional: Add a build status badge if CI is set up -->
  <!-- <a href="YOUR_CI_LINK_HERE"><img src="YOUR_CI_BADGE_LINK_HERE" alt="Build Status"></a> -->
</div>

<div align="center">
  <p>
    <a href="#quickstart"><strong>Quickstart</strong></a> •
    <a href="#features"><strong>Features</strong></a> •
    <a href="#fast-tokenizer"><strong>Fast Tokenizer</strong></a> •
    <a href="#models"><strong>Models</strong></a> •
    <a href="#performance"><strong>Performance</strong></a> •
    <a href="#relation-to-python-model2vec"><strong>Relation to Python Model2Vec</strong></a>
  </p>
</div>

`model2vec-rs` is a Rust crate providing an efficient implementation for inference with [Model2Vec](https://github.com/MinishLab/model2vec) static embedding models. Model2Vec is a technique for creating compact and fast static embedding models from sentence transformers, achieving significant reductions in model size and inference speed. This Rust crate is optimized for performance, making it suitable for applications requiring fast embedding generation.

## Quickstart

You can utilize `model2vec-rs` in two ways:

1.  **As a library** in your Rust projects 
2.  **As a standalone Command-Line Interface (CLI) tool** for quick terminal-based inferencing

---

### 1. Using `model2vec-rs` as a Library

Integrate `model2vec-rs` into your Rust application to generate embeddings within your code.

**a. Add `model2vec-rs` as a dependency:**

```bash
cargo add model2vec-rs
```

**b. Load a model and generate embeddings:**
```rust
use anyhow::Result;
use model2vec_rs::model::StaticModel;

fn main() -> Result<()> {
    // Load a model from the Hugging Face Hub or a local path.
    // Arguments: (repo_or_path, hf_token, normalize_embeddings, subfolder_in_repo)
    let model = StaticModel::from_pretrained(
        "minishlab/potion-base-8M", // Model ID from Hugging Face or local path to model directory
        None,                       // Optional: Hugging Face API token for private models
        None,                       // Optional: bool to override model's default normalization. `None` uses model's config.
        None                        // Optional: subfolder if model files are not at the root of the repo/path
    )?;

    let sentences = vec![
        "Hello world".to_string(),
        "Rust is awesome".to_string(),
    ];

    // Generate embeddings using default parameters
    // (Default max_length: Some(512), Default batch_size: 1024)
    let embeddings = model.encode(&sentences);
    // `embeddings` is a Vec<Vec<f32>>
    println!("Generated {} embeddings.", embeddings.len());

    // To generate embeddings with custom arguments:
    let custom_embeddings = model.encode_with_args(
        &sentences,
        Some(256), // Optional: custom max token length for truncation
        512,       // Custom batch size for processing
    );
    println!("Generated {} custom embeddings.", custom_embeddings.len());

    Ok(())
}
```

**Alternative: Loading from in-memory bytes (`wasm` / embedded use cases):**

When filesystem access is unavailable, use `from_bytes` instead of `from_pretrained`:

```rust
use model2vec_rs::model::StaticModel;

let model = StaticModel::from_bytes(
    include_bytes!("path/to/tokenizer.json").as_ref(),
    include_bytes!("path/to/model.safetensors").as_ref(),
    include_bytes!("path/to/config.json").as_ref(),
    None, // normalize: None reads the value from config.json
)?;

let embeddings = model.encode(&["Hello world".to_string()]);
```

See the [feature flags](#feature-flags) section for `wasm` and `local-only` build configurations.

---

### 2. Using the `model2vec-rs` CLI

**a. Install the CLI tool:**
This command compiles the crate in release mode (for speed) and installs the `model2vec-rs` executable to Cargo's binary directory `~/.cargo/bin/`.
```bash
cargo install model2vec-rs
```
Ensure `~/.cargo/bin/` is in your system's `PATH` to run `model2vec-rs` from any directory.

**b. Generate embeddings via CLI:**
The compiled binary installed via `cargo install` is significantly faster (often >10x) than running via `cargo run -- ...` without release mode.

*   **Encode a single sentence:**
    ```shell
    model2vec-rs encode-single "Hello world" "minishlab/potion-base-8M"
    ```
    Embeddings will be printed to the console in JSON format. This command should take less than 0.1s to execute.

*   **Encode multiple lines from a file and save to an output file:**
    ```shell
    echo -e "This is the first sentence.\nThis is another sentence." > my_texts.txt
    model2vec-rs encode my_texts.txt "minishlab/potion-base-8M" --output embeddings_output.json
    ```

*   **Verify the fast tokenizer matches HuggingFace** on a corpus (see [Fast tokenizer](#fast-tokenizer)):
    ```shell
    model2vec-rs verify-tok my_texts.txt "minishlab/potion-base-8M"
    # parity: 2227 texts, 0 mismatches
    # PARITY_OK
    ```


## Features

*   **Fast Inference:** Optimized Rust implementation for fast embedding generation.
*   **Hugging Face Hub Integration:** Load pre-trained Model2Vec models directly from the Hugging Face Hub using model IDs, or use models from local paths.
*   **Model Formats:** Supports models with f32, f16, and i8 weight types stored in `safetensors` files.
*   **Flexible Loading:** Load models from the Hub (`from_pretrained`), raw bytes (`from_bytes`), or owned/borrowed data (`from_owned`, `from_borrowed`) for embedded and WASM use cases.
*   **Batch Processing:** Encodes multiple sentences in batches.
*   **Configurable Encoding:** Allows customization of maximum sequence length and batch size during encoding.
*   **Fast tokenizer (BERT-style models):** For models using the standard `BertNormalizer` + `BertPreTokenizer` + `WordPiece` pipeline (e.g. the `potion-*` family and `bert-base-uncased`-style models), a pure-Rust tokenizer replaces the heavier HuggingFace `tokenizers` pipeline during encoding. It produces **identical token IDs** (verified) while avoiding the regex / `Encoding`-allocation overhead. It is enabled automatically and **falls back to the HuggingFace tokenizer** for any configuration it cannot reproduce exactly, so results are always correct.

### Feature flags

The crate exposes a few feature combinations for different runtimes:

* `default`: native build with `onig` tokenization and optional Hugging Face Hub downloads
* `fancy-regex`: alternative tokenizer backend for native builds
* `local-only`: disable remote model downloads and restrict loading to local paths or `from_bytes(...)`
* `wasm`: minimal WebAssembly-oriented feature set for in-memory loading via `from_bytes(...)`

Typical invocations:

```bash
# native local-only build
cargo build --no-default-features --features onig,local-only

# wasm (requires getrandom backend config)
RUSTFLAGS='--cfg getrandom_backend="wasm_js"' \
cargo check --no-default-features --features wasm --target wasm32-unknown-unknown
```

## Fast tokenizer

For the common BERT-style tokenizer pipeline (`BertNormalizer` + `BertPreTokenizer` + `WordPiece` — used by all `potion-*` models and `bert-base-uncased`-style models), `model2vec-rs` ships a small, allocation-light tokenizer (`src/static_tokenizer.rs`) that reproduces the **exact same token IDs** as the HuggingFace `tokenizers` crate, without running that crate's full normalization + regex pre-tokenization + `Encoding`-allocation pipeline.

### Why it exists
When encoding many short texts (e.g. chunked code or documents), the HuggingFace tokenizer pipeline is the dominant cost of embedding. The fast path removes that overhead, which measurably speeds up cold indexing / batch encoding for supported models.

### Correctness & graceful fallback
The fast tokenizer is enabled **only when the model's tokenizer config can be replicated exactly**. `StaticTokenizer::from_tokenizer` inspects the config and returns `None` for anything it cannot reproduce; in that case encoding transparently falls back to the HuggingFace `Tokenizer::encode`. Token-ID parity with HuggingFace is verified across code, accent, CJK, emoji, and punctuation inputs, so results are always correct — you only lose the speedup for unsupported configs.

It is **used** when:

- the normalizer is `BertNormalizer` with `lowercase: true`, `strip_accents` not explicitly `false`, and `handle_chinese_chars` not explicitly `false`;
- the pre-tokenizer is `BertPreTokenizer`;
- the model is `WordPiece` and the vocabulary contains a `[UNK]` token.

It is **not** used (HuggingFace path instead) for:

- other tokenizer architectures (SentencePiece, BPE, Unigram, or a `WordPiece` model with a non-`BertPreTokenizer`);
- a `null` normalizer, or explicit `strip_accents: false` / `handle_chinese_chars: false`;
- a missing `[UNK]` token.

(Truncation via `max_length` is applied identically on both paths, so it does **not** disable the fast path.)

### Verifying parity
The `verify-tok` CLI subcommand compares the fast path against HuggingFace on a corpus (one sentence per line) and reports the mismatch count:

```shell
model2vec-rs verify-tok my_corpus.txt minishlab/potion-base-8M
# parity: 2227 texts, 0 mismatches
# PARITY_OK
```

A non-zero mismatch count means the fast path was *not* used for that model (it falls back to HuggingFace), or — if you suspect a regression — that the fast path produced divergent token IDs and should be reported.

## What is Model2Vec?

Model2Vec is a technique to distill large sentence transformer models into highly efficient static embedding models. This process significantly reduces model size and computational requirements for inference. For a detailed understanding of how Model2Vec works, including the distillation process and model training, please refer to the [main Model2Vec Python repository](https://github.com/MinishLab/model2vec) and its [documentation](https://github.com/MinishLab/model2vec/blob/main/docs/what_is_model2vec.md).

This `model2vec-rs` crate provides a Rust-based engine specifically for **inference** using these Model2Vec models.

## Models

A variety of pre-trained Model2Vec models are available on the [HuggingFace Hub (MinishLab collection)](https://huggingface.co/collections/minishlab/model2vec-base-models-66fd9dd9b7c3b3c0f25ca90e). These can be loaded by `model2vec-rs` using their Hugging Face model ID or by providing a local path to the model files.

| Model                                                                 | Language    | Distilled From (Original Sentence Transformer)                  | Params  | Task      |
|-----------------------------------------------------------------------|------------|-----------------------------------------------------------------|---------|-----------|
| [potion-base-32M](https://huggingface.co/minishlab/potion-base-32M)   | English    | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 32.3M   | General   |
| [potion-multilingual-128M](https://huggingface.co/minishlab/potion-multilingual-128M) | Multilingual | [bge-m3](https://huggingface.co/BAAI/bge-m3)      | 128M    | General   |
| [potion-retrieval-32M](https://huggingface.co/minishlab/potion-retrieval-32M) | English    | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 32.3M   | Retrieval |
| [potion-code-16M](https://huggingface.co/minishlab/potion-code-16M)           | Code       | [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed)    | 16M     | Code      |
| [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M)     | English    | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 7.5M    | General   |
| [potion-base-4M](https://huggingface.co/minishlab/potion-base-4M)     | English    | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 3.7M    | General   |
| [potion-base-2M](https://huggingface.co/minishlab/potion-base-2M)     | English    | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 1.8M    | General   |


## Performance

We compared the performance of the Rust implementation with the Python version of Model2Vec. The benchmark was run single-threaded on a CPU.

| Implementation | Throughput                                         |
| -------------- | -------------------------------------------------- |
| **Rust**       | 8000 samples/second |
| **Python**     | 4650 samples/second |

The Rust version is roughly **1.7×** faster than the Python version.

For models that use the BERT-style tokenizer pipeline (see [Fast tokenizer](#fast-tokenizer)), the built-in pure-Rust tokenizer additionally removes the HuggingFace `tokenizers` pipeline overhead during encoding, which can further accelerate cold indexing / batch encoding of many short texts — while producing identical token IDs.

## Relation to Python `model2vec`

*   **`model2vec-rs` (This Crate):** High-performance Rust engine for 1.7x faster **Model2Vec inference**.
*   **[`model2vec`](https://github.com/MinishLab/model2vec) (Python-based):** Handles model **distillation, training, fine-tuning**, and slower Python-based inference.

## License

MIT

## Citing Model2Vec

If you use Model2Vec in your research, please cite the following:
```bibtex
@software{minishlab2024model2vec,
  author       = {Stephan Tulkens and {van Dongen}, Thomas},
  title        = {Model2Vec: Fast State-of-the-Art Static Embeddings},
  year         = {2024},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.17270888},
  url          = {https://github.com/MinishLab/model2vec},
  license      = {MIT}
}
```
