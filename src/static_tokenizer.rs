//! Fast, allocation-light tokenizer for static Model2Vec models that use the
//! standard BERT-style pipeline (`BertNormalizer` + `BertPreTokenizer` +
//! `WordPiece`).
//!
//! The HuggingFace `tokenizers` crate runs a full normalization + regex
//! pre-tokenization + `Encoding` allocation pipeline that is heavy for the
//! short texts static embeddings typically encode. For the fixed configuration
//! used by static models we can reproduce the exact same token IDs with a
//! direct implementation, avoiding that overhead. The output of
//! [`StaticTokenizer::tokenize`] is identical to `Tokenizer::encode(text, false)`
//! for supported models (verified by the `VerifyTok` subcommand / parity test).

use std::collections::HashMap;
use tokenizers::Tokenizer;
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

/// A pre-built fast tokenizer.
#[derive(Debug, Clone)]
pub struct StaticTokenizer {
    vocab: HashMap<String, u32>,
    /// Special added tokens, matched as whole tokens on the normalized text
    /// (content lowercased, mirroring `normalized: true` added tokens).
    added: HashMap<String, u32>,
    unk_id: u32,
    max_input_chars_per_word: usize,
}

impl StaticTokenizer {
    /// Build a fast tokenizer from an HF `Tokenizer`, but only if its
    /// configuration is one we can replicate exactly. Returns `None` to signal
    /// the caller should keep using the HF path.
    pub fn from_tokenizer(
        tokenizer: &Tokenizer,
        spec: &serde_json::Value,
        vocab: HashMap<String, u32>,
    ) -> Option<StaticTokenizer> {

        // normalizer: must be the exact BertNormalizer pipeline our fast path
        // replicates. Our hard-coded normalize_text() lowercases, strips
        // combining marks (accents) and isolates CJK; only configs whose HF
        // behavior matches that are accepted. Anything else returns None and the
        // caller falls back to the HF tokenizer (correct, just slower).
        let norm_ok = match spec.get("normalizer") {
            // No normalizer => HF applies no normalization, which we don't
            // replicate, so reject.
            None => false,
            Some(n) => {
                n.get("type").and_then(|t| t.as_str()) == Some("BertNormalizer")
                    && n.get("lowercase").and_then(|v| v.as_bool()).unwrap_or(false)
                    // BertNormalizer uses strip_accents.unwrap_or(lowercase):
                    // `null` follows `lowercase` (true) => accents stripped, which
                    // matches us. Only an explicit `false` diverges.
                    && n.get("strip_accents").and_then(|v| v.as_bool()) != Some(false)
                    // handle_chinese_chars defaults to true (CJK isolation); only
                    // an explicit `false` diverges from our behavior.
                    && n.get("handle_chinese_chars").and_then(|v| v.as_bool()) != Some(false)
            }
        };
        if !norm_ok {
            return None;
        }

        // pre_tokenizer: must be BertPreTokenizer
        let pt_ok = spec
            .get("pre_tokenizer")
            .and_then(|p| p.get("type"))
            .and_then(|t| t.as_str())
            == Some("BertPreTokenizer");
        if !pt_ok {
            return None;
        }

        // model: must be WordPiece
        let model_ok = spec
            .get("model")
            .and_then(|m| m.get("type"))
            .and_then(|t| t.as_str())
            == Some("WordPiece");
        if !model_ok {
            return None;
        }

        let max_input_chars_per_word = spec
            .get("model")
            .and_then(|m| m.get("max_input_chars_per_word"))
            .and_then(|v| v.as_u64())
            .unwrap_or(100) as usize;

        let unk_id = tokenizer.token_to_id("[UNK]")?;

        // Special added tokens, matched as whole tokens on the normalized text.
        let added: HashMap<String, u32> = spec
            .get("added_tokens")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|t| {
                        let content = t.get("content")?.as_str()?;
                        let id = t.get("id")?.as_u64()? as u32;
                        Some((content.to_lowercase(), id))
                    })
                    .collect()
            })
            .unwrap_or_default();

        Some(StaticTokenizer {
            vocab,
            added,
            unk_id,
            max_input_chars_per_word,
        })
    }

    /// Tokenize a single text into token IDs (including `[UNK]`), matching the
    /// HF `Tokenizer::encode(text, false)` output (no special tokens added).
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        // Replicate the HF pipeline: the input is NFC-normalized (by the
        // `PreTokenizedString` framework), then the `BertNormalizer`
        // lowercases it. For this model lowercasing also strips combining
        // marks (accents), so we do the same. `clean_text`/`handle_chinese_chars`
        // are handled in `pre_tokenize`.
        let normalized = normalize_text(text);
        let mut ids = Vec::new();
        for pre in pre_tokenize(&normalized) {
            if let Some(&id) = self.added.get(pre) {
                ids.push(id);
            } else {
                self.wordpiece(pre, &mut ids);
            }
        }
        ids
    }

    /// WordPiece subword splitting matching the HF `WordPiece` model.
    fn wordpiece(&self, token: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = token.chars().collect();
        if chars.len() > self.max_input_chars_per_word {
            out.push(self.unk_id);
            return;
        }
        let n = chars.len();
        let mut start = 0;
        while start < n {
            let mut end = n;
            let mut matched: Option<(usize, u32)> = None;
            while start < end {
                let mut sub: String = chars[start..end].iter().collect();
                if start > 0 {
                    sub = format!("##{}", sub);
                }
                if let Some(&id) = self.vocab.get(&sub) {
                    matched = Some((end, id));
                    break;
                }
                end -= 1;
            }
            match matched {
                None => {
                    out.push(self.unk_id);
                    return;
                }
                Some((end, id)) => {
                    out.push(id);
                    start = end;
                }
            }
        }
    }
}

/// Split text into pre-tokens exactly like `BertPreTokenizer`:
/// whitespace runs are isolated, then punctuation characters (and CJK
/// characters, which `handle_chinese_chars` wraps with spaces) are isolated.
///
/// Whitespace tokens are omitted because they always map to `[UNK]` and are
/// dropped by the caller's `retain(unk)` step; emitting them would only waste
/// work. Punctuation/CJK characters become their own single-character tokens.
fn pre_tokenize(text: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut word_start: Option<usize> = None;
    for (b, c) in text.char_indices() {
        if is_whitespace(c) {
            if let Some(s) = word_start.take() {
                tokens.push(&text[s..b]);
            }
        } else if is_punctuation(c) || is_chinese(c) {
            if let Some(s) = word_start.take() {
                tokens.push(&text[s..b]);
            }
            let end = b + c.len_utf8();
            tokens.push(&text[b..end]);
        } else if word_start.is_none() {
            word_start = Some(b);
        }
    }
    if let Some(s) = word_start.take() {
        tokens.push(&text[s..]);
    }
    tokens
}

#[inline]
fn is_whitespace(c: char) -> bool {
    // Matches the HF `tokenizers` `is_whitespace` definition for ASCII; the
    // code/search use case is dominated by ASCII text.
    c.is_ascii_whitespace()
}

/// Replicate the HF `BertNormalizer` (+ `PreTokenizedString` NFC) behavior:
/// NFC-normalize, lowercase, then drop combining marks (accents), since for
/// this model lowercasing strips accents (e.g. `café` → `cafe`, `ï` → `i`).
fn normalize_text(text: &str) -> String {
    let nfc: String = text.chars().nfc().collect();
    let lower = nfc.to_lowercase();
    lower
        .nfd()
        .filter(|c| get_general_category(*c) != GeneralCategory::NonspacingMark)
        .collect()
}

#[inline]
fn is_punctuation(c: char) -> bool {
    // Matches the HF `tokenizers` `is_punctuation` definition for ASCII.
    c.is_ascii_punctuation()
}

#[inline]
fn is_chinese(c: char) -> bool {
    // Mirrors the HF `tokenizers` `is_chinese` range check used by
    // `handle_chinese_chars`.
    let cp = c as u32;
    (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B820..=0x2CEAF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenize_splits_like_bert() {
        assert_eq!(pre_tokenize("foo bar"), vec!["foo", "bar"]);
        assert_eq!(pre_tokenize("a.b"), vec!["a", ".", "b"]);
        assert_eq!(pre_tokenize("snake_case"), vec!["snake", "_", "case"]);
        assert_eq!(pre_tokenize("foo(),bar()"), vec!["foo", "(", ")", ",", "bar", "(", ")"]);
        assert_eq!(pre_tokenize("  leading"), vec!["leading"]);
        assert_eq!(pre_tokenize("trailing  "), vec!["trailing"]);
        assert_eq!(pre_tokenize("."), vec!["."]);
        assert_eq!(pre_tokenize("a-b-c"), vec!["a", "-", "b", "-", "c"]);
    }
}
